"""Export all trained music LLM layers for batch Prefill and per-layer KV output."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

from export_kirin_music_lm_decode import HEAD, HIDDEN, VOCAB, LmGraph, LmWeights


class PrefillGraph(LmGraph):
    def __init__(self, weights, max_projection_channels, stable_rms=False):
        super().__init__(weights)
        self.max_projection_channels = max_projection_channels
        self.stable_rms = stable_rms

    def rms(self, stream, gamma, eps, axis, label):
        if not self.stable_rms:
            return super().rms(stream, gamma, eps, axis, label)
        # Experimental saturation workaround. Scaling before square limits the
        # reduction magnitude, but can lose small FP16 values and their squares.
        # Isolated device tests pass large inputs and fail small first-layer
        # inputs. Keep opt-in; this is not an accepted full-model FP32 replacement.
        divisor = 2 ** math.ceil(math.log2(math.sqrt(len(gamma))))
        scaled = self.node('Mul', [stream, self.constant(label+'_input_scale', np.array(1/divisor, dtype='f4'))], label+'_scaled')
        square = self.node('Mul', [scaled, scaled], label+'_square')
        axes = self.constant(label+'_sum_axis', np.array([axis], dtype='i8'))
        variance = self.node('ReduceSum', [square, axes], label+'_sum', keepdims=1)
        variance = self.node('Mul', [variance, self.constant(label+'_mean_scale', np.array(divisor*divisor/len(gamma), dtype='f4'))], label+'_mean')
        adjusted = self.node('Add', [variance, self.constant(label+'_eps', np.array(eps, dtype='f4'))], label+'_offset')
        std = self.node('Sqrt', [adjusted], label+'_std')
        normalized = self.node('Div', [stream, std], label+'_normalized')
        shape = [1, 1, 1, 1]
        shape[axis] = len(gamma)
        return self.node('Mul', [normalized, self.constant(label+'_gamma', np.asarray(gamma, dtype='f4').reshape(shape))], label)

    def linear(self, value, weight, label):
        width = self.max_projection_channels
        if not width or weight.shape[0] <= width:
            return super().linear(value, weight, label)
        chunks = [super(PrefillGraph, self).linear(value, weight[start:start+width], f'{label}_part_{start//width}')
                  for start in range(0, weight.shape[0], width)]
        return self.node('Concat', chunks, label, axis=1)


def export_group(source, output, first, stop, positions, valid_positions, frequency, max_projection_channels=0, stable_rms=False):
    name = f'prefill-{first:02d}'
    weight_file = output/f'{name}.weights'
    with weight_file.open('xb') as data:
        g = PrefillGraph(data, max_projection_channels, stable_rms)
        tokens = 'inputs'
        phase = np.tile(np.arange(positions,dtype='f4')[:,None]*frequency,(1,2))
        cosine = g.constant('cosine',np.cos(phase).reshape(1,1,positions,HEAD))
        sine = g.constant('sine',np.sin(phase).reshape(1,1,positions,HEAD))
        mask_value = np.triu(np.full((positions,positions),-10000,dtype='f4'),k=1)
        mask = g.constant('causal_mask',np.tile(mask_value,(2,1)).reshape(1,1,2*positions,positions))
        scale = g.constant('score_scale',np.array(HEAD**-.5,dtype='f4'))
        states = []
        for index in range(first,stop):
            label = f'l{index:02d}_'
            layer = f'/layers.{index}/'
            block = f'/blocks.{index}/'
            eps,gamma = source.norm(block+'input_layernorm/Mul_1_output_0')
            x = g.rms(tokens,gamma,eps,1,label+'attn_norm')
            projected = [g.linear(x,source.projection(layer+f'self_attn/{p}_proj/Linear'),label+p)
                         for p in ('q','k','v')]
            def heads_reshape(value, heads, key):
                shaped = g.reshape(value,[1,heads,HEAD,positions],label+key+'_hdp')
                return g.node('Transpose',[shaped],label+key+'_hpd',perm=[0,1,3,2])

            query,key = [heads_reshape(value,heads,key) for value,heads,key in zip(projected,(16,8),('q','k'))]
            rope = source.params[layer+'self_attn/FusedRoPE']
            query = g.rotary(query,cosine,sine,rope['q_norm'],label+'query_rope')
            key = g.rotary(key,cosine,sine,rope['k_norm'],label+'key_rope')
            value = heads_reshape(projected[2],8,'v')
            key_rows = g.node('Transpose',[key],label+'kt',perm=[0,1,3,2])
            states.extend([g.reshape(key_rows,[1,HIDDEN,1,positions],label+'key_cache'),projected[2]])
            query = g.reshape(query,[1,8,2*positions,HEAD],label+'query_group')
            score = g.node('MatMul',[query,key_rows],label+'scores')
            score = g.node('Mul',[score,scale],label+'scores_scale')
            score = g.node('Add',[score,mask],label+'scores_mask')
            probability = g.node('Softmax',[score],label+'softmax',axis=3)
            weighted = g.node('MatMul',[probability,value],label+'weighted')
            weighted = g.reshape(weighted,[1,16,positions,HEAD],label+'attended_hpd')
            weighted = g.node('Transpose',[weighted],label+'attended_hdp',perm=[0,1,3,2])
            attended = g.reshape(weighted,[1,2048,1,positions],label+'attention_vector')
            attended = g.linear(attended,source.projection(layer+'self_attn/o_proj/Linear'),label+'attention_out')
            residual = g.node('Add',[tokens,attended],label+'attention_residual')
            eps,gamma = source.norm(block+'post_attention_layernorm/Mul_1_output_0')
            x = g.rms(residual,gamma,eps,1,label+'mlp_norm')
            gate,up = [g.linear(x,source.projection(layer+f'mlp/{p}_proj/Linear'),label+p) for p in ('gate','up')]
            activated = g.node('Mul',[g.silu(gate,label+'gate_silu'),up],label+'gated')
            down = g.linear(activated,source.projection(layer+'mlp/down_proj/Linear'),label+'down')
            tokens = g.node('Add',[residual,down],label+'output')

        leading = positions
        if stop==28:
            eps,gamma = source.norm('hidden_states')
            final_token = g.slice(tokens,valid_positions-1,valid_positions,3,'last_token')
            final_token = g.rms(final_token,gamma,eps,1,'head_norm')
            head = source.projection('/lm/lm_head/Linear')
            if head.shape[0]!=VOCAB:
                raise ValueError('Expected audio-only head including EOS')
            padded = np.pad(head,[(0,1023),(0,0),(0,0),(0,0)])
            splits = np.split(padded,[4096,8192,12288,16384])
            logits = g.node('Concat',[g.linear(final_token,mat,f'head_part_{i}') for i,mat in enumerate(splits)],'logits',axis=1)
            leading = 17
            tokens = g.reshape(logits,[1,HIDDEN,1,leading],'packed_logits')
        g.node('Concat',[tokens,*states],'outputs',axis=3)
        ins = [1,HIDDEN,1,positions]
        outs = [1,HIDDEN,1,leading+2*(stop-first)*positions]
        for tensor in g.params:
            for item in tensor.external_data:
                if item.key=='location':
                    item.value = weight_file.name
        graph = helper.make_graph(g.nodes,name,[helper.make_tensor_value_info('inputs',TensorProto.FLOAT,ins)],
                                  [helper.make_tensor_value_info('outputs',TensorProto.FLOAT,outs)],g.params)
        model = helper.make_model(graph,opset_imports=[helper.make_opsetid('',13)])
        model.ir_version = 8
        path = output/f'{name}.onnx'
        path.write_bytes(model.SerializeToString())
    onnx.checker.check_model(str(path))
    return dict(firstLayer=first,stopLayer=stop,inputShape=ins,outputShape=outs,model=path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graph',type=Path)
    parser.add_argument('weights',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--positions',type=int,default=513)
    parser.add_argument('--padded-positions',type=int,help='Pad hardware geometry while preserving Prefill token positions')
    parser.add_argument('--group-size',type=int,default=7)
    parser.add_argument('--max-projection-channels',type=int,choices=(0,512,1024),default=0,
                        help='Split larger output projections to avoid the observed NPU zero-channel failure')
    parser.add_argument('--stable-rms',action='store_true',help='Experimental prescaling for RMS saturation; may harm small-value precision, not full-model accepted')
    args = parser.parse_args()
    geometry=args.padded_positions or args.positions
    if not (2<=args.positions<=geometry<=640 and 1<=args.group_size<=28):
        parser.error('Unsupported fixed Prefill positions or group size')
    source = LmWeights(args.graph,args.weights)
    freq = np.array(source.params['/rotary/Constant_1_output_0']['float32s'],dtype='f4')
    args.output.mkdir(parents=True,exist_ok=False)
    groups = [export_group(source,args.output,i,min(i+args.group_size,28),geometry,args.positions,freq,args.max_projection_channels,args.stable_rms)
              for i in range(0,28,args.group_size)]
    (args.output/'layout.json').write_text(json.dumps({'positions':geometry,'validPositions':args.positions,
                                                       'maxProjectionChannels':args.max_projection_channels,
                                                       'stableRms':args.stable_rms,
                                                       'groups':groups},indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
