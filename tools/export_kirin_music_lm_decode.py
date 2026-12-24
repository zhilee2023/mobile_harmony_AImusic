"""Export all 28 trained music layers in fixed-KV decode groups for CANN NNRT."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

from export_kirin_music_dit import OnnxGraph


HIDDEN = 1024
HEAD = 128
VOCAB = 16385


class LmWeights:
    def __init__(self, graph_path, weight_path):
        ops = json.loads(graph_path.read_text(encoding='utf-8'))['oplists']
        self.params = {o['name']: o['main'] for o in ops if isinstance(o.get('main'), dict)}
        self.blob = np.memmap(weight_path, mode='r', dtype='u1')
        if len([o for o in ops if o['type']=='Attention']) != 28:
            raise ValueError('Expected the current 28-layer music model')

    def norm(self, name):
        p = self.params[name]
        start, size, _ = p['external']
        if not p['useRMSNorm'] or p['axis'] != [-1] or size != HIDDEN*4:
            raise ValueError('Unexpected MNN RMSNorm '+name)
        return p['epsilon'], self.blob[start:start+size].view('<f4')

    def projection(self, name):
        p = self.params[name]
        spec, quant = p['common'], p['quanParameter']
        out, width = spec['outputCount'], spec['inputCount']
        offset, size, scales, bias, _ = p['external']
        bits = quant['aMaxOrBits']
        if any(spec.get(field,1)!=1 for field in ('kernelX','kernelY','group')) or (
            quant['type'], quant['quantScale'], quant['scaleStorage'], bias
        )!=(1,1.0,'FP16',0) or bits not in (4,8) or quant.get('readType',0):
            raise ValueError('Unexpected MNN quantized projection '+name)
        rank_bytes = 4 if quant.get('shapeInt32',False) else 2
        rank = int(self.blob[offset])
        if not 1<=rank<=4:
            raise ValueError('Invalid packed weight rank '+name)
        header = 1+rank_bytes*rank
        dims = self.blob[offset+1:offset+header].view('<u4' if rank_bytes==4 else '<u2')
        count, stored_count = 1<<bits, self.blob[offset+header]
        length = out*width
        scales_count = scales//2
        if np.prod(dims)!=length or stored_count!=count%256 or size!=header+1+count+(length*bits+7)//8 or not scales_count or length%scales_count:
            raise ValueError('Unexpected packed/scale geometry '+name)
        codebook = np.sort(self.blob[offset+header+1:offset+header+1+count].view('i1'))
        if not np.array_equal(codebook,np.arange(-count//2,count//2)):
            raise ValueError('Nonlinear quantization codebook '+name)
        data = self.blob[offset+header+1+count:offset+size]
        if bits==4:
            indices = np.empty(length,dtype='u1')
            indices[0::2],indices[1::2] = data>>4,data&15
        else:
            indices = data
        q = indices.astype('f4').reshape(scales_count,-1)-count//2
        q *= self.blob[offset+size:offset+size+scales].view('<f2').astype('f4')[:,None]
        return q.reshape(out,width,1,1)


class LmGraph(OnnxGraph):
    def rms(self, stream, gamma, eps, axis, label):
        square = self.node('Mul',[stream,stream],label+'_square')
        variance = self.node('ReduceMean',[square],label+'_mean',axes=[axis],keepdims=1)
        adjusted = self.node('Add',[variance,self.constant(label+'_eps',np.array(eps,dtype='f4'))],label+'_offset')
        std = self.node('Sqrt',[adjusted],label+'_std')
        norm = self.node('Div',[stream,std],label+'_normalized')
        shape = [1,1,1,1]
        shape[axis] = len(gamma)
        return self.node('Mul',[norm,self.constant(label+'_gamma',np.asarray(gamma,dtype='f4').reshape(shape))],label)

    def linear(self, value, weight, label):
        return self.node('Conv',[value,self.constant(label+'_weight',weight)],label,kernel_shape=[1,1])

    def projections(self, x, weights, names, label, fused):
        if not fused:
            return [self.linear(x, w, label+n) for w,n in zip(weights,names)]
        # Output-channel concatenation keeps each reduction and downstream layout intact.
        joined = self.linear(x, np.concatenate(weights, axis=0), label+'joined_'+'_'.join(names))
        start = 0
        parts = []
        for name, w in zip(names, weights):
            end = start + w.shape[0]
            parts.append(self.slice(joined, start, end, 1, label+name))
            start = end
        return parts

    def rotary(self, value, cosine, sine, params, label):
        value = self.rms(value,params['gamma'],params['epsilon'],3,label+'_norm')
        left = self.slice(value,0,HEAD//2,3,label+'_first')
        right = self.slice(value,HEAD//2,HEAD,3,label+'_second')
        opposite = self.node('Concat',[self.node('Neg',[right],label+'_neg'),left],label+'_rotated',axis=3)
        direct = self.node('Mul',[value,cosine],label+'_cosine')
        mixed = self.node('Mul',[opposite,sine],label+'_sine')
        return self.node('Add',[direct,mixed],label)


def export_group(source, dest, first, stop, capacity, plane_packing=False, dynamic_plane=False, fusion="none"):
    past = capacity-1
    num_layers = stop-first
    output_cols = 17 if stop==28 else 1
    out_file = dest/f'decode-{first:02d}.onnx'
    with (dest/f'decode-{first:02d}.weights').open('xb') as data:
        g = LmGraph(data)
        if plane_packing:
            meta = g.slice('inputs',0,1,2,'metadata')
            prefix = g.slice(meta,0,1,3,'hidden')
            cosine = g.slice(g.slice(meta,1,2,3,'cos_column'),0,128,1,'cos_slice')
            sine = g.slice(g.slice(meta,2,3,3,'sin_column'),0,128,1,'sin_slice')
            mask = g.slice(g.slice('inputs',1,2,2,'mask_plane'),0,1,1,'mask')
        else:
            prefix = g.slice('inputs',0,1,3,'hidden')
            coeff = g.slice('inputs',1,2,3,'rope_and_mask')
            cosine = g.slice(coeff,0,128,1,'cos_slice')
            sine = g.slice(coeff,128,256,1,'sin_slice')
            mask = g.reshape(g.slice(coeff,256,256+capacity,1,'mask_slice'),[1,1,1,capacity],'mask')
        cos = g.reshape(cosine,[1,1,1,128],'cosine')
        sin = g.reshape(sine,[1,1,1,128],'sine')
        scale = g.constant('scale',np.array(HEAD**-.5,dtype='f4'))
        deltas = []
        for layer in range(first,stop):
            label = f'l{layer:02d}_'
            source_prefix = f'/layers.{layer}/'
            norm_prefix = f'/blocks.{layer}/'
            eps,gamma = source.norm(norm_prefix+'input_layernorm/Mul_1_output_0')
            x = g.rms(prefix,gamma,eps,1,label+'attn_norm')
            names = ('q','k','v')
            q,k,v = g.projections(x, [source.projection(source_prefix+f'self_attn/{p}_proj/Linear')
                                     for p in names], names, label, fusion in ('qkv','both'))
            rope = source.params[source_prefix+'self_attn/FusedRoPE']
            q = g.rotary(g.reshape(q,[1,16,1,128],label+'q_hw'),cos,sin,rope['q_norm'],label+'q_rope')
            k = g.rotary(g.reshape(k,[1,8,1,128],label+'k_hw'),cos,sin,rope['k_norm'],label+'k_rope')
            q = g.reshape(q,[1,8,2,128],label+'q_group')
            deltas.extend([g.reshape(k,[1,1024,1,1],label+'key_delta'),v])
            location = 2+2*(layer-first)*past
            joined = []
            for j,(symbol,current) in enumerate((('key',k),('value',g.reshape(v,[1,8,1,128],label+'v_hw')))):
                if plane_packing:
                    plane = 2+2*(layer-first)+j
                    cache = g.slice('inputs',plane,plane+1,2,label+symbol+'_plane')
                    cache = g.slice(cache,0,-1 if dynamic_plane else past,3,label+symbol+'_history')
                else:
                    cache = g.slice('inputs',location+j*past,location+(j+1)*past,3,label+symbol+'_history')
                cache = g.reshape(cache,[1,8,128,-1 if dynamic_plane else past],label+symbol+'_heads')
                cache = g.node('Transpose',[cache],label+symbol+'_tokens',perm=[0,1,3,2])
                joined.append(g.node('Concat',[cache,current],label+symbol+'_joined',axis=2))
            kt = g.node('Transpose',[joined[0]],label+'kt',perm=[0,1,3,2])
            logits = g.node('MatMul',[q,kt],label+'scores')
            logits = g.node('Mul',[logits,scale],label+'scores_scale')
            probability = g.node('Softmax',[g.node('Add',[logits,mask],label+'scores_mask')],label+'softmax',axis=3)
            attention = g.node('MatMul',[probability,joined[1]],label+'weighted_value')
            attention = g.reshape(attention,[1,2048,1,1],label+'attention_vector')
            attention = g.linear(attention,source.projection(source_prefix+'self_attn/o_proj/Linear'),label+'attention_out')
            residual = g.node('Add',[prefix,attention],label+'attention_residual')
            eps,gamma = source.norm(norm_prefix+'post_attention_layernorm/Mul_1_output_0')
            x = g.rms(residual,gamma,eps,1,label+'mlp_norm')
            names = ('gate','up')
            gate,up = g.projections(x, [source.projection(source_prefix+f'mlp/{p}_proj/Linear')
                                       for p in names], names, label, fusion in ('gateup','both'))
            activated = g.node('Mul',[g.silu(gate,label+'gate_silu'),up],label+'gated')
            down = g.linear(activated,source.projection(source_prefix+'mlp/down_proj/Linear'),label+'down')
            prefix = g.node('Add',[residual,down],label+'output')

        if stop==28:
            eps,gamma = source.norm('hidden_states')
            hidden = g.rms(prefix,gamma,eps,1,'head_norm')
            weight = source.projection('/lm/lm_head/Linear')
            if weight.shape[0] != VOCAB:
                raise ValueError('Expected 16385 retained music token/EOS logits')
            # Keep individual Conv output widths below the 16385-channel head.
            padded = np.pad(weight,[(0,1023),(0,0),(0,0),(0,0)])
            chunks = [g.linear(hidden,chunk,f'head_part_{i}') for i,chunk in enumerate(np.split(padded,[4096,8192,12288,16384]))]
            logits = g.node('Concat',chunks,'logits',axis=1)
            prefix = g.reshape(logits,[1,1024,1,17],'packed_logits')
        g.node('Concat',[prefix,*deltas],'outputs',axis=3)
        ins = [1,1024,2+2*num_layers,capacity] if plane_packing else [1,1024,1,2+2*num_layers*past]
        outs = [1,1024,1,output_cols+2*num_layers]
        for tensor in g.params:
            for item in tensor.external_data:
                if item.key=='location':
                    item.value = Path(data.name).name
        graph_input = [*ins[:-1], 'tokens'] if dynamic_plane else ins
        graph = helper.make_graph(g.nodes,out_file.stem,
            [helper.make_tensor_value_info('inputs',TensorProto.FLOAT,graph_input)],
            [helper.make_tensor_value_info('outputs',TensorProto.FLOAT,outs)],g.params)
        model = helper.make_model(graph,opset_imports=[helper.make_opsetid('',13)])
        model.ir_version = 8
        out_file.write_bytes(model.SerializeToString())
    onnx.checker.check_model(str(out_file))
    return dict(firstLayer=first,stopLayer=stop,inputShape=ins,outputShape=outs,model=out_file.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graph',type=Path)
    parser.add_argument('weights',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--capacity',type=int,default=16)
    parser.add_argument('--group-size',type=int,default=7)
    parser.add_argument('--plane-packing',action='store_true',help='Use independent fixed-shape KV storage planes for long buckets')
    parser.add_argument('--dynamic-plane',action='store_true',help='Export a symbolic token dimension for OMG dynamic shapes')
    parser.add_argument('--fusion',choices=['none','qkv','gateup','both'],default='none')
    args = parser.parse_args()
    if not ((4 if args.plane_packing else 2)<=args.capacity<=(6656 if args.plane_packing else 768)
            and 1<=args.group_size<=28):
        parser.error('Group size must be 1..28 and the KV capacity must fit the selected layout')
    if args.dynamic_plane and not args.plane_packing:
        parser.error('--dynamic-plane requires --plane-packing')
    weights = LmWeights(args.graph,args.weights)
    args.output.mkdir(parents=True,exist_ok=False)
    groups = [export_group(weights,args.output,first,min(first+args.group_size,28),args.capacity,args.plane_packing,args.dynamic_plane,args.fusion)
              for first in range(0,28,args.group_size)]
    (args.output/'layout.json').write_text(json.dumps({'capacity':args.capacity,'planePacking':args.plane_packing,
                                                       'fusion':args.fusion,'groups':groups},indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
