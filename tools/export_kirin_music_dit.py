"""Rebuild the current trained 22-layer music DiT for an all-valid 256-frame window."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, external_data_helper, helper, numpy_helper


ROOT = '/cfm/estimator/'
GEMM = '/Gemm_output_0__matmul_converted'


class MusicWeights:
    def __init__(self, graph, weights):
        ops = json.loads(graph.read_text(encoding='utf-8'))['oplists']
        self.ops = {op['name']: op['main'] for op in ops if isinstance(op.get('main'), dict)}
        self.weights = np.memmap(weights, mode='r', dtype='u1')
        layers = {int(op['name'][len(ROOT) + 2:].split('/')[0]) for op in ops
                  if op['type'] == 'LayerNorm' and op['name'].startswith(ROOT + 'h.')}
        if layers != set(range(22)) or sum(op['type'] == 'Convolution' for op in ops) != 92:
            raise ValueError('Expected the trained 22-layer, 1200-wide music DiT')

    def floats(self, offset, size):
        return self.weights[offset:offset + size].view('<f4')

    def constant(self, name):
        item = self.ops[name]
        if 'external' in item:
            return self.floats(*item['external']).reshape(item['dims'])
        return np.array(item['float32s'], dtype='f4').reshape(item.get('dims', []))

    def norm(self, name):
        item = self.ops[name]
        offset, gamma, beta = item['external']
        if item['axis'] != [-1] or gamma != 4800 or beta != 4800 or item['useRMSNorm']:
            raise ValueError('Unexpected LayerNorm contract: ' + name)
        return item['epsilon'], self.floats(offset, gamma), self.floats(offset + gamma, beta)

    def projection(self, name):
        item = self.ops[name]
        geometry = item['common']
        quant = item['quanParameter']
        m, k = geometry['outputCount'], geometry['inputCount']
        offset, length, scales, bias, _ = item['external']
        rank = int(self.weights[offset])
        dim_type = '<u4' if quant['shapeInt32'] else '<u2'
        count_offset = offset + 1 + rank * np.dtype(dim_type).itemsize
        group_count = scales // 8
        if (geometry['kernelX'], geometry['kernelY'], geometry['group']) != (1, 1, 1) or (
            quant['type'], quant['aMin'], quant['quantScale'], quant['scaleStorage'], quant['has_scaleInt']
        ) != (1, -128, 1.0, 'FP32', False) or rank not in (1, 2, 3, 4) or (
            np.prod(self.weights[offset+1:count_offset].view(dim_type)) != m*k
            or self.weights[count_offset] != 0 or count_offset+257+m*k != offset+length
            or bias != m*4 or group_count != quant['readType'] or (m*k) % group_count
        ):
            raise ValueError('Unexpected MNN W8 projection contract: ' + name)
        codebook = np.sort(self.weights[count_offset+1:count_offset+257].view('i1'))
        if not np.array_equal(codebook, np.arange(-128, 128)):
            raise ValueError('Expected a linear signed INT8 codebook: ' + name)
        q = self.weights[count_offset+257:offset+length].astype('f4').reshape(group_count, -1) - 128
        minimum, step = self.floats(offset+length, scales).reshape(group_count, 2).T
        q *= step[:, None]
        q += (minimum + 128 * step)[:, None]
        return q.reshape(m, k, 1, 1), self.floats(offset+length+scales, bias)


class OnnxGraph:
    def __init__(self, weights):
        self.weights = weights
        self.nodes = []
        self.params = []

    def constant(self, name, value):
        value = np.asarray(value)
        if value.nbytes >= 1024:
            offset = self.weights.tell()
            self.weights.write(value.tobytes())
            tensor = TensorProto()
            tensor.name, tensor.data_type = name, helper.np_dtype_to_tensor_dtype(value.dtype)
            tensor.dims[:] = value.shape
            tensor.raw_data = b''
            external_data_helper.set_external_data(tensor, 'weights.f32', offset, value.nbytes)
            tensor.ClearField('raw_data')
        else:
            tensor = numpy_helper.from_array(value, name)
        self.params.append(tensor)
        return name

    def node(self, op, inputs, name, **kwargs):
        self.nodes.append(helper.make_node(op, inputs, [name], name=name, **kwargs))
        return name

    def reshape(self, x, shape, name):
        return self.node('Reshape', [x, self.constant(name+'_shape', np.array(shape, dtype='<i8'))], name)

    def slice(self, x, start, stop, axis, name):
        args = [self.constant(name+'_'+key, np.array([value], dtype='<i8'))
                for key, value in zip(('start', 'stop', 'axis'), (start, stop, axis))]
        return self.node('Slice', [x, *args], name)

    def conv(self, x, name, params):
        weight, bias = params
        return self.node('Conv', [x, self.constant(name+'_weight', weight), self.constant(name+'_bias', bias)],
                         name, kernel_shape=[1, 1])

    def silu(self, x, name):
        return self.node('Mul', [x, self.node('Sigmoid', [x], name+'_sigmoid')], name)


PROJECTIONS = {'attention_qkv': 'attn/c_attn', 'attention_projected': 'attn/c_proj',
               'ffn_up': 'mlp/c_fc', 'ffn_down': 'mlp/c_proj'}


def write_model(graph, source, template_path, output, precomputed_time=False):
    template = onnx.load(template_path, load_external_data=False).graph
    hidden = graph.slice('inputs', 0, 256, 3, 'network_hidden')
    pos = source.constant(ROOT+'wpe/Gather_output_0').transpose(0, 2, 1)[:, :, None, :]
    hidden = graph.node('Add', [hidden, graph.constant('position', pos)], 'positioned_hidden')
    time_column = graph.slice('inputs', 256, 257, 3, 'time_column')
    if precomputed_time:
        encoded = graph.slice(time_column, 0, 512, 1, 'time_embedding')
    else:
        t = graph.slice(time_column, 0, 1, 1, 't')
        freq = graph.constant('frequency', source.constant('_v_7155').reshape(1, 256, 1, 1))
        angles = graph.node('Mul', [t, freq], 'angles')
        encoded = graph.node('Concat', [graph.node(fn, [angles], 'time_'+fn) for fn in ('Cos', 'Sin')],
                             'time_embedding', axis=1)
    path = ROOT+'adaln_single/'
    x = graph.conv(encoded, 'time_up', source.projection(path+'emb/timestep_embedder/linear_1'+GEMM))
    x = graph.silu(x, 'time_up_silu')
    time = graph.conv(x, 'time_down', source.projection(path+'emb/timestep_embedder/linear_2'+GEMM))
    ada = graph.conv(graph.silu(time, 'time_down_silu'), 'time_ada', source.projection(path+'linear'+GEMM))
    ada = graph.node('Transpose', [graph.reshape(ada, [2, 6, 1200, 1], 'ada_chunks')], 'ada_layout', perm=[0,2,3,1])
    rope = {label: graph.constant('rope_'+label, source.constant(
        ROOT+f'h.0/attn/Gather_{index}_output_0').reshape(1, 256, 20, 1))
        for label, index in (('cos', 2), ('sin', 3))}

    for i in range(22):
        prefix = f'b{i}_'
        path = ROOT + f'h.{i}/'
        params = {}
        for label, subpath in PROJECTIONS.items():
            params[label+'_weight'], params[label+'_bias'] = source.projection(path+subpath+GEMM)
        for j in (1, 2):
            eps, gamma, beta = source.norm(path+f'ln_{j}/LayerNormalization_output_0')
            params[f'ln{j}_eps'] = np.array(eps, dtype='f4')
            params[f'ln{j}_gamma'] = gamma.reshape(1, 1200, 1, 1)
            params[f'ln{j}_beta'] = beta.reshape(1, 1200, 1, 1)
        table = source.constant(path+'Unsqueeze_output_0').transpose(0, 2, 1)[:, :, None, :]
        mods = graph.node('Add', [ada, graph.constant(prefix+'ada_table', table)], prefix+'mods')
        aliases = {'hidden': hidden, **rope}
        aliases.update({f'mod{j}': graph.slice(mods, j, j+1, 3, prefix+f'mod{j}') for j in range(6)})
        boundaries = set(aliases)
        constants = {value for node in template.node if node.name not in boundaries for value in node.input}
        for init in template.initializer:
            if init.name not in constants or init.name in aliases:
                continue
            value = params.get(init.name)
            if value is None:
                value = numpy_helper.to_array(init)
            graph.constant(prefix+init.name, value)
        for node in template.node:
            if node.name in boundaries:
                continue
            shifted = onnx.NodeProto()
            shifted.CopyFrom(node)
            shifted.name = prefix+node.name
            shifted.input[:] = [aliases.get(value, prefix+value) for value in node.input]
            shifted.output[:] = [prefix+value for value in node.output]
            graph.nodes.append(shifted)
        hidden = prefix+'outputs'

    eps, gamma, beta = source.norm(ROOT+'ln_f/LayerNormalization_output_0')
    for name, value in (('head_eps', np.array(eps, dtype='f4')), ('head_gamma', gamma.reshape(1,1200,1,1)),
                        ('head_beta', beta.reshape(1,1200,1,1))):
        graph.constant(name, value)
    centered = graph.node('Sub', [hidden, graph.node('ReduceMean', [hidden], 'head_mean', axes=[1])], 'head_centered')
    square = graph.node('Mul', [centered, centered], 'head_square')
    var = graph.node('ReduceMean', [square], 'head_var', axes=[1])
    std = graph.node('Sqrt', [graph.node('Add', [var, 'head_eps'], 'head_var_eps')], 'head_std')
    norm = graph.node('Div', [centered, std], 'head_norm')
    norm = graph.node('Add', [graph.node('Mul', [norm, 'head_gamma'], 'head_scaled'), 'head_beta'], 'head_affine')
    table = source.constant(ROOT+'Unsqueeze_output_0').reshape(2, 1200)
    # Keep each head modulation on one broadcast axis. The portable IR's
    # simultaneous expansion of the batch and time axes fails on Kirin9050.
    shift = graph.node('Add', [time, graph.constant('head_shift_table', table[0].reshape(1,1200,1,1))], 'head_shift')
    delta = graph.node('Add', [time, graph.constant('head_delta_table', table[1].reshape(1,1200,1,1))], 'head_delta')
    scale = graph.node('Add', [delta, 'b0_one'], 'head_scale')
    hidden = graph.node('Add', [graph.node('Mul', [norm, scale], 'head_product'), shift], 'head_modulated')
    y = graph.conv(hidden, 'head_projected', source.projection(ROOT+'proj_out/Add_output_0__matmul_converted'))
    graph.slice(y, 1136, 1200, 1, 'outputs')
    body = helper.make_graph(graph.nodes, 'real_music_dit_22',
        [helper.make_tensor_value_info('inputs', TensorProto.FLOAT, [2,1200,1,257])],
        [helper.make_tensor_value_info('outputs', TensorProto.FLOAT, [2,64,1,256])], graph.params)
    model = helper.make_model(body, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    output.write_bytes(model.SerializeToString())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graph', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('template', type=Path, help='Validated rank-4 single-block ONNX')
    parser.add_argument('output', type=Path)
    parser.add_argument('--precomputed-time', action='store_true', help='Accept packed 512-value Fourier features for a fixed timestep')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output/'music-dit.onnx'
    with (args.output/'weights.f32').open('wb') as weights:
        write_model(OnnxGraph(weights), MusicWeights(args.graph, args.weights), args.template, output, args.precomputed_time)
    onnx.checker.check_model(str(output))


if __name__ == '__main__':
    main()
