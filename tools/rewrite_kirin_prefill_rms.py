"""Replace the named experimental fixed-prescale RMS regions with adaptive scaling.

This changes ONNX source graphs, not compiled target metadata. It is an
experimental algebraic rewrite, not a guarantee of FP32 NPU intermediates.
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def rewrite(model):
    graph = model.graph
    initializers = {value.name: value for value in graph.initializer}
    nodes = list(graph.node)
    result, removed, count = [], set(), 0
    expected = [('scaled', 'Mul'), ('square', 'Mul'), ('sum', 'ReduceSum'),
                ('mean', 'Mul'), ('offset', 'Add'), ('std', 'Sqrt'),
                ('normalized', 'Div'), ('', 'Mul')]
    for index, node in enumerate(nodes):
        if node.name in removed:
            continue
        if not node.name.endswith('_scaled'):
            result.append(node)
            continue
        label = node.name[:-len('_scaled')]
        region = nodes[index:index+8]
        names = [label + ('_'+suffix if suffix else '') for suffix, _ in expected]
        if [(n.name, n.op_type) for n in region] != list(zip(names, [op for _, op in expected])):
            raise ValueError('Unsupported fixed RMS region: '+label)
        source = node.input[0]
        if region[6].input[0] != source or region[7].input[0] != names[6]:
            raise ValueError('Unexpected normalization connections: '+label)
        axis = int(numpy_helper.to_array(initializers[region[2].input[1]])[0])
        epsilon, gamma = region[4].input[1], region[7].input[1]
        one = label+'_adaptive_one'
        graph.initializer.append(numpy_helper.from_array(np.array(1, dtype='<f4'), one))
        def add(op, inputs, suffix, **attrs):
            name = label+'_adaptive_'+suffix
            result.append(helper.make_node(op, inputs, [name], name=name, **attrs))
            return name
        peak = add('ReduceMax', [add('Abs', [source], 'abs')], 'peak', axes=[axis], keepdims=1)
        scale = add('Max', [peak, one], 'scale')
        scaled = add('Div', [source, scale], 'input')
        eps = add('Div', [add('Div', [epsilon, scale], 'eps_once'), scale], 'eps_twice')
        square = add('Mul', [scaled, scaled], 'square')
        mean = add('ReduceMean', [square], 'mean', axes=[axis], keepdims=1)
        std = add('Sqrt', [add('Add', [mean, eps], 'offset')], 'std')
        normalized = add('Div', [scaled, std], 'normalized')
        result.append(helper.make_node('Mul', [normalized, gamma], [region[7].output[0]], name=label))
        removed.update(names)
        count += 1
    if not count:
        raise ValueError('No supported fixed-prescale RMS regions found')
    del graph.node[:]
    graph.node.extend(result)
    used = {value for node in result for value in node.input}
    keep = [value for value in graph.initializer if value.name in used]
    del graph.initializer[:]
    graph.initializer.extend(keep)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path, help='New ONNX path in the same directory, preserving external weights')
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().parent != args.source.resolve().parent:
        parser.error('Use a new output filename beside the source and its external weights')
    model = onnx.load(args.source, load_external_data=False)
    count = rewrite(model)
    args.output.write_bytes(model.SerializeToString())
    onnx.checker.check_model(str(args.output))
    print(f'Rewrote {count} RMS regions; full device precision acceptance still required')


if __name__ == '__main__':
    main()
