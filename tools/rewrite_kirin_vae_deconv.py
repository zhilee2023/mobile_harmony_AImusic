"""Replace unsupported ConvTranspose nodes in the folded public VAE."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

from prepare_kirin_deconv_probe import phase_weights


class Rewrite:
    def __init__(self, prefix):
        self.prefix = prefix
        self.nodes = []
        self.initializers = []

    def tensor(self, label, value, dtype):
        name = f"{self.prefix}_{label}"
        self.initializers.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def op(self, kind, label, inputs, target=None, **attributes):
        name = f"{self.prefix}_{label}"
        output = target or name
        self.nodes.append(helper.make_node(kind, inputs, [output], name=name, **attributes))
        return output

    def shape(self, source, label, dimensions, target=None):
        dims = self.tensor(label + "_dims", dimensions, np.int64)
        return self.op("Reshape", label, [source, dims], target)

    def slice(self, source, label, start, stop):
        starts = self.tensor(label + "_start", [start], np.int64)
        ends = self.tensor(label + "_end", [stop], np.int64)
        axes = self.tensor(label + "_axis", [2], np.int64)
        return self.op("Slice", label, [source, starts, ends, axes])

    def phase(self, source, label, parameters, cin, cout, length, stride, target=None, halo=False):
        data = self.shape(source, label + "_input", [1, cin, 1, length + 2 * int(halo)])
        phases = self.op("Conv", label + "_conv", [data, *parameters], kernel_shape=[1, 3],
                         pads=[0, 0, 0, 0] if halo else [0, 1, 0, 1])
        view = self.shape(phases, label + "_phases", [1, cout, stride, length])
        ordered = self.op("Transpose", label + "_interleave", [view], perm=[0, 1, 3, 2])
        return self.shape(ordered, label + "_output", [1, cout, length * stride], target)

    def deconvolution(self, node, weight, bias, length, stride, pad, tile_frames):
        cin, cout, _ = weight.shape
        packed, packed_bias = phase_weights(weight, bias, stride, pad)
        parameters = (self.tensor("weight", packed, weight.dtype),
                      self.tensor("bias", packed_bias, bias.dtype))
        source, target = node.input[0], node.output[0]
        if tile_frames is None:
            self.phase(source, "whole", parameters, cin, cout, length, stride, target)
            return
        if tile_frames <= 0 or length % tile_frames:
            raise ValueError("Tile length must divide the final deconvolution input length")
        edge = self.tensor("silence_halo", np.zeros((1, cin, 1)), weight.dtype)
        tiles = []
        for index, start in enumerate(range(0, length, tile_frames)):
            label = f"tile{index}"
            end = start + tile_frames
            data = self.slice(source, label + "_slice", max(0, start - 1), min(length, end + 1))
            if start == 0:
                data = self.op("Concat", label + "_left_edge", [edge, data], axis=2)
            if end == length:
                data = self.op("Concat", label + "_right_edge", [data, edge], axis=2)
            tiles.append(self.phase(data, label, parameters, cin, cout, tile_frames, stride, halo=True))
        self.op("Concat", "join_tiles", tiles, target, axis=2)


def rewrite(input_path, output_path, last_tile_frames, keep_second):
    source = onnx.load(input_path)
    model = shape_inference.infer_shapes(source)
    del source
    graph = model.graph
    shapes = {
        value.name: tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim)
        for value in (*graph.input, *graph.value_info, *graph.output)
    }
    weights = {tensor.name: tensor for tensor in graph.initializer}
    targets = [node for node in graph.node if node.op_type == "ConvTranspose" and not node.domain]
    if len(targets) != 5:
        raise ValueError("Expected five ConvTranspose nodes in the public VAE")

    # Copy ordinary nodes, reusing the original names for all graph interfaces.
    nodes, added, replaced_initializers = [], [], set()
    layer = 0
    for node in graph.node:
        if node.op_type != "ConvTranspose" or node.domain:
            nodes.append(node)
            continue
        layer += 1
        if keep_second and layer == 2:
            nodes.append(node)
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        n, cin, length = shapes[node.input[0]]
        n_out, cout, out_length = shapes[node.output[0]]
        stride, = attrs["strides"]
        pad, right = attrs["pads"]
        kernel, = attrs["kernel_shape"]
        if (n, n_out, attrs["group"], attrs["dilations"], kernel, right, out_length) != (
            1, 1, 1, [1], 2 * stride, pad, length * stride
        ) or pad != stride // 2 or len(node.input) != 3:
            raise ValueError(f"Unsupported original ConvTranspose semantics at layer {layer}")
        weight, bias = (numpy_helper.to_array(weights[name]) for name in node.input[1:])
        if weight.dtype != np.float32 or weight.shape != (cin, cout, kernel) or bias.shape != (cout,):
            raise ValueError(f"Unexpected ConvTranspose weights at layer {layer}")
        fragment = Rewrite(f"levo_phase_deconv{layer}")
        fragment.deconvolution(node, weight, bias, length, stride, pad,
                               last_tile_frames if layer == len(targets) else None)
        nodes.extend(fragment.nodes)
        added.extend(fragment.initializers)
        replaced_initializers.update(node.input[1:])

    used = {name for node in nodes for name in node.input}
    retained = [tensor for tensor in graph.initializer if tensor.name not in replaced_initializers or tensor.name in used]
    del graph.initializer[:]
    graph.initializer.extend(retained)
    graph.initializer.extend(added)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, output_path)
    print(f"Replaced {len(targets) - int(keep_second)} deconvolutions, final tile core = {last_tile_frames}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--last-tile-frames", type=int, default=15360)
    parser.add_argument("--replace-second", action="store_true")
    args = parser.parse_args()
    rewrite(args.input, args.output, args.last_tile_frames, not args.replace_second)
