"""Isolate VAE ConvTranspose geometries and test equivalent graph layouts."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

from benchmark_kirin_cann import sha, write


def geometries(path):
    model = onnx.load(path)
    model = shape_inference.infer_shapes(model)
    shapes = {
        value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        for value in (*model.graph.input, *model.graph.value_info, *model.graph.output)
    }
    counts = Counter(node.op_type for node in model.graph.node)
    layers = []
    for node in model.graph.node:
        if node.op_type != "ConvTranspose":
            continue
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        n, cin, length = shapes[node.input[0]]
        _, cout, expanded = shapes[node.output[0]]
        if n != 1 or attrs["dilations"] != [1] or attrs["group"] != 1:
            raise ValueError(f"Unsupported ConvTranspose batch, dilation or group for {node.name}")
        kernel, = attrs["kernel_shape"]
        stride, = attrs["strides"]
        pad, end_pad = attrs["pads"]
        if pad != end_pad or kernel != 2 * stride or expanded != length * stride:
            raise ValueError(f"Unsupported ConvTranspose padding or geometry for {node.name}")
        layers.append(dict(source=node.name, cin=cin, cout=cout, length=length,
                           kernel=kernel, stride=stride, pad=pad))
    return layers, counts


def phase_weights(weight, bias, stride, pad):
    """Pack y[t*stride+phase] as channels of a three-tap ordinary convolution."""
    cin, cout, kernel = weight.shape
    packed = np.zeros((cout, stride, cin, 1, 3), dtype=weight.dtype)
    for phase in range(stride):
        for index in range(3):
            tap = phase + pad + (1 - index) * stride
            if 0 <= tap < kernel:
                packed[:, phase, :, 0, index] = weight[:, :, tap].T
    return packed.reshape(cout * stride, cin, 1, 3), np.repeat(bias, stride)


def make_graph(case, variant, layer, weight, bias, halo=False):
    cin, cout, length, kernel, stride, pad = (
        layer[key] for key in ("cin", "cout", "length", "kernel", "stride", "pad"))
    input_shape = [1, cin, length]
    output_shape = [1, cout, length * stride]
    if variant != "rank3":
        input_shape.insert(2, 1)
        output_shape.insert(2, 1)
    if halo:
        input_shape[-1] += 2

    def make(kind, name, inputs, output, **kwargs):
        return helper.make_node(kind, inputs, [output], name=name, **kwargs)

    if variant == "rank3":
        nodes = [make("ConvTranspose", case, ["x", "weight", "bias"], "y",
                      kernel_shape=[kernel], strides=[stride], pads=[pad, pad])]
    elif variant == "rank4":
        weight = weight[:, :, None, :]
        nodes = [make("ConvTranspose", case, ["x", "weight", "bias"], "y",
                      kernel_shape=[1, kernel], strides=[1, stride], pads=[0, pad, 0, pad])]
    else:
        weight, bias = phase_weights(weight, bias, stride, pad)
        nodes = [
            make("Conv", "phase_conv", ["x", "weight", "bias"], "phases",
                 kernel_shape=[1, 3], pads=[0, 0, 0, 0] if halo else [0, 1, 0, 1]),
            make("Reshape", "separate_phase", ["phases", "phases_shape"], "phase_view"),
            make("Transpose", "interleave_phase", ["phase_view"], "ordered", perm=[0, 1, 3, 2]),
            make("Reshape", "expand_time", ["ordered", "expanded_shape"], "y"),
        ]
    constants = [numpy_helper.from_array(arr, name) for name, arr in (("weight", weight), ("bias", bias))]
    if variant == "phase":
        constants.extend([
            numpy_helper.from_array(np.array([1, cout, stride, length], dtype=np.int64), "phases_shape"),
            numpy_helper.from_array(np.array(output_shape, dtype=np.int64), "expanded_shape"),
        ])
    graph = helper.make_graph(
        nodes, case,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)],
        constants,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 11)], ir_version=7)
    onnx.checker.check_model(model)
    return model, input_shape, output_shape


def sample(layer, index):
    """Generate dense periodic fixtures so the portable-OM pack compresses well."""
    if layer["cin"] % 8 or layer["cout"] % 8:
        raise ValueError("Periodic fixture requires channels divisible by 8")
    rng = np.random.default_rng(7021 + index)
    tile = rng.integers(-4, 5, (8, 8, layer["kernel"]), dtype=np.int8).astype(np.float32)
    weight = np.tile(tile * (2.0 ** -12), (layer["cin"] // 8, layer["cout"] // 8, 1))
    bias = np.tile(rng.integers(-8, 9, 8).astype(np.float32) / 128, layer["cout"] // 8)
    input_tile = rng.integers(-8, 9, (8, 16)).astype(np.float32) / 16
    activation = np.tile(input_tile, (layer["cin"] // 8, (layer["length"] + 15) // 16))
    return weight, bias, np.ascontiguousarray(activation[None, :, :layer["length"]], dtype="<f4")


def reference(layer, weight, bias, activation):
    # Fixtures repeat input and weight every 8 channels. Collapse repeated
    # channels for NumPy scatter-add, independently of the ONNX rewrites.
    output = np.broadcast_to(bias[:8, None], (8, layer["length"] * layer["stride"])).copy()
    for tap in range(layer["kernel"]):
        times = np.arange(layer["length"]) * layer["stride"] + tap - layer["pad"]
        keep = (times >= 0) & (times < output.shape[1])
        values = (weight[:8, :8, tap].T @ activation[0, :8, :]) * (layer["cin"] // 8)
        output[:, times[keep]] += values[:, keep]
    return np.ascontiguousarray(np.tile(output[None], (1, layer["cout"] // 8, 1)), dtype="<f4")


def fixture(directory, case, model, input_shape, output_shape, layer, activation, expected):
    model_path = directory / f"{case}.onnx"
    onnx.save(model, model_path)
    files = [model_path]
    if expected is not None:
        input_path, reference_path = (directory / f"{case}-{kind}.f32" for kind in ("input", "reference"))
        activation.tofile(input_path)
        expected.tofile(reference_path)
        files.extend([input_path, reference_path])
    return dict(id=case, inputName="x", outputName="y", inputShape=input_shape,
                outputShape=output_shape, attributes=layer,
                operators=[node.op_type for node in model.graph.node],
                sha256={path.name: sha(path) for path in files})


def prepare(source, directory, models_only, variants):
    directory.mkdir(parents=True)
    layers, counts = geometries(source)
    layers.append(dict(source="small-control", cin=16, cout=16, length=32, kernel=4, stride=2, pad=1))
    cases = []
    for index, layer in enumerate(layers, 1):
        weight, bias, activation = sample(layer, index)
        expected = None if models_only else reference(layer, weight, bias, activation)
        label = "control" if layer["source"] == "small-control" else f"layer-{index}"
        for variant in variants:
            case = f"deconv-{label}-{variant}"
            model, input_shape, output_shape = make_graph(case, variant, layer, weight, bias)
            cases.append(fixture(directory, case, model, input_shape, output_shape, layer, activation, expected))
    write(directory / "fixtures.json", dict(
        scope="Synthetic dense periodic weights, original public VAE ConvTranspose geometry, independent FP32 reference",
        graphOperatorCounts=counts, cases=cases,
    ))


def prepare_last_layer_tiles(source, directory, models_only, tile_frames):
    directory.mkdir(parents=True)
    layers, counts = geometries(source)
    last = layers[-1]
    if tile_frames <= 0 or last["length"] % tile_frames != 0:
        raise ValueError("Tile length must be a positive divisor of the full input length")
    weight, bias, activation = sample(last, len(layers))
    starts = range(0, last["length"], tile_frames)
    scales = (1.0, -0.5, 1.5, -0.75)
    for index, start in enumerate(starts):
        activation[..., start:start + tile_frames] *= scales[index % len(scales)]
    expected = None if models_only else reference(last, weight, bias, activation)
    padded = np.pad(activation, ((0, 0), (0, 0), (1, 1)))
    stride = last["stride"]
    cases = []
    for number, start in enumerate(starts, 1):
        layer = dict(last, length=tile_frames, inputHalo=1, coreStart=start, fullInputLength=last["length"])
        case = f"deconv-layer-{len(layers)}-tile-{number}"
        model, input_shape, output_shape = make_graph(case, "phase", layer, weight, bias, halo=True)
        tile = padded[..., start:start + tile_frames + 2]
        crop = None if expected is None else expected[..., start * stride:(start + tile_frames) * stride]
        cases.append(fixture(directory, case, model, input_shape, output_shape, layer, tile, crop))
    write(directory / "fixtures.json", dict(
        scope="Last ConvTranspose with original input sliced into tiles, one halo sample on each side, full direct reference cropped per tile",
        graphOperatorCounts=counts, cases=cases,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--models-only", action="store_true", help="For the OMG conversion host")
    parser.add_argument("--variant", choices=("rank3", "rank4", "phase"), action="append")
    parser.add_argument("--last-layer-tile-frames", type=int)
    args = parser.parse_args()
    if args.last_layer_tile_frames is None:
        prepare(args.source, args.directory, args.models_only, args.variant or ("rank3", "rank4", "phase"))
    else:
        prepare_last_layer_tiles(args.source, args.directory, args.models_only, args.last_layer_tile_frames)
