"""Try alternate real-weight 1D convolution implementations on Kirin."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from benchmark_kirin_cann import write
from prepare_kirin_deconv_probe import fixture
from rewrite_kirin_vae_deconv import Rewrite


def partition_output_convs(model, minimum_channels=1024, shard_channels=256, name_prefix=""):
    """Partition dense convolutions along output channels, preserving each dot product."""
    model = onnx.shape_inference.infer_shapes(model)
    graph = model.graph
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in (*graph.input, *graph.output, *graph.value_info)}
    weights = {item.name: item for item in graph.initializer}
    retained, added = [], []
    changed = 0
    for node in graph.node:
        if node.op_type != "Conv" or not node.name.startswith(name_prefix):
            retained.append(node)
            continue
        kernel = weights.get(node.input[1])
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if kernel is None or kernel.dims[0] < minimum_channels or attrs.get("group", 1) != 1:
            retained.append(node)
            continue
        source, output = node.input[0], node.output[0]
        weight = numpy_helper.to_array(kernel)
        bias = numpy_helper.to_array(weights[node.input[2]]) if len(node.input) == 3 else None
        fragment = Rewrite(f"levo_partition_conv_{changed}")
        reshape = weight.ndim == 3
        if reshape:
            n, channels, time = shapes[source]
            source = fragment.shape(source, "input", [n, channels, 1, time])
            weight = weight[:, :, None, :]
            for key, value in tuple(attrs.items()):
                if key in ("kernel_shape", "strides", "dilations"):
                    attrs[key] = [1, *value]
                elif key == "pads":
                    left, right = value
                    attrs[key] = [0, left, 0, right]
        shards = []
        for i, start in enumerate(range(0, weight.shape[0], shard_channels)):
            end = start + shard_channels
            label = f"part{i}"
            part = fragment.tensor(label + "_weight", weight[start:end], weight.dtype)
            inputs = [source, part]
            if bias is not None:
                inputs.append(fragment.tensor(label + "_bias", bias[start:end], bias.dtype))
            shards.append(fragment.op("Conv", label, inputs, **attrs))
        result = fragment.op("Concat", "join", shards, None if reshape else output, axis=1)
        if reshape:
            fragment.shape(result, "result", shapes[output], output)
        retained.extend(fragment.nodes)
        added.extend(fragment.initializers)
        changed += 1
    used = {name for node in retained for name in node.input}
    old = [tensor for tensor in graph.initializer if tensor.name in used]
    del graph.initializer[:]
    graph.initializer.extend(old)
    graph.initializer.extend(added)
    del graph.node[:]
    graph.node.extend(retained)
    onnx.checker.check_model(model)
    return model, changed


def make_model(name, variant, weight, bias, length, left, right, partitions):
    cout, cin, kernel = weight.shape
    data_shape, out_shape = [1, cin, 1, length], [1, cout, 1, length]
    graph = Rewrite(name.replace("-", "_"))

    def array(label, value):
        return graph.tensor(label, value, np.int64)

    def sliced(source, label, axis, start, end):
        bounds = [array(label + "_lo", [start]), array(label + "_hi", [end]), array(label + "_axis", [axis])]
        return graph.op("Slice", label, [source, *bounds])

    def convolve(label, data, unpacked, offset=None):
        weight_name = graph.tensor(label + "_weights", unpacked[:, :, None, :], np.float32)
        parameters = [data, weight_name]
        if offset is not None:
            parameters.append(graph.tensor(label + "_bias", offset, np.float32))
        return graph.op("Conv", label, parameters, kernel_shape=[1, kernel], pads=[0, left, 0, right])

    if variant in ("split-output", "split-output-nhwc"):
        width = cout // partitions
        shards = [convolve(f"out{idx}", "x", weight[lo:lo + width], bias[lo:lo + width])
                  for idx, lo in enumerate(range(0, cout, width))]
        result = graph.op("Concat", "join_channels", shards, "y" if variant == "split-output" else None, axis=1)
    elif variant == "output-nhwc":
        result = convolve("direct", "x", weight, bias)
    elif variant == "split-input":
        width = cin // partitions
        shards = []
        for idx, lo in enumerate(range(0, cin, width)):
            data = sliced("x", f"select_in{idx}", 1, lo, lo + width)
            shards.append(convolve(f"in{idx}", data, weight[:, lo:lo + width], bias if idx == 0 else None))
        while len(shards) > 1:
            shards = [
                graph.op("Add", f"sum_{len(shards)}_{idx}", shards[idx:idx + 2])
                for idx in range(0, len(shards), 2)
            ]
        graph.op("Identity", "sum_result", shards, "y")
    else:
        packed = "x"
        if kernel > 1:
            pads = array("pads", [0, 0, 0, left, 0, 0, 0, right])
            padded = graph.op("Pad", "pad", ["x", pads], mode="constant")
            taps = [sliced(padded, f"tap{t}", 3, t, t + length) for t in range(kernel)]
            packed = graph.op("Concat", "im2col", taps, axis=1)
        matrix = graph.shape(packed, "flatten", [kernel * cin, length])
        matrix = graph.op("Transpose", "time_first", [matrix], perm=[1, 0])
        permuted = np.ascontiguousarray(weight.transpose(2, 1, 0).reshape(kernel * cin, cout))
        weight_name = graph.tensor("linear_weight", permuted, np.float32)
        output = graph.op("MatMul", "linear", [matrix, weight_name])
        bias_name = graph.tensor("linear_bias", bias, np.float32)
        output = graph.op("Add", "add_bias", [output, bias_name])
        output = graph.op("Transpose", "channels_first", [output], perm=[1, 0])
        graph.shape(output, "restore", out_shape, "y")

    if variant.endswith("-nhwc"):
        graph.op("Transpose", "time_major_output", [result], "y", perm=[0, 3, 2, 1])
        out_shape = [1, length, 1, cout]

    value = helper.make_graph(graph.nodes, name, [helper.make_tensor_value_info("x", TensorProto.FLOAT, data_shape)],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, out_shape)], graph.initializers)
    onnx_model = helper.make_model(value, opset_imports=[helper.make_opsetid("", 11)], ir_version=7)
    onnx.checker.check_model(onnx_model)
    return onnx_model, data_shape, out_shape


def prepare(source, destination, models_only, output_layout_only=False):
    destination.mkdir(parents=True)
    if not models_only:
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
    rows, parity = [], {}
    partitions = 4
    for kernel in (7, 1):
        name = f"residual-isolate-k{kernel}"
        original = onnx.load(source / f"{name}.onnx")
        node, = original.graph.node
        tensors = {value.name: value for value in original.graph.initializer}
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        weight, bias = (numpy_helper.to_array(tensors[x]) for x in node.input[1:])
        _, length = original.graph.input[0].type.tensor_type.shape.dim[-2:]
        if (node.op_type != "Conv" or attrs["group"] != 1 or attrs["strides"] != [1] or
                attrs["dilations"] != [1] or sum(attrs["pads"]) != kernel - 1 or
                min(weight.shape[:2]) < partitions or any(size % partitions for size in weight.shape[:2])):
            raise ValueError("Unexpected residual convolution geometry")
        activation = reference = None
        if not models_only:
            activation = np.fromfile(source / f"{name}-input.f32", dtype="<f4")
            reference = np.fromfile(source / f"{name}-reference.f32", dtype="<f4")
        variants = ("output-nhwc", "split-output-nhwc") if output_layout_only else (
            "split-output", "split-input", "matmul")
        for variant in variants:
            case = f"real-k{kernel}-{variant}"
            model, data_shape, out_shape = make_model(case, variant, weight, bias, length.dim_value,
                                                      *attrs["pads"], partitions)
            expected = reference
            if reference is not None and variant.endswith("-nhwc"):
                expected = reference.reshape(weight.shape[0], length.dim_value).T.copy().reshape(-1)
            rows.append(fixture(destination, case, model, data_shape, out_shape,
                                 dict(variant=variant, source=name, partitions=partitions),
                                 activation, expected))
            if not models_only:
                session = ort.InferenceSession(str(destination / f"{case}.onnx"), options, providers=["CPUExecutionProvider"])
                y, = session.run(None, {"x": activation.reshape(data_shape)})
                error = float(np.linalg.norm(y.reshape(-1).astype("f8") - expected) /
                              np.linalg.norm(expected.astype("f8")))
                if not np.isfinite(error) or error > 1e-4:
                    raise ValueError(f"{case} does not match the original source, L2={error}")
                parity[case] = error
    write(destination / "fixtures.json", dict(
        scope="Real residual K7/K1, four-way convolution partitioning or im2col and MatMul", cases=rows))
    if parity:
        write(destination / "ort-parity.json", parity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--models-only", action="store_true")
    parser.add_argument("--output-layout-only", action="store_true")
    args = parser.parse_args()
    prepare(args.source, args.destination, args.models_only, args.output_layout_only)
