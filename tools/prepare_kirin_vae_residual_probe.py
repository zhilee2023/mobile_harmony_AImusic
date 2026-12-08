"""Split the first real public VAE residual block into validated NNRT fixtures."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference
from onnx.utils import Extractor

from benchmark_kirin_cann import write
from prepare_kirin_vae_conv_probe import partition_output_convs
from prepare_kirin_deconv_probe import fixture
from prepare_kirin_vae_stages import reference_tensors
from rewrite_kirin_vae_deconv import Rewrite


RESIDUAL = "/layers/layers.1/layers/layers.2"
STEPS = (
    ("snake-a", f"{RESIDUAL}/layers/layers.0/Add_1"),
    ("k7", f"{RESIDUAL}/layers/layers.1/Conv"),
    ("snake-b", f"{RESIDUAL}/layers/layers.2/Add_1"),
    ("k1", f"{RESIDUAL}/layers/layers.3/Conv"),
    ("skip-add", f"{RESIDUAL}/Add"),
)
ORIGINAL_ACTIVATION = "/layers/layers.1/layers/layers.1/ConvTranspose_output_0"


def conv2d(model):
    graph = model.graph
    values = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in (*graph.input, *graph.value_info, *graph.output)}
    weights = {t.name: t for t in graph.initializer}
    nodes, added = [], []
    for index, node in enumerate(graph.node):
        if node.op_type != "Conv" or len(weights[node.input[1]].dims) != 3:
            nodes.append(node)
            continue
        source, kernel, bias = node.input
        shape = values[source]
        target = node.output[0]
        if len(shape) != 3 or min(shape) <= 0:
            raise ValueError(f"Unknown 1D convolution shape for {node.name}")
        frag = Rewrite(f"audio_conv2d_{index}")
        weight = numpy_helper.to_array(weights[kernel])
        packed = frag.tensor("weight", weight[:, :, None, :], weight.dtype)
        conv_in = frag.shape(source, "input", [shape[0], shape[1], 1, shape[2]])
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        for key in ("kernel_shape", "strides", "dilations"):
            if key in attrs:
                attrs[key] = [1, *attrs[key]]
        left, right = attrs["pads"]
        attrs["pads"] = [0, left, 0, right]
        convolved = frag.op("Conv", "conv", [conv_in, packed, bias], **attrs)
        frag.shape(convolved, "output", values[target], target)
        nodes.extend(frag.nodes)
        added.extend(frag.initializers)
    used = {name for node in nodes for name in node.input}
    retained = [tensor for tensor in graph.initializer if tensor.name in used]
    del graph.initializer[:]
    graph.initializer.extend(retained)
    graph.initializer.extend(added)
    del graph.node[:]
    graph.node.extend(nodes)
    return model


def canonical4d(model):
    """Keep the entire residual in [N,C,1,T] across both activations and convolutions."""
    graph = model.graph
    aliases, nodes = {}, []
    weights = {item.name: item for item in graph.initializer}
    for node in graph.node:
        for index, name in enumerate(node.input):
            node.input[index] = aliases.get(name, name)
        if node.op_type == "Reshape":
            if not node.name.startswith("levo_channel_mul"):
                raise ValueError(f"Unexpected reshape in the residual: {node.name}")
            aliases[node.output[0]] = node.input[0]
            continue
        if node.op_type == "Conv":
            kernel = weights[node.input[1]]
            if len(kernel.dims) == 3:
                data = numpy_helper.to_array(kernel)
                kernel.CopyFrom(numpy_helper.from_array(data[:, :, None, :], kernel.name))
                attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
                for key in ("kernel_shape", "strides", "dilations"):
                    if key in attrs:
                        attrs[key] = [1, *attrs[key]]
                left, right = attrs["pads"]
                attrs["pads"] = [0, left, 0, right]
                node.CopyFrom(helper.make_node("Conv", list(node.input), list(node.output),
                                              name=node.name, **attrs))
        nodes.append(node)
    output = graph.output[0]
    if output.name in aliases:
        nodes.append(helper.make_node("Identity", [aliases[output.name]], [output.name]))
    used = {name for node in nodes for name in node.input}
    retained = [tensor for tensor in graph.initializer if tensor.name in used]
    del graph.initializer[:]
    graph.initializer.extend(retained)
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]
    for value in (*graph.input, *graph.output):
        dims = value.type.tensor_type.shape.dim
        if len(dims) != 3:
            raise ValueError(f"Unexpected residual boundary rank: {value.name}")
        width = dims[2].dim_value
        dims[2].dim_value = 1
        dims.add().dim_value = width
    return model


def add_model(shape):
    n, channels, width = shape
    frag = Rewrite("residual_pair")
    slices = []
    for index in range(2):
        start = frag.tensor(f"start{index}", [index], np.int64)
        stop = frag.tensor(f"end{index}", [index + 1], np.int64)
        axis = frag.tensor(f"axis{index}", [0], np.int64)
        slices.append(frag.op("Slice", f"operand{index}", ["x", start, stop, axis]))
    frag.op("Add", "skip", slices, "y")
    graph = helper.make_graph(frag.nodes, "residual-add", [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [2 * n, channels, 1, width]),
    ], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [n, channels, 1, width])], frag.initializers)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=7)


def prepare(residual_path, output, original_path=None, latent=None, layout_only=False,
            partitioned_block_only=False):
    output.mkdir(parents=True)
    rewritten = shape_inference.infer_shapes(onnx.load(residual_path))
    extractor = Extractor(rewritten)
    outputs = {node.name: node.output[0] for node in rewritten.graph.node}
    shape = [d.dim_value for d in rewritten.graph.input[0].type.tensor_type.shape.dim]
    reference_names = {
        name: node + "_output_0" if name == "skip-add" else outputs[node] for name, node in STEPS
    }
    refs, options = {}, None
    if original_path is not None:
        refs, options = reference_tensors(
            original_path, latent, [dict(entry=ORIGINAL_ACTIVATION, exit=value)
                                    for value in reference_names.values()], output)

    cases, parity = [], {}
    previous_model, previous_ref = "x", ORIGINAL_ACTIVATION

    def add_case(name, graph, source, target, operands=None):
        onnx.checker.check_model(graph)
        data = expected = None
        if refs:
            data = refs[source] if operands is None else np.concatenate([refs[v] for v in operands], axis=0)
            expected = refs[target]
        in_shape, out_shape = ([dim.dim_value for dim in value.type.tensor_type.shape.dim]
                               for value in (graph.graph.input[0], graph.graph.output[0]))
        if data is not None:
            data = np.ascontiguousarray(data.reshape(in_shape), dtype="<f4")
            expected = np.ascontiguousarray(expected.reshape(out_shape), dtype="<f4")
        row = fixture(output, name, graph, in_shape, out_shape, dict(originalInput=source, originalOutput=target),
                      data, expected)
        row["inputName"], row["outputName"] = graph.graph.input[0].name, graph.graph.output[0].name
        cases.append(row)
        if refs:
            import onnxruntime as ort
            session = ort.InferenceSession(str(output / f"{name}.onnx"), options, providers=["CPUExecutionProvider"])
            got, = session.run(None, {row["inputName"]: data})
            error = float(np.linalg.norm(got.astype("f8") - expected) / np.linalg.norm(expected.astype("f8")))
            if not np.isfinite(error) or error > 1e-4:
                raise ValueError(f"{name} does not match the original source, L2={error}")
            parity[name] = error

    for step, node in STEPS:
        actual, ref = outputs[node], reference_names[step]
        cumulative = extractor.extract_model(["x"], [actual])
        if partitioned_block_only:
            if step == "skip-add":
                candidate, count = partition_output_convs(canonical4d(cumulative))
                if count != 2:
                    raise ValueError("Expected the K7 and K1 to be split")
                add_case("residual-partitioned-convs", candidate, ORIGINAL_ACTIVATION, ref)
            continue
        if layout_only:
            if step in ("snake-a", "k7", "skip-add"):
                add_case(f"residual-canonical4d-through-{step}", canonical4d(cumulative),
                         ORIGINAL_ACTIVATION, ref)
            continue
        add_case(f"residual-through-{step}", cumulative, ORIGINAL_ACTIVATION, ref)
        if step in ("k7", "k1", "snake-b"):
            isolated = extractor.extract_model([previous_model], [actual])
            add_case(f"residual-isolate-{step}", isolated, previous_ref, ref)
            if step in ("k7", "k1"):
                add_case(f"residual-isolate-{step}-2d", conv2d(isolated), previous_ref, ref)
        if step == "skip-add":
            add_case("residual-isolate-skip-add", add_model(shape), ORIGINAL_ACTIVATION, ref,
                     operands=(previous_ref, ORIGINAL_ACTIVATION))
            add_case("residual-full-convs-2d", conv2d(cumulative), ORIGINAL_ACTIVATION, ref)
        previous_model, previous_ref = actual, ref
    write(output / "fixtures.json", dict(scope="First real public VAE residual block and equivalent singleton-height Conv2D", cases=cases))
    if parity:
        write(output / "ort-parity.json", parity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("residual", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--latent", type=Path)
    parser.add_argument("--layout-only", action="store_true")
    parser.add_argument("--partitioned-block-only", action="store_true")
    args = parser.parse_args()
    if (args.original is None) != (args.latent is None):
        parser.error("--original and --latent must be supplied together")
    if args.layout_only and args.partitioned_block_only:
        parser.error("Select a single probe subset")
    prepare(args.residual, args.output, args.original, args.latent, args.layout_only, args.partitioned_block_only)
