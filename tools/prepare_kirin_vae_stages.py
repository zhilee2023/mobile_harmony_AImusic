"""Prepare real-weight, halo-tiled upsampling stages from public VAE64."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference
from onnx.utils import Extractor

from benchmark_kirin_cann import write
from prepare_kirin_vae_conv_probe import partition_output_convs
from prepare_kirin_deconv_probe import fixture
from rewrite_kirin_vae_deconv import Rewrite


def stages(model):
    index = [i for i, node in enumerate(model.graph.node) if node.op_type == "ConvTranspose"]
    if len(index) != 5:
        raise ValueError("Expected five public VAE upsampling stages")
    values = {v.name: v for v in (*model.graph.value_info, *model.graph.input, *model.graph.output)}
    defs = []
    for number, core in ((4, 3840), (5, 7680)):
        begin = index[number - 1]
        end = index[number] if number < len(index) else len(model.graph.node)
        body = list(model.graph.node[begin:end])
        entry = body[0].input[0]
        exit = model.graph.node[end].input[0] if end < len(model.graph.node) else model.graph.output[0].name
        # The next upsampler's input is preceded by pointwise Snake nodes.
        # They add no receptive field, so the same padding bound still applies.
        stride, = next(helper.get_attribute_value(a) for a in body[0].attribute if a.name == "strides")
        output_radius = sum(helper.get_attribute_value(a)[0]
                            for node in body if node.op_type == "Conv"
                            for a in node.attribute if a.name == "pads")
        halo = (output_radius + stride - 1) // stride + 1
        halo = ((halo + 3) // 4) * 4
        dims = [d.dim_value for d in values[entry].type.tensor_type.shape.dim]
        if len(dims) != 3 or dims[0] != 1 or dims[-1] <= 0 or dims[-1] % core:
            raise ValueError(f"Unsupported tile geometry for stage {number}: {dims}")
        defs.append(dict(number=number, entry=entry, exit=exit, core=core,
                         inputWidth=dims[-1], stride=stride, inputHalo=halo))
    return defs


def reference_tensors(original_path, latent_path, specs, output_directory):
    import onnxruntime as ort

    original = shape_inference.infer_shapes(onnx.load(original_path))
    endpoints = list(dict.fromkeys(v for info in specs for v in (info["entry"], info["exit"])))
    output_names = {v.name for v in original.graph.output}
    original.graph.output.extend(v for v in original.graph.value_info
                                 if v.name in endpoints and v.name not in output_names)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.log_severity_level = 3
    with TemporaryDirectory(dir=output_directory) as temp:
        ref = Path(temp) / "original-with-checkpoints.onnx"
        onnx.save(original, ref)
        del original
        session = ort.InferenceSession(str(ref), opts, providers=["CPUExecutionProvider"])
        inp = session.get_inputs()[0]
        latent = np.fromfile(latent_path, dtype="<f4").reshape(inp.shape)
        tensors = session.run(endpoints, {inp.name: latent})
    return dict(zip(endpoints, tensors)), opts


def stage_tile(extractor, spec, start, stop):
    model = extractor.extract_model([spec["entry"]], [spec["exit"]])
    graph = model.graph
    upsample, = [node for node in graph.node if node.op_type == "ConvTranspose"]
    source_nodes = list(graph.node)
    weights = {tensor.name: tensor for tensor in graph.initializer}
    spec_width = spec["inputWidth"]
    halo = spec["inputHalo"]
    tile_start, tile_stop = max(0, start - halo), min(spec_width, stop + halo)
    width = tile_stop - tile_start
    stride = spec["stride"]
    graph.input[0].type.tensor_type.shape.dim[2].dim_value = width
    del graph.value_info[:]
    fragment = Rewrite(f"levo_stage{spec['number']}_phase")
    weight, bias = (numpy_helper.to_array(weights[name]) for name in upsample.input[1:])
    attrs = {a.name: helper.get_attribute_value(a) for a in upsample.attribute}
    if attrs["pads"] != [stride // 2] * 2 or attrs["dilations"] != [1] or attrs["group"] != 1:
        raise ValueError("Unexpected source deconvolution attributes")
    fragment.deconvolution(upsample, weight, bias, width, stride, attrs["pads"][0], None)
    position = next(i for i, node in enumerate(source_nodes) if node.op_type == "ConvTranspose")
    source_nodes[position:position + 1] = fragment.nodes
    crop = Rewrite(f"levo_stage{spec['number']}_crop")
    offset = (start - tile_start) * stride
    crop.slice(spec["exit"], "valid", offset, offset + (stop - start) * stride)
    crop.nodes[-1].output[0] = "y"
    source_nodes.extend(crop.nodes)
    for node in source_nodes:
        for index, name in enumerate(node.input):
            if name == spec["entry"]:
                node.input[index] = "x"
    graph.input[0].name = "x"
    used = {name for node in source_nodes for name in node.input}
    retained = [tensor for tensor in graph.initializer if tensor.name in used]
    del graph.initializer[:]
    graph.initializer.extend(retained)
    graph.initializer.extend(fragment.initializers)
    graph.initializer.extend(crop.initializers)
    del graph.node[:]
    graph.node.extend(source_nodes)
    channels = graph.output[0].type.tensor_type.shape.dim[1].dim_value
    output_shape = [1, channels, (stop - start) * stride]
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape))
    onnx.checker.check_model(model)
    input_shape = [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim]
    return model, input_shape, output_shape, tile_start, tile_stop


def replace_channel_mul(model):
    model = shape_inference.infer_shapes(model)
    graph = model.graph
    shapes = {v.name: [dim.dim_value for dim in v.type.tensor_type.shape.dim]
              for v in (*graph.input, *graph.value_info, *graph.output)}
    constants = {tensor.name: tensor for tensor in graph.initializer}
    constants.update({
        node.output[0]: helper.get_attribute_value(attribute)
        for node in graph.node if node.op_type == "Constant"
        for attribute in node.attribute if attribute.name == "value"
    })
    changed, nodes = 0, []
    for node in graph.node:
        if node.op_type != "Mul" or node.domain:
            nodes.append(node)
            continue
        replacement = None
        for index, name in enumerate(node.input):
            value = constants.get(name)
            if value is None:
                continue
            source = node.input[1 - index]
            shape = shapes.get(source, [])
            if len(shape) == 3 and shape[0] == 1 and shape[-1] > 1 and shape[1] > 1:
                if list(value.dims) == [1, shape[1], 1] and value.data_type == TensorProto.FLOAT:
                    replacement = source, shape, numpy_helper.to_array(value)
                    break
        if replacement is None:
            nodes.append(node)
            continue
        source, shape, scale = replacement
        _, channels, width = shape
        fragment = Rewrite(f"levo_channel_mul{changed}")
        packed = fragment.shape(source, "input", [1, channels, 1, width])
        weights = fragment.tensor("weights", scale.reshape(channels, 1, 1, 1), np.float32)
        result = fragment.op("Conv", "scale", [packed, weights], group=channels, kernel_shape=[1, 1])
        fragment.shape(result, "output", shape, node.output[0])
        graph.initializer.extend(fragment.initializers)
        nodes.extend(fragment.nodes)
        changed += 1
    if not changed:
        raise ValueError("No per-channel Mul could be converted")
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    return model, changed


def prepare(folded_path, output_directory, original_path, latent_path, scale_depthwise, first_tile_only):
    output_directory.mkdir(parents=True)
    folded = shape_inference.infer_shapes(onnx.load(folded_path))
    specs = stages(folded)
    extractor = Extractor(folded)
    tensors, options = ({}, None) if original_path is None else reference_tensors(
        original_path, latent_path, specs, output_directory)
    cases, parity = [], {}
    for spec in specs:
        width, core, stride = (spec[key] for key in ("inputWidth", "core", "stride"))
        starts = (0,) if first_tile_only else range(0, width, core)
        for tile, start in enumerate(starts):
            end = start + core
            model, input_shape, out_shape, read_start, read_end = stage_tile(extractor, spec, start, end)
            scale_count = 0
            if scale_depthwise:
                model, scale_count = replace_channel_mul(model)
            case = f"vae-stage-{spec['number']}-tile-{tile + 1}"
            data = tensors.get(spec["entry"])
            expected = tensors.get(spec["exit"])
            data = None if data is None else data[..., read_start:read_end]
            expected = None if expected is None else expected[..., start * stride:end * stride]
            cases.append(fixture(output_directory, case, model, input_shape, out_shape,
                                 dict(spec, readStart=read_start, readEnd=read_end, coreStart=start,
                                      channelScaleRewrites=scale_count),
                                 data, expected))
            if expected is not None:
                import onnxruntime as ort
                session = ort.InferenceSession(str(output_directory / f"{case}.onnx"), options,
                                               providers=["CPUExecutionProvider"])
                got, = session.run(None, {model.graph.input[0].name: data})
                error = np.linalg.norm(got.astype("f8") - expected) / np.linalg.norm(expected.astype("f8"))
                if not np.isfinite(error) or error > 1e-4:
                    raise ValueError(f"Tile doesn't match untiled source: {case}, relative L2={error}")
                parity[case] = float(error)
    write(output_directory / "fixtures.json", dict(
        scope="Real weights from the public VAE, stages 4 and 5 split with receptive-field halos; independent inputs",
        cases=cases,
    ))
    if parity:
        write(output_directory / "ort-parity.json", parity)


def prepare_prefix(folded_path, rewritten_path, output_directory, original_path, latent_path,
                   last_stage, replace_second, probe, partition_stage_one):
    """Extract an early checkpoint using the integrated rewrites."""
    output_directory.mkdir(parents=True)
    folded = shape_inference.infer_shapes(onnx.load(folded_path))
    deconvolutions = [node for node in folded.graph.node if node.op_type == "ConvTranspose"]
    if probe == "input-conv":
        cut = next(node.output[0] for node in folded.graph.node if node.op_type == "Conv")
    elif probe == "first-snake":
        cut = deconvolutions[0].input[0]
    elif probe == "first-deconv":
        cut = deconvolutions[0].output[0]
    elif probe and probe.startswith("residual-"):
        number = int(probe.rsplit("-", 1)[1]) + 1
        path = f"/layers/layers.1/layers/layers.{number}/Add"
        cut = next(node.output[0] for node in folded.graph.node if node.name == path)
    else:
        cut = deconvolutions[last_stage].input[0]
    intermediate_input = (deconvolutions[0].output[0] if probe and probe.startswith("residual-") else None)
    del folded
    full = shape_inference.infer_shapes(onnx.load(rewritten_path))
    original_input = intermediate_input or full.graph.input[0].name
    prefix = Extractor(full).extract_model([original_input], [cut])
    del full
    if replace_second:
        graph = prefix.graph
        nodes = list(graph.node)
        weights = {t.name: t for t in graph.initializer}
        carried, = [node for node in nodes if node.op_type == "ConvTranspose"]
        value = next(v for v in graph.value_info if v.name == carried.input[0])
        width = value.type.tensor_type.shape.dim[-1].dim_value
        params = {attr.name: helper.get_attribute_value(attr) for attr in carried.attribute}
        weight, bias = (numpy_helper.to_array(weights[name]) for name in carried.input[1:])
        fragment = Rewrite("levo_prefix_phase_deconv2")
        fragment.deconvolution(carried, weight, bias, width, params["strides"][0], params["pads"][0], None)
        index = next(i for i, n in enumerate(nodes) if n.op_type == "ConvTranspose")
        nodes[index:index + 1] = fragment.nodes
        used = {name for node in nodes for name in node.input}
        retained = [tensor for tensor in graph.initializer if tensor.name in used]
        del graph.initializer[:]
        graph.initializer.extend(retained)
        graph.initializer.extend(fragment.initializers)
        del graph.node[:]
        graph.node.extend(nodes)
    count = 0
    if any(node.op_type == "Mul" for node in prefix.graph.node):
        prefix, count = replace_channel_mul(prefix)
    partition_count = 0
    if partition_stage_one:
        prefix, partition_count = partition_output_convs(prefix, name_prefix="/layers/layers.1/")
        if partition_count != 6:
            raise ValueError("Expected six dense convolutions in the first upsampling stage")
    for node in prefix.graph.node:
        for index, name in enumerate(node.input):
            if name in (original_input, cut):
                node.input[index] = "x" if name == original_input else "y"
        for index, name in enumerate(node.output):
            if name == cut:
                node.output[index] = "y"
    prefix.graph.input[0].name = "x"
    prefix.graph.output[0].name = "y"
    onnx.checker.check_model(prefix)
    in_shape, out_shape = ([d.dim_value for d in v.type.tensor_type.shape.dim]
                           for v in (prefix.graph.input[0], prefix.graph.output[0]))
    activation = expected = None
    if original_path is not None:
        reference, options = reference_tensors(
            original_path, latent_path, [dict(entry=intermediate_input or cut, exit=cut)], output_directory)
        expected = reference[cut]
        activation = (reference[intermediate_input] if intermediate_input else
                      np.fromfile(latent_path, dtype="<f4").reshape(in_shape))
    case = f"vae-prefix-{probe}" if probe else f"vae-prefix-1-to-{last_stage}" + ("-phase2" if replace_second else "")
    if partition_stage_one:
        case += "-part1"
    row = fixture(output_directory, case, prefix, in_shape, out_shape,
                  dict(cut=cut, channelScaleRewrites=count, secondDeconvRewritten=replace_second,
                       partitionedConvolutions=partition_count),
                  activation, expected)
    if expected is not None:
        import onnxruntime as ort
        session = ort.InferenceSession(str(output_directory / f"{case}.onnx"), options, providers=["CPUExecutionProvider"])
        got, = session.run(None, {"x": activation})
        relative = np.linalg.norm(got.astype("f8") - expected) / np.linalg.norm(expected.astype("f8"))
        if not np.isfinite(relative) or relative > 1e-4:
            raise ValueError(f"Prefix differs from the original graph: relative L2={relative}")
        write(output_directory / "ort-parity.json", {case: float(relative)})
    write(output_directory / "fixtures.json", dict(
        scope=f"Real public VAE diagnostic prefix, ending at {cut}",
        cases=[row],
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folded", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--latent", type=Path)
    parser.add_argument("--scale-depthwise", action="store_true")
    parser.add_argument("--first-tile-only", action="store_true")
    parser.add_argument("--prefix-source", type=Path, help="Integrated phase ONNX. Export the prefix only.")
    parser.add_argument("--prefix-last-stage", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--prefix-replace-second", action="store_true")
    parser.add_argument("--prefix-probe",
                        choices=("input-conv", "first-snake", "first-deconv",
                                 "residual-1", "residual-2", "residual-3"))
    parser.add_argument("--partition-stage-one", action="store_true")
    args = parser.parse_args()
    if (args.original is None) != (args.latent is None):
        parser.error("--original and --latent must be supplied together")
    if args.prefix_replace_second and (args.prefix_source is None or args.prefix_last_stage < 2 or args.prefix_probe):
        parser.error("--prefix-replace-second requires a prefix containing the second upsampler")
    if args.prefix_probe and args.prefix_source is None:
        parser.error("--prefix-probe requires --prefix-source")
    if args.partition_stage_one and (args.prefix_source is None or args.prefix_probe):
        parser.error("--partition-stage-one requires the complete first upsampling stage")
    if args.prefix_source is None:
        prepare(args.folded, args.output, args.original, args.latent, args.scale_depthwise, args.first_tile_only)
    else:
        prepare_prefix(args.folded, args.prefix_source, args.output, args.original, args.latent,
                       args.prefix_last_stage, args.prefix_replace_second, args.prefix_probe,
                       args.partition_stage_one)
