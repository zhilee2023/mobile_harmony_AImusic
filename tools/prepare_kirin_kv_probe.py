"""Generate bounded Decode attention/KV fixtures for the Kirin NNRT probe."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from benchmark_kirin_cann import write


WIDTH = 64
STEPS = 24
PREFIXES = (56, 500)
CAPACITIES = (64, 128, 512, 1024)


def export_graph(capacity, mode):
    nodes, constants = [], []

    def const(name, values, dtype=np.int64):
        constants.append(numpy_helper.from_array(np.asarray(values, dtype=dtype), name))
        return name

    def op(kind, inputs, name, **attrs):
        nodes.append(helper.make_node(kind, inputs, [name], name=name, **attrs))
        return name

    def time_slice(start, end, name):
        return op("Slice", ["x", const(name + "-start", [start]), const(name + "-end", [end]), axis], name)

    axis = const("time-axis", [3])
    q = time_slice(0, 1, "query")
    k = time_slice(1, capacity + 1, "key-cache")
    v = time_slice(capacity + 1, 2 * capacity + 1, "value-cache")
    bias = time_slice(2 * capacity + 1, 3 * capacity + 1, "bias")
    bias = op("Slice", [bias, const("lane-start", [0]), const("lane-end", [1]), const("lane-axis", [1])],
              "attention-bias")
    input_width = 3 * capacity + 1
    if mode != "host":
        fresh_k = time_slice(input_width, input_width + 1, "fresh-key")
        fresh_v = time_slice(input_width + 1, input_width + 2, "fresh-value")
        if mode.startswith("scatter"):
            index_float = time_slice(input_width + 2, input_width + 3, "index-float")
            if mode == "scatter-nd":
                index_float = op("Slice", [index_float, "lane-start", "lane-end", "lane-axis"], "one-index")
                flat = op("Reshape", [index_float, const("index-shape", [1, 1])], "flat-index")
                index = op("Cast", [flat], "index", to=TensorProto.INT64)
                time_major = const("shape-time-major", [1, capacity, 1, WIDTH])
                cache_shape = const("shape-cache", [capacity, WIDTH])
                fresh_shape = const("shape-fresh", [1, WIDTH])

                def update(cache, fresh, label):
                    transposed = op("Transpose", [cache], label + "-transposed", perm=[0, 3, 2, 1])
                    matrix = op("Reshape", [transposed, cache_shape], label + "-scatter-matrix")
                    fresh_row = op("Reshape", [fresh, fresh_shape], label + "-fresh-row")
                    updated = op("ScatterND", [matrix, index, fresh_row], label + "-scatter")
                    packed = op("Reshape", [updated, time_major], label + "-packed")
                    return op("Transpose", [packed], "updated-" + label, perm=[0, 3, 2, 1])
            else:
                index = op("Cast", [index_float], "index", to=TensorProto.INT32)

                def update(cache, fresh, label):
                    half = mode == "scatter-fp16"
                    fixed = mode == "scatter-int32"
                    if half:
                        cache = op("Cast", [cache], label + "-half-cache", to=TensorProto.FLOAT16)
                        fresh = op("Cast", [fresh], label + "-half-update", to=TensorProto.FLOAT16)
                    if fixed:
                        scale = const(label + "-fixed-scale", [16384.0], np.float32)
                        cache = op("Mul", [cache, scale], label + "-scaled-cache")
                        fresh = op("Mul", [fresh, scale], label + "-scaled-update")
                        cache = op("Cast", [cache], label + "-integer-cache", to=TensorProto.INT32)
                        fresh = op("Cast", [fresh], label + "-integer-update", to=TensorProto.INT32)
                    updated = op("ScatterElements", [cache, index, fresh], label + "-scatter", axis=3)
                    if fixed:
                        restored = op("Cast", [updated], label + "-float", to=TensorProto.FLOAT)
                        return op("Mul", [restored, const(label + "-fixed-inverse", [1/16384], np.float32)],
                                  "updated-" + label)
                    if half:
                        return op("Cast", [updated], "updated-" + label, to=TensorProto.FLOAT)
                    return updated
            k, v = update(k, fresh_k, "key"), update(v, fresh_v, "value")
            input_width += 3
        else:
            mask = time_slice(input_width + 2, input_width + 2 + capacity, "write-mask")
            keep = op("Sub", [const("one", [1.0], np.float32), mask], "keep-mask")

            def update(cache, fresh, label):
                kept = op("Mul", [cache, keep], "kept-" + label)
                inserted = op("Mul", [fresh, mask], "inserted-" + label)
                return op("Add", [kept, inserted], "updated-" + label)

            k, v = update(k, fresh_k, "key"), update(v, fresh_v, "value")
            input_width += 2 + capacity
    q_row = op("Transpose", [q], "query-row", perm=[0, 2, 3, 1])
    key_matrix = op("Transpose", [k], "key-matrix", perm=[0, 2, 1, 3])
    logits = op("MatMul", [q_row, key_matrix], "dot")
    logits = op("Mul", [logits, const("scale", [WIDTH ** -0.5], np.float32)], "scaled")
    logits = op("Add", [logits, bias], "masked")
    weights = op("Softmax", [logits], "weights", axis=3)
    value_matrix = op("Transpose", [v], "value-matrix", perm=[0, 2, 3, 1])
    context = op("MatMul", [weights, value_matrix], "context-row")
    output = "y" if mode == "host" else "context"
    op("Transpose", [context], output, perm=[0, 3, 1, 2])
    if mode != "host":
        op("Concat", ["context", k, v], "y", axis=3)
    output_width = 1 if mode == "host" else 2 * capacity + 1
    name = f"kv-{mode}-{capacity}"
    input_shape = [1, WIDTH, 1, input_width]
    output_shape = [1, WIDTH, 1, output_width]
    graph = helper.make_graph(nodes, name, [helper.make_tensor_value_info("x", TensorProto.FLOAT, input_shape)],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)], constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=7)
    return name, model, input_shape, output_shape


def packed_input(q, k, v, position, capacity, mode):
    bias = np.zeros((WIDTH, capacity), np.float32)
    bias[:, position + 1:] = -10000
    old = position + 1 if mode == "host" else position
    key = np.zeros((WIDTH, capacity), np.float32)
    value = np.zeros_like(key)
    key[:, :old] = k[:old].T
    value[:, :old] = v[:old].T
    parts = [q[:, None], key, value, bias]
    if mode != "host":
        parts.extend((k[position, :, None], v[position, :, None]))
        if mode.startswith("scatter"):
            parts.append(np.full((WIDTH, 1), position, np.float32))
        else:
            mask = np.zeros((WIDTH, capacity), np.float32)
            mask[:, position] = 1
            parts.append(mask)
    return np.concatenate(parts, axis=1)[None, :, None, :]


def generate(directory, selected_modes):
    directory.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    queries = rng.normal(0, 0.5, (STEPS, WIDTH)).astype("<f4")
    keys, values = rng.normal(0, 0.5, (2, max(PREFIXES)+STEPS, WIDTH)).astype("<f4")
    for name, data in (("q", queries), ("k", keys), ("v", values)):
        data.tofile(directory / (name + ".f32"))
    for prefix in PREFIXES:
        expected = []
        for step, current in enumerate(range(prefix, prefix + STEPS)):
            logits = keys[:current+1].astype(np.float64) @ queries[step].astype(np.float64) * WIDTH**-0.5
            probabilities = np.exp(logits - logits.max())
            expected.append((probabilities / probabilities.sum()) @ values[:current+1])
        np.array(expected, dtype="<f4").tofile(directory / f"context-{prefix}.f32")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    cases = []
    cases_by_mode = {"host": CAPACITIES, "scatter": (128, 1024), "mask": (128, 1024),
                     "scatter-fp16": (128, 1024), "scatter-nd": (128, 1024),
                     "scatter-int32": (128, 1024)}
    if len(selected_modes) != len(set(selected_modes)):
        raise ValueError("Choose unique modes")
    for mode in selected_modes or cases_by_mode:
        caps = cases_by_mode[mode]
        for capacity in caps:
            name, model, inp, out = export_graph(capacity, mode)
            onnx.checker.check_model(model)
            target = directory / (name + ".onnx")
            onnx.save(model, target)
            prefix = PREFIXES[0] if capacity <= 128 else PREFIXES[1]
            ref = np.fromfile(directory / f"context-{prefix}.f32", dtype="<f4").reshape(STEPS, WIDTH)[0]
            s = ort.InferenceSession(str(target), opts, providers=["CPUExecutionProvider"])
            result, = s.run(None, {"x": packed_input(queries[0], keys, values, prefix, capacity, mode)})
            atol = 1e-4 if mode in ("scatter-fp16", "scatter-int32") else 1e-6
            np.testing.assert_allclose(result[0, :, 0, 0], ref, rtol=1e-5, atol=atol)
            cases.append(dict(id=name, inputName="x", outputName="y", inputShape=inp, outputShape=out,
                              sha256={target.name: hashlib.sha256(target.read_bytes()).hexdigest()}))
    write(directory / "fixtures.json", dict(scope="Synthetic single-head recurrent attention and KV", cases=cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mode", action="append", default=[],
                        choices=("host", "scatter", "mask", "scatter-fp16", "scatter-nd", "scatter-int32"))
    args = parser.parse_args()
    generate(args.directory, args.mode)
