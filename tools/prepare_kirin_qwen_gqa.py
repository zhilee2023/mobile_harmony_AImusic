"""Export first-layer Qwen3 GQA and O projection with teacher-forced KV fixtures."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper
from safetensors import safe_open
from tokenizers import Tokenizer

from benchmark_kirin_cann import read, sha, write


PREFIXES = (500, 513)
STEPS = 48
CAPACITIES = (512, 640, 1024)
QUERY_HEADS = 16
KV_HEADS = 8
HEAD_DIM = 128
HIDDEN = 1024
GROUP = QUERY_HEADS // KV_HEADS
CHANNELS = KV_HEADS * HEAD_DIM
LONG_STEPS = 3000
LONG_CAPACITIES = (640, 1024, 1536, 2048, 3072, 3584)


def replay(checkpoint, count):
    config = read(checkpoint / "config.json")
    actual = [config[key] for key in ("num_attention_heads", "num_key_value_heads", "head_dim", "hidden_size")]
    if actual != [QUERY_HEADS, KV_HEADS, HEAD_DIM, HIDDEN]:
        raise ValueError("Expected Qwen3-0.6B geometry")
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    verse = (
        "夜色落在江面，远处亮起了灯。沿着旧街缓缓前行，让心里的歌随着风。"
        "把没有说完的话写进信里，等明天的阳光照到窗前。\n"
    )
    token_ids = tokenizer.encode(verse * count, add_special_tokens=False).ids[:count]
    prefix = "model.layers.0."
    eps = config["rms_norm_eps"]

    def norm(x, weight):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight

    with safe_open(checkpoint / "model.safetensors", framework="pt") as source:
        def weight(name):
            return source.get_tensor(prefix + name + ".weight").float()

        table = source.get_slice("model.embed_tokens.weight")
        unique = {i: table[i:i+1].float()[0] for i in set(token_ids)}
        h = norm(torch.stack([unique[i] for i in token_ids]), weight("input_layernorm"))
        qw, kw, vw = (weight("self_attn." + key + "_proj") for key in ("q", "k", "v"))
        query = (h @ qw.T).reshape(count, QUERY_HEADS, HEAD_DIM)
        key = (h @ kw.T).reshape(count, KV_HEADS, HEAD_DIM)
        value = (h @ vw.T).reshape(count, KV_HEADS, HEAD_DIM)
        output = weight("self_attn.o_proj")
        inv = config["rope_theta"] ** (-torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM)
        phase = torch.outer(torch.arange(count).float(), inv)
        phase = torch.cat((phase, phase), dim=-1)[:, None, :]

        def rotate(x):
            first, second = x.chunk(2, dim=-1)
            return x * phase.cos() + torch.cat((-second, first), dim=-1) * phase.sin()

        q_norm, k_norm = (weight("self_attn." + key + "_norm") for key in ("q", "k"))
        query = rotate(norm(query, q_norm))
        key = rotate(norm(key, k_norm))
        coefficients = torch.cat((q_norm, k_norm, phase.cos().flatten(), phase.sin().flatten()))
    return query, key, value, output, h, torch.cat((qw, kw, vw)), coefficients


def graph(capacity, output_weight, stage="full", token_major=False):
    nodes, constants = [], []

    def const(name, contents, dtype=np.int64):
        constants.append(numpy_helper.from_array(np.asarray(contents, dtype=dtype), name))
        return name

    def op(kind, inputs, name, **attrs):
        nodes.append(helper.make_node(kind, inputs, [name], name=name, **attrs))
        return name

    def take(source, start, end, name, axis):
        return op("Slice", [source, const(name + "-start", [start]), const(name + "-end", [end]), axis], name)

    time_axis = const("time-axis", [2 if token_major else 3])
    mask_slots = (capacity + CHANNELS - 1) // CHANNELS
    width = GROUP + 2 * capacity + mask_slots
    if mask_slots != 1 and not token_major:
        raise ValueError("Extended masks use token-major layout")
    query = take("x", 0, GROUP, "q", time_axis)
    keys = take("x", GROUP, GROUP + capacity, "k", time_axis)
    values = take("x", GROUP + capacity, GROUP + 2 * capacity, "v", time_axis)
    mask = take("x", width - mask_slots, width, "mask-column", time_axis)
    mask = op("Reshape", [mask, const("packed-mask-shape", [1, 1, 1, CHANNELS*mask_slots])], "mask-row")
    mask = take(mask, 0, capacity, "mask", const("mask-axis", [3]) if token_major else time_axis)
    if token_major:
        q, v = query, values
        keys = op("Transpose", [keys], "k-transposed", perm=[0, 1, 3, 2])
    else:
        q = op("Transpose", [query], "q-transposed", perm=[0, 1, 3, 2])
        v = op("Transpose", [values], "v-transposed", perm=[0, 1, 3, 2])
    logits = op("MatMul", [q, keys], "logits")
    scaled = op("Mul", [logits, const("scale", [HEAD_DIM**-0.5], np.float32)], "scaled")
    masked = op("Add", [scaled, mask], "masked")
    scores = op("Softmax", [masked], "scores", axis=3)
    context = op("MatMul", [scores, v], "context")
    vector = op("Reshape", [context, const("context-shape", [1, QUERY_HEADS*HEAD_DIM, 1, 1])], "context-vector")
    inp = [1, KV_HEADS, width, HEAD_DIM] if token_major else [1, KV_HEADS, HEAD_DIM, width]
    if stage == "io":
        col = take("x", 0, 1, "query0", time_axis)
        out = [1, CHANNELS, 1, 1]
        output = op("Reshape", [col, const("io-shape", out)], "y")
    elif stage == "scores":
        out = [1, KV_HEADS, GROUP, capacity]
        output = scores
    elif stage == "attention":
        out = [1, QUERY_HEADS * HEAD_DIM, 1, 1]
        output = vector
    else:
        out = [1, HIDDEN, 1, 1]
        weights = const("o-projection-weight", output_weight.numpy()[:, :, None, None], np.float32)
        output = op("Conv", [vector, weights], "y", kernel_shape=[1, 1])
    name = f"gqa-{capacity}" if stage == "full" else f"gqa-{capacity}-{stage}"
    if token_major:
        name += "-token"
    live = {output}
    kept = []
    for node in reversed(nodes):
        if node.output[0] in live:
            kept.append(node)
            live.update(node.input)
    model = helper.make_model(
        helper.make_graph(list(reversed(kept)), name,
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, inp)],
                          [helper.make_tensor_value_info(output, TensorProto.FLOAT, out)],
                          [item for item in constants if item.name in live]),
        opset_imports=[helper.make_opsetid("", 11)], ir_version=7)
    return name, model, inp, out


def packed(q, k, v, position, capacity):
    width = GROUP + 2*capacity + 1
    out = np.zeros((CHANNELS, width), np.float32)
    out[:, :GROUP] = q.reshape(KV_HEADS, GROUP, HEAD_DIM).transpose(0, 2, 1).reshape(CHANNELS, GROUP)
    out[:, GROUP:GROUP+position+1] = k[:position+1].reshape(position+1, CHANNELS).T
    out[:, GROUP+capacity:GROUP+capacity+position+1] = v[:position+1].reshape(position+1, CHANNELS).T
    out[position+1:capacity, -1] = -10000
    return out.reshape(1, KV_HEADS, HEAD_DIM, width)


def projection_graph(positions, weights):
    title = f"qkv-{positions}"
    inp, out = [1, HIDDEN, 1, positions], [1, weights.shape[0], 1, positions]
    w = numpy_helper.from_array(weights.numpy()[:, :, None, None], "weight")
    node = helper.make_node("Conv", ["x", "weight"], ["y"], name="qkv-projection", kernel_shape=[1, 1])
    model = helper.make_model(
        helper.make_graph([node], title, [helper.make_tensor_value_info("x", TensorProto.FLOAT, inp)],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, out)], [w]),
        opset_imports=[helper.make_opsetid("", 11)], ir_version=7)
    return title, model, inp, out


def generate(checkpoint, folder, qkv_only):
    folder.mkdir(parents=True)
    torch.set_num_threads(4)
    count = max(PREFIXES) + STEPS
    query, key, value, projection, hidden, qkv_weights, coefficients = replay(checkpoint, count)
    if qkv_only:
        data = (("normalized-hidden", hidden), ("norm-rope", coefficients))
    else:
        data = (("q", query), ("k", key), ("v", value))
    for name, tensor in data:
        tensor.numpy().astype("<f4", copy=False).tofile(folder / f"{name}.f32")
    refs = {}
    kv_index = torch.arange(QUERY_HEADS) // GROUP
    for p in PREFIXES:
        out = []
        for current in range(p, p+STEPS):
            q = query[current].double()
            k = key[:current+1, kv_index].double()
            v = value[:current+1, kv_index].double()
            logits = torch.einsum("hd,thd->ht", q, k) / HEAD_DIM**0.5
            context = torch.einsum("ht,thd->hd", logits.softmax(-1), v)
            out.append(projection.double() @ context.flatten())
        refs[p] = torch.stack(out).float().numpy()
        refs[p].astype("<f4", copy=False).tofile(folder / f"context-{p}.f32")
    cases = []
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    for capacity in (1, max(PREFIXES)) if qkv_only else CAPACITIES:
        name, model, inp, out = (projection_graph(capacity, qkv_weights) if qkv_only else
                                  graph(capacity, projection))
        onnx.checker.check_model(model, full_check=True)
        destination = folder / f"{name}.onnx"
        onnx.save(model, destination)
        session = ort.InferenceSession(str(destination), opts, providers=["CPUExecutionProvider"])
        if qkv_only:
            sample = hidden[:capacity]
            result, = session.run(None, {"x": np.ascontiguousarray(sample.T.numpy().reshape(inp))})
            expected = (sample @ qkv_weights.T).T.numpy()
            l2 = np.linalg.norm(result.reshape(expected.shape) - expected) / np.linalg.norm(expected)
            if l2 >= 1e-5:
                raise ValueError(f"QKV ONNX CPU reference disagrees: {l2}")
        else:
            for p in PREFIXES:
                if p < capacity:
                    result, = session.run(None, {"x": packed(query[p].numpy(), key.numpy(), value.numpy(), p, capacity)})
                    np.testing.assert_allclose(result.ravel(), refs[p][0], rtol=2e-4, atol=1e-6)
        cases.append(dict(id=name, inputName="x", outputName="y", inputShape=inp, outputShape=out,
                          sha256={destination.name: sha(destination)}))
    scope = "Qwen3-0.6B first-layer trained QKV projection" if qkv_only else "Qwen3-0.6B first-layer attention and trained O projection"
    write(folder / "fixtures.json", dict(scope=scope,
                                          prefixPositions=list(PREFIXES), decodeSteps=STEPS, cases=cases))


def generate_cost_cases(checkpoint, folder):
    folder.mkdir(parents=True)
    torch.set_num_threads(4)
    position = max(PREFIXES)
    q,k,v,projection,*_ = replay(checkpoint, position+1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    cases = []
    for capacity in (576, 640, 1024):
        x = packed(q[position].numpy(),k.numpy(),v.numpy(),position,capacity)
        input_file = f"packed-{capacity}.f32"
        x.astype("<f4", copy=False).tofile(folder / input_file)
        for stage in ("io","scores","attention","full"):
            name,model,inp,out = graph(capacity,projection,stage)
            onnx.checker.check_model(model, full_check=True)
            onnx_file = folder / f"{name}.onnx"
            onnx.save(model, onnx_file)
            output_name = model.graph.output[0].name
            session = ort.InferenceSession(str(onnx_file), opts, providers=["CPUExecutionProvider"])
            result, = session.run(None, {"x":x})
            reference = f"{name}-reference.f32"
            result.astype("<f4",copy=False).tofile(folder / reference)
            cases.append(dict(id=name, inputName="x", outputName=output_name, inputShape=inp,
                              outputShape=out, capacity=capacity, stage=stage, input=input_file,
                              reference=reference, sha256={onnx_file.name:sha(onnx_file)}))
    write(folder / "fixtures.json", dict(scope="Qwen3 first-layer GQA cumulative subgraphs", cases=cases))


def generate_layout_cases(checkpoint, folder):
    folder.mkdir(parents=True)
    torch.set_num_threads(4)
    position = max(PREFIXES)
    q, k, v, projection, *_ = replay(checkpoint, position + 1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    cases = []
    for capacity in (576, 640, 1024):
        x = packed(q[position].numpy(), k.numpy(), v.numpy(), position, capacity)
        outputs = []
        for token_major in (False, True):
            name, model, inp, out = graph(capacity, projection, token_major=token_major)
            onnx.checker.check_model(model, full_check=True)
            target = folder / f"{name}.onnx"
            onnx.save(model, target)
            session = ort.InferenceSession(str(target), opts, providers=["CPUExecutionProvider"])
            feed = np.ascontiguousarray(x.transpose(0, 1, 3, 2)) if token_major else x
            result, = session.run(None, {"x": feed})
            outputs.append(result)
            cases.append(dict(id=name, inputName="x", outputName="y", inputShape=inp, outputShape=out,
                              tokenMajor=token_major, capacity=capacity, sha256={target.name: sha(target)}))
        np.testing.assert_allclose(*outputs, rtol=1e-5, atol=1e-7)
    write(folder / "fixtures.json", dict(scope="Qwen3 first-layer GQA KV layout comparison", cases=cases))


def generate_long_cases(checkpoint, folder):
    folder.mkdir(parents=True)
    torch.set_num_threads(4)
    prefix = max(PREFIXES)
    query, key, value, projection, hidden, _, coefficients = replay(checkpoint, prefix + LONG_STEPS)
    for name, tensor in (("normalized-hidden", hidden), ("norm-rope", coefficients)):
        tensor.numpy().astype("<f4", copy=False).tofile(folder / f"{name}.f32")
    checkpoints = sorted(set(range(0, LONG_STEPS, 100)) | {LONG_STEPS-1} |
                         {cap-prefix for cap in LONG_CAPACITIES if 0<=cap-prefix<LONG_STEPS})
    indices = torch.arange(QUERY_HEADS) // GROUP
    refs = []
    for step in checkpoints:
        position = prefix + step
        q = query[position].double()
        k = key[:position+1, indices].double()
        v = value[:position+1, indices].double()
        logits = torch.einsum("hd,thd->ht", q, k) / HEAD_DIM**0.5
        context = torch.einsum("ht,thd->hd", logits.softmax(-1), v)
        refs.append(projection.double() @ context.flatten())
    torch.stack(refs).numpy().astype("<f4").tofile(folder / "long-reference.f32")
    write(folder / "long-positions.json", dict(positions=checkpoints))
    cases = []
    for cap in LONG_CAPACITIES:
        name, model, inp, out = graph(cap, projection, token_major=True)
        onnx.checker.check_model(model, full_check=True)
        target = folder / f"{name}.onnx"
        onnx.save(model, target)
        cases.append(dict(id=name, inputName="x", outputName="y", inputShape=inp, outputShape=out,
                          capacity=cap, sha256={target.name:sha(target)}))
    write(folder / "fixtures.json", dict(scope="Qwen3 first-layer long GQA and persistent KV",
                                        prefix=prefix, steps=LONG_STEPS, cases=cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--qkv-only", action="store_true")
    group.add_argument("--cost", action="store_true")
    group.add_argument("--layout", action="store_true")
    group.add_argument("--long", action="store_true")
    args = parser.parse_args()
    if args.cost:
        generate_cost_cases(args.checkpoint, args.directory)
    elif args.layout:
        generate_layout_cases(args.checkpoint, args.directory)
    elif args.long:
        generate_long_cases(args.checkpoint, args.directory)
    else:
        generate(args.checkpoint, args.directory, args.qkv_only)
