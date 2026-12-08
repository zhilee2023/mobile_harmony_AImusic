"""Join the DiT ONNX dataflow with evidence from a Kirin CANN compile and run."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import statistics


COMPUTE_NODE = re.compile(r"CreateComputeNodeInfoImpl\(\d+\)::\"Node ([^,]+), computeNodeInfo")
TASK_NODE = re.compile(r"set smDesc kernel_type of OP\[([^,]+),([^\]]+)\] == (\d+), set blockDim == (\d+)")
KERNEL = re.compile(r"SaveKernelBinInfo\(\d+\).*stubName = ([^,]+), kernelSize = (\d+)")
MODEL_MEMORY = re.compile(r"FM\+Weights\+OutMemSize:\s*(\d+)")


def kernel_family(name):
    lower = name.lower()
    if any(part in lower for part in ("nchw2nc1hwc0", "nc1hwc02nchw", "permute", "transdata")):
        return "layout"
    if "conv" in lower or "matmul" in lower:
        return "matrix_compute"
    if any(part in lower for part in ("slice", "concat", "reshape")):
        return "shape_or_addressing"
    return "other_compute"


def compiled_evidence(log, source_nodes):
    named = set(COMPUTE_NODE.findall(log))
    tasks = {(name, kind, int(kernel), int(blocks))
             for name, kind, kernel, blocks in TASK_NODE.findall(log)}
    named.update(name for name, _, _, _ in tasks)
    catalog = sorted({(name, int(size)) for name, size in KERNEL.findall(log)})
    return {
        "sourceNodesMatchedByExactName": sorted(named.intersection(source_nodes)),
        "compilerOnlyNamedNodes": sorted(named.difference(source_nodes)),
        "taskDescriptors": [
            dict(node=name, type=kind, kernelType=kernel, blockDim=blocks)
            for name, kind, kernel, blocks in sorted(tasks)
        ],
        "kernelCatalog": [
            dict(stub=name, compiledCodeBytes=size, family=kernel_family(name),
                 layoutMarkers=[marker for marker in ("DN2NZ", "nchw2nc1hwc0", "nc1hwc02nchw", "permute")
                                if marker.lower() in name.lower()])
            for name, size in catalog
        ],
        "executorReportedFmWeightOutputBytes": sorted({int(x) for x in MODEL_MEMORY.findall(log)}),
        "convTilingLogLines": len(re.findall(r"tiling_algo_l1_conv_macro_l1_split_co\.cc", log)),
        "npuExecutorInitLogLines": log.count("npu_graph_executor_client.cc Init"),
        "cpuExecutorRunLogLines": log.count("cpu_graph_executor.cpp Execute"),
    }


def source_graph(model_path):
    import onnx
    from onnx import helper, shape_inference

    graph = shape_inference.infer_shapes(onnx.load(model_path, load_external_data=False)).graph
    activations = {
        item.name: (item.type.tensor_type.elem_type,
                    [d.dim_value if d.HasField("dim_value") else None for d in item.type.tensor_type.shape.dim])
        for item in (*graph.input, *graph.value_info, *graph.output)
    }
    constants = {item.name: item for item in graph.initializer}
    tensors = {}
    ops = {}
    source = [(item.name, "input") for item in graph.input if item.name not in constants]
    source += [(name, "constant") for name in constants]

    def register(name, role, producer):
        if name in tensors:
            raise ValueError(f"Multiple producers for {name}")
        if role == "constant":
            value = constants[name]
            kind, shape = value.data_type, list(value.dims)
        else:
            kind, shape = activations[name]
        if None in shape:
            raise ValueError(f"Shape inference did not resolve {name}")
        length = math.prod(shape) * helper.tensor_dtype_to_np_dtype(kind).itemsize
        tensors[name] = {"role": role, "producer": producer, "consumers": [], "shape": shape,
                         "dtype": onnx.TensorProto.DataType.Name(kind), "logicalBytes": length}

    for name, role in source:
        register(name, role, None)
    for index, op in enumerate(graph.node):
        name = op.name or next(iter(op.output))
        if name in ops:
            raise ValueError(f"Duplicate operator name {name}")
        reads = [item for item in op.input if item]
        outputs = [item for item in op.output if item]
        for item in reads:
            tensors[item]["consumers"].append(name)
        for item in outputs:
            register(item, "activation", name)
        ops[name] = {"index": index, "type": op.op_type, "reads": reads, "writes": outputs,
                     "logicalOperandReadBytes": sum(tensors[item]["logicalBytes"] for item in reads),
                     "logicalOutputWriteBytes": sum(tensors[item]["logicalBytes"] for item in outputs)}

    endpoints = {item.name for item in graph.output}
    by_step = [0] * (len(ops) + 2)
    for name, tensor in tensors.items():
        start = ops[tensor["producer"]]["index"] if tensor["producer"] else 0
        uses = sorted({ops[item]["index"] for item in tensor["consumers"]})
        end = len(ops) if name in endpoints else max(uses, default=start)
        tensor["logicalLifetime"] = [start, end]
        tensor["logicalUseGaps"] = [b - a for a, b in zip([start, *uses], uses)]
        if tensor["role"] != "constant":
            by_step[start] += tensor["logicalBytes"]
            by_step[end + 1] -= tensor["logicalBytes"]
    live = 0
    peak, point = 0, 0
    for step, delta in enumerate(by_step):
        live += delta
        if live > peak:
            peak, point = live, step
    return {"operators": ops, "tensors": tensors, "inputs": [name for name, role in source if role == "input"],
            "outputs": sorted(endpoints), "estimatedDenseActivationPeakBytes": peak, "estimatedPeakStep": point,
            "logicalConstantBytes": sum(item["logicalBytes"] for item in tensors.values() if item["role"] == "constant")}


def timings(input_path):
    report = json.loads(input_path.read_text(encoding="utf-8-sig"))
    rows = {}
    for case in report["cases"]:
        row = {key: case[key] for key in ("id", "success", "buildCode", "relativeL2", "error") if key in case}
        warm = [run for run in case["runs"] if run["mode"] == "warm"]
        if warm:
            row["warmRunSyncMedianMs"] = 1000 * statistics.median(run["runSyncSeconds"] for run in warm)
            row["warmIncludingIoMedianMs"] = 1000 * statistics.median(run["totalSeconds"] for run in warm)
        rows[case["id"]] = row
    return rows


def write_dot(result, output):
    def quoted(value):
        return json.dumps(value, ensure_ascii=False)

    source = result["sourceDag"]
    elapsed = result["measurements"].get("isolatedOperators", {})
    compiled = result["compiledEvidence"]
    tasks = {task["node"]: task for task in compiled["taskDescriptors"]}
    with output.open("w", encoding="utf-8") as handle:
        print("digraph DiT {", "  rankdir=LR;", sep="\n", file=handle)
        for name, node in source["operators"].items():
            measured = elapsed.get(name, {}).get("warmRunSyncMedianMs")
            line = f"{name}\n{node['type']}"
            task = tasks.get(name)
            if task:
                line += f"\nCANN: {task['type']}, blockDim={task['blockDim']}"
            if measured is not None:
                line += f"\nisolated {measured:.3f} ms"
            print(f"  {quoted('op:' + name)} [shape=box,label={quoted(line)}];", file=handle)
        for name, tensor in source["tensors"].items():
            label = f"{name}\n{tensor['dtype']} {tensor['shape']}\n{tensor['logicalBytes']} B"
            key = quoted("tensor:" + name)
            print(f"  {key} [shape=ellipse,label={quoted(label)}];", file=handle)
            if tensor["producer"]:
                print(f"  {quoted('op:' + tensor['producer'])} -> {key};", file=handle)
            for consumer in dict.fromkeys(tensor["consumers"]):
                print(f"  {key} -> {quoted('op:' + consumer)};", file=handle)
        print('  subgraph cluster_layout { label="Compiled layout stubs, source edges unconfirmed";', file=handle)
        for item in compiled["kernelCatalog"]:
            if item["family"] == "layout":
                name = item["stub"]
                print(f"    {quoted('stub:' + name)} [shape=note,label={quoted(name)}];", file=handle)
        print("  }", file=handle)
        print("}", file=handle)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--onnx", required=True, type=Path)
    cli.add_argument("--hilog", required=True, type=Path)
    cli.add_argument("--block", required=True, type=Path)
    cli.add_argument("--isolated", type=Path, action="append")
    cli.add_argument("--isolated-hilog", nargs=2, action="append", metavar=("CASE", "LOG"))
    cli.add_argument("--isolated-profiling", type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--dot", type=Path)
    args = cli.parse_args()
    dag = source_graph(args.onnx)
    evidence = compiled_evidence(args.hilog.read_text(encoding="utf-8-sig"), dag["operators"].keys())
    result = {"sourceDag": dag, "compiledEvidence": evidence,
              "measurements": {"block": timings(args.block)},
              "counts": {"operators": len(dag["operators"]), "tensors": len(dag["tensors"]),
                         "sourceOpsByType": dict(Counter(x["type"] for x in dag["operators"].values()))},
              "limits": {"observedKernelTimings": None, "observedPackingBytes": None,
                         "observedCacheTraffic": None, "observedPhysicalAllocations": None,
                         "logicalLifetime": "Source graph topological order, dense allocation estimate without alias, tile, fusion or memory reuse",
                         "compiledEvidence": "Kernel catalog and task descriptors from Build; catalog entries lack a general one-to-one mapping to source nodes",
                         "isolatedTiming": "External RunSync of a one-operator OM including driver overhead; not a per-kernel time in the block"}}
    names = {"dit-up": "ffn_up", "dit-down": "ffn_down"}
    if args.isolated:
        result["measurements"]["isolatedOperators"] = {
            names[key]: row for path in args.isolated for key, row in timings(path).items()
        }
    if args.isolated_hilog:
        result["compiledEvidence"]["isolatedOperators"] = {
            names[case]: compiled_evidence(Path(path).read_text(encoding="utf-8-sig"), {names[case]})
            for case, path in args.isolated_hilog
        }
    if args.isolated_profiling:
        result["measurements"]["isolatedProfiling"] = {names[k]: v for k, v in timings(args.isolated_profiling).items()}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.dot:
        write_dot(result, args.dot)


if __name__ == "__main__":
    main()
