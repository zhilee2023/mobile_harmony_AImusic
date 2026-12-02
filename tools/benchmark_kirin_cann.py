"""Build, convert and pack a weight-independent VAE-style Kirin benchmark."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def name_token(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", value):
        raise ValueError("Invalid benchmark case name")
    return value


def fixtures(directory):
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import onnxruntime as ort

    directory.mkdir(parents=True)
    channels = 128
    cases = []
    for name, frames, kernels in (
        ("conv1-4096", 4096, ((1, 1),)),
        ("stack-4096", 4096, ((1, 1), (7, 3), (1, 1))),
        ("stack-16384", 16384, ((1, 1), (7, 3), (1, 1))),
    ):
        rng = np.random.default_rng(42)
        shape = [1, channels, 1, frames]
        nodes, weights = [], []
        source = "x"
        for i, (kernel, dilation) in enumerate(kernels):
            weight_name = f"weight{i}"
            weight = rng.normal(0, (channels * kernel) ** -0.5,
                                (channels, channels, 1, kernel)).astype(np.float32)
            weights.append(numpy_helper.from_array(weight, weight_name))
            pad = (kernel // 2) * dilation
            last = i == len(kernels) - 1
            output = "y" if last else f"conv{i}"
            nodes.append(helper.make_node(
                "Conv", [source, weight_name], [output], name=f"conv_{i}",
                kernel_shape=[1, kernel], dilations=[1, dilation], pads=[0, pad, 0, pad]))
            if not last:
                source = f"relu{i}"
                nodes.append(helper.make_node("Relu", [output], [source], name=f"relu_{i}"))
        graph = helper.make_graph(nodes, name,
                                  [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
                                  [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)], weights)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=7)
        onnx.checker.check_model(model)
        model_path = directory / f"{name}.onnx"
        onnx.save(model, model_path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        x = rng.normal(0, .5, shape).astype("<f4")
        y, = session.run(["y"], {"x": x})
        if tuple(y.shape) != tuple(shape) or not np.isfinite(y).all():
            raise ValueError("Invalid CPU reference")
        input_name, reference = f"{name}-input.f32", f"{name}-reference.f32"
        x.tofile(directory / input_name)
        y.astype("<f4", copy=False).tofile(directory / reference)
        cases.append(dict(id=name, onnx=model_path.name, input=input_name, reference=reference,
                          inputShape=shape, outputShape=shape, kernels=kernels, seed=42,
                          macs=frames * channels**2 * sum(k for k, _ in kernels),
                          sha256={item: sha(directory / item) for item in (model_path.name, input_name, reference)}))
    write(directory / "fixtures.json", dict(scope="Synthetic VAE convolution chain, FP32 CPU reference", cases=cases))


def existing(directory, name, model, activation, reference):
    import onnx

    name_token(name)
    graph = onnx.load(str(model), load_external_data=False).graph
    if any(item.data_location == onnx.TensorProto.EXTERNAL for item in graph.initializer):
        raise ValueError("Provide a self-contained ONNX file")
    source, = graph.input
    output, = graph.output

    def shape(desc):
        tensor = desc.type.tensor_type
        dims = [dim.dim_value for dim in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or not dims or min(dims) < 1:
            raise ValueError("Benchmark requires fixed-shape FP32 input and output")
        return dims

    input_shape, output_shape = shape(source), shape(output)
    if activation.stat().st_size != math.prod(input_shape) * 4 or reference.stat().st_size != math.prod(output_shape) * 4:
        raise ValueError("Raw FP32 input or reference has the wrong size")
    directory.mkdir(parents=True)
    files = {f"{name}.onnx": model, f"{name}-input.f32": activation, f"{name}-reference.f32": reference}
    for filename, original in files.items():
        shutil.copyfile(original, directory / filename)
    case = dict(id=name, inputName=source.name, outputName=output.name, inputShape=input_shape,
                outputShape=output_shape, sha256={filename: sha(directory / filename) for filename in files})
    write(directory / "fixtures.json", dict(scope="Existing fixed-shape ONNX and supplied FP32 reference", cases=[case]))


def convert(directory, compiler, target, platform, toolkit_status, auto_tune_mode, selected, timeout):
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if toolkit_status:
        config = read(toolkit_status)
        if compiler != "omg":
            raise ValueError("The OMG toolkit status file is only used with --compiler omg")
        executable = config["omg"]
        env["LD_LIBRARY_PATH"] = config["libraryPath"]
    else:
        executable = shutil.which(compiler)
    if not executable:
        raise ValueError(f"{compiler} unavailable on the conversion host")
    executable = str(Path(executable).resolve())
    if target == "omc" and not platform:
        raise ValueError("Specify the exact device SoC for OMC")
    if auto_tune_mode:
        help_run = subprocess.run([executable, "--help"], env=env, capture_output=True, timeout=30)
        if compiler != "atc" or b"--auto_tune_mode" not in help_run.stdout + help_run.stderr:
            raise ValueError("This compiler does not advertise --auto_tune_mode")
    if not 1 <= timeout <= 3600:
        raise ValueError("Conversion timeout must be between 1 and 3600 seconds")
    items = {name_token(item["id"]): item for item in read(directory / "fixtures.json")["cases"]}
    names = selected or list(items)
    if not names or len(set(names)) != len(names) or not set(names) <= items.keys():
        raise ValueError("Choose unique case names from fixtures.json")
    results = directory / "compiled"
    results.mkdir()
    report = dict(compiler=compiler, platform=platform, target=target, autoTuneMode=auto_tune_mode, cases=[])
    for name in names:
        item = items[name]
        source = directory / f"{name}.onnx"
        if sha(source) != item["sha256"][source.name]:
            raise ValueError(f"Unexpected ONNX fingerprint for {name}")
        arguments = [executable, "--framework=5",
                     f"--model={source.resolve()}", f"--output={(results / name).resolve()}"]
        if compiler == "omg" or target == "omc":
            arguments.append(f"--target={target}")
        if platform:
            flag = "platform" if compiler == "omg" else "soc_version"
            arguments.append(f"--{flag}={platform}")
        if compiler == "omg":
            arguments += ["--weight_data_type=FP16",
                          f"--input_type={item.get('inputName', 'x')}:FP32",
                          f"--output_type={item.get('outputName', 'y')}:FP32"]
        if auto_tune_mode:
            arguments.append(f"--auto_tune_mode={auto_tune_mode}")
        begin = time.monotonic()
        with (results / f"{name}.log").open("wb") as log:
            try:
                rc = subprocess.run(arguments, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    cwd=Path(executable).parent if compiler == "omg" else results,
                                    timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                rc = None
        artifact = results / f"{name}.{target}"
        success = rc == 0 and artifact.is_file() and artifact.stat().st_size > 0
        row = dict(id=name, returnCode=rc, success=success, seconds=time.monotonic()-begin)
        if success:
            row.update(file=artifact.name, bytes=artifact.stat().st_size, sha256=sha(artifact))
        report["cases"].append(row)
        write(results / "conversion.json", report)
        print(json.dumps(row), flush=True)
    return all(row["success"] for row in report["cases"])


def pack(directory, destination):
    fixture_manifest = read(directory / "fixtures.json")
    fixtures_by_id = {row["id"]: row for row in fixture_manifest["cases"]}
    compiled = directory / "compiled"
    conversion = read(compiled / "conversion.json")
    cases = []
    destination.mkdir(parents=True)
    for row in conversion["cases"]:
        if not row["success"]:
            continue
        name = name_token(row["id"])
        item = fixtures_by_id[name]
        target = conversion["target"]
        if target not in ("om", "omc"):
            raise ValueError("Unexpected model container")
        model = compiled / f"{name}.{target}"
        if sha(model) != row["sha256"]:
            raise ValueError("Compiled model fingerprint mismatch")
        shutil.copyfile(model, destination / model.name)
        for key in ("input", "reference"):
            filename = f"{name}-{key}.f32"
            if sha(directory / filename) != item["sha256"][filename]:
                raise ValueError(f"{key} fingerprint mismatch")
            shutil.copyfile(directory / filename, destination / filename)
        cases.append(dict(id=name, input=f"{name}-input.f32", reference=f"{name}-reference.f32",
                          inputShape=item["inputShape"], outputShape=item["outputShape"],
                          model=model.name, placement="model"))
    if not cases:
        raise ValueError("No compiled case to deploy")
    write(destination / "manifest.json", dict(scope=fixture_manifest["scope"], format=conversion["target"],
                                               cases=cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    for name in ("fixtures", "existing", "convert", "pack"):
        command = commands.add_parser(name)
        command.add_argument("directory", type=Path)
        if name == "convert":
            command.add_argument("--compiler", required=True, choices=("atc", "omg"))
            command.add_argument("--target", required=True, choices=("om", "omc"))
            command.add_argument("--platform")
            command.add_argument("--toolkit-status", type=Path)
            command.add_argument("--auto-tune-mode")
            command.add_argument("--case", action="append", help="Compile only the selected case, repeatable")
            command.add_argument("--timeout", type=int, default=180, help="Seconds per conversion")
        if name == "pack":
            command.add_argument("destination", type=Path)
        if name == "existing":
            command.add_argument("case")
            for option in ("model", "activation", "reference"):
                command.add_argument(option, type=Path)
    args = parser.parse_args()
    if args.operation == "fixtures":
        fixtures(args.directory)
    elif args.operation == "existing":
        existing(args.directory, args.case, args.model, args.activation, args.reference)
    elif args.operation == "pack":
        pack(args.directory, args.destination)
    elif not convert(args.directory, args.compiler, args.target, args.platform,
                     args.toolkit_status, args.auto_tune_mode, args.case, args.timeout):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
