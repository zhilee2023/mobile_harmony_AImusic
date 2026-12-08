"""Generate fixed and dynamic NNRT models for a contiguous shared KV window."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

from benchmark_kirin_cann import sha, write


def generate(folder):
    folder.mkdir(parents=True)
    cases = []
    for count in (128, 640, "tokens"):
        name = f"kv-window-{count}"
        shape = [1, 1, count, 16]
        output = [1, 1, 1, 16]
        model = helper.make_model(
            helper.make_graph([helper.make_node("ReduceSum", ["x"], ["y"], axes=[2], keepdims=1)],
                              name, [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, output)]),
            opset_imports=[helper.make_opsetid("", 11)], ir_version=7)
        onnx.checker.check_model(model, full_check=True)
        target = folder / f"{name}.onnx"
        onnx.save(model, target)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        session = ort.InferenceSession(str(target), opts, providers=["CPUExecutionProvider"])
        for length in (128, 513, 640) if count == "tokens" else (count,):
            sample = np.arange(16*length, dtype=np.float32).reshape(1, 1, length, 16)/1024
            got, = session.run(None, {"x":sample})
            np.testing.assert_allclose(got, sample.sum(axis=2, keepdims=True), rtol=1e-6)
        cases.append(dict(id=name, inputName="x", outputName="y", inputShape=shape, outputShape=output,
                          sha256={target.name:sha(target)}))
    write(folder / "fixtures.json", dict(scope="Synthetic fd-offset and dynamic input length", cases=cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    generate(parser.parse_args().directory)
