"""Pack real DiT first-block activations for a same-OM two-step CFG replay."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from levo_harmony.deployment.dit_layout import relative_l2, to_btc


def prepare(capture, onnx_model, destination):
    report = json.loads((capture / "result.json").read_text(encoding="utf-8"))
    if not (report["success"] and report["batch"] == 2 and report["cfgScale"] == 1.5
            and report["memoryMode"] == "normal"):
        raise ValueError("Expected validated batch-2 CFG capture with floating activations")
    replays = report["firstBlockReplays"]
    if [(r["step"], r["t"]) for r in replays] != [(1, 0.0), (2, 0.5)]:
        raise ValueError("Expected both Euler timesteps")

    def read(entry):
        shape = tuple(entry["shape"])
        values = np.fromfile(capture / Path(entry["file"]).name, dtype="<f4")
        if values.size != np.prod(shape) or not np.isfinite(values).all():
            raise ValueError("Bad first-block capture")
        return values.reshape(shape)

    def btc(entry):
        values = read(entry)
        return to_btc(values, values.shape, batch=2, frames=256, channels=1200)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    runner = ort.InferenceSession(str(onnx_model), opts, providers=["CPUExecutionProvider"])
    rows = []
    destination.mkdir(parents=True)
    for replay in replays:
        step = replay["step"]
        mod = read(replay["modulation"]).reshape(2, 6, 1200)
        hidden = btc(replay["hidden"])
        frames = np.concatenate([hidden, mod, np.zeros((2, 2, 1200), dtype=np.float32)], axis=1)
        payload = np.ascontiguousarray(frames.transpose(0, 2, 1)[:, :, None, :])
        expected = btc(replay["output"]).transpose(0, 2, 1)[:, :, None, :]
        result, = runner.run(None, {"inputs": payload})
        l2 = relative_l2(result, expected)
        if l2 > 1e-4:
            raise ValueError(f"Step {step} differs from CPU captured block: {l2}")
        payload.astype("<f4", copy=False).tofile(destination / f"step-{step}-input.f32")
        result.astype("<f4", copy=False).tofile(destination / f"step-{step}-reference.f32")
        rows.append(dict(step=step, timestep=replay["t"], onnxRelativeL2ToCapturedMnn=l2))
    (destination / "validation.json").write_text(
        json.dumps(dict(seed=report["seed"], cfgScale=report["cfgScale"], steps=rows), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("onnx_model", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.capture, args.onnx_model, args.destination)
