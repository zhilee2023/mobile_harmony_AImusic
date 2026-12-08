"""Feed captured vendor-NPU activations into the next VAE stage."""

import argparse
from pathlib import Path
import shutil

import numpy as np

from benchmark_kirin_cann import read, sha, write


def bind(folder, fixtures, packed, stage, upstream):
    specs = [row for row in read(fixtures / "fixtures.json")["cases"]
             if row["attributes"]["number"] == stage]
    if not specs:
        raise ValueError(f"Stage {stage} has no fixtures")
    cin = specs[0]["inputShape"][1]
    width = specs[0]["attributes"]["inputWidth"]
    pieces = [np.fromfile(path, dtype="<f4").reshape(1, cin, -1) for path in upstream]
    activation = np.concatenate(pieces, axis=-1)
    if activation.shape != (1, cin, width) or not np.isfinite(activation).all():
        raise ValueError("Captured activation does not match the downstream stage")
    manifest = read(packed / "manifest.json")
    existing = {case["id"]: case for case in manifest["cases"]}
    folder.mkdir(parents=True)
    joined = []
    for row in specs:
        case = existing[row["id"]]
        attrs = row["attributes"]
        for field in ("model", "reference"):
            name = case[field]
            shutil.copyfile(packed / name, folder / name)
        data = activation[..., attrs["readStart"]:attrs["readEnd"]]
        data.tofile(folder / case["input"])
        joined.append(case)
    manifest.update(cases=joined, scope=f"Public VAE stage {stage}, input bound from measured upstream activations")
    write(folder / "manifest.json", manifest)
    checks = [f"{sha(path)}  {path.name}" for path in sorted(folder.iterdir())]
    (folder / "sha256.txt").write_text("\n".join(checks) + "\n", encoding="ascii", newline="\n")
    print(f"Bound {len(joined)} stage {stage} tiles from {len(upstream)} captured file(s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("packed", type=Path)
    parser.add_argument("stage", type=int, choices=(4, 5))
    parser.add_argument("upstream", type=Path, nargs="+")
    args = parser.parse_args()
    bind(args.destination, args.fixtures, args.packed, args.stage, args.upstream)
