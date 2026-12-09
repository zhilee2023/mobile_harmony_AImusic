---
name: levo-cpu-npu-research-handoff
description: Resume the LeVo music-generation CPU/NPU inference and benchmarking research on a Kirin9050 HarmonyOS phone. Use when taking over, continuing, verifying, or reporting this research program. Not for swapping the production music model, App product work, or unrelated CANN model serving.
metadata:
  short-description: Continue LeVo Kirin CPU/NPU research
---

# LeVo CPU/NPU research handoff

Research goal: honest speed and accuracy for LeVo music generation on a Kirin9050 phone — a trained 28-layer 0.6B music LM (lyrics/style prefix → ~750 tokens ≈ 30 s of music), a real trained 22-layer DiT (width 1200), and a VAE — across three execution paths that must stay separate in every report:

| Path | What runs | What it is NOT |
| --- | --- | --- |
| MNN CPU | Shipping App path: W4 LM body + W8 audio head + dynamic A8; MNN manages KV; host schedules DiT/VAE | Not comparable to CANN CPU numbers |
| CANN CPU | The same ONNX→OM graphs forced onto CANN CPU as an ablation | Not MNN CPU; currently stops at Build code 1, so no valid CPU-OM timing exists |
| CANN NPU | Four 7-layer OM groups, host-updated KV, FP16 OM weights dequantized from W4/W8, FP32 graph I/O | Not NPU W4A8; internal accumulation precision unproven |

Three result calibers — never conflate them:

1. **Teacher-forced replay** (fixed inputs, per-step relative L2 vs a reference): numerics validation only; Top-1 agreement is not logits accuracy.
2. **Autoregressive sampling** (real tokens fed back): token statistics and ms/token; distinct-token counts say nothing about music quality.
3. **Actual audio / full chain** (only after VAE render): WAV sample rate, duration, finite samples, listening check, whole-chain RTF. No full-chain NPU audio exists yet; the VAE stage is only partially exercised on NPU.

## Where things run

- **Windows (repo checkout):** code edits, Python unit tests, building the ARM64 probe harness with the HarmonyOS SDK CMake, driving `hdc`, collecting results.
- **Remote Linux (authorized SSH alias):** ONNX→OM/OMC conversion, Ascend C compiles, the ONNX bridge (Python 3.10) — everything needing the mobile CANN toolchain.
- **HarmonyOS phone:** all execution and timing. Nothing is measured until it runs on the device with the screen awake.

Read [references/environment.md](references/environment.md) for the required stack (Ubuntu host, CANN mobile-station toolkit + Kirin9050 plugin, cp310 Python, SDK CMake, RAM/swap/disk checks), SSH alias usage, HDC bridge, artifact transfer, and missing-artifact recovery.

## First actions

1. Find the repo from inside the checkout: `git rev-parse --show-toplevel`. Read `AGENTS.md`, `docs/INFERENCE_PATHS.md` (code entry points), and `reports/levo-test-report.json` (unified report — preserve every historical entry; add a new key per round).
2. Read [references/results.md](references/results.md) for the exact recipes, the current numeric baseline, and hard acceptance boundaries before measuring or judging any result.
3. Check `git status` before touching anything; another agent may be concurrently running device benchmarks — do not touch its files or start competing device runs; coordinate through the user.

## Hard rules

- Accuracy gate is 1% relative L2 per stage. Report the measured error and anomalies; never pass by widening the gate or substituting a weaker metric.
- Never fabricate or extrapolate. Official timing requires an awake screen and recorded battery temperature; runs that ended screen-off count as numerics evidence only. RSS is process RSS with stated scope (NPU private workspace is separate) — never call it dedicated VRAM.
- Never replace missing weights with random tensors, relabel an OM/OMC built for another SoC, or claim FP32 internal RMS reduction from FP32 input/output labels. The adaptive RMS rewrite is an algebraic rescale; FP32 internal accumulation is unproven, and the custom Ascend C FP32-reduction route is blocked (delegate compiles, but OMG packaging rejects `DelegateOp`).
- An accepted NPU request with fallback disabled documents the request, not per-operator hardware placement.
- Keep weights, generated tokens, lyrics, user audio, credentials, device serials, and toolchain artifacts out of commits and published reports; publish sanitized results only within the user's authorized scope.
- Missing artifacts: verify existence and SHA256 before use; regenerate via the documented fixture/export tools when possible; otherwise record exactly which artifact is missing and the next evidence needed. A skipped stage is reported as skipped — no stand-ins.

## Measuring

Build the harness on Windows with the HarmonyOS SDK CMake, transfer fixtures with verified hashes, and run on-device (details in environment.md). Core commands, repo-relative:

```sh
cmake --build native-build --target levo_stream_npu_probe levo_stream_chain_profile
# MNN CPU full chain; choice=0; ~750 music tokens ≈ 30 s; request.json carries real lyrics/style
levo_stream_chain_profile <app-files> 0 750 <request.json> <new-result-dir> llm
# NPU full 28-layer prefill (513 positions) / decode; layout saveKv=true writes KV beside results
levo_stream_npu_probe <prefill-fixture> <new-prefill-result.json> --music-full-prefill npu
levo_stream_npu_probe <decode-fixture> <new-decode-result.json> --music-full-decode npu
# Real DiT generation (two-step Euler + CFG 1.5; host performs CFG and Euler)
levo_stream_npu_probe <dit-fixture> <new-dit-result.json> --dit-full-generate npu
# VAE render; verify aux mean/std denormalization and layout before trusting output
levo_stream_npu_probe <vae-fixture> <new-vae-result.json> --render-vae
```

Check the argument and file contracts in `native-bench/StreamLabNpuProbe.cpp` before running. Always use fresh output directories; never overwrite existing fixtures — symlink large models on-device instead of copying. `--diagnostic-music-chain` is a synthetic diagnostic path, not the trained-model chain. After any Python behavior change, run `python -m unittest discover -s tests -v`; after any `native-bench/` change, rebuild before measuring.

## Recording

Every run reports: effective audio seconds, per-stage and whole-chain RTF, the requested recipe (sampling/top-k/temperature/seed/CFG/steps), model and artifact hashes, memory scope, device state (screen, temperature), and background/asleep periods. Distinguish pure `RunSync` from host-update/IO-inclusive ms/token; report initialization separately. Distinct-token counts and recovered phase sums are not end-to-end results.

Deliver per stage: completed/failed status, clickable local report paths under `reports/local/<task>-<date>/`, exact commands and data provenance, raw logs, and the current blocker. If the phone or an artifact is unavailable, complete offline preparation and stop with a clear statement of what is missing — never report an unexecuted stage as successful.
