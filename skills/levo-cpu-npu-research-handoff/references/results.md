# Current results, recipes, and acceptance boundaries

State at 2026-12-09. All on-device numbers are from a Kirin9050 phone, device CANN `111.636.120.010`, real trained weights. Re-measure rather than reuse when conditions differ; every number below carries its caliber.

## Architecture in scope

- **Music LM:** trained 28-layer 0.6B with a 513-position prefill and an audio head that includes EOS. NPU form: four 7-layer OM groups with host-managed KV, wide projections split to ≤512 channels, FP16 OM weights dequantized from the W4 body / W8 head (no new A8 quantization), FP32 graph input/output. The MNN CPU App path uses the original W4 body + W8 head + dynamic A8 with MNN-managed KV.
- **DiT:** real trained 22-layer, width 1200; two-step Euler with CFG 1.5; the host performs CFG and Euler.
- **VAE:** CPU path is W8 + fused Snake, ConvTranspose polyphase, with host-side chunking, halo, and stitching. NPU coverage is partial — fused blocks/convolutions validated in isolation; a full real-audio VAE decode on NPU is not yet demonstrated.

## Exact recipes

- **CPU App sampling:** Top-250, temperature 0.95, seed 42, EOS suppressed. Runtime precision policies: LLM CPU High / 4 threads, DiT CPU High / 6 threads, VAE CPU Low / 6 threads. Record storage quantization separately from compute precision — "High/Low" are runtime policies, not dtypes.
- **NPU autoregressive:** KV capacity 1024, Top-250, temperature 0.95, seed 42, EOS allowed.
- **DiT input contract:** shape [2,1200,1,257], time dimension = first 256 columns; conditional branch b=1 writes `cond-token[code]` into channel 112:1136 for each of the 256 frames from the [16384,1024] FP16 condition table; unconditional branch b=0 is left as the template (not written). Two steps with their own time columns; host does CFG and Euler.
- **Adaptive RMS prefill rewrite** (`tools/rewrite_kirin_prefill_rms.py`): for each of the 113 RMS regions compute a = max(max(abs(x)),1), u = x/a, eps' = eps/a², then u/sqrt(mean(u²)+eps')·gamma. This is an algebraic range fix for half-precision; it does not prove FP32 internal reduction.

## Measured baseline

**MNN CPU (App path, real 513-position prefix, 64 tokens / 63 forwards):** 17.476 ms/token, prefill 1932.25 ms, RSS peak 492.18 MiB.

**CANN NPU, same real prefix (FP16 OM, Top-250, EOS not suppressed, 64 steps):** 184.98 ms/token. Different sampling details, quantization, and trajectory from the CPU run — these are each path's own caliber, not a controlled A/B, and per-token accuracy parity was not established.

**CANN NPU, real 256-token autoregression** (capacity 1024, Top-250, temperature 0.95, seed 42, EOS allowed): 256 steps completed without EOS, 241.009 ms/token, RSS 1176.21 MiB, battery 28→29 °C, screen awake at the end. A 64-step run of the same recipe produced 50 distinct tokens (greedy only 5). No audio was synthesized; token diversity is not music quality.

**NPU accuracy (teacher-forced, fixed history):** adaptive-RMS prefill logits relative L2 0.14233% across three rounds; continuing decode with its own prefill KV for 8 steps: max relative L2 0.26150%, Top-1 8/8 — passes the 1% gate. That decode round ended with the screen off, so it is numerics evidence, not official timing. Earlier fixed-prescale RMS failed: prefill 3.0325%, decode 5.4965%; CPU-reference prefix KV fed into the same NPU decode graph: 0.2937%.

**NPU decode timing (awake, teacher-forced 8 steps):** 174.64 / 175.47 ms/token with NPU-prefill KV; 180.56 ms/token (pure RunSync 179.06 ms/token) with CPU-prefill KV. Forcing the same graphs to CANN CPU stops at Build code 1 in the first group — no CANN-CPU timing exists; do not compute a speed ratio from it. Historical MNN CPU 750-token round: ~25–27 ms/token — a separate round, not a controlled pair with any NPU number.

**DiT on NPU (real 22-layer, 256 frames, two-step Euler + CFG 1.5, CPU-captured conditions):** warm two-step median 10.289 s, final latent relative L2 0.517%, RSS 1611.99 MiB, 27 °C, screen awake before and after. The MNN CPU quantized DiT warm-up of ≈ 3.196 s is a different round with different quantization — not a controlled comparison.

**Memory (process RSS, excluding verified NPU private workspace — not VRAM):** NPU prefill 1204–1472 MiB; decode 1136–1192 MiB; 256-token autoregression 1176 MiB; DiT 1612 MiB; MNN CPU LLM 492 MiB.

## Hard acceptance boundaries

1. **Accuracy:** 1% relative L2 per stage against a same-input reference; report the actual number and anomalies. Top-1 agreement, finite output values, or recovered phase sums never substitute for the L2 gate.
2. **Speed:** only awake-screen, on-device, warmed runs count as official timing. Report pure `RunSync` and host-update/IO-inclusive ms/token separately; initialization separately; record device state and battery temperature. Screen-off or background periods must be flagged.
3. **Claims:** an accepted NPU request with fallback disabled is not per-operator placement evidence. FP16 OM weights + FP32 graph I/O is not FP32 internal math. A generation that reports `referenceValidated=false` means "executed", not "accuracy validated". Teacher-forced L2 is not autoregressive quality; distinct-token counts are not music quality.
4. **End-to-end:** a full-chain claim requires real generated tokens → real DiT on those tokens → VAE-rendered audio, with WAV sample rate, duration, finite samples, and a listening check, plus whole-chain RTF, first-audio latency, initialization, memory, and temperature. This does not exist yet on NPU; the current frontier is real 256-token autoregression plus an independent real-DiT replay with CPU-captured conditions. A hybrid chain must be labeled hybrid, with the exact NPU/CPU/host split.
5. **FP32 RMS custom kernel:** blocked — the AddCustom delegate compiles on the mobile toolchain, but OMG packaging does not support `DelegateOp`. Any retry must quantify FP32 intermediate and final error; an ONNX Cast label or FP32 I/O is not evidence.
6. **Reporting:** preserve all historical entries in `reports/levo-test-report.json`; each round adds a new key. Raw artifacts and logs under `reports/local/<task>-<date>/`. Weights, generated tokens, lyrics, user audio, credentials, device serials, and toolchains never enter commits or published reports.

## Distinguishing calibers at a glance

| Evidence | Valid as | NOT valid as |
| --- | --- | --- |
| Teacher-forced 8-step L2 0.2615%, Top-1 8/8 | prefill+decode numerics for that fixed history | long-sequence accuracy or quality |
| 256-token AR, 241 ms/token, 50 distinct tokens (64-step) | real autoregression speed and trajectory | audio quality, full RTF, CPU/NPU accuracy parity |
| DiT latent L2 0.517% | DiT numerics vs captured conditions | a chained-to-generated-tokens claim (conditions were CPU-captured; host does CFG/Euler) |
| CPU 17.476 vs NPU 184.98 ms/token | each path's own measured speed | a controlled A/B (different quantization, sampling, trajectory) |
| CANN CPU Build code 1 | a real blocker to preserve and report | any CANN-CPU timing or CPU/NPU ratio |
