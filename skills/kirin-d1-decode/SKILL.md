---
name: kirin-d1-decode
description: Reproduce Kirin 9050 CANN music D1 Prefill to fresh KV to Top250 Decode, and distinguish it from the MindSpore Lite Qwen3 greedy benchmark.
---

Run from the repository root. Use a connected unlocked test phone and a fresh output directory. Never publish device paths, embeddings, logits, KV or credentials.

1. Build levo_stream_npu_probe from native-bench with the Harmony SDK. Confirm both fixture sets come from the same music model. Prefill needs layout.json, prefix.f32, prefill-logits.f32 and four OM groups. Decode needs fixture.json, four OM groups, logits.f32, steps.f32 and readable embeddingFile. Verify 513 positions, compact FP32 KV, 1280 capacity, 1263 total steps, seed 42 and Top250 for the 750-step protocol.
2. Run python tools/run_lite97_d1.py --hdc HDC_PATH --probe PROBE_PATH --prefill DEVICE_PREFIX --decode DEVICE_DECODE --out reports/local/NEW_RUN. Keep the device awake. If interrupted restore with hdc shell power-shell timeout -r. Inspect device logs on failure. Never substitute previous KV. Record an initial and final battery/SoC reading for performance comparisons.
3. Inspect prefill.json and decode.json. Check 28 layers, requested NPU backend, fallback disabled, finite reference L2 and Top1. Decode wall rate is 1000/decodeWallMsPerToken. Report RunSync separately. Count actual forwards, including a possible final unused prediction. Free-running codes do not establish logit parity. RSS excludes unobserved accelerator allocations.
4. For projection diagnosis generate python tools/kirin_lite97.py work, convert and pack via tools/benchmark_kirin_cann.py per docs/KIRIN_CANN_BENCHMARK.md. Run the probe on the packed directory and use python tools/lite97_analyze.py REPORT. Fixed-weight warmed microbenchmarks cannot establish DRAM bandwidth or full-model throughput.
5. For upstream PR 1763 pin 37677675d6535444f1ba5c4e4d0856c9e76708ef. Require compatible custom ops from mslite_internal PR 130. Export tied Qwen3-0.6B with --target kirin9050 --quant-type s16s4 --max-length 2048 --chunk-size 64 --greedy. Validate token IDs before eight unprofiled 1024-input/128-output runs. Supply tools/lite_llm_rates.py a JSON list of eight objects with decode_ms and decode_steps=127. Keep Top250 music results separate. D1 uses independent embeddings and a cropped head. Preserve the audio ID mapping and EOS.
