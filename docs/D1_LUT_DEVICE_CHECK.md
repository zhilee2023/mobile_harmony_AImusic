# Kirin 9050 D1 LUT device check

Synthetic probes only. CANN 9.2.0 mobile, Kirin9050, HiAI 111.636.120.010.
Run tools/d1_dopt_lut_probe.py with DOPT LM on PYTHONPATH in a fresh private directory. Use matching OMG --framework=5 --platform=kirin9050 --target=omc --compress_conf=<name>_v2 per ONNX. Require matched layer 0 for inputs 0 and 1. Check kernel selection and device execution independently.

| M x K x N | group | QuantBatchMatmulV3 suffix | Build | RunSync |
|---|---:|---|---:|---:|
| 1 x 1024 x 3072 | 64 | _7 | 0 | 1 |
| 1 x 1024 x 3072 | 128 | _7 | 0 | 1 |
| 1 x 1024 x 128 | 64 | _7 | 0 | 1 |
| 16 x 1024 x 128 | 64 | _3 | 0 | 1 |

Fallback disabled. NNRT 1 means OH_NN_FAILED. The two 3072 tests coincided with TSCH HWTS task exceptions (type 1, persistent task 1). No per-kernel trace maps this task ID to an operation. Stop repeated execution of these artifacts until compatibility or code generation changes.

The 2,034,669-byte G64 artifact selected a UINT4 weight signature. DOPT reports conversion to S16S8 for the lookup path. Physical memory traffic and arithmetic are unverified. No valid throughput or numerical score for the LUT cases.

Raw floating MatMul control passed at relative L2 0.00031660 against the raw index matrix product. It checks runtime plumbing only. Its weights contain indices 0 to 15, so it cannot be used for model accuracy or speedup claims.

## Matched Gate control on Kirin 9050

Synthetic bias-free 1 x 1 x 1024 to 3072, seed 42, same input and original weights.
Run tools/d1_gate_controls.py in a fresh DOPT directory with the vendor environment.
Use OMG framework 5, platform kirin9050, target omc, adding --compress_conf=$PWD/fullw8_v2 only for fullw8.
Request NPU placement, disable runtime fallback and capture float outputs.
Screen awake. Each build uses one first call excluded and three warm RunSync calls.
First W-F-F-W twice gave warm medians 0.712 vs 0.625 ms.
Reversed F-W-W-F eight times gave the following results (48 warm samples per path).

| Control | OMC bytes | Median ms | Q1?Q3 ms | Relative L2 vs Torch FP32 |
|---|---:|---:|---:|---:|
| Floating export | 6373246 | 0.639 | 0.581?0.807 | 0.0349% |
| Static S16S8 per channel | 3326740 | 0.747 | 0.710?0.902 | 0.3791% |

S16S8 relative L2 against DOPT was 0.0710%. DOPT vs FP32 was 0.3731%.
These repeated small working sets do not establish DDR traffic, instruction precision or whole-model throughput.
G64 S16S8 failed in MergeQuantizeBias (half offset bias).
Per-channel LUT S16S4 failed kernel selection. Input 4 quant_pre was UINT64 vs FLOAT16 in configuration 7.
This is distinct from the grouped LUT execution failure above.
