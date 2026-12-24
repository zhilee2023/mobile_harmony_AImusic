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
