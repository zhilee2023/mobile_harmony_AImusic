# Kirin 9050 D1 LUT device check

[中文总结与复现指南](KIRIN9050_NPU_QUANTIZATION.md)

Synthetic probes only. CANN 9.2.0 mobile, Kirin9050, HiAI 111.636.120.010.
Run tools/d1_dopt_lut_probe.py with DOPT LM on PYTHONPATH in a fresh private directory. Use matching OMG --framework=5 --platform=kirin9050 --target=omc --compress_conf=<name>_v2 per ONNX. Require matched layer 0 for inputs 0 and 1. Check kernel selection and device execution independently.

| M x K x N | group | QuantBatchMatmulV3 suffix | Build | RunSync |
|---|---:|---|---:|---:|
| 1 x 1024 x 3072 | 64 | _7 | 0 | 1 |
| 1 x 1024 x 3072 | 128 | _7 | 0 | 1 |
| 1 x 1024 x 128 | 64 | _7 | 0 | 1 |
| 16 x 1024 x 128 | 64 | _3 | 0 | 1 |

Fallback disabled. NNRT 1 means OH_NN_FAILED. The two 3072 tests coincided with TSCH HWTS task exceptions (type 1, persistent task 1). These early runs lacked a kernel mapping. Later G128 offset and fixed-weight controls identified QuantBatchMatmulV3_cdc71e8799d39fc17d92591a0d0e3327_7 with error 0x56060020. Stop repeated execution of these artifacts until compatibility or code generation changes.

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

| Control | OMC bytes | Median ms | Q1–Q3 ms | Relative L2 vs Torch FP32 |
|---|---:|---:|---:|---:|
| Floating export | 6373246 | 0.639 | 0.581–0.807 | 0.0349% |
| Static S16S8 per channel | 3326740 | 0.747 | 0.710–0.902 | 0.3791% |

S16S8 relative L2 against DOPT was 0.0710%. DOPT vs FP32 was 0.3731%.
These repeated small working sets do not establish DDR traffic, instruction precision or whole-model throughput.
G64 S16S8 failed in MergeQuantizeBias (half offset bias).
Per-channel LUT S16S4 failed kernel selection. Input 4 quant_pre was UINT64 vs FLOAT16 in configuration 7.
This is distinct from the grouped LUT execution failure above.

## Group count and static A8 follow-up

Synthetic 1024 to 128 projection, one token, same seed and LUT setting. Stop retrying unchanged HWTS failures.

| Configuration | First failure or last verified stage |
|---|---|
| S16S4 group 512 | 429540-byte OMC, kernel suffix _7, Build 0, fallback disabled, RunSync 1. HWTS type 1 persistent task 1 during this attempt. |
| S16S4 group 1024 | One scale per output. QuantBatchMatmulV3 input 4 UINT64 vs FLOAT16 in config 7. |
| Quant_INT8-4_ECO group 64, ema_min_max | MergeQuantizeBias failed on BatchMatMulV2. |
| Quant_INT8-4 per channel | CalculateHalfOffsetBias compares 131072 elements with 65536 bytes and rejects the packed filter. |
| Quant_INT8-4 per channel, Conv2d 1x1 | ConvolutionVerifyInputsDataType rejects input 4 and filter 27. |

The factor of two matches packed four-bit storage. It does not identify the runtime fault in the separate S16 path. No valid W4 throughput. Do not pad or reinterpret the compressed filter as bytes to bypass validation.

## Default dynamic ECO, separate offline and device checks

Run tools/d1_eco_dynamic_probe.py with --variant default, silu or w8 in a fresh directory.
This isolates DOPT Linear export, not the full Hugging Face ECO training pipeline.
Seed 42, synthetic M=1 K=1024 N=3072. No manual LUT override. Quant_INT8-4_ECO
resolved to omni_group_min_max G128, dyn_s8. Initialize quantizer state before
collecting the reference. Without initialization the nonzero/finite guard failed.
Initialized W4 had 24576 scales. The default ONNX contains one MatMul.
Quantization comes from the matching sidecar. OMG logged node 0 inputs 0 and 1.

| Variant | Target | Result |
|---|---|---|
| W4 G128 dynamic A8 | OMC | CheckOpSupported rejects DynamicDequant |
| W4 G128 dynamic A8 + SiLU | OMC | Same rejection with internal MatMul output |
| W8 G128 dynamic A8 | OMC | Same rejection |
| W4 G128 dynamic A8 | OM | Exported 1869775 bytes. Device Build 1. Device CheckOpSupported rejects DynamicDequant |

Phone asleep during compatibility check, NPU requested, runtime fallback disabled.
No RunSync, latency, accuracy or throughput result. Portable OM defers this
failure to device compilation. This only establishes a limitation of the observed
unfused graph and runtime, not of fused Transformer paths or silicon.

## Static activation comparison on the same synthetic Gate

Run tools/d1_static_a8_controls.py after the floating and S16S8 controls.
The S8 override was checked on the initialized quantizer. The W8 graph compiled
with StaticQuant and QuantBatchMatmulV3. W4 G128 with static S8 instead failed
MergeQuantizeBias in BatchMatMulV2, before device execution.

NPU requested, runtime fallback disabled, screen awake. Rotate three orders
four times, skip the first call of each build, 36 warm RunSync times per route.
Identical single input. Last captured output compared with the same Torch FP32 result.

| Route | Median ms | Q1 to Q3 ms | L2 vs FP32 | L2 vs DOPT |
|---|---:|---:|---:|---:|
| Floating | 0.623 | 0.582 to 0.828 | 0.0349% | n/a |
| Static W8A16 | 0.763 | 0.718 to 0.941 | 0.3791% | 0.0710% |
| Static W8A8 | 0.778 | 0.732 to 0.936 | 1.0063% | 0.2815% |

Exploratory 2% vs FP32 passes W8A8 where 1% fails. No change to runtime
thresholds. A single vector does not establish model accuracy or decode speed.

## Kirin9050 custom UB control

Replace the scalar kernel translation unit with native-bench/ascendc/d1_gate_up_w4a8_ub.cpp
in a separate copy of the project, retaining the original filename, registration and G64 contract.
Do not link the two implementations together. This version stages activation and packed rows
in local queues, then performs scalar unpack and dot products. No Cube acceleration is claimed.
CANN 9.2.0 Kirin9050 binary and custom OPP package built. Host validation passed with the
matching toolkit libmmpa loaded. ATC --keep-cache produced a 32161-byte delegate submodel.
OMG rejected DelegateOp on the outer OMC. Exporting that main graph as OM succeeded
(17133 bytes), but phone Build returned 1 with the same unsupported DelegateOp.
Runtime fallback disabled. Build-only check, no execution, accuracy or latency claim.
The inner artifact is not a standalone phone model.

## ECO static A16 and process_onnx on Kirin9050

Use tools/d1_eco_a16_export.py after d1_gate_controls.py. Run OMG with the matching
_v2 sidecar, then python tools/check_d1_eco_gate.py LOG (add --unsigned for unsigned).
This check targets verbose logs for this synthetic graph only. It does not prove W4 execution.
The 2D control failed MatMul compatibility. The 3D G128 Gate using process_onnx
produced external weights and prefixed names. An unmatched control reported OMG success
but emitted BatchMatMulV2 without matching the quantization sidecar. Reject that artifact.
After matching both inputs the compiler requested INT4 instead of UINT4 for configuration 7.
unsigned_quant added offset.lora_A/B projections. Matching the main and offset A parameters
still produced INT4 for the failing projection. The fallback compiler also reported missing topi.
No device benchmark. This tests DOPT export APIs, not the full CANN_LLM package.
## Kirin 9050 low-bit compile probes

CANN 9.2.0, architecture 5101. The basic Mmad call failed with undeclared MmadCal
for A8W8, A4W4 and A8W4. The MmadFixBitModeParams overload built for all three.
This was a type-instantiation probe with zero configuration, no operand initialization
and no output validation. Do not run those artifacts. A4W4 and A8W4 object files
had identical SHA256 (prefix c9c4161dc533459e3924). Mixed arithmetic needs independent
instruction and device verification.

Run python tools/d1_msd_check.py for signed integer reference checks.
Low digit = (a & 15) - 8, high digit = a >> 4. Restore 8 times the column sum of
weights. Both decomposition and byte unpack passed all 4096 signed scalar pairs
and a synthetic 16 x 1024 by 1024 x 6144 product. Group scales must be applied
after compensation within each group. No device throughput measured.

## Runtime packed input and split arithmetic controls

Kirin9050, 1024 x 128, fixed synthetic activation, two sets of input bytes.
Device asleep at completion. Six warm RunSync calls per graph. Direct LUT to floating
MatMul median 15.421 ms, max relative L2 0.0241%. Split arithmetic with explicit
third compensation product median 15.642 ms, max relative L2 0.0367%.
Both use floating BatchMatMulV2. MatMulInteger failed OMG ONNX precheck.
tools/d1_runtime_msd.py generates fresh fixtures with the same shape and activation,
using separate weight seeds. The measurements used the earlier rtbyte fixtures.
A separate compile-only MmadFix probe added loads, M=16 K=64 N=16 and output store.
A4W4 and A8W4 still yielded identical objects. No native integer execution verified.

## Kirin 9050 instruction audit, CANN 9.2.0

Correction to the earlier compile probes. The 5101 MmadFix wrapper dispatches
through dav_5161/kernel_operator_macro_impl.h. The unsupported-type branch
produced no MATMUL_TO_L1 in the A4W4 or A8W4 objects. Direct calls to
matmul_to_cbuf_s4s4 and matmul_to_cbuf_s8s4 failed with
"cannot compile this builtin function yet" in the compiler header lines 1822 and 1821.
The original LoadData2DParams probe also lacked a weight load.

Compile-only control in native-bench/ascendc/d1_l0b_reuse_compile_only.cpp
uses LoadData2DParamsV2. Inspect with llvm-objdump -d on the target object.
At 0x1c0 LOAD_OUT_TO_L0B_2DV2 writes X5. At 0x1e0 and 0x20c
MATMUL_TO_L1.s8s8 reads that same X5 operand, with separate activation loads
and output stores. This establishes compiler emission for two A8W8 tiles.
Numerical behavior, W4 residency, DDR traffic and device timing remain unverified.
