---
name: ascendc-kirin-migration
description: Migrate Ascend C operators from cloud Linux development to Kirin HarmonyOS devices through matching mobile CANN toolchains, ONNX registration, OMC compilation and real-device correctness/performance checks. Use for fused RMSNorm, RoPE or related custom kernels, not ordinary music-model replacement.
---

# Ascend C cloud-to-Kirin migration

Deliver a reproducible source → target-chip build → phone execution → numerical comparison chain. Keep cloud simulation, model conversion and actual device execution as separate results.

## Discover the actual environment

Find the active project and any AGENTS.md before editing. In the LeVo repository, use `docs/ASCENDC_CLOUD_TO_DEVICE.md` for the command tutorial and `tools/prepare_kirin_fused_ops.py` for checked semantic controls and explicit fused-import experiments. Read [references/current-evidence.md](references/current-evidence.md) when assessing the existing Kirin9050 setup.

Query the connected device through the chosen HDC target for `ohos.boot.chiptype` and `const.hiai.vendor.hiaiversion`. Record SDK/API, model IO dtype, layout, normalization/attention semantics and the source revision. For multiple devices, select the intended target before mutation.

Use the established authorized SSH connection and host-key checking. Keep server addresses, private-key paths and signing material outside published reports. This skill does not authorize messages, publication or unrelated system changes.

On small cloud hosts, check available RAM, swap, temporary space and disk before running the compiler. Use bounded compilation, a recorded task PID and a timeout; obtain worker-control options from the installed tool rather than guessing flags. Do not launch extra compiler jobs while SSH responsiveness is degraded.

For a Linux systemd user session, [scripts/compile_omc.py](scripts/compile_omc.py) preserves the command, logs, resource budget, artifact hash and completion state. Configure limits for the actual host. The installed TE compiler reads `TE_PARALLEL_COMPILER`; knowledge-bank worker controls alone do not limit TE workers. A wrapper exit code 0 can coexist with an earlier graph-split failure: inspect `graphSplitReportedFailure` and `omgReportedSuccess` separately. Passing a built-in OMG control does not validate custom Ascend C delegation.

## Choose a real migration route

- Standard graph route uses built-in operators and portable OM. It may be a useful numerical/control fallback but is not proof of a custom fused kernel.
- Custom Ascend C route needs a matching mobile CANN compiler, runtime support and a complete vendor operator package. ONNX mapping alone does not supply the prototype, shape/type inference, tiling, kernel or operator metadata.
- Check current official mobile installation instructions. The official recipes now list a mobile-station toolkit, CANN Kit extension and separate Kirin9050 package. Do not substitute the similarly numbered generic Ascend server toolkit. Do not assume a chip is unsupported because an old local DDK lacks its plugin.
- Inspect actual compiler help, installed platform/OPP files and a minimal conversion. Never rename a Kirin9030 OMC or its target metadata to claim Kirin9050 support. Preserve the old working toolchain and use a separate install prefix.

## Port and build on Linux

1. Freeze the reference semantics and generate golden inputs/outputs. Include a simple checked control plus representative model inputs. Distinguish synthetic fixtures from trained-model validation.
2. Start with the official AddCustom sample when validating a new toolchain, then port the chosen kernel. Check target support for each vector/Cube/copy/synchronization API and dtype. Query target resources for tiling rather than copying server core counts, UB size or architecture-specific instructions.
3. Implement host `OpDef` input/output schemas, shape and dtype inference, attributes, tiling and the correct target configuration, together with the kernel and ONNX registration. Keep epsilon, RoPE pairing, causal masks and KV positions consistent.
4. Build/install into the matching isolated vendor environment. Verify the installed metadata, host library and target kernel artifacts, not only a successful shared-library compiler exit.
5. Run CPU golden checks and target-specific simulation where available. Report simulation as simulation. Then use ATC with the actual supported `--soc_version` and `--target=omc`. For old OMG, inspect its `--platform` syntax instead of mixing flags.
6. Preserve the command, toolchain/package hashes, log, source commit and OMC hash. If conversion fails, isolate importer, prototype/type inference, tiling, kernel compilation and packaging failures before retrying.

For RMSNorm, FP32 input/output labels do not establish FP32 internal reduction. Require float square, sum, division, epsilon and normalization until the final output conversion. Test both tiny and large magnitudes; fixed prescaling previously improved high values but damaged low values. For RoPE, verify half-split versus interleave, sin/cos order, head dimensions and position offsets. Do not move Q/K RMSNorm across RoPE without proving equivalence.

## Transfer and execute on the phone

Cross-compile the host harness with the HarmonyOS ARM64 SDK. Transfer the target OMC, harness, input and golden data through the authorized HDC connection, verifying hashes on both ends. In Windows, use absolute backslash source paths. Ensure the remote destination is an existing directory or an explicitly created file to avoid HDC path ambiguity.

Use the project's NNRT/CANN loader or a dedicated signed diagnostic App. In the LeVo probe, `manifest.json` requires `scope` and `cases`; each case has `id`, `model`, `input`, `reference`, `inputShape`, `outputShape`, `placement`. Names are relative to the fixture directory. For OMC set the manifest `format` to `omc`. The generic probe requires exactly one FP32 input and one FP32 output; add explicit adapters or use a different harness for other contracts.

Separate compatibility/load, Build, executor creation, input copy, RunSync, output copy and correctness. Request NPU and disable/read back fallback when supported. Claim individual hardware placement only when a real device trace establishes it. A registry entry, successful option setter or CPU simulation is insufficient.

Use the requested numerical tolerance; otherwise state and retain the project's 1% relative-L2 guard. Also check finite values, absolute errors and sensitive output decisions. Warm timing excludes initialization; report first and warm runs separately. Record device temperature and screen/runtime state, process RSS and its scope. Do not call RSS dedicated VRAM.

After the single operator passes, test a real block, full Prefill/KV and subsequent Decode before product integration. Measure extra layout/copy/synchronization costs in any CPU/NPU split. Report music quality only after actual audio generation and listening checks.

## Record and stop conditions

Keep artifacts and raw logs under the task's local report directory, preserve previous experiments and add one aggregate report entry. In LeVo use `reports/levo-test-report.json`. Publish only when requested and exclude toolchains, credentials, weights and raw user data.

When the exact compiler/platform is unavailable or a reproducible failure blocks the next stage, preserve the first actionable error and complete independent controls and documentation. Do not repeat target variants without a changed hypothesis. State which artifact is missing and the next evidence needed; do not report an unexecuted migration as successful.

If Claude collaboration is requested, pass this skill plus anonymized fixture/measurement details, a bounded scope and budget. Verify its proposal with actual commands; guessed flags or architecture assumptions are not evidence.
