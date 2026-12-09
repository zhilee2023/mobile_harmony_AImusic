---
name: levo-project
description: Router skill for the LeVo HarmonyOS repository. Read AGENTS.md, then send model replacement, CPU/MNN inference, ONNX-to-MNN/OM conversion, NPU/CANN research, VAE/operator research, phone operations, and historical-experiment lookup to the right skill or handoff document before work starts. Use when a task touches this repository and the right track is not obvious.
---

# LeVo project router

Read `AGENTS.md` first for repository-wide rules (immutable model bundles with new `modelId`, honest reporting, never substitute random weights, keep signing material out of commits). The repo maintains exactly two apps: `stream-app` (LeVo streaming lab, `com.zhilee.levostreamlab`) and `llm-operator-app` (LLM operator lab, `com.zhilee.llmoperatorlab`); `app`/`music-app` are local-only history. Then route the task:

| Task is about | Go to |
|---|---|
| Music model interface / conditioning review (4B hidden vs 0.6B token, bundle interfaces, prefix construction) | `docs/MUSIC_MODEL_CONDITIONING_HANDOFF.md` |
| CPU inference path (MNN runtime, stream-app 0.6B/4B, threads, precision policies, phone file layout) | `docs/CPU_MNN_AGENT_HANDOFF.md` |
| Model conversion (ONNX → MNN / ATC-OM, toolchains, deployment packaging) | `docs/ONNX_TO_MNN_OM_AGENT_HANDOFF.md` |
| NPU (CANN/NNRT) research continuation, path boundaries, benchmarking | skill `levo-cpu-npu-research-handoff` (`skills/levo-cpu-npu-research-handoff/SKILL.md`) |
| Reproducible CANN benchmarks from ONNX through ATC/OMG to on-device NNRT | skill `kirin-cann-benchmark` (`skills/kirin-cann-benchmark/SKILL.md`) |
| Custom Ascend C operator migration (fused RMSNorm/RoPE kernels, cloud → Kirin) | skill `ascendc-kirin-migration` (`skills/ascendc-kirin-migration/SKILL.md`) |
| Phone build, signing, install, HDC operation, collecting results | skill `levo-phone-operations` (`skills/levo-phone-operations/SKILL.md`) |
| Replacing model weights/bundles in the Apps (`modelctl`, bundle contracts) | skill `levo-model-adaptation` (`skills/levo-model-adaptation/SKILL.md`) |
| LLM operator research (baselines, candidate kernels, column generation) | `docs/LLM_OPERATOR_LAB.md` (+ `LLM_OPERATOR_BASELINES.md`, `LLM_MULSILU_PILOT.md`, `FREQUENCY_AWARE_COLUMN_GENERATION.md`) |
| Historical experiments, past measurements, what was actually validated | `docs/EXPERIMENT_ARCHIVE.md` (category index; original paths intact) |

All skills are invoked via the Skill tool by `name`, or by reading their `SKILL.md` directly. Skill-to-skill handoff: pass the skill name plus the anonymized task context; never pass credentials or device identifiers.

Quick repo map: `configs/` model profiles and source jobs · `levo_harmony/` conversion/packaging + operator research Python · `runtime/include/levo/` native inference (StreamLab, operator lab) · `native-bench/` probe/CLI harnesses · `tools/` build, deploy, export, benchmark entry points · `experiments/` registered side experiments · `reports/levo-test-report.json` the single unified report · `reports/local/` git-ignored raw artifacts.

Additional pointers when the task spans tracks:

- Replacement/deployment details: `docs/MODEL_DEPLOYMENT.md`; measured status: `docs/PROJECT_SUMMARY.md`; overall navigation: repo `README.md`.
- Path boundary: the apps run MNN CPU only; CANN NPU is a separate experimental path (probe/replay-level, no whole-app NPU, no full-chain NPU audio) — see `docs/INFERENCE_PATHS.md`.
- Research/product App runtime changes build with `build.ps1 -WithMnn` or `tools/build_music_app.ps1`; the independent `stream-app` and `llm-operator-app` build through their own scripts (see `levo-phone-operations`).
- Keep the tracks separate in every report: training status, speeds, and quality claims do not transfer between the public Mixed LM, the stream-app LarkStudio bundles, and the operator research App.
- Check `git status` first; another agent may be running device benchmarks — do not touch its files or start competing runs; coordinate through the user.
