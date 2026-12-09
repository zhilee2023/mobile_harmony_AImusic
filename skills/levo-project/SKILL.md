---
name: levo-project
description: Router skill for the LeVo HarmonyOS repository. Sends model-interface review, CPU inference, ONNX-to-MNN/OM conversion, NPU research, and phone operations to the right handoff document or skill before work starts. Use when a task touches this repository and the right track is not obvious.
---

# LeVo project router

Read `AGENTS.md` first for repository-wide rules (immutable model bundles with new `modelId`, honest reporting, never substitute random weights, keep signing material out of commits). Then route the task:

| Task is about | Go to |
|---|---|
| Music model interface / conditioning review (token vs hidden conditioning, bundle interfaces, prefix construction) | `docs/MUSIC_MODEL_CONDITIONING_HANDOFF.md` |
| CPU inference path (MNN runtime, stream-app 0.6B, threads, precision policies, phone file layout) | `docs/CPU_MNN_AGENT_HANDOFF.md` |
| Model conversion (ONNX → MNN / ATC-OM, toolchains, deployment packaging) | `docs/ONNX_TO_MNN_OM_AGENT_HANDOFF.md` |
| NPU (CANN/NNRT) research continuation and benchmarking | skill `levo-cpu-npu-research-handoff` (`skills/levo-cpu-npu-research-handoff/SKILL.md`) |
| Phone build, signing, install, HDC operation, collecting results | skill `levo-phone-operations` (`skills/levo-phone-operations/SKILL.md`) |
| Replacing model weights/bundles in the Apps | skill `levo-model-adaptation` (`skills/levo-model-adaptation/SKILL.md`) |

Additional pointers when the task spans tracks:

- Replacement/deployment details: `docs/MODEL_DEPLOYMENT.md`; measured status: `docs/PROJECT_SUMMARY.md`.
- Research/product App runtime changes build with `build.ps1 -WithMnn` or `tools/build_music_app.ps1`; the independent `stream-app` and `llm-operator-app` build through their own scripts (see `levo-phone-operations`).
- Keep the tracks separate in every report: training status, speeds, and quality claims do not transfer between the public Mixed LM, the stream-app LarkStudio bundles, and the operator research App.
