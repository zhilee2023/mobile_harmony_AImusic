---
name: levo-phone-operations
description: Portable HarmonyOS phone operations for this repository - HDC enumeration, screen/temperature state checks, building stream-app and llm-operator-app, signing, installing HAPs, and collecting private on-device results without committing device identifiers. Use for real-device deploy, run, and result collection; not for model training, conversion, or NPU research itself.
---

# LeVo phone operations (HarmonyOS, HDC)

Operate whichever HarmonyOS phone the user authorizes this session. Every command here is portable: no device IDs, serial numbers, or private IPs are baked in, and none may be added.

## Enumerate and select the device

- `hdc list targets` — re-run every session and every round. An empty list means **no measurement**: check the local `hdc`, cable, and authorization, and never claim a device run that did not happen.
- Use the target shown by that list (`hdc -t <target> ...`), re-confirmed each round. Treat device serials as credentials: never hardcode them in scripts, docs, or reports; write `<authorized-device>` placeholders instead.
- Context when needed: `hdc shell 'param get ohos.boot.chiptype'`, `hdc shell 'param get const.hiai.vendor.hiaiversion'`.
- Prefer USB. If a network target is offered, never record its private IP anywhere.

## Screen and temperature state

- Before and after any timing run: `hdc shell 'hidumper -s PowerManagerService -a "-s"'` to confirm the screen is awake and record the state.
- Screen-off or background/asleep periods disqualify a run as official timing (numerics-only evidence) and must be flagged in the report.
- Record battery temperature and its drift. Sensors are sampled host-side (~5 s interval into the same test JSON telemetry); internal sensor values are not case-surface temperature, and battery-side power is not whole-device or App power. Missing nodes stay null — do not fill zeros.

## Build stream-app and llm-operator-app

- `powershell -NoProfile -File tools/build_stream_app.ps1` (bundle `com.zhilee.levostreamlab`)
- `powershell -NoProfile -File tools/build_llm_operator_app.ps1` (bundle `com.zhilee.llmoperatorlab`)
- Both wrap the DevEco hvigor `assembleHap --no-daemon` build and rely on locally injected, git-ignored SDK/MNN cmake files (`stream-local.cmake`, `operator-local.cmake`). Never commit those files.
- Signed HAP output: `<project>/entry/build/default/outputs/default/entry-default-signed.hap`.

## Sign

- Configure signing per project in DevEco (Project Structure → Signing Configs), automatic or manual.
- Keep all signing material — keys, certificates, profiles — and local SDK configuration out of commits. Stage files explicitly by path when anything must be committed.
- First builds from templates need DevEco to generate the local build profile and signing; see `docs/INSTALL_ON_ANOTHER_PHONE.md` for onboarding steps.

## Install and launch

- `powershell -NoProfile -File tools/deploy_stream_app.ps1` or `tools/deploy_llm_operator_app.ps1` — pushes the signed HAP to `/data/local/tmp` and installs with `bm install -p <remote>.hap -r`.
- Restart cleanly before measuring: `hdc shell 'aa force-stop <bundleName>'`, then launch with `aa start -a EntryAbility -b <bundleName>` (pass App-specific diagnostic parameters as needed).
- Verify the install actually replaced the previous build (report HAP SHA256) before attributing results to new code.

## Collect private results

- Transfer with absolute paths both ways: `hdc file send <abs-local> <abs-remote>` (Windows source path uses backslashes) and `hdc file recv <abs-remote> <abs-local>`; destination directories must exist.
- Verify `sha256sum` on both ends before using staged fixtures or trusting pulled results; run device work in a fresh `/data/local/tmp/<new-task-dir>`.
- Pull on-device reports/logs, then merge into the single `reports/levo-test-report.json` preserving historical sections (see the `tools/merge_phone_validation.py` pattern for hash-verified merging).
- Before anything leaves the machine: strip device serials/UDIDs, private IPs, and account data. Publish only within the user's authorized scope.
- Every report records: effective audio duration, stage/whole RTF, requested recipe, HAP/model hashes, memory scope (RSS is not dedicated VRAM), and background/asleep periods.

## Honesty constraints

- **Never claim the whole app (music LLM+DiT+VAE chain) runs on NPU.** On-device NPU evidence so far is probe/replay-level only; whole-app NPU inference is not validated and the apps have not switched to NPU.
- `hdc list targets` empty = no measurement. Do not fabricate, extrapolate, or repurpose host-side numbers as device numbers.
- Verify actual selected-bundle generation on the phone for runtime changes; CLI diagnostics do not substitute for App acceptance.
