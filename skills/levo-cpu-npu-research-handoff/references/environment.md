# Environment: Windows host, remote Linux compile host, HarmonyOS device

## Which task runs where

| Machine | Tasks |
| --- | --- |
| Windows (repo checkout) | Code edits; Python unit tests (`python -m unittest discover -s tests -v`); building the ARM64 probe harness with the HarmonyOS SDK CMake; driving `hdc` for device control, transfer, and result collection; report writing and sanitization |
| Remote Linux (Ubuntu, authorized SSH alias) | ONNX→OM/OMC conversion (ATC/OMG), Ascend C operator compilation, ONNX bridge (requires Python 3.10) — everything that needs the mobile CANN toolchain. This project's verified compile host is Ubuntu Linux; Windows is used for repo work and HDC, and compiling in any other environment requires validating the matching official mobile package there first |
| HarmonyOS phone (Kirin9050) | All probe execution and timing: NPU/CANN prefill/decode/DiT/VAE runs, RSS and temperature capture. Nothing counts as measured until it runs on-device |

## Repo discovery

Work from the LeVo checkout; never assume a fixed absolute path. From any directory inside it:

```sh
git rev-parse --show-toplevel
```

Read `AGENTS.md` and `docs/INFERENCE_PATHS.md` at the repo root. All commands in this skill are repo-relative.

## Remote Linux compile host

Access only through the user's pre-configured SSH alias (e.g. `ssh <levo-build-host>`): the alias, key file, and host-key pinning live in the user's SSH config, never in the repo, reports, or this skill. Do not read, print, or copy private keys; do not disable strict host-key checking; do not use raw IPs or credentials in commands or logs.

Required stack:

- **OS:** Ubuntu Linux — this project's verified compile host, not a categorical platform claim. Compiling under any other OS requires validating the matching official CANN mobile-station package on that OS first. The CANN compilers are memory- and disk-hungry: before every compile run `df -h / /dev/shm` and `free -m`, and re-check each session. The authorized host at handoff time was extremely tight (root partition ~200 MiB free, ~3.7 GiB RAM, ~1.9 GiB swap, ~1.8 GiB `/dev/shm`). Never run unbounded parallel conversions, never delete historical artifacts or install large dependencies to make room, and use bounded compilation with a recorded task PID and timeout. If SSH responsiveness degrades, do not launch more compiler jobs.
- **CANN mobile toolchain:** the mobile-station toolkit + CANN Kit extension + the **separate Kirin9050 plugin package** (handoff-time version: mobile CANN 9.2.0). Do not substitute the similarly numbered generic Ascend server toolkit, and never rename another SoC's OMC or its target metadata to claim Kirin9050 support. Preserve old working toolchains; install new ones under separate prefixes.
- **Python 3.10 (cp310)** for the ONNX bridge — use a dedicated venv; other versions break the bridge.
- **Compilers:** ATC with the actually supported `--soc_version` and `--target=omc` for SoC-specific OMC, or OMG with its own `--platform` syntax for portable OM (do not mix flags between them). Tool state is recorded in a toolkit-status JSON next to the install; verify the toolchain and every produced artifact by SHA256.

Setup and verification sequence on a new or reconnect host:

1. `ssh <levo-build-host> 'uname -a; df -h / /dev/shm; free -m'`
2. Confirm the toolchain directory, Kirin plugin presence, and the cp310 venv exist and hash-match the recorded values.
3. Convert a known-good small ONNX fixture first; only then the real graphs: `python3 tools/benchmark_kirin_cann.py convert <remote-fixture-dir> --compiler atc|omg ...` (full command surface in `docs/KIRIN_CANN_BENCHMARK.md`).
4. If conversion fails, isolate importer, type inference, tiling, kernel, and packaging failures before retrying; preserve the first actionable error.

## Windows build of the device harness

Build the repo's native CMake project (`native-bench/`) with the HarmonyOS (DevEco-style) SDK toolchain — `cmake` lives in the SDK's `native/build-tools/cmake/bin`. Use an out-of-tree build directory (repo convention: `native-build/`):

```sh
cmake --build native-build --target levo_stream_npu_probe levo_stream_chain_profile levo_stream_kv_probe
```

Prerequisites: a matching HarmonyOS SDK and the MNN ARM64 archive, both configured in the user's environment — the SDK, weights, and signing material are never in the repo and never public. Rebuild after any change under `native-bench/` before measuring. App changes additionally need `build.ps1 -WithMnn` or `tools/build_music_app.ps1`; pure research-probe changes do not require a full App build.

## Phone connection (HDC)

Use `hdc` from `PATH`, or from the configured SDK toolchains directory when PATH is not set. Re-enumerate before every session and select the intended target; device serials are user-private — treat them as credentials and reference them via a placeholder or the currently authorized value:

```sh
hdc list targets
hdc -t <authorized-device> shell 'param get ohos.boot.chiptype; param get const.hiai.vendor.hiaiversion'
hdc -t <authorized-device> shell 'hidumper -s PowerManagerService -a -s | head -8; cat /sys/class/power_supply/Battery/temp'
```

At handoff the target answered `Kirin9050` with CANN `111.636.120.010`. Before timing: confirm the screen is awake, the battery temperature is stable, and idle memory is available. An empty `hdc list targets` result means **no measurement**: check the local `hdc`, cable, and authorization, request user action if needed, and never claim a device run that did not happen. After any reconnect, re-verify previously staged fixtures for existence, identity, and SHA256 before reuse.

Optional phone-side fixture roots should be injected as environment variables/placeholders (e.g. `LEVO_PHONE_ROOT=/data/local/tmp/<task-dir>`) rather than hardcoded absolute paths, so the skill stays portable; never copy user weights or captures to public locations.

## Artifact transfer

1. Package on Windows: `python tools/benchmark_kirin_cann.py pack <fixture-dir> <phone-dir>` — verifies SHA-256 and writes an input/reference/manifest bundle.
2. Push with absolute source paths (`hdc file send <abs-local-path> <abs-remote-path>`); on Windows use backslash source paths. Ensure the remote destination directory exists, or the target is an explicitly created file, to avoid HDC path ambiguity.
3. Verify hashes on both ends. Run probes in a fresh `/data/local/tmp/<new-task-dir>`; never overwrite existing fixtures; for multi-GiB models create on-device symlinks instead of copies, and keep an eye on device storage.
4. Pull results and raw logs back to `reports/local/<task>-<date>/` on the Windows side.

## Missing artifact recovery

1. Before executing, check existence and SHA256 of every input the run expects (fixtures, prefix KV, condition tables, OM/OMC models, aux mean/std files).
2. If something is missing, regenerate through the documented generators rather than hand-crafting data: `tools/prepare_kirin_music_greedy.py` (RoPE/mask fixtures), `tools/benchmark_kirin_cann.py fixtures|existing|pack`, and the prefill/decode export tools in `tools/`.
3. If regeneration needs user-owned weights or captures that are absent, stop and record exactly which artifact is missing, its expected hash, and the next evidence needed. Do not substitute random tensors, a different model, or the synthetic diagnostic chain for a real fixture.
