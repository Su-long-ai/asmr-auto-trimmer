# v0.8.1 lean DirectML release verification

- Complete fresh-install network exercise in an empty independent Windows runtime: actual official uv and CPython 3.11.9 downloads, seven pinned runtime distributions, separate CPU-only PyTorch 2.13.0/torchvision/ONNX converter, pinned M2D source and 1,469,703,420-byte original release ZIP. The first conversion exposed a required canonical model-parent directory; the installer was fixed and the same fresh environment successfully resumed from verified downloads. No original userdata or previous environment changed.
- The compiler regenerated a 342,779,679-byte FP32 model, SHA-256 `275523648c6f5436bd20d2a48e7b2a66f0f4d0f0ac3fe066ddd25284dfe8b033`, byte-identical to the earlier independently evaluated ONNX graph. CPU eager versus trace comparison was exact on four deterministic input windows; actual DirectML calibration max absolute deviation 6.29425e-5, mean 1.07853e-6, all profiled nodes on RTX 4060 GPU. The one-time builder, original weight and archives were removed. No Torch/ONNX compiler package remains in the ordinary runtime.
- Measured clean install before decision caches: 630,601,384 logical bytes, including isolated Python, uv repair tool, tracked runtime and model. Persistent Python distributions 159,795,384 bytes + model 342,779,679 bytes = 502,575,063 bytes versus the prior 4,766,461,479-byte CUDA core plus trace (89.46% reduction). FFmpeg and NVIDIA driver already existed on the validated machine; additional installation size and Wi-Fi/network download peaks are not included in the steady-state number.
- Controlled independent backend benchmark: six unique complete audio tracks, 201.02 minutes, 12 paired cold/warm results; all KEEP intervals and every corresponding rendered file SHA-256 exactly equal. Two interleaved repetitions of the same 66.54-minute pair: median cold wall 15.82 s CUDA vs 12.36 s DirectML; warm 5.51 vs 5.57 s; four additional tracks cold 20.68 vs 20.56 s. Peak working set of pair about 1.82 GB vs 1.16 GB. Internal floating point is not bit-identical: maximum pooled-feature difference 2.97e-5 and utility difference 1.19e-4. This is finite-cohort parity, not a global numerical equivalence claim.
- Actual integrated versioned Windows launcher on freshly prepared DirectML: both cold and warm exact selected multi-file pipeline reproduces v0.8.0's two separate FLACs and merged FLAC byte-for-byte (6/6); checked warm cache has no Torch or ORT import. The four extra original audio sources stopped being available after the earlier independent test; the fresh graph is byte-identical to that benchmark's graph, but those four could not be repeated through the integrated launcher.
- Actual existing CUDA compatibility profile verified by the candidate launcher and real multi-file outputs match reference (3/3). Native layout/picker/drop/log/screenshot contracts passed. Versioned archive rejects old, tampered and unexpected-member payload; no new upstream model asset or source, personal audio, labels or machine paths bundled.
- 105 Python regressions pass, including backend cache namespace, malformed/missing/tampered graph receipt and old trace tests. Upstream NTT M2D evaluation-only license restrictions are explicitly documented; only users with applicable authorization should obtain/convert upstream assets locally. This is not an unrestricted M2D distribution.

## v0.8.1 release asset SHA-256
- `ASMR-Auto-Trimmer-v0.8.1.exe`: `f3c7361588fe27ad7a4c58a1911a6b9664160552f6f722ed053a50bab7a22524`
- `runtime-v0.8.1.zip`: `951777ba113e39be3340bf4580cab9fccbfeff4fc870550211d5a3ad6826f253`
- `SHA256SUMS.txt`: `b9266840d84af1dd3012b5ce5be746bffc983a11a06541b40c2e6453068811b8`

---

# v0.8.0 lean-runtime release verification

- The steady-state ordinary NextGen Python dependency closure was exercised in an isolated Python environment with exactly 11 installed distributions. PyTorch CUDA and NumPy plus nine dependencies occupy 4,409,132,599 logical bytes (4.11 GiB); the CUDA PyTorch distribution alone accounts for 4,228,275,730 bytes. These are component sizes, not a measurement of all occupied machine storage.
- The separately staged 20-distribution compiler closure occupies 222,767,411 logical bytes. The exact trace was regenerated from the 1,694,677,655-byte pinned source checkpoint and pinned upstream source, comparing eager and reloaded TorchScript results bit for bit. The generated trace is 357,328,880 bytes and its receipt binds provenance and SHA-256. Verification without the original source checkpoint or compiler dependencies passed a real CUDA forward (shape 1x62x3840).
- New installs no longer fetch the legacy Whisper/CLAP/VoiceCLAP/VocalBurst model assets (measured previous asset sizes total approximately 1.706 GB). After verified trace compilation, the installer retires only its own original 1.695 GB checkpoint and temporary builder. Combined retained-model reduction is approximately 3.40 GB against keeping both the trace and original checkpoint plus these older assets. The retained Python package closure plus trace is approximately 4.77 GB (4.44 GiB), excluding Python itself, FFmpeg, source code, temporary downloads, decision/audio caches, and unrelated local assets. Peak installation storage is higher.
- The real versioned native launcher accepted a trace-only environment and processed two existing complete audio sources in exact ordered multi-file mode. Three runs (two cold-cache, one warm-cache), each comprising two standalone FLACs and the merged FLAC, reproduced v0.7.9 exactly: 9/9 byte-identical outputs. No new quality claim or algorithm/model update.
- Installation cleanup block exercised on an isolated installer-owned fixture; redundant source and compiler removed, external original checkpoint digest unchanged. The persistent package set was isolated using the existing pinned package files, and the compiler and GPU smoke were genuinely exercised locally. A complete clean third-party network download was not repeated. Compatible existing installations remain intact.
- Native screenshot examples show the existing NextGen-only workspace using synthetic paths and status. No private audio, preference labels, machine profiles or new upstream weight files enter the release or repository.

- Native package archive validation accepted the versioned payload and rejected old, modified and unexpected-member archives without overwriting the existing model fixture. A local wheel fixture also verified that compiler installation uses the selected managed interpreter and separate no-cache target, rather than the persistent Python package directory.

- 101/101 Python regression tests passed, including exact trace receipt source rejection, metadata corruption, data mutation, and missing-receipt checks. Two additional runs with the final production-package builds reproduced all three reference outputs; 15/15 output files matched v0.7.9 across five real native launcher runs.

## v0.8.0 release asset SHA-256
- `ASMR-Auto-Trimmer-v0.8.0.exe`: `2d625b8c9f51728440ed326795f1469cb12cc6bf3c4813a107eacb9e8c8f4126`
- `runtime-v0.8.0.zip`: `9b64ebe28cf05af45af2d00f9f419b208813961b7396fc70ac803212df214447`
- `SHA256SUMS.txt`: `d6cb6604d4685b42cb8d67b9ec2b2e70c40887e1239f0523e713f9d90b098d18`

---

# v0.7.9 release verification

- 98/98 Python regression tests passed. The removed Precise product CLI option is rejected in all modes, and explicit batch Opt-in fails before input scanning. Ordinary NextGen cannot activate the retired ATST shadow or candidate path even when historical research environment variables are set.
- Native real WinForms control contracts passed: exact multiple-file selection, whole-window drag/drop targets (68), both appearances, minimum/resized layouts, 120 DPI native rendering at 125%, 100 incremental dropdown redraws with zero incorrect selection indicators, button motion, and lossless concise/full-log switching with 600 queued diagnostics.
- Two public screenshots show the native window using synthetic source names and demonstration progress; no private source or log data is displayed.
- The verified 86-member runtime archive passed fresh/upgrade installation and rejects old, tampered and unexpected-entry ZIPs before writing. The existing model fixture was preserved. A compatible external environment and a simulated older fully managed install (using real existing model/Python assets through test-only directory links) both passed actual runtime verification without replacing older adapters or downloading model weights.
- Actual Windows launcher start-button processing of two existing complete audio files, selected as an exact ordered batch, reproduced the previous two single-track FLACs and the merged FLAC byte-for-byte. Reports confirm no Precise activation or extra deletion. No audio/identifiers, verdicts, caches or machine profiles are in public results.
- Public diff and release payload reviewed against v0.7.7: all existing learned binary assets are identical; the retired model-pack installer is excluded. No new upstream checkpoints are bundled. A complete fresh-machine network install was not repeated; no new population-wide accuracy claim is made.

## v0.7.9 release asset SHA-256
- `ASMR-Auto-Trimmer-v0.7.9.exe`: `8eb1660316236c5c0d014a4ddb2b064518e47df028a674f2a2fdb9fc1c075da1`
- `runtime-v0.7.9.zip`: `d4cbea739766f91d12153d7a5c07f89aadcb7b83c12dc668caa7a03c7dcacc41`
- `SHA256SUMS.txt`: `b545360f8b6334e9d63798bc8ccb4d8aef3e5466bb0bf61d1e1c8680b0a6370f`

---
# v0.7.7 release verification

- 92/92 Python runtime regressions and setup/optional-model script syntax checks passed.
- Real Windows launcher visual and control contracts: both appearances, minimum/resized layouts, task-state, drag-and-drop, native scroll and dropdown interactions, Precise control, DPI and motion. 136 native incremental dropdown hover transitions passed without stale selection markers or highlights; all three dropdowns and 40 repeated open/close cycles passed.
- Native system-DPI rendering verified at 125% (120 DPI): client area 1300×888 instead of bitmap-scaled 1040×710. The build embeds the correct manifest. DPI changes between differently scaled monitors have not been separately verified.
- At the final validation display's 60 Hz setting, median animated paint interval was 8.428 ms with zero active animation clients after settling. In the previously validated 240 Hz candidate, median animated paint interval was approximately 4.4 ms. These are native paint update timings, not physical screen/compositor frame rates.
- Versioned payload contains 86 verified runtime files and the identity inventory. A v0.7.6 archive, tampered content and unknown entries are rejected by the v0.7.7 launcher before updating local files. Fresh/upgrade fixture, 0.7.7-to-0.7.6 rollback and re-upgrade pass; existing model fixture remains unchanged. Runtime root selection preserves existing 0.7.6 or legacy environments.
- Actual reusable-environment verification passed. Actual Windows launcher start-button execution of default and Precise modes preserves the previous accepted output bytes, exact guarded rollback and missing-model fallback. Two additional complete-file default outputs also match the previously accepted audio bytes.
- Runtime executable model/code hashes remain unchanged except the launcher-facing version strings, setup version marker and release documentation/manifest. No new user audio, preference records, local profiles, upstream checkpoint files or model weights are included. README preview images use synthetic source/output paths and fixture UI status.
- A complete fresh-machine third-party network installation was not repeated. No new accuracy or model-performance claim is made.

## v0.7.7 release asset SHA-256
- `ASMR-Auto-Trimmer-v0.7.7.exe`: `bd187c987ac681979ac061f76c955dcd554bc7be06ea4cb5af546023e89fd4fd`
- `runtime-v0.7.7.zip`: `53bb58ad7404733becc290f6688878569b301ff4625ddbec717515f7d3e2cd86`
- `SHA256SUMS.txt`: `5a8fab082c81e07f17e5784e6610807a98e965a592ffe81c7bc177bdabc24624`

---

# v0.7.6 release verification

- 92/92 Python regression tests passed.
- Installable C# launcher, tracked runtime package and exact embedded SHA-256 inventory built successfully.
- Correct archive accepted in fresh and upgrade fixtures; old, tampered and unknown-entry archives rejected before writing into the runtime. Existing model fixture preserved.
- Actual reusable-environment verification and ready marker passed with the packaged runtime. Normal setup and optional model-pack PowerShell scripts parse successfully.
- Actual packaged Windows launcher: default rendering is byte-identical to the accepted local candidate on two complete-file regressions; Precise opt-in, exact guarded rollback and missing-model fallback all passed.
- Full runtime text and serialized model metadata checked for local source identifiers; no newly published research corpus, recordings, personal verdict records or upstream checkpoint files. Learned heads retain their inference behavior.
- Scope: a full fresh-machine network installation of all third-party Python/model downloads was not repeated; the compatible local reuse path was actually verified. This release does not claim a new population-wide accuracy score.

## Release asset SHA-256

- `ASMR-Auto-Trimmer-v0.7.6.exe`: `0ac15c898b473c4e9d87d5839c5c1e7b6ec9000325eaa17443957aec6f233975`
- `runtime-v0.7.6.zip`: `0b6c7f676278f36225331fc521bead1205b96ca5ad47ecc5bda88c0c59b28b91`
- `SHA256SUMS.txt`: `97d54c2d50c6f5eefe0c7431c1a6e703281e9fd0b6502d97b759478f7e88aa2a`
