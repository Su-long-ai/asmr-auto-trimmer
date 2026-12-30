# ASMR Auto Trimmer v0.8.1 — DirectML NextGen Studio

v0.8.1 keeps the launcher to NextGen only, adds exact multi-file selection and whole-window drag-and-drop, and offers concise progress with a full diagnostic log toggle. The ordinary NextGen decision logic remains identical to the validated baseline. The optional Precise mode has been retired from the product. The resizable workspace has matching light/dark appearance, native high-DPI rendering, coherent dropdown menus, drag-and-drop source selection, an actual task clock, and efficient hover/press animations. Existing installation and local environment reuse remain available.

Screenshots use synthetic file names and progress for illustration.

![Studio workspace (dark)](docs/screenshots/workspace-dark.png)

[Light appearance](docs/screenshots/workspace-light.png)

**Lean DirectML evaluation runtime (v0.8.1).** The ordinary NextGen path can run with ONNX Runtime DirectML and NumPy, with no permanent CUDA PyTorch installation. The exact same frozen decision heads and render logic are preserved. The M2D encoder is locally generated as FP32 ONNX, calibrated against its pinned source, and receives a separate cache identity. The previous verified compatible CUDA environment remains available as an explicit compatibility fallback; no automatic CUDA package download.

**Third-party model conditions:** M2D/M2D-CLAP is available under NTT's [evaluation license](https://github.com/nttcslab/m2d/blob/master/LICENSE.pdf), which restricts use, modification and redistribution. This project ships its own adapter code, not M2D source, checkpoints, or derived ONNX/trace weights. Obtain the source/assets directly from the upstream owner and use/convert them only with applicable authorization. Do not treat the upstream model as unrestricted open-source software.

The previous v0.7.6 release also bounds selector memory, defers heavy imports on warm cache paths, improves source-clock handling, and excludes prior outputs from recursive rescans. The installable launcher checks the complete embedded runtime identity before use. The normal installer and reusable-environment path are retained.

v0.7.6 preserved the default decision policy. Its optional Precise experiment is retired in v0.8.0.

v0.7.5 performance work remains the default execution baseline: bit-identical traced M2D loading, exact f32 streaming decode/encode, shared temporal prefix sums, and one-file-ahead batch planning during render.

v0.7.4 changes the default product architecture. Instead of repeatedly asking
which windows should be deleted, NextGen scores the whole track for the user's
learned preference and globally selects continuous regions worth keeping.

## Default NextGen pipeline

1. Decode the source once for analysis.
2. Extract M2D-CLAP-2025 decision features once.
3. Apply the frozen dual preference heads plus 2/6/12 s local context and 60 s track-relative contrast.
4. Run an exact global dynamic program to select continuous KEEP intervals (minimum 6 s, with a fragmentation cost).
5. Render those intervals directly from the original source in one FFmpeg graph.

There is no iterative Whisper -> cut -> Whisper loop in the NextGen path.
Standard and Aggressive are retired from the current product; their prior versions and research remain archived.

## Frozen product gate

Exact source-wide DP geometry was evaluated out-of-fold on 422 labeled segments from 98 source files:

- duration-weighted accuracy: **86.51%**
- KEEP recall: **91.21%**
- DELETE recall: **81.74%**

The packaged runtime verifies the frozen NextGen heads and selector parameters so the evaluated policy cannot silently drift.

## Speed

Representative local measurements on the project RTX 4060 Laptop environment:

- 75.8-minute cold NextGen decision: about **28.7 s**.
- 89.2-minute cached decision: about **1.25 s** after the lightweight cache path.
- 89.2-minute product engine smoke: **20.56 s total**, including a **13.1 s** one-pass FLAC render of 41 KEEP segments.

Exact times depend on hardware and codec. M4A/AAC is much slower than FLAC on the current FFmpeg build, so FLAC remains the default.

For large NextGen batches, advanced CLI users can opt into two simultaneous
exports with PowerShell: `$env:ASMR_NEXTGEN_RENDER_WORKERS = '2'`. Analysis
still uses one planner, and both the batch summary and album composition
keep input order. The default remains one export at a time. A shared output
or report target forces single-export mode rather than writing concurrently.

## Output

The Windows launcher uses only **NextGen 连续好段（推荐）** and exposes:

- choose any one or multiple audio files, or drop them anywhere in the window;
- fixed processing mode: ordinary NextGen;
- concise progress, with a full raw diagnostic-log toggle;
- NextGen single-track formats: FLAC / WAV / M4A / MP3;
- output layouts: tracks / merged album FLAC / both.

Source files are never overwritten. Album-only deletion of individual products still occurs only after the merged FLAC is created successfully.

## Environment and packaging

Download the [latest release](https://github.com/Su-long-ai/asmr-auto-trimmer/releases/latest) and run the EXE. Fresh setup retains only ONNX Runtime DirectML, NumPy, FFmpeg, one locally generated verified M2D ONNX graph and frozen preference heads. Under applicable upstream evaluation authorization, the pinned source checkpoint and CPU-only compiler are acquired temporarily and retired after real GPU calibration. No Whisper, separate CLAP, VoiceCLAP, VocalBurst, AudioSetFit, or legacy mode dependencies are downloaded by normal setup. Existing compatible environments are reused without altering them. First setup has a larger temporary download/compilation peak than its steady-state footprint.
