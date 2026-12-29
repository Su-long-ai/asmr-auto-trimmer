# ASMR Auto Trimmer v0.7.8 (local candidate) — NextGen Studio

v0.7.8 simplifies the launcher to NextGen only, adds exact multi-file selection and whole-window drag-and-drop, and offers concise progress with a full diagnostic log toggle. The default NextGen and optional Precise decision logic remain identical to v0.7.6. The resizable workspace has matching light/dark appearance, native high-DPI rendering, coherent dropdown menus, drag-and-drop source selection, an actual task clock, and efficient hover/press animations. Existing installation and local environment reuse remain available.

![Studio workspace (dark)](docs/screenshots/workspace-dark.png)

[Light appearance](docs/screenshots/workspace-light.png)

The previous v0.7.6 release also bounds selector memory, defers heavy imports on warm cache paths, improves source-clock handling, and excludes prior outputs from recursive rescans. The installable launcher checks the complete embedded runtime identity before use. The normal installer and reusable-environment path are retained.

v0.7.6 keeps the v0.7.5 default NextGen decision policy unchanged and adds an explicit NextGen 精确强化 option. Precise mode may apply only guarded FULL_DELETE actions that survive the frozen good-island rescue ensemble; PARTIAL remains shadow-only. The optional ATST checkpoint is never downloaded by normal setup, and missing assets safely fall back to the original NextGen KEEP plan.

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
Standard and Aggressive remain available only through the legacy CLI for compatibility.

## NextGen precise mode

- GUI: enable NextGen 精确强化（更慢）.
- CLI: add --nextgen-precise to runtime/engine.py (launcher adapter) or asmr_batch_trim.py. The option is off by default and ignored outside NextGen mode.
- First use: explicitly run runtime/install_precise_model_pack.ps1 after normal setup.
- Optional checkpoint: ATST-F_strong_1.pt, 344,480,550 bytes, pinned SHA256 fbf2577958e3648d55ee8cea7e0e5260c4505fb0c13964e1ec81bc367cee5eda.
- Missing or broken optional assets: fail-safe to the unchanged default NextGen KEEP geometry.
- Every applied guarded FULL_DELETE plan stores exact original KEEP intervals for rollback.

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

The Windows launcher defaults to **NextGen 连续好段（推荐）** and exposes:

- fixed processing mode: NextGen;
- NextGen single-track formats: FLAC / WAV / M4A / MP3;
- output layouts: tracks / merged album FLAC / both.

Source files are never overwritten. Album-only deletion of individual products still occurs only after the merged FLAC is created successfully.

## Environment and packaging

The EXE remains a small Windows bootstrapper. It downloads the matching `runtime-v0.7.8.zip` and reuses an already validated CUDA/Python/model environment when available. Large third-party model weights are not bundled in the release.
