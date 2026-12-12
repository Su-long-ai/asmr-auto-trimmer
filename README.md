# ASMR Auto Trimmer v0.7.5 — NextGen Performance

v0.7.5 keeps the v0.7.4 KEEP geometry frozen and makes the same NextGen decisions substantially faster: bit-identical traced M2D loading, exact f32 streaming decode/encode, shared temporal prefix sums, and one-file-ahead batch planning during render.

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
Standard and Aggressive remain available as explicit legacy fallbacks.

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

## Output

The Windows launcher defaults to **NextGen 连续好段（推荐）** and exposes:

- processing modes: NextGen / Standard / Aggressive;
- NextGen single-track formats: FLAC / WAV / M4A / MP3;
- output layouts: tracks / merged album FLAC / both.

Source files are never overwritten. Album-only deletion of individual products still occurs only after the merged FLAC is created successfully.

## Environment and packaging

The EXE remains a small Windows bootstrapper. It downloads the matching `runtime-v0.7.5.zip` and reuses an already validated CUDA/Python/model environment when available. Large third-party model weights are not bundled in the release.
