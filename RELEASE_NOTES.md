# v0.7.6 — NextGen Precise and reliability

- The default NextGen preference heads, thresholds and KEEP optimization objective are unchanged.
- Optional Precise mode now connects through the actual Windows launcher and CLI. Only guarded FULL_DELETE can change a KEEP plan, with exact original-plan rollback; missing optional assets fall back to the default.
- Warm cache processing avoids unnecessary Torch/Silero imports; bounded rolling temporal features reduce peak memory without changing scores. Native source-sample timing and bounded Precise decoding are corrected; two-worker render remains opt-in with collision fallback.
- Recursive album scans ignore generated products and configured nested output trees; explicit single-file input is still supported.
- The installable launcher validates the complete versioned runtime inventory before use and checks downloaded archive contents before updating the local runtime. The ordinary installation, resumable download and compatible-environment reuse flow remains available.
- Optional ATST checkpoint is not bundled or downloaded during normal setup. Its explicit installer uses the pinned upstream release, size and SHA-256.

# v0.7.5 — NextGen Performance

v0.7.5 freezes the v0.7.4 KEEP-first decision geometry and changes only the execution path. On the 90-minute cold benchmark, the NextGen decision path improved from 65.26 s to 34.09 s (1.91×) while preserving all 41 KEEP intervals and the exact 0.1949148409341625 keep ratio.

- Bit-identical M2D TorchScript runtime; falls back safely when unavailable.
- Exact f32 streaming from FFmpeg into the existing batch-6 M2D path.
- Shared rolling prefix sums for the frozen 6 s / 12 s temporal views.
- Single background planner overlaps the next file with the current file's render; a long-track overlap test improved 26.79 s → 15.26 s with identical next-file KEEP geometry.
- New installs generate only the 357 MB traced runtime artifact instead of also keeping the redundant ~356 MB slim checkpoint.
- No new classifier, veto rule, threshold, boundary rule, or DP policy was promoted.

# v0.7.4 — NextGen Continuous Good Segments

v0.7.4 promotes the KEEP-first architecture to the default GUI mode while retaining the v0.7.3 Standard/Aggressive pipelines as fallbacks.

## New default architecture

- M2D-CLAP-2025 features are extracted once per source and cached.
- Two frozen preference heads score KEEP and DELETE evidence.
- 2/6/12 s local context and 60 s track-relative contrast provide temporal context.
- An exact global DP finds continuous KEEP spans and penalizes fragmentation.
- Final audio is rendered directly from the original source in one FFmpeg graph.
- Cached sources bypass the heavy torch/M2D import path.

## Product gate

Exact source-wide OOF DP geometry on 422 labeled segments / 98 sources:

- accuracy 86.51%
- KEEP recall 91.21%
- DELETE recall 81.74%

This clears the frozen 85% / 90% / 80% targets without adding V7/V12/V13 residual veto layers back into the NextGen decision path.

## Real-track validation

- 75.8-minute cold NextGen decision: ~28.7 s.
- 89.2-minute cached plan: ~1.25 s.
- 89.2-minute direct FLAC render benchmark: 41 KEEP spans in ~17.3 s.
- Full `engine.py` smoke: return code 0, ok=1, rejected=0, failed=0, 20.56 s wall; decision 4.1 s + render 13.1 s.
- M4A output geometry matched prediction within 0.0002 s.
- Relevant regression suite: 48/48 PASS.
- Freshly extracted packaged runtime: VERIFY_OK with the validated external CUDA environment.

## Product UI / output

- Windows launcher exposes NextGen / Standard / Aggressive.
- NextGen is selected by default and labeled recommended.
- NextGen single-track output supports FLAC / WAV / M4A / MP3.
- tracks / merged album FLAC / both remains supported.

The long-track Standard speed work remains available as a fallback path but is no longer the main product direction.
