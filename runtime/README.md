# ASMR Auto Trimmer Runtime v0.8.0 — NextGen Studio

v0.8.0 keeps the validated ordinary NextGen audio and preference policy unchanged, simplifies exact file selection and retires optional Precise product entry points. v0.7.6 also bounds selector memory, defers heavy imports on warm cache paths, improves source-clock handling, and excludes prior outputs from recursive rescans. The installable launcher checks the complete embedded runtime identity before use. The normal installer and reusable-environment path are retained.

Default product mode: `nextgen`.

NextGen runtime path:
- M2D-CLAP-2025 decision features (cached per source identity)
- frozen KEEP/DELETE heads
- 2/6/12 s local context + 60 s track-relative contrast
- exact global DP continuous-KEEP selection
- direct one-graph render from the original source
- FLAC / WAV / M4A / MP3 single-track output

Frozen selector:
- alpha_local = 0.15
- alpha_interval = 0.85
- beta_contrast60 = 0.25
- bias = 0.25
- segment_cost = 4.0
- min_keep_s = 6.0

OOF exact product geometry: accuracy 86.51%, KEEP recall 91.21%, DELETE recall 81.74% on 422 labeled segments / 98 sources.

`verify_install.py` checks the NextGen heads, metadata schema and selector parameters in addition to the existing CUDA/model environment.

Legacy Standard/Aggressive are archived research paths rather than product modes. Their historical rollback variables remain documented for research:
- ASMR_LONG_TRACK_FAST=0
- ASMR_LONG_TRACK_PARALLEL_DISCOVERY=0
- ASMR_LONG_CLEANUP_SINGLE_PASS=1 is experimental only

Output layouts remain tracks / album / both; merged albums are FLAC.

The retired Precise mode is no longer exposed in the product. The ordinary NextGen policy is unchanged. Historical experiments are retained outside the product.

Lean setup uses only pinned CUDA PyTorch + NumPy and FFmpeg at runtime; M2D compiler dependencies are temporary, and the exact trace is retained with a SHA-256/provenance receipt. No legacy model prefetch; new package installs avoid durable uv wheel caches. Existing shared environments and model assets are never pruned by setup.
