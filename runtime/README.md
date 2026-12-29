# ASMR Auto Trimmer Runtime v0.7.8 — NextGen Studio

v0.7.8 keeps the validated v0.7.6 audio runtime and preference policy unchanged; only release identity and launcher usability were updated. v0.7.6 also bounds selector memory, defers heavy imports on warm cache paths, improves source-clock handling, and excludes prior outputs from recursive rescans. The installable launcher checks the complete embedded runtime identity before use. The normal installer and reusable-environment path are retained.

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

Legacy Standard/Aggressive remain available through CLI only, not the Windows launcher. Their long-track fast path and rollback variables are retained for fallback compatibility:
- ASMR_LONG_TRACK_FAST=0
- ASMR_LONG_TRACK_PARALLEL_DISCOVERY=0
- ASMR_LONG_CLEANUP_SINGLE_PASS=1 is experimental only

Output layouts remain tracks / album / both; merged albums are FLAC.

## Optional NextGen precise model pack

Default nextgen remains the fast v0.7.5-compatible path. Precise mode is explicit only.

After normal runtime setup, explicitly run install_precise_model_pack.ps1 to install the optional checkpoint. Normal setup.ps1 does not download ATST.

GUI: NextGen 精确强化（更慢）.
CLI: --nextgen-precise.

If the optional pack is missing or invalid, precise mode safely falls back to the original NextGen KEEP plan.
