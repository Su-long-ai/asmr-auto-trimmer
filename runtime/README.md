# ASMR Auto Trimmer Runtime v0.7.5 — NextGen Performance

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

Legacy Standard/Aggressive remain available. Their long-track fast path and rollback variables are retained for fallback compatibility:
- ASMR_LONG_TRACK_FAST=0
- ASMR_LONG_TRACK_PARALLEL_DISCOVERY=0
- ASMR_LONG_CLEANUP_SINGLE_PASS=1 is experimental only

Output layouts remain tracks / album / both; merged albums are FLAC.
