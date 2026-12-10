# ASMR Auto Trimmer Runtime v0.7.3

Audio decision behavior is unchanged from v0.7.2.

engine.py now supports:
- --output-layout tracks
- --output-layout album
- --output-layout both

Album export is a post-processing layer over successful trimmed products and does not alter the classifier/cut decisions.
Existing environment reuse via ASMR_MODEL_ROOT / ASMR_PYTHON and related variables remains supported.
