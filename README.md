# ASMR Auto Trimmer v0.7.2 — Existing Environment Reuse

v0.7.2 keeps the v0.7.0 Boundary Refiner audio policy unchanged and extends the v0.7.1 installer controls.

Environment behavior:
- Environment check remains read-only/offline.
- A validated reusable environment profile can provide an existing Python runtime, model root, M2D source/checkpoint, and AudioSetFit source.
- Compatible existing assets are reused in place; no duplicate multi-GB model download is performed.
- The launcher validates exact Python package versions, CUDA availability, required model files, and M2D checkpoint size before reuse.
- When a complete reusable environment is found, “安装 / 接入环境” only updates the small runtime adapter and runs verify_install.py against the existing assets.
- If no valid reusable profile exists, the normal resumable managed installation remains the fallback.
- Pause / Continue / Cancel from v0.7.1 remain available.
- Runtime model lookup now honors ASMR_MODEL_ROOT consistently across Whisper, CLAP, VoiceCLAP, vocal-burst and M2D paths.

Reusable profiles are local machine configuration and are not shipped with the public release.
Audio decision behavior is unchanged from v0.7.0/v0.7.1.
