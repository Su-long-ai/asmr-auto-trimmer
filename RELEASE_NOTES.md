# v0.7.2 — Existing Environment Reuse

Installer/runtime hotfix only. Audio decisions remain identical to v0.7.0 Boundary Refiner.

- Added validated reuse of an existing compatible Python + CUDA + model environment.
- Added local reuse profile support via %LOCALAPPDATA%/ASMR-Auto-Trimmer/reuse-profile.env or equivalent ASMR_* environment variables.
- Environment check now distinguishes managed assets from reusable existing assets.
- Reuse validation checks pinned torch/torchvision/sklearn/joblib versions, CUDA availability, all required model files, M2D source and exact checkpoint size.
- A valid reusable environment skips Python, PyTorch and multi-GB model downloads.
- Only the small runtime adapter is updated before VERIFY_OK.
- Added ASMR_MODEL_ROOT support throughout runtime model resolution.
- Normal resumable install remains fallback when reusable assets are incomplete.
- Pause / Continue / Cancel remain supported.
- No change to Boundary Refiner model, thresholds or cut geometry.
