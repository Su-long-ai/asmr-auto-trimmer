# ASMR Auto Trimmer Runtime v0.6.0 — Residual Guard

This is the production runtime payload for v0.6.0.

The V11 core remains unchanged. Residual Guard adds the frozen V12 stereo-asym
and V13 temporal-pair vetoes only on their validated runtime-eligible preference
windows. Quiet, discontinuity, dense-speech, ASR, post-audit and final product
quality authority remain unchanged.

Promotion evidence includes frozen-truth replay gains with unchanged KEEP recall,
packaged bridge 3/3 hit reproduction, two full-source E2E/stress cases, and a
final fresh-extract verify_install pass.

For a manual runtime install:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\.venv\Scripts\python.exe .\verify_install.py
```

The public runtime contains no source ASMR audio, human-label store,
blind-review clips, source-to-label mappings, or user-specific development paths.
