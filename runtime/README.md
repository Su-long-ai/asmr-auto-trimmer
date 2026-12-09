# ASMR Auto Trimmer Runtime v0.6.0 RC1

This directory is the runtime payload for the v0.6.0 RC1 Windows bootstrap.

RC1 keeps the V11 production core and adds two narrowly scoped residual vetoes:

- V12 stereo-asym residual veto: quiet-channel flux CV >= 1.75 and channel RMS-CV gap >= 0.806281476020813.
- V13 temporal-pair residual veto: q-minus-loud dlog p95 >= 0.0022 and RMS p95/p50 difference <= -2.8, only on runtime-realizable eligible phase geometry.

The V10 rescue and V11 guard remain unchanged. Quiet, discontinuity, dense-speech,
ASR, post-audit and final product-quality cuts remain authoritative.

This is an RC1 shadow candidate; production remains v0.5.0/V11 until package and
full-source regression gates pass.

For a manual runtime install:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\.venv\Scripts\python.exe .\verify_install.py
```

Core model/source revisions are pinned by `prefetch_models.py`, `setup.ps1`,
and `THIRD_PARTY.md`. The public runtime contains no source ASMR audio, human
label store, blind-review clips, source-to-label mappings, or user-specific
development paths.
