# ASMR Auto Trimmer Runtime v0.4.0

This directory is the runtime payload downloaded by the v0.4.0 Windows
bootstrap launcher.

The production preference policy is **V10**:

- V9 destructive veto logic is unchanged.
- V10 adds a machine-only M2D/PCA/RBF rescue head for V7-low windows.
- The locked rescue boundary is `q >= 0.91`.
- Rescue evidence is non-destructive and cannot cancel interval-level
  quiet, discontinuity, dense-speech, or V9 veto cuts.
- Human blind-validation collection is disabled by default.

For a manual runtime install:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\.venv\Scripts\python.exe .\verify_install.py
```

The bootstrap normally performs these steps automatically. Core model/source
revisions are pinned by `prefetch_models.py`, `setup.ps1`, and
`THIRD_PARTY.md`.

This public runtime contains no source ASMR audio, human label store,
blind-review clips, source-to-label mappings, or user-specific development
paths.


## V11 Guard
V11 keeps V10 rescue unchanged and subtracts V11 guard-protected spans only from V9 preference-veto cuts. Other destructive layers are unchanged.
