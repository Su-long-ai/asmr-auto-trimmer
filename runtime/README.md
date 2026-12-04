# ASMR Auto Trimmer v0.3.0 runtime

This directory is the versioned runtime payload downloaded by `ASMR-Auto-Trimmer-v0.3.0.exe`.

Normally you do not run files here manually. The launcher downloads this payload to `%LOCALAPPDATA%\ASMR-Auto-Trimmer\0.3.0`, runs `setup.ps1` once to create a managed CUDA Python environment and fetch pinned model assets, then invokes `engine.py`.

The runtime uses the full V9 Core standard pipeline. V9 remains an incremental veto on V7-kept 12 s windows; it is not a whole-track global classifier.

For installation verification, run:

```powershell
.\.venv\Scripts\python.exe .\verify_install.py
```

Large model weights and third-party source trees are intentionally fetched at setup time rather than stored in the Git repository or runtime zip.
