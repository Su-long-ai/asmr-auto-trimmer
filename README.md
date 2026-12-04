# ASMR Auto Trimmer v0.3.0

Windows-first, fully machine-operated ASMR trimming tool. v0.3.0 packages the fuller validated **V9 Full Core** pipeline behind a small bootstrap EXE; normal inference does not read per-album manual timestamps and does not require a final human approval step.

## Download and run

Download these files from the v0.3.0 GitHub Release:

- `ASMR-Auto-Trimmer-v0.3.0.exe`
- `SHA256SUMS.txt`

Run the EXE. On first use it downloads the matching `runtime-v0.3.0.zip`, creates its own managed Python 3.11 environment under `%LOCALAPPDATA%\ASMR-Auto-Trimmer\0.3.0`, installs CUDA PyTorch and pinned model assets, verifies the installation, then runs locally. Later runs reuse that installation.

Requirements: Windows 10/11, an NVIDIA CUDA-capable GPU, Internet access for first setup, and several GiB of free disk space. Audio is processed locally.

## What v0.3.0 does

The standard pipeline combines:

- V7 M2D preference discovery plus the prospectively validated **V9 incremental veto**.
- Stereo CLAP preference evidence.
- Sustained-quiet and discontinuity cleanup with natural-boundary refinement.
- Dense/long real-speech cleanup using faster-whisper confirmation.
- Conservative final target-content review.
- A narrow V9 positive-evidence rescue for the legacy whole-track vocal-prominence gate, preventing a known KEEP false rejection without giving V9 any new deletion authority.
- Lossless FLAC export and per-file JSON/CSV audit evidence.

The launcher lets you select one audio file or an album/folder and choose the output directory.

## V9 rule

V9 is deliberately an **incremental deletion layer**, not a global whole-track classifier:

1. V7 must already keep the 12 s window: `V7 >= 0.5`.
2. Stereo CLAP mean must be `>= 0.35`.
3. When `V7 < 0.95`, stereo CLAP must additionally be `>= 0.53`.

A V7-rejected window gets no new destructive authority from V9.

## Reproducibility

Core model revisions are pinned in `runtime/prefetch_models.py` and documented in `THIRD_PARTY.md`. M2D and AudioSetFit source revisions are fixed by the setup script. Large upstream model weights are downloaded at first setup rather than committed to Git.

The v0.3 release payload is designed not to depend on a developer machine's Hugging Face cache or hard-coded local paths.

## Build

On Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Version 0.3.0
```

This produces:

- `dist/ASMR-Auto-Trimmer-v0.3.0.exe`
- `dist/runtime-v0.3.0.zip`
- `dist/SHA256SUMS.txt`

## Privacy

The public tree contains no source ASMR audio, blind-review clips, human preference-label JSON, or user-specific development paths.

## License

Project code is MIT licensed. Third-party repositories and model weights retain their own licenses and terms.
