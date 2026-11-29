# ASMR Auto Trimmer

Windows GUI + open-source Python engine for automatically extracting high-value ASMR ear-licking segments from long audio.

This repository packages the current **Machine-Only V3** pipeline developed from preference labels. The inference path does **not** read per-album manual keep/delete timestamps and does **not** require a final human review step.

## Download

Open the latest GitHub Release and download:

- ASMR-Auto-Trimmer-v0.1.0.exe — Windows launcher
- SHA256SUMS.txt — release checksums

The launcher downloads the matching runtime bundle automatically on first use.

> First setup is large: M2D-CLAP-2025 weights are about 1.36 GiB, and SenseVoiceSmall is roughly 1 GiB. PyTorch and other dependencies are also installed locally.

## Usage

1. Run ASMR-Auto-Trimmer-v0.1.0.exe.
2. Choose either:
   - **选音频** — process one audio file, or
   - **选专辑** — recursively process all supported audio under one folder and concatenate surviving segments into one album product.
3. Choose an output directory.
4. Click **开始处理**.
5. The first run installs the runtime and downloads official third-party models. Later runs reuse the local runtime and caches.

Output is AAC 128 kbps, 48 kHz stereo, with short qsin crossfades between retained segments.

Supported input extensions include WAV, FLAC, MP3, M4A, AAC, OGG, OPUS, WMA and ALAC.

## Current Machine-Only V3 policy

The production path is intentionally precision-oriented: it prefers missing some valid material over keeping too much unwanted content.

- Coarse search: 12 s windows / 3 s stride.
- Keep trusted core only when V13 >= 0.85 and V17 >= 0.98.
- Boundary refinement: 3 s windows / 1 s stride, only inside the trusted-core neighborhood.
- Strong boundary: V13 >= 0.85 and V17 >= 0.98.
- Boundary salvage: V13 >= 0.80 and V17 >= 0.995.
- Per-channel SenseVoice/FSMN-VAD speech-density veto.
- A bad channel rejects the whole stereo window; there is no single-channel rescue.
- Sparse speech can only be automatically rescued under very high semantic confidence.
- Final audio is rendered once from source spans and crossfaded.

The small V13/V17 preference heads are included in the runtime bundle.

## Why the EXE is small

The Windows EXE is a bootstrap/UI launcher, not a multi-gigabyte frozen Python image. On first use it installs a private runtime under:

    %LOCALAPPDATA%\ASMR-Auto-Trimmer\0.1.0

It uses uv to provision Python 3.11 and dependencies. Audio inference then runs locally.

This design keeps releases small, makes the Python inference code auditable, and avoids redistributing large third-party model weights.

## GPU / CPU

NVIDIA CUDA is preferred. The installer currently tries the PyTorch CUDA 12.6 wheel when nvidia-smi is available, which is suitable for many RTX 30/40-series systems. If CUDA installation fails, it falls back to CPU wheels.

CPU mode works but M2D inference can be much slower.

## Privacy

Input audio is processed locally. The application does not upload your audio.

The first run accesses the internet only to install dependencies and download third-party model/runtime files from their official sources.

## Third-party models

The project **does not redistribute** M2D-CLAP or SenseVoice model weights.

It downloads:

- M2D source and M2D-CLAP-2025 weights from the official nttcslab/m2d repository/release.
- SenseVoiceSmall and FSMN-VAD through FunASR/ModelScope on first inference.
- uv from the official Astral GitHub release.

See THIRD_PARTY.md for details.

## Reproducibility

The runtime pins the preference-head compatibility stack used during development:

- Python 3.11
- NumPy 1.26.4
- scikit-learn 1.9.0
- joblib 1.5.3
- timm 1.0.31
- nnAudio 0.3.4
- FunASR 1.4.1
- ModelScope 1.39.0

PyTorch is installed separately for CUDA/CPU compatibility.

Each output also receives a .manifest.json containing:

- source SHA-256 hashes,
- selected source spans,
- policy details,
- model-head SHA-256 hashes,
- output SHA-256 hash,
- speech-veto diagnostics.

## Build the launcher

On Windows:

    .\build.ps1 -Version 0.1.0

This compiles the WinForms launcher with the .NET Framework C# compiler already present on standard Windows development/CI images and creates:

- dist/ASMR-Auto-Trimmer-v0.1.0.exe
- dist/runtime-v0.1.0.zip
- dist/SHA256SUMS.txt

Release assets can be built locally with build.ps1 and uploaded with GitHub CLI or the GitHub web UI.

## Limitations

This is a preference-trained detector, not a universal semantic oracle. The current heads reflect the training preferences used in this project and intentionally bias toward cleaner, more conservative output.

The current V3 structure was selected because more aggressive full-track short-window discovery produced too many false positives. Short-window models are therefore used only for boundary refinement, not unrestricted discovery.

## License

Project code and the bundled small preference-head files are released under the MIT License.

Large third-party model weights and source dependencies remain under their own upstream licenses and are downloaded separately.
