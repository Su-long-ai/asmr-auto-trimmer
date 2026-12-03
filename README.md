# ASMR Auto Trimmer

Windows GUI + open-source Python runtime for automatically extracting preference-matched ASMR segments from long audio.

The current release is **Machine-Only V4 (v0.2.0)**. It is fully automatic at inference time: it does not read per-album manual keep/delete timestamps and does not require a final human approval step.

## What changed in v0.2.0

V4 keeps the proven high-precision V3 discovery path, then adds the newer **V9 preference veto** as an additional deletion layer.

- Trusted-core discovery: V13 + V17, as in v0.1.0.
- V9 preference scan: 12 s windows, 6 s stride, phase 3 s.
- V9 only has **incremental veto authority after V7 says KEEP**. It never turns a V7 reject into a keep.
- Base stereo semantic floor: CLAP mean >= 0.35.
- Lower-confidence V7 keeps (V7 < 0.95) require CLAP mean >= 0.53.
- Stereo CLAP scores left/right channels separately and uses the trained stereo semantic head.
- Dense/long speech is still checked per channel with SenseVoice/FSMN-VAD after V9.
- A rejected channel rejects the whole stereo window. There is no single-channel rescue.

The V9 thresholds were frozen before a fresh blind validation round. On that prospective V33 round, the frozen V9 layer reduced V8 false positives from 5 to 2 while preserving all 5 user KEEP clips.

## Download

Open the latest GitHub Release and download:

- `ASMR-Auto-Trimmer-v0.2.0.exe` — Windows GUI/bootstrap launcher
- `SHA256SUMS.txt` — release checksums

The EXE is intentionally small. On first use it downloads the matching runtime bundle and provisions its private Python environment.

## Usage

1. Run `ASMR-Auto-Trimmer-v0.2.0.exe`.
2. Choose **选音频** for one file or **选专辑** for a folder.
3. Choose an output directory.
4. Click **开始处理**.
5. First setup installs/downloads the runtime and official third-party models. Later runs reuse local caches.

Output is AAC 128 kbps, 48 kHz stereo with short qsin crossfades.

Supported inputs: WAV, FLAC, MP3, M4A, AAC, OGG, OPUS, WMA and ALAC.

## Machine-Only V4 pipeline

The portable runtime is precision-oriented.

1. **Trusted discovery** — the v0.1 V13/V17 high-confidence path finds candidate material.
2. **V9 preference veto** — V7 + stereo LAION CLAP remove candidate windows that match known preference negatives.
3. **Per-channel speech veto** — SenseVoice/FSMN-VAD removes dense or long speech. Either bad channel rejects the stereo window.
4. **Single render** — surviving source spans are rendered once and joined with short qsin crossfades.

V9 is intentionally used only as an extra veto. This matches how it was prospectively validated and avoids giving it untested authority to rescue low-scoring material.

## First-run downloads

The project does **not** redistribute large upstream model weights. First setup downloads official components:

- M2D source + M2D-CLAP-2025 checkpoint from nttcslab/m2d.
- LAION CLAP `laion/clap-htsat-unfused` from Hugging Face.
- SenseVoiceSmall/FSMN-VAD through FunASR/ModelScope.
- Python/PyTorch and normal Python dependencies.
- `uv` from Astral's official GitHub release.

The two project-trained preference heads added for V9 are small and bundled in the runtime:

- `fresh_preference_ranker_final_v7.joblib`
- `stereo_pair_preference_head_v4_textonly.joblib`

V13/V17 heads remain bundled because V4 keeps the proven V3 trusted-core discovery stage.

## Runtime location

The launcher installs each version independently under:

```
%LOCALAPPDATA%\ASMR-Auto-Trimmer\0.2.0
```

This lets v0.1.0 and v0.2.0 coexist and avoids silently mutating an older installation.

## GPU / CPU

NVIDIA CUDA is preferred. The setup script tries the PyTorch CUDA 12.6 wheel when an NVIDIA GPU is detected and falls back to CPU wheels if necessary.

CPU mode is supported but M2D and CLAP inference can be substantially slower.

## Privacy

Audio is processed locally. The application does not upload input audio.

Internet access is used during setup/model download from the upstream providers listed above.

## Reproducibility

The runtime pins the compatibility stack used by this release, including:

- Python 3.11
- NumPy 1.26.4
- scikit-learn 1.9.0
- joblib 1.5.3
- Transformers 5.2.0
- librosa 0.10.1
- FunASR 1.4.1
- ModelScope 1.39.0

Each output receives a `.manifest.json` with source hashes, source spans, V9 decisions, speech-veto diagnostics, model-head hashes and output SHA-256.

## Build

On Windows:

```powershell
.\build.ps1 -Version 0.2.0
```

Build output:

- `dist/ASMR-Auto-Trimmer-v0.2.0.exe`
- `dist/runtime-v0.2.0.zip`
- `dist/SHA256SUMS.txt`

The launcher is a small WinForms bootstrap executable. The runtime stays auditable Python rather than being frozen into a multi-gigabyte executable.

## Limitations

This is a preference-trained system, not a universal ASMR classifier. Its thresholds intentionally favor precision and reflect the project's learned listening preferences.

The portable V4 runtime keeps the previously released trusted-core discovery stage and adds the current V9 preference veto. It is not a byte-for-byte copy of the larger local research pipeline.

## License

Project code and small project-trained heads are released under the MIT License in this repository. Third-party code and model weights remain under their upstream licenses; see `THIRD_PARTY.md`.
