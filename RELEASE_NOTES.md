# ASMR Auto Trimmer v0.1.0

First public Windows release of the preference-trained Machine-Only V3 ASMR trimmer.

## Included

- Small Windows GUI launcher.
- Single-file and album-folder modes.
- Fully automatic V3 inference without per-album manual timestamp overrides.
- V13 + V17 preference heads.
- Per-channel SenseVoice/FSMN-VAD speech-density veto.
- Whole-stereo rejection when either channel is rejected.
- AAC 128 kbps / 48 kHz stereo output with short qsin crossfades.
- JSON manifest with source spans and SHA-256 provenance.
- First-run automatic runtime/model setup.
- CPU fallback; NVIDIA CUDA preferred.

## First-run downloads

The EXE intentionally does not embed multi-gigabyte third-party weights. On first use it downloads official M2D-CLAP-2025, SenseVoice/FSMN-VAD and Python/PyTorch runtime dependencies.

## Verification

Before release, the genericized open-source engine was smoke-tested on a 30-second audio sample with an RTX 4060 Laptop GPU. It loaded M2D-CLAP and SenseVoice, produced a retained segment, rendered AAC output and wrote a manifest successfully.

The Windows launcher was also built locally and verified to open/respond normally.

## Note

The executable is currently unsigned, so Windows SmartScreen may show an unknown-publisher warning.
