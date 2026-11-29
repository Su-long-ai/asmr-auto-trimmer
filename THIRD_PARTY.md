# Third-party components

ASMR Auto Trimmer intentionally does not redistribute large upstream model weights.

## M2D / M2D-CLAP

- Upstream: https://github.com/nttcslab/m2d
- Model used: M2D-CLAP-2025
- Release used: v0.5.0
- Runtime source and weights are downloaded from the official upstream repository/release by runtime/setup.ps1.
- Upstream licensing applies to the downloaded M2D source and weights. See the upstream LICENSE / LICENSE.pdf before redistribution or commercial deployment.

## SenseVoiceSmall / FSMN-VAD / FunASR

- SenseVoice upstream: https://github.com/QwenAudio/SenseVoice
- FunASR upstream: https://github.com/modelscope/FunASR
- ModelScope model: iic/SenseVoiceSmall
- The runtime asks FunASR/ModelScope to download the official model on first inference.
- Upstream code/model licenses and model-card terms apply.

## uv

- Upstream: https://github.com/astral-sh/uv
- The launcher runtime downloads the official Windows release binary.

## PyTorch and Python packages

Python dependencies are installed from their normal package indexes by runtime/setup.ps1. Their respective licenses apply.

## Project preference heads

The two small joblib preference heads under runtime/models were trained for this project and are released with the project under the MIT License stated in LICENSE.
