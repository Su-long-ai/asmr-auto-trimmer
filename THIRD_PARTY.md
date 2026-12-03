# Third-party components

ASMR Auto Trimmer intentionally does not redistribute large upstream model weights.

## M2D / M2D-CLAP

- Upstream: https://github.com/nttcslab/m2d
- Model used: M2D-CLAP-2025
- Release used: v0.5.0
- Runtime source and weights are downloaded from the official upstream repository/release by `runtime/setup.ps1`.
- Upstream licensing applies to the downloaded source and weights.

## LAION CLAP

- Hugging Face model: `laion/clap-htsat-unfused`
- The V9 stereo preference layer uses the official Transformers `ClapProcessor` and `ClapModel` implementation.
- Model files are downloaded from Hugging Face during runtime setup and are not redistributed by this repository.
- The upstream model card/license terms apply.

## SenseVoiceSmall / FSMN-VAD / FunASR

- SenseVoice upstream: https://github.com/QwenAudio/SenseVoice
- FunASR upstream: https://github.com/modelscope/FunASR
- ModelScope model: `iic/SenseVoiceSmall`
- The runtime asks FunASR/ModelScope to download the official model on first inference.
- Upstream code/model licenses and model-card terms apply.

## Hugging Face Transformers

- Upstream: https://github.com/huggingface/transformers
- Used for the LAION CLAP audio encoder.
- Installed from the normal Python package index by `runtime/setup.ps1`.

## uv

- Upstream: https://github.com/astral-sh/uv
- The runtime downloads the official Windows release binary.

## PyTorch and Python packages

Python dependencies are installed from their normal package indexes. Their respective licenses apply.

## Project preference heads

The small joblib heads under `runtime/models` were trained for this project and are released with the project under the MIT License:

- V13/V17 heads used by trusted-core discovery.
- V7 head used by the V9 preference layer.
- Stereo semantic head used with LAION CLAP.

Large third-party backbone weights are not included.
