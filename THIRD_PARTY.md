## v0.8.1 DirectML evaluation runtime
- ONNX Runtime 1.24.4: https://github.com/microsoft/onnxruntime (MIT; see distribution notices).
- M2D / M2D-CLAP: NTT [Software License Agreement for Evaluation](https://github.com/nttcslab/m2d/blob/3d0c4de9447c404a8d3f9f37e04f53bc902e09b3/LICENSE.pdf). Sections 1, 4(b), and 8 restrict use to internal non-commercial evaluation and restrict modification, redistribution, and transfer. Obtain applicable authorization. This release does not redistribute upstream M2D files, original weights, or derived ONNX/trace weights; only user-local evaluation setup is provided.
- PyTorch CPU-only, torchvision and ONNX are temporary converter dependencies when applicable; they are fetched from their official distribution indexes. Existing CUDA compatibility environment is not modified.

## Lean v0.8.0 installation scope

Only the pinned M2D source/checkpoint is used for one-time local exact trace compilation. The other licenses and citations below describe historical retained research; their model weights and packages are not installed by the current ordinary NextGen product.

# Third-party components

This repository does **not** commit large upstream model checkpoints.
`setup_windows.ps1` downloads pinned snapshots into the repository-local
`models/` directory on first setup. Inference then resolves those local assets
before considering any global Hugging Face cache.

Pinned source dependencies:

- M2D / M2D-CLAP: https://github.com/nttcslab/m2d
  - source commit: `3d0c4de9447c404a8d3f9f37e04f53bc902e09b3`
  - M2D-CLAP 2025 checkpoint: upstream `v0.5.0` release
- AudioSetFit: https://github.com/iljab/audiosetfit
  - source commit: `85dd7e5ab2f4e912cd5a3dec8e4a510b3cf8a1f3`
  - license: Apache-2.0

- PretrainedSED / ATST-Frame (retired research component, not an active product mode): https://github.com/fschmid56/PretrainedSED
  - source revision: 1aa47e482f7e89904cba2338999345025d8b4e36
  - source license: MIT; a minimal runtime subset and the upstream LICENSE are vendored under runtime/vendor/PretrainedSED/
  - checkpoint: upstream release v0.0.1, asset ATST-F_strong_1.pt
  - checkpoint is not bundled or downloaded by the current product; the historical installer is archived under research/retired-precise/
  - pinned checkpoint SHA256: fbf2577958e3648d55ee8cea7e0e5260c4505fb0c13964e1ec81bc367cee5eda


Pinned model snapshots:

- LAION CLAP `laion/clap-htsat-unfused`
  - revision: `8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a`
  - license: Apache-2.0
- faster-whisper base `Systran/faster-whisper-base`
  - revision: `ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66`
  - license: MIT
- faster-whisper small `Systran/faster-whisper-small`
  - revision: `536b0662742c02347bc0e980a01041f333bce120`
  - license: MIT
- VoiceCLAP-commercial `laion/voiceclap-commercial`
  - revision: `4e0170bf9a7e29704dd3a26ca92855b3cdd8706c`
  - commercial-use-oriented training lineage; retain upstream terms
- vocal-burst-detector-v2 `laion/vocal-burst-detector-v2`
  - revision: `b34f75be960a5a26a4abb0eef46be164a9ef4ff1`
  - lightweight classifier head used with VoiceCLAP

Optional Advanced assets are not bundled when redistribution/provenance is not
clear enough. Missing optional confirmation layers fail open; the V9 core,
ASR cleanup, CLAP post-review and supported vocal gate remain available from
the pinned Core assets above.

Each upstream component/model remains subject to its own license and terms.
