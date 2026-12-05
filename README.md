# ASMR Auto Trimmer v0.4.0

Windows-first, fully machine-operated ASMR trimming tool. v0.4.0 promotes the
**V10 Full Core** preference policy while keeping the validated V9 destructive
veto unchanged.

## Download and run

Download these files from the v0.4.0 GitHub Release:

- `ASMR-Auto-Trimmer-v0.4.0.exe`
- `SHA256SUMS.txt`

Run the EXE. On first use it downloads the matching
`runtime-v0.4.0.zip`, creates a managed Python 3.11 environment under
`%LOCALAPPDATA%\ASMR-Auto-Trimmer\0.4.0`, installs the pinned CUDA runtime
and model assets, verifies the installation, then runs locally. Later runs
reuse that installation.

Requirements: Windows 10/11, an NVIDIA CUDA-capable GPU, Internet access for
first setup, and several GiB of free disk space. Audio is processed locally.

## What V10 changes

V9 remains the only preference layer with destructive veto authority:

1. V7 must already keep the 12 s window: `V7 >= 0.5`.
2. Stereo CLAP mean must be `>= 0.35`.
3. When `V7 < 0.95`, stereo CLAP must additionally be `>= 0.53`.

V10 adds a separate rescue head for V7-low windows:

- M2D decision embedding
- StandardScaler -> PCA32
- balanced RBF SVC, `C=0.5`
- score normalized against the training DELETE-score distribution
- rescue support only when `q >= 0.91`

The V10 rescue is deliberately **non-destructive**. It cannot cancel
interval-level quiet, discontinuity, dense-speech, or V9 veto cuts. It only
adds positive support to the existing final whole-track vocal-prominence
rescue path.

The rest of Standard mode combines sustained-quiet/discontinuity cleanup,
faster-whisper speech confirmation, natural cut-boundary refinement,
conservative final target-content review, lossless FLAC export, and JSON/CSV
audit evidence.

Human blind-validation collection is disabled by default. v0.4.0 production is
machine-only; development runs can explicitly opt in with
`ASMR_ENABLE_BLIND_VALIDATION=1`.

## Validation

On the production-like post-freeze exact-12s region where frozen V7 predicts
DELETE, the locked V10 rescue rule was evaluated by whole-group holdout:

- 62 candidate segments
- 15 labeled KEEP / 47 labeled DELETE
- 9 KEEP rescues
- 0 wrong DELETE rescues
- the 9/0 result repeated across five PCA random seeds

This is a ranker replay result, not a claim of the same end-to-end product
accuracy gain. Product authority is narrower than the offline classifier:
V9 destructive cuts stay unchanged and V10 rescue contributes only positive
support.

The release also passed runtime feature-equivalence checks, V9 non-regression,
V10 worker/bridge smoke tests, install verification, a negative full-Core E2E,
and a positive machine-only rescue E2E with zero blind-review artifacts.

## Build

On Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Version 0.4.0
```

This produces:

- `dist/ASMR-Auto-Trimmer-v0.4.0.exe`
- `dist/runtime-v0.4.0.zip`
- `dist/SHA256SUMS.txt`

## Reproducibility

Core model revisions are pinned in `runtime/prefetch_models.py` and
documented in `THIRD_PARTY.md`. M2D and AudioSetFit source revisions are
fixed by the setup script. Large upstream model weights are downloaded at first
setup rather than committed to Git.

The validated V10 inference stack pins scikit-learn 1.9.0 and joblib 1.5.3.

## Privacy

The public tree contains no source ASMR audio, blind-review clips, human
preference-label JSON, source-to-label mappings, or user-specific development
paths. The distributed V10 joblib contains inference parameters and
score-normalization data only.

## License

Project code is MIT licensed. Third-party repositories and model weights retain
their own licenses and terms.
