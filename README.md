# ASMR Auto Trimmer v0.5.0

Windows-first, fully machine-operated ASMR trimming tool. v0.5.0 promotes the
**V11 Guard** production policy on top of the validated V10 machine-rescue core.

## Download and run

Download these files from the v0.5.0 GitHub Release:

- `ASMR-Auto-Trimmer-v0.5.0.exe`
- `SHA256SUMS.txt`

Run the EXE. On first use it downloads the matching `runtime-v0.5.0.zip`,
creates a managed Python 3.11 environment under
`%LOCALAPPDATA%\ASMR-Auto-Trimmer\0.5.0`, installs the pinned CUDA runtime
and model assets, verifies the installation, then runs locally. Later runs
reuse that installation.

Requirements: Windows 10/11, an NVIDIA CUDA-capable GPU, Internet access for
first setup, and several GiB of free disk space. Audio is processed locally.

## Production policy

V11 keeps the validated V10 rescue policy unchanged and adds one conservative
continuity guard around the existing V9 preference veto.

V9 destructive preference veto still requires:

1. V7 already keeps the 12 s window: `V7 >= 0.5`.
2. Stereo CLAP mean is `>= 0.35`.
3. When `V7 < 0.95`, stereo CLAP is additionally `>= 0.53`.

V10 remains a non-destructive rescue head for V7-low windows. It uses the M2D
decision embedding, StandardScaler -> PCA32 -> balanced RBF SVC (`C=0.5`),
with rescue support only at normalized score `q >= 0.91`.

V11 adds a guard only for windows that V7 keeps but V9 would preference-veto.
The guard uses the minimum over 2 s windows of the CLAP
`breathing.channel_max=max(left,right)` similarity, with threshold `0.21`.
Protected intervals are subtracted only from the V9 preference-veto cut union.

The V11 guard cannot cancel sustained-quiet, discontinuity, dense-speech, ASR,
post-audit, or final whole-track quality cuts. Those remain authoritative.

Standard mode also performs natural cut-boundary refinement, final target
content review, lossless FLAC export, and JSON/CSV audit evidence.

Human blind-validation collection is disabled by default. The production
workflow is machine-only; the frozen human truth is used only for offline
non-regression research.

## Validation

The frozen truth contains 353 rows and 437 binary segments.

For the existing machine-rescue replay set:

- 62 candidate segments
- 15 labeled KEEP / 47 labeled DELETE
- 9 KEEP rescues
- 0 wrong DELETE rescues
- the 9/0 result repeated across five PCA random seeds

V11 additionally passed:

- temporal-model validation (V68)
- runtime boundary validation (V66)
- protected-subtraction validation (V73)
- source full-batch E2E (V74)
- packaged-engine E2E (V77)
- release promotion gate (V78)
- final artifact audit (V79)

These are scoped validation results, not a claim that the end-to-end product
has perfect accuracy.

## Research status

Later V12/V13 and V289-V298 artifacts remain shadow/research-only and are not
production releases. In particular, V298 is a raw-frame feature cache over the
frozen corpus, not a newer production model. Production remains V11/v0.5.0.

## Build

On Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Version 0.5.0
```

This produces:

- `dist/ASMR-Auto-Trimmer-v0.5.0.exe`
- `dist/runtime-v0.5.0.zip`
- `dist/SHA256SUMS.txt`

## Reproducibility

Core model revisions are pinned in `runtime/prefetch_models.py` and documented
in `THIRD_PARTY.md`. Large upstream model weights are downloaded at first
setup rather than committed to Git.

The validated inference stack pins scikit-learn 1.9.0 and joblib 1.5.3.

## Privacy

The public tree contains no source ASMR audio, blind-review clips, human
preference-label JSON, source-to-label mappings, or user-specific development
paths. Distributed model artifacts contain inference parameters only.

## License

Project code is MIT licensed. Third-party repositories and model weights retain
their own licenses and terms.
