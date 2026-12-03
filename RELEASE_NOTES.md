# ASMR Auto Trimmer v0.2.0

Machine-Only V4 adds the prospectively validated V9 preference-veto layer to the public Windows runtime.

## New in v0.2.0

- Added frozen V7 preference head.
- Added stereo semantic CLAP head.
- Added V9 incremental preference veto:
  - 12 s windows / 6 s stride / 3 s phase.
  - V9 acts only when V7 already predicts KEEP.
  - CLAP floor 0.35.
  - For V7 < 0.95, CLAP must be >= 0.53.
- Stereo left/right CLAP features preserve whole-stereo rejection semantics.
- V9 is applied before the existing per-channel SenseVoice/FSMN-VAD speech veto.
- Runtime manifests now record V9 checks and veto spans.
- Added official LAION CLAP first-run model setup.
- Runtime version moved to 0.2.0; v0.1.0 installations remain isolated.

## Validation

The V9 conditional rule was frozen before the V33 blind review.

Fresh V33 prospective result:

- V8: TP 5 / FP 5 / FN 0.
- Frozen V9: TP 5 / FP 2 / FN 0.
- All three V9-only extra vetoes were user DELETE.
- No user KEEP was lost.

Portable-runtime compatibility checks also confirmed:

- M2D/V7 feature scoring reproduces the frozen V33 score to floating-point/cache tolerance.
- Direct official `ClapProcessor + ClapModel` preprocessing (without extra padding) reproduces the validated stereo CLAP score with max per-window error below 5e-7.
- The local production V9 integration regression suite passes.

## Packaging

The EXE remains a small unsigned WinForms bootstrapper. Large third-party model weights are downloaded from official upstream sources during setup and are not redistributed in the release assets.

---

# v0.1.0

First public release of the Machine-Only V3 runtime with V13/V17 trusted-core discovery and per-channel SenseVoice/FSMN-VAD speech veto.
