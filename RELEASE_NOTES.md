# Release notes

## v0.4.0

- Promotes **V10 Full Core** while preserving V9 destructive veto authority unchanged.
- Adds the machine-only V7-low rescue head: M2D -> StandardScaler -> PCA32 -> balanced RBF SVC (`C=0.5`) with DELETE-tail normalization and locked `q >= 0.91`.
- Keeps rescue non-destructive: it cannot cancel quiet, discontinuity, dense-speech, or V9 veto cuts and contributes only positive whole-track vocal-reject support.
- Whole-group held-out replay: 9 KEEP rescues / 0 wrong DELETE rescues on 62 production-like V7-low candidates; repeated 9/0 across five PCA random seeds.
- Disables human blind-validation collection by default; production is machine-only.
- Makes the development-only blind-validation registry optional so it cannot block the public Core runtime.
- Adds V10 runtime equivalence, V9 non-regression, worker/bridge smoke, install verification, and positive/negative Core E2E coverage.
- Sanitizes the public V10 joblib to inference-only state.
- Pins scikit-learn 1.9.0 and joblib 1.5.3 to the validated V10 artifact.

## 0.3.0

- Moves the public Core package onto the fuller validated standard pipeline rather than the smaller v0.2 portable approximation.
- Keeps the prospectively validated **V9** rule unchanged: V9 is still an incremental veto only on V7-kept 12 s windows and is not a global whole-track gate.
- Preserves natural-boundary refinement and lossless FLAC output while adding the standard quiet/discontinuity and long/dense-speech cleanup path.
- Pins repository-local M2D, CLAP, faster-whisper, VoiceCLAP and vocal-burst assets so normal inference does not depend on an existing developer Hugging Face cache.
- Makes first-run setup interruption-safe for the large M2D checkpoint: incomplete extraction is detected by the validated file size and a completed download archive is reused instead of being downloaded again.
- Fixes portable worker/runtime routing and removes developer-machine path dependencies from the Core tree.
- Treats unavailable optional semantic/Advanced evidence as fail-open instead of breaking the Core pipeline.
- Adds a narrow final-product V9 positive-evidence rescue for the legacy whole-track vocal-prominence gate, preventing the known V33 KEEP false rejection without granting V9 new deletion authority.
- Revalidated frozen V33 score parity and the real 90 s V33-04 contextual veto path; isolated 18 s review clips are not used as whole-track deletion tests.

## 0.2.0

- Promotes the validated **V9** preference rule for machine-only trimming.
- Integrates V9 as an incremental veto only on V7-kept 12 s windows.
- Uses narrow natural-boundary refinement for V9 cuts (0.75 s search,
  0.35 s outside-pad cap).
- Pins core model snapshots and installs them into repository-local `models/`.
- Removes runtime dependence on an existing user Hugging Face cache for
  faster-whisper, VoiceCLAP/vocal-burst, and V9 CLAP.
- Fixes worker-command routing for CLAP, semantic-target, vocal-prominence and
  dual-vocal bridges.
- Keeps large model weights out of Git; the small EXE remains a first-run
  bootstrap launcher.
- Verified against frozen V33 KEEP/DELETE examples and an isolated standard
  end-to-end run.

## 0.1.0

Initial public packaging baseline for the V9-era machine-only pipeline.
