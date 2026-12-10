# v0.7.3 — Selectable Album Output

Audio classification/cutting policy is unchanged from v0.7.2.

Added a GUI output selector:
- 单轨 FLAC（默认）
- 合并专辑 FLAC
- 单轨 + 合并专辑

The merged album contains only successfully retained tracks, sorted by natural source path order. It is exported as FLAC. If source products have incompatible audio parameters, the merge layer normalizes them to a common sample rate/channel count first.

Safety:
- album-only deletes individual product FLACs only after the merged FLAC has been created successfully;
- reports and batch_summary.csv are retained;
- a merge error preserves individual products and returns a non-zero exit code;
- single-file input keeps normal track output because album merge is not applicable.

No change to the Boundary Refiner model, thresholds, residual guards, or cut geometry.
