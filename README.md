# ASMR Auto Trimmer v0.7.3 — Selectable Album Output

v0.7.3 keeps the v0.7.0 Boundary Refiner audio decision policy unchanged.

New output choices in the GUI:
- 单轨 FLAC（默认）: keep one trimmed FLAC per successful source track.
- 合并专辑 FLAC: merge successful tracks into one album FLAC; individual product FLACs are removed only after a successful merge.
- 单轨 + 合并专辑: keep individual trimmed FLACs and also export the merged album FLAC.

Album merge behavior:
- applies when a folder/album is selected;
- only status=OK products are included;
- order follows natural relative-path ordering (1, 2, 10 rather than 1, 10, 2);
- same-format tracks concatenate without normalization;
- incompatible sample-rate/channel combinations are normalized to a common maximum rate/channel count before FLAC merge;
- merge failure preserves individual products;
- writes album_merge.json with exact ordered inputs and output metadata.

Environment reuse, offline checking, pause/continue/cancel and resumable installation from v0.7.2 remain unchanged.
