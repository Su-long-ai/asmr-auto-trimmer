# ASMR Auto Trimmer v0.7.0 RC — Boundary Refiner

v0.7.0 keeps the complete v0.6.0 Residual Guard pipeline and adds one narrow
change: an existing V13 residual delete window may be shrunk when the frozen
raw-frame boundary head independently confirms a KEEP transition on one edge.

The refiner can never expand a delete span or create a new deletion. Setting
ASMR_V070_BOUNDARY_SHADOW=0 or ASMR_V070_BOUNDARY_APPLY=0 rolls the candidate
back to the v0.6 deletion geometry.

Current validation:
- frozen runtime replay: 82/84 boundaries estimated, median abs error 0.179 s;
- RJ259152 full standard-pipeline frozen-truth accuracy: 77.87% -> 87.36%;
- KEEP survival: 59.40% -> 88.19%;
- DELETE removal unchanged at 86.95%;
- RJ352004 full-delete negative control: no shrink.

The RC also fixes the launcher output-directory route: ASMR_OUTPUT_ROOT is now honored for single files and preserves relative subdirectories for folder scans.

Local promotion gates G1-G5 now PASS, including fresh-extract full standard
E2E and exact cold/warm decision parity. This directory is READY_FOR_PROMOTION,
but the public production release remains v0.6.0 until publishing is performed.
