# ASMR Auto Trimmer Runtime v0.7.0

Base runtime is v0.6.0 Residual Guard.

v0.7 adds the frozen raw-frame Boundary Refiner. It only shrinks an existing
V13 temporal-pair residual delete span when adjacent production lattice context
and the independent raw-frame KEEP edge agree. It never expands a cut.

Rollback switches:
- ASMR_V070_BOUNDARY_SHADOW=0
- ASMR_V070_BOUNDARY_APPLY=0

Validation status:
- G1-G5 promotion gates PASS.
- Fresh-extract full standard E2E PASS.
- Cold/warm decision parity PASS after deterministic float16 first-use fix.
- Production release: v0.7.0 Boundary Refiner.
