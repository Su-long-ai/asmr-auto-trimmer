# ASMR Auto Trimmer v0.6.0 RC1

Shadow release candidate over v0.5.0 / V11.

- Preserves the complete V11 production behavior as the base.
- Adds the frozen V12 stereo-asym residual veto.
- Adds the frozen V13 temporal-pair residual veto only on runtime-realizable
  eligible phase geometry.
- Keeps quiet/discontinuity/speech/post-audit/final-quality authority unchanged.
- Runtime-geometry-corrected replay improves exact12 accuracy 84.57% -> 86.86%
  and product-grid accuracy 83.02% -> 88.68%, with KEEP recall unchanged.
- V12/V13 current runtime feature/decision equivalence: 30/30, mismatch 0.
- Boundary V2 raw-frame research remains non-production.
- Production pointer remains v0.5.0/V11 until RC1 package and full-source gates pass.
