# ASMR Auto Trimmer v0.6.0 — Residual Guard

Production upgrade over v0.5.0 / V11.

- Keeps the complete V11 production behavior as the base.
- Adds the frozen V12 stereo-asym residual veto.
- Adds the frozen V13 temporal-pair residual veto only on runtime-realizable
  eligible phase geometry.
- Keeps quiet/discontinuity/speech/post-audit/final-quality authority unchanged.
- exact12 accuracy: 84.57% -> 86.86%; DELETE recall: 78.57% -> 83.33%.
- product-grid accuracy: 83.02% -> 88.68%; DELETE recall: 66.67% -> 80.95%.
- KEEP recall is unchanged on both frozen replay slices.
- Packaged bridge 3/3 known residual hits reproduced.
- Two full-source promotion E2E/stress cases passed, including a KEEP-bearing
  source with zero new residual KEEP overlap and zero downstream incremental
  KEEP loss.
- Final fresh-extract verify_install passed.
- Additional two-source packaged A/B improved 108.0 s frozen-truth accuracy
  24.80% -> 71.96%, aggregate KEEP survival 59.57% -> 68.64%, and DELETE
  removal 1.09% -> 74.23%. This A/B contains one 7.781 s local KEEP regression
  and one 11.750 s KEEP rescue; the trade-off is recorded rather than hidden.
- Boundary V2 raw-frame work remains research-only.
