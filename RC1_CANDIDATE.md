# v0.6.0 RC1 promotion history

This file preserves the pre-production RC1 audit trail. The candidate has now
been promoted to **v0.6.0 Residual Guard** production.

Candidate design:
- V11 remains the base.
- frozen V12 stereo-asym residual veto on runtime-eligible V11-high-KEEP windows;
- frozen V13 temporal-pair residual veto on runtime-realizable eligible phase geometry;
- quiet/discontinuity/speech/post-audit/final-quality authority unchanged.

Core retrospective evidence:
- exact12: 84.57% -> 86.86%, KEEP recall unchanged;
- product-grid: 83.02% -> 88.68%, KEEP recall unchanged.
- U-a508... 504-516 is excluded because its direct-span feature fires but
  runtime phase support is not realizable.

Promotion gates:
- final ZIP internal manifest/hash audit: PASS
- final fresh-extract verify_install: PASS
- packaged bridge runtime-realizable known hits: 3/3
- V31-09 full-source E2E: PASS
- V31-04 KEEP-bearing stress: PASS with 0.0 s incremental residual KEEP overlap
- additional V31-04 + U-299 packaged A/B: strong aggregate gain; one local
  7.781 s KEEP regression and one 11.750 s KEEP rescue are explicitly recorded

Final status: **PROMOTED_TO_PRODUCTION — v0.6.0 Residual Guard**.
