# v0.6.0 RC1 shadow candidate

Production remains v0.5.0 / V11 until RC1 passes package/runtime gates.

RC1 changes only the high-level preference-veto bridge:
- V11 behavior remains the base.
- frozen V12 stereo-asym veto is added on V11-high-KEEP eligible windows;
- frozen V13 temporal-pair veto is added only on runtime-eligible phase3 windows;
- all quiet/discontinuity/speech/post-audit/final-quality authority is unchanged.

Runtime-geometry-corrected retrospective evidence:
- exact12: 84.57% -> 86.86%, KEEP recall unchanged;
- product-grid: 83.02% -> 88.68%, KEEP recall unchanged.

U-a508... 504-516 is intentionally excluded: direct-span V13 fires but runtime phase0 support fails.

Package/runtime gates now passed: fresh-extract verify_install PASS; packaged bridge 3/3 known runtime-realizable hits; full standard V31-09 E2E PASS with truth accuracy 33.3% -> 66.7% and no KEEP regression on that source. Candidate status: READY_SHADOW pending a second full-source KEEP-bearing stress case before production promotion.


Final RC1 promotion gate (2026-12-09): PASS.
- final ZIP internal manifest/hash audit: PASS (58 entries; 33 runtime artifacts checked)
- final fresh-extract verify_install: PASS
- packaged bridge runtime-realizable known hits: 3/3
- full-source V31-09 E2E: PASS, known DELETE coverage 33.3% -> 66.7%, target 231-243 fully removed
- full-source V31-04 KEEP-bearing stress: PASS; new residual KEEP overlap 0.0s; downstream incremental KEEP loss 0.0s; target 549-561 fully removed
- pre-existing CA4-01 KEEP loss is attributable to unchanged V11 discontinuous_activity/low_volume layers, not RC1 residual veto
- retrospective exact12/product-grid KEEP recall remains unchanged while DELETE recall improves
Status: READY_FOR_PRODUCTION_PROMOTION.
