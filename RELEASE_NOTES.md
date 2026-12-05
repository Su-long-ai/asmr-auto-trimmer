# ASMR Auto Trimmer v0.5.0 — V11 Guard

Machine-only preference upgrade over v0.4.0.

- Keeps V10 machine rescue unchanged.
- Adds a validated V11 continuity guard only for V9 preference-veto windows.
- Protected guard intervals are subtracted only from V9 preference-veto cuts.
- Quiet, discontinuity, dense-speech, ASR, post-audit and final product-quality cuts remain authoritative.
- Fixes an internal shadow wiring bug where an intentionally empty protected-subtraction result could fall back to the old V9 cut list.
- Human truth remains frozen at 353 rows / 437 binary segments; no blind validation is required.
