# ASMR Auto Trimmer v0.6.0 — Residual Guard

Windows-first, fully machine-operated ASMR trimming tool.

v0.6.0 promotes the validated **Residual Guard** policy on top of the v0.5.0
V11 production core.

## What v0.6.0 changes

The complete V11 pipeline remains the base. v0.6.0 adds two narrowly scoped,
frozen residual vetoes only where the V11 preference path would otherwise keep
a candidate window:

- V12 stereo-asym residual veto:
  - quiet-channel flux CV >= 1.75
  - left/right RMS-CV gap >= 0.806281476020813
- V13 temporal-pair residual veto, only on runtime-realizable eligible phase
  geometry:
  - q_minus_l_dlog_pos_p95 >= 0.0022
  - q_minus_l_rms_p95_p50 <= -2.8

Quiet, discontinuity, speech, post-audit and final whole-track quality authority
remain unchanged.

## Validation

Runtime-geometry-corrected frozen-truth replay:

- exact12 accuracy: 84.57% -> 86.86%
- exact12 DELETE recall: 78.57% -> 83.33%
- product-grid accuracy: 83.02% -> 88.68%
- product-grid DELETE recall: 66.67% -> 80.95%
- KEEP recall unchanged on both slices

Additional promotion gates:

- V12/V13 runtime feature/decision equivalence: 30/30, mismatch 0
- packaged bridge: all 3 runtime-realizable known residual hits reproduced
- full-source V31-09 E2E: target 231-243 changed from fully kept to fully removed
- full-source V31-04 KEEP-bearing stress: 0.0 s new residual overlap with 24 s
  known KEEP, 0.0 s downstream incremental KEEP loss, target 549-561 fully removed
- final fresh-extract runtime verification: PASS
- additional independent two-source packaged A/B (108.0 s frozen truth):
  - duration-weighted accuracy 24.80% -> 71.96%
  - aggregate KEEP survival 59.57% -> 68.64%
  - DELETE removal 1.09% -> 74.23%
  - one 7.781 s KEEP regression was observed, alongside an 11.750 s KEEP rescue;
    the aggregate product gain remains strongly positive

The V298 raw-frame Boundary V2 line remains research-only. It reached a 0.155 s
median boundary error but was not granted destructive production authority.

## Download and run

Use the v0.6.0 release assets:

- `ASMR-Auto-Trimmer-v0.6.0.exe`
- `runtime-v0.6.0.zip`
- `SHA256SUMS.txt`

The launcher creates an isolated managed runtime under
`%LOCALAPPDATA%\ASMR-Auto-Trimmer\0.6.0`.

Requirements: Windows 10/11, an NVIDIA CUDA-capable GPU, Internet access for
first setup, and several GiB of free disk space. Audio is processed locally.

## Build

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Version 0.6.0
```

## Privacy

The release payload contains no source ASMR audio, human-label JSON, blind
review clips, or source-to-label mappings.

## License

Project code is MIT licensed. Third-party repositories and model weights retain
their own licenses and terms.
