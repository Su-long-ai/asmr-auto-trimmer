# ASMR Auto Trimmer v0.6.0 RC1

Windows-first, fully machine-operated ASMR trimming tool.

**RC1 is a shadow release candidate. Production remains v0.5.0 / V11 until
the packaged-runtime and full-source regression gates pass.**

## What RC1 changes

RC1 keeps the complete V11 production pipeline and adds two narrowly scoped,
frozen residual vetoes only where the V11 preference path still keeps a
candidate window:

- V12 stereo-asym veto:
  - quiet-channel flux CV >= 1.75
  - left/right RMS-CV gap >= 0.806281476020813
- V13 temporal-pair veto, only on runtime-realizable eligible phase geometry:
  - q_minus_l_dlog_pos_p95 >= 0.0022
  - q_minus_l_rms_p95_p50 <= -2.8

Quiet, discontinuity, speech, post-audit and final whole-track quality authority
remain unchanged.

## Current machine-only evidence

Runtime-geometry-corrected retrospective replay:

- exact12: 84.57% -> 86.86%
- exact12 DELETE recall: 78.57% -> 83.33%
- product-grid: 83.02% -> 88.68%
- product-grid DELETE recall: 66.67% -> 80.95%
- KEEP recall unchanged on both slices

The current V12/V13 runtime path reproduced the frozen feature/decision evidence
with 30/30 equivalence and zero decision mismatches.

U-a508... 504-516 is intentionally excluded from the claimed gain: its direct
span feature fires, but the real runtime phase geometry lacks dual-phase support.

## Boundary V2 research

The V298 raw-frame cache enabled a true ~0.161 s boundary study. The best raw
frame localizer reached 0.155 s median absolute boundary error, with 95.95% of
estimated boundaries within 1 second. These raw-frame heads remain research
only; RC1 uses the simpler frozen V12/V13 residual rules above.

## Build

```powershell
powershell -ExecutionPolicy Bypass -File .uild.ps1 -Version 0.6.0
```

This produces:

- `dist/ASMR-Auto-Trimmer-v0.6.0.exe`
- `dist/runtime-v0.6.0.zip`
- `dist/SHA256SUMS.txt`

## Requirements

Windows 10/11, NVIDIA CUDA-capable GPU, Internet access for first setup, and
several GiB of free disk space. Audio is processed locally.

## Privacy

The release payload contains no source ASMR audio, human-label JSON, blind
review clips, or source-to-label mappings.

## License

Project code is MIT licensed. Third-party repositories and model weights retain
their own licenses and terms.
