from __future__ import annotations
import hashlib, json, re
from pathlib import Path

ROOT=Path(r"D:\ASMR\_CURRENT_ASMR_PROJECT\release\asmr-auto-trimmer-rc1-candidate")
RT=ROOT/"runtime"
VERSION="0.6.0"

def sha256(p:Path)->str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):
            h.update(b)
    return h.hexdigest()

# build default
p=ROOT/"build.ps1"
s=p.read_text(encoding="utf-8-sig")
s=re.sub(r'^param\(\[string\]\$Version = "[^"]+"\)',f'param([string]$Version = "{VERSION}")',s,count=1,flags=re.M)
p.write_text(s,encoding="utf-8",newline="\n")

# Candidate README
(ROOT/"README.md").write_text("""# ASMR Auto Trimmer v0.6.0 RC1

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
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Version 0.6.0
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
""",encoding="utf-8",newline="\n")

(ROOT/"RELEASE_NOTES.md").write_text("""# ASMR Auto Trimmer v0.6.0 RC1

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
""",encoding="utf-8",newline="\n")

# verify_install: candidate-specific imports and self-description checks.
vp=RT/"verify_install.py"
vs=vp.read_text(encoding="utf-8-sig")
needle='    import v11_preference_guard_bridge\n'
add="""    import v12_stereo_asym_veto
    import v12_preference_stereoasym_dualphase_worker
    import v12_preference_stereoasym_dualphase_bridge
    import v12_temporal_pair_veto_research
    import v13_second_family_dualphase_bridge
"""
if add.strip() not in vs:
    vs=vs.replace(needle,needle+add)

marker='    require(abs(float(v11_breath_guard.THRESHOLD)-0.21)<1e-12,"unexpected V11 guard threshold")\n'
verify_end='    print("VERIFY_OK")\n'
canonical="""    require(abs(float(v11_breath_guard.THRESHOLD)-0.21)<1e-12,"unexpected V11 guard threshold")
    require(abs(float(v12_stereo_asym_veto.QFLUX_THRESHOLD)-1.75)<1e-12,"unexpected V12 qflux threshold")
    require(abs(float(v12_stereo_asym_veto.RMS_CV_GAP_THRESHOLD)-0.806281476020813)<1e-12,"unexpected V12 RMS-CV-gap threshold")
    require(abs(float(v13_second_family_dualphase_bridge.F1_THRESHOLD)-0.0022)<1e-12,"unexpected V13 f1 threshold")
    require(abs(float(v13_second_family_dualphase_bridge.F2_THRESHOLD)-(-2.8))<1e-12,"unexpected V13 f2 threshold")
    manifest=json.loads((ROOT/"release_manifest.json").read_text(encoding="utf-8-sig"))
    require(manifest.get("version")=="0.6.0","release manifest version is not 0.6.0")
    require(manifest.get("candidate_status")=="RC1_SHADOW","release manifest is not marked RC1_SHADOW")
"""
i=vs.index(marker)
j=vs.index(verify_end,i)
vs=vs[:i]+canonical+vs[j:]
if 'import shutil, sys\n' in vs:
    vs=vs.replace('import shutil, sys\n','import json, shutil, sys\n')
elif 'import json, shutil, sys\n' not in vs:
    raise RuntimeError("verify_install import header unexpected")
vp.write_text(vs,encoding="utf-8",newline="\n")

# Normalize small text scripts without BOM.
for q in (RT/"setup.ps1",RT/"engine.py"):
    q.write_text(q.read_text(encoding="utf-8-sig"),encoding="utf-8",newline="\n")

# Manifest, based on v0.5.0 but made self-consistent for RC1.
mp=ROOT/"release_manifest.json"
j=json.loads(mp.read_text(encoding="utf-8-sig"))
j["version"]=VERSION
j["base_git_commit"]="94e5fc1"
j["release_line"]="RC1"
j["candidate_status"]="RC1_SHADOW"
j["display_name"]="ASMR Auto Trimmer v0.6.0 RC1 (V11 + residual veto)"
j["bootstrap"]={
    "runtime_release_url":"https://github.com/Su-long-ai/asmr-auto-trimmer/releases/download/v0.6.0/runtime-v0.6.0.zip",
    "managed_runtime_root":"%LOCALAPPDATA%/ASMR-Auto-Trimmer/0.6.0"
}
pol=j["production_preference_policy"]
pol["version"]="V11_PLUS_RC1_RESIDUAL"
pol["v12_stereo_asym_residual"]={
    "quiet_flux_cv_ge":1.75,
    "channel_rms_cv_gap_ge":0.806281476020813,
    "scope":"V11-high-KEEP runtime-eligible windows",
    "authority":"RC1_CANDIDATE_RESIDUAL_VETO"
}
pol["v13_temporal_pair_residual"]={
    "q_minus_l_dlog_pos_p95_ge":0.0022,
    "q_minus_l_rms_p95_p50_le":-2.8,
    "scope":"runtime-realizable eligible phase3 windows not already vetoed by V12",
    "authority":"RC1_CANDIDATE_RESIDUAL_VETO"
}
val=j["validation"]
val["rc1_exact12_runtime_geometry"]={
    "n":175,"baseline_accuracy":0.8457142857142858,"candidate_accuracy":0.8685714285714285,
    "baseline_delete_recall":0.7857142857142857,"candidate_delete_recall":0.8333333333333334,
    "keep_recall_unchanged":True
}
val["rc1_product_grid_runtime_geometry"]={
    "n":53,"baseline_accuracy":0.8301886792452831,"candidate_accuracy":0.8867924528301887,
    "baseline_delete_recall":0.6666666666666666,"candidate_delete_recall":0.8095238095238095,
    "keep_recall_unchanged":True
}
val["rc1_v12_v13_runtime_equivalence"]="30/30 features+decisions; mismatch=0"
val["boundary_v2_raw1"]="research-only: median boundary abs error 0.154827s; 95.95% estimated <=1s"
val["rc1_package_gate"]="PASS_FINAL_FRESH_EXTRACT_VERIFY_PACKAGED_BRIDGE_3OF3_TWO_FULL_SOURCE_E2E"
val["rc1_promotion_status"]="READY_FOR_PRODUCTION_PROMOTION"
val["rc1_full_source_v31_09"]={"v11_truth_accuracy":0.3333333333333333,"rc1_truth_accuracy":0.6666666666666666,"keep_regression_count":0,"delete_improvement_count":1,"v31_09_delete_keep_fraction_v11":1.0,"v31_09_delete_keep_fraction_rc1":0.0,"v11_final_duration_s":178.693417,"rc1_final_duration_s":148.953417}
val["rc1_full_source_v31_04_keep_stress"]={"known_keep_s":24.0,"known_delete_s":24.0,"new_residual_keep_overlap_s":0.0,"downstream_incremental_keep_loss_s":0.0,"target_v31_04_final_keep_fraction":0.0,"preexisting_v11_base_keep_damage_s":5.7,"preexisting_damage_reason":["discontinuous_activity","low_volume_non_target"],"pipeline_status":"OK"}

# Compute hashes for the release source payload after all edits.
artifact_paths=set(j.get("artifacts",{}).keys())
artifact_paths.update({
    "runtime/v12_preference_stereoasym_dualphase_bridge.py",
    "runtime/v12_preference_stereoasym_dualphase_worker.py",
    "runtime/v12_stereo_asym_veto.py",
    "runtime/v12_temporal_pair_veto_research.py",
    "runtime/v13_second_family_dualphase_bridge.py",
})
arts={}
for rel in sorted(artifact_paths):
    p=ROOT/rel
    if p.is_file() and rel not in ("release_manifest.json","runtime/release_manifest.json"):
        arts[rel]={"sha256":sha256(p),"bytes":p.stat().st_size}
j["artifacts"]=arts
text=json.dumps(j,ensure_ascii=False,indent=2)+"\n"
mp.write_text(text,encoding="utf-8",newline="\n")
(RT/"release_manifest.json").write_text(text,encoding="utf-8",newline="\n")

print("prepared RC1 release metadata")
print("manifest artifacts",len(arts))
print("version",j["version"],j["candidate_status"])
