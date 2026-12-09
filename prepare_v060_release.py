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

# Production README / release notes.
(ROOT/"README.md").write_text("""# ASMR Auto Trimmer v0.6.0 — Residual Guard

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
`%LOCALAPPDATA%\\ASMR-Auto-Trimmer\\0.6.0`.

Requirements: Windows 10/11, an NVIDIA CUDA-capable GPU, Internet access for
first setup, and several GiB of free disk space. Audio is processed locally.

## Build

```powershell
powershell -ExecutionPolicy Bypass -File .\\build.ps1 -Version 0.6.0
```

## Privacy

The release payload contains no source ASMR audio, human-label JSON, blind
review clips, or source-to-label mappings.

## License

Project code is MIT licensed. Third-party repositories and model weights retain
their own licenses and terms.
""",encoding="utf-8",newline="\n")

(ROOT/"RELEASE_NOTES.md").write_text("""# ASMR Auto Trimmer v0.6.0 — Residual Guard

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
    require(manifest.get("candidate_status")=="PRODUCTION","release manifest is not marked PRODUCTION")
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
j["release_line"]="Core"
j["candidate_status"]="PRODUCTION"
j["display_name"]="ASMR Auto Trimmer v0.6.0 (Residual Guard)"
j["bootstrap"]={
    "runtime_release_url":"https://github.com/Su-long-ai/asmr-auto-trimmer/releases/download/v0.6.0/runtime-v0.6.0.zip",
    "managed_runtime_root":"%LOCALAPPDATA%/ASMR-Auto-Trimmer/0.6.0"
}
pol=j["production_preference_policy"]
pol["version"]="V11_RESIDUAL_GUARD"
pol["v12_stereo_asym_residual"]={
    "quiet_flux_cv_ge":1.75,
    "channel_rms_cv_gap_ge":0.806281476020813,
    "scope":"V11-high-KEEP runtime-eligible windows",
    "authority":"PRODUCTION_RESIDUAL_VETO"
}
pol["v13_temporal_pair_residual"]={
    "q_minus_l_dlog_pos_p95_ge":0.0022,
    "q_minus_l_rms_p95_p50_le":-2.8,
    "scope":"runtime-realizable eligible phase3 windows not already vetoed by V12",
    "authority":"PRODUCTION_RESIDUAL_VETO"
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
val["rc1_package_gate"]="PASS_FINAL_FRESH_EXTRACT_VERIFY_PACKAGED_BRIDGE_3OF3_FULL_SOURCE_E2E_PLUS_ADDITIONAL_TWO_SOURCE_AB"
val["rc1_promotion_status"]="PROMOTED_TO_PRODUCTION"
val["production_release"]="v0.6.0 Residual Guard"
val["rc1_full_source_v31_09"]={"v11_truth_accuracy":0.3333333333333333,"rc1_truth_accuracy":0.6666666666666666,"keep_regression_count":0,"delete_improvement_count":1,"v31_09_delete_keep_fraction_v11":1.0,"v31_09_delete_keep_fraction_rc1":0.0,"v11_final_duration_s":178.693417,"rc1_final_duration_s":148.953417}
val["rc1_full_source_v31_04_keep_stress"]={"known_keep_s":24.0,"known_delete_s":24.0,"new_residual_keep_overlap_s":0.0,"downstream_incremental_keep_loss_s":0.0,"target_v31_04_final_keep_fraction":0.0,"preexisting_v11_base_keep_damage_s":5.7,"preexisting_damage_reason":["discontinuous_activity","low_volume_non_target"],"pipeline_status":"OK"}

val["rc1_additional_two_source_packaged_ab"]={
    "truth_s":108.0,
    "v11_duration_weighted_accuracy":0.24797222222222542,
    "v060_duration_weighted_accuracy":0.719620370370404,
    "keep_truth_s":43.78099999999995,
    "v11_keep_survival":0.5957150362029228,
    "v060_keep_survival":0.6863708001188195,
    "delete_truth_s":64.21900000000005,
    "v11_delete_removal":0.010900200875133768,
    "v060_delete_removal":0.7422881078808701,
    "local_keep_regression":{"id":"CA3-04","lost_keep_s":7.780999999999949},
    "local_keep_rescue":{"id":"V31-03","rescued_keep_s":11.750000000001819},
    "batch_product_gate":"2/2 accepted_by_clap; ok=2 rejected=0 fail=0",
    "evidence":"metadata/rc1_packaged_fullsource_ab_v1.json",
    "interpretation":"global product gain; local KEEP trade-off explicitly retained"
}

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
