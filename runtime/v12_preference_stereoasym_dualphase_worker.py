from __future__ import annotations
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import v11_preference_guard_worker as v11w
import v12_stereo_asym_veto as acoustic

SCHEMA="user_preference_v12_dualphase_stereoasym_worker_v1"
MARKER="__V12_DUALPHASE_JSON__"

def _v11_high_keep(x):
    return bool(x.get("v7_keep")) and (not bool(x.get("incremental_veto")) or bool(x.get("v11_guard_keep")))

def _annotate_phase3(rows,source):
    ids=[];spans=[]
    for i,x in enumerate(rows):
        a,b=map(float,x.get("span",[0.0,0.0]));dur=b-a
        eligible=_v11_high_keep(x) and 11.9<=dur<=12.1
        x["v12_stereoasym_eligible"]=bool(eligible)
        x["v12_stereoasym_phase"]="phase3" if eligible else None
        x["v12_stereoasym_veto"]=False
        x["v12_stereoasym_qflux"]=None
        x["v12_stereoasym_rms_cv_gap"]=None
        if eligible:
            ids.append(i);spans.append((a,b))
    scores=acoustic.score_spans(source,spans) if spans else []
    regions=[]
    for i,z in zip(ids,scores):
        x=rows[i]
        x["v12_stereoasym_qflux"]=float(z["quiet_flux_cv"])
        x["v12_stereoasym_rms_cv_gap"]=float(z["channel_rms_cv_gap"])
        x["v12_stereoasym_veto"]=bool(z["veto"])
        if z["veto"]:
            a,b=map(float,x["span"])
            regions.append({"start":a,"end":b,"type":"v12_dualphase_stereo_asym_veto",
              "detail":{"phase":"phase3","quiet_flux_cv":float(z["quiet_flux_cv"]),
                        "channel_rms_cv_gap":float(z["channel_rms_cv_gap"]),
                        "quiet_flux_cv_threshold":float(acoustic.QFLUX_THRESHOLD),
                        "channel_rms_cv_gap_threshold":float(acoustic.RMS_CV_GAP_THRESHOLD),
                        "authority":"V12_DUALPHASE_SHADOW_ONLY"}})
    return regions

def _phase0_supported(rows,duration):
    by={round(float(x["span"][0]),6):x for x in rows}
    spans=[];support=[]
    a=6.0
    while a+12<=float(duration)+1e-6:
        l=by.get(round(a-3.0,6));r=by.get(round(a+3.0,6))
        if l is not None and r is not None and _v11_high_keep(l) and _v11_high_keep(r):
            spans.append((a,a+12.0))
            support.append((list(map(float,l["span"])),list(map(float,r["span"]))))
        a+=6.0
    return spans,support

def augment_v11_result(path:Path,out:dict,explicit_spans=None):
    path=Path(path).resolve()
    rows=out.get("windows",[]) or []
    regions=_annotate_phase3(rows,path)

    phase0_spans=[];phase0_support=[];phase0_scores=[]
    if explicit_spans is None and rows:
        phase0_spans,phase0_support=_phase0_supported(rows,out.get("duration_s",0.0))
        phase0_scores=acoustic.score_spans(path,phase0_spans) if phase0_spans else []
        for sp,sup,z in zip(phase0_spans,phase0_support,phase0_scores):
            if not z["veto"]:continue
            regions.append({"start":float(sp[0]),"end":float(sp[1]),"type":"v12_dualphase_stereo_asym_veto",
              "detail":{"phase":"phase0_supported","support_windows":sup,
                        "quiet_flux_cv":float(z["quiet_flux_cv"]),
                        "channel_rms_cv_gap":float(z["channel_rms_cv_gap"]),
                        "quiet_flux_cv_threshold":float(acoustic.QFLUX_THRESHOLD),
                        "channel_rms_cv_gap_threshold":float(acoustic.RMS_CV_GAP_THRESHOLD),
                        "authority":"V12_DUALPHASE_SHADOW_ONLY"}})

    v11cuts=list(out.get("v11_proposed_preference_veto_cuts",[]) or [])
    out["schema"]=SCHEMA
    out["authority"]="V12_DUALPHASE_SHADOW_ONLY_NO_PRODUCTION_CHANGE"
    out["v12_dualphase_policy"]="phase3 V11-high-KEEP windows plus phase0 12s windows only when both adjacent phase3 windows are V11 high-KEEP; fixed qflux/stereo-gap veto"
    out["v12_phase0_supported_count"]=len(phase0_spans)
    out["v12_phase0_veto_count"]=sum(1 for z in phase0_scores if z["veto"])
    out["v12_phase3_veto_count"]=sum(1 for r in regions if r["detail"]["phase"]=="phase3")
    out["v12_stereoasym_regions"]=regions
    out["v12_proposed_preference_veto_cuts"]=v11cuts+regions
    return out

def score_path(path:Path,explicit_spans=None,device="cuda"):
    path=Path(path).resolve()
    out=v11w.score_path(path,explicit_spans=explicit_spans,device=device)
    return augment_v11_result(path,out,explicit_spans=explicit_spans)

def main():
    req=Path(sys.argv[1]);data=json.loads(req.read_text(encoding="utf-8"))
    explicit=data.get("spans_by_path") or {};result={}
    for p0 in data.get("paths",[]):
        p=Path(p0).resolve()
        try:
            spans=explicit.get(str(p)) or explicit.get(str(p).lower())
            result[str(p)]=score_path(p,explicit_spans=spans,device=data.get("device","cuda"))
        except Exception as exc:
            result[str(p)]={"schema":SCHEMA,"source":str(p),"decision":"ERROR","error":f"{type(exc).__name__}: {exc}"}
    print(MARKER+json.dumps(result,ensure_ascii=False))

if __name__=="__main__":main()
