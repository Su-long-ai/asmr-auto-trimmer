from __future__ import annotations
import json, sys
from pathlib import Path

import joblib
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))

import v9_preference_veto_worker as v9w
import fresh_preference_ranker_final_v8_composite as v8

MODEL_PATH=ROOT/"fresh_preference_rescue_v10_machine.joblib"
SCHEMA="user_preference_v10_v9_veto_plus_machine_rescue_worker_v1"
_MARKER="__V10_JSON__"
_BUNDLE=None

def load_rescue():
    global _BUNDLE
    if _BUNDLE is None:
        _BUNDLE=joblib.load(MODEL_PATH)
    return _BUNDLE

def _rescue_scores(features):
    b=load_rescue()
    F=np.asarray(features,dtype=np.float32)
    Z=b["pca"].transform(b["scaler"].transform(F))
    raw=np.asarray(b["model"].decision_function(Z),dtype=np.float64)
    neg=np.asarray(b["negative_raw_scores"],dtype=np.float64)
    q=np.searchsorted(neg,raw,side="right")/(len(neg)+1.0)
    return raw,q

def _merge_rescues(rows:list[dict]):
    src=[x for x in rows if x.get("v10_rescue_keep")]
    src.sort(key=lambda x:float(x["span"][0]))
    out=[]
    for x in src:
        a,b=map(float,x["span"])
        detail={"v7_p_keep":float(x["v7_p_keep"]),
                "v10_rescue_raw":float(x["v10_rescue_raw"]),
                "v10_rescue_q":float(x["v10_rescue_q"])}
        if not out or a>out[-1]["end"]+1e-6:
            out.append({"start":a,"end":b,"type":"v10_machine_preference_rescue",
                        "detail":{"windows":[detail],"support_count":1}})
        else:
            out[-1]["end"]=max(out[-1]["end"],b)
            out[-1]["detail"]["windows"].append(detail)
            out[-1]["detail"]["support_count"]+=1
    return out

def score_path(path:Path, explicit_spans=None, device="cuda", keep_internal=False):
    path=Path(path).resolve()
    out=v9w.score_path(path,explicit_spans=explicit_spans,device=device,keep_internal=keep_internal)
    rows=out.get("windows",[]) or []
    eligible=[i for i,x in enumerate(rows) if float(x.get("v7_p_keep",1.0))<0.5]
    th=float(load_rescue()["q_threshold"])
    for x in rows:
        x["v10_rescue_eligible"]=False
        x["v10_rescue_raw"]=None
        x["v10_rescue_q"]=None
        x["v10_rescue_threshold"]=th
        x["v10_rescue_keep"]=False
        x["v10_keep"]=bool(x.get("v9_keep",False)) if x.get("v7_keep") else False
    if eligible:
        feats=np.stack([
            v8.interval_feature(path,*map(float,rows[i]["span"])) for i in eligible
        ]).astype(np.float32)
        raw,q=_rescue_scores(feats)
        for j,i in enumerate(eligible):
            x=rows[i]
            x["v10_rescue_eligible"]=True
            x["v10_rescue_raw"]=float(raw[j])
            x["v10_rescue_q"]=float(q[j])
            x["v10_rescue_keep"]=bool(q[j]>=th)
            x["v10_keep"]=bool(x["v10_rescue_keep"])
            if x["v10_rescue_keep"]:
                x["decision"]="KEEP_V10_MACHINE_RESCUE"
            elif not x.get("decision"):
                x["decision"]="DELETE_V7"
    rescue_windows=_merge_rescues(rows)
    out["schema"]=SCHEMA
    out["authority"]="V9_DESTRUCTIVE_VETO_UNCHANGED_PLUS_V10_NONDESTRUCTIVE_KEEP_SUPPORT"
    out["rule_v9_veto"]="V7>=0.5 AND (CLAP<0.35 OR (V7<0.95 AND CLAP<0.53))"
    out["rule_v10_rescue"]="V7<0.5 AND group-normalized machine rescue q>=0.91"
    out["v10_rescue_threshold"]=th
    out["rescue_window_count"]=sum(bool(x.get("v10_rescue_keep")) for x in rows)
    out["rescue_regions"]=rescue_windows
    out["v10_keep_count"]=sum(bool(x.get("v10_keep")) for x in rows)
    out["cuts"]=out.get("cuts",[])  # destructive authority remains exactly V9 veto cuts
    return out

def main():
    req=Path(sys.argv[1])
    data=json.loads(req.read_text(encoding="utf-8"))
    paths=[Path(x).resolve() for x in data.get("paths",[])]
    explicit=data.get("spans_by_path") or {}
    result={}
    for path in paths:
        try:
            spans=explicit.get(str(path)) or explicit.get(str(path).lower())
            result[str(path)]=score_path(
                path,explicit_spans=spans,device=data.get("device","cuda")
            )
        except Exception as exc:
            result[str(path)]={"schema":SCHEMA,"source":str(path),"decision":"ERROR",
                               "error":f"{type(exc).__name__}: {exc}"}
    print(_MARKER+json.dumps(result,ensure_ascii=False))

if __name__=="__main__":
    main()
