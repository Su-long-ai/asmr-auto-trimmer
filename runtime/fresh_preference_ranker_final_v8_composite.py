from __future__ import annotations
from pathlib import Path
import sys, joblib, numpy as np

ROOT=Path(__file__).resolve().parent
V7_PATH=ROOT/"fresh_preference_ranker_final_v7.joblib"
CLAP_THRESHOLD=0.35
V7_THRESHOLD=0.5

sys.path.insert(0,str(ROOT))
import asmr_v2_runtime as core
import stereo_semantic_gate_v4 as clap_gate

_V7=None
_FEATURE_CACHE={}

def load_v7():
    global _V7
    if _V7 is None:
        _V7=joblib.load(V7_PATH)["model"]
    return _V7

def _unit(v):
    v=np.asarray(v,dtype=np.float32).reshape(-1)
    return v/max(float(np.linalg.norm(v)),1e-9)

def _source_features(source):
    key=str(Path(source))
    if key not in _FEATURE_CACHE:
        X,c,d,_=core.extract_decision_features(Path(source))
        _FEATURE_CACHE[key]=(np.asarray(X,dtype=np.float32),np.asarray(c,dtype=np.float64),float(d))
    return _FEATURE_CACHE[key]

def interval_feature(source,start_s,end_s):
    X,c,_=_source_features(source)
    a=float(start_s);b=float(end_s);half=core.POOL_S/2
    ov=np.maximum(0,np.minimum(c+half,b)-np.maximum(c-half,a))
    if ov.max()<=0:
        return _unit(X[int(np.argmin(np.abs(c-(a+b)/2)))])
    ix=np.flatnonzero(ov>0)
    return _unit(np.average(X[ix],axis=0,weights=ov[ix]))

def score_spans(source,spans,device="cuda"):
    spans=[(float(a),float(b)) for a,b in spans]
    if not spans:return []
    v7=load_v7()
    F=np.stack([interval_feature(source,a,b) for a,b in spans])
    vp=v7.predict_proba(F)[:,1]
    results=[{
        "span":[a,b],
        "v7_p_keep":float(p),
        "v7_keep":bool(p>=V7_THRESHOLD),
        "clap_mean":None,
        "clap_threshold":CLAP_THRESHOLD,
        "final_keep":False,
        "decision":"DELETE_V7"
    } for (a,b),p in zip(spans,vp)]
    ids=[i for i,p in enumerate(vp) if p>=V7_THRESHOLD]
    if ids:
        cr=clap_gate.score_spans(source,[spans[i] for i in ids],device=device)
        for i,r in zip(ids,cr):
            cm=float(r["mean"])
            keep=cm>=CLAP_THRESHOLD
            results[i]["clap_mean"]=cm
            results[i]["clap_detail"]=r
            results[i]["final_keep"]=bool(keep)
            results[i]["decision"]="KEEP" if keep else "DELETE_CLAP_VETO"
    return results

def predict_spans(source,spans,device="cuda"):
    return [r["final_keep"] for r in score_spans(source,spans,device=device)]
