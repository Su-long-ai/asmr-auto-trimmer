from __future__ import annotations
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import fresh_preference_ranker_final_v8_composite as v8

LOW_V7_CUTOFF=0.95
LOW_V7_CLAP_THRESHOLD=0.53

def score_spans(source,spans,device="cuda"):
    rows=v8.score_spans(source,spans,device=device)
    for r in rows:
        r["v9_shadow"]=True
        r["v9_low_v7_cutoff"]=LOW_V7_CUTOFF
        r["v9_low_v7_clap_threshold"]=LOW_V7_CLAP_THRESHOLD
        if r["final_keep"] and r["v7_p_keep"]<LOW_V7_CUTOFF and r["clap_mean"] is not None and r["clap_mean"]<LOW_V7_CLAP_THRESHOLD:
            r["final_keep"]=False
            r["decision"]="DELETE_V9_CONDITIONAL_CLAP_VETO"
    return rows

def predict_spans(source,spans,device="cuda"):
    return [r["final_keep"] for r in score_spans(source,spans,device=device)]
