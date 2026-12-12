from __future__ import annotations
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import v10_preference_policy_worker as v10w
import v9_preference_veto_worker as v9w
import v11_breath_guard as guard

SCHEMA="user_preference_v11_shadow_breath_guard_worker_v2"
MARKER="__V11_SHADOW_JSON__"

def _merge_intervals(items):
    xs=sorted((float(a),float(b)) for a,b in items if float(b)>float(a))
    out=[]
    for a,b in xs:
        if not out or a>out[-1][1]+1e-9:
            out.append([a,b])
        else:
            out[-1][1]=max(out[-1][1],b)
    return [(a,b) for a,b in out]

def _subtract_protected_cuts(cuts,protected):
    """Subtract V11 protected spans from V9 preference-veto cut union.

    This is deliberately preference-layer-only. It does not cancel quiet,
    discontinuity, speech, whole-track, or any other destructive authority.
    """
    prot=_merge_intervals(protected)
    pieces=[]
    for cut in cuts or []:
        a=float(cut["start"]);b=float(cut["end"])
        parts=[(a,b)]
        for x,z in prot:
            nxt=[]
            for p,q in parts:
                if z<=p or x>=q:
                    nxt.append((p,q));continue
                if x>p:nxt.append((p,min(x,q)))
                if z<q:nxt.append((max(z,p),q))
            parts=nxt
            if not parts:break
        for p,q in parts:
            if q-p>=0.05:
                pieces.append((p,q))
    merged=_merge_intervals(pieces)
    return [
        {"start":a,"end":b,"type":"v9_incremental_preference_veto",
         "detail":{"v11_shadow_geometry":"original_v9_cut_minus_guard_protected_union"}}
        for a,b in merged
    ]

def score_path(path:Path,explicit_spans=None,device="cuda",keep_internal=False):
    path=Path(path).resolve()
    out=v10w.score_path(path,explicit_spans=explicit_spans,device=device,keep_internal=True)
    rows=out.get("windows",[]) or []
    ids=[i for i,x in enumerate(rows) if bool(x.get("v7_keep")) and bool(x.get("incremental_veto"))]
    for x in rows:
        x["v11_guard_eligible"]=False
        x["v11_guard_score"]=None
        x["v11_guard_threshold"]=guard.THRESHOLD
        x["v11_guard_keep"]=False

    missing=[]
    for i in ids:
        x=rows[i]
        vals=x.get("_internal_v11_breath_values")
        if vals:
            score=float(min(float(v) for v in vals))
            x["v11_guard_eligible"]=True
            x["v11_guard_score"]=score
            x["v11_guard_keep"]=bool(score>=guard.THRESHOLD)
        else:
            missing.append(i)

    if missing:
        spans=[tuple(map(float,rows[i]["span"])) for i in missing]
        gs=guard.score_spans(path,spans,device=device)
        for i,r in zip(missing,gs):
            x=rows[i]
            x["v11_guard_eligible"]=True
            x["v11_guard_score"]=float(r["min_over_windows"])
            x["v11_guard_keep"]=bool(r["guard_keep"])

    guard_regions=[
        {"start":float(x["span"][0]),"end":float(x["span"][1]),"score":float(x["v11_guard_score"])}
        for x in rows if x.get("v11_guard_keep")
    ]
    protected=[(r["start"],r["end"]) for r in guard_regions]

    # Diagnostic comparison only: old semantics dropped guarded windows before
    # re-merging; it can fail when neighboring veto windows bridge across a
    # protected window. Keep it visible for regression evidence.
    shadow_rows=[]
    for x in rows:
        z=dict(x)
        if z.get("v11_guard_keep"):
            z["incremental_veto"]=False
            z["decision"]="KEEP_V11_BREATH_GUARD_SHADOW"
        shadow_rows.append(z)
    window_drop_remerge=v9w._merge_vetoes(shadow_rows)

    production_cuts=list(out.get("cuts",[]) or [])
    proposed=_subtract_protected_cuts(production_cuts,protected)

    out["schema"]=SCHEMA
    out["authority"]="SHADOW_ONLY_NO_PRODUCTION_CHANGE"
    out["rule_v11_guard"]=(
        f"V7>=0.5 AND V9 veto AND min_window(breathing.channel_max)>={guard.THRESHOLD:.3f} "
        "=> protect that 12s span from V9 preference-veto cuts only"
    )
    out["v11_guard_geometry"]="SUBTRACT_GUARD_PROTECTED_UNION_FROM_ORIGINAL_V9_PREFERENCE_CUT_UNION"
    out["v11_guard_count"]=len(guard_regions)
    out["v11_guard_regions"]=guard_regions
    out["cuts"]=production_cuts  # production V10/V9 cuts unchanged in shadow
    out["v11_window_drop_remerge_cuts"]=window_drop_remerge
    out["v11_proposed_preference_veto_cuts"]=proposed
    if not keep_internal:
        for x in rows:
            x.pop("_internal_v11_breath_values",None)
    return out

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
