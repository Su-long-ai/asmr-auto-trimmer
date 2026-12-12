from __future__ import annotations
import argparse,json,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

REPO=Path(__file__).resolve().parents[2]
P2=REPO/"research"/"nextgen_p2"
LEGACY=Path(r"D:\cpod\speech_vad_eval")
for p in (P2,LEGACY):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
from segment_dp import select_segments
import asmr_v2_shadow as core

WINDOW=12.0
STRIDE=6.0
PHASE=3.0

def logit(p):
    p=np.clip(np.asarray(p,float),1e-5,1-1e-5)
    return np.log(p/(1-p))

def mov(x,n):
    if n<=1:return np.asarray(x,float).copy()
    n=int(n);l=n//2;r=n-1-l
    xp=np.pad(np.asarray(x,float),(l,r),mode="edge")
    cs=np.r_[0.0,np.cumsum(xp,dtype=np.float64)]
    return (cs[n:]-cs[:-n])/n

def merge(spans):
    xs=sorted([[float(a),float(b)] for a,b in spans if b>a]);out=[]
    for a,b in xs:
        if not out or a>out[-1][1]+1e-8:out.append([a,b])
        else:out[-1][1]=max(out[-1][1],b)
    return out

def unit(v):
    v=np.asarray(v,np.float32).reshape(-1)
    return v/max(float(np.linalg.norm(v)),1e-9)

def pooled(X,c,a,b):
    half=float(core.POOL_S)/2
    ov=np.maximum(0.0,np.minimum(c+half,b)-np.maximum(c-half,a))
    ix=np.flatnonzero(ov>0)
    if not len(ix):return unit(X[int(np.argmin(np.abs(c-(a+b)/2)))])
    return unit(np.average(X[ix],axis=0,weights=ov[ix]))

def expand(rows):
    seg=[]
    for r in rows:
        base={"id":r["id"],"group":r.get("group",""),"source":r["source"]}
        if r["kind"] in ("KEEP","DELETE"):
            a,b=float(r["start_s"]),float(r["end_s"])
            if b>a:seg.append({**base,"label":1 if r["kind"]=="KEEP" else 0,"start":a,"end":b})
        elif r["kind"]=="PARTIAL_KEEP":
            for a,b in r.get("resolved_original_keep",[]):
                a,b=float(a),float(b)
                if b>a:seg.append({**base,"label":1,"start":a,"end":b})
            for a,b in r.get("resolved_original_delete",[]):
                a,b=float(a),float(b)
                if b-a>=.2:seg.append({**base,"label":0,"start":a,"end":b})
    return seg

def grid_inside(keep,duration):
    out=[]
    st=PHASE
    last=float(duration)-WINDOW
    j=0
    while st<=last+1e-7:
        while j<len(keep) and keep[j][1]<st+WINDOW-1e-7:j+=1
        if j<len(keep) and keep[j][0]<=st+1e-7 and keep[j][1]>=st+WINDOW-1e-7:
            out.append((round(st,3),round(st+WINDOW,3)))
        st+=STRIDE
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--truth",type=Path,required=True)
    ap.add_argument("--local",type=Path,required=True)
    ap.add_argument("--interval",type=Path,required=True)
    ap.add_argument("--runtime-heads",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args();t0=time.time()

    truth=json.loads(args.truth.read_text(encoding="utf-8-sig"))
    seg=expand(truth["rows"])
    y=np.asarray([r["label"] for r in seg],int)
    g=np.asarray([r["group"] for r in seg])
    bysrc_truth=defaultdict(list)
    for r in seg:bysrc_truth[r["source"]].append(r)

    cache={}
    def source_feat(src):
        if src not in cache:
            X,c,d,t=core.extract_decision_features(Path(src))
            cache[src]=(np.asarray(X,np.float32),np.asarray(c,float),float(d),t)
        return cache[src]
    Xseg=np.stack([pooled(*source_feat(r["source"])[:2],r["start"],r["end"]) for r in seg]).astype(np.float32)

    heads=json.loads(args.runtime_heads.read_text(encoding="utf-8"))
    s=heads["selector"]
    alpha=float(s["alpha_local"]);beta=float(s["beta_contrast60"])
    bias=float(s["bias"]);cost=float(s["segment_cost"]);mink=float(s["min_keep_s"])

    A=json.loads((args.local/"index.json").read_text(encoding="utf-8"))
    B=json.loads((args.interval/"index.json").read_text(encoding="utf-8"))
    bm={r["source"]:r for r in B["rows"]}
    ar={r["source"]:r for r in A["rows"]}

    bygroup_sources=defaultdict(list)
    for src in ar:
        if src in bysrc_truth:bygroup_sources[bysrc_truth[src][0]["group"]].append(src)

    rows=[];source_rows=[];total_keep=0.0;total_grid=0
    for hold in sorted(bygroup_sources):
        tr=g!=hold
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.05,class_weight="balanced",max_iter=5000,random_state=0))
        model.fit(Xseg[tr],y[tr])
        for src in bygroup_sources[hold]:
            z1=np.load(args.local/ar[src]["file"])
            z2=np.load(args.interval/bm[src]["file"])
            c=z1["centers"].astype(float);p1=z1["p_keep"].astype(float);p2=z2["p_keep"].astype(float)
            duration=float(z1["duration"]);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.0
            base=max(0.0,float(c[0]-stride/2))
            l1=logit(p1);l2=logit(p2);ctx=mov(l1,max(1,round(60.0/stride)))
            u=alpha*l1+(1-alpha)*l2+beta*(l1-ctx)+bias
            keep=merge([[max(0.0,base+a),min(duration,base+b)] for a,b in select_segments(u,frame_s=stride,segment_cost=cost,min_keep_s=mink) if b>a])
            grid=grid_inside(keep,duration)
            X,c0,d0,t=source_feat(src)
            if grid:
                F=np.stack([pooled(X,c0,a,b) for a,b in grid]).astype(np.float32)
                pv=model.predict_proba(F)[:,1]
            else:
                pv=np.empty(0,float)
            eligible=0
            for (a,b),p in zip(grid,pv):
                if p>=.5:
                    rows.append({"source":src,"group":hold,"start":a,"end":b,"p_v7":float(p)})
                    eligible+=1
            ks=sum(b-a for a,b in keep);total_keep+=ks;total_grid+=len(grid)
            source_rows.append({"source":src,"group":hold,"duration":duration,
                                "keep":keep,"keep_s":ks,"keep_segments":len(keep),
                                "grid_windows":len(grid),"v7_eligible_windows":eligible})
        print("group",hold,"sources",len(bygroup_sources[hold]),"candidate_windows",sum(r["v7_eligible_windows"] for r in source_rows if r["group"]==hold),flush=True)

    out={"schema":"asmr_nextgen_actual_residual_candidate_windows_v1",
         "authority":"RUNTIME_GEOMETRY_ONLY_NO_TRUTH_BOUNDARY_CANDIDATES",
         "grid":{"window_s":WINDOW,"stride_s":STRIDE,"phase_s":PHASE},
         "scope":"nextgen fixed keep spans; production-style exact 12s phase3 grid; strict album-LOO V7 p>=0.5 safety domain",
         "truth_rows":len(truth["rows"]),"truth_segments":len(seg),"groups":len(bygroup_sources),"sources":len(source_rows),
         "nextgen_keep_s":total_keep,"grid_windows":total_grid,"eligible_windows":len(rows),
         "feature_cache_hits":sum(bool(v[3].get("cache_hit")) for v in cache.values()),
         "elapsed_s":time.time()-t0,"sources_detail":source_rows,"windows":rows}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in out.items() if k not in ("sources_detail","windows")},ensure_ascii=False,indent=2))

if __name__=="__main__":main()
