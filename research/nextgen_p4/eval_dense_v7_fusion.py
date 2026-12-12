from __future__ import annotations
import argparse,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[2]
P2=REPO/"research"/"nextgen_p2"
if str(P2) not in sys.path:sys.path.insert(0,str(P2))
from segment_dp import select_segments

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

def overlap(a,b,spans):
    return min(sum(max(0.0,min(b,z)-max(a,x)) for x,z in spans),max(0.0,b-a))

def expand(rows):
    seg=[]
    for r in rows:
        base={"id":r["id"],"group":r.get("group",""),"source":r["source"],"round":r.get("round","")}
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

def metrics(rows,frac):
    kt=dt=kc=dc=0.0
    for r,f in zip(rows,frac):
        d=r["end"]-r["start"]
        if r["label"]==1:kt+=d;kc+=d*f
        else:dt+=d;dc+=d*(1-f)
    return {"accuracy":(kc+dc)/(kt+dt),"keep_recall":kc/kt,"delete_recall":dc/dt,
            "keep_s":kt,"delete_s":dt,"correct_keep_s":kc,"correct_delete_s":dc}

def select_with_barriers(u,stride,cost,mink,low=None,high=None,force=100.0):
    u=np.asarray(u,float)
    n=len(u)
    low=np.zeros(n,bool) if low is None else np.asarray(low,bool)
    high=np.zeros(n,bool) if high is None else np.asarray(high,bool)
    out=[];i=0
    while i<n:
        while i<n and low[i]:i+=1
        if i>=n:break
        j=i
        while j<n and not low[j]:j+=1
        z=u[i:j].copy()
        z[high[i:j]]=float(force)
        for a,b in select_segments(z,frame_s=stride,segment_cost=cost,min_keep_s=mink):
            out.append([(i*stride)+a,(i*stride)+b])
        i=j
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--truth",type=Path,required=True)
    ap.add_argument("--local",type=Path,required=True)
    ap.add_argument("--interval",type=Path,required=True)
    ap.add_argument("--v7-dense",type=Path,required=True)
    ap.add_argument("--runtime-heads",type=Path,required=True)
    ap.add_argument("--lo",type=float,default=.1)
    ap.add_argument("--hi",type=float,default=.8)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()

    truth=json.loads(args.truth.read_text(encoding="utf-8-sig"))
    seg=expand(truth["rows"])
    bysrc=defaultdict(list)
    for i,r in enumerate(seg):bysrc[r["source"]].append(i)

    A=json.loads((args.local/"index.json").read_text(encoding="utf-8"))
    B=json.loads((args.interval/"index.json").read_text(encoding="utf-8"))
    V=json.loads((args.v7_dense/"index.json").read_text(encoding="utf-8"))
    bm={r["source"]:r for r in B["rows"]}
    vm={r["source"]:r for r in V["rows"]}
    heads=json.loads(args.runtime_heads.read_text(encoding="utf-8"))
    s=heads["selector"]
    alpha=float(s["alpha_local"]);beta=float(s["beta_contrast60"])
    bias=float(s["bias"]);cost=float(s["segment_cost"]);mink=float(s["min_keep_s"])

    names=["nextgen"]
    for span in (2,6,12,24):
        for mode in ("low","high","both"):
            names.append(f"v7_{span}_{mode}")
    kept={name:np.zeros(len(seg),float) for name in names}
    plans={name:0 for name in names}
    mismatches=[]

    for r in A["rows"]:
        src=r["source"]
        if src not in bysrc:continue
        z1=np.load(args.local/r["file"])
        z2=np.load(args.interval/bm[src]["file"])
        zv=np.load(args.v7_dense/vm[src]["file"])
        c=z1["centers"].astype(float)
        c2=z2["centers"].astype(float);cv=zv["centers"].astype(float)
        if len(c)!=len(c2) or len(c)!=len(cv) or np.max(np.abs(c-c2))>1e-6 or np.max(np.abs(c-cv))>1e-6:
            mismatches.append(src);continue
        p1=z1["p_keep"].astype(float);p2=z2["p_keep"].astype(float)
        dur=float(z1["duration"]);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.0
        base=max(0.0,float(c[0]-stride/2))
        l1=logit(p1);l2=logit(p2);ctx=mov(l1,max(1,round(60.0/stride)))
        u=alpha*l1+(1-alpha)*l2+beta*(l1-ctx)+bias

        def absolute(raw):
            return merge([[max(0.0,base+a),min(dur,base+b)] for a,b in raw if b>a])

        base_plan=absolute(select_segments(u,frame_s=stride,segment_cost=cost,min_keep_s=mink))
        source_plans={"nextgen":base_plan}
        for span in (2,6,12,24):
            pv=zv[f"p{span}"].astype(float)
            low=pv<=args.lo;high=pv>=args.hi
            source_plans[f"v7_{span}_low"]=absolute(select_with_barriers(u,stride,cost,mink,low=low,high=None))
            source_plans[f"v7_{span}_high"]=absolute(select_with_barriers(u,stride,cost,mink,low=None,high=high))
            source_plans[f"v7_{span}_both"]=absolute(select_with_barriers(u,stride,cost,mink,low=low,high=high))
        for name,spans in source_plans.items():
            plans[name]+=len(spans)
            for i in bysrc[src]:
                q=seg[i];d=q["end"]-q["start"]
                kept[name][i]=overlap(q["start"],q["end"],spans)/d

    if mismatches:
        raise RuntimeError(f"timeline mismatch: {mismatches[:3]}")
    results={name:metrics(seg,kept[name]) for name in names}
    ranking=sorted(
      [{"name":n,**m,"segments":plans[n]} for n,m in results.items()],
      key=lambda r:(r["accuracy"],r["keep_recall"],r["delete_recall"]),
      reverse=True
    )
    out={"schema":"asmr_nextgen_dense_v7_runtime_fusion_v1",
         "authority":"RUNTIME_REALISTIC_GROUP_OOF_NO_TRUTH_BOUNDARY_FEATURES",
         "policy":{"lo":args.lo,"hi":args.hi,"force":100.0,"nextgen_selector":s},
         "truth_segments":len(seg),"sources":len(bysrc),
         "results":results,"ranking":ranking}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print("TOP")
    for r in ranking[:13]:
        print(json.dumps(r,ensure_ascii=False))

if __name__=="__main__":main()
