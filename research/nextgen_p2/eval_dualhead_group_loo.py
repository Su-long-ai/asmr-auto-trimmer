from __future__ import annotations
import argparse,itertools,json,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[2]
for q in (REPO/"research"/"nextgen_p0",REPO/"research"/"nextgen_p2"):
    if str(q) not in sys.path:sys.path.insert(0,str(q))
from benchmark import load_raw_intervals,canonicalize
from segment_dp import select_segments

ALPHAS=(0.,.10,.15,.20,.25,.30)
BETAS=(0.,.25,.50)
BIASES=(-.25,0.,.25,.50)
COSTS=(2.,4.,8.)
MINS=(3.,6.,12.)

def logit(p):
    p=np.clip(np.asarray(p,float),1e-5,1-1e-5);return np.log(p/(1-p))
def mov(x,n):
    if n<=1:return x.copy()
    l=n//2;r=n-1-l;xp=np.pad(x,(l,r),mode="edge");cs=np.r_[0.,np.cumsum(xp)]
    return (cs[n:]-cs[:-n])/n
def ov(a,b,sp):
    return min(sum(max(0.,min(b,z)-max(a,x)) for x,z in sp),max(0.,b-a))
def zero():return {"kt":0.,"dt":0.,"kc":0.,"dc":0.,"cuts":0}
def add(a,b):return {k:a[k]+b[k] for k in a}
def summ(q):
    den=q["kt"]+q["dt"]
    return {"accuracy":(q["kc"]+q["dc"])/den if den else None,
            "keep_recall":q["kc"]/q["kt"] if q["kt"] else None,
            "delete_recall":q["dc"]/q["dt"] if q["dt"] else None,
            "cuts":int(q["cuts"])}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--local",type=Path,required=True);ap.add_argument("--interval",type=Path,required=True)
    ap.add_argument("--labels",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    A=json.loads((args.local/"index.json").read_text(encoding="utf-8"))
    B=json.loads((args.interval/"index.json").read_text(encoding="utf-8"));bm={r["source"]:r for r in B["rows"]}
    _,raw=load_raw_intervals(args.labels);truth=[x for x in canonicalize(raw) if x.primary_eligible]
    bysrc=defaultdict(list);groups=sorted({x.group for x in truth})
    for x in truth:bysrc[x.source].append(x)
    params=list(itertools.product(ALPHAS,BETAS,BIASES,COSTS,MINS))
    stats={par:{g:zero() for g in groups} for par in params};t0=time.time()

    for n,r in enumerate(A["rows"],1):
        src=r["source"];g=bysrc[src][0].group
        z1=np.load(args.local/r["file"]);z2=np.load(args.interval/bm[src]["file"])
        c=z1["centers"].astype(float);p1=z1["p_keep"].astype(float);p2=z2["p_keep"].astype(float);dur=float(z1["duration"])
        if len(p1)!=len(p2) or not np.allclose(c,z2["centers"],atol=1e-6):raise RuntimeError("timeline mismatch")
        stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;base=max(0.,float(c[0]-stride/2))
        l1=logit(p1);l2=logit(p2);ctx=mov(l1,max(1,round(60/stride)));contrast=l1-ctx
        for par in params:
            a,b,bias,cost,mink=par;u=a*l1+(1-a)*l2+b*contrast+bias
            seg=select_segments(u,frame_s=stride,segment_cost=cost,min_keep_s=mink)
            spans=[[max(0.,base+x),min(dur,base+y)] for x,y in seg if y>x]
            q=stats[par][g];q["cuts"]+=len(spans)
            for iv in bysrc[src]:
                kept=ov(iv.start,iv.end,spans)
                if iv.label=="KEEP":q["kt"]+=iv.duration;q["kc"]+=kept
                else:q["dt"]+=iv.duration;q["dc"]+=iv.duration-kept
        if n%20==0 or n==len(A["rows"]):print(n,"/",len(A["rows"]),"elapsed",round(time.time()-t0,2),flush=True)

    screen=[]
    for par,pg in stats.items():
        q=zero()
        for g in groups:q=add(q,pg[g])
        m=summ(q)
        if m["keep_recall"]>=.90 and m["delete_recall"]>=.80:screen.append({"params":par,**m})
    screen.sort(key=lambda x:(x["accuracy"],x["delete_recall"],-x["cuts"]),reverse=True)

    total=zero();choices=[]
    for hold in groups:
        pool=[];rel=[]
        for par,pg in stats.items():
            q=zero()
            for g in groups:
                if g!=hold:q=add(q,pg[g])
            m=summ(q);rec=(m["accuracy"],m["delete_recall"],par,m)
            if m["keep_recall"]>=.90:rel.append(rec)
            if m["keep_recall"]>=.90 and m["delete_recall"]>=.80:pool.append(rec)
        chosen=max(pool or rel,key=lambda x:(x[0],x[1]));par=chosen[2]
        hm=summ(stats[par][hold]);total=add(total,stats[par][hold])
        choices.append({"group":hold,"params":par,"strict_train":bool(pool),"train":chosen[3],"heldout":hm})
    loo=summ(total)
    out={"schema":"asmr_nextgen_p2_dualhead_group_loo_v1","group_loo":loo,"choices":choices,
         "screen_top":screen[:40],"grid":{"alpha":ALPHAS,"beta":BETAS,"bias":BIASES,"cost":COSTS,"min_keep":MINS},
         "elapsed_s":time.time()-t0}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print("GROUP_LOO",json.dumps(loo,indent=2));print("SCREEN",json.dumps(screen[:10],indent=2))
if __name__=="__main__":main()
