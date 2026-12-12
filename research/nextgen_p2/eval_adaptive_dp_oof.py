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

BIASES=(-1.50,-1.25,-1.00,-.75,-.50,-.25,0.0,.25,.50,.75,1.0)
COSTS=(0.0,.5,1.0,2.0,4.0,8.0,16.0)
MINS=(1.0,3.0,6.0,12.0)

def logit(p):
    p=np.clip(np.asarray(p,float),1e-5,1-1e-5)
    return np.log(p/(1-p))

def moving_mean(x,n):
    if n<=1:return x.copy()
    n=int(n);left=n//2;right=n-1-left
    xp=np.pad(x,(left,right),mode="edge")
    cs=np.r_[0.,np.cumsum(xp,dtype=np.float64)]
    return (cs[n:]-cs[:-n])/n

def robust_z(x):
    med=float(np.median(x));mad=float(np.median(np.abs(x-med)))
    scale=max(1.4826*mad,.25)
    return np.clip((x-med)/scale,-5,5)

def ov(a,b,spans):
    s=0.
    for x,z in spans:
        lo=max(a,x);hi=min(b,z)
        if hi>lo:s+=hi-lo
    return min(max(s,0.),max(0.,b-a))

def zero():return {"kt":0.,"dt":0.,"kc":0.,"dc":0.,"cuts":0}
def summ(q):
    return {"accuracy":(q["kc"]+q["dc"])/(q["kt"]+q["dt"]),
            "keep_recall":q["kc"]/q["kt"],"delete_recall":q["dc"]/q["dt"],
            "cuts":int(q["cuts"])}
def add(a,b):
    return {k:a[k]+b[k] for k in a}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--timelines",type=Path,required=True)
    ap.add_argument("--labels",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    idx=json.loads((args.timelines/"index.json").read_text(encoding="utf-8"))
    _,raw=load_raw_intervals(args.labels);truth=[x for x in canonicalize(raw) if x.primary_eligible]
    by=defaultdict(list)
    for x in truth:by[x.source].append(x)
    folds=sorted({int(r["fold"]) for r in idx["rows"]})
    sigs=("raw","track25","track50","contrast25","contrast50","hybrid")
    stats={(s,b,c,m):{f:zero() for f in folds} for s,b,c,m in itertools.product(sigs,BIASES,COSTS,MINS)}
    t0=time.time()
    for n,row in enumerate(idx["rows"],1):
        src=row["source"];f=int(row["fold"])
        z=np.load(args.timelines/row["file"]);cent=z["centers"].astype(float);p=z["p_keep"].astype(float);dur=float(z["duration"])
        if not len(p) or src not in by:continue
        stride=float(np.median(np.diff(cent))) if len(cent)>1 else 1.
        base=max(0.,float(cent[0]-stride/2));l=logit(p);rz=robust_z(l)
        ctx=moving_mean(l,max(1,round(60/stride)));contrast=l-ctx
        signals={
          "raw":l,
          "track25":.75*l+.25*rz,
          "track50":.50*l+.50*rz,
          "contrast25":l+.25*contrast,
          "contrast50":l+.50*contrast,
          "hybrid":.70*l+.15*rz+.15*contrast,
        }
        for sn,bias,cost,mink in itertools.product(sigs,BIASES,COSTS,MINS):
            seg=select_segments(signals[sn]+bias,frame_s=stride,segment_cost=cost,min_keep_s=mink)
            spans=[[max(0,base+a),min(dur,base+b)] for a,b in seg if b>a]
            q=stats[(sn,bias,cost,mink)][f];q["cuts"]+=len(spans)
            for iv in by[src]:
                kept=ov(iv.start,iv.end,spans)
                if iv.label=="KEEP":q["kt"]+=iv.duration;q["kc"]+=kept
                else:q["dt"]+=iv.duration;q["dc"]+=iv.duration-kept
        if n%20==0 or n==len(idx["rows"]):print(n,"/",len(idx["rows"]),"elapsed",round(time.time()-t0,2),flush=True)

    screen=[]
    for par,pf in stats.items():
        q=zero()
        for f in folds:q=add(q,pf[f])
        m=summ(q)
        if m["keep_recall"]>=.90 and m["delete_recall"]>=.80:
            screen.append({"params":par,**m})
    screen.sort(key=lambda x:(x["accuracy"],x["delete_recall"],-x["cuts"]),reverse=True)

    choices=[];total=zero()
    for hold in folds:
        train=[f for f in folds if f!=hold];pool=[]
        for par,pf in stats.items():
            q=zero()
            for f in train:q=add(q,pf[f])
            m=summ(q)
            if m["keep_recall"]>=.90 and m["delete_recall"]>=.80:
                pool.append((m["accuracy"],m["delete_recall"],par,m))
        if not pool:
            for par,pf in stats.items():
                q=zero()
                for f in train:q=add(q,pf[f])
                m=summ(q)
                if m["keep_recall"]>=.90:pool.append((m["accuracy"],m["delete_recall"],par,m))
        best=max(pool,key=lambda x:(x[0],x[1]));par=best[2]
        hm=summ(stats[par][hold]);total=add(total,stats[par][hold])
        choices.append({"fold":hold,"params":par,"train":best[3],"heldout":hm})
    nested=summ(total)
    out={"schema":"asmr_nextgen_p2_adaptive_dp_oof_v1","screen_top":screen[:50],
         "nested":nested,"nested_choices":choices,"elapsed_s":time.time()-t0}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print("NESTED",json.dumps(nested,indent=2))
    print("SCREEN",json.dumps(screen[:12],indent=2))
if __name__=="__main__":main()
