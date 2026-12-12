from __future__ import annotations
import argparse,itertools,json,math,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[2]
P0=REPO/"research"/"nextgen_p0";P2=REPO/"research"/"nextgen_p2"
for x in (P0,P2):
    if str(x) not in sys.path:sys.path.insert(0,str(x))
from benchmark import load_raw_intervals,canonicalize
from segment_dp import select_segments

THRESHOLDS=(.30,.35,.40,.45,.50,.55,.60,.65)
SEGMENT_COSTS=(0.0,1.0,2.0,4.0,8.0,16.0)
MIN_KEEPS=(1.0,3.0,6.0,12.0)

def logit(p):
    p=np.clip(np.asarray(p,float),1e-5,1-1e-5)
    return np.log(p/(1-p))

def moving_mean(x,n):
    if n<=1:return x.copy()
    n=int(n);left=n//2;right=n-1-left
    xp=np.pad(x,(left,right),mode="edge")
    cs=np.r_[0.0,np.cumsum(xp,dtype=np.float64)]
    return (cs[n:]-cs[:-n])/n

def overlap(a,b,spans):
    total=0.0
    for x,z in spans:
        lo=max(a,x);hi=min(b,z)
        if hi>lo:total+=hi-lo
    return min(max(total,0.0),max(0.0,b-a))

def key(sig,t,c,m):return f"{sig}|t={t:.2f}|c={c:g}|m={m:g}"

def zero():
    return {"keep_total":0.0,"delete_total":0.0,"keep_correct":0.0,"delete_correct":0.0,"cuts":0,"sources":0}

def sumstats(pfold,folds):
    o=zero()
    for f in folds:
        q=pfold[int(f)]
        for k in o:o[k]+=q[k]
    return o

def summary(q):
    kt=q["keep_total"];dt=q["delete_total"];kc=q["keep_correct"];dc=q["delete_correct"]
    return {"accuracy":(kc+dc)/(kt+dt),"keep_recall":kc/kt,"delete_recall":dc/dt,
            "supervised_s":kt+dt,"cuts":int(q["cuts"])}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--timelines",type=Path,required=True)
    ap.add_argument("--labels",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()

    idx=json.loads((args.timelines/"index.json").read_text(encoding="utf-8"))
    _,raw=load_raw_intervals(args.labels)
    truth=[x for x in canonicalize(raw) if x.primary_eligible]
    by=defaultdict(list)
    for x in truth:by[x.source].append(x)
    folds=sorted({int(r["fold"]) for r in idx["rows"]})

    sig_names=("p2","p6","p12","mix6_12","mix2_6_12","mix6_12_30")
    stats={key(s,t,c,m):{f:zero() for f in folds}
           for s,t,c,m in itertools.product(sig_names,THRESHOLDS,SEGMENT_COSTS,MIN_KEEPS)}

    t0=time.time()
    for si,row in enumerate(idx["rows"],1):
        src=row["source"];fold=int(row["fold"])
        z=np.load(args.timelines/row["file"])
        centers=z["centers"].astype(float);duration=float(z["duration"])
        if len(centers)<1 or src not in by:continue
        stride=float(np.median(np.diff(centers))) if len(centers)>1 else 1.0
        base=max(0.0,float(centers[0]-stride/2))
        l2=logit(z["p2"]);l6=logit(z["p6"]);l12=logit(z["p12"])
        l30=moving_mean(l12,max(1,round(30.0/stride)))
        signals={
          "p2":l2,
          "p6":l6,
          "p12":l12,
          "mix6_12":.35*l6+.65*l12,
          "mix2_6_12":.15*l2+.25*l6+.60*l12,
          "mix6_12_30":.30*l6+.50*l12+.20*l30,
        }
        for s,t,cost,mink in itertools.product(sig_names,THRESHOLDS,SEGMENT_COSTS,MIN_KEEPS):
            u=signals[s]-math.log(t/(1-t))
            seg=select_segments(u,frame_s=stride,segment_cost=cost,min_keep_s=mink)
            spans=[[max(0.0,base+a),min(duration,base+b)] for a,b in seg if b>a]
            q=stats[key(s,t,cost,mink)][fold];q["sources"]+=1;q["cuts"]+=len(spans)
            for iv in by[src]:
                kept=overlap(iv.start,iv.end,spans)
                if iv.label=="KEEP":
                    q["keep_total"]+=iv.duration;q["keep_correct"]+=kept
                else:
                    q["delete_total"]+=iv.duration;q["delete_correct"]+=iv.duration-kept
        if si%20==0 or si==len(idx["rows"]):
            print(f"{si}/{len(idx['rows'])} elapsed={time.time()-t0:.2f}s",flush=True)

    nested_choices=[];held=[]
    for f in folds:
        train=[x for x in folds if x!=f]
        viable=[];allrows=[]
        for pk,pfold in stats.items():
            m=summary(sumstats(pfold,train))
            rec=(m["accuracy"],m["delete_recall"],m["keep_recall"],pk,m)
            allrows.append(rec)
            if m["keep_recall"]>=.90 and m["delete_recall"]>=.80:viable.append(rec)
        pool=viable if viable else allrows
        best=max(pool,key=lambda x:(x[0],x[1],x[2]))
        pk=best[3];hm=summary(stats[pk][f])
        nested_choices.append({"fold":f,"params":pk,"train":best[4],"heldout":hm,"constraint_met":bool(viable)})
        held.append((f,pk))
    total=zero()
    for f,pk in held:
        for k,v in stats[pk][f].items():total[k]+=v
    nested=summary(total)

    screen=[]
    for pk,pfold in stats.items():
        m=summary(sumstats(pfold,folds))
        if m["keep_recall"]>=.90 and m["delete_recall"]>=.80:screen.append({"params":pk,**m})
    screen.sort(key=lambda x:(x["accuracy"],x["delete_recall"],-x["cuts"]),reverse=True)

    best_by_signal={}
    for s in sig_names:
        rows=[]
        for pk,pfold in stats.items():
            if not pk.startswith(s+"|"):continue
            m=summary(sumstats(pfold,folds));rows.append({"params":pk,**m})
        best_by_signal[s]=max(rows,key=lambda x:x["accuracy"])

    out={"schema":"asmr_nextgen_p2_global_dp_multiscale_oof_v1","nested":nested,
         "nested_choices":nested_choices,"screen_pareto_top":screen[:50],
         "best_by_signal":best_by_signal,
         "grid":{"signals":sig_names,"thresholds":THRESHOLDS,"segment_costs":SEGMENT_COSTS,"min_keep_s":MIN_KEEPS},
         "elapsed_s":time.time()-t0}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print("NESTED",json.dumps(nested,indent=2))
    print("BEST_SIGNAL",json.dumps(best_by_signal,indent=2))
    print("PARETO",json.dumps(screen[:12],indent=2))
if __name__=="__main__":main()
