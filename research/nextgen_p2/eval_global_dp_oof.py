from __future__ import annotations
import argparse,itertools,json,math,sys,time
from pathlib import Path
from collections import defaultdict
import numpy as np

REPO=Path(__file__).resolve().parents[2]
P0=REPO/"research"/"nextgen_p0"
P2=REPO/"research"/"nextgen_p2"
for x in (P0,P2):
    if str(x) not in sys.path:sys.path.insert(0,str(x))
from benchmark import load_raw_intervals,canonicalize
from segment_dp import select_segments

THRESHOLDS=(.15,.20,.25,.275,.30,.325,.35,.375,.40,.425,.45,.475,.50,.525,.55,.575,.60,.625,.65,.70)
SEGMENT_COSTS=(0.0,.25,.5,1.0,2.0,4.0,8.0,16.0,24.0)
MIN_KEEPS=(1.0,3.0,6.0,12.0)
MODES={
  "local":(1.0,0.0,0.0),
  "ms_70_20_10":(.70,.20,.10),
  "ms_50_30_20":(.50,.30,.20),
}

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
    s=0.0
    for x,z in spans:
        lo=max(a,x);hi=min(b,z)
        if hi>lo:s+=hi-lo
    return min(max(s,0.0),max(0.0,b-a))

def params_key(mode,threshold,cost,mink):
    return f"{mode}|t={threshold:.2f}|c={cost:g}|m={mink:g}"

def add_metric(dst,fold,label,duration,kept,cuts=0):
    d=dst[fold]
    if label=="KEEP":
        d["keep_total"]+=duration;d["keep_correct"]+=kept
    else:
        d["delete_total"]+=duration;d["delete_correct"]+=duration-kept
    d["cuts"]+=cuts

def summarize(d):
    kt=d["keep_total"];dt=d["delete_total"]
    kc=d["keep_correct"];dc=d["delete_correct"]
    total=kt+dt
    return {
      "accuracy":(kc+dc)/total if total else 0.0,
      "keep_recall":kc/kt if kt else 0.0,
      "delete_recall":dc/dt if dt else 0.0,
      "supervised_s":total,
    }

def agg(folds,which):
    z={"keep_total":0.0,"delete_total":0.0,"keep_correct":0.0,"delete_correct":0.0,"cuts":0}
    for f in which:
        q=folds[int(f)]
        for k in z:z[k]+=q[k]
    return z

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--timelines",type=Path,required=True)
    ap.add_argument("--labels",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()

    idx=json.loads((args.timelines/"index.json").read_text(encoding="utf-8"))
    by_source={r["source"]:r for r in idx["rows"]}
    _,raw=load_raw_intervals(args.labels)
    truth=[x for x in canonicalize(raw) if x.primary_eligible]
    truth_by_source=defaultdict(list)
    for x in truth:truth_by_source[x.source].append(x)
    folds=sorted({int(r["fold"]) for r in idx["rows"]})

    # per-param per-fold sufficient statistics.
    stats={}
    for mode,t,c,m in itertools.product(MODES,THRESHOLDS,SEGMENT_COSTS,MIN_KEEPS):
        stats[params_key(mode,t,c,m)]={f:{
          "keep_total":0.0,"delete_total":0.0,"keep_correct":0.0,"delete_correct":0.0,
          "cuts":0,"sources":0
        } for f in folds}

    t0=time.time()
    for si,row in enumerate(idx["rows"],1):
        src=row["source"];fold=int(row["fold"])
        z=np.load(args.timelines/row["file"])
        centers=z["centers"].astype(float);p=z["p_keep"].astype(float)
        duration=float(z["duration"])
        if len(p)==0:continue
        stride=float(np.median(np.diff(centers))) if len(centers)>1 else 1.0
        base=max(0.0,float(centers[0]-stride/2))
        l=logit(p)
        s6=moving_mean(l,max(1,round(6.0/stride)))
        s30=moving_mean(l,max(1,round(30.0/stride)))
        mode_u={name:a*l+b*s6+c*s30 for name,(a,b,c) in MODES.items()}
        labels=truth_by_source.get(src,[])
        if not labels:continue

        for mode,t,cost,mink in itertools.product(MODES,THRESHOLDS,SEGMENT_COSTS,MIN_KEEPS):
            u=mode_u[mode]-math.log(t/(1-t))
            seg=select_segments(u,frame_s=stride,segment_cost=cost,min_keep_s=mink)
            # Shift DP grid back to the actual first score-cell boundary.
            spans=[[max(0.0,base+a),min(duration,base+b)] for a,b in seg if b>a]
            key=params_key(mode,t,cost,mink)
            sf=stats[key][fold]
            sf["sources"]+=1
            sf["cuts"]+=len(spans)
            for iv in labels:
                kept=overlap(iv.start,iv.end,spans)
                if iv.label=="KEEP":
                    sf["keep_total"]+=iv.duration;sf["keep_correct"]+=kept
                else:
                    sf["delete_total"]+=iv.duration;sf["delete_correct"]+=iv.duration-kept
        if si%10==0 or si==len(idx["rows"]):
            print(f"{si}/{len(idx['rows'])} sources elapsed={time.time()-t0:.1f}s",flush=True)

    # Nested meta-selection: select DP params on all other folds, then score heldout.
    choices=[];held=[]
    for f in folds:
        train_f=[x for x in folds if x!=f]
        viable=[]
        relaxed=[]
        for key,pfold in stats.items():
            tr=agg(pfold,train_f);m=summarize(tr)
            row=(m["accuracy"],m["delete_recall"],m["keep_recall"],key,m)
            relaxed.append(row)
            if m["keep_recall"]>=.90 and m["delete_recall"]>=.80:
                viable.append(row)
        pool=viable if viable else relaxed
        best=max(pool,key=lambda x:(x[0],x[1],x[2]))
        key=best[3]
        tm=best[4];hm=summarize(stats[key][f])
        choices.append({"fold":f,"params":key,"train":tm,"heldout":hm,
                        "constraint_met_on_train":bool(viable)})
        held.append((f,key))

    total={"keep_total":0.0,"delete_total":0.0,"keep_correct":0.0,"delete_correct":0.0,"cuts":0}
    for f,key in held:
        q=stats[key][f]
        for k in total:total[k]+=q[k]
    nested=summarize(total);nested["cuts"]=total["cuts"]

    # Reference threshold-only candidate: local, zero segment cost, minimum 1s.
    refs=[]
    for t in THRESHOLDS:
        key=params_key("local",t,0.0,1.0)
        allm=summarize(agg(stats[key],folds))
        refs.append({"params":key,**allm})
    refs.sort(key=lambda x:x["accuracy"],reverse=True)

    # Full-OOF Pareto screen only; not primary evidence.
    screen=[]
    for key,pfold in stats.items():
        m=summarize(agg(pfold,folds))
        if m["keep_recall"]>=.90 and m["delete_recall"]>=.80:
            screen.append({"params":key,**m})
    screen.sort(key=lambda x:(x["accuracy"],x["delete_recall"]),reverse=True)

    out={
      "schema":"asmr_nextgen_p2_global_dp_oof_v1",
      "timeline_source":idx["schema"],
      "grid":{"modes":MODES,"thresholds":THRESHOLDS,"segment_costs":SEGMENT_COSTS,"min_keep_s":MIN_KEEPS},
      "nested":nested,"nested_choices":choices,
      "threshold_only_reference":refs,
      "screen_pareto_top":screen[:40],
      "elapsed_s":time.time()-t0,
    }
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print("NESTED",json.dumps(nested,indent=2))
    print("THRESHOLD",json.dumps(refs[:6],indent=2))
    print("SCREEN",json.dumps(screen[:10],indent=2))
if __name__=="__main__":
    main()
