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

ALPHAS=(0.,.15,.30,.45,.60,.75,.90,1.0)
BETAS=(0.,.25,.50)
BIASES=(-1.25,-1.,-.75,-.5,-.25,0.,.25,.5,.75)
COSTS=(0.,.5,1.,2.,4.,8.,16.)
MINS=(1.,3.,6.,12.)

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
 return {"accuracy":(q["kc"]+q["dc"])/(q["kt"]+q["dt"]),"keep_recall":q["kc"]/q["kt"],
         "delete_recall":q["dc"]/q["dt"],"cuts":int(q["cuts"])}
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--local",type=Path,required=True);ap.add_argument("--interval",type=Path,required=True)
 ap.add_argument("--labels",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);args=ap.parse_args()
 A=json.loads((args.local/"index.json").read_text(encoding="utf-8"));B=json.loads((args.interval/"index.json").read_text(encoding="utf-8"))
 bm={r["source"]:r for r in B["rows"]};_,raw=load_raw_intervals(args.labels);truth=[x for x in canonicalize(raw) if x.primary_eligible]
 by=defaultdict(list)
 for x in truth:by[x.source].append(x)
 folds=sorted({int(r["fold"]) for r in A["rows"]})
 params=list(itertools.product(ALPHAS,BETAS,BIASES,COSTS,MINS))
 stats={par:{f:zero() for f in folds} for par in params};t0=time.time()
 for n,r in enumerate(A["rows"],1):
  src=r["source"];f=int(r["fold"]);z1=np.load(args.local/r["file"]);z2=np.load(args.interval/bm[src]["file"])
  c=z1["centers"].astype(float);p1=z1["p_keep"].astype(float);p2=z2["p_keep"].astype(float);dur=float(z1["duration"])
  if len(p1)!=len(p2) or not np.allclose(c,z2["centers"],atol=1e-6):raise RuntimeError("timeline mismatch "+src)
  stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;base=max(0.,float(c[0]-stride/2))
  l1=logit(p1);l2=logit(p2);ctx=mov(l1,max(1,round(60/stride)));contrast=l1-ctx
  for par in params:
   alpha,beta,bias,cost,mink=par;u=alpha*l1+(1-alpha)*l2+beta*contrast+bias
   seg=select_segments(u,frame_s=stride,segment_cost=cost,min_keep_s=mink)
   spans=[[max(0.,base+a),min(dur,base+b)] for a,b in seg if b>a]
   q=stats[par][f];q["cuts"]+=len(spans)
   for iv in by[src]:
    kept=ov(iv.start,iv.end,spans)
    if iv.label=="KEEP":q["kt"]+=iv.duration;q["kc"]+=kept
    else:q["dt"]+=iv.duration;q["dc"]+=iv.duration-kept
  if n%20==0 or n==len(A["rows"]):print(n,"/",len(A["rows"]),"elapsed",round(time.time()-t0,2),flush=True)
 screen=[]
 for par,pf in stats.items():
  q=zero()
  for f in folds:q=add(q,pf[f])
  m=summ(q)
  if m["keep_recall"]>=.90 and m["delete_recall"]>=.80:screen.append({"params":par,**m})
 screen.sort(key=lambda x:(x["accuracy"],x["delete_recall"],-x["cuts"]),reverse=True)
 total=zero();choices=[]
 for hold in folds:
  train=[f for f in folds if f!=hold];pool=[]
  for par,pf in stats.items():
   q=zero()
   for f in train:q=add(q,pf[f])
   m=summ(q)
   if m["keep_recall"]>=.90 and m["delete_recall"]>=.80:pool.append((m["accuracy"],m["delete_recall"],par,m))
  if not pool:
   for par,pf in stats.items():
    q=zero()
    for f in train:q=add(q,pf[f])
    m=summ(q)
    if m["keep_recall"]>=.90:pool.append((m["accuracy"],m["delete_recall"],par,m))
  best=max(pool,key=lambda x:(x[0],x[1]));par=best[2];total=add(total,stats[par][hold])
  choices.append({"fold":hold,"params":par,"train":best[3],"heldout":summ(stats[par][hold])})
 nested=summ(total)
 out={"schema":"asmr_nextgen_p2_dualhead_dp_oof_v1","screen_top":screen[:50],"nested":nested,"nested_choices":choices,"elapsed_s":time.time()-t0}
 args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
 print("NESTED",json.dumps(nested,indent=2));print("SCREEN",json.dumps(screen[:12],indent=2))
if __name__=="__main__":main()
