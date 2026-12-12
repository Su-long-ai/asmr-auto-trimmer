from __future__ import annotations
import argparse,json,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[2]
P0=REPO/"research"/"nextgen_p0"
LEGACY=Path(r"D:\cpod\speech_vad_eval")
for x in (P0,LEGACY):
    if str(x) not in sys.path:sys.path.insert(0,str(x))
from benchmark import load_raw_intervals,canonicalize
import asmr_v2_shadow as core

def rolling_unit(F,centers,span_s):
    F=np.asarray(F,np.float32);c=np.asarray(centers,float);n=len(F)
    if n==0:return F.copy()
    stride=float(np.median(np.diff(c))) if n>1 else 1.0
    half=max(0,int(round((span_s/stride-1)/2)))
    cs=np.vstack([np.zeros((1,F.shape[1]),np.float32),np.cumsum(F,axis=0,dtype=np.float32)])
    ii=np.arange(n);a=np.maximum(0,ii-half);b=np.minimum(n,ii+half+1)
    out=(cs[b]-cs[a])/(b-a)[:,None]
    out/=np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-9)
    return out.astype(np.float32)

def overlap(a,b,ivs,label):
    s=0.0
    for x in ivs:
        if x.label!=label:continue
        lo=max(a,x.start);hi=min(b,x.end)
        if hi>lo:s+=hi-lo
    return min(s,max(0.0,b-a))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--labels",type=Path,required=True)
    ap.add_argument("--folds",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--coverage",type=float,default=.80)
    args=ap.parse_args()

    _,raw=load_raw_intervals(args.labels)
    truth=[x for x in canonicalize(raw) if x.primary_eligible]
    by=defaultdict(list)
    for x in truth:by[x.source].append(x)
    gf=json.loads(args.folds.read_text(encoding="utf-8"))["group_to_fold"]

    X2=[];X6=[];X12=[];Y=[];W=[];SRC=[];GROUP=[];CENTER=[];FOLD=[]
    t0=time.time();srcs=sorted(by)
    for si,src in enumerate(srcs,1):
        ivs=by[src];group=ivs[0].group
        F,c,dur,info=core.extract_decision_features(Path(src))
        F=np.asarray(F,np.float32);c=np.asarray(c,float)
        A6=rolling_unit(F,c,6.0);A12=rolling_unit(F,c,12.0)
        support=float(core.POOL_S);half=support/2
        used=0
        for i,cc in enumerate(c):
            a=max(0.0,float(cc-half));b=min(float(dur),float(cc+half))
            den=max(b-a,1e-9)
            kr=overlap(a,b,ivs,"KEEP")/den
            dr=overlap(a,b,ivs,"DELETE")/den
            if kr>=args.coverage and dr<1-args.coverage:
                y=1;conf=kr
            elif dr>=args.coverage and kr<1-args.coverage:
                y=0;conf=dr
            else:
                continue
            X2.append(F[i].astype(np.float16));X6.append(A6[i].astype(np.float16));X12.append(A12[i].astype(np.float16))
            Y.append(y);W.append(float(den*conf));SRC.append(src);GROUP.append(group);CENTER.append(float(cc));FOLD.append(int(gf[group]))
            used+=1
        if si%10==0 or si==len(srcs):
            print(f"{si}/{len(srcs)} sources windows={len(Y)} last_used={used} elapsed={time.time()-t0:.1f}s",flush=True)

    Y=np.asarray(Y,np.int8);W=np.asarray(W,np.float32)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez(args.out,
      X2=np.stack(X2),X6=np.stack(X6),X12=np.stack(X12),y=Y,weight=W,
      source=np.asarray(SRC),group=np.asarray(GROUP),center=np.asarray(CENTER,np.float64),fold=np.asarray(FOLD,np.int8))
    meta={"schema":"asmr_nextgen_p1_window_dataset_v1","rows":len(Y),"keep":int(Y.sum()),"delete":int((1-Y).sum()),
          "groups":len(set(GROUP)),"sources":len(set(SRC)),"dim":int(X2[0].shape[0]),"coverage":args.coverage,
          "weight_keep":float(W[Y==1].sum()),"weight_delete":float(W[Y==0].sum()),"elapsed_s":time.time()-t0}
    args.out.with_suffix(".json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(meta,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
