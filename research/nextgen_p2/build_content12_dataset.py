from __future__ import annotations
import argparse,json,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[2]
P0=REPO/"research"/"nextgen_p0"
if str(P0) not in sys.path:sys.path.insert(0,str(P0))
from benchmark import load_raw_intervals,canonicalize,make_group_folds

LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path:sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core


def overlap(a,b,x,y):
    return max(0.0,min(b,y)-max(a,x))


def unit(x):
    x=np.asarray(x,np.float32)
    return x/max(float(np.linalg.norm(x)),1e-9)


def pooled(X,c,a,b):
    half=float(core.POOL_S)/2.0
    ov=np.maximum(0.0,np.minimum(c+half,b)-np.maximum(c-half,a))
    ix=np.flatnonzero(ov>0)
    if not len(ix):
        return unit(X[int(np.argmin(np.abs(c-(a+b)/2)))])
    return unit(np.average(X[ix],axis=0,weights=ov[ix]))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--labels",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--window",type=float,default=12.0)
    ap.add_argument("--folds",type=int,default=5)
    args=ap.parse_args()
    _,raw=load_raw_intervals(args.labels)
    truth=[x for x in canonicalize(raw) if x.primary_eligible]
    folds=make_group_folds(truth,args.folds)
    by=defaultdict(list)
    for iv in truth:by[iv.source].append(iv)

    Xs=[];ys=[];ws=[];srcs=[];groups=[];centers=[];purities=[]
    hit=0;t0=time.time();half=float(args.window)/2
    for si,(src,ivs) in enumerate(sorted(by.items()),1):
        X,c,d,info=core.extract_decision_features(Path(src))
        X=np.asarray(X,np.float32);c=np.asarray(c,float)
        hit+=bool(info.get("cache_hit"))
        g=ivs[0].group
        for mid in c:
            a=max(0.0,float(mid-half));b=min(float(d),float(mid+half))
            k=sum(overlap(a,b,iv.start,iv.end) for iv in ivs if iv.label=="KEEP")
            q=sum(overlap(a,b,iv.start,iv.end) for iv in ivs if iv.label=="DELETE")
            supervised=k+q
            if supervised<=1e-6 or abs(k-q)<=1e-6:continue
            Xs.append(pooled(X,c,a,b))
            ys.append(1 if k>q else 0)
            ws.append(abs(k-q))
            srcs.append(src);groups.append(g);centers.append(mid)
            purities.append(max(k,q)/supervised)
        if si%20==0 or si==len(by):
            print(f"{si}/{len(by)} rows={len(ys)}",flush=True)
    X=np.stack(Xs).astype(np.float32);groups=np.asarray(groups)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out,X=X,y=np.asarray(ys,np.int8),
        weight=np.asarray(ws,np.float32),source=np.asarray(srcs),
        group=groups,center=np.asarray(centers,float),
        purity=np.asarray(purities,np.float32),
        fold=np.asarray([folds[g] for g in groups],np.int8))
    meta={"schema":"asmr_nextgen_p2_content12_dataset_v1",
          "window_s":args.window,"rows":len(ys),"sources":len(by),
          "keep_rows":int(sum(ys)),"delete_rows":int(len(ys)-sum(ys)),
          "mean_purity":float(np.mean(purities)),
          "cache_hits":int(hit),"elapsed_s":time.time()-t0}
    args.out.with_suffix(".json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(meta,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
