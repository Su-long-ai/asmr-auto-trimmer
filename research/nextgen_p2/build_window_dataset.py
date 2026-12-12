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


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--labels",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--folds",type=int,default=5)
    args=ap.parse_args()

    _,raw=load_raw_intervals(args.labels)
    truth=[x for x in canonicalize(raw) if x.primary_eligible]
    folds=make_group_folds(truth,args.folds)
    by=defaultdict(list)
    for iv in truth:by[iv.source].append(iv)

    Xs=[];ys=[];ws=[];srcs=[];groups=[];centers=[];purities=[]
    cache_hits=0;t0=time.time()
    for si,(src,ivs) in enumerate(sorted(by.items()),1):
        X,c,d,info=core.extract_decision_features(Path(src))
        X=np.asarray(X,np.float32);c=np.asarray(c,np.float64)
        cache_hits+=bool(info.get("cache_hit"))
        group=ivs[0].group
        half=core.POOL_S/2.0
        for x,mid in zip(X,c):
            a=max(0.0,float(mid-half));b=min(float(d),float(mid+half))
            k=sum(overlap(a,b,iv.start,iv.end) for iv in ivs if iv.label=="KEEP")
            q=sum(overlap(a,b,iv.start,iv.end) for iv in ivs if iv.label=="DELETE")
            supervised=k+q
            if supervised<=1e-6 or abs(k-q)<=1e-6:
                continue
            # Majority label, but confidence weight is only the net explicitly
            # supervised mass. Unknown audio contributes zero weight.
            y=1 if k>q else 0
            weight=abs(k-q)
            purity=max(k,q)/supervised
            Xs.append(x);ys.append(y);ws.append(weight)
            srcs.append(src);groups.append(group);centers.append(mid);purities.append(purity)
        if si%20==0 or si==len(by):
            print(f"{si}/{len(by)} sources rows={len(ys)}",flush=True)

    X=np.stack(Xs).astype(np.float32)
    groups=np.asarray(groups)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(
        args.out,X=X,y=np.asarray(ys,np.int8),weight=np.asarray(ws,np.float32),
        source=np.asarray(srcs),group=groups,center=np.asarray(centers,np.float64),
        purity=np.asarray(purities,np.float32),
        fold=np.asarray([folds[g] for g in groups],np.int8),
    )
    meta={
        "schema":"asmr_nextgen_p2_local_window_dataset_v1",
        "window_s":float(core.POOL_S),"stride_s":1.0,
        "rows":len(ys),"sources":len(by),"groups":len(set(groups.tolist())),
        "keep_rows":int(sum(ys)),"delete_rows":int(len(ys)-sum(ys)),
        "weighted_keep_s":float(sum(w for w,y in zip(ws,ys) if y==1)),
        "weighted_delete_s":float(sum(w for w,y in zip(ws,ys) if y==0)),
        "mean_purity":float(np.mean(purities)),
        "source_cache_hits":int(cache_hits),
        "elapsed_s":time.time()-t0,
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(meta,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
