from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO=Path(__file__).resolve().parents[2]
P0=REPO/"research"/"nextgen_p0"
if str(P0) not in sys.path:
    sys.path.insert(0,str(P0))
from benchmark import load_raw_intervals,canonicalize,make_group_folds

LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path:
    sys.path.insert(0,str(LEGACY))
import train_stereo_temporal_acoustic_head_v1 as ta


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--labels",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--folds",type=int,default=5)
    args=ap.parse_args()

    doc,raw=load_raw_intervals(args.labels)
    truth=[x for x in canonicalize(raw) if x.primary_eligible]
    folds=make_group_folds(truth,args.folds)
    rows_by_id={str(r.get("id")):r for r in doc.get("rows",[])}

    old={}
    old_names=None
    if ta.CACHE.exists():
        z=np.load(ta.CACHE,allow_pickle=False)
        old_names=list(z["feature_names"].astype(str))
        for rid,x in zip(z["ids"].astype(str),z["X"].astype(np.float32)):
            old[rid]=x

    names=old_names
    X=[]
    reused=0
    extracted=0
    t0=time.time()
    for i,iv in enumerate(truth,1):
        r=rows_by_id.get(iv.label_id)
        can_reuse=False
        if r is not None and iv.label_id in old and r.get("kind") in ("KEEP","DELETE"):
            a=float(r.get("start_s",0));b=float(r.get("end_s",0))
            can_reuse=abs(a-iv.start)<1e-6 and abs(b-iv.end)<1e-6
        if can_reuse:
            feat=old[iv.label_id].astype(np.float32)
            reused+=1
        else:
            d=ta.descriptor(Path(iv.source),iv.start,iv.end)
            if names is None:
                names=sorted(d)
            feat=np.asarray([d[k] for k in names],np.float32)
            extracted+=1
        X.append(feat)
        if i%50==0 or i==len(truth):
            print(f"{i}/{len(truth)} reused={reused} extracted={extracted} elapsed={time.time()-t0:.1f}s",flush=True)

    X=np.stack(X).astype(np.float32)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(
        args.out,
        X=X,
        feature_names=np.asarray(names),
        source=np.asarray([x.source for x in truth]),
        group=np.asarray([x.group for x in truth]),
        start=np.asarray([x.start for x in truth],np.float64),
        end=np.asarray([x.end for x in truth],np.float64),
        duration=np.asarray([x.duration for x in truth],np.float64),
        y=np.asarray([1 if x.label=="KEEP" else 0 for x in truth],np.int8),
        label_id=np.asarray([x.label_id for x in truth]),
        fold=np.asarray([folds[x.group] for x in truth],np.int8),
    )
    meta={
        "schema":"asmr_nextgen_p1_acoustic_interval_dataset_v1",
        "rows":len(truth),"dim":int(X.shape[1]),"reused_old":reused,
        "extracted":extracted,"elapsed_s":time.time()-t0,
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(meta,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
