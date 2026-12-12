from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np

def logit(p):
    p=np.clip(np.asarray(p,float),1e-6,1-1e-6)
    return np.log(p/(1-p))

def percentile(sorted_vals,x):
    return np.searchsorted(sorted_vals,x,side="right")/max(len(sorted_vals),1)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--windows",type=Path,required=True)
    ap.add_argument("--timelines",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    w=np.load(args.windows,allow_pickle=False)
    idx=json.loads((args.timelines/"index.json").read_text(encoding="utf-8"))
    by={r["source"]:r for r in idx["rows"]}
    src=w["source"].astype(str);center=w["center"].astype(float)
    X=np.empty((len(src),6),np.float32)
    max_center_err=0.0
    cache={}
    for i,(s,c) in enumerate(zip(src,center)):
        if s not in cache:
            r=by[s];z=np.load(args.timelines/r["file"])
            cc=z["centers"].astype(float);pp=z["p_keep"].astype(float);ll=logit(pp)
            med=float(np.median(ll));mad=float(np.median(np.abs(ll-med)));scale=max(1.4826*mad,.25)
            ss=np.sort(ll)
            stride=float(np.median(np.diff(cc))) if len(cc)>1 else 1.0
            n=max(1,int(round(60.0/stride)))
            left=n//2;right=n-1-left
            xp=np.pad(ll,(left,right),mode="edge");cs=np.r_[0.0,np.cumsum(xp)]
            ctx=(cs[n:]-cs[:-n])/n
            cache[s]=(cc,ll,med,scale,ss,ctx)
        cc,ll,med,scale,ss,ctx=cache[s]
        j=int(np.argmin(np.abs(cc-c)));err=abs(float(cc[j]-c));max_center_err=max(max_center_err,err)
        raw=float(ll[j]);rel=(raw-med)/scale;pct=percentile(ss,raw);contrast=raw-float(ctx[j])
        X[i]=[raw,rel,pct,contrast,med,scale]
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out,X=X,
        y=w["y"],weight=w["weight"],source=src,group=w["group"],center=center,fold=w["fold"])
    meta={"schema":"asmr_nextgen_relative_calibration_dataset_v1","rows":len(src),"dim":6,
          "sources":len(cache),"max_center_error_s":max_center_err,
          "features":["raw_logit","track_robust_z","track_percentile","contrast_60s","track_median","track_mad_scale"]}
    args.out.with_suffix(".json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(meta,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
