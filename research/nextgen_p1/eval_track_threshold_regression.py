from __future__ import annotations
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error

def met(y,p,w,t):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.asarray(w,float);q=p>=t
    k=y==1;d=~k;ks=w[k].sum();ds=w[d].sum()
    return {
      "accuracy":float((w[k&q].sum()+w[d&~q].sum())/(ks+ds)),
      "keep_recall":float(w[k&q].sum()/ks) if ks else None,
      "delete_recall":float(w[d&~q].sum()/ds) if ds else None,
    }

def choose_target(y,p,w):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.asarray(w,float)
    k=y==1;d=~k
    if not k.any() or not d.any():
        return None
    vals=np.unique(np.concatenate(([0.0],p,[1.0])))
    strict=[];relaxed=[]
    for t in vals:
        m=met(y,p,w,float(t))
        rec=(m["accuracy"],m["delete_recall"],float(t),m)
        if m["keep_recall"]>=.90:
            relaxed.append(rec)
            if m["delete_recall"]>=.80:strict.append(rec)
    pool=strict or relaxed
    if not pool:return None
    z=max(pool,key=lambda q:(q[0],q[1]))
    return z[2],z[3],bool(strict)

def feats(p):
    p=np.asarray(p,float)
    qs=np.quantile(p,[.01,.05,.10,.20,.25,.35,.5,.65,.75,.80,.90,.95,.99])
    return np.asarray([
      *qs,float(p.mean()),float(p.std()),
      float((p>.1).mean()),float((p>.2).mean()),float((p>.3).mean()),
      float((p>.4).mean()),float((p>.5).mean()),float((p>.6).mean()),
      float((p>.7).mean()),float((p>.8).mean()),float((p>.9).mean()),
      float(len(p))
    ],float)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--windows",type=Path,required=True)
    ap.add_argument("--timelines",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    w=np.load(args.windows,allow_pickle=False)
    idx=json.loads((args.timelines/"index.json").read_text(encoding="utf-8"))
    bysrc={r["source"]:r for r in idx["rows"]}
    src=w["source"].astype(str);group=w["group"].astype(str);fold=w["fold"].astype(int)
    y=w["y"].astype(int);ww=w["weight"].astype(float)

    labeled={}
    for s in sorted(set(src.tolist())):
        ix=src==s
        r=bysrc[s];z=np.load(args.timelines/r["file"])
        pfull=z["p_keep"].astype(float)
        centers=z["centers"].astype(float)
        # supervised centers are exact entries in full-track timeline
        pos={round(float(c),6):i for i,c in enumerate(centers)}
        pl=np.asarray([pfull[pos[round(float(c),6)]] for c in w["center"][ix]],float)
        target=choose_target(y[ix],pl,ww[ix])
        labeled[s]={
          "group":str(group[ix][0]),"fold":int(fold[ix][0]),
          "X":feats(pfull),"target":target,
          "y":y[ix],"p":pl,"w":ww[ix]
        }

    usable=[s for s,v in labeled.items() if v["target"] is not None]
    models={
      "ridge":lambda:make_pipeline(StandardScaler(),Ridge(alpha=10.0)),
      "extra":lambda:ExtraTreesRegressor(n_estimators=300,min_samples_leaf=2,max_features=.8,random_state=0),
      "rf":lambda:RandomForestRegressor(n_estimators=300,min_samples_leaf=2,max_features=.8,random_state=0,n_jobs=-1),
    }
    out={}
    folds=sorted(set(v["fold"] for v in labeled.values()))
    for name,ctor in models.items():
        pred_threshold={}
        fold_rows=[]
        for f in folds:
            train=[s for s in usable if labeled[s]["fold"]!=f]
            test=[s for s in labeled if labeled[s]["fold"]==f]
            X=np.stack([labeled[s]["X"] for s in train])
            t=np.asarray([labeled[s]["target"][0] for s in train],float)
            model=ctor();model.fit(X,t)
            for s in test:
                th=float(np.clip(model.predict(labeled[s]["X"][None])[0],0.02,.98))
                pred_threshold[s]=th
            known=[s for s in test if labeled[s]["target"] is not None]
            mae=float(mean_absolute_error(
                [labeled[s]["target"][0] for s in known],
                [pred_threshold[s] for s in known])) if known else None
            fold_rows.append({"fold":f,"train_tracks":len(train),"test_tracks":len(test),"target_mae":mae})

        # aggregate supervised decisions across tracks with predicted threshold
        kt=dt=kc=dc=0.0;track_rows=[]
        for s,v in labeled.items():
            th=pred_threshold[s];m=met(v["y"],v["p"],v["w"],th)
            k=v["y"]==1;d=~k
            ks=float(v["w"][k].sum());ds=float(v["w"][d].sum())
            kt+=ks;dt+=ds
            kc+=float(v["w"][k & (v["p"]>=th)].sum())
            dc+=float(v["w"][d & (v["p"]<th)].sum())
            track_rows.append({"source":s,"group":v["group"],"fold":v["fold"],"threshold":th,
                               "target_threshold":None if v["target"] is None else v["target"][0],
                               "metrics":m})
        summary={"accuracy":(kc+dc)/(kt+dt),"keep_recall":kc/kt,"delete_recall":dc/dt}
        out[name]={"summary":summary,"folds":fold_rows,"tracks":track_rows}

    dest={"schema":"asmr_nextgen_track_threshold_regression_v1","models":out,
          "usable_target_tracks":len(usable),"total_tracks":len(labeled)}
    args.out.write_text(json.dumps(dest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v["summary"] for k,v in out.items()},indent=2))
    print("usable",len(usable),"total",len(labeled))
if __name__=="__main__":main()
