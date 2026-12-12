from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score

LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path:sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core

def unit(v):
    v=np.asarray(v,dtype=np.float32).reshape(-1)
    return v/max(float(np.linalg.norm(v)),1e-9)

def expand(rows):
    seg=[]
    for r in rows:
        base={"id":r["id"],"group":r.get("group",""),"source":r["source"],"round":r.get("round","")}
        if r["kind"] in ("KEEP","DELETE"):
            a,b=float(r["start_s"]),float(r["end_s"])
            if b>a:seg.append({**base,"label":1 if r["kind"]=="KEEP" else 0,"start":a,"end":b})
        elif r["kind"]=="PARTIAL_KEEP":
            for a,b in r.get("resolved_original_keep",[]):
                a,b=float(a),float(b)
                if b>a:seg.append({**base,"label":1,"start":a,"end":b})
            for a,b in r.get("resolved_original_delete",[]):
                a,b=float(a),float(b)
                if b-a>=.2:seg.append({**base,"label":0,"start":a,"end":b})
    return seg

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--truth",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--head-npz",type=Path,required=True)
    ap.add_argument("--head-json",type=Path,required=True)
    args=ap.parse_args();t0=time.time()

    truth=json.loads(args.truth.read_text(encoding="utf-8-sig"))
    seg=expand(truth["rows"])
    cache={}
    def feat(r):
        src=r["source"]
        if src not in cache:
            X,c,d,t=core.extract_decision_features(Path(src))
            cache[src]=(np.asarray(X,np.float32),np.asarray(c,float),t)
        X,c,_=cache[src]
        a=float(r["start"]);b=float(r["end"]);half=float(core.POOL_S)/2
        ov=np.maximum(0,np.minimum(c+half,b)-np.maximum(c-half,a))
        if ov.max()<=0:
            return X[int(np.argmin(np.abs(c-(a+b)/2)))].copy()
        ix=np.flatnonzero(ov>0)
        return unit(np.average(X[ix],axis=0,weights=ov[ix]))

    X=np.stack([feat(r) for r in seg]).astype(np.float32)
    y=np.asarray([r["label"] for r in seg],int)
    g=np.asarray([r["group"] for r in seg])
    dur=np.asarray([r["end"]-r["start"] for r in seg],float)
    oof=np.full(len(y),np.nan,float);folds=[]
    for hold in sorted(set(g.tolist())):
        te=g==hold;tr=~te
        m=make_pipeline(
            StandardScaler(),
            LogisticRegression(C=.05,class_weight="balanced",max_iter=5000,random_state=0)
        )
        m.fit(X[tr],y[tr]);p=m.predict_proba(X[te])[:,1];oof[te]=p
        yt=y[te]
        row={"group":hold,"n":int(te.sum()),"keep":int(yt.sum()),"delete":int((1-yt).sum())}
        if len(set(yt.tolist()))==2:
            row["auc"]=float(roc_auc_score(yt,p))
        folds.append(row)

    valid=np.isfinite(oof);z=oof>=.5
    yy=y[valid];ww=dur[valid];zz=z[valid]
    k=yy==1;d=~k
    kt=float(ww[k].sum());dt=float(ww[d].sum())
    kc=float(ww[k&zz].sum());dc=float(ww[d&~zz].sum())
    weighted={
      "accuracy":(kc+dc)/(kt+dt),
      "keep_recall":kc/kt,
      "delete_recall":dc/dt,
      "keep_s":kt,"delete_s":dt,
      "correct_keep_s":kc,"correct_delete_s":dc,
    }
    row_metrics={
      "n":int(valid.sum()),"keep":int(yy.sum()),"delete":int((1-yy).sum()),
      "auc":float(roc_auc_score(yy,oof[valid])),
      "average_precision":float(average_precision_score(yy,oof[valid])),
      "balanced_accuracy":float(balanced_accuracy_score(yy,zz)),
    }

    full=make_pipeline(
        StandardScaler(),
        LogisticRegression(C=.05,class_weight="balanced",max_iter=5000,random_state=0)
    )
    full.fit(X,y)
    sc=full.named_steps["standardscaler"];lr=full.named_steps["logisticregression"]
    args.head_npz.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(
      args.head_npz,
      scaler_mean=np.asarray(sc.mean_,np.float64),
      scaler_scale=np.asarray(sc.scale_,np.float64),
      coef=np.asarray(lr.coef_[0],np.float64),
      intercept=np.asarray(lr.intercept_[0],np.float64),
    )
    truth_sha=hashlib.sha256(args.truth.read_bytes()).hexdigest()
    meta={
      "schema":"asmr_nextgen_v7_runtime_head_v1",
      "authority":"FROZEN_RESEARCH_HEAD_NO_PRODUCTION_CHANGE",
      "recipe":"M2D interval overlap-weighted unit embedding -> StandardScaler -> balanced LogisticRegression(C=0.05)",
      "truth_sha256":truth_sha,
      "truth_rows":len(truth["rows"]),
      "segments":len(seg),
      "groups":sorted(set(g.tolist())),
      "feature_dim":int(X.shape[1]),
      "pool_s":float(core.POOL_S),
      "stride_s":float(core.STRIDE_S),
      "oof_weighted_seconds":weighted,
      "oof_row_metrics":row_metrics,
      "npz":args.head_npz.name,
    }
    args.head_json.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")

    out={
      "schema":"asmr_nextgen_v7_current_group_loo_v1",
      "authority":"STRICT_LEAVE_ONE_ALBUM_GROUP_OUT",
      "truth_stats":truth.get("stats"),
      "truth_sha256":truth_sha,
      "segments":len(seg),"groups":len(set(g.tolist())),
      "weighted_seconds":weighted,"row_metrics":row_metrics,
      "folds":folds,
      "feature_cache":{"sources":len(cache),"hits":sum(bool(t.get("cache_hit")) for _,_,t in cache.values())},
      "oof_predictions":[
        {**r,"p_v7":float(oof[i]),"duration":float(dur[i])}
        for i,r in enumerate(seg)
      ],
      "elapsed_s":time.time()-t0,
      "runtime_head":{"npz":str(args.head_npz),"json":str(args.head_json)},
    }
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print("WEIGHTED",json.dumps(weighted,ensure_ascii=False))
    print("ROWS",json.dumps(row_metrics,ensure_ascii=False))
    print("CACHE",out["feature_cache"],"elapsed",out["elapsed_s"])
    print("HEAD",args.head_npz,args.head_json)

if __name__=="__main__":main()
