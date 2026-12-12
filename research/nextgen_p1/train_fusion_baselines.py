from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from catboost import CatBoostClassifier


def _metrics(y,p,w,t):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.asarray(w,float)
    pred=p>=t; keep=y==1; delete=~keep
    ks=float(w[keep].sum()); ds=float(w[delete].sum())
    kc=float(w[keep & pred].sum()); dc=float(w[delete & ~pred].sum())
    return {
        "duration_weighted_accuracy":(kc+dc)/(ks+ds),
        "keep_recall":kc/ks,
        "delete_recall":dc/ds,
        "weighted_auc":float(roc_auc_score(y,p,sample_weight=w)),
        "threshold":float(t),
    }


def _best_threshold(y,p,w):
    best=None
    for t in np.unique(np.concatenate(([0.0],p,[1.0]))):
        m=_metrics(y,p,w,float(t))
        key=(m["duration_weighted_accuracy"],min(m["keep_recall"],m["delete_recall"]))
        if best is None or key>best[0]:
            best=(key,float(t))
    return best[1]


def _assert_aligned(a,b):
    for k in ("source","group","start","end","y","fold"):
        x=a[k];y=b[k]
        if x.dtype.kind in "f":
            ok=np.allclose(x,y,atol=1e-7,rtol=0)
        else:
            ok=np.array_equal(x,y)
        if not ok:
            raise RuntimeError(f"dataset alignment mismatch: {k}")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--m2d",type=Path,required=True)
    ap.add_argument("--acoustic",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--pca",type=int,default=64)
    args=ap.parse_args()

    m=np.load(args.m2d)
    a=np.load(args.acoustic)
    _assert_aligned(m,a)
    M=m["X"].astype(np.float32)
    A=a["X"].astype(np.float32)
    y=m["y"].astype(np.int8)
    w=m["duration"].astype(float)
    folds=m["fold"].astype(np.int8)
    groups=m["group"].astype(str)
    sources=m["source"].astype(str)
    starts=m["start"].astype(float); ends=m["end"].astype(float)
    label_ids=m["label_id"].astype(str)

    model_names=["acoustic_logistic","fusion_logistic","fusion_catboost"]
    oof={k:np.full(len(y),np.nan) for k in model_names}
    thresholds={k:[] for k in model_names}
    fold_reports=[]

    for fold in sorted(set(folds.tolist())):
        tr=folds!=fold; te=~tr
        ncomp=min(args.pca,int(tr.sum())-1,M.shape[1])
        pca=PCA(n_components=ncomp,svd_solver="randomized",random_state=0)
        mp_tr=pca.fit_transform(M[tr]); mp_te=pca.transform(M[te])
        ms=StandardScaler().fit(mp_tr)
        mp_tr=ms.transform(mp_tr);mp_te=ms.transform(mp_te)
        asc=StandardScaler().fit(A[tr])
        ac_tr=asc.transform(A[tr]);ac_te=asc.transform(A[te])
        fu_tr=np.concatenate([mp_tr,ac_tr],axis=1)
        fu_te=np.concatenate([mp_te,ac_te],axis=1)

        lr_a=LogisticRegression(C=.1,max_iter=5000,random_state=0)
        lr_a.fit(ac_tr,y[tr],sample_weight=w[tr])
        pa_tr=lr_a.predict_proba(ac_tr)[:,1]
        pa_te=lr_a.predict_proba(ac_te)[:,1]
        ta=_best_threshold(y[tr],pa_tr,w[tr])
        oof["acoustic_logistic"][te]=pa_te
        thresholds["acoustic_logistic"].append(ta)

        lr=LogisticRegression(C=.3,max_iter=5000,random_state=0)
        lr.fit(fu_tr,y[tr],sample_weight=w[tr])
        pl_tr=lr.predict_proba(fu_tr)[:,1]
        pl_te=lr.predict_proba(fu_te)[:,1]
        tl=_best_threshold(y[tr],pl_tr,w[tr])
        oof["fusion_logistic"][te]=pl_te
        thresholds["fusion_logistic"].append(tl)

        cb=CatBoostClassifier(
            iterations=450,depth=5,learning_rate=.03,l2_leaf_reg=8.0,
            loss_function="Logloss",random_seed=0,verbose=False,
            allow_writing_files=False,thread_count=-1,
        )
        cb.fit(fu_tr,y[tr],sample_weight=w[tr])
        pc_tr=cb.predict_proba(fu_tr)[:,1]
        pc_te=cb.predict_proba(fu_te)[:,1]
        tc=_best_threshold(y[tr],pc_tr,w[tr])
        oof["fusion_catboost"][te]=pc_te
        thresholds["fusion_catboost"].append(tc)

        fr={"fold":int(fold),"test_groups":sorted(set(groups[te].tolist()))}
        for name,t in (("acoustic_logistic",ta),("fusion_logistic",tl),("fusion_catboost",tc)):
            fr[name]=_metrics(y[te],oof[name][te],w[te],t)
        fold_reports.append(fr)
        print(json.dumps(fr,ensure_ascii=False),flush=True)

    report={
        "schema":"asmr_nextgen_p1_fusion_oof_v1",
        "rows":len(y),"groups":len(set(groups.tolist())),
        "dims":{"m2d":int(M.shape[1]),"acoustic":int(A.shape[1]),"m2d_pca":args.pca},
        "models":{},"folds":fold_reports,
    }
    for name in model_names:
        pred=np.zeros(len(y),bool)
        for fold,t in zip(sorted(set(folds.tolist())),thresholds[name]):
            pred[folds==fold]=oof[name][folds==fold]>=t
        keep=y==1;delete=~keep
        ks=float(w[keep].sum());ds=float(w[delete].sum())
        kc=float(w[keep & pred].sum());dc=float(w[delete & ~pred].sum())
        report["models"][name]={
            "duration_weighted_accuracy":(kc+dc)/(ks+ds),
            "keep_recall":kc/ks,
            "delete_recall":dc/ds,
            "weighted_auc":float(roc_auc_score(y,oof[name],sample_weight=w)),
            "fold_train_thresholds":[float(x) for x in thresholds[name]],
        }

    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    with args.out.with_suffix(".csv").open("w",newline="",encoding="utf-8-sig") as f:
        fields=["source","group","start","end","label_id","y","duration","fold"]+[f"p_{x}" for x in model_names]
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader()
        for i in range(len(y)):
            row={"source":sources[i],"group":groups[i],"start":starts[i],"end":ends[i],
                 "label_id":label_ids[i],"y":int(y[i]),"duration":float(w[i]),"fold":int(folds[i])}
            for name in model_names: row[f"p_{name}"]=float(oof[name][i])
            wr.writerow(row)
    print(json.dumps(report["models"],ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
