from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

try:
    from catboost import CatBoostClassifier
except Exception:
    CatBoostClassifier = None


def sigmoid(x):
    x=np.clip(np.asarray(x,float),-40,40)
    return 1.0/(1.0+np.exp(-x))


def metrics(y,p,w,threshold=.5):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.asarray(w,float)
    pred=p>=threshold
    keep=y==1;delete=~keep
    keep_s=float(w[keep].sum());delete_s=float(w[delete].sum())
    kc=float(w[keep & pred].sum());dc=float(w[delete & ~pred].sum())
    total=keep_s+delete_s
    try:
        auc=float(roc_auc_score(y,p,sample_weight=w))
    except Exception:
        auc=None
    return {
        "duration_weighted_accuracy":(kc+dc)/total if total else None,
        "keep_recall":kc/keep_s if keep_s else None,
        "delete_recall":dc/delete_s if delete_s else None,
        "weighted_auc":auc,
        "keep_s":keep_s,"delete_s":delete_s,"supervised_s":total,
        "threshold":float(threshold),
    }


def best_train_threshold(y,p,w):
    candidates=np.unique(np.concatenate(([0.0],p,[1.0])))
    best=(None,-1.0,-1.0)
    for t in candidates:
        m=metrics(y,p,w,float(t))
        # accuracy first, then min class recall to avoid degenerate ties.
        score=(m["duration_weighted_accuracy"],min(m["keep_recall"],m["delete_recall"]))
        if score>(best[1],best[2]):
            best=(float(t),score[0],score[1])
    return best[0]


def make_pairwise(Z,y,w,groups,max_pairs=12000):
    rng=np.random.default_rng(0)
    rows=[];weights=[]
    for g in sorted(set(groups)):
        idx=np.flatnonzero(groups==g)
        kp=idx[y[idx]==1];dp=idx[y[idx]==0]
        if not len(kp) or not len(dp):
            continue
        pairs=[(int(i),int(j)) for i in kp for j in dp]
        if len(pairs)>max_pairs:
            sel=rng.choice(len(pairs),size=max_pairs,replace=False)
            pairs=[pairs[int(k)] for k in sel]
        for i,j in pairs:
            d=Z[i]-Z[j]
            ww=math.sqrt(max(w[i],1e-6)*max(w[j],1e-6))
            rows.append(d);weights.append(ww)
            rows.append(-d);weights.append(ww)
    if not rows:
        raise RuntimeError("no within-group KEEP/DELETE pairs")
    X=np.stack(rows).astype(np.float32)
    yy=np.tile([1,0],len(rows)//2).astype(np.int8)
    return X,yy,np.asarray(weights,float)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--pca",type=int,default=64)
    args=ap.parse_args()

    z=np.load(args.data)
    X=z["X"].astype(np.float32)
    y=z["y"].astype(np.int8)
    w=z["duration"].astype(np.float64)
    folds=z["fold"].astype(np.int8)
    groups=z["group"].astype(str)
    sources=z["source"].astype(str)
    starts=z["start"].astype(float);ends=z["end"].astype(float)
    label_ids=z["label_id"].astype(str)
    n=len(y)

    models=["logistic","catboost_pca","pairwise"]
    oof={m:np.full(n,np.nan,float) for m in models}
    thresholds={m:[] for m in models}
    fold_reports=[]

    for fold in sorted(set(folds.tolist())):
        tr=folds!=fold;te=~tr
        ncomp=min(args.pca,int(tr.sum())-1,X.shape[1])
        pca=PCA(n_components=ncomp,svd_solver="randomized",random_state=0)
        Ztr=pca.fit_transform(X[tr])
        Zte=pca.transform(X[te])

        # Linear M2D baseline.
        lr=LogisticRegression(C=1.0,max_iter=5000,random_state=0)
        lr.fit(Ztr,y[tr],sample_weight=w[tr])
        ptr=lr.predict_proba(Ztr)[:,1]
        pte=lr.predict_proba(Zte)[:,1]
        th=best_train_threshold(y[tr],ptr,w[tr])
        oof["logistic"][te]=pte
        thresholds["logistic"].append(th)

        # Preferred small-sample nonlinear baseline.
        if CatBoostClassifier is not None:
            cb=CatBoostClassifier(
                iterations=350,depth=5,learning_rate=.035,
                loss_function="Logloss",eval_metric="Logloss",
                l2_leaf_reg=6.0,random_seed=0,verbose=False,
                allow_writing_files=False,thread_count=-1,
            )
            cb.fit(Ztr,y[tr],sample_weight=w[tr])
            cbtr=cb.predict_proba(Ztr)[:,1]
            cbte=cb.predict_proba(Zte)[:,1]
            cth=best_train_threshold(y[tr],cbtr,w[tr])
            oof["catboost_pca"][te]=cbte
            thresholds["catboost_pca"].append(cth)
        else:
            cth=None

        # Pairwise ranking, using only comparisons inside training albums.
        Pg,py,pw=make_pairwise(Ztr,y[tr],w[tr],groups[tr])
        rank=LogisticRegression(C=.5,max_iter=5000,fit_intercept=False,random_state=0)
        rank.fit(Pg,py,sample_weight=pw)
        str_tr=(Ztr@rank.coef_.reshape(-1))
        str_te=(Zte@rank.coef_.reshape(-1))
        # Calibrate a scalar intercept on training items only.
        cal=LogisticRegression(C=1e6,max_iter=2000)
        cal.fit(str_tr.reshape(-1,1),y[tr],sample_weight=w[tr])
        rtr=cal.predict_proba(str_tr.reshape(-1,1))[:,1]
        rte=cal.predict_proba(str_te.reshape(-1,1))[:,1]
        rth=best_train_threshold(y[tr],rtr,w[tr])
        oof["pairwise"][te]=rte
        thresholds["pairwise"].append(rth)

        fr={"fold":int(fold),"train_rows":int(tr.sum()),"test_rows":int(te.sum()),
            "test_groups":sorted(set(groups[te].tolist()))}
        for name,thx in (("logistic",th),("catboost_pca",cth),("pairwise",rth)):
            if thx is None: continue
            fr[name]=metrics(y[te],oof[name][te],w[te],thx)
        fold_reports.append(fr)
        print(json.dumps(fr,ensure_ascii=False),flush=True)

    report={
        "schema":"asmr_nextgen_p1_m2d_oof_v1",
        "rows":n,"groups":len(set(groups.tolist())),
        "pca_components":args.pca,
        "models":{},
        "folds":fold_reports,
    }
    for name in models:
        if np.isnan(oof[name]).any():
            continue
        # Each held-out fold uses a threshold chosen from that fold's training data.
        pred=np.zeros(n,bool)
        for fold,th in zip(sorted(set(folds.tolist())),thresholds[name]):
            pred[folds==fold]=oof[name][folds==fold]>=th
        keep=y==1;delete=~keep
        keep_s=float(w[keep].sum());delete_s=float(w[delete].sum())
        kc=float(w[keep & pred].sum());dc=float(w[delete & ~pred].sum())
        report["models"][name]={
            "duration_weighted_accuracy":(kc+dc)/(keep_s+delete_s),
            "keep_recall":kc/keep_s,
            "delete_recall":dc/delete_s,
            "weighted_auc":float(roc_auc_score(y,oof[name],sample_weight=w)),
            "fold_train_thresholds":[float(x) for x in thresholds[name]],
        }

    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    with args.out.with_suffix(".csv").open("w",newline="",encoding="utf-8-sig") as f:
        fields=["source","group","start","end","label_id","y","duration","fold"]+[
            f"p_{m}" for m in models if not np.isnan(oof[m]).any()
        ]
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader()
        for i in range(n):
            row={"source":sources[i],"group":groups[i],"start":starts[i],"end":ends[i],
                 "label_id":label_ids[i],"y":int(y[i]),"duration":float(w[i]),"fold":int(folds[i])}
            for m in models:
                if not np.isnan(oof[m]).any(): row[f"p_{m}"]=float(oof[m][i])
            wr.writerow(row)
    print(json.dumps(report["models"],ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
