from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

REPO=Path(__file__).resolve().parents[2]
P0=REPO/"research"/"nextgen_p0"
P2=REPO/"research"/"nextgen_p2"
for q in (P0,P2):
    if str(q) not in sys.path: sys.path.insert(0,str(q))
from benchmark import load_raw_intervals,canonicalize,evaluate
from selector import SelectorConfig,select_keep

LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path: sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core


def sigmoid(x):
    x=np.clip(np.asarray(x,dtype=np.float64),-40,40)
    return 1.0/(1.0+np.exp(-x))


def objective(m):
    acc=float(m["duration_weighted_accuracy"] or 0)
    kr=float(m["keep_recall"] or 0)
    dr=float(m["delete_recall"] or 0)
    short=max(0.0,.90-kr)/.90 + max(0.0,.80-dr)/.80
    return (-short,acc,min(kr,dr),kr)


def source_scores(source,pca,model,raw_cache):
    if source not in raw_cache:
        X,c,d,info=core.extract_decision_features(Path(source))
        raw_cache[source]=(np.asarray(X,np.float32),np.asarray(c,np.float64),float(d))
    X,c,d=raw_cache[source]
    p=model.predict_proba(pca.transform(X))[:,1]
    logit=np.log(np.clip(p,1e-5,1-1e-5)/np.clip(1-p,1e-5,1-1e-5))
    med=float(np.median(logit))
    q25,q75=np.quantile(logit,[.25,.75])
    scale=max(float(q75-q25),.5)
    rel=(logit-med)/scale
    return logit,rel,c,d


def make_pred(sources,scores,cfg,alpha):
    out={}
    for src in sorted(sources):
        absolute,relative,c,d=scores[src]
        utility=absolute+float(alpha)*relative
        p=sigmoid(utility)
        keep,_,_=select_keep(p,c,d,cfg,apply_multiscale=True)
        out[src]={"keep":keep,"duration":float(d)}
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--labels",type=Path,required=True)
    ap.add_argument("--windows",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--pca",type=int,default=64)
    args=ap.parse_args()

    _,raw=load_raw_intervals(args.labels)
    truth=[x for x in canonicalize(raw) if x.primary_eligible]
    z=np.load(args.windows)
    X=z["X"].astype(np.float32)
    y=z["y"].astype(np.int8)
    sw=z["weight"].astype(float)
    folds=z["fold"].astype(np.int8)
    wg=z["group"].astype(str)

    configs=[
        SelectorConfig(cost,bias,4.0,1.0,bridge)
        for cost in (.5,1.0,2.0)
        for bias in (-.3,0.0,.3,.6)
        for bridge in (1.0,2.5)
    ]
    alphas=(0.0,.25,.5,.75,1.0,1.5)

    raw_cache={}
    all_pred={}
    reports=[]
    t0=time.time()
    all_groups=sorted({iv.group for iv in truth})

    for fold in sorted(set(folds.tolist())):
        tr=folds!=fold
        train_groups=set(wg[tr].tolist())
        test_groups={g for g in all_groups if g not in train_groups}
        train_truth=[iv for iv in truth if iv.group in train_groups]
        test_truth=[iv for iv in truth if iv.group in test_groups]
        train_sources={iv.source for iv in train_truth}
        test_sources={iv.source for iv in test_truth}

        ncomp=min(args.pca,int(tr.sum())-1,X.shape[1])
        pca=PCA(n_components=ncomp,svd_solver="randomized",random_state=0)
        Z=pca.fit_transform(X[tr])
        model=LogisticRegression(C=.1,max_iter=5000,random_state=0)
        model.fit(Z,y[tr],sample_weight=sw[tr])

        scores={
            src:source_scores(src,pca,model,raw_cache)
            for src in sorted(train_sources|test_sources)
        }

        best=None
        for alpha in alphas:
            for cfg in configs:
                pred=make_pred(train_sources,scores,cfg,alpha)
                m=evaluate(train_truth,pred,primary_only=True)
                key=objective(m)
                if best is None or key>best[0]:
                    best=(key,alpha,cfg,m)
        _,alpha,cfg,train_metric=best
        pred=make_pred(test_sources,scores,cfg,alpha)
        test_metric=evaluate(test_truth,pred,primary_only=True)
        all_pred.update(pred)
        rec={
            "fold":int(fold),
            "test_groups":sorted(test_groups),
            "alpha_relative":float(alpha),
            "selected_config":cfg.__dict__,
            "train_metric":train_metric,
            "test_metric":test_metric,
        }
        reports.append(rec)
        print(json.dumps(rec,ensure_ascii=False),flush=True)

    overall=evaluate(truth,all_pred,primary_only=True)
    report={
        "schema":"asmr_nextgen_p2_track_relative_oof_v1",
        "training_unit":"2s local windows",
        "model":"M2D PCA64 logistic C0.1",
        "utility":"absolute_logit + alpha * robust_track_relative_logit, then multiscale + DP",
        "parameter_selection":"outer-training-albums-only",
        "overall":overall,
        "folds":reports,
        "elapsed_s":time.time()-t0,
    }
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    args.out.with_name(args.out.stem+"_predictions.json").write_text(
        json.dumps({"sources":all_pred},ensure_ascii=False,indent=2),encoding="utf-8"
    )
    print(json.dumps(overall,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
