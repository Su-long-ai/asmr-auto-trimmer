from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

REPO=Path(__file__).resolve().parents[2]
P0=REPO/"research"/"nextgen_p0"
P2=REPO/"research"/"nextgen_p2"
for q in (P0,P2):
    if str(q) not in sys.path: sys.path.insert(0,str(q))
from benchmark import Interval, canonicalize, evaluate, load_raw_intervals
from selector import SelectorConfig, select_keep

LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path:sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core


def fit_interval_model(X,y,w,pca_dim=64):
    ncomp=min(int(pca_dim),len(y)-1,X.shape[1])
    pca=PCA(n_components=ncomp,svd_solver="randomized",random_state=0)
    Z=pca.fit_transform(X)
    model=LogisticRegression(C=1.0,max_iter=5000,random_state=0)
    model.fit(Z,y,sample_weight=w)
    return pca,model


def source_probabilities(source,pca,model,cache):
    if source not in cache:
        X,c,d,info=core.extract_decision_features(Path(source))
        cache[source]=(np.asarray(X,np.float32),np.asarray(c,np.float64),float(d))
    X,c,d=cache[source]
    p=model.predict_proba(pca.transform(X))[:,1]
    return p,c,d


def predictions_for_scores(sources,score_cache,cfg):
    pred={}
    for source in sorted(sources):
        p,c,d=score_cache[source]
        keep,_,_=select_keep(p,c,d,cfg)
        pred[source]={"keep":keep}
    return pred


def objective(m):
    # Prefer first-stage KEEP target if available, then overall accuracy and
    # delete recall. Otherwise degrade smoothly rather than making a hard rule.
    kr=float(m["keep_recall"] or 0)
    dr=float(m["delete_recall"] or 0)
    acc=float(m["duration_weighted_accuracy"] or 0)
    target_bonus=.02 if kr>=.90 else 0.0
    return (target_bonus+acc, min(kr,dr), kr, dr)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--labels",type=Path,required=True)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--pca",type=int,default=64)
    args=ap.parse_args()

    _,raw=load_raw_intervals(args.labels)
    truth=[x for x in canonicalize(raw) if x.primary_eligible]
    z=np.load(args.data)
    X=z["X"].astype(np.float32);y=z["y"].astype(np.int8)
    w=z["duration"].astype(float);folds=z["fold"].astype(np.int8)
    groups=z["group"].astype(str);sources=z["source"].astype(str)
    if len(truth)!=len(y):
        raise RuntimeError("truth/data row mismatch")

    configs=[]
    for cost in (.5,1.0,2.0,4.0):
        for bias in (-.6,-.3,0.0,.3,.6):
            for bridge in (1.0,2.5):
                configs.append(SelectorConfig(
                    transition_cost=cost,keep_bias=bias,
                    min_keep_s=4.0,min_drop_s=1.0,bridge_drop_s=bridge,
                ))

    timeline_cache={}
    fold_reports=[]
    all_pred={}
    t_all=time.time()

    for fold in sorted(set(folds.tolist())):
        tr=folds!=fold;te=~tr
        pca,model=fit_interval_model(X[tr],y[tr],w[tr],args.pca)
        train_groups=set(groups[tr].tolist())
        test_groups=set(groups[te].tolist())
        train_truth=[iv for iv in truth if iv.group in train_groups]
        test_truth=[iv for iv in truth if iv.group in test_groups]
        train_sources={iv.source for iv in train_truth}
        test_sources={iv.source for iv in test_truth}

        fold_scores={
            source:source_probabilities(source,pca,model,timeline_cache)
            for source in sorted(train_sources | test_sources)
        }

        best=None
        for cfg in configs:
            pred=predictions_for_scores(train_sources,fold_scores,cfg)
            m=evaluate(train_truth,pred,primary_only=True)
            key=objective(m)
            if best is None or key>best[0]:
                best=(key,cfg,m)

        _,cfg,train_metric=best
        pred=predictions_for_scores(test_sources,fold_scores,cfg)
        test_metric=evaluate(test_truth,pred,primary_only=True)
        all_pred.update(pred)
        fr={
            "fold":int(fold),
            "test_groups":sorted(test_groups),
            "selected_config":cfg.__dict__,
            "train_metric":train_metric,
            "test_metric":test_metric,
        }
        fold_reports.append(fr)
        print(json.dumps(fr,ensure_ascii=False),flush=True)

    overall=evaluate(truth,all_pred,primary_only=True)
    report={
        "schema":"asmr_nextgen_p2_oof_global_selector_v1",
        "model":"m2d_pca64_logistic_outer_album_oof",
        "selector":"multiscale_logit_2s_9s_45s_plus_exact_binary_dp",
        "parameter_selection":"outer-training-albums-only",
        "overall":overall,
        "folds":fold_reports,
        "elapsed_s":time.time()-t_all,
    }
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    args.out.with_name(args.out.stem+"_predictions.json").write_text(
        json.dumps({"sources":all_pred},ensure_ascii=False,indent=2),encoding="utf-8"
    )
    print(json.dumps(report["overall"],ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
