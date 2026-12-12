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
from benchmark import load_raw_intervals,canonicalize,evaluate
from selector import SelectorConfig,select_keep

LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path: sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core


def sigmoid(x):
    x=np.clip(np.asarray(x,dtype=np.float64),-40,40)
    return 1.0/(1.0+np.exp(-x))


def robust_relative(score):
    score=np.asarray(score,dtype=np.float64)
    med=float(np.median(score))
    q25,q75=np.quantile(score,[.25,.75])
    return (score-med)/max(float(q75-q25),.5)


def objective(m):
    acc=float(m["duration_weighted_accuracy"] or 0)
    kr=float(m["keep_recall"] or 0)
    dr=float(m["delete_recall"] or 0)
    short=max(0.0,.90-kr)/.90 + max(0.0,.80-dr)/.80
    return (-short,acc,min(kr,dr),kr)


def make_pairs(Z,y,w,sources,max_pairs_per_source=1600):
    rng=np.random.default_rng(12345)
    by=defaultdict(list)
    for i,s in enumerate(sources):
        by[str(s)].append(i)
    rows=[];weights=[]
    for s,idxs in sorted(by.items()):
        idx=np.asarray(idxs,dtype=int)
        kp=idx[y[idx]==1]
        dp=idx[y[idx]==0]
        if not len(kp) or not len(dp):
            continue
        total=len(kp)*len(dp)
        if total<=max_pairs_per_source:
            pairs=[(int(i),int(j)) for i in kp for j in dp]
        else:
            pairs=[]
            seen=set()
            while len(pairs)<max_pairs_per_source:
                i=int(kp[rng.integers(len(kp))])
                j=int(dp[rng.integers(len(dp))])
                key=(i,j)
                if key in seen: continue
                seen.add(key);pairs.append(key)
        for i,j in pairs:
            d=(Z[i]-Z[j]).astype(np.float32)
            ww=float(np.sqrt(max(w[i],1e-5)*max(w[j],1e-5)))
            rows.append(d);weights.append(ww)
            rows.append(-d);weights.append(ww)
    if not rows:
        raise RuntimeError("no within-source pairwise samples")
    Xp=np.stack(rows).astype(np.float32)
    yp=np.tile(np.asarray([1,0],dtype=np.int8),len(rows)//2)
    wp=np.asarray(weights,dtype=np.float64)
    return Xp,yp,wp


def make_pred(sources,scores,cfg,beta):
    out={}
    for src in sorted(sources):
        abs_logit,rank_rel,c,d=scores[src]
        utility=rank_rel + float(beta)*abs_logit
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
    sw=z["weight"].astype(np.float64)
    folds=z["fold"].astype(np.int8)
    wg=z["group"].astype(str)
    ws=z["source"].astype(str)

    configs=[
        SelectorConfig(cost,bias,4.0,1.0,bridge)
        for cost in (.5,1.0,2.0)
        for bias in (-.3,0.0,.3,.6)
        for bridge in (1.0,2.5)
    ]
    betas=(0.0,.25,.5,.75,1.0)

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
        Ztr=pca.fit_transform(X[tr])

        absolute=LogisticRegression(C=.1,max_iter=5000,random_state=0)
        absolute.fit(Ztr,y[tr],sample_weight=sw[tr])

        Xp,yp,wp=make_pairs(Ztr,y[tr],sw[tr],ws[tr])
        rank=LogisticRegression(
            C=.5,max_iter=5000,fit_intercept=False,random_state=0
        )
        rank.fit(Xp,yp,sample_weight=wp)
        rank_coef=rank.coef_.reshape(-1).astype(np.float32)

        scores={}
        for src in sorted(train_sources|test_sources):
            if src not in raw_cache:
                fx,fc,fd,info=core.extract_decision_features(Path(src))
                raw_cache[src]=(
                    np.asarray(fx,np.float32),
                    np.asarray(fc,np.float64),
                    float(fd),
                )
            fx,fc,fd=raw_cache[src]
            Z=pca.transform(fx)
            pabs=absolute.predict_proba(Z)[:,1]
            abs_logit=np.log(np.clip(pabs,1e-5,1-1e-5)/np.clip(1-pabs,1e-5,1-1e-5))
            rscore=Z@rank_coef
            scores[src]=(abs_logit,robust_relative(rscore),fc,fd)

        best=None
        for beta in betas:
            for cfg in configs:
                pred=make_pred(train_sources,scores,cfg,beta)
                m=evaluate(train_truth,pred,primary_only=True)
                key=objective(m)
                if best is None or key>best[0]:
                    best=(key,beta,cfg,m)
        _,beta,cfg,train_metric=best
        pred=make_pred(test_sources,scores,cfg,beta)
        test_metric=evaluate(test_truth,pred,primary_only=True)
        all_pred.update(pred)
        rec={
            "fold":int(fold),
            "test_groups":sorted(test_groups),
            "beta_absolute":float(beta),
            "selected_config":cfg.__dict__,
            "pair_rows":int(len(yp)),
            "train_metric":train_metric,
            "test_metric":test_metric,
        }
        reports.append(rec)
        print(json.dumps(rec,ensure_ascii=False),flush=True)

    overall=evaluate(truth,all_pred,primary_only=True)
    report={
        "schema":"asmr_nextgen_p2_pairwise_relative_oof_v1",
        "training_unit":"2s local windows",
        "ranker":"within-source M2D PCA64 pairwise logistic",
        "utility":"robust track-relative rank + beta * absolute local logit",
        "selector":"multiscale + binary DP",
        "overall":overall,
        "folds":reports,
        "elapsed_s":time.time()-t0,
    }
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    args.out.with_name(args.out.stem+"_predictions.json").write_text(
        json.dumps({"sources":all_pred},ensure_ascii=False,indent=2),
        encoding="utf-8",
    )
    print(json.dumps(overall,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
