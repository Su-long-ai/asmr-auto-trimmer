from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO=Path(__file__).resolve().parents[2]
P0=REPO/"research"/"nextgen_p0"
P2=REPO/"research"/"nextgen_p2"
for q in (P0,P2):
    if str(q) not in sys.path:
        sys.path.insert(0,str(q))
from benchmark import load_raw_intervals,canonicalize,evaluate
from selector import SelectorConfig,select_keep

LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path:
    sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core


def moving_average(z: np.ndarray,n: int) -> np.ndarray:
    z=np.asarray(z,dtype=np.float32)
    n=max(1,int(n))
    if n<=1 or len(z)<=1:
        return z.copy()
    if n>len(z):
        n=len(z)
    left=n//2
    right=n-1-left
    p=np.pad(z,((left,right),(0,0)),mode="edge")
    cs=np.vstack([
        np.zeros((1,p.shape[1]),dtype=np.float64),
        np.cumsum(p,axis=0,dtype=np.float64),
    ])
    return ((cs[n:]-cs[:-n])/float(n)).astype(np.float32)


def multiscale_features(z: np.ndarray,step_s: float) -> np.ndarray:
    widths=[1,3,9,45]
    parts=[]
    for seconds in widths:
        n=max(1,int(round(seconds/max(step_s,1e-9))))
        parts.append(moving_average(z,n))
    return np.concatenate(parts,axis=1).astype(np.float32)


def objective(m):
    acc=float(m["duration_weighted_accuracy"] or 0)
    kr=float(m["keep_recall"] or 0)
    dr=float(m["delete_recall"] or 0)
    short=max(0.0,.90-kr)/.90 + max(0.0,.80-dr)/.80
    return (-short,acc,min(kr,dr),kr)


def make_pred(sources,scores,cfg):
    out={}
    for src in sorted(sources):
        p,c,d=scores[src]
        keep,_,_=select_keep(
            p,c,d,cfg,apply_multiscale=False
        )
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
    ws=z["source"].astype(str)
    wc=z["center"].astype(float)

    all_groups=sorted({iv.group for iv in truth})
    raw_cache={}
    all_pred={}
    reports=[]
    t0=time.time()

    configs=[]
    for cost in (.5,1.0,2.0):
        for bias in (-.3,0.0,.3,.6,.9):
            for bridge in (1.0,2.5):
                configs.append(SelectorConfig(
                    transition_cost=cost,
                    keep_bias=bias,
                    min_keep_s=4.0,
                    min_drop_s=1.0,
                    bridge_drop_s=bridge,
                ))

    for fold in sorted(set(folds.tolist())):
        tr=folds!=fold
        train_groups=set(wg[tr].tolist())
        test_groups={g for g in all_groups if g not in train_groups}
        train_truth=[iv for iv in truth if iv.group in train_groups]
        test_truth=[iv for iv in truth if iv.group in test_groups]
        train_sources={iv.source for iv in train_truth}
        test_sources={iv.source for iv in test_truth}
        sources=sorted(train_sources|test_sources)

        ncomp=min(args.pca,int(tr.sum())-1,X.shape[1])
        pca=PCA(n_components=ncomp,svd_solver="randomized",random_state=0)
        pca.fit(X[tr])

        full={}
        for src in sources:
            if src not in raw_cache:
                fx,fc,fd,info=core.extract_decision_features(Path(src))
                raw_cache[src]=(
                    np.asarray(fx,np.float32),
                    np.asarray(fc,np.float64),
                    float(fd),
                )
            fx,fc,fd=raw_cache[src]
            base=pca.transform(fx).astype(np.float32)
            step=float(np.median(np.diff(fc))) if len(fc)>1 else 1.0
            full[src]=(multiscale_features(base,step),fc,fd)

        # Reconstruct the training rows from the exact full-timeline centers.
        frows=[]
        for src,mid in zip(ws[tr],wc[tr]):
            F,c,_=full[str(src)]
            idx=int(np.argmin(np.abs(c-float(mid))))
            if abs(float(c[idx])-float(mid))>1e-4:
                raise RuntimeError(f"center mismatch {src}: {mid} vs {c[idx]}")
            frows.append(F[idx])
        Ftr=np.stack(frows).astype(np.float32)

        scaler=StandardScaler()
        Ftr=scaler.fit_transform(Ftr)
        model=LogisticRegression(C=.1,max_iter=5000,random_state=0)
        model.fit(Ftr,y[tr],sample_weight=sw[tr])

        scores={}
        for src in sources:
            F,c,d=full[src]
            p=model.predict_proba(scaler.transform(F))[:,1]
            scores[src]=(p,c,d)

        best=None
        for cfg in configs:
            m=evaluate(train_truth,make_pred(train_sources,scores,cfg),primary_only=True)
            key=objective(m)
            if best is None or key>best[0]:
                best=(key,cfg,m)
        _,cfg,train_metric=best
        pred=make_pred(test_sources,scores,cfg)
        test_metric=evaluate(test_truth,pred,primary_only=True)
        all_pred.update(pred)
        rec={
            "fold":int(fold),
            "test_groups":sorted(test_groups),
            "selected_config":cfg.__dict__,
            "train_metric":train_metric,
            "test_metric":test_metric,
        }
        reports.append(rec)
        print(json.dumps(rec,ensure_ascii=False),flush=True)

    overall=evaluate(truth,all_pred,primary_only=True)
    report={
        "schema":"asmr_nextgen_p2_learned_multiscale_oof_v1",
        "training_unit":"2s local windows",
        "features":"M2D PCA64 at current/3s/9s/45s learned jointly",
        "model":"standardized logistic C0.1 outer album OOF",
        "selector":"raw learned utility + binary DP",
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


if __name__=="__main__":
    main()
