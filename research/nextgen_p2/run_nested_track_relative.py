from __future__ import annotations
import argparse,json,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

REPO=Path(__file__).resolve().parents[2]
P0=REPO/"research"/"nextgen_p0";P2=REPO/"research"/"nextgen_p2"
for q in (P0,P2):
    if str(q) not in sys.path:sys.path.insert(0,str(q))
from benchmark import load_raw_intervals,canonicalize,evaluate,make_group_folds
from selector import SelectorConfig,select_keep

LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path:sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core


def fit_model(X,y,w,mask,pca_dim=64):
    n=min(int(pca_dim),int(mask.sum())-1,X.shape[1])
    pca=PCA(n_components=n,svd_solver="randomized",random_state=0)
    Z=pca.fit_transform(X[mask])
    model=LogisticRegression(C=.1,max_iter=5000,random_state=0)
    model.fit(Z,y[mask],sample_weight=w[mask])
    return pca,model


def raw_timeline(source,cache):
    if source not in cache:
        X,c,d,info=core.extract_decision_features(Path(source))
        cache[source]=(np.asarray(X,np.float32),np.asarray(c,float),float(d))
    return cache[source]


def score_source(source,pca,model,cache):
    X,c,d=raw_timeline(source,cache)
    p=model.predict_proba(pca.transform(X))[:,1]
    l=np.log(np.clip(p,1e-5,1-1e-5)/np.clip(1-p,1e-5,1-1e-5))
    med=float(np.median(l));q25,q75=np.quantile(l,[.25,.75])
    rel=(l-med)/max(float(q75-q25),.5)
    return l,rel,c,d


def make_pred(sources,scores,alpha,cfg):
    out={}
    for src in sorted(sources):
        l,rel,c,d=scores[src]
        u=l+float(alpha)*rel
        p=1/(1+np.exp(-np.clip(u,-40,40)))
        keep,_,_=select_keep(p,c,d,cfg)
        out[src]={"keep":keep,"duration":float(d)}
    return out


def objective(m):
    acc=float(m["duration_weighted_accuracy"] or 0)
    kr=float(m["keep_recall"] or 0);dr=float(m["delete_recall"] or 0)
    short=max(0.0,.90-kr)/.90 + max(0.0,.80-dr)/.80
    return (-short,acc,min(kr,dr),kr)


def candidate_grid():
    for alpha in (0.0,.25,.5):
        for cost in (.5,1.0,2.0):
            for bias in (-.6,-.3,0.0,.3,.6):
                for bridge in (1.0,2.5):
                    yield alpha,SelectorConfig(
                        transition_cost=cost,keep_bias=bias,
                        min_keep_s=4.0,min_drop_s=1.0,
                        bridge_drop_s=bridge,
                    )


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--labels",type=Path,required=True)
    ap.add_argument("--windows",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--pca",type=int,default=64)
    ap.add_argument("--inner-folds",type=int,default=4)
    args=ap.parse_args()

    _,raw=load_raw_intervals(args.labels)
    truth=[x for x in canonicalize(raw) if x.primary_eligible]
    z=np.load(args.windows)
    X=z["X"].astype(np.float32);y=z["y"].astype(np.int8)
    w=z["weight"].astype(float);outer=z["fold"].astype(np.int8)
    wg=z["group"].astype(str)

    grid=list(candidate_grid())
    raw_cache={}
    all_outer_pred={}
    outer_reports=[]
    all_groups=sorted({iv.group for iv in truth})
    t0=time.time()

    for ofold in sorted(set(outer.tolist())):
        outer_train_groups=set(wg[outer!=ofold].tolist())
        outer_test_groups={g for g in all_groups if g not in outer_train_groups}
        outer_train_truth=[iv for iv in truth if iv.group in outer_train_groups]
        outer_test_truth=[iv for iv in truth if iv.group in outer_test_groups]

        # Build deterministic inner album folds only from outer-train truth.
        inner_map=make_group_folds(outer_train_truth,args.inner_folds)
        inner_groups_by_fold=defaultdict(set)
        for g,f in inner_map.items():inner_groups_by_fold[int(f)].add(g)

        # Accumulate one leakage-free inner OOF prediction map per config.
        cfg_preds=[{} for _ in grid]
        inner_fold_rows=[]
        for ifold in sorted(inner_groups_by_fold):
            val_groups=inner_groups_by_fold[ifold]
            train_groups=outer_train_groups-val_groups
            train_mask=np.isin(wg,list(train_groups))
            pca,model=fit_model(X,y,w,train_mask,args.pca)
            val_truth=[iv for iv in outer_train_truth if iv.group in val_groups]
            val_sources={iv.source for iv in val_truth}
            scores={src:score_source(src,pca,model,raw_cache) for src in val_sources}
            for ci,(alpha,cfg) in enumerate(grid):
                cfg_preds[ci].update(make_pred(val_sources,scores,alpha,cfg))
            inner_fold_rows.append({
                "inner_fold":int(ifold),
                "validation_groups":sorted(val_groups),
                "train_window_rows":int(train_mask.sum()),
                "validation_sources":len(val_sources),
            })

        # Select config strictly from inner OOF predictions.
        best=None
        inner_metrics=[]
        for ci,(alpha,cfg) in enumerate(grid):
            m=evaluate(outer_train_truth,cfg_preds[ci],True)
            inner_metrics.append(m)
            key=objective(m)
            if best is None or key>best[0]:
                best=(key,ci,alpha,cfg,m)
        _,ci,alpha,cfg,inner_metric=best

        # Refit local model on all outer-train data; evaluate untouched outer test.
        outer_train_mask=outer!=ofold
        pca,model=fit_model(X,y,w,outer_train_mask,args.pca)
        test_sources={iv.source for iv in outer_test_truth}
        test_scores={src:score_source(src,pca,model,raw_cache) for src in test_sources}
        pred=make_pred(test_sources,test_scores,alpha,cfg)
        test_metric=evaluate(outer_test_truth,pred,True)
        all_outer_pred.update(pred)

        rec={
            "outer_fold":int(ofold),
            "outer_test_groups":sorted(outer_test_groups),
            "inner_fold_count":len(inner_groups_by_fold),
            "inner_folds":inner_fold_rows,
            "selected":{
                "alpha_relative":float(alpha),
                "config":cfg.__dict__,
                "inner_oof_metric":inner_metric,
                "grid_index":int(ci),
            },
            "outer_test_metric":test_metric,
        }
        outer_reports.append(rec)
        print(json.dumps(rec,ensure_ascii=False),flush=True)

    overall=evaluate(truth,all_outer_pred,True)
    selected=[r["selected"] for r in outer_reports]
    report={
        "schema":"asmr_nextgen_p2_nested_track_relative_v1",
        "protocol":"5-fold outer album OOF; each outer-train uses deterministic 4-fold inner album OOF for alpha/DP config selection",
        "grid_size":len(grid),
        "overall":overall,
        "outer_folds":outer_reports,
        "selected_configs":selected,
        "elapsed_s":time.time()-t0,
    }
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    args.out.with_name(args.out.stem+"_predictions.json").write_text(
        json.dumps({"sources":all_outer_pred},ensure_ascii=False,indent=2),
        encoding="utf-8",
    )
    print(json.dumps(overall,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
