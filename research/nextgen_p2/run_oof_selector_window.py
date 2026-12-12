from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

REPO=Path(__file__).resolve().parents[2]
P0=REPO/"research"/"nextgen_p0";P2=REPO/"research"/"nextgen_p2"
for q in (P0,P2):
    if str(q) not in sys.path:sys.path.insert(0,str(q))
from benchmark import load_raw_intervals,canonicalize,evaluate
from selector import SelectorConfig,select_keep

LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path:sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core


def fit_model(X,y,w,pca_dim):
    n=min(int(pca_dim),len(y)-1,X.shape[1])
    pca=PCA(n_components=n,svd_solver="randomized",random_state=0)
    Z=pca.fit_transform(X)
    lr=LogisticRegression(C=.1,max_iter=5000,random_state=0)
    lr.fit(Z,y,sample_weight=w)
    return pca,lr


def source_scores(source,pca,model,raw_cache):
    if source not in raw_cache:
        X,c,d,info=core.extract_decision_features(Path(source))
        raw_cache[source]=(np.asarray(X,np.float32),np.asarray(c,np.float64),float(d))
    X,c,d=raw_cache[source]
    return model.predict_proba(pca.transform(X))[:,1],c,d


def make_pred(sources,scores,cfg):
    out={}
    for src in sorted(sources):
        p,c,d=scores[src]
        keep,mask,u=select_keep(p,c,d,cfg)
        out[src]={"keep":keep,"duration":float(d)}
    return out


def objective(m):
    acc=float(m["duration_weighted_accuracy"] or 0)
    kr=float(m["keep_recall"] or 0);dr=float(m["delete_recall"] or 0)
    # First minimize the training-only shortfall to the project targets.
    # Once both are feasible, prefer overall accuracy and then balance.
    shortfall=max(0.0,.90-kr)/.90 + max(0.0,.80-dr)/.80
    return (-shortfall,acc,min(kr,dr),kr)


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
    X=z["X"].astype(np.float32);y=z["y"].astype(np.int8)
    sw=z["weight"].astype(float);folds=z["fold"].astype(np.int8)
    wg=z["group"].astype(str)

    configs=[]
    for cost in (.5,1.0,2.0,4.0):
        for bias in (-.9,-.6,-.3,0.0,.3,.6,.9,1.2):
            for bridge in (1.0,2.5):
                configs.append(SelectorConfig(
                    transition_cost=cost,keep_bias=bias,min_keep_s=4.0,
                    min_drop_s=1.0,bridge_drop_s=bridge,
                ))

    raw_cache={};all_pred={};reports=[];t0=time.time()
    all_groups=sorted({iv.group for iv in truth})
    for fold in sorted(set(folds.tolist())):
        tr=folds!=fold
        train_groups=set(wg[tr].tolist())
        test_groups={g for g in all_groups if any(iv.group==g and iv.group not in train_groups for iv in truth)}
        # Exact mapping is safer than relying on sparse window presence.
        test_groups={g for g in all_groups if g not in train_groups}
        train_truth=[iv for iv in truth if iv.group in train_groups]
        test_truth=[iv for iv in truth if iv.group in test_groups]
        train_sources={iv.source for iv in train_truth};test_sources={iv.source for iv in test_truth}

        pca,model=fit_model(X[tr],y[tr],sw[tr],args.pca)
        scores={src:source_scores(src,pca,model,raw_cache)
                for src in sorted(train_sources|test_sources)}

        best=None
        for cfg in configs:
            m=evaluate(train_truth,make_pred(train_sources,scores,cfg),primary_only=True)
            key=objective(m)
            if best is None or key>best[0]:best=(key,cfg,m)
        _,cfg,train_metric=best
        pred=make_pred(test_sources,scores,cfg)
        test_metric=evaluate(test_truth,pred,primary_only=True)
        all_pred.update(pred)
        rec={"fold":int(fold),"test_groups":sorted(test_groups),
             "selected_config":cfg.__dict__,
             "train_metric":train_metric,"test_metric":test_metric}
        reports.append(rec);print(json.dumps(rec,ensure_ascii=False),flush=True)

    overall=evaluate(truth,all_pred,primary_only=True)
    report={"schema":"asmr_nextgen_p2_window_trained_oof_selector_v2_target_balanced",
            "training_unit":"2s decision windows with explicit-overlap weighting",
            "model":"M2D PCA64 logistic C0.1 outer album OOF",
            "selector":"multiscale + binary DP + duration regularization",
            "overall":overall,"folds":reports,"elapsed_s":time.time()-t0}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    args.out.with_name(args.out.stem+"_predictions.json").write_text(
        json.dumps({"sources":all_pred},ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(overall,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
