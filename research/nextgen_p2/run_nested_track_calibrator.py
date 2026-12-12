from __future__ import annotations
import argparse,json,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO=Path(__file__).resolve().parents[2]
P0=REPO/"research"/"nextgen_p0";P2=REPO/"research"/"nextgen_p2"
for q in (P0,P2):
    if str(q) not in sys.path: sys.path.insert(0,str(q))
from benchmark import load_raw_intervals,canonicalize,evaluate,make_group_folds
from selector import SelectorConfig,select_keep

LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path: sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core


def fit_base(X,y,w,mask,pca_dim=64):
    n=min(int(pca_dim),int(mask.sum())-1,X.shape[1])
    pca=PCA(n_components=n,svd_solver="randomized",random_state=0)
    Z=pca.fit_transform(X[mask])
    m=LogisticRegression(C=.1,max_iter=5000,random_state=0)
    m.fit(Z,y[mask],sample_weight=w[mask])
    return pca,m


def timeline(source,cache):
    if source not in cache:
        X,c,d,info=core.extract_decision_features(Path(source))
        cache[source]=(np.asarray(X,np.float32),np.asarray(c,float),float(d))
    return cache[source]


def raw_score(source,pca,model,cache):
    X,c,d=timeline(source,cache)
    p=model.predict_proba(pca.transform(X))[:,1]
    l=np.log(np.clip(p,1e-5,1-1e-5)/np.clip(1-p,1e-5,1-1e-5))
    return np.asarray(l,float),c,d


def summary_features(logit):
    x=np.asarray(logit,float)
    q10,q25,q50,q75,q90=np.quantile(x,[.10,.25,.50,.75,.90])
    iqr=max(float(q75-q25),.5)
    return np.asarray([
        float(q10),float(q25),float(q50),float(q75),float(q90),
        float(np.mean(x)),float(np.std(x)),iqr,
        float(np.mean(x>0.0)),
        float(np.mean(x>1.0)),
        float(np.mean(x<-1.0)),
    ],dtype=np.float64)


def calib_features(logit):
    x=np.asarray(logit,float)
    s=summary_features(x)
    med=s[2];iqr=s[7]
    rel=(x-med)/iqr
    n=len(x)
    # Keep the calibrator deliberately small. Track summaries repeat for each
    # frame, allowing it to learn an operating-point shift without memorizing
    # album identity or source path.
    return np.column_stack([
        x,rel,
        np.repeat(s[0],n),np.repeat(s[2],n),np.repeat(s[4],n),
        np.repeat(s[5],n),np.repeat(s[6],n),np.repeat(s[7],n),
        np.repeat(s[8],n),np.repeat(s[9],n),np.repeat(s[10],n),
    ]).astype(np.float64)


def supervised_rows_for_sources(z,source_set):
    src=z["source"].astype(str)
    return np.isin(src,list(source_set))


def map_supervised_calib_rows(z,score_map,source_set):
    srcs=z["source"].astype(str);centers=z["center"].astype(float)
    y=z["y"].astype(np.int8);w=z["weight"].astype(float)
    rows=[];yy=[];ww=[]
    for src in sorted(source_set):
        idx=np.flatnonzero(srcs==src)
        if not len(idx): continue
        l,c,d=score_map[src]
        F=calib_features(l)
        for ri in idx:
            j=int(np.argmin(np.abs(c-centers[ri])))
            if abs(float(c[j])-float(centers[ri]))>1e-4:
                raise RuntimeError(f"center mismatch: {src} {centers[ri]} vs {c[j]}")
            rows.append(F[j]);yy.append(int(y[ri]));ww.append(float(w[ri]))
    return np.stack(rows),np.asarray(yy,np.int8),np.asarray(ww,float)


def calibrated_track_predictions(sources,score_map,scaler,calibrator,cfg):
    pred={}
    for src in sorted(sources):
        l,c,d=score_map[src]
        p=calibrator.predict_proba(scaler.transform(calib_features(l)))[:,1]
        keep,_,_=select_keep(p,c,d,cfg)
        pred[src]={"keep":keep,"duration":float(d)}
    return pred


def objective(m):
    acc=float(m["duration_weighted_accuracy"] or 0)
    kr=float(m["keep_recall"] or 0);dr=float(m["delete_recall"] or 0)
    short=max(0.0,.90-kr)/.90 + max(0.0,.80-dr)/.80
    return (-short,acc,min(kr,dr),kr)


def cfg_grid():
    return [
        SelectorConfig(c,b,4.0,1.0,br)
        for c in (.5,1.0,2.0)
        for b in (-.3,0.0,.3)
        for br in (1.0,2.5)
    ]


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
    all_groups=sorted({iv.group for iv in truth})
    raw_cache={}
    all_outer_pred={}
    reports=[]
    t0=time.time()

    for ofold in sorted(set(outer.tolist())):
        outer_train_groups=set(wg[outer!=ofold].tolist())
        outer_test_groups={g for g in all_groups if g not in outer_train_groups}
        outer_train_truth=[iv for iv in truth if iv.group in outer_train_groups]
        outer_test_truth=[iv for iv in truth if iv.group in outer_test_groups]
        inner_map=make_group_folds(outer_train_truth,args.inner_folds)
        inner_by=defaultdict(set)
        for g,f in inner_map.items(): inner_by[int(f)].add(g)

        # Leakage-free base scores for every outer-train source.
        inner_oof_scores={}
        inner_rows=[]
        for ifold,val_groups in sorted(inner_by.items()):
            tr_groups=outer_train_groups-val_groups
            mask=np.isin(wg,list(tr_groups))
            pca,base=fit_base(X,y,w,mask,args.pca)
            val_truth=[iv for iv in outer_train_truth if iv.group in val_groups]
            val_sources={iv.source for iv in val_truth}
            for src in val_sources:
                inner_oof_scores[src]=raw_score(src,pca,base,raw_cache)
            inner_rows.append({
                "inner_fold":int(ifold),"validation_groups":sorted(val_groups),
                "train_window_rows":int(mask.sum()),"validation_sources":len(val_sources)
            })

        train_sources={iv.source for iv in outer_train_truth}
        CF,cy,cw=map_supervised_calib_rows(z,inner_oof_scores,train_sources)
        scaler=StandardScaler().fit(CF)
        calibrator=LogisticRegression(C=.3,max_iter=5000,random_state=0)
        calibrator.fit(scaler.transform(CF),cy,sample_weight=cw)

        # Select only the continuity operating config on calibrated inner OOF.
        best=None
        for cfg in cfg_grid():
            pred=calibrated_track_predictions(
                train_sources,inner_oof_scores,scaler,calibrator,cfg
            )
            m=evaluate(outer_train_truth,pred,True)
            key=objective(m)
            if best is None or key>best[0]: best=(key,cfg,m)
        _,cfg,inner_metric=best

        # Refit base on all outer-train, then calibrate untouched outer-test
        # tracks using only their score distributions.
        outer_mask=outer!=ofold
        pca,base=fit_base(X,y,w,outer_mask,args.pca)
        test_sources={iv.source for iv in outer_test_truth}
        test_scores={src:raw_score(src,pca,base,raw_cache) for src in test_sources}
        pred=calibrated_track_predictions(
            test_sources,test_scores,scaler,calibrator,cfg
        )
        test_metric=evaluate(outer_test_truth,pred,True)
        all_outer_pred.update(pred)
        rec={
            "outer_fold":int(ofold),
            "outer_test_groups":sorted(outer_test_groups),
            "calibrator_rows":int(len(cy)),
            "calibrator_dim":int(CF.shape[1]),
            "inner_folds":inner_rows,
            "selected_config":cfg.__dict__,
            "inner_oof_metric":inner_metric,
            "outer_test_metric":test_metric,
        }
        reports.append(rec)
        print(json.dumps(rec,ensure_ascii=False),flush=True)

    overall=evaluate(truth,all_outer_pred,True)
    report={
        "schema":"asmr_nextgen_p2_nested_track_calibrator_v1",
        "protocol":"outer album OOF; track operating-point calibrator trained only from inner-OOF local scores and unlabeled score-distribution summaries",
        "calibrator":"standardized logistic C0.3 on raw/relative logit + 9 track-distribution summaries",
        "overall":overall,"outer_folds":reports,"elapsed_s":time.time()-t0,
    }
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    args.out.with_name(args.out.stem+"_predictions.json").write_text(
        json.dumps({"sources":all_outer_pred},ensure_ascii=False,indent=2),
        encoding="utf-8",
    )
    print(json.dumps(overall,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
