from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

REPO=Path(__file__).resolve().parents[2];P0=REPO/"research"/"nextgen_p0";P2=REPO/"research"/"nextgen_p2"
for q in (P0,P2):
    if str(q) not in sys.path:sys.path.insert(0,str(q))
from benchmark import load_raw_intervals,canonicalize,evaluate
from selector import SelectorConfig,select_keep
LEGACY=Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY) not in sys.path:sys.path.insert(0,str(LEGACY))
import asmr_v2_shadow as core

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--labels",type=Path,required=True)
    ap.add_argument("--windows",type=Path,required=True)
    ap.add_argument("--asset-meta",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--pca",type=int,default=64)
    args=ap.parse_args()
    meta=json.loads(args.asset_meta.read_text(encoding="utf-8"))
    c=meta["fixed_runtime_config_provisional"]
    cfg=SelectorConfig(float(c["transition_cost"]),float(c["keep_bias"]),
        float(c["min_keep_s"]),float(c["min_drop_s"]),float(c["bridge_drop_s"]))
    alpha=float(c["alpha_relative"])

    _,raw=load_raw_intervals(args.labels);truth=[x for x in canonicalize(raw) if x.primary_eligible]
    z=np.load(args.windows);X=z["X"].astype(np.float32);y=z["y"].astype(np.int8)
    w=z["weight"].astype(float);folds=z["fold"].astype(np.int8);groups=z["group"].astype(str)
    all_groups=sorted({iv.group for iv in truth});cache={};all_pred={};reports=[];t0=time.time()
    for fold in sorted(set(folds.tolist())):
        tr=folds!=fold
        train_groups=set(groups[tr].tolist());test_groups={g for g in all_groups if g not in train_groups}
        test_truth=[iv for iv in truth if iv.group in test_groups]
        test_sources={iv.source for iv in test_truth}
        n=min(args.pca,int(tr.sum())-1,X.shape[1])
        pca=PCA(n_components=n,svd_solver="randomized",random_state=0)
        Z=pca.fit_transform(X[tr])
        model=LogisticRegression(C=.1,max_iter=5000,random_state=0)
        model.fit(Z,y[tr],sample_weight=w[tr])
        pred={}
        for src in sorted(test_sources):
            if src not in cache:
                fx,fc,fd,info=core.extract_decision_features(Path(src))
                cache[src]=(np.asarray(fx,np.float32),np.asarray(fc,float),float(fd))
            fx,fc,fd=cache[src]
            p=model.predict_proba(pca.transform(fx))[:,1]
            l=np.log(np.clip(p,1e-5,1-1e-5)/np.clip(1-p,1e-5,1-1e-5))
            med=float(np.median(l));q25,q75=np.quantile(l,[.25,.75])
            rel=(l-med)/max(float(q75-q25),.5)
            utility=l+alpha*rel
            pp=1/(1+np.exp(-np.clip(utility,-40,40)))
            keep,_,_=select_keep(pp,fc,fd,cfg)
            pred[src]={"keep":keep,"duration":fd}
        m=evaluate(test_truth,pred,True);all_pred.update(pred)
        rec={"fold":int(fold),"test_groups":sorted(test_groups),"metric":m}
        reports.append(rec);print(json.dumps(rec,ensure_ascii=False),flush=True)
    overall=evaluate(truth,all_pred,True)
    report={"schema":"asmr_nextgen_track_relative_fixed_oof_v1",
        "fixed_config":c,"overall":overall,"folds":reports,"elapsed_s":time.time()-t0}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(overall,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
