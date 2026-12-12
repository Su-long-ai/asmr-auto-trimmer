from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier

def metrics(y,p,w,t=.5):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.asarray(w,float);q=p>=t
    k=y==1;d=~k;ks=w[k].sum();ds=w[d].sum()
    return {"accuracy":float((w[k&q].sum()+w[d&~q].sum())/(ks+ds)),
            "keep_recall":float(w[k&q].sum()/ks),"delete_recall":float(w[d&~q].sum()/ds),
            "auc":float(roc_auc_score(y,p,sample_weight=w))}

def group_balanced(w,g):
    out=np.zeros_like(w,float);groups=np.unique(g);target=w.sum()/len(groups)
    for x in groups:
        ix=g==x;out[ix]=w[ix]*(target/max(w[ix].sum(),1e-9))
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    z=np.load(args.data,allow_pickle=False);X=z["X"].astype(float);y=z["y"].astype(int);w=z["weight"].astype(float)
    fold=z["fold"].astype(int);g=z["group"].astype(str)
    specs=("raw_lr","relative_lr","relative_lr_groupbal","relative_cat")
    pred={k:np.full(len(y),np.nan) for k in specs};fr=[]
    for f in sorted(set(fold.tolist())):
        tr=fold!=f;te=~tr
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=5000,random_state=0))
        m.fit(X[tr,:1],y[tr],logisticregression__sample_weight=w[tr]);pred["raw_lr"][te]=m.predict_proba(X[te,:1])[:,1]
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=5000,random_state=0))
        m.fit(X[tr],y[tr],logisticregression__sample_weight=w[tr]);pred["relative_lr"][te]=m.predict_proba(X[te])[:,1]
        gb=group_balanced(w[tr],g[tr])
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=5000,random_state=0))
        m.fit(X[tr],y[tr],logisticregression__sample_weight=gb);pred["relative_lr_groupbal"][te]=m.predict_proba(X[te])[:,1]
        cb=CatBoostClassifier(iterations=300,depth=4,learning_rate=.04,l2_leaf_reg=10,loss_function="Logloss",
             random_seed=0,verbose=False,allow_writing_files=False,thread_count=-1)
        cb.fit(X[tr],y[tr],sample_weight=w[tr]);pred["relative_cat"][te]=cb.predict_proba(X[te])[:,1]
        row={"fold":int(f)}
        for k in specs:row[k]=metrics(y[te],pred[k][te],w[te])
        fr.append(row);print("FOLD",f,json.dumps({k:row[k] for k in specs}),flush=True)
    summary={k:metrics(y,p,w) for k,p in pred.items()}
    out={"schema":"asmr_nextgen_relative_calibration_oof_v1","summary":summary,"folds":fr}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(args.out.with_suffix(".npz"),y=y,weight=w,fold=fold,group=g,**{f"p_{k}":v for k,v in pred.items()})
    print("SUMMARY",json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":main()
