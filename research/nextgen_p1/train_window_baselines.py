from __future__ import annotations
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier

def metrics(y,p,w,t=.5):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.asarray(w,float);q=p>=t
    k=y==1;d=~k;ks=w[k].sum();ds=w[d].sum()
    return {
      "accuracy":float((w[k&q].sum()+w[d&~q].sum())/(ks+ds)),
      "keep_recall":float(w[k&q].sum()/ks),"delete_recall":float(w[d&~q].sum()/ds),
      "auc":float(roc_auc_score(y,p,sample_weight=w))
    }

def group_balanced_weights(w,g):
    w=np.asarray(w,float);g=np.asarray(g)
    out=np.empty_like(w)
    groups=np.unique(g)
    total=w.sum();target=total/max(len(groups),1)
    for x in groups:
        ix=g==x;s=w[ix].sum();out[ix]=w[ix]*(target/max(s,1e-9))
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    z=np.load(args.data,allow_pickle=False)
    Xs={k:z[k] for k in ("X2","X6","X12")}
    y=z["y"].astype(np.int8);w=z["weight"].astype(float);fold=z["fold"].astype(int);g=z["group"].astype(str)
    n=len(y);names=("p2","p6","p12","multi_lr","multi_lr_groupbal","multi_cat")
    oof={x:np.full(n,np.nan,float) for x in names};fr=[];t0=time.time()
    for f in sorted(set(fold.tolist())):
        tr=np.flatnonzero(fold!=f);te=np.flatnonzero(fold==f)
        pcs_tr={};pcs_te={}
        for kk,name in (("X2","p2"),("X6","p6"),("X12","p12")):
            A=np.asarray(Xs[kk][tr],np.float32);B=np.asarray(Xs[kk][te],np.float32)
            pca=PCA(n_components=min(64,len(tr)-1,A.shape[1]),svd_solver="randomized",random_state=0)
            At=pca.fit_transform(A);Bt=pca.transform(B)
            pcs_tr[kk]=At;pcs_te[kk]=Bt
            m=LogisticRegression(C=.3,max_iter=4000,random_state=0)
            m.fit(At,y[tr],sample_weight=w[tr])
            oof[name][te]=m.predict_proba(Bt)[:,1]

        Mtr=np.concatenate([pcs_tr["X2"][:,:32],pcs_tr["X6"][:,:32],pcs_tr["X12"][:,:32]],axis=1)
        Mte=np.concatenate([pcs_te["X2"][:,:32],pcs_te["X6"][:,:32],pcs_te["X12"][:,:32]],axis=1)
        mlr=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=4000,random_state=0))
        mlr.fit(Mtr,y[tr],logisticregression__sample_weight=w[tr])
        oof["multi_lr"][te]=mlr.predict_proba(Mte)[:,1]

        gb=group_balanced_weights(w[tr],g[tr])
        mlrg=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=4000,random_state=0))
        mlrg.fit(Mtr,y[tr],logisticregression__sample_weight=gb)
        oof["multi_lr_groupbal"][te]=mlrg.predict_proba(Mte)[:,1]

        cat=CatBoostClassifier(iterations=350,depth=5,learning_rate=.04,l2_leaf_reg=8,
             loss_function="Logloss",random_seed=0,verbose=False,allow_writing_files=False,thread_count=-1)
        cat.fit(Mtr,y[tr],sample_weight=w[tr])
        oof["multi_cat"][te]=cat.predict_proba(Mte)[:,1]

        foldrow={"fold":int(f),"test_groups":sorted(set(g[te].tolist()))}
        for name in names:foldrow[name]=metrics(y[te],oof[name][te],w[te])
        fr.append(foldrow)
        print("FOLD",f,json.dumps({k:foldrow[k] for k in names}),flush=True)

    summary={name:metrics(y,p,w) for name,p in oof.items()}
    report={"schema":"asmr_nextgen_p1_window_oof_v1","rows":n,"groups":len(set(g.tolist())),
            "summary":summary,"folds":fr,"elapsed_s":time.time()-t0}
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    with args.out.with_suffix(".csv").open("w",newline="",encoding="utf-8-sig") as f:
        fields=["source","group","center","y","weight","fold"]+[f"p_{x}" for x in names]
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader()
        src=z["source"].astype(str);center=z["center"].astype(float)
        for i in range(n):
            row={"source":src[i],"group":g[i],"center":center[i],"y":int(y[i]),"weight":float(w[i]),"fold":int(fold[i])}
            for name in names:row[f"p_{name}"]=float(oof[name][i])
            wr.writerow(row)
    print("SUMMARY",json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":main()
