from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PAIR_CAP_PER_GROUP=8000

def metrics(y,p,w,t=.5):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.asarray(w,float);q=p>=t
    k=y==1;d=~k;ks=w[k].sum();ds=w[d].sum()
    return {"accuracy":float((w[k&q].sum()+w[d&~q].sum())/(ks+ds)),
            "keep_recall":float(w[k&q].sum()/ks),"delete_recall":float(w[d&~q].sum()/ds),
            "auc":float(roc_auc_score(y,p,sample_weight=w))}

def pairs(Z,y,w,g,seed=0):
    rng=np.random.default_rng(seed);parts=[];weights=[]
    for group in sorted(set(g.tolist())):
        ix=np.flatnonzero(g==group);kp=ix[y[ix]==1];dp=ix[y[ix]==0]
        if not len(kp) or not len(dp):continue
        total=len(kp)*len(dp)
        if total<=PAIR_CAP_PER_GROUP:
            ii=np.repeat(kp,len(dp));jj=np.tile(dp,len(kp))
        else:
            ii=rng.choice(kp,size=PAIR_CAP_PER_GROUP,replace=True)
            jj=rng.choice(dp,size=PAIR_CAP_PER_GROUP,replace=True)
        D=(Z[ii]-Z[jj]).astype(np.float32)
        ww=np.sqrt(np.maximum(w[ii],1e-6)*np.maximum(w[jj],1e-6))
        parts.extend([D,-D]);weights.extend([ww,ww])
    X=np.concatenate(parts,axis=0);W=np.concatenate(weights)
    Y=np.r_[np.ones(len(X)//2,dtype=np.int8),np.zeros(len(X)//2,dtype=np.int8)]
    # parts ordering is [D0,-D0,D1,-D1...] only if append one by one; above is block
    # [D_group1,-D_group1,D_group2,-D_group2...]. Build labels blockwise instead.
    labels=[];off=0
    for block in parts:
        sign=1 if (off%2)==0 else 0
        labels.append(np.full(len(block),sign,dtype=np.int8));off+=1
    return X,np.concatenate(labels),W

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args();z=np.load(args.data,allow_pickle=False)
    As=[z[k] for k in ("X2","X6","X12")];y=z["y"].astype(int);w=z["weight"].astype(float)
    fold=z["fold"].astype(int);g=z["group"].astype(str)
    names=("item_lr","pairwise_cal")
    pred={k:np.full(len(y),np.nan) for k in names};fr=[];t0=time.time()
    for f in sorted(set(fold.tolist())):
        tr=np.flatnonzero(fold!=f);te=np.flatnonzero(fold==f);Atr=[];Ate=[]
        for A in As:
            pca=PCA(n_components=min(32,len(tr)-1,A.shape[1]),svd_solver="randomized",random_state=0)
            Atr.append(pca.fit_transform(np.asarray(A[tr],np.float32)))
            Ate.append(pca.transform(np.asarray(A[te],np.float32)))
        Ztr=np.concatenate(Atr,axis=1);Zte=np.concatenate(Ate,axis=1)
        sc=StandardScaler().fit(Ztr);Ztr=sc.transform(Ztr);Zte=sc.transform(Zte)

        item=LogisticRegression(C=.1,max_iter=4000,random_state=0)
        item.fit(Ztr,y[tr],sample_weight=w[tr]);pred["item_lr"][te]=item.predict_proba(Zte)[:,1]

        P,py,pw=pairs(Ztr,y[tr],w[tr],g[tr],seed=2026+int(f))
        rank=LogisticRegression(C=.1,fit_intercept=False,max_iter=4000,random_state=0)
        rank.fit(P,py,sample_weight=pw)
        str_tr=Ztr@rank.coef_.reshape(-1);str_te=Zte@rank.coef_.reshape(-1)
        cal=LogisticRegression(C=10.0,max_iter=2000,random_state=0)
        cal.fit(str_tr.reshape(-1,1),y[tr],sample_weight=w[tr])
        pred["pairwise_cal"][te]=cal.predict_proba(str_te.reshape(-1,1))[:,1]

        row={"fold":int(f),"pair_rows":int(len(py))}
        for k in names:row[k]=metrics(y[te],pred[k][te],w[te])
        fr.append(row);print("FOLD",f,json.dumps(row),flush=True)
    summary={k:metrics(y,p,w) for k,p in pred.items()}
    out={"schema":"asmr_nextgen_window_pairwise_oof_v1","summary":summary,"folds":fr,"elapsed_s":time.time()-t0}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(args.out.with_suffix(".npz"),y=y,weight=w,fold=fold,group=g,**{f"p_{k}":v for k,v in pred.items()})
    print("SUMMARY",json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":main()
