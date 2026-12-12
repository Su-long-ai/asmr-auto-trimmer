from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

CS=(.03,.1,.3,1.0)
TARGETS=(.90,.92)

def weighted_metrics(y,pred,w):
    y=np.asarray(y,int);pred=np.asarray(pred,bool);w=np.asarray(w,float)
    k=y==1;d=~k;ks=w[k].sum();ds=w[d].sum()
    return {
      "accuracy":float((w[k&pred].sum()+w[d&~pred].sum())/(ks+ds)),
      "keep_recall":float(w[k&pred].sum()/ks),
      "delete_recall":float(w[d&~pred].sum()/ds),
    }

def best_threshold(y,p,w,target):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.asarray(w,float)
    order=np.argsort(-p,kind="mergesort");ys=y[order];ps=p[order];ws=w[order]
    kw=ws*(ys==1);dw=ws*(ys==0);ck=np.cumsum(kw);cd=np.cumsum(dw)
    kt=kw.sum();dt=dw.sum();best=None;fallback=None
    for i in range(len(ps)):
        if i+1<len(ps) and ps[i+1]==ps[i]:continue
        kr=float(ck[i]/kt);dr=float((dt-cd[i])/dt);acc=float((ck[i]+dt-cd[i])/(kt+dt))
        if kr>=target:
            rec=((acc,dr),float(ps[i]),{"accuracy":acc,"keep_recall":kr,"delete_recall":dr})
            if fallback is None or rec[0]>fallback[0]:fallback=rec
            if dr>=.80 and (best is None or rec[0]>best[0]):best=rec
    q=best or fallback
    if q is None:raise RuntimeError("no threshold reaches target keep")
    return q[1],q[2],bool(best is not None)

def make_features(A2,A6,A12,train_idx,test_idx):
    outtr=[];outte=[]
    for A in (A2,A6,A12):
        pca=PCA(n_components=min(32,len(train_idx)-1,A.shape[1]),svd_solver="randomized",random_state=0)
        tr=pca.fit_transform(np.asarray(A[train_idx],np.float32))
        te=pca.transform(np.asarray(A[test_idx],np.float32))
        outtr.append(tr);outte.append(te)
    Xtr=np.concatenate(outtr,axis=1);Xte=np.concatenate(outte,axis=1)
    sc=StandardScaler().fit(Xtr)
    return sc.transform(Xtr),sc.transform(Xte)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    z=np.load(args.data,allow_pickle=False)
    A2,A6,A12=z["X2"],z["X6"],z["X12"]
    y=z["y"].astype(np.int8);w=z["weight"].astype(float)
    groups=z["group"].astype(str);outer=z["fold"].astype(int)
    t0=time.time();results={f"keep{t:.2f}":[] for t in TARGETS}

    for of in sorted(set(outer.tolist())):
        otr=np.flatnonzero(outer!=of);ote=np.flatnonzero(outer==of)
        # Fit representation on outer-train only. Inner CV shares this unsupervised
        # outer-train representation; outer heldout remains completely unseen.
        Xtr,Xte=make_features(A2,A6,A12,otr,ote)
        gy=groups[otr];n_inner=min(4,len(set(gy.tolist())))
        gkf=GroupKFold(n_splits=n_inner)
        for target in TARGETS:
            choices=[]
            for C in CS:
                ip=np.full(len(otr),np.nan,float)
                for it,iv in gkf.split(Xtr,y[otr],gy):
                    m=LogisticRegression(C=C,max_iter=4000,random_state=0)
                    m.fit(Xtr[it],y[otr][it],sample_weight=w[otr][it])
                    ip[iv]=m.predict_proba(Xtr[iv])[:,1]
                th,mi,strict=best_threshold(y[otr],ip,w[otr],target)
                choices.append((mi["accuracy"],mi["delete_recall"],strict,C,th,mi))
            # Prefer satisfying both 90/80 on inner OOF, then accuracy.
            stricts=[q for q in choices if q[2]]
            pool=stricts or choices
            best=max(pool,key=lambda q:(q[0],q[1]))
            _,_,strict,C,th,mi=best
            m=LogisticRegression(C=C,max_iter=4000,random_state=0)
            m.fit(Xtr,y[otr],sample_weight=w[otr])
            pte=m.predict_proba(Xte)[:,1]
            mt=weighted_metrics(y[ote],pte>=th,w[ote])
            results[f"keep{target:.2f}"].append({
              "fold":int(of),"C":C,"threshold":th,"inner":mi,
              "inner_strict_constraint":strict,"test":mt,
              "test_indices":ote.tolist(),"test_scores":[float(x) for x in pte],
            })
        print("OUTER",of,json.dumps({k:v[-1]["test"] for k,v in results.items()}),flush=True)

    summary={}
    for key,fs in results.items():
        pred=np.zeros(len(y),bool);score=np.zeros(len(y),float)
        for r in fs:
            ix=np.asarray(r["test_indices"],int);s=np.asarray(r["test_scores"])
            pred[ix]=s>=r["threshold"];score[ix]=s
        m=weighted_metrics(y,pred,w);m["auc"]=float(roc_auc_score(y,score,sample_weight=w))
        summary[key]=m
    out={"schema":"asmr_nextgen_p1_nested_window_multiscale_v1","summary":summary,"folds":results,"elapsed_s":time.time()-t0}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print("SUMMARY",json.dumps(summary,indent=2))
if __name__=="__main__":main()
