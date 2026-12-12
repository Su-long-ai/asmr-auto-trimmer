from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

DIMS=(32,64,128)
CS=(0.03,0.1,0.3,1.0,3.0)
POS_FACTORS=(1.0,1.25,1.5)
TARGETS=(0.90,0.92)

def weighted_metrics(y,pred,w):
    y=np.asarray(y,int);pred=np.asarray(pred,bool);w=np.asarray(w,float)
    k=y==1;d=~k;ks=w[k].sum();ds=w[d].sum()
    return {
      "accuracy":float((w[k&pred].sum()+w[d&~pred].sum())/(ks+ds)),
      "keep_recall":float(w[k&pred].sum()/ks),
      "delete_recall":float(w[d&~pred].sum()/ds),
    }

def choose_threshold(y,p,w,target):
    y=np.asarray(y,int);p=np.asarray(p,float);w=np.asarray(w,float)
    order=np.argsort(-p,kind="mergesort");ys=y[order];ps=p[order];ws=w[order]
    kw=ws*(ys==1);dw=ws*(ys==0);ck=np.cumsum(kw);cd=np.cumsum(dw)
    kt=kw.sum();dt=dw.sum();best=None
    for i in range(len(ps)):
        if i+1<len(ps) and ps[i+1]==ps[i]:continue
        kr=ck[i]/kt if kt else 0.;dr=(dt-cd[i])/dt if dt else 0.
        acc=(ck[i]+dt-cd[i])/(kt+dt)
        if kr+1e-12<target:continue
        key=(acc,dr,min(kr,dr))
        if best is None or key>best[0]:
            best=(key,float(ps[i]),{"accuracy":float(acc),"keep_recall":float(kr),"delete_recall":float(dr)})
    return None if best is None else (best[1],best[2])

def fit_lr(X,y,w,C,pos_factor):
    ww=w*np.where(y==1,pos_factor,1.0)
    m=LogisticRegression(C=C,max_iter=4000,random_state=0)
    m.fit(X,y,sample_weight=ww)
    return m

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    z=np.load(args.data)
    X=z["X"].astype(np.float32);y=z["y"].astype(np.int8);w=z["duration"].astype(float)
    groups=z["group"].astype(str);outer=z["fold"].astype(int)
    results={f"keep{t:.2f}":[] for t in TARGETS}
    t0=time.time()

    for of in sorted(set(outer.tolist())):
        tr_idx=np.flatnonzero(outer!=of);te_idx=np.flatnonzero(outer==of)
        inner_groups=groups[tr_idx];n_inner=min(4,len(set(inner_groups.tolist())))
        gkf=GroupKFold(n_splits=n_inner)
        # Precompute max PCA per inner split, then slice prefixes for DIMS.
        splits=[]
        for inner_tr_local,inner_va_local in gkf.split(tr_idx,y[tr_idx],inner_groups):
            itr=tr_idx[inner_tr_local];iva=tr_idx[inner_va_local]
            nmax=min(max(DIMS),len(itr)-1,X.shape[1])
            pca=PCA(n_components=nmax,svd_solver="randomized",random_state=0)
            A=pca.fit_transform(X[itr]);B=pca.transform(X[iva])
            splits.append((itr,iva,A,B))
        candidates=[]
        for dim in DIMS:
          for C in CS:
            for pf in POS_FACTORS:
              oof=np.full(len(tr_idx),np.nan,float)
              pos={int(g):i for i,g in enumerate(tr_idx)}
              ok=True
              for itr,iva,A,B in splits:
                d=min(dim,A.shape[1])
                m=fit_lr(A[:,:d],y[itr],w[itr],C,pf)
                pv=m.predict_proba(B[:,:d])[:,1]
                for gi,val in zip(iva,pv):oof[pos[int(gi)]]=float(val)
              if np.isnan(oof).any():raise RuntimeError("inner OOF incomplete")
              yy=y[tr_idx];ww=w[tr_idx]
              row={"dim":dim,"C":C,"pos_factor":pf,"oof":oof}
              for target in TARGETS:
                q=choose_threshold(yy,oof,ww,target)
                if q is not None:row[f"t{target:.2f}"]=q
              candidates.append(row)

        # Fit max PCA once on all outer train; prefixes preserve candidate dims.
        nmax=min(max(DIMS),len(tr_idx)-1,X.shape[1])
        pca=PCA(n_components=nmax,svd_solver="randomized",random_state=0)
        Atr=pca.fit_transform(X[tr_idx]);Ate=pca.transform(X[te_idx])
        for target in TARGETS:
            viable=[c for c in candidates if f"t{target:.2f}" in c]
            best=max(viable,key=lambda c:(
                c[f"t{target:.2f}"][1]["accuracy"],
                c[f"t{target:.2f}"][1]["delete_recall"],
                -c["dim"],
                -c["C"]
            ))
            threshold,inner_m=best[f"t{target:.2f}"]
            d=min(best["dim"],Atr.shape[1])
            model=fit_lr(Atr[:,:d],y[tr_idx],w[tr_idx],best["C"],best["pos_factor"])
            pte=model.predict_proba(Ate[:,:d])[:,1]
            test_m=weighted_metrics(y[te_idx],pte>=threshold,w[te_idx])
            results[f"keep{target:.2f}"].append({
                "fold":int(of),"params":{"dim":best["dim"],"C":best["C"],"pos_factor":best["pos_factor"],"threshold":threshold},
                "inner":inner_m,"test":test_m,
                "test_indices":te_idx.tolist(),"test_scores":[float(x) for x in pte],
            })
        print("OUTER",of,json.dumps({k:v[-1]["test"] for k,v in results.items()}),flush=True)

    summary={}
    for key,folds in results.items():
        pred=np.zeros(len(y),bool);score=np.zeros(len(y),float)
        for f in folds:
            idx=np.asarray(f["test_indices"],int);sc=np.asarray(f["test_scores"],float)
            pred[idx]=sc>=f["params"]["threshold"];score[idx]=sc
        m=weighted_metrics(y,pred,w)
        m["weighted_auc"]=float(roc_auc_score(y,score,sample_weight=w))
        summary[key]=m
    out={"schema":"asmr_nextgen_p1_nested_m2d_tune_v1","grid":{"dims":DIMS,"C":CS,"pos_factors":POS_FACTORS,"targets":TARGETS},
         "summary":summary,"folds":results,"elapsed_s":time.time()-t0}
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print("SUMMARY",json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":main()
