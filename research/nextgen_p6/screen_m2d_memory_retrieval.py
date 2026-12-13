from __future__ import annotations
import json, math, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

DATA=Path(r'research/nextgen_p1/generated/m2d_interval_dataset_v1.npz')
OUT=Path(r'research/nextgen_p6/m2d_memory_retrieval_group_oof_v1.json')

def norm_rows(X):
    n=np.linalg.norm(X,axis=1,keepdims=True)+1e-8
    return X/n

def scores(trainX,trainy,testX,mode):
    S=testX@trainX.T
    pos=S[:,trainy==1]; neg=S[:,trainy==0]
    if mode=='max_margin': return pos.max(1)-neg.max(1)
    if mode.startswith('top'):
        k=int(mode[3:]); kp=min(k,pos.shape[1]); kn=min(k,neg.shape[1])
        a=np.partition(pos,pos.shape[1]-kp,axis=1)[:,-kp:].mean(1)
        b=np.partition(neg,neg.shape[1]-kn,axis=1)[:,-kn:].mean(1)
        return a-b
    raise ValueError(mode)

def metrics(y,p):
    return {'accuracy':float(np.mean(p==y)),'keep_recall':float(np.mean(p[y==1])),'delete_recall':float(np.mean(~p[y==0]))}

def choose_thr(y,s):
    vals=np.unique(s); cand=np.r_[vals[0]-1e-6,(vals[:-1]+vals[1:])/2,vals[-1]+1e-6]
    best=None
    for t in cand:
        m=metrics(y,s>=t); feasible=m['keep_recall']>=.90
        key=(1 if feasible else 0,m['accuracy'],m['delete_recall'],-abs(t))
        if best is None or key>best[0]: best=(key,float(t),m)
    return best[1],best[2]

def main():
    z=np.load(DATA,allow_pickle=True); X=z['X'].astype(np.float32); y=z['y'].astype(int); groups=z['group'].astype(str); folds=z['fold'].astype(int)
    modes=('max_margin','top3','top5','top10'); rows=[]
    for center in (False,True):
      for mode in modes:
        oof=np.full(len(y),np.nan); thresholds=[]
        for hold in sorted(set(folds.tolist())):
            tr=folds!=hold; te=folds==hold
            # nested-ish calibration: score each training row against all training rows from different groups
            Xtr=X[tr].copy(); Xte=X[te].copy(); ytr=y[tr]; gtr=groups[tr]
            if center:
                mu=Xtr.mean(0,keepdims=True); Xtr=Xtr-mu; Xte=Xte-mu
            Xtr=norm_rows(Xtr); Xte=norm_rows(Xte)
            inner=np.full(len(ytr),np.nan)
            for g in sorted(set(gtr.tolist())):
                va=gtr==g; rr=~va
                inner[va]=scores(Xtr[rr],ytr[rr],Xtr[va],mode)
            t,_=choose_thr(ytr,inner); thresholds.append(float(t)); oof[te]=scores(Xtr,ytr,Xte,mode)
        # apply fold-specific thresholds
        pred=np.zeros(len(y),bool)
        for hold,t in zip(sorted(set(folds.tolist())),thresholds): pred[folds==hold]=oof[folds==hold]>=t
        m=metrics(y,pred); m['auc']=float(roc_auc_score(y,oof));
        # album equal/tail
        per=[]
        for g in sorted(set(groups.tolist())):
            q=groups==g; yy=y[q]; pp=pred[q]; per.append((g,metrics(yy,pp)))
        ks=[m0['keep_recall'] for _,m0 in per if np.any(y[groups==_]==1)]
        # above check awkward; recompute valid
        ks=[]; ds=[]; ac=[]
        for g,m0 in per:
            q=groups==g; ac.append(m0['accuracy']);
            if np.any(y[q]==1): ks.append(m0['keep_recall'])
            if np.any(y[q]==0): ds.append(m0['delete_recall'])
        qn=max(1,math.ceil(len(ks)*.25)); m.update({'album_equal_accuracy':float(np.mean(ac)),'album_equal_keep_recall':float(np.mean(ks)),'album_equal_delete_recall':float(np.mean(ds)),'worst_keep_quartile':float(np.mean(np.sort(ks)[:qn]))})
        rows.append({'centered':center,'mode':mode,'metrics':m,'thresholds':thresholds})
        print(center,mode,m,flush=True)
    rows.sort(key=lambda r:(r['metrics']['accuracy'],r['metrics']['keep_recall']),reverse=True)
    OUT.write_text(json.dumps({'schema':'asmr_nextgen_p6_m2d_memory_retrieval_group_oof_v1','data_rows':len(y),'groups':len(set(groups.tolist())),'protocol':'outer existing album-group folds; retrieval excludes heldout group; threshold calibrated by leave-one-group-out retrieval inside training folds','rows':rows},ensure_ascii=False,indent=2),encoding='utf-8')
    print('BEST',json.dumps(rows[0],ensure_ascii=False),flush=True)
if __name__=='__main__': main()
