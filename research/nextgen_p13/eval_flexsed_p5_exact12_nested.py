from __future__ import annotations
import json, math, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
FEAT=Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\flexsed_exact12_center10_v1.npz')
META=FEAT.with_suffix('.json')
P5=ROOT/'research'/'nextgen_p5'/'dense_boundary_oof_curves_v1.json'
OUT=ROOT/'research'/'nextgen_p13'/'flexsed_p5_exact12_nested_groupcv_v1.json'
CS=(1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,.1,.3,1.)


def rates(y,p):
    y=np.asarray(y,int); p=np.asarray(p,bool)
    return {
      'accuracy':float(np.mean(p==y)),
      'keep_recall':float(np.mean(p[y==1])) if np.any(y==1) else None,
      'delete_recall':float(np.mean(~p[y==0])) if np.any(y==0) else None,
      'tp':int(np.sum(p&(y==1))), 'tn':int(np.sum((~p)&(y==0))),
      'fp':int(np.sum(p&(y==0))), 'fn':int(np.sum((~p)&(y==1)))
    }

def choose(y,p,min_keep=.92):
    best=None
    for t in np.linspace(.05,.95,181):
        m=rates(y,p>=t)
        feasible=m['keep_recall'] is not None and m['keep_recall']>=min_keep
        key=(1 if feasible else 0,m['accuracy'],m['delete_recall'] if m['delete_recall'] is not None else -1,-abs(t-.5))
        if best is None or key>best[0]: best=(key,float(t),m)
    return best[1],best[2]

def macro(groups,y,p):
    by={}
    for g in sorted(set(groups.tolist())):
        q=groups==g; by[g]=rates(y[q],p[q])
    ks=[(g,v['keep_recall']) for g,v in by.items() if v['keep_recall'] is not None]
    ds=[v['delete_recall'] for v in by.values() if v['delete_recall'] is not None]
    qn=max(1,math.ceil(len(ks)*.25)); wk=sorted(ks,key=lambda z:z[1])[:qn]
    return {
      'album_equal_accuracy':float(np.mean([v['accuracy'] for v in by.values()])),
      'album_equal_keep_recall':float(np.mean([v for _,v in ks])),
      'album_equal_delete_recall':float(np.mean(ds)),
      'worst_keep_quartile_recall':float(np.mean([v for _,v in wk])),
      'worst_keep_groups':wk,
      'keep_groups_below_0_80':int(sum(v<.8 for _,v in ks)),
      'groups':by
    }

def p5_fraction(meta):
    d=json.load(open(P5,encoding='utf-8')); rec={r['source']:r for r in d['source_records']}
    out=[]
    for r in meta:
        a=float(r['start_s']); b=float(r['end_s']); spans=rec[r['source']]['coarse_keep']
        k=sum(max(0.,min(b,float(z))-max(a,float(x))) for x,z in spans)
        out.append(np.clip(k/(b-a),0,1))
    return np.asarray(out,float)

def fit_predict(X,y,groups,tr,te):
    yt=y[tr]; gt=groups[tr]; inner=GroupKFold(n_splits=4); best=None
    for C in CS:
        ip=np.full(len(tr),np.nan)
        for itr,iva in inner.split(np.zeros(len(tr)),yt,gt):
            sc=StandardScaler(); A=sc.fit_transform(X[tr][itr]); B=sc.transform(X[tr][iva])
            m=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0)
            m.fit(A,yt[itr]); ip[iva]=m.predict_proba(B)[:,1]
        th,mm=choose(yt,ip,.92); auc=float(roc_auc_score(yt,ip))
        key=(1 if mm['keep_recall']>=.92 else 0,mm['accuracy'],mm['delete_recall'],auc)
        if best is None or key>best[0]: best=(key,C,th,mm,auc)
    _,C,th,im,ia=best
    sc=StandardScaler();A=sc.fit_transform(X[tr]);B=sc.transform(X[te]);m=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0);m.fit(A,y[tr]);pr=m.predict_proba(B)[:,1]
    return pr,{'C':C,'threshold':th,'inner':im,'inner_auc':ia}

def main():
    t0=time.time();z=np.load(FEAT,allow_pickle=True);Xf=z['features'].astype(np.float64);y=z['y'].astype(int);groups=z['groups'].astype(str);ids=z['ids'].astype(str)
    meta=json.load(open(META,encoding='utf-8'))['rows_meta']; assert len(meta)==len(y)==len(Xf)
    pf=p5_fraction(meta); pp=np.clip(.02+.96*pf,1e-5,1-1e-5); lp=np.log(pp/(1-pp))[:,None]
    # all48 is the primary frozen recipe. mean+max is a lower-dimensional sanity recipe selected before evaluation.
    n_event=8
    mean=Xf[:,0:n_event]; maxv=Xf[:,2*n_event:3*n_event]
    recipes={
      'p5_only':lp,
      'flexsed_all48':Xf,
      'p5_plus_flexsed_all48':np.concatenate([lp,Xf],axis=1),
      'p5_plus_flexsed_meanmax':np.concatenate([lp,mean,maxv],axis=1),
    }
    outer=GroupKFold(n_splits=5);oof={k:np.full(len(y),np.nan) for k in recipes};pred={k:np.zeros(len(y),bool) for k in recipes};folds=[]
    for fi,(tr,te) in enumerate(outer.split(np.zeros(len(y)),y,groups)):
        fd={'fold':fi,'held_groups':sorted(set(groups[te].tolist())),'recipes':{}}
        for name,X in recipes.items():
            pr,diag=fit_predict(X,y,groups,tr,te);oof[name][te]=pr;pred[name][te]=pr>=diag['threshold'];diag['test']=rates(y[te],pred[name][te]);fd['recipes'][name]=diag
        folds.append(fd);print('FOLD',fi,json.dumps(fd,ensure_ascii=False),flush=True)
    direct=pf>=.5;dm=rates(y,direct);dm.update(macro(groups,y,direct))
    out={'schema':'asmr_nextgen_p13_flexsed_p5_exact12_nested_groupcv_v1','authority':'STRICT_EXISTING_TRUTH_NESTED_ALBUM_GROUP_SCREEN; 2026-12-13 RJ343 A/B LABELS EXCLUDED','n':len(y),'keep':int(y.sum()),'delete':int((y==0).sum()),'groups':len(set(groups.tolist())),'p5_direct':dm,'recipes':{},'folds':folds,'elapsed_s':time.time()-t0}
    for name in recipes:
        m=rates(y,pred[name]);m['auc']=float(roc_auc_score(y,oof[name]));m.update(macro(groups,y,pred[name]));out['recipes'][name]=m;print(name,json.dumps({k:v for k,v in m.items() if k!='groups'},ensure_ascii=False),flush=True)
    out['oof_rows']=[{
      'id':str(ids[i]),'group':str(groups[i]),'y':int(y[i]),'p5_fraction':float(pf[i]),'p5_direct':bool(direct[i]),
      **{name+'_p':float(oof[name][i]) for name in recipes},
      **{name+'_pred':bool(pred[name][i]) for name in recipes}
    } for i in range(len(y))]
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('SAVED',OUT,flush=True)
if __name__=='__main__':main()
