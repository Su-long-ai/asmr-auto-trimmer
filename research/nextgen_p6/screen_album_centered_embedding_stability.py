from __future__ import annotations
import json,math,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
DATA=Path(r'research/nextgen_p1/generated/m2d_interval_dataset_v1.npz');OUT=Path(r'research/nextgen_p6/album_centered_embedding_stability_v1.json')
PCS=(32,64,96,128);CS=(.3,1.,3.)
def met(y,p,w):
 k=y==1;d=y==0;den=np.sum(w)
 return {'accuracy':float(np.sum(w*(p==y))/den),'keep_recall':float(np.sum(w[k]*p[k])/np.sum(w[k])) if np.any(k) else None,'delete_recall':float(np.sum(w[d]*(~p[d]))/np.sum(w[d])) if np.any(d) else None}
def choose(y,s,w):
 vals=np.unique(np.r_[0,s,1]);best=None
 for t in vals:
  m=met(y,s>=t,w);key=(1 if m['keep_recall'] is not None and m['keep_recall']>=.9 else 0,m['accuracy'],m['delete_recall'] if m['delete_recall'] is not None else -1,-abs(float(t)-.5))
  if best is None or key>best[0]:best=(key,float(t),m)
 return best[1]
def macro(g,y,p,w):
 rows=[]
 for x in sorted(set(g.tolist())):
  q=g==x;rows.append((x,met(y[q],p[q],w[q])))
 ac=[m['accuracy'] for _,m in rows];ks=[m['keep_recall'] for _,m in rows if m['keep_recall'] is not None];ds=[m['delete_recall'] for _,m in rows if m['delete_recall'] is not None];qn=max(1,math.ceil(len(ks)*.25));wk=sorted([(x,m['keep_recall']) for x,m in rows if m['keep_recall'] is not None],key=lambda z:z[1])[:qn]
 return {'album_equal_accuracy':float(np.mean(ac)),'album_equal_keep_recall':float(np.mean(ks)),'album_equal_delete_recall':float(np.mean(ds)),'worst_keep_quartile':float(np.mean([v for _,v in wk])),'worst_keep_groups':wk,'keep_groups_below_0_80':int(np.sum(np.array(ks)<.8))}
def center(X,g):
 Y=X.copy()
 for x in set(g.tolist()):
  m=g==x;Y[m]-=Y[m].mean(0,keepdims=True)
 return Y
z=np.load(DATA,allow_pickle=True);X=z['X'].astype(np.float32);y=z['y'].astype(int);w=z['duration'].astype(float);fold=z['fold'].astype(int);g=z['group'].astype(str);out=[];t0=time.time()
for rep in ('raw','raw_center'):
 for pc in PCS:
  foldcache={}
  for hold in sorted(set(fold.tolist())):
   tr=fold!=hold;te=fold==hold;Ctr=center(X[tr],g[tr]);Cte=center(X[te],g[te]);Atr=X[tr] if rep=='raw' else np.concatenate([X[tr],Ctr],1);Ate=X[te] if rep=='raw' else np.concatenate([X[te],Cte],1);n=min(pc,Atr.shape[0]-1,Atr.shape[1]);pca=PCA(n_components=n,svd_solver='randomized',random_state=0);foldcache[hold]=(tr,te,pca.fit_transform(Atr),pca.transform(Ate))
  for C in CS:
   oof=np.full(len(y),np.nan);pred=np.zeros(len(y),bool)
   for hold,(tr,te,A,B) in foldcache.items():
    m=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0);m.fit(A,y[tr],sample_weight=w[tr]);ptr=m.predict_proba(A)[:,1];pte=m.predict_proba(B)[:,1];th=choose(y[tr],ptr,w[tr]);oof[te]=pte;pred[te]=pte>=th
   mm=met(y,pred,w);mm['auc']=float(roc_auc_score(y,oof,sample_weight=w));mm.update(macro(g,y,pred,w));row={'rep':rep,'pca':pc,'C':C,'metrics':mm};out.append(row);print(rep,pc,C,json.dumps(mm,ensure_ascii=False),flush=True)
OUT.write_text(json.dumps({'schema':'asmr_nextgen_p6_album_centered_embedding_stability_v1','authority':'RESEARCH_SCREEN_NO_PRODUCTION_CHANGE','results':out,'elapsed_s':time.time()-t0},ensure_ascii=False,indent=2),encoding='utf-8')
