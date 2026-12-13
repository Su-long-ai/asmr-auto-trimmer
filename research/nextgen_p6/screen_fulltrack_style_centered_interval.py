from __future__ import annotations
import json,math,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz'
STYLE=ROOT/'research'/'nextgen_p6'/'fulltrack_album_style_vectors_v1.npz'
OUT=ROOT/'research'/'nextgen_p6'/'fulltrack_style_centered_interval_oof_v1.json'
PCS=(32,64); C=1.0

def met(y,p,w):
 k=y==1;d=y==0;den=np.sum(w)
 return {'accuracy':float(np.sum(w*(p==y))/den),'keep_recall':float(np.sum(w[k]*p[k])/np.sum(w[k])) if np.any(k) else None,'delete_recall':float(np.sum(w[d]*(~p[d]))/np.sum(w[d])) if np.any(d) else None}
def choose(y,s,w):
 vals=np.unique(np.r_[0,s,1]);best=None
 for t in vals:
  m=met(y,s>=t,w);key=(1 if m['keep_recall'] is not None and m['keep_recall']>=.90 else 0,m['accuracy'],m['delete_recall'] if m['delete_recall'] is not None else -1,-abs(float(t)-.5))
  if best is None or key>best[0]:best=(key,float(t),m)
 return best[1],best[2]
def macro(g,y,p,w):
 rows=[]
 for x in sorted(set(g.tolist())):
  q=g==x;rows.append((x,met(y[q],p[q],w[q])))
 ac=[m['accuracy'] for _,m in rows];ks=[(x,m['keep_recall']) for x,m in rows if m['keep_recall'] is not None];ds=[m['delete_recall'] for _,m in rows if m['delete_recall'] is not None];qn=max(1,math.ceil(len(ks)*.25));wk=sorted(ks,key=lambda z:z[1])[:qn]
 return {'album_equal_accuracy':float(np.mean(ac)),'album_equal_keep_recall':float(np.mean([v for _,v in ks])),'album_equal_delete_recall':float(np.mean(ds)),'worst_keep_quartile':float(np.mean([v for _,v in wk])),'worst_keep_groups':wk,'keep_groups_below_0_80':int(np.sum(np.array([v for _,v in ks])<.8)),'groups':{x:m for x,m in rows}}

def main():
 z=np.load(DATA,allow_pickle=True); st=np.load(STYLE,allow_pickle=True)
 X=z['X'].astype(np.float32);y=z['y'].astype(int);w=z['duration'].astype(float);fold=z['fold'].astype(int);g=z['group'].astype(str)
 sm={str(gg):(st['window_mean'][i].astype(np.float32),st['track_equal_mean'][i].astype(np.float32)) for i,gg in enumerate(st['groups'].astype(str))}
 Cw=np.stack([X[i]-sm[g[i]][0] for i in range(len(X))]).astype(np.float32)
 Ct=np.stack([X[i]-sm[g[i]][1] for i in range(len(X))]).astype(np.float32)
 reps={'raw':X,'raw_fullwindow':np.concatenate([X,Cw],1),'raw_trackequal':np.concatenate([X,Ct],1)}
 results={};t0=time.time()
 for pc in PCS:
  for name,Aall in reps.items():
   oof=np.full(len(y),np.nan);pred=np.zeros(len(y),bool);fr=[]
   for hold in sorted(set(fold.tolist())):
    tr=fold!=hold;te=fold==hold;n=min(pc,int(tr.sum())-1,Aall.shape[1]);pca=PCA(n_components=n,svd_solver='randomized',random_state=0);A=pca.fit_transform(Aall[tr]);B=pca.transform(Aall[te]);m=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0);m.fit(A,y[tr],sample_weight=w[tr]);ptr=m.predict_proba(A)[:,1];pte=m.predict_proba(B)[:,1];th,tm=choose(y[tr],ptr,w[tr]);oof[te]=pte;pred[te]=pte>=th;fr.append({'fold':int(hold),'threshold':th,'train':tm,'test':met(y[te],pred[te],w[te]),'test_groups':sorted(set(g[te].tolist()))})
   mm=met(y,pred,w);mm['auc']=float(roc_auc_score(y,oof,sample_weight=w));mm.update(macro(g,y,pred,w));key=f'{name}_pca{pc}';results[key]={'representation':name,'pca':pc,'C':C,'metrics':mm,'folds':fr};print(key,json.dumps({k:v for k,v in mm.items() if k!='groups'},ensure_ascii=False),flush=True)
 OUT.write_text(json.dumps({'schema':'asmr_nextgen_p6_fulltrack_style_centered_interval_oof_v1','authority':'RESEARCH_SCREEN_NO_PRODUCTION_CHANGE','style_source':'all unlabeled cached decision windows from every source in each album; no heldout labels used for style vector','results':results,'elapsed_s':time.time()-t0},ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
