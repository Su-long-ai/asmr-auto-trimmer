from __future__ import annotations
import json,math,time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

DATA=Path(r'research/nextgen_p1/generated/m2d_interval_dataset_v1.npz');OUT=Path(r'research/nextgen_p6/album_centered_embedding_oof_v1.json')

def met(y,p,w):
 k=y==1;d=~k;return {'accuracy':float(np.sum(w*(p==y))/np.sum(w)),'keep_recall':float(np.sum(w[k]*p[k])/np.sum(w[k])),'delete_recall':float(np.sum(w[d]*(~p[d]))/np.sum(w[d]))}
def choose(y,s,w):
 vals=np.unique(np.r_[0,s,1]);best=None
 for t in vals:
  m=met(y,s>=t,w);key=(1 if m['keep_recall']>=.9 else 0,m['accuracy'],m['delete_recall'],-abs(float(t)-.5))
  if best is None or key>best[0]:best=(key,float(t),m)
 return best[1],best[2]
def macro(g,y,p,w):
 ms=[]
 for x in sorted(set(g.tolist())):
  q=g==x;ms.append(met(y[q],p[q],w[q]))
 ks=[m['keep_recall'] for m in ms];ds=[m['delete_recall'] for m in ms];q=max(1,math.ceil(len(ks)*.25));return {'album_equal_accuracy':float(np.mean([m['accuracy'] for m in ms])),'album_equal_keep_recall':float(np.mean(ks)),'album_equal_delete_recall':float(np.mean(ds)),'worst_keep_quartile':float(np.mean(np.sort(ks)[:q]))}
def center(X,g):
 Y=X.copy()
 for x in set(g.tolist()):
  m=g==x;Y[m]-=Y[m].mean(0,keepdims=True)
 return Y

def main():
 z=np.load(DATA,allow_pickle=True);X=z['X'].astype(np.float32);y=z['y'].astype(int);w=z['duration'].astype(float);fold=z['fold'].astype(int);g=z['group'].astype(str);results={};t0=time.time()
 for rep in ('raw','center','raw_center'):
  oof=np.full(len(y),np.nan);pred=np.zeros(len(y),bool);fr=[]
  for hold in sorted(set(fold.tolist())):
   tr=fold!=hold;te=fold==hold;Ctr=center(X[tr],g[tr]);Cte=center(X[te],g[te])
   Atr={'raw':X[tr],'center':Ctr,'raw_center':np.concatenate([X[tr],Ctr],1)}[rep];Ate={'raw':X[te],'center':Cte,'raw_center':np.concatenate([X[te],Cte],1)}[rep]
   pc=min(64,Atr.shape[0]-1,Atr.shape[1]);pca=PCA(n_components=pc,svd_solver='randomized',random_state=0);P=pca.fit_transform(Atr);Q=pca.transform(Ate);m=LogisticRegression(C=1,max_iter=4000,solver='liblinear',random_state=0);m.fit(P,y[tr],sample_weight=w[tr]);ptr=m.predict_proba(P)[:,1];pte=m.predict_proba(Q)[:,1];th,tm=choose(y[tr],ptr,w[tr]);oof[te]=pte;pred[te]=pte>=th;fr.append({'fold':int(hold),'threshold':th,'train':tm,'test':met(y[te],pred[te],w[te])})
  mm=met(y,pred,w);mm['auc']=float(roc_auc_score(y,oof,sample_weight=w));mm.update(macro(g,y,pred,w));results[rep]={'metrics':mm,'folds':fr};print(rep,json.dumps(mm,ensure_ascii=False),flush=True)
 OUT.write_text(json.dumps({'schema':'asmr_nextgen_p6_album_centered_embedding_oof_v1','authority':'RESEARCH_SCREEN_NO_PRODUCTION_CHANGE','caveat':'heldout album centering uses only available interval embeddings without labels; if promising must repeat with dense unlabeled full-track means','results':results,'elapsed_s':time.time()-t0},ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
