from __future__ import annotations
import json, math, time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[2]
FEAT=Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\openflam_exact12_center10_v1.npz')
META=FEAT.with_suffix('.json')
P5=ROOT/'research'/'nextgen_p5'/'dense_boundary_oof_curves_v1.json'
OUT=ROOT/'research'/'nextgen_p14'/'openflam_p5_localbasic_leaveonealbum_v1.json'
PCS=(8,16,32); CS=(.01,.03,.1,.3,1.)

def rates(y,p):
 y=np.asarray(y,int);p=np.asarray(p,bool)
 return {'accuracy':float(np.mean(p==y)),'keep_recall':float(np.mean(p[y==1])) if np.any(y==1) else None,'delete_recall':float(np.mean(~p[y==0])) if np.any(y==0) else None,'tp':int(np.sum(p&(y==1))),'tn':int(np.sum((~p)&(y==0))),'fp':int(np.sum(p&(y==0))),'fn':int(np.sum((~p)&(y==1)))}
def choose(y,p,min_keep=.92):
 best=None
 for t in np.linspace(.05,.95,181):
  m=rates(y,p>=t);ok=m['keep_recall'] is not None and m['keep_recall']>=min_keep;key=(1 if ok else 0,m['accuracy'],m['delete_recall'] if m['delete_recall'] is not None else -1,-abs(t-.5))
  if best is None or key>best[0]:best=(key,float(t),m)
 return best[1],best[2]
def p5frac(meta):
 d=json.load(open(P5,encoding='utf-8'));rec={r['source']:r for r in d['source_records']};o=[]
 for r in meta:
  a=float(r['start_s']);b=float(r['end_s']);k=sum(max(0.,min(b,float(z))-max(a,float(x))) for x,z in rec[r['source']]['coarse_keep']);o.append(np.clip(k/(b-a),0,1))
 return np.asarray(o,float)
def project(X,train_idx,val_idx,pc):
 sc=StandardScaler().fit(X[train_idx]);A=sc.transform(X[train_idx]);B=sc.transform(X[val_idx]);n=min(pc,A.shape[0]-1,A.shape[1]);p=PCA(n_components=n,whiten=True,svd_solver='randomized',random_state=0).fit(A);return p.transform(A),p.transform(B)
def main():
 t0=time.time();z=np.load(FEAT,allow_pickle=True);S=z['local'].astype(np.float32);y=z['y'].astype(int);g=z['groups'].astype(str);ids=z['ids'].astype(str);meta=json.load(open(META,encoding='utf-8'))['rows_meta'];pf=p5frac(meta);pp=np.clip(.02+.96*pf,1e-5,1-1e-5);lp=np.log(pp/(1-pp));delta=np.diff(S,axis=1);X=np.concatenate([S.mean(1),S.std(1),np.abs(delta).mean(1)],axis=1).astype(np.float32)
 pred=np.zeros(len(y),bool);prob=np.full(len(y),np.nan);folds=[]
 groups=sorted(set(g.tolist()))
 for oi,held in enumerate(groups):
  te=np.where(g==held)[0];tr=np.where(g!=held)[0];yt=y[tr];gt=g[tr];inner=GroupKFold(n_splits=4);best=None
  # cache inner projections per pc/fold
  for pc in PCS:
   ip_by_C={C:np.full(len(tr),np.nan) for C in CS}
   for itr,iva in inner.split(np.zeros(len(tr)),yt,gt):
    ia=tr[itr];iv=tr[iva];A,B=project(X,ia,iv,pc);A=np.concatenate([lp[ia,None],A],1);B=np.concatenate([lp[iv,None],B],1)
    for C in CS:
     m=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(A,y[ia]);ip_by_C[C][iva]=m.predict_proba(B)[:,1]
   for C,ip in ip_by_C.items():
    th,mm=choose(yt,ip,.92);auc=float(roc_auc_score(yt,ip));key=(1 if mm['keep_recall']>=.92 else 0,mm['accuracy'],mm['delete_recall'],auc,-pc,-abs(np.log10(C)-np.log10(.03)))
    if best is None or key>best[0]:best=(key,pc,C,th,mm,auc)
  _,pc,C,th,im,iauc=best;A,B=project(X,tr,te,pc);A=np.concatenate([lp[tr,None],A],1);B=np.concatenate([lp[te,None],B],1);m=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(A,y[tr]);pr=m.predict_proba(B)[:,1];prob[te]=pr;pred[te]=pr>=th
  folds.append({'held_group':held,'n':len(te),'pca':pc,'C':C,'threshold':th,'inner':im,'inner_auc':iauc,'candidate':rates(y[te],pred[te]),'p5_direct':rates(y[te],pf[te]>=.5)})
  print('GROUP',oi+1,'/',len(groups),held,'cand',folds[-1]['candidate'],'p5',folds[-1]['p5_direct'],'sel',pc,C,round(th,3),'elapsed',round(time.time()-t0,1),flush=True)
 direct=pf>=.5; cand=rates(y,pred); base=rates(y,direct)
 rows=[]
 for i in range(len(y)):
  rows.append({'id':str(ids[i]),'group':str(g[i]),'y':int(y[i]),'p5_fraction':float(pf[i]),'p5_pred':bool(direct[i]),'candidate_p':float(prob[i]),'candidate_pred':bool(pred[i]),'fix':bool(direct[i]!=y[i] and pred[i]==y[i]),'harm':bool(direct[i]==y[i] and pred[i]!=y[i])})
 disagreements=[r for r in rows if r['p5_pred']!=r['candidate_pred']]
 # album bootstrap of paired accuracy and class recalls
 rng=np.random.default_rng(20261213);B=10000;uniq=np.array(groups);boot=[]
 idx_by={gg:np.where(g==gg)[0] for gg in groups}
 for _ in range(B):
  gs=rng.choice(uniq,size=len(uniq),replace=True);ix=np.concatenate([idx_by[x] for x in gs]);cb=rates(y[ix],pred[ix]);bb=rates(y[ix],direct[ix]);boot.append((cb['accuracy']-bb['accuracy'],cb['keep_recall']-bb['keep_recall'],cb['delete_recall']-bb['delete_recall']))
 boot=np.asarray(boot,float)
 out={'schema':'asmr_nextgen_p14_openflam_p5_localbasic_leaveonealbum_v1','authority':'STRICT_LEAVE_ONE_ALBUM_OUT_NESTED_SCREEN; CURRENT RJ343 A/B LABELS EXCLUDED','candidate':cand,'p5_direct':base,'delta':{'accuracy':cand['accuracy']-base['accuracy'],'keep_recall':cand['keep_recall']-base['keep_recall'],'delete_recall':cand['delete_recall']-base['delete_recall']},'disagreements':{'n':len(disagreements),'fixes':sum(r['fix'] for r in disagreements),'harms':sum(r['harm'] for r in disagreements),'rows':disagreements},'album_bootstrap_10000':{'accuracy_delta_ci95':np.quantile(boot[:,0],[.025,.5,.975]).tolist(),'keep_delta_ci95':np.quantile(boot[:,1],[.025,.5,.975]).tolist(),'delete_delta_ci95':np.quantile(boot[:,2],[.025,.5,.975]).tolist(),'p_accuracy_delta_gt0':float(np.mean(boot[:,0]>0)),'p_delete_delta_gt0':float(np.mean(boot[:,2]>0))},'folds':folds,'elapsed_s':time.time()-t0}
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('FINAL',json.dumps({k:v for k,v in out.items() if k not in ('folds',)},ensure_ascii=False)[:20000],flush=True)
if __name__=='__main__':main()
