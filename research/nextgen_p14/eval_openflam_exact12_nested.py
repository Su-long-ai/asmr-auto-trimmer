from __future__ import annotations
import json,math,time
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
OUT=ROOT/'research'/'nextgen_p14'/'openflam_p5_exact12_nested_groupcv_v1.json'
PCS=(8,16,32);CS=(.01,.03,.1,.3,1.)

def rates(y,p):
 y=np.asarray(y,int);p=np.asarray(p,bool)
 return {'accuracy':float(np.mean(p==y)),'keep_recall':float(np.mean(p[y==1])) if np.any(y==1) else None,'delete_recall':float(np.mean(~p[y==0])) if np.any(y==0) else None,'tp':int(np.sum(p&(y==1))),'tn':int(np.sum((~p)&(y==0))),'fp':int(np.sum(p&(y==0))),'fn':int(np.sum((~p)&(y==1)))}
def choose(y,p,min_keep=.92):
 best=None
 for t in np.linspace(.05,.95,181):
  m=rates(y,p>=t);ok=m['keep_recall']>=min_keep;key=(1 if ok else 0,m['accuracy'],m['delete_recall'],-abs(t-.5))
  if best is None or key>best[0]:best=(key,float(t),m)
 return best[1],best[2]
def macro(g,y,p):
 by={}
 for gg in sorted(set(g.tolist())):
  q=g==gg;by[gg]=rates(y[q],p[q])
 ks=[(gg,v['keep_recall']) for gg,v in by.items() if v['keep_recall'] is not None];ds=[v['delete_recall'] for v in by.values() if v['delete_recall'] is not None];qn=max(1,math.ceil(len(ks)*.25));wk=sorted(ks,key=lambda z:z[1])[:qn]
 return {'album_equal_accuracy':float(np.mean([v['accuracy'] for v in by.values()])), 'album_equal_keep_recall':float(np.mean([v for _,v in ks])), 'album_equal_delete_recall':float(np.mean(ds)), 'worst_keep_quartile_recall':float(np.mean([v for _,v in wk])), 'worst_keep_groups':wk, 'keep_groups_below_0_80':int(sum(v<.8 for _,v in ks)), 'groups':by}
def p5frac(meta):
 d=json.load(open(P5,encoding='utf-8'));r={x['source']:x for x in d['source_records']};o=[]
 for m in meta:
  a=float(m['start_s']);b=float(m['end_s']);k=sum(max(0.,min(b,float(z))-max(a,float(x))) for x,z in r[m['source']]['coarse_keep']);o.append(np.clip(k/(b-a),0,1))
 return np.asarray(o,float)
def project_fit(X,tr,te,pc):
 sc=StandardScaler().fit(X[tr]);A=sc.transform(X[tr]);B=sc.transform(X[te]);n=min(pc,A.shape[0]-1,A.shape[1]);p=PCA(n_components=n,whiten=True,svd_solver='randomized',random_state=0).fit(A);return p.transform(A),p.transform(B),sc,p
def build_stats(S,G):
 S=S.astype(np.float32);G=G.astype(np.float32);D=S.shape[-1]
 delta=np.diff(S,axis=1)
 basic=np.concatenate([S.mean(1),S.std(1),np.abs(delta).mean(1)],axis=1)
 richer=np.concatenate([basic,np.quantile(S,.10,axis=1),np.quantile(S,.90,axis=1)],axis=1)
 return {'global':G,'local_basic':basic.astype(np.float32),'local_rich':richer.astype(np.float32)}
def inner_model(X,p5,y,g,tr,recipe):
 yt=y[tr];gt=g[tr];inner=GroupKFold(n_splits=4);best=None
 for pc in PCS:
  for C in CS:
   ip=np.full(len(tr),np.nan)
   for itr,iva in inner.split(np.zeros(len(tr)),yt,gt):
    atr=tr[itr] if tr.dtype!=bool else np.where(tr)[0][itr]; ava=tr[iva] if tr.dtype!=bool else np.where(tr)[0][iva]
    # easier indices in full X
    A,B,_,_=project_fit(X,atr,ava,pc)
    if recipe.startswith('p5_plus_'):
     A=np.concatenate([p5[atr,None],A],axis=1);B=np.concatenate([p5[ava,None],B],axis=1)
    m=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(A,y[atr]);ip[iva]=m.predict_proba(B)[:,1]
   th,mm=choose(yt,ip,.92);auc=float(roc_auc_score(yt,ip));key=(1 if mm['keep_recall']>=.92 else 0,mm['accuracy'],mm['delete_recall'],auc,-pc)
   if best is None or key>best[0]:best=(key,pc,C,th,mm,auc)
 return best

def main():
 t0=time.time();z=np.load(FEAT,allow_pickle=True);S=z['local'];G=z['global_emb'];y=z['y'].astype(int);g=z['groups'].astype(str);meta=json.load(open(META,encoding='utf-8'))['rows_meta'];pf=p5frac(meta);pp=np.clip(.02+.96*pf,1e-5,1-1e-5);lp=np.log(pp/(1-pp));base=pf>=.5;F=build_stats(S,G)
 recipes={'openflam_global':F['global'],'openflam_local_basic':F['local_basic'],'openflam_local_rich':F['local_rich'],'p5_plus_global':F['global'],'p5_plus_local_basic':F['local_basic'],'p5_plus_local_rich':F['local_rich']}
 outer=GroupKFold(n_splits=5);oof={k:np.full(len(y),np.nan) for k in recipes};pred={k:np.zeros(len(y),bool) for k in recipes};folds=[]
 for fi,(tr,te) in enumerate(outer.split(np.zeros(len(y)),y,g)):
  fd={'fold':fi,'held_groups':sorted(set(g[te].tolist())),'recipes':{}}
  for name,X in recipes.items():
   # nested selection implemented with full-index train array
   yt=y[tr];gt=g[tr];inn=GroupKFold(n_splits=4);best=None
   for pc in PCS:
    for C in CS:
     ip=np.full(len(tr),np.nan)
     for itr,iva in inn.split(np.zeros(len(tr)),yt,gt):
      ia=tr[itr];iv=tr[iva];A,B,_,_=project_fit(X,ia,iv,pc)
      if name.startswith('p5_plus_'):A=np.concatenate([lp[ia,None],A],1);B=np.concatenate([lp[iv,None],B],1)
      m=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(A,y[ia]);ip[iva]=m.predict_proba(B)[:,1]
     th,mm=choose(yt,ip,.92);auc=float(roc_auc_score(yt,ip));key=(1 if mm['keep_recall']>=.92 else 0,mm['accuracy'],mm['delete_recall'],auc,-pc)
     if best is None or key>best[0]:best=(key,pc,C,th,mm,auc)
   _,pc,C,th,im,iauc=best;A,B,_,_=project_fit(X,tr,te,pc)
   if name.startswith('p5_plus_'):A=np.concatenate([lp[tr,None],A],1);B=np.concatenate([lp[te,None],B],1)
   m=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(A,y[tr]);pr=m.predict_proba(B)[:,1];oof[name][te]=pr;pred[name][te]=pr>=th;fd['recipes'][name]={'pca':pc,'C':C,'threshold':th,'inner':im,'inner_auc':iauc,'test':rates(y[te],pred[name][te])}
  folds.append(fd);print('FOLD',fi,json.dumps(fd,ensure_ascii=False),flush=True)
 bm=rates(y,base);bm.update(macro(g,y,base));out={'schema':'asmr_nextgen_p14_openflam_p5_exact12_nested_groupcv_v1','authority':'STRICT_EXISTING_TRUTH_NESTED_ALBUM_GROUP_SCREEN; 2026-12-13 RJ343 A/B LABELS EXCLUDED','n':len(y),'groups':len(set(g.tolist())),'p5_direct':bm,'recipes':{},'folds':folds,'elapsed_s':time.time()-t0}
 for name in recipes:
  m=rates(y,pred[name]);m['auc']=float(roc_auc_score(y,oof[name]));m.update(macro(g,y,pred[name]));out['recipes'][name]=m;print(name,json.dumps({k:v for k,v in m.items() if k!='groups'},ensure_ascii=False),flush=True)
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('SAVED',OUT,flush=True)
if __name__=='__main__':main()
