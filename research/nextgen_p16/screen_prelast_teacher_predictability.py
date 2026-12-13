from __future__ import annotations
import json,pathlib,time
from collections import defaultdict
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT=pathlib.Path(__file__).resolve().parents[2]
SUM=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz'
TOK=pathlib.Path(r'D:\ASMR\_P7_CACHE\m2d_prelast_2s_crops_v1.npz')
OF=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\openflam_exact12_center10_v1.npz')
OUT=ROOT/'research'/'nextgen_p16'/'prelast_teacher_predictability_v1.json'
ALPHAS=(1.,10.,100.,1000.)

def teacher_basic(S):
 S=S.astype(np.float32);return np.concatenate([S.mean(1),S.std(1),np.abs(np.diff(S,axis=1)).mean(1)],1).astype(np.float32)
def seq_stats(V):
 V=np.asarray(V,np.float32)
 mu=V.mean(0);sd=V.std(0)
 dd=np.abs(np.diff(V,axis=0)).mean(0) if len(V)>1 else np.zeros(V.shape[1],np.float32)
 return np.concatenate([mu,sd,dd]).astype(np.float32)
def make_token_features(z, wanted):
 ids=z['label_id'].astype(str); starts=z['start'].astype(float);H=z['tokens'];by=defaultdict(list)
 for i,x in enumerate(ids):
  if x in wanted:by[x].append(i)
 out={}
 for x,ix in by.items():
  ix=sorted(ix,key=lambda i:starts[i]);A=H[ix].astype(np.float32)
  cls=A[:,0,:]; pm=A[:,1:,:].mean(1); ps=A[:,1:,:].std(1)
  out[x]={
   'prelast_cls':seq_stats(cls),
   'prelast_patchmean':seq_stats(pm),
   'prelast_cls_patch':np.concatenate([seq_stats(cls),seq_stats(pm)]).astype(np.float32),
   'prelast_patch_moments':np.concatenate([seq_stats(pm),ps.mean(0),ps.std(0)]).astype(np.float32),
  }
 return out

def eval_recipe(X,T,g,fold):
 folds=[]
 for of in sorted(set(fold.tolist())):
  tr=fold!=of;te=fold==of
  st=StandardScaler().fit(T[tr]);TT=st.transform(T[tr]);TV=st.transform(T[te]);tp=PCA(n_components=8,whiten=False,svd_solver='randomized',random_state=0).fit(TT);Z=tp.transform(TT);V=tp.transform(TV)
  sx=StandardScaler().fit(X[tr]);A=sx.transform(X[tr]);B=sx.transform(X[te]);n=min(128,A.shape[0]-1,A.shape[1]);xp=PCA(n_components=n,whiten=True,svd_solver='randomized',random_state=0).fit(A);A=xp.transform(A);B=xp.transform(B)
  inner=GroupKFold(n_splits=4);best=None
  for alpha in ALPHAS:
   sq=0.;var=0.;cors=[]
   for itr,iva in inner.split(np.zeros(len(A)),None,g[tr]):
    m=Ridge(alpha=alpha).fit(A[itr],Z[itr]);q=m.predict(A[iva]);zz=Z[iva];sq+=float(np.sum((q-zz)**2));var+=float(np.sum((zz-zz.mean(0,keepdims=True))**2))
    for k in range(8):
     if np.std(q[:,k])>1e-8 and np.std(zz[:,k])>1e-8:cors.append(float(np.corrcoef(q[:,k],zz[:,k])[0,1]))
   score=1-sq/max(var,1e-12);key=(score,float(np.mean(cors)),-alpha)
   if best is None or key>best[0]:best=(key,alpha)
  alpha=best[1];m=Ridge(alpha=alpha).fit(A,Z);q=m.predict(B);mse=float(np.mean((q-V)**2));den=float(np.mean((V-Z.mean(0))**2));r2=1-mse/max(den,1e-12);cs=[]
  for k in range(8):
   if np.std(q[:,k])>1e-8 and np.std(V[:,k])>1e-8:cs.append(float(np.corrcoef(q[:,k],V[:,k])[0,1]))
  folds.append({'fold':int(of),'held_groups':sorted(set(g[te].tolist())),'alpha':alpha,'r2':r2,'corr_mean':float(np.mean(cs)),'corr_median':float(np.median(cs)),'teacher_explained8':float(tp.explained_variance_ratio_[:8].sum())})
 return {'r2_mean':float(np.mean([x['r2'] for x in folds])),'r2_median':float(np.median([x['r2'] for x in folds])),'corr_mean':float(np.mean([x['corr_mean'] for x in folds])),'corr_median_of_folds':float(np.median([x['corr_median'] for x in folds])),'folds':folds}
def main():
 t0=time.time();s=np.load(SUM,allow_pickle=True);o=np.load(OF,allow_pickle=True);oid=o['ids'].astype(str);sm={x:i for i,x in enumerate(s['label_id'].astype(str))};wanted=set(oid)&set(sm);tz=np.load(TOK,allow_pickle=True);tf=make_token_features(tz,wanted);ids=[x for x in oid if x in wanted and x in tf];si=np.array([sm[x] for x in ids]);oi={x:i for i,x in enumerate(oid)};oj=np.array([oi[x] for x in ids]);T=teacher_basic(o['local'][oj]);g=s['group'][si].astype(str);fold=s['fold'][si].astype(int)
 recipes={'summary3840':s['X'][si].astype(np.float32)}
 for name in ['prelast_cls','prelast_patchmean','prelast_cls_patch','prelast_patch_moments']:recipes[name]=np.stack([tf[x][name] for x in ids])
 print('ROWS',len(ids),'groups',len(set(g.tolist())),{k:v.shape for k,v in recipes.items()},flush=True)
 out={'schema':'asmr_nextgen_p16_prelast_teacher_predictability_v1','authority':'LABEL_FREE_OUTER_ALBUM_FOLD_HELDOUT; SAME_246_ROWS_AND_TEACHER_PCA8_PROTOCOL','rows':len(ids),'groups':len(set(g.tolist())),'baseline_reference_from_p15':{'summary3840_r2_mean':0.4735607263186177,'summary3840_corr_mean':0.685912558150048},'recipes':{},'elapsed_s':None}
 for name,X in recipes.items():
  res=eval_recipe(X,T,g,fold);out['recipes'][name]=res;print(name,json.dumps({k:v for k,v in res.items() if k!='folds'},ensure_ascii=False),flush=True)
 out['elapsed_s']=time.time()-t0;OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('SAVED',OUT,'elapsed',round(out['elapsed_s'],2),flush=True)
if __name__=='__main__':main()
