from __future__ import annotations
import json,pathlib,math,time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

ROOT=pathlib.Path(__file__).resolve().parents[2];M2D=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz';OF=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\openflam_exact12_center10_v1.npz');P5=ROOT/'research'/'nextgen_p5'/'dense_boundary_oof_curves_v1.json';OUT=ROOT/'research'/'nextgen_p15'/'crossmodal_pls_shared_semantics_nested_v1.json'
DIMS=(4,8,16);CS=(.01,.03,.1,.3,1.)

def basic(S):S=S.astype(np.float32);return np.concatenate([S.mean(1),S.std(1),np.abs(np.diff(S,axis=1)).mean(1)],1).astype(np.float32)
def logit(p):p=np.clip(np.asarray(p,float),1e-6,1-1e-6);return np.log(p/(1-p))
def rates(y,p):
 y=np.asarray(y,int);p=np.asarray(p,bool);return {'accuracy':float(np.mean(y==p)),'keep_recall':float(np.mean(p[y==1])) if np.any(y==1) else None,'delete_recall':float(np.mean(~p[y==0])) if np.any(y==0) else None,'tp':int(np.sum(p&(y==1))),'tn':int(np.sum((~p)&(y==0))),'fp':int(np.sum(p&(y==0))),'fn':int(np.sum((~p)&(y==1)))}
def macro(g,y,p):
 by={}
 for gg in sorted(set(g.tolist())):q=g==gg;by[gg]=rates(y[q],p[q])
 ks=[v['keep_recall'] for v in by.values() if v['keep_recall'] is not None];ds=[v['delete_recall'] for v in by.values() if v['delete_recall'] is not None];qn=max(1,math.ceil(len(ks)*.25));return {'album_equal_accuracy':float(np.mean([v['accuracy'] for v in by.values()])), 'album_equal_keep_recall':float(np.mean(ks)), 'album_equal_delete_recall':float(np.mean(ds)), 'worst_keep_quartile_recall':float(np.mean(sorted(ks)[:qn])), 'keep_groups_below_0_80':int(sum(v<.8 for v in ks)),'groups':by}
def choose(y,p,keep_floor):
 best=None
 for t in np.linspace(.05,.95,181):
  m=rates(y,p>=t);safe=m['keep_recall']+1e-12>=keep_floor;key=(1 if safe else 0,m['accuracy'],m['delete_recall'],-abs(t-.5))
  if best is None or key>best[0]:best=(key,float(t),m)
 return best[1],best[2]
def pref(F,y,g,keep_floor):
 cv=GroupKFold(n_splits=4);best=None
 for C in CS:
  pr=np.full(len(y),np.nan)
  for tr,va in cv.split(np.zeros(len(y)),y,g):
   m=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(F[tr],y[tr]);pr[va]=m.predict_proba(F[va])[:,1]
  th,met=choose(y,pr,keep_floor);auc=float(roc_auc_score(y,pr));key=(1 if met['keep_recall']+1e-12>=keep_floor else 0,met['accuracy'],met['delete_recall'],auc,-abs(np.log10(C)-np.log10(.03)))
  if best is None or key>best[0]:best=(key,C,th,met,auc)
 return best
def p5frac(src,st,en):
 d=json.load(open(P5,encoding='utf-8'));rec={r['source']:r for r in d['source_records']};return np.array([sum(max(0,min(b,float(z))-max(a,float(x))) for x,z in rec[s]['coarse_keep'])/(b-a) for s,a,b in zip(src,st,en)],float)
def main():
 t0=time.time();m=np.load(M2D,allow_pickle=True);o=np.load(OF,allow_pickle=True);mi={x:i for i,x in enumerate(m['label_id'].astype(str))};pairs=[(mi[x],j) for j,x in enumerate(o['ids'].astype(str)) if x in mi];ii=np.array([a for a,b in pairs]);jj=np.array([b for a,b in pairs]);X=m['X'][ii].astype(np.float32);T=basic(o['local'][jj]);y=m['y'][ii].astype(int);g=m['group'][ii].astype(str);fold=m['fold'][ii].astype(int);pf=p5frac(m['source'][ii].astype(str),m['start'][ii].astype(float),m['end'][ii].astype(float));pl=logit(np.clip(.02+.96*pf,1e-6,1-1e-6));base=pf>=.5
 names=[f'p5_plus_m2dpca{d}' for d in DIMS]+[f'p5_plus_pls{d}' for d in DIMS];pred={n:np.zeros(len(y),bool) for n in names};prob={n:np.full(len(y),np.nan) for n in names};fr=[]
 for of in sorted(set(fold.tolist())):
  tr=np.where(fold!=of)[0];te=np.where(fold==of)[0];keep_floor=rates(y[tr],base[tr])['keep_recall'];sx=StandardScaler().fit(X[tr]);AX=sx.transform(X[tr]);BX=sx.transform(X[te]);xp=PCA(n_components=min(128,len(tr)-1,X.shape[1]),whiten=True,svd_solver='randomized',random_state=0).fit(AX);A128=xp.transform(AX);B128=xp.transform(BX);st=StandardScaler().fit(T[tr]);AT=st.transform(T[tr]);BT=st.transform(T[te]);tp=PCA(n_components=min(64,len(tr)-1,T.shape[1]),whiten=True,svd_solver='randomized',random_state=0).fit(AT);T64=tp.transform(AT);V64=tp.transform(BT);fd={'fold':int(of),'held_groups':sorted(set(g[te].tolist())),'keep_floor':keep_floor,'recipes':{}}
  for d in DIMS:
   # M2D-PCA control from the same 128d label-free basis: take first d axes.
   Ftr=np.c_[pl[tr],A128[:,:d]];_,C,th,im,ia=pref(Ftr,y[tr],g[tr],keep_floor);head=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(Ftr,y[tr]);pr=head.predict_proba(np.c_[pl[te],B128[:,:d]])[:,1];n=f'p5_plus_m2dpca{d}';prob[n][te]=pr;pred[n][te]=pr>=th;fd['recipes'][n]={'C':C,'threshold':th,'inner':im,'inner_auc':ia,'test':rates(y[te],pred[n][te])}
   # Cross-modal PLS uses only paired M2D/OpenFLAM embeddings, no preference label.
   pls=PLSRegression(n_components=d,scale=False,max_iter=1000,tol=1e-7).fit(A128,T64);Ztr=pls.transform(A128);Zte=pls.transform(B128);Ftr=np.c_[pl[tr],Ztr];_,C,th,im,ia=pref(Ftr,y[tr],g[tr],keep_floor);head=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(Ftr,y[tr]);pr=head.predict_proba(np.c_[pl[te],Zte])[:,1];n=f'p5_plus_pls{d}';prob[n][te]=pr;pred[n][te]=pr>=th
   # Held-out cross-modal predictability diagnostic from PLS prediction of teacher PCA64.
   q=pls.predict(B128);mse=float(np.mean((q-V64)**2));den=float(np.mean((V64-T64.mean(0))**2));fd['recipes'][n]={'C':C,'threshold':th,'inner':im,'inner_auc':ia,'teacher64_pred_r2':1-mse/max(den,1e-12),'test':rates(y[te],pred[n][te])}
  fr.append(fd);print('FOLD',of,json.dumps(fd,ensure_ascii=False),flush=True)
 bm=rates(y,base);bm.update(macro(g,y,base));out={'schema':'asmr_nextgen_p15_crossmodal_pls_shared_semantics_nested_v1','authority':'OUTER_ALBUM_FOLD_HELDOUT; PLS FITS PAIRED EMBEDDINGS ONLY ON OUTER TRAIN; PREFERENCE HEAD INNER GROUPCV','matched_rows':len(y),'p5':bm,'recipes':{},'folds':fr,'elapsed_s':time.time()-t0}
 for n in names:
  mm=rates(y,pred[n]);mm['auc']=float(roc_auc_score(y,prob[n]));mm.update(macro(g,y,pred[n]));mm['delta_accuracy']=mm['accuracy']-bm['accuracy'];mm['delta_keep']=mm['keep_recall']-bm['keep_recall'];mm['delta_delete']=mm['delete_recall']-bm['delete_recall'];out['recipes'][n]=mm;print(n,json.dumps({k:v for k,v in mm.items() if k!='groups'},ensure_ascii=False),flush=True)
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('SAVED',OUT,flush=True)
if __name__=='__main__':main()
