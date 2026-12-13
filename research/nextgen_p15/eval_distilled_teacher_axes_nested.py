from __future__ import annotations
import json,pathlib,math,time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

ROOT=pathlib.Path(__file__).resolve().parents[2]
M2D=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz'
OF=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\openflam_exact12_center10_v1.npz')
P5=ROOT/'research'/'nextgen_p5'/'dense_boundary_oof_curves_v1.json'
OUT=ROOT/'research'/'nextgen_p15'/'distilled_openflam_semantic_axes_nested_oof_v1.json'
DIMS=(8,16); C_GRID=(.01,.03,.1,.3,1.); RIDGE_ALPHA=100.

def teacher_basic(S):
 S=S.astype(np.float32);return np.concatenate([S.mean(1),S.std(1),np.abs(np.diff(S,axis=1)).mean(1)],1).astype(np.float32)
def logit01(p):p=np.clip(np.asarray(p,float),1e-5,1-1e-5);return np.log(p/(1-p))
def rates(y,p):
 y=np.asarray(y,int);p=np.asarray(p,bool);return {'accuracy':float(np.mean(p==y)),'keep_recall':float(np.mean(p[y==1])) if np.any(y==1) else None,'delete_recall':float(np.mean(~p[y==0])) if np.any(y==0) else None,'tp':int(np.sum(p&(y==1))),'tn':int(np.sum((~p)&(y==0))),'fp':int(np.sum(p&(y==0))),'fn':int(np.sum((~p)&(y==1)))}
def macro(g,y,p):
 by={}
 for gg in sorted(set(g.tolist())):
  q=g==gg;by[gg]=rates(y[q],p[q])
 ks=[v['keep_recall'] for v in by.values() if v['keep_recall'] is not None];ds=[v['delete_recall'] for v in by.values() if v['delete_recall'] is not None];qn=max(1,math.ceil(len(ks)*.25));wk=sorted(ks)[:qn]
 return {'album_equal_accuracy':float(np.mean([v['accuracy'] for v in by.values()])), 'album_equal_keep_recall':float(np.mean(ks)), 'album_equal_delete_recall':float(np.mean(ds)), 'worst_keep_quartile_recall':float(np.mean(wk)), 'keep_groups_below_0_80':int(sum(v<.8 for v in ks)), 'groups':by}
def choose(y,p,min_keep):
 best=None
 for t in np.linspace(.05,.95,181):
  m=rates(y,p>=t);ok=m['keep_recall'] is not None and m['keep_recall']+1e-12>=min_keep;key=(1 if ok else 0,m['accuracy'],m['delete_recall'] if m['delete_recall'] is not None else -1,-abs(t-.5))
  if best is None or key>best[0]:best=(key,float(t),m)
 return best[1],best[2]
def p5_fraction(sources,starts,ends):
 d=json.load(open(P5,encoding='utf-8'));rec={r['source']:r for r in d['source_records']};o=[]
 for s,a,b in zip(sources,starts,ends):
  k=sum(max(0.,min(float(b),float(z))-max(float(a),float(x))) for x,z in rec[s]['coarse_keep']);o.append(np.clip(k/(float(b)-float(a)),0,1))
 return np.asarray(o,float)
def align():
 m=np.load(M2D,allow_pickle=True);o=np.load(OF,allow_pickle=True);mi={x:i for i,x in enumerate(m['label_id'].astype(str))};pairs=[(mi[x],j,x) for j,x in enumerate(o['ids'].astype(str)) if x in mi];ii=np.array([a for a,b,x in pairs]);jj=np.array([b for a,b,x in pairs]);return m,o,ii,jj,np.array([x for a,b,x in pairs])
def pref_oof(F,y,g,min_keep):
 cv=GroupKFold(n_splits=4);best=None
 for C in C_GRID:
  pr=np.full(len(y),np.nan)
  for tr,va in cv.split(np.zeros(len(y)),y,g):
   model=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(F[tr],y[tr]);pr[va]=model.predict_proba(F[va])[:,1]
  th,m=choose(y,pr,min_keep);auc=float(roc_auc_score(y,pr));key=(1 if m['keep_recall']+1e-12>=min_keep else 0,m['accuracy'],m['delete_recall'],auc,-abs(np.log10(C)-np.log10(.03)))
  if best is None or key>best[0]:best=(key,C,th,m,auc)
 return best

def main():
 t0=time.time();m,o,ii,jj,ids=align();X=m['X'][ii].astype(np.float32);T=teacher_basic(o['local'][jj]);y=m['y'][ii].astype(int);g=m['group'][ii].astype(str);fold=m['fold'][ii].astype(int);src=m['source'][ii].astype(str);st=m['start'][ii].astype(float);en=m['end'][ii].astype(float);pf=p5_fraction(src,st,en);pl=logit01(np.clip(.02+.96*pf,1e-5,1-1e-5));direct=pf>=.5
 recipes=['p5_plus_m2dpca8','p5_plus_m2dpca16','p5_plus_distilled8','p5_plus_distilled16','p5_plus_true_teacher8']
 pred={k:np.zeros(len(y),bool) for k in recipes};prob={k:np.full(len(y),np.nan) for k in recipes};folds=[]
 for of in sorted(set(fold.tolist())):
  tr=np.where(fold!=of)[0];te=np.where(fold==of)[0];base_tr=rates(y[tr],direct[tr]);min_keep=max(.92,base_tr['keep_recall'])
  # Fixed outer-train student basis; label-free.
  sx=StandardScaler().fit(X[tr]);AX=sx.transform(X[tr]);BX=sx.transform(X[te]);xp=PCA(n_components=min(128,len(tr)-1,X.shape[1]),whiten=True,svd_solver='randomized',random_state=0).fit(AX);A128=xp.transform(AX);B128=xp.transform(BX)
  # Direct low-dimensional M2D control: own PCA to d dims, same preference-head selection.
  foldrec={'fold':int(of),'held_groups':sorted(set(g[te].tolist())),'min_keep_train':min_keep,'recipes':{}}
  for d in DIMS:
   pca=PCA(n_components=d,whiten=True,svd_solver='randomized',random_state=100+d).fit(AX);Atr=pca.transform(AX);Bte=pca.transform(BX);Ftr=np.c_[pl[tr],Atr]
   _,C,th,im,ia=pref_oof(Ftr,y[tr],g[tr],min_keep);head=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(Ftr,y[tr]);pr=head.predict_proba(np.c_[pl[te],Bte])[:,1];name=f'p5_plus_m2dpca{d}';prob[name][te]=pr;pred[name][te]=pr>=th;foldrec['recipes'][name]={'C':C,'threshold':th,'inner':im,'inner_auc':ia,'test':rates(y[te],pred[name][te])}
  # Teacher basis is fitted only on outer train and stays fixed across inner student cross-fit.
  ts=StandardScaler().fit(T[tr]);TT=ts.transform(T[tr]);TV=ts.transform(T[te]);tp=PCA(n_components=16,whiten=False,svd_solver='randomized',random_state=0).fit(TT);Ztr=tp.transform(TT);Zte=tp.transform(TV)
  # Student distillation train coordinates are group-cross-fitted to avoid in-sample teacher reconstruction optimism.
  icv=GroupKFold(n_splits=4);Qtr=np.full((len(tr),16),np.nan,np.float32)
  for itr,iva in icv.split(np.zeros(len(tr)),None,g[tr]):
   reg=Ridge(alpha=RIDGE_ALPHA).fit(A128[itr],Ztr[itr]);Qtr[iva]=reg.predict(A128[iva])
  reg=Ridge(alpha=RIDGE_ALPHA).fit(A128,Ztr);Qte=reg.predict(B128)
  assert np.isfinite(Qtr).all()
  for d in DIMS:
   Ftr=np.c_[pl[tr],Qtr[:,:d]];_,C,th,im,ia=pref_oof(Ftr,y[tr],g[tr],min_keep);head=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(Ftr,y[tr]);pr=head.predict_proba(np.c_[pl[te],Qte[:,:d]])[:,1];name=f'p5_plus_distilled{d}';prob[name][te]=pr;pred[name][te]=pr>=th
   # diagnostic teacher prediction quality on outer test
   mse=float(np.mean((Qte[:,:d]-Zte[:,:d])**2));den=float(np.mean((Zte[:,:d]-Ztr[:,:d].mean(0))**2));r2=1-mse/max(den,1e-12)
   foldrec['recipes'][name]={'C':C,'threshold':th,'inner':im,'inner_auc':ia,'teacher_pred_r2':r2,'test':rates(y[te],pred[name][te])}
  # True-teacher upper bound, d=8 only; same heldout preference protocol.
  Ftr=np.c_[pl[tr],Ztr[:,:8]];_,C,th,im,ia=pref_oof(Ftr,y[tr],g[tr],min_keep);head=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(Ftr,y[tr]);pr=head.predict_proba(np.c_[pl[te],Zte[:,:8]])[:,1];name='p5_plus_true_teacher8';prob[name][te]=pr;pred[name][te]=pr>=th;foldrec['recipes'][name]={'C':C,'threshold':th,'inner':im,'inner_auc':ia,'test':rates(y[te],pred[name][te])}
  folds.append(foldrec);print('FOLD',of,json.dumps(foldrec,ensure_ascii=False),flush=True)
 bm=rates(y,direct);bm.update(macro(g,y,direct));out={'schema':'asmr_nextgen_p15_distilled_openflam_semantic_axes_nested_oof_v1','authority':'OUTER_ALBUM_FOLD_HELDOUT; STUDENT_DISTILLATION_CROSSFIT_WITHIN_TRAIN; TEACHER_TRANSFORMS_FIT_TRAIN_ONLY','matched_rows':len(y),'groups':len(set(g.tolist())),'p5_direct':bm,'ridge_alpha':RIDGE_ALPHA,'recipes':{},'folds':folds,'elapsed_s':time.time()-t0}
 for name in recipes:
  mm=rates(y,pred[name]);mm['auc']=float(roc_auc_score(y,prob[name]));mm.update(macro(g,y,pred[name]));mm['delta_accuracy_vs_p5']=mm['accuracy']-bm['accuracy'];mm['delta_keep_vs_p5']=mm['keep_recall']-bm['keep_recall'];mm['delta_delete_vs_p5']=mm['delete_recall']-bm['delete_recall'];out['recipes'][name]=mm;print(name,json.dumps({k:v for k,v in mm.items() if k!='groups'},ensure_ascii=False),flush=True)
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('SAVED',OUT,flush=True)
if __name__=='__main__':main()
