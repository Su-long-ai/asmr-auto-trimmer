from __future__ import annotations
import json,pathlib,math,time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

ROOT=pathlib.Path('.').resolve()
PAIRX=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\m2d_p5_candidate_band_stride5_v1.npz')
PAIRT=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\openflam_p5_candidate_band_stride5_v1.npz')
EX=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\m2d_exact12_all251_v1.npz')
EOT=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\openflam_exact12_center10_v1.npz')
P5=ROOT/'research'/'nextgen_p5'/'dense_boundary_oof_curves_v1.json'
OUT=ROOT/'research'/'nextgen_p17'/'large_unlabeled_distilled_teacher_exact12_groupbalanced_v1.json'
ALPHAS=(10.,100.,1000.);CS=(.01,.03,.1,.3,1.)

def teacher_basic(S):
 S=S.astype(np.float32);return np.concatenate([S.mean(1),S.std(1),np.abs(np.diff(S,axis=1)).mean(1)],1).astype(np.float32)
def logit(p):p=np.clip(np.asarray(p,float),1e-6,1-1e-6);return np.log(p/(1-p))
def rates(y,p):
 y=np.asarray(y,int);p=np.asarray(p,bool);return {'accuracy':float(np.mean(y==p)),'keep_recall':float(np.mean(p[y==1])) if np.any(y==1) else None,'delete_recall':float(np.mean(~p[y==0])) if np.any(y==0) else None,'tp':int(np.sum(p&(y==1))),'tn':int(np.sum((~p)&(y==0))),'fp':int(np.sum(p&(y==0))),'fn':int(np.sum((~p)&(y==1)))}
def macro(g,y,p):
 by={}
 for gg in sorted(set(g.tolist())):
  q=g==gg;by[gg]=rates(y[q],p[q])
 ks=[(gg,v['keep_recall']) for gg,v in by.items() if v['keep_recall'] is not None];ds=[v['delete_recall'] for v in by.values() if v['delete_recall'] is not None];qn=max(1,math.ceil(len(ks)*.25));wk=sorted(ks,key=lambda z:z[1])[:qn]
 return {'album_equal_accuracy':float(np.mean([v['accuracy'] for v in by.values()])), 'album_equal_keep_recall':float(np.mean([v for _,v in ks])), 'album_equal_delete_recall':float(np.mean(ds)), 'worst_keep_quartile_recall':float(np.mean([v for _,v in wk])), 'worst_keep_groups':wk,'keep_groups_below_0_80':int(sum(v<.8 for _,v in ks)),'groups':by}
def choose(y,p,keep_floor):
 best=None
 for t in np.linspace(.05,.95,181):
  m=rates(y,p>=t);safe=m['keep_recall'] is not None and m['keep_recall']+1e-12>=keep_floor;key=(1 if safe else 0,m['accuracy'],m['delete_recall'] if m['delete_recall'] is not None else -1,-abs(t-.5))
  if best is None or key>best[0]:best=(key,float(t),m)
 return best[1],best[2]
def pref_inner(F,y,g,keep_floor):
 cv=GroupKFold(n_splits=4);best=None
 for C in CS:
  pr=np.full(len(y),np.nan)
  for tr,va in cv.split(np.zeros(len(y)),y,g):
   m=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(F[tr],y[tr]);pr[va]=m.predict_proba(F[va])[:,1]
  th,met=choose(y,pr,keep_floor);auc=float(roc_auc_score(y,pr));key=(1 if met['keep_recall']+1e-12>=keep_floor else 0,met['accuracy'],met['delete_recall'],auc,-abs(np.log10(C)-np.log10(.03)))
  if best is None or key>best[0]:best=(key,C,th,met,auc)
 return best
def p5frac(src,st,en):
 d=json.load(open(P5,encoding='utf-8'));rec={r['source']:r for r in d['source_records']};o=[]
 for s,a,b in zip(src,st,en):o.append(sum(max(0.,min(b,float(z))-max(a,float(x))) for x,z in rec[s]['coarse_keep'])/(b-a))
 return np.asarray(o,float)
def select_ridge(A,Z,g):
 cv=GroupKFold(n_splits=4);best=None
 for al in ALPHAS:
  sq=var=0.;cs=[]
  for tr,va in cv.split(np.zeros(len(A)),None,g):
   m=Ridge(alpha=al).fit(A[tr],Z[tr]);q=m.predict(A[va]);zz=Z[va];sq+=float(np.sum((q-zz)**2));var+=float(np.sum((zz-zz.mean(0))**2));cs += [float(np.corrcoef(q[:,k],zz[:,k])[0,1]) for k in range(Z.shape[1]) if np.std(q[:,k])>1e-8 and np.std(zz[:,k])>1e-8]
  key=(1-sq/max(var,1e-12),float(np.mean(cs)),-al)
  if best is None or key>best[0]:best=(key,al)
 return best[1]
def main():
 t0=time.time();px=np.load(PAIRX,allow_pickle=True);pt=np.load(PAIRT,allow_pickle=True);ez=np.load(EX,allow_pickle=True);ot=np.load(EOT,allow_pickle=True)
 Xp=px['X'].astype(np.float32);Tp=pt['features'].astype(np.float32);gp=px['groups'].astype(str);Xe=ez['X'].astype(np.float32);y=ez['y'].astype(int);g=ez['groups'].astype(str);src=ez['sources'].astype(str);st=ez['starts'].astype(float);en=ez['ends'].astype(float);Te=teacher_basic(ot['local']);assert np.array_equal(g,ot['groups'].astype(str));pf=p5frac(src,st,en);pl=logit(np.clip(.02+.96*pf,1e-6,1-1e-6));base=pf>=.5
 recipes=['p5_plus_distilled8_large','p5_plus_m2dpca8_large','p5_plus_true_teacher8_large'];pred={n:np.zeros(len(y),bool) for n in recipes};prob={n:np.full(len(y),np.nan) for n in recipes};outer=GroupKFold(n_splits=5);folds=[]
 for fi,(tr,te) in enumerate(outer.split(np.zeros(len(y)),y,g)):
  held=set(g[te].tolist());ptr=~np.isin(gp,list(held));assert not any(x in held for x in gp[ptr]);keep_floor=rates(y[tr],base[tr])['keep_recall']
  # fit label-free paired transforms only on candidate windows from non-held groups
  ts=StandardScaler().fit(Tp[ptr]);TT=ts.transform(Tp[ptr]);tpca=PCA(n_components=8,svd_solver='randomized',random_state=0).fit(TT);Zp=tpca.transform(TT)
  xs=StandardScaler().fit(Xp[ptr]);AX=xs.transform(Xp[ptr]);xpca=PCA(n_components=128,whiten=True,svd_solver='randomized',random_state=0).fit(AX);Ap=xpca.transform(AX);alpha=10.0
  gptr=gp[ptr]; counts={gg:int(np.sum(gptr==gg)) for gg in set(gptr.tolist())}; sw=np.array([1.0/counts[gg] for gg in gptr],float); sw*=len(sw)/sw.sum(); ridge=Ridge(alpha=alpha).fit(Ap,Zp,sample_weight=sw)
  # exact rows inherit the frozen student + control basis; no OpenFLAM needed for student features
  E128=xpca.transform(xs.transform(Xe));Q=ridge.predict(E128);M8=E128[:,:8]
  # true teacher upper bound uses same paired-corpus teacher scaler/PCA, transform exact teacher only for research benchmark
  ZE=tpca.transform(ts.transform(Te))
  fd={'fold':fi,'held_groups':sorted(held),'paired_train_n':int(ptr.sum()),'ridge_alpha':float(alpha),'distill_weighting':'equal total weight per training album group','keep_floor_train':keep_floor,'teacher_explained8':float(tpca.explained_variance_ratio_.sum()),'recipes':{}}
  for name,Fall in [('p5_plus_distilled8_large',Q),('p5_plus_m2dpca8_large',M8),('p5_plus_true_teacher8_large',ZE)]:
   Ftr=np.c_[pl[tr],Fall[tr]];_,C,th,im,ia=pref_inner(Ftr,y[tr],g[tr],keep_floor);head=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(Ftr,y[tr]);pr=head.predict_proba(np.c_[pl[te],Fall[te]])[:,1];prob[name][te]=pr;pred[name][te]=pr>=th;fd['recipes'][name]={'C':float(C),'threshold':float(th),'inner':im,'inner_auc':float(ia),'held':rates(y[te],pred[name][te])}
  # student fidelity to teacher axes on exact held group; research-only diagnostic
  mse=float(np.mean((Q[te]-ZE[te])**2));den=float(np.mean((ZE[te]-Zp.mean(0))**2));cs=[float(np.corrcoef(Q[te,k],ZE[te,k])[0,1]) for k in range(8) if np.std(Q[te,k])>1e-8 and np.std(ZE[te,k])>1e-8];fd['student_teacher_exact_held']={'r2':1-mse/max(den,1e-12),'corr_mean':float(np.mean(cs)) if cs else None};folds.append(fd);print('FOLD',fi,json.dumps(fd,ensure_ascii=False),flush=True)
 bm=rates(y,base);bm.update(macro(g,y,base));out={'schema':'asmr_nextgen_p17_large_unlabeled_distilled_teacher_exact12_groupbalanced_v1','authority':'EXACT OUTER ALBUM GROUP HELDOUT; PAIRED TEACHER-STUDENT PRETRAINING EXCLUDES HELD GROUPS; PREFERENCE HEAD INNER GROUPCV','rows_exact':len(y),'rows_paired':len(Xp),'p5':bm,'recipes':{},'folds':folds,'elapsed_s':time.time()-t0}
 for n in recipes:
  m=rates(y,pred[n]);m['auc']=float(roc_auc_score(y,prob[n]));m.update(macro(g,y,pred[n]));m['delta_accuracy']=m['accuracy']-bm['accuracy'];m['delta_keep']=m['keep_recall']-bm['keep_recall'];m['delta_delete']=m['delete_recall']-bm['delete_recall'];out['recipes'][n]=m;print(n,json.dumps({k:v for k,v in m.items() if k!='groups'},ensure_ascii=False),flush=True)
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('SAVED',OUT,'elapsed',round(out['elapsed_s'],1),flush=True)
if __name__=='__main__':main()
