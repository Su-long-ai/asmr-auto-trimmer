from __future__ import annotations
import json, pathlib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT=pathlib.Path(__file__).resolve().parents[2]
TRAIN=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\openflam_exact12_center10_v1.npz')
META=TRAIN.with_suffix('.json')
AB=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\openflam_RJ343_AB_holdout_v1.npz')
P5=ROOT/'research'/'nextgen_p5'/'dense_boundary_oof_curves_v1.json'
OUT=ROOT/'research'/'nextgen_p14'/'RJ343_AB_openflam_frozenhead_holdout_v1.json'
PCS=(8,16,32);CS=(.01,.03,.1,.3,1.)

def rates(y,p):
 y=np.asarray(y,int);p=np.asarray(p,bool)
 return {'accuracy':float(np.mean(p==y)),'keep_recall':float(np.mean(p[y==1])) if np.any(y==1) else None,'delete_recall':float(np.mean(~p[y==0])) if np.any(y==0) else None}
def choose(y,p,min_keep=.92):
 best=None
 for t in np.linspace(.05,.95,181):
  m=rates(y,p>=t);ok=m['keep_recall']>=min_keep;key=(1 if ok else 0,m['accuracy'],m['delete_recall'],-abs(t-.5))
  if best is None or key>best[0]:best=(key,float(t),m)
 return best[1],best[2]
def p5frac(meta):
 d=json.load(open(P5,encoding='utf-8'));rec={r['source']:r for r in d['source_records']};o=[]
 for r in meta:
  a=float(r['start_s']);b=float(r['end_s']);k=sum(max(0.,min(b,float(z))-max(a,float(x))) for x,z in rec[r['source']]['coarse_keep']);o.append(np.clip(k/(b-a),0,1))
 return np.asarray(o,float)
def basic(S):
 S=S.astype(np.float32);return np.concatenate([S.mean(1),S.std(1),np.abs(np.diff(S,axis=1)).mean(1)],axis=1).astype(np.float32)
def main():
 z=np.load(TRAIN,allow_pickle=True);S=z['local'];y=z['y'].astype(int);g=z['groups'].astype(str);meta=json.load(open(META,encoding='utf-8'))['rows_meta'];X=basic(S);pf=p5frac(meta);pp=np.clip(.02+.96*pf,1e-5,1-1e-5);lp=np.log(pp/(1-pp))
 cv=GroupKFold(n_splits=5);best=None;grid=[]
 for pc in PCS:
  oofs={C:np.full(len(y),np.nan) for C in CS}
  for tr,va in cv.split(np.zeros(len(y)),y,g):
   sc=StandardScaler().fit(X[tr]);A=sc.transform(X[tr]);B=sc.transform(X[va]);pca=PCA(n_components=min(pc,len(tr)-1,X.shape[1]),whiten=True,svd_solver='randomized',random_state=0).fit(A);A=pca.transform(A);B=pca.transform(B);A=np.concatenate([lp[tr,None],A],1);B=np.concatenate([lp[va,None],B],1)
   for C in CS:
    m=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(A,y[tr]);oofs[C][va]=m.predict_proba(B)[:,1]
  for C,pr in oofs.items():
   th,mm=choose(y,pr,.92);auc=float(roc_auc_score(y,pr));key=(1 if mm['keep_recall']>=.92 else 0,mm['accuracy'],mm['delete_recall'],auc,-pc,-abs(np.log10(C)-np.log10(.03)));diag={'pca':pc,'C':C,'threshold':th,'cv_metrics':mm,'cv_auc':auc}
   grid.append(diag)
   if best is None or key>best[0]:best=(key,diag)
 diag=best[1];pc=diag['pca'];C=diag['C'];th=diag['threshold']
 sc=StandardScaler().fit(X);A=sc.transform(X);pca=PCA(n_components=pc,whiten=True,svd_solver='randomized',random_state=0).fit(A);A=pca.transform(A);A=np.concatenate([lp[:,None],A],1);m=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(A,y)
 abz=np.load(AB); names=['A','B']; clips=[]
 source=r'D:\ASMR\RJ343489\03 左耳.wav'; ranges={'A':(1434.967741935484,1446.967741935484),'B':(1524.0,1536.0)};p5d=json.load(open(P5,encoding='utf-8'));rec=next(r for r in p5d['source_records'] if r['source']==source)
 for name in names:
  xb=basic(abz[name][None]);xb=pca.transform(sc.transform(xb));a,b=ranges[name];frac=sum(max(0.,min(b,float(z))-max(a,float(x))) for x,z in rec['coarse_keep'])/(b-a);p=np.clip(.02+.96*frac,1e-5,1-1e-5);l=np.log(p/(1-p));xb=np.concatenate([np.array([[l]]),xb],1);prob=float(m.predict_proba(xb)[0,1]);clips.append({'clip':name,'start_s':a,'end_s':b,'p5_keep_fraction':float(frac),'frozen_model_probability':prob,'frozen_threshold':float(th),'prediction':'KEEP' if prob>=th else 'DELETE'})
 out={'schema':'asmr_nextgen_p14_RJ343_AB_openflam_frozenhead_holdout_v1','authority':'FROZEN_ON_OLD_251_BEFORE_READING_AB_LABELS','model_selection':diag,'clips':clips,'note':'No A/B human labels are loaded or used by this script.'};OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
