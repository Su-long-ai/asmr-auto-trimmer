from __future__ import annotations
import json,math,time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
FEAT=Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\asmr_sed_exact12_features_v1.npz')
META=Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\asmr_sed_exact12_features_v1.json')
P5=ROOT/'research'/'nextgen_p5'/'dense_boundary_oof_curves_v1.json'
OUT=ROOT/'research'/'nextgen_p11'/'p5_asmrsed_real8_fusion_exact12_v1.json'
Cs=(1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,.1,.3,1.)

def rates(y,p):
 y=np.asarray(y,int);p=np.asarray(p,bool)
 return {'accuracy':float(np.mean(p==y)),'keep_recall':float(np.mean(p[y==1])) if np.any(y==1) else None,'delete_recall':float(np.mean(~p[y==0])) if np.any(y==0) else None,'tp':int(np.sum(p&(y==1))),'tn':int(np.sum((~p)&(y==0))),'fp':int(np.sum(p&(y==0))),'fn':int(np.sum((~p)&(y==1)))}
def choose(y,p,min_keep=.92):
 best=None
 for t in np.linspace(.05,.95,181):
  m=rates(y,p>=t); feasible=m['keep_recall']>=min_keep;key=(1 if feasible else 0,m['accuracy'],m['delete_recall'],-abs(t-.5))
  if best is None or key>best[0]:best=(key,float(t),m)
 return best[1],best[2]
def macro(groups,y,p):
 by={}
 for g in sorted(set(groups)):
  m=groups==g;by[g]=rates(y[m],p[m])
 ks=[(g,v['keep_recall']) for g,v in by.items() if v['keep_recall'] is not None];ds=[v['delete_recall'] for v in by.values() if v['delete_recall'] is not None];q=max(1,math.ceil(len(ks)*.25));wk=sorted(ks,key=lambda z:z[1])[:q]
 return {'album_equal_accuracy':float(np.mean([v['accuracy'] for v in by.values()])), 'album_equal_keep_recall':float(np.mean([v for _,v in ks])), 'album_equal_delete_recall':float(np.mean(ds)), 'worst_keep_quartile_recall':float(np.mean([v for _,v in wk])), 'worst_keep_groups':wk,'groups':by}
def p5frac(meta):
 d=json.load(open(P5,encoding='utf-8'));rec={r['source']:r for r in d['source_records']};o=[]
 for r in meta:
  a=float(r['start_s']);b=float(r['end_s']);k=sum(max(0.,min(b,float(z))-max(a,float(x))) for x,z in rec[r['source']]['coarse_keep']);o.append(np.clip(k/(b-a),0,1))
 return np.asarray(o,float)
def main():
 t0=time.time();z=np.load(FEAT,allow_pickle=True);P=z['probs'].astype(np.float32)[:,:,:8];y=z['y'].astype(int);groups=z['groups'].astype(str);ids=z['ids'].astype(str);meta=json.load(open(META,encoding='utf-8'))['rows_meta']; assert len(meta)==len(y)
 # generic fixed statistics, chosen before seeing current A/B labels
 E=np.concatenate([P.mean(1),P.std(1),P.max(1),np.quantile(P,.90,axis=1),np.quantile(P,.99,axis=1),(P>.5).mean(1)],axis=1)
 pf=p5frac(meta);pp=np.clip(.02+.96*pf,1e-5,1-1e-5);lp=np.log(pp/(1-pp))[:,None]
 recipes={'p5_only':lp,'p5_plus_asmrsed_real8':np.concatenate([lp,E],axis=1),'asmrsed_real8_only':E}
 outer=GroupKFold(n_splits=5);oofs={k:np.full(len(y),np.nan) for k in recipes};preds={k:np.zeros(len(y),bool) for k in recipes};folds=[]
 for fi,(tr,te) in enumerate(outer.split(np.zeros(len(y)),y,groups)):
  fd={'fold':fi,'held_groups':sorted(set(groups[te].tolist())),'recipes':{}};yt=y[tr];gt=groups[tr]
  for name,X in recipes.items():
   best=None;inner=GroupKFold(n_splits=4)
   for C in Cs:
    ip=np.full(len(tr),np.nan)
    for itr,iva in inner.split(np.zeros(len(tr)),yt,gt):
     sc=StandardScaler();A=sc.fit_transform(X[tr][itr]);B=sc.transform(X[tr][iva]);m=LogisticRegression(C=C,max_iter=4000,solver='liblinear');m.fit(A,yt[itr]);ip[iva]=m.predict_proba(B)[:,1]
    th,mm=choose(yt,ip,.92);auc=float(roc_auc_score(yt,ip));key=(1 if mm['keep_recall']>=.92 else 0,mm['accuracy'],mm['delete_recall'],auc)
    if best is None or key>best[0]:best=(key,C,th,mm,auc)
   _,C,th,im,ia=best;sc=StandardScaler();A=sc.fit_transform(X[tr]);B=sc.transform(X[te]);m=LogisticRegression(C=C,max_iter=4000,solver='liblinear');m.fit(A,y[tr]);pr=m.predict_proba(B)[:,1];oofs[name][te]=pr;preds[name][te]=pr>=th;fd['recipes'][name]={'C':C,'threshold':th,'inner':im,'inner_auc':ia,'test':rates(y[te],preds[name][te])}
  folds.append(fd);print('FOLD',fi,json.dumps(fd,ensure_ascii=False),flush=True)
 base=pf>=.5;bm=rates(y,base);bm.update(macro(groups,y,base));out={'schema':'asmr_nextgen_p11_p5_asmrsed_real8_fusion_exact12_v1','authority':'STRICT_NESTED_ALBUM_GROUP_SCREEN; CURRENT_A_B_LABELS_EXCLUDED','n':len(y),'baseline_p5':bm,'recipes':{},'folds':folds,'elapsed_s':time.time()-t0}
 for name in recipes:
  m=rates(y,preds[name]);m['auc']=float(roc_auc_score(y,oofs[name]));m.update(macro(groups,y,preds[name]));out['recipes'][name]=m;print(name,json.dumps({k:v for k,v in m.items() if k!='groups'},ensure_ascii=False),flush=True)
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('SAVED',OUT,flush=True)
if __name__=='__main__':main()
