from __future__ import annotations
import json, math, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

FEAT=Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\m2d_strong_stereo_event_relation_exact12_v1.npz')
META=FEAT.with_suffix('.json')
P5=Path(__file__).resolve().parents[1]/'nextgen_p5'/'dense_boundary_oof_curves_v1.json'
OUT=Path(__file__).with_name('m2d_strong_stereo_event_relation_nested_groupcv_v1.json')
K=447

def rates(y,pred):
 y=np.asarray(y,int); pred=np.asarray(pred,bool)
 return {'accuracy':float(np.mean(pred==y)), 'keep_recall':float(np.mean(pred[y==1])) if np.any(y==1) else None, 'delete_recall':float(np.mean(~pred[y==0])) if np.any(y==0) else None, 'tp':int(np.sum(pred&(y==1))), 'tn':int(np.sum((~pred)&(y==0))), 'fp':int(np.sum(pred&(y==0))), 'fn':int(np.sum((~pred)&(y==1)))}

def choose_threshold(y,p):
 best=None
 for t in np.linspace(.10,.90,81):
  m=rates(y,p>=t); feasible=m['keep_recall'] is not None and m['keep_recall']>=.90
  key=(1 if feasible else 0,m['accuracy'],m['delete_recall'] if m['delete_recall'] is not None else -1,-abs(t-.5))
  if best is None or key>best[0]: best=(key,float(t),m)
 return best[1],best[2]

def macro_tail(groups,y,pred):
 by={}
 for g in sorted(set(groups)):
  m=np.asarray(groups)==g; by[str(g)]=rates(y[m],pred[m])
 keep=[(g,m) for g,m in by.items() if m['keep_recall'] is not None]; delete=[(g,m) for g,m in by.items() if m['delete_recall'] is not None]
 q=max(1,math.ceil(len(keep)*.25)); wk=sorted(keep,key=lambda z:z[1]['keep_recall'])[:q]
 return {'album_equal_accuracy':float(np.mean([m['accuracy'] for m in by.values()])), 'album_equal_keep_recall':float(np.mean([m['keep_recall'] for _,m in keep])), 'album_equal_delete_recall':float(np.mean([m['delete_recall'] for _,m in delete])), 'worst_keep_quartile_recall':float(np.mean([m['keep_recall'] for _,m in wk])), 'worst_keep_quartile_groups':[g for g,_ in wk], 'keep_groups_below_0_80':int(sum(m['keep_recall']<.8 for _,m in keep)), 'groups':by}

def p5_baseline(meta):
 d=json.loads(P5.read_text(encoding='utf-8')); rec={x['source']:x for x in d['source_records']}; frac=[]
 for r in meta:
  a=float(r['start_s']); b=float(r['end_s']); spans=rec[r['source']]['coarse_keep']; kept=sum(max(0.,min(b,float(z))-max(a,float(x))) for x,z in spans); frac.append(min(1.,max(0.,kept/(b-a))))
 return np.asarray(frac,float)

def main():
 t0=time.time(); z=np.load(FEAT,allow_pickle=True); meta=json.loads(META.read_text(encoding='utf-8'))['rows_meta']; F=z['event_relation'].astype(np.float64); y=z['y'].astype(int); groups=z['groups'].astype(str)
 recipes={'mean_relation':F[:,:3*K], 'mean_peak_relation':F[:,:6*K], 'all_relation':F}; Cs=(1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,.1)
 outer=GroupKFold(n_splits=5); oof=np.full(len(y),np.nan); pred=np.zeros(len(y),bool); folds=[]
 for fi,(tr,te) in enumerate(outer.split(np.zeros(len(y)),y,groups)):
  yt=y[tr]; gt=groups[tr]; best=None
  for name,X in recipes.items():
   inner_preds={C:np.full(len(tr),np.nan) for C in Cs}; inner=GroupKFold(n_splits=4)
   for itr,iva in inner.split(np.zeros(len(tr)),yt,gt):
    sc=StandardScaler(); A=sc.fit_transform(X[tr][itr]); B=sc.transform(X[tr][iva])
    for C in Cs:
     m=LogisticRegression(C=C,max_iter=3000,solver='liblinear',dual=True); m.fit(A,yt[itr]); inner_preds[C][iva]=m.predict_proba(B)[:,1]
   for C in Cs:
    ip=inner_preds[C]; t,mm=choose_threshold(yt,ip); auc=float(roc_auc_score(yt,ip)); feasible=mm['keep_recall']>=.90; key=(1 if feasible else 0,mm['accuracy'],mm['delete_recall'],auc)
    if best is None or key>best[0]: best=(key,name,C,t,mm,auc)
  _,name,C,t,im,ia=best; X=recipes[name]; sc=StandardScaler(); A=sc.fit_transform(X[tr]); B=sc.transform(X[te]); m=LogisticRegression(C=C,max_iter=3000,solver='liblinear',dual=True); m.fit(A,y[tr]); pp=m.predict_proba(B)[:,1]; oof[te]=pp; pred[te]=pp>=t
  f={'fold':fi,'test_groups':sorted(set(groups[te].tolist())),'selected':{'recipe':name,'C':C,'threshold':t,'inner_metrics':im,'inner_auc':ia},'test_metrics':rates(y[te],pred[te]),'n_test':len(te)}; folds.append(f); print('FOLD',fi,json.dumps(f,ensure_ascii=False),flush=True)
 cand=rates(y,pred); cand['auc']=float(roc_auc_score(y,oof)); cand.update(macro_tail(groups,y,pred))
 pf=p5_baseline(meta); bp=pf>=.5; p5m=rates(y,bp); p5m.update(macro_tail(groups,y,bp)); p5m['soft_accuracy']=float(np.mean(np.where(y==1,pf,1-pf))); p5m['soft_keep_recall']=float(np.mean(pf[y==1])); p5m['soft_delete_recall']=float(np.mean(1-pf[y==0]))
 out={'schema':'asmr_nextgen_p6_m2d_strong_stereo_event_relation_nested_groupcv_v1','authority':'RESEARCH_SCREEN_NO_PRODUCTION_CHANGE','representation':'M2D Strong independent L/R AudioSet-Strong event timelines; symmetric relation stats','head':'StandardScaler + L2 logistic; nested album-group CV','n':len(y),'keep':int(y.sum()),'delete':int((y==0).sum()),'groups':len(set(groups)),'candidate':cand,'p5_same_rows':p5m,'outer_folds':folds,'elapsed_s':time.time()-t0,'oof':[{'id':str(i),'group':str(g),'y':int(yy),'p_stereo_event':float(pp),'pred_stereo_event':bool(pr),'p5_keep_fraction':float(pf0)} for i,g,yy,pp,pr,pf0 in zip(z['ids'],groups,y,oof,pred,pf)]}
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8'); print('FINAL',json.dumps({'candidate':{k:v for k,v in cand.items() if k!='groups'},'p5_same_rows':{k:v for k,v in p5m.items() if k!='groups'},'elapsed_s':out['elapsed_s']},ensure_ascii=False),flush=True)
if __name__=='__main__': main()
