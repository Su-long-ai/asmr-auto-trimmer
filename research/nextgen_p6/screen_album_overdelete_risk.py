from __future__ import annotations
import json,sys,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr,pearsonr

ROOT=Path(__file__).resolve().parents[2]
for q in (ROOT/'research'/'nextgen_p0',ROOT/'research'/'nextgen_p2'):
    if str(q) not in sys.path:sys.path.insert(0,str(q))
from eval_dualhead_dp_oof import logit,mov
from segment_dp import select_segments
BASE=json.loads((ROOT/'research'/'nextgen_p6'/'album_generalization_baseline_v1.json').read_text(encoding='utf-8'))['all_album_groups']
LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack';INTERVAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines';OUT=ROOT/'research'/'nextgen_p6'/'album_overdelete_risk_oof_v1.json'
A=.15;B=.25;BIAS=.25;COST=4.;MIN=6.
def main():
 a=json.loads((LOCAL/'index.json').read_text(encoding='utf-8'));b=json.loads((INTERVAL/'index.json').read_text(encoding='utf-8'));bm={r['source']:r for r in b['rows']};by=defaultdict(list);fold={}
 for r in a['rows']:
  src=r['source'];g=r['group'];fold[g]=int(r['fold']);z1=np.load(LOCAL/r['file']);z2=np.load(INTERVAL/bm[src]['file']);c=z1['centers'].astype(float);p1=z1['p_keep'].astype(float);p2=z2['p_keep'].astype(float);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;l1=logit(p1);l2=logit(p2);con=l1-mov(l1,max(1,round(60/stride)));u=A*l1+(1-A)*l2+B*con+BIAS;seg=select_segments(u,frame_s=stride,segment_cost=COST,min_keep_s=MIN);keep_s=sum(bb-aa for aa,bb in seg);dur=float(z1['duration'])
  by[g].append({'u':u,'l1':l1,'l2':l2,'p1':p1,'p2':p2,'duration':dur,'keep_s':keep_s,'segments':len(seg)})
 groups=[g for g in sorted(by) if BASE[g]['keep_recall'] is not None]
 names=[];X=[];y=[];weights=[];folds=[]
 for g in groups:
  ds=by[g];u=np.concatenate([d['u'] for d in ds]);l1=np.concatenate([d['l1'] for d in ds]);l2=np.concatenate([d['l2'] for d in ds]);p1=np.concatenate([d['p1'] for d in ds]);p2=np.concatenate([d['p2'] for d in ds]);dur=sum(d['duration'] for d in ds);ks=sum(d['keep_s'] for d in ds);segs=sum(d['segments'] for d in ds)
  f=[len(ds),dur/3600,ks/max(dur,1),segs/max(dur/3600,1e-6),float(np.mean(np.abs(l1-l2))),float(np.mean((p1>=.5)!=(p2>=.5))),float(np.corrcoef(l1,l2)[0,1]) if np.std(l1)>0 and np.std(l2)>0 else 0.,float(np.mean(np.abs(u)<.5)),float(np.mean(np.abs(u)<1.0)),float(np.mean(u>0))]
  for arr in (u,l1,l2):
   f.extend([float(np.mean(arr)),float(np.std(arr))]+[float(np.quantile(arr,q)) for q in (.1,.25,.5,.75,.9)])
  names.append(g);X.append(f);y.append(float(BASE[g]['keep_recall']));weights.append(float(BASE[g]['keep_s']));folds.append(fold[g])
 X=np.array(X,float);y=np.array(y,float);weights=np.array(weights,float);folds=np.array(folds,int)
 alphas=(.01,.1,1.,10.,100.);pred=np.full(len(y),np.nan);chosen=[]
 for hold in sorted(set(folds.tolist())):
  tr=folds!=hold;te=folds==hold
  # inner leave-fold selection by weighted squared error; simple, small search
  best=None
  for alpha in alphas:
   errs=[]
   for inner in sorted(set(folds[tr].tolist())):
    itr=tr&(folds!=inner);iva=tr&(folds==inner)
    sc=StandardScaler();A0=sc.fit_transform(X[itr]);B0=sc.transform(X[iva]);m=Ridge(alpha=alpha);m.fit(A0,y[itr],sample_weight=np.sqrt(weights[itr]));pp=m.predict(B0);errs.append(float(np.average((pp-y[iva])**2,weights=weights[iva])))
   e=float(np.mean(errs));
   if best is None or e<best[0]:best=(e,alpha)
  alpha=best[1];sc=StandardScaler();A0=sc.fit_transform(X[tr]);B0=sc.transform(X[te]);m=Ridge(alpha=alpha);m.fit(A0,y[tr],sample_weight=np.sqrt(weights[tr]));pred[te]=m.predict(B0);chosen.append({'fold':int(hold),'alpha':alpha,'test_groups':[names[i] for i in np.where(te)[0]]})
 risk=1-pred;bad=(y<.8).astype(int);auc=float(roc_auc_score(bad,risk)) if len(set(bad))>1 else None
 # stable subset with >=30s KEEP truth
 st=weights>=30;auc_st=float(roc_auc_score((y[st]<.8).astype(int),risk[st])) if len(set((y[st]<.8).astype(int)))>1 else None
 out={'schema':'asmr_nextgen_p6_album_overdelete_risk_oof_v1','authority':'DIAGNOSTIC_SCREEN_NO_PRODUCTION_CHANGE','groups':len(y),'stable_groups_keep_s_ge30':int(st.sum()),'metrics':{'pearson':float(pearsonr(y,pred).statistic),'spearman':float(spearmanr(y,pred).statistic),'rmse':float(np.sqrt(np.mean((y-pred)**2))),'overdelete_auc_keep_lt_0_80':auc,'stable_overdelete_auc_keep_lt_0_80':auc_st},'folds':chosen,'predictions':[{'group':g,'actual_keep_recall':float(a),'pred_keep_recall':float(p),'risk':float(1-p),'keep_s':float(w),'bad_lt_0_80':bool(a<.8)} for g,a,p,w in zip(names,y,pred,weights)]}
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(out['metrics'],ensure_ascii=False,indent=2));print('RISK RANK');
 for r in sorted(out['predictions'],key=lambda x:x['risk'],reverse=True):print(r['group'],'pred',round(r['pred_keep_recall'],3),'actual',round(r['actual_keep_recall'],3),'keep_s',round(r['keep_s'],1),flush=True)
if __name__=='__main__':main()
