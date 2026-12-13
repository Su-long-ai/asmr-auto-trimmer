from __future__ import annotations
import itertools,json,math,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
for q in (ROOT/'research'/'nextgen_p0',ROOT/'research'/'nextgen_p2'):
 if str(q) not in sys.path:sys.path.insert(0,str(q))
from benchmark import load_raw_intervals,canonicalize
from segment_dp import select_segments
from eval_dualhead_dp_oof import logit,mov,ov
LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack'
INTERVALS={'p5_raw64':ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines','fullstyle_pca32':ROOT/'research'/'nextgen_p6'/'oof_interval_fullstyle_pca32'}
LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json');OUT=ROOT/'research'/'nextgen_p6'/'style_nested_dp_calibration_v1.json'
ALPHAS=(0.,.10,.15,.20,.30);BETAS=(0.,.25,.50);BIASES=(-.50,-.25,0.,.25,.50);COSTS=(2.,4.,8.);MINS=(3.,6.)
PARAMS=list(itertools.product(ALPHAS,BETAS,BIASES,COSTS,MINS))
def zero():return {'kt':0.,'dt':0.,'kc':0.,'dc':0.,'cuts':0}
def add(a,b):return {k:a[k]+b[k] for k in a}
def met(q):return {'accuracy':(q['kc']+q['dc'])/(q['kt']+q['dt']),'keep_recall':q['kc']/q['kt'] if q['kt'] else None,'delete_recall':q['dc']/q['dt'] if q['dt'] else None,'cuts':int(q['cuts'])}
def macro(gq):
 ms={g:met(q) for g,q in gq.items()};ac=[x['accuracy'] for x in ms.values()];ks=[(g,x['keep_recall']) for g,x in ms.items() if x['keep_recall'] is not None];ds=[x['delete_recall'] for x in ms.values() if x['delete_recall'] is not None];qn=max(1,math.ceil(len(ks)*.25));wk=sorted(ks,key=lambda z:z[1])[:qn]
 return {'album_equal_accuracy':float(np.mean(ac)),'album_equal_keep_recall':float(np.mean([v for _,v in ks])),'album_equal_delete_recall':float(np.mean(ds)),'worst_keep_quartile':float(np.mean([v for _,v in wk])),'worst_keep_groups':wk,'keep_groups_below_0_80':int(np.sum(np.array([v for _,v in ks])<.8)),'groups':ms}
def load_base(interval_dir):
 A=json.loads((LOCAL/'index.json').read_text(encoding='utf-8'));B=json.loads((interval_dir/'index.json').read_text(encoding='utf-8'));bm={r['source']:r for r in B['rows']};_,raw=load_raw_intervals(LABELS);truth=[x for x in canonicalize(raw) if x.primary_eligible];by=defaultdict(list)
 for x in truth:by[x.source].append(x)
 rows=[]
 for r in A['rows']:
  src=r['source'];z1=np.load(LOCAL/r['file']);z2=np.load(interval_dir/bm[src]['file']);c=z1['centers'].astype(float);p1=z1['p_keep'].astype(float);p2=z2['p_keep'].astype(float);dur=float(z1['duration']);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;base=max(0.,float(c[0]-stride/2));l1=logit(p1);l2=logit(p2);con=l1-mov(l1,max(1,round(60/stride)));rows.append({'src':src,'group':r['group'],'fold':int(r['fold']),'c':c,'dur':dur,'stride':stride,'base':base,'l1':l1,'l2':l2,'con':con,'truth':by[src]})
 return rows
def build_stats(rows):
 folds=sorted({r['fold'] for r in rows});stats={p:{f:zero() for f in folds} for p in PARAMS};gstats={p:{f:defaultdict(zero) for f in folds} for p in PARAMS}
 for n,r in enumerate(rows,1):
  for p in PARAMS:
   a,b,bi,cost,mink=p;u=a*r['l1']+(1-a)*r['l2']+b*r['con']+bi;seg=select_segments(u,frame_s=r['stride'],segment_cost=cost,min_keep_s=mink);sp=[[max(0.,r['base']+x),min(r['dur'],r['base']+z)] for x,z in seg if z>x];q=zero();q['cuts']=len(sp)
   for iv in r['truth']:
    kept=ov(iv.start,iv.end,sp)
    if iv.label=='KEEP':q['kt']+=iv.duration;q['kc']+=kept
    else:q['dt']+=iv.duration;q['dc']+=iv.duration-kept
   f=r['fold'];stats[p][f]=add(stats[p][f],q);gstats[p][f][r['group']]=add(gstats[p][f][r['group']],q)
  if n%25==0:print('SOURCE',n,'/',len(rows),flush=True)
 return folds,stats,gstats
def choose_nested(folds,stats,gstats):
 total=zero();tg=defaultdict(zero);choices=[]
 for hold in folds:
  pool=[]
  for p,pf in stats.items():
   q=zero()
   for f in folds:
    if f!=hold:q=add(q,pf[f])
   m=met(q); feasible=m['keep_recall']>=.90 and m['delete_recall']>=.80
   if feasible:pool.append((m['accuracy'],m['delete_recall'],m['keep_recall'],-m['cuts'],p,m))
  if not pool:
   for p,pf in stats.items():
    q=zero()
    for f in folds:
     if f!=hold:q=add(q,pf[f])
    m=met(q)
    if m['keep_recall']>=.90:pool.append((m['accuracy'],m['delete_recall'],m['keep_recall'],-m['cuts'],p,m))
  best=max(pool,key=lambda x:x[:4]);p=best[4];total=add(total,stats[p][hold])
  for g,q in gstats[p][hold].items():tg[g]=add(tg[g],q)
  choices.append({'fold':hold,'params':p,'train':best[5],'heldout':met(stats[p][hold])})
 m=met(total);m.update(macro(tg));return m,choices
def main():
 out={'schema':'asmr_nextgen_p6_style_nested_dp_calibration_v1','authority':'RESEARCH_NESTED_GROUP_HELDOUT_NO_PRODUCTION_CHANGE','grid':{'alphas':ALPHAS,'betas':BETAS,'biases':BIASES,'costs':COSTS,'mins':MINS},'results':{}};t0=time.time()
 for name,d in INTERVALS.items():
  print('PIPE',name,flush=True);rows=load_base(d);folds,stats,gstats=build_stats(rows);m,ch=choose_nested(folds,stats,gstats);out['results'][name]={'metrics':m,'choices':ch};print('RESULT',name,json.dumps({k:v for k,v in m.items() if k!='groups'},ensure_ascii=False),flush=True)
 out['elapsed_s']=time.time()-t0;OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
