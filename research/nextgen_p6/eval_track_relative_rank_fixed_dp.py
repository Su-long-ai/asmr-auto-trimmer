from __future__ import annotations
import json,math,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
for q in (ROOT/'research'/'nextgen_p0',ROOT/'research'/'nextgen_p2'):
 if str(q) not in sys.path:sys.path.insert(0,str(q))
from benchmark import load_raw_intervals,canonicalize
from segment_dp import select_segments
from eval_dualhead_dp_oof import logit,mov,ov
LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack';PROD=ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines';LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json');OUT=ROOT/'research'/'nextgen_p6'/'track_relative_rank_fixed_dp_v1.json'
ALPHA=.15;BETA=.25;BIAS=.25;COST=4.;MIN=6.
CONFIGS=[('rank',g) for g in (0.,.05,.1,.2,.3,.5,1.)]+[('top20',g) for g in (.05,.1,.2,.3,.5,1.)]+[('robustz',g) for g in (.05,.1,.2,.3,.5)]
def zero():return {'kt':0.,'dt':0.,'kc':0.,'dc':0.}
def met(q):return {'accuracy':(q['kc']+q['dc'])/(q['kt']+q['dt']),'keep_recall':q['kc']/q['kt'] if q['kt'] else None,'delete_recall':q['dc']/q['dt'] if q['dt'] else None,**q}
def macro(per):
 ks=[(g,m['keep_recall']) for g,m in per.items() if m['keep_recall'] is not None];ds=[m['delete_recall'] for m in per.values() if m['delete_recall'] is not None];qn=max(1,math.ceil(len(ks)*.25));wk=sorted(ks,key=lambda x:x[1])[:qn]
 return {'album_equal_accuracy':float(np.mean([m['accuracy'] for m in per.values()])),'album_equal_keep_recall':float(np.mean([v for _,v in ks])),'album_equal_delete_recall':float(np.mean(ds)),'worst_keep_quartile':float(np.mean([v for _,v in wk])),'worst_keep_groups':wk,'keep_groups_below_0_80':int(sum(v<.8 for _,v in ks))}
def rr(u):
 n=len(u)
 if n<2:return np.zeros_like(u)
 order=np.argsort(u,kind='mergesort');r=np.empty(n,float);r[order]=np.arange(n)/(n-1);return 2*r-1
def bonus(u,kind):
 r=(rr(u)+1)/2
 if kind=='rank':return 2*r-1
 if kind=='top20':return np.clip((r-.8)/.2,0,1)
 med=np.median(u);iqr=np.quantile(u,.75)-np.quantile(u,.25);return np.clip((u-med)/(iqr+1e-6),-2,2)/2

def main():
 _,raw=load_raw_intervals(LABELS);truth=[x for x in canonicalize(raw) if x.primary_eligible];by=defaultdict(list)
 for x in truth:by[x.source].append(x)
 li=json.loads((LOCAL/'index.json').read_text(encoding='utf-8'));pi=json.loads((PROD/'index.json').read_text(encoding='utf-8'));pm={r['source']:r for r in pi['rows']};res={f'{k}_{g:g}':defaultdict(zero) for k,g in CONFIGS}
 for r in li['rows']:
  src=r['source'];grp=r['group'];z1=np.load(LOCAL/r['file']);z2=np.load(PROD/pm[src]['file']);c=z1['centers'].astype(float);p1=z1['p_keep'].astype(float);p2=z2['p_keep'].astype(float);dur=float(z1['duration']);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;base=max(0.,float(c[0]-stride/2));l1=logit(p1);l2=logit(p2);con=l1-mov(l1,max(1,round(60/stride)));u0=ALPHA*l1+(1-ALPHA)*l2+BETA*con+BIAS
  for kind,gam in CONFIGS:
   u=u0+gam*bonus(u0,kind);seg=select_segments(u,frame_s=stride,segment_cost=COST,min_keep_s=MIN);sp=[[max(0.,base+a),min(dur,base+b)] for a,b in seg if b>a];q=res[f'{kind}_{gam:g}'][grp]
   for iv in by[src]:
    kept=ov(iv.start,iv.end,sp)
    if iv.label=='KEEP':q['kt']+=iv.duration;q['kc']+=kept
    else:q['dt']+=iv.duration;q['dc']+=iv.duration-kept
 out={'schema':'asmr_nextgen_p6_track_relative_rank_fixed_dp_v1','authority':'RESEARCH_UNLABELED_FIXED_DP_NO_PRODUCTION_CHANGE','definition':'unlabeled within-source relative utility transforms added to frozen P5 utility','results':{}}
 for key,gq in res.items():
  per={g:met(q) for g,q in gq.items()};tot=zero()
  for q in gq.values():
   for k in tot:tot[k]+=q[k]
  m=met(tot);m.update(macro(per));out['results'][key]={'metrics':m,'groups':per};print(key,json.dumps(m,ensure_ascii=False),flush=True)
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
