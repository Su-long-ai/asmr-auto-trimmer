from __future__ import annotations
import json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
for q in (ROOT/'research'/'nextgen_p0',ROOT/'research'/'nextgen_p2'):
    if str(q) not in sys.path:sys.path.insert(0,str(q))
from benchmark import load_raw_intervals,canonicalize
from eval_dualhead_dp_oof import logit,mov,ov
from segment_dp import select_segments
LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack';INTERVAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines';LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json');OUT=ROOT/'research'/'nextgen_p6'/'album_oracle_bias_diagnosis_v1.json'
A=.15;B=.25;BIAS=.25;COST=4.;MIN=6.;DELTAS=np.arange(-2.0,2.001,.05)
def zero():return {'kt':0.,'dt':0.,'kc':0.,'dc':0.,'segments':0}
def met(q):return {'accuracy':(q['kc']+q['dc'])/(q['kt']+q['dt']),'keep_recall':q['kc']/q['kt'] if q['kt'] else None,'delete_recall':q['dc']/q['dt'] if q['dt'] else None,'segments':q['segments']}
def main():
 a=json.loads((LOCAL/'index.json').read_text(encoding='utf-8'));b=json.loads((INTERVAL/'index.json').read_text(encoding='utf-8'));bm={r['source']:r for r in b['rows']};_,raw=load_raw_intervals(LABELS);truth=[x for x in canonicalize(raw) if x.primary_eligible];bys=defaultdict(list);[bys[x.source].append(x) for x in truth];data=[]
 for r in a['rows']:
  z1=np.load(LOCAL/r['file']);z2=np.load(INTERVAL/bm[r['source']]['file']);c=z1['centers'].astype(float);p1=z1['p_keep'].astype(float);p2=z2['p_keep'].astype(float);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;base=max(0.,float(c[0]-stride/2));l1=logit(p1);l2=logit(p2);con=l1-mov(l1,max(1,round(60/stride)));u=A*l1+(1-A)*l2+B*con+BIAS;data.append({'source':r['source'],'group':r['group'],'fold':int(r['fold']),'duration':float(z1['duration']),'stride':stride,'base':base,'u':u,'l1':l1,'l2':l2,'con':con,'truth':bys[r['source']]})
 groups=sorted({d['group'] for d in data});out={}
 for g in groups:
  ds=[d for d in data if d['group']==g]; allu=np.concatenate([d['u'] for d in ds]);all1=np.concatenate([d['l1'] for d in ds]);all2=np.concatenate([d['l2'] for d in ds]);allc=np.concatenate([d['con'] for d in ds]);
  features={'track_count':len(ds),'duration_h':sum(d['duration'] for d in ds)/3600}
  for name,x in [('u',allu),('local',all1),('interval',all2),('contrast',allc)]:
   features[name+'_mean']=float(np.mean(x));features[name+'_std']=float(np.std(x));
   for q in (.1,.25,.5,.75,.9):features[f'{name}_q{int(q*100)}']=float(np.quantile(x,q))
  curve=[]
  for delta in DELTAS:
   q=zero()
   for d in ds:
    seg=select_segments(d['u']+delta,frame_s=d['stride'],segment_cost=COST,min_keep_s=MIN);sp=[[max(0.,d['base']+aa),min(d['duration'],d['base']+bb)] for aa,bb in seg if bb>aa];q['segments']+=len(sp)
    for iv in d['truth']:
     kept=ov(iv.start,iv.end,sp)
     if iv.label=='KEEP':q['kt']+=iv.duration;q['kc']+=kept
     else:q['dt']+=iv.duration;q['dc']+=iv.duration-kept
   curve.append({'delta':float(delta),**met(q)})
  base0=min(curve,key=lambda x:abs(x['delta'])); best=max(curve,key=lambda x:(x['accuracy'],min(x['keep_recall'] if x['keep_recall'] is not None else 1,x['delete_recall'] if x['delete_recall'] is not None else 1),-abs(x['delta'])))
  # also best that does not reduce either recall vs group baseline, if available
  pareto=[x for x in curve if (x['keep_recall'] is None or base0['keep_recall'] is None or x['keep_recall']>=base0['keep_recall']-1e-12) and (x['delete_recall'] is None or base0['delete_recall'] is None or x['delete_recall']>=base0['delete_recall']-1e-12)]
  bestp=max(pareto,key=lambda x:(x['accuracy'],-abs(x['delta'])))
  out[g]={'fold':ds[0]['fold'],'features':features,'baseline':base0,'oracle_accuracy':best,'oracle_pareto':bestp}
  print(g,'base',round(base0['accuracy'],3),'K',None if base0['keep_recall'] is None else round(base0['keep_recall'],3),'D',None if base0['delete_recall'] is None else round(base0['delete_recall'],3),'oracle_delta',round(best['delta'],2),'oracle_acc',round(best['accuracy'],3),'K',None if best['keep_recall'] is None else round(best['keep_recall'],3),'D',None if best['delete_recall'] is None else round(best['delete_recall'],3),flush=True)
 OUT.write_text(json.dumps({'schema':'asmr_nextgen_p6_album_oracle_bias_diagnosis_v1','authority':'ORACLE_DIAGNOSTIC_NOT_DEPLOYABLE','groups':out},ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
