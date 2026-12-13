from __future__ import annotations
import json,math,sys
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
LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json')
INTERVALS={
 'p5_raw64':ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines',
 'raw_pca32':ROOT/'research'/'nextgen_p6'/'oof_interval_raw_pca32',
 'fullstyle_pca32':ROOT/'research'/'nextgen_p6'/'oof_interval_fullstyle_pca32',
}
OUT=ROOT/'research'/'nextgen_p6'/'fulltrack_style_fixed_dp_eval_v1.json'
ALPHA=.15;BETA=.25;BIAS=.25;COST=4.;MIN=6.
def zero():return {'kt':0.,'dt':0.,'kc':0.,'dc':0.,'cuts':0}
def add(a,b):return {k:a[k]+b[k] for k in a}
def met(q):
 return {'accuracy':(q['kc']+q['dc'])/(q['kt']+q['dt']),'keep_recall':q['kc']/q['kt'] if q['kt'] else None,'delete_recall':q['dc']/q['dt'] if q['dt'] else None,'cuts':int(q['cuts']),'keep_s':q['kt'],'delete_s':q['dt'],'correct_keep_s':q['kc'],'correct_delete_s':q['dc']}
def macro(per):
 vals=list(per.items());ac=[m['accuracy'] for _,m in vals];ks=[(g,m['keep_recall']) for g,m in vals if m['keep_recall'] is not None];ds=[m['delete_recall'] for _,m in vals if m['delete_recall'] is not None];qn=max(1,math.ceil(len(ks)*.25));wk=sorted(ks,key=lambda x:x[1])[:qn]
 return {'album_equal_accuracy':float(np.mean(ac)),'album_equal_keep_recall':float(np.mean([v for _,v in ks])),'album_equal_delete_recall':float(np.mean(ds)),'worst_keep_quartile':float(np.mean([v for _,v in wk])),'worst_keep_groups':wk,'keep_groups_below_0_80':int(np.sum(np.array([v for _,v in ks])<.8))}
def eval_one(interval_dir):
 A=json.loads((LOCAL/'index.json').read_text(encoding='utf-8'));B=json.loads((interval_dir/'index.json').read_text(encoding='utf-8'));bm={r['source']:r for r in B['rows']};_,raw=load_raw_intervals(LABELS);truth=[x for x in canonicalize(raw) if x.primary_eligible];by=defaultdict(list)
 for x in truth:by[x.source].append(x)
 total=zero();gq=defaultdict(zero);sq={}
 for r in A['rows']:
  src=r['source'];g=r['group'];z1=np.load(LOCAL/r['file']);z2=np.load(interval_dir/bm[src]['file']);c=z1['centers'].astype(float);p1=z1['p_keep'].astype(float);p2=z2['p_keep'].astype(float);dur=float(z1['duration']);
  if len(p1)!=len(p2) or not np.allclose(c,z2['centers'],atol=1e-6):raise RuntimeError(src)
  stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;base=max(0.,float(c[0]-stride/2));l1=logit(p1);l2=logit(p2);con=l1-mov(l1,max(1,round(60/stride)));u=ALPHA*l1+(1-ALPHA)*l2+BETA*con+BIAS;seg=select_segments(u,frame_s=stride,segment_cost=COST,min_keep_s=MIN);sp=[[max(0.,base+a),min(dur,base+b)] for a,b in seg if b>a];q=zero();q['cuts']=len(sp)
  for iv in by[src]:
   kept=ov(iv.start,iv.end,sp)
   if iv.label=='KEEP':q['kt']+=iv.duration;q['kc']+=kept
   else:q['dt']+=iv.duration;q['dc']+=iv.duration-kept
  total=add(total,q);gq[g]=add(gq[g],q);sq[src]={'group':g,**met(q)}
 per={g:met(q) for g,q in gq.items()};m=met(total);m.update(macro(per));return {'metrics':m,'groups':per,'sources':sq}
def main():
 out={'schema':'asmr_nextgen_p6_fulltrack_style_fixed_dp_eval_v1','authority':'RESEARCH_FIXED_PRODUCTION_GEOMETRY_NO_PRODUCTION_CHANGE','dp':{'alpha':ALPHA,'beta':BETA,'bias':BIAS,'segment_cost':COST,'min_keep_s':MIN},'results':{}}
 for name,p in INTERVALS.items():
  r=eval_one(p);out['results'][name]=r;print(name,json.dumps(r['metrics'],ensure_ascii=False),flush=True)
 base=out['results']['p5_raw64']['metrics']
 if abs(base['accuracy']-0.865141084143019)>1e-10 or abs(base['keep_recall']-0.9122145405663825)>1e-10 or abs(base['delete_recall']-0.8171963630439398)>1e-10:raise RuntimeError('P5 baseline mismatch')
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
