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
CUR=ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines'
RAW32=ROOT/'research'/'nextgen_p6'/'oof_interval_raw_pca32'
STYLE32=ROOT/'research'/'nextgen_p6'/'oof_interval_fullstyle_pca32'
LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json');OUT=ROOT/'research'/'nextgen_p6'/'style_residual_fusion_fixed_dp_v1.json'
GAMMAS=(0.,.05,.10,.20,.30,.50,.75,1.0)

def zero():return {'kt':0.,'dt':0.,'kc':0.,'dc':0.,'cuts':0}
def add(a,b):return {k:a[k]+b[k] for k in a}
def met(q):return {'accuracy':(q['kc']+q['dc'])/(q['kt']+q['dt']),'keep_recall':q['kc']/q['kt'] if q['kt'] else None,'delete_recall':q['dc']/q['dt'] if q['dt'] else None,'cuts':int(q['cuts'])}
def macro(gq):
 ms={g:met(q) for g,q in gq.items()};ks=[(g,m['keep_recall']) for g,m in ms.items() if m['keep_recall'] is not None];ds=[m['delete_recall'] for m in ms.values() if m['delete_recall'] is not None];ac=[m['accuracy'] for m in ms.values()];qn=max(1,math.ceil(len(ks)*.25));wk=sorted(ks,key=lambda z:z[1])[:qn]
 return {'album_equal_accuracy':float(np.mean(ac)),'album_equal_keep_recall':float(np.mean([v for _,v in ks])),'album_equal_delete_recall':float(np.mean(ds)),'worst_keep_quartile':float(np.mean([v for _,v in wk])),'worst_keep_groups':wk,'keep_groups_below_0_80':int(np.sum(np.array([v for _,v in ks])<.8))}
def main():
 idx=lambda p:json.loads((p/'index.json').read_text(encoding='utf-8'))['rows']; A=idx(LOCAL); maps=[{r['source']:r for r in idx(p)} for p in (CUR,RAW32,STYLE32)];_,raw=load_raw_intervals(LABELS);truth=[x for x in canonicalize(raw) if x.primary_eligible];by=defaultdict(list)
 for x in truth:by[x.source].append(x)
 results={}
 for mode in ('residual','blend'):
  for gamma in GAMMAS:
   total=zero();gq=defaultdict(zero)
   for r in A:
    src=r['source'];g=r['group'];z1=np.load(LOCAL/r['file']);zs=[np.load(p/m[src]['file']) for p,m in zip((CUR,RAW32,STYLE32),maps)];c=z1['centers'].astype(float);l1=logit(z1['p_keep']);lc=logit(zs[0]['p_keep']);lr=logit(zs[1]['p_keep']);ls=logit(zs[2]['p_keep']);dur=float(z1['duration']);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;base=max(0.,float(c[0]-stride/2));con=l1-mov(l1,max(1,round(60/stride)))
    if mode=='residual':l2=lc+gamma*(ls-lr)
    else:l2=(1-gamma)*lc+gamma*ls
    u=.15*l1+.85*l2+.25*con+.25;seg=select_segments(u,frame_s=stride,segment_cost=4.,min_keep_s=6.);sp=[[max(0.,base+a),min(dur,base+b)] for a,b in seg if b>a];q=zero();q['cuts']=len(sp)
    for iv in by[src]:
     kept=ov(iv.start,iv.end,sp)
     if iv.label=='KEEP':q['kt']+=iv.duration;q['kc']+=kept
     else:q['dt']+=iv.duration;q['dc']+=iv.duration-kept
    total=add(total,q);gq[g]=add(gq[g],q)
   mm=met(total);mm.update(macro(gq));key=f'{mode}_{gamma:g}';results[key]=mm;print(key,json.dumps(mm,ensure_ascii=False),flush=True)
 OUT.write_text(json.dumps({'schema':'asmr_nextgen_p6_style_residual_fusion_fixed_dp_v1','authority':'RESEARCH_FIXED_DP_NO_PRODUCTION_CHANGE','definition':{'residual':'production interval logit + gamma*(fullstyle32 logit - raw32 logit)','blend':'(1-gamma)*production interval logit + gamma*fullstyle32 logit'},'results':results},ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
