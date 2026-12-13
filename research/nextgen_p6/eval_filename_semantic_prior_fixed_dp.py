from __future__ import annotations
import json,math,sys,re
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
ROOT=Path(__file__).resolve().parents[2]
for q in (ROOT/'research'/'nextgen_p0',ROOT/'research'/'nextgen_p2'):
 if str(q) not in sys.path:sys.path.insert(0,str(q))
from benchmark import load_raw_intervals,canonicalize
from segment_dp import select_segments
from eval_dualhead_dp_oof import logit,mov,ov
LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack';PROD=ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines';LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json');OUT=ROOT/'research'/'nextgen_p6'/'filename_semantic_prior_fixed_dp_v1.json'
GAMMAS=(0.,.05,.1,.2,.3,.5);ALPHA=.15;BETA=.25;BIAS=.25;COST=4.;MIN=6.
def txt(src):
 s=Path(src).stem.lower();s=re.sub(r'[_\-]+',' ',s);s=re.sub(r'\s+',' ',s);return s
def zero():return {'kt':0.,'dt':0.,'kc':0.,'dc':0.}
def met(q):return {'accuracy':(q['kc']+q['dc'])/(q['kt']+q['dt']),'keep_recall':q['kc']/q['kt'] if q['kt'] else None,'delete_recall':q['dc']/q['dt'] if q['dt'] else None,**q}
def macro(per):
 ks=[(g,m['keep_recall']) for g,m in per.items() if m['keep_recall'] is not None];ds=[m['delete_recall'] for m in per.values() if m['delete_recall'] is not None];qn=max(1,math.ceil(len(ks)*.25));wk=sorted(ks,key=lambda x:x[1])[:qn]
 return {'album_equal_accuracy':float(np.mean([m['accuracy'] for m in per.values()])),'album_equal_keep_recall':float(np.mean([v for _,v in ks])),'album_equal_delete_recall':float(np.mean(ds)),'worst_keep_quartile':float(np.mean([v for _,v in wk])),'worst_keep_groups':wk,'keep_groups_below_0_80':int(sum(v<.8 for _,v in ks))}
def main():
 _,raw=load_raw_intervals(LABELS);truth=[x for x in canonicalize(raw) if x.primary_eligible];groups=sorted({x.group for x in truth});by=defaultdict(list)
 for x in truth:by[x.source].append(x)
 li=json.loads((LOCAL/'index.json').read_text(encoding='utf-8'));pi=json.loads((PROD/'index.json').read_text(encoding='utf-8'));lm={r['source']:r for r in li['rows']};pm={r['source']:r for r in pi['rows']}
 res={str(g):{} for g in GAMMAS};source_meta={}
 for hold in groups:
  tr=[x for x in truth if x.group!=hold];te=[x for x in truth if x.group==hold]
  vec=TfidfVectorizer(analyzer='char',ngram_range=(2,5),min_df=2,max_features=20000,sublinear_tf=True)
  A=vec.fit_transform([txt(x.source) for x in tr]);yy=np.array([1 if x.label=='KEEP' else 0 for x in tr]);ww=np.array([x.duration for x in tr],float)
  m=LogisticRegression(C=1.0,max_iter=4000,solver='liblinear',random_state=0);m.fit(A,yy,sample_weight=ww)
  train_logit=logit(m.predict_proba(A)[:,1]);center=float(np.average(train_logit,weights=ww))
  srcs=sorted({x.source for x in te});ps=m.predict_proba(vec.transform([txt(s) for s in srcs]))[:,1];pri={s:float(logit(np.array([p]))[0]-center) for s,p in zip(srcs,ps)}
  source_meta[hold]={s:{'text':txt(s),'p_keep':float(p),'centered_logit':pri[s]} for s,p in zip(srcs,ps)}
  for gam in GAMMAS:
   q=zero()
   for src in srcs:
    if src not in lm or src not in pm:continue
    z1=np.load(LOCAL/lm[src]['file']);z2=np.load(PROD/pm[src]['file']);c=z1['centers'].astype(float);p1=z1['p_keep'].astype(float);p2=z2['p_keep'].astype(float);dur=float(z1['duration']);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;base=max(0.,float(c[0]-stride/2));l1=logit(p1);l2=logit(p2);con=l1-mov(l1,max(1,round(60/stride)));u=ALPHA*l1+(1-ALPHA)*l2+BETA*con+BIAS+gam*pri[src];seg=select_segments(u,frame_s=stride,segment_cost=COST,min_keep_s=MIN);sp=[[max(0.,base+a),min(dur,base+b)] for a,b in seg if b>a]
    for iv in by[src]:
     kept=ov(iv.start,iv.end,sp)
     if iv.label=='KEEP':q['kt']+=iv.duration;q['kc']+=kept
     else:q['dt']+=iv.duration;q['dc']+=iv.duration-kept
   res[str(gam)][hold]=met(q)
 out={'schema':'asmr_nextgen_p6_filename_semantic_prior_fixed_dp_v1','authority':'RESEARCH_ALBUM_HELDOUT_FIXED_DP_NO_PRODUCTION_CHANGE','protocol':'char 2-5gram TFIDF + duration-weighted logistic trained on other albums only; source basename only; centered track-level logit added to frozen P5 utility','results':{},'source_meta':source_meta}
 for gam,per in res.items():
  q=zero()
  for x in per.values():
   for k in q:q[k]+=x[k]
  mm=met(q);mm.update(macro(per));out['results'][gam]={'metrics':mm,'groups':per};print('GAMMA',gam,json.dumps(mm,ensure_ascii=False),flush=True)
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
