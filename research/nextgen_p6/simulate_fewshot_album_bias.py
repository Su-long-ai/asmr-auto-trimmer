from __future__ import annotations
import json,sys,math
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
for q in (ROOT/'research'/'nextgen_p0',ROOT/'research'/'nextgen_p2'):
    if str(q) not in sys.path:sys.path.insert(0,str(q))
from benchmark import load_raw_intervals,canonicalize
from eval_dualhead_dp_oof import logit,mov,ov
from segment_dp import select_segments
LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack';INTERVAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines';LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json');OUT=ROOT/'research'/'nextgen_p6'/'fewshot_album_bias_replay_v1.json'
A=.15;B=.25;BIAS=.25;COST=4.;MIN=6.
def main():
 a=json.loads((LOCAL/'index.json').read_text(encoding='utf-8'));b=json.loads((INTERVAL/'index.json').read_text(encoding='utf-8'));bm={r['source']:r for r in b['rows']};_,raw=load_raw_intervals(LABELS);truth=[x for x in canonicalize(raw) if x.primary_eligible];bys=defaultdict(list);[bys[x.source].append(x) for x in truth];data=[];tl={}
 for r in a['rows']:
  z1=np.load(LOCAL/r['file']);z2=np.load(INTERVAL/bm[r['source']]['file']);c=z1['centers'].astype(float);p1=z1['p_keep'].astype(float);p2=z2['p_keep'].astype(float);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;base=max(0.,float(c[0]-stride/2));l1=logit(p1);l2=logit(p2);con=l1-mov(l1,max(1,round(60/stride)));u=A*l1+(1-A)*l2+B*con+BIAS; tl[r['source']]={'c':c,'u':u,'duration':float(z1['duration']),'stride':stride,'base':base};data.append(r)
 # interval score database
 rows=[]
 for iv in truth:
  t=tl[iv.source];m=(t['c']>=iv.start)&(t['c']<iv.end)
  if not np.any(m):m[np.argmin(np.abs(t['c']-(iv.start+iv.end)/2))]=True
  rows.append({'iv':iv,'group':iv.group,'source':iv.source,'score':float(np.mean(t['u'][m])),'y':1 if iv.label=='KEEP' else 0,'duration':float(iv.duration)})
 groups=sorted({r['group'] for r in rows})
 def estimate_threshold(sel):
  if not sel:return 0.
  ss=np.array([r['score'] for r in sel]);yy=np.array([r['y'] for r in sel]);ww=np.array([r['duration'] for r in sel])
  vals=np.unique(np.r_[ss,0.]);cand=np.r_[vals[0]-1e-6,(vals[:-1]+vals[1:])/2,vals[-1]+1e-6,0.]
  best=None
  for t in cand:
   p=ss>=t; err=float(np.sum(ww*(p!=yy))/np.sum(ww)); # regularize toward current threshold because labels are scarce
   obj=err+0.035*abs(float(t))
   if best is None or (obj,abs(float(t)))<best[0]:best=((obj,abs(float(t))),float(t))
  return best[1]
 def select_active(rr,k):
  # sequential: query closest to current estimated threshold; after a label moves threshold, query there next.
  sel=[];left=list(range(len(rr)));t=0.
  for _ in range(min(k,len(rr))):
   j=min(left,key=lambda j:(abs(rr[j]['score']-t),-rr[j]['duration']))
   sel.append(rr[j]);left.remove(j);t=estimate_threshold(sel)
  return sel,t
 def eval_group(g,delta,excluded_ids):
  q={'kt':0.,'dt':0.,'kc':0.,'dc':0.}
  for src in sorted({r['source'] for r in rows if r['group']==g}):
   t=tl[src];seg=select_segments(t['u']+delta,frame_s=t['stride'],segment_cost=COST,min_keep_s=MIN);sp=[[max(0.,t['base']+aa),min(t['duration'],t['base']+bb)] for aa,bb in seg if bb>aa]
   for idx,r in enumerate(rows):
    if r['group']!=g or r['source']!=src or id(r) in excluded_ids:continue
    iv=r['iv'];kept=ov(iv.start,iv.end,sp)
    if r['y']==1:q['kt']+=iv.duration;q['kc']+=kept
    else:q['dt']+=iv.duration;q['dc']+=iv.duration-kept
  den=q['kt']+q['dt'];return {'accuracy':(q['kc']+q['dc'])/den if den else None,'keep_recall':q['kc']/q['kt'] if q['kt'] else None,'delete_recall':q['dc']/q['dt'] if q['dt'] else None,**q}
 out={'schema':'asmr_nextgen_p6_fewshot_album_bias_replay_v1','authority':'RETROSPECTIVE_SIMULATION_NOT_DEPLOYABLE','policy':'sequential query interval closest to current estimated utility threshold; threshold fitted only from k queried labels with shrinkage to zero; queried intervals excluded from evaluation','k':{}}
 for k in (0,1,2,3,4):
  per={};totb={'kt':0.,'dt':0.,'kc':0.,'dc':0.};totc={'kt':0.,'dt':0.,'kc':0.,'dc':0.}
  for g in groups:
   rr=[r for r in rows if r['group']==g];sel,t=select_active(rr,k);excluded={id(x) for x in sel};base=eval_group(g,0.,excluded);cand=eval_group(g,-t,excluded);per[g]={'threshold':t,'delta':-t,'queries':[{'source':x['source'],'start':x['iv'].start,'end':x['iv'].end,'label':x['y'],'score':x['score']} for x in sel],'baseline':base,'candidate':cand}
   for z,name in ((base,'b'),(cand,'c')):
    if name=='b':dest=totb
    else:dest=totc
    for key in dest:dest[key]+=z[key]
  def M(q):
   return {'accuracy':(q['kc']+q['dc'])/(q['kt']+q['dt']),'keep_recall':q['kc']/q['kt'],'delete_recall':q['dc']/q['dt']}
  # album-equal, only where metric defined
  def macro(which,key):
   vals=[v[which][key] for v in per.values() if v[which][key] is not None];return float(np.mean(vals))
  out['k'][str(k)]={'baseline':{**M(totb),'album_equal_accuracy':macro('baseline','accuracy'),'album_equal_keep_recall':macro('baseline','keep_recall'),'album_equal_delete_recall':macro('baseline','delete_recall')},'candidate':{**M(totc),'album_equal_accuracy':macro('candidate','accuracy'),'album_equal_keep_recall':macro('candidate','keep_recall'),'album_equal_delete_recall':macro('candidate','delete_recall')},'per_group':per}
  print('K',k,'BASE',out['k'][str(k)]['baseline'],'CAND',out['k'][str(k)]['candidate'],flush=True)
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
