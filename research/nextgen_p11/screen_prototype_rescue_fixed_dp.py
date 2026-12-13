from __future__ import annotations
import json,math,sys,time
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
LEG=Path(r'D:\cpod\speech_vad_eval');sys.path.insert(0,str(LEG));sys.path.insert(0,str(ROOT/'research'/'nextgen_p0'));sys.path.insert(0,str(ROOT/'research'/'nextgen_p2'))
import asmr_v2_shadow as core
from benchmark import load_raw_intervals,canonicalize
from segment_dp import select_segments
from eval_dualhead_dp_oof import logit,mov,ov
DATA=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz';P5=ROOT/'research'/'nextgen_p5'/'dense_boundary_oof_curves_v1.json';LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack';PROD=ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines';LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json');OUT=ROOT/'research'/'nextgen_p11'/'prototype_rescue_fixed_dp_screen_v1.json'
A=.15;B=.25;BIAS=.25;COST=4.;MIN=6.;TRIGGER=.15
MARGINS=(0.,.02,.04,.06);DELTAS=(.25,.5,.75,1.0,1.5)
def nr(X):return X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-8)
def top5(A,ya,B):
 S=B@A.T;p=S[:,ya==1];n=S[:,ya==0];kp=min(5,p.shape[1]);kn=min(5,n.shape[1]);return np.partition(p,p.shape[1]-kp,1)[:,-kp:].mean(1)-np.partition(n,n.shape[1]-kn,1)[:,-kn:].mean(1)
def choose(y,s):
 v=np.unique(s);cs=np.r_[v[0]-1e-6,(v[:-1]+v[1:])/2,v[-1]+1e-6];best=None
 for t in cs:
  p=s>=t;kr=np.mean(p[y==1]);dr=np.mean(~p[y==0]);acc=np.mean(p==y);key=(kr>=.9,acc,dr,-abs(t))
  if best is None or key>best[0]:best=(key,float(t))
 return best[1]
def frac(s,a,b,R):return min(1,max(0,sum(max(0,min(b,z)-max(a,x)) for x,z in R[s]['coarse_keep'])/max(1e-9,b-a)))
def zero():return {'kt':0.,'dt':0.,'kc':0.,'dc':0.}
def met(q):
 den=q['kt']+q['dt'];return {'accuracy':(q['kc']+q['dc'])/den if den else None,'keep_recall':q['kc']/q['kt'] if q['kt'] else None,'delete_recall':q['dc']/q['dt'] if q['dt'] else None,**q}
def macro(per):
 vals=list(per.values());ks=[(g,m['keep_recall']) for g,m in per.items() if m['keep_recall'] is not None];ds=[m['delete_recall'] for m in vals if m['delete_recall'] is not None];qn=max(1,math.ceil(len(ks)*.25));wk=sorted(ks,key=lambda z:z[1])[:qn];return {'album_equal_accuracy':float(np.mean([m['accuracy'] for m in vals])),'album_equal_keep_recall':float(np.mean([x for _,x in ks])),'album_equal_delete_recall':float(np.mean(ds)),'worst_keep_quartile':float(np.mean([x for _,x in wk])),'worst_keep_groups':wk,'keep_groups_below_0_80':int(sum(x<.8 for _,x in ks))}
def summary(per):
 q=zero()
 for m in per.values():
  for k in q:q[k]+=m[k]
 x=met(q);x.update(macro(per));return x
def main():
 z=np.load(DATA,allow_pickle=True);X=z['X'].astype('f4');y=z['y'].astype(int);g=z['group'].astype(str);f=z['fold'].astype(int);src=z['source'].astype(str);st=z['start'].astype(float);en=z['end'].astype(float);ids=z['label_id'].astype(str)
 pd=json.loads(P5.read_text(encoding='utf-8'));R={r['source']:r for r in pd['source_records']};pf=np.array([frac(s,a,b,R) for s,a,b in zip(src,st,en)])
 _,raw=load_raw_intervals(LABELS);truth=[iv for iv in canonicalize(raw) if iv.primary_eligible];V={(iv.source,round(iv.start,6),round(iv.end,6),1 if iv.label=='KEEP' else 0) for iv in truth};eligible=np.array([(s,round(a,6),round(b,6),int(q)) in V for s,a,b,q in zip(src,st,en,y)]);bys=defaultdict(list)
 for iv in truth:bys[iv.source].append(iv)
 li=json.loads((LOCAL/'index.json').read_text(encoding='utf-8'));pi=json.loads((PROD/'index.json').read_text(encoding='utf-8'));lm={r['source']:r for r in li['rows']};pm={r['source']:r for r in pi['rows']}
 # fold-specific centered representations + retrieval scores
 Z=np.zeros_like(X);mem=np.full(len(y),np.nan);thr={};mu_fold={}
 for h in sorted(set(f)):
  tr=f!=h;te=f==h;mu=X[tr].mean(0,keepdims=True);mu_fold[int(h)]=mu;AA=nr(X[tr]-mu);BB=nr(X[te]-mu);Z[te]=BB;yt=y[tr];gt=g[tr];inn=np.full(tr.sum(),np.nan)
  for gg in sorted(set(gt)):
   va=gt==gg;inn[va]=top5(AA[~va],yt[~va],AA[va])
  thr[int(h)]=choose(yt,inn);mem[te]=top5(AA,yt,BB)
 # choose queries from observable quantities; answer labels only after selection
 query={};confirmed=[];triggered=[];qcount=0
 for gg in sorted(set(g)):
  ix=np.where((g==gg)&eligible&(pf<.5))[0]
  if not len(ix):continue
  conf=(mem[ix]-np.array([thr[int(f[i])] for i in ix]))+.15*np.maximum(0,.5-pf[ix]);q1=ix[int(np.argmax(conf))];mx=float(np.max(conf))
  if mx<TRIGGER:continue
  triggered.append(gg);qcount+=1;q2=None
  if y[q1]==1:
   cand=[i for i in ix if i!=q1 and not (src[i]==src[q1] and max(st[i],st[q1])<min(en[i],en[q1]))]
   if cand:
    sims=Z[cand]@Z[q1];q2=cand[int(np.argmax(sims))];qcount+=1
  gate=bool(q2 is not None and y[q1]==1 and y[q2]==1)
  if gate:confirmed.append(gg)
  query[gg]={'q1':int(q1),'q2':None if q2 is None else int(q2),'q1_y':int(y[q1]),'q2_y':None if q2 is None else int(y[q2]),'max_conflict':mx,'gate':gate}
 # cache full features and base utilities
 cache={}
 for r in li['rows']:
  s=r['source'];zz1=np.load(LOCAL/r['file']);zz2=np.load(PROD/pm[s]['file']);c=zz1['centers'].astype(float);p1=zz1['p_keep'].astype(float);p2=zz2['p_keep'].astype(float);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;base=max(0.,float(c[0]-stride/2));l1=logit(p1);l2=logit(p2);con=l1-mov(l1,max(1,round(60/stride)));u=A*l1+(1-A)*l2+B*con+BIAS;F,cc,dur,info=core.extract_decision_features(Path(s));F=np.asarray(F,'f4');cc=np.asarray(cc,float);assert len(F)==len(c) and np.allclose(cc,c,atol=1e-6);cache[s]={'F':F,'c':c,'u':u,'stride':stride,'base':base,'dur':float(dur),'group':r['group']}
 results={}
 for margin in MARGINS:
  for delta in DELTAS:
   perB={};perC={};details={}
   for gg in sorted({iv.group for iv in truth}):
    rr=[iv for iv in truth if iv.group==gg];qb=zero();qc=zero();proto=None;simthr=None;ex=set()
    if gg in query:
     qd=query[gg]
     for qi in [qd['q1'],qd['q2']]:
      if qi is not None:ex.add((src[qi],round(st[qi],6),round(en[qi],6),int(y[qi])))
     if qd['gate']:
      q1,q2=qd['q1'],qd['q2'];proto=nr((Z[[q1,q2]].mean(0,keepdims=True)))[0]
      ss=[]
      for qi in (q1,q2):
       t=cache[src[qi]];Fz=nr(t['F']-mu_fold[int(f[qi])]);m=(t['c']>=st[qi])&(t['c']<en[qi]);ss.extend((Fz[m]@proto).tolist())
      simthr=float(np.quantile(ss,.10)-margin)
    for s in sorted({iv.source for iv in rr}):
     t=cache[s];ub=t['u'];uc=ub.copy()
     if proto is not None:
      # every source in an album shares fold; center with outer-training mean only
      ii=np.where(src==s)[0];fold0=int(f[ii[0]]) if len(ii) else int(next(f[j] for j in range(len(f)) if g[j]==gg));Fz=nr(t['F']-mu_fold[fold0]);sim=Fz@proto;act=np.clip((sim-simthr)/max(1e-6,1-simthr),0,1);uc=uc+delta*act
     spans=[]
     for uu in (ub,uc):
      seg=select_segments(uu,frame_s=t['stride'],segment_cost=COST,min_keep_s=MIN);spans.append([[max(0,t['base']+a),min(t['dur'],t['base']+b)] for a,b in seg if b>a])
     for iv in bys[s]:
      yy=1 if iv.label=='KEEP' else 0
      if (s,round(iv.start,6),round(iv.end,6),yy) in ex:continue
      kb=ov(iv.start,iv.end,spans[0]);kc=ov(iv.start,iv.end,spans[1])
      if yy:qb['kt']+=iv.duration;qb['kc']+=kb;qc['kt']+=iv.duration;qc['kc']+=kc
      else:qb['dt']+=iv.duration;qb['dc']+=iv.duration-kb;qc['dt']+=iv.duration;qc['dc']+=iv.duration-kc
    perB[gg]=met(qb);perC[gg]=met(qc);details[gg]={'gate':gg in confirmed,'sim_threshold':simthr}
   b=summary(perB);c=summary(perC);key=f'm{margin:.2f}_d{delta:.2f}';results[key]={'baseline':b,'candidate':c,'delta_accuracy':c['accuracy']-b['accuracy'],'delta_keep':c['keep_recall']-b['keep_recall'],'delta_delete':c['delete_recall']-b['delete_recall'],'delta_worst':c['worst_keep_quartile']-b['worst_keep_quartile'],'per_group_baseline':perB,'per_group_candidate':perC,'details':details};print(key,'dA',round(results[key]['delta_accuracy'],5),'dK',round(results[key]['delta_keep'],5),'dD',round(results[key]['delta_delete'],5),'dW',round(results[key]['delta_worst'],5),flush=True)
 out={'schema':'asmr_nextgen_p11_prototype_rescue_fixed_dp_screen_v1','authority':'RETROSPECTIVE_EXPLORATORY_SCREEN_NOT_DEPLOYABLE','policy':{'trigger_conflict':TRIGGER,'q1':'max P5-delete vs centered top5 memory conflict','q2':'only if q1 KEEP; nearest non-overlap P5-delete embedding within album','gate':'both query answers KEEP','rescue':'prototype of two confirmed KEEP embeddings; add positive utility only to high-similarity fulltrack windows','queries_excluded_from_eval':True},'triggered_groups':triggered,'confirmed_groups':confirmed,'query_count':qcount,'queries':{gg:{**qd,'q1_id':ids[qd['q1']],'q2_id':None if qd['q2'] is None else ids[qd['q2']]} for gg,qd in query.items()},'results':results,'elapsed_s':time.time()}
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('TRIGGERED',triggered,'CONFIRMED',confirmed,'QCOUNT',qcount,flush=True)
if __name__=='__main__':main()

