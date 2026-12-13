from __future__ import annotations
import json,sys,math
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[2];LEG=Path(r'D:\cpod\speech_vad_eval');sys.path.insert(0,str(LEG));sys.path.insert(0,str(ROOT/'research'/'nextgen_p0'));sys.path.insert(0,str(ROOT/'research'/'nextgen_p2'))
import asmr_v2_shadow as core
from benchmark import load_raw_intervals,canonicalize
from segment_dp import select_segments
from eval_dualhead_dp_oof import logit,mov,ov
DATA=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz';LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack';PROD=ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines';QFILE=ROOT/'research'/'nextgen_p11'/'prototype_rescue_fixed_dp_screen_v1.json';LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json');OUT=ROOT/'research'/'nextgen_p11'/'rj343_prototype_memory_guard_screen_v1.json'
GG='RJ343489';A=.15;B=.25;BIAS=.25;COST=4.;MIN=6.
def nr(X):return X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-8)
def top5(A,y,B):
 S=B@A.T;p=S[:,y==1];n=S[:,y==0];kp=min(5,p.shape[1]);kn=min(5,n.shape[1]);return np.partition(p,p.shape[1]-kp,1)[:,-kp:].mean(1)-np.partition(n,n.shape[1]-kn,1)[:,-kn:].mean(1)
def choose(y,s):
 v=np.unique(s);cs=np.r_[v[0]-1e-6,(v[:-1]+v[1:])/2,v[-1]+1e-6];best=None
 for t in cs:
  p=s>=t;kr=np.mean(p[y==1]);dr=np.mean(~p[y==0]);acc=np.mean(p==y);key=(kr>=.9,acc,dr,-abs(t))
  if best is None or key>best[0]:best=(key,float(t))
 return best[1]
def met(q):return {'accuracy':(q['kc']+q['dc'])/(q['kt']+q['dt']),'keep_recall':q['kc']/q['kt'],'delete_recall':q['dc']/q['dt'],**q}
def main():
 z=np.load(DATA,allow_pickle=True);X=z['X'].astype('f4');y=z['y'].astype(int);g=z['group'].astype(str);f=z['fold'].astype(int);src=z['source'].astype(str);st=z['start'].astype(float);en=z['end'].astype(float);q=json.load(open(QFILE,encoding='utf-8'))['queries'][GG];q1,q2=q['q1'],q['q2'];hold=int(f[q1]);tr=f!=hold;mu=X[tr].mean(0,keepdims=True);Atr=nr(X[tr]-mu);ytr=y[tr];gtr=g[tr]
 inn=np.full(tr.sum(),np.nan)
 for gg in sorted(set(gtr.tolist())):
  va=gtr==gg;inn[va]=top5(Atr[~va],ytr[~va],Atr[va])
 mthr=choose(ytr,inn);proto=nr(nr(X[[q1,q2]]-mu).mean(0,keepdims=True))[0]
 _,raw=load_raw_intervals(LABELS);truth=[iv for iv in canonicalize(raw) if iv.primary_eligible and iv.group==GG];bys=defaultdict(list)
 for iv in truth:bys[iv.source].append(iv)
 li=json.load(open(LOCAL/'index.json',encoding='utf-8'));pi=json.load(open(PROD/'index.json',encoding='utf-8'));lm={r['source']:r for r in li['rows']};pm={r['source']:r for r in pi['rows']};sources=sorted({iv.source for iv in truth});cache={};support=[]
 for s in sources:
  z1=np.load(LOCAL/lm[s]['file']);z2=np.load(PROD/pm[s]['file']);c=z1['centers'].astype(float);p1=z1['p_keep'].astype(float);p2=z2['p_keep'].astype(float);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;base=max(0.,c[0]-stride/2);l1=logit(p1);l2=logit(p2);u=A*l1+(1-A)*l2+B*(l1-mov(l1,max(1,round(60/stride))))+BIAS;F,cc,dur,info=core.extract_decision_features(Path(s));Fz=nr(np.asarray(F,'f4')-mu);sim=Fz@proto;mm=top5(Atr,ytr,Fz)-mthr;cache[s]={'c':c,'u':u,'sim':sim,'mm':mm,'stride':stride,'base':base,'dur':float(dur)}
 for qi in (q1,q2):
  t=cache[src[qi]];m=(t['c']>=st[qi])&(t['c']<en[qi]);support.extend(t['sim'][m].tolist())
 simthr=float(np.quantile(support,.10)-.04);ex={(src[q1],round(st[q1],6),round(en[q1],6),1),(src[q2],round(st[q2],6),round(en[q2],6),1)}
 out={'schema':'asmr_nextgen_p11_rj343_prototype_memory_guard_screen_v1','authority':'EXPLORATORY_SINGLE_ALBUM_DIAGNOSTIC','query_similarity':float(nr(X[[q1,q2]]-mu)[0]@nr(X[[q1,q2]]-mu)[1]),'memory_threshold':float(mthr),'sim_threshold':simthr,'results':{}}
 for guard in (-.20,-.10,-.05,0.,.05,.10,.15,.20):
  for delta in (1.0,1.5,2.0,3.0):
   qb={'kt':0.,'dt':0.,'kc':0.,'dc':0.};qc=dict(qb)
   for s,t in cache.items():
    simact=np.clip((t['sim']-simthr)/max(1e-6,1-simthr),0,1);memact=np.clip((t['mm']-guard)/.10,0,1);act=simact*memact;uc=t['u']+delta*act
    spans=[]
    for uu in (t['u'],uc):
     seg=select_segments(uu,frame_s=t['stride'],segment_cost=COST,min_keep_s=MIN);spans.append([[max(0,t['base']+a),min(t['dur'],t['base']+b)] for a,b in seg if b>a])
    for iv in bys[s]:
     yy=1 if iv.label=='KEEP' else 0
     if (s,round(iv.start,6),round(iv.end,6),yy) in ex:continue
     kb=ov(iv.start,iv.end,spans[0]);kc=ov(iv.start,iv.end,spans[1])
     if yy:qb['kt']+=iv.duration;qb['kc']+=kb;qc['kt']+=iv.duration;qc['kc']+=kc
     else:qb['dt']+=iv.duration;qb['dc']+=iv.duration-kb;qc['dt']+=iv.duration;qc['dc']+=iv.duration-kc
   b=met(qb);c=met(qc);key=f'g{guard:+.2f}_d{delta:.1f}';out['results'][key]={'baseline':b,'candidate':c,'delta_accuracy':c['accuracy']-b['accuracy'],'delta_keep':c['keep_recall']-b['keep_recall'],'delta_delete':c['delete_recall']-b['delete_recall']};print(key,'dA',round(c['accuracy']-b['accuracy'],5),'dK',round(c['keep_recall']-b['keep_recall'],5),'dD',round(c['delete_recall']-b['delete_recall'],5),flush=True)
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
