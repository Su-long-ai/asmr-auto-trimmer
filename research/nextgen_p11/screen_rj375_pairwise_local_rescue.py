from __future__ import annotations
import json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[2];LEG=Path(r'D:\cpod\speech_vad_eval');sys.path.insert(0,str(LEG));sys.path.insert(0,str(ROOT/'research'/'nextgen_p0'));sys.path.insert(0,str(ROOT/'research'/'nextgen_p2'))
import asmr_v2_shadow as core
from benchmark import load_raw_intervals,canonicalize
from segment_dp import select_segments
from eval_dualhead_dp_oof import logit,mov,ov
DATA=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz';LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack';PROD=ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines';LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json');OUT=ROOT/'research'/'nextgen_p11'/'rj375_pairwise_local_rescue_v1.json';GG='RJ375969';A=.15;B=.25;BIAS=.25;COST=4.;MIN=6.
def nr(X):return X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-8)
def met(q):return {'accuracy':(q['kc']+q['dc'])/(q['kt']+q['dt']),'keep_recall':q['kc']/q['kt'],'delete_recall':q['dc']/q['dt'],**q}
def main():
 z=np.load(DATA,allow_pickle=True);X=z['X'].astype('f4');y=z['y'].astype(int);g=z['group'].astype(str);f=z['fold'].astype(int);src=z['source'].astype(str);st=z['start'].astype(float);en=z['end'].astype(float);ids=z['label_id'].astype(str)
 ik=np.where((g==GG)&(ids=='V28-03')&(y==1))[0];id0=np.where((g==GG)&(ids=='V48-05')&(y==0))[0];assert len(ik)==1 and len(id0)==1,(ik,id0);ik=int(ik[0]);id0=int(id0[0]);hold=int(f[ik]);mu=X[f!=hold].mean(0,keepdims=True);Q=nr(X[[ik,id0]]-mu);kp,dp=Q[0],Q[1];paircos=float(kp@dp)
 _,raw=load_raw_intervals(LABELS);truth=[iv for iv in canonicalize(raw) if iv.primary_eligible and iv.group==GG];bys=defaultdict(list)
 for iv in truth:bys[iv.source].append(iv)
 li=json.load(open(LOCAL/'index.json',encoding='utf-8'));pi=json.load(open(PROD/'index.json',encoding='utf-8'));lm={r['source']:r for r in li['rows']};pm={r['source']:r for r in pi['rows']};cache={}
 for s in sorted(bys):
  z1=np.load(LOCAL/lm[s]['file']);z2=np.load(PROD/pm[s]['file']);c=z1['centers'].astype(float);p1=z1['p_keep'].astype(float);p2=z2['p_keep'].astype(float);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;base=max(0.,c[0]-stride/2);l1=logit(p1);l2=logit(p2);u=A*l1+(1-A)*l2+B*(l1-mov(l1,max(1,round(60/stride))))+BIAS;F,cc,dur,info=core.extract_decision_features(Path(s));Fz=nr(np.asarray(F,'f4')-mu);score=Fz@kp-Fz@dp;cache[s]={'c':c,'u':u,'score':score,'stride':stride,'base':base,'dur':float(dur)}
 # query-local score distributions: set threshold from labels only, not other truth
 sk=[];sd=[]
 for qi,bag in ((ik,sk),(id0,sd)):
  t=cache[src[qi]];m=(t['c']>=st[qi])&(t['c']<en[qi]);bag.extend(t['score'][m].tolist())
 qk10=float(np.quantile(sk,.10));qd90=float(np.quantile(sd,.90));mid=(qk10+qd90)/2
 ex={(src[ik],round(st[ik],6),round(en[ik],6),1),(src[id0],round(st[id0],6),round(en[id0],6),0)}
 out={'schema':'asmr_nextgen_p11_rj375_pairwise_local_rescue_v1','authority':'EXPLORATORY_SINGLE_ALBUM_DIAGNOSTIC','queries':{'keep':{'id':ids[ik],'source':src[ik],'start':float(st[ik]),'end':float(en[ik])},'delete':{'id':ids[id0],'source':src[id0],'start':float(st[id0]),'end':float(en[id0])}},'query_pair_cosine':paircos,'query_score':{'keep_p10':qk10,'delete_p90':qd90,'mid':mid},'results':{}}
 for margin in (-.10,-.05,0.,.05,.10,.15):
  thr=mid+margin
  for delta in (.5,1.,1.5,2.,3.,4.):
   qb={'kt':0.,'dt':0.,'kc':0.,'dc':0.};qc=dict(qb)
   for s,t in cache.items():
    act=np.clip((t['score']-thr)/max(1e-6,(1-paircos)-thr),0,1);uc=t['u']+delta*act;sp=[]
    for uu in (t['u'],uc):
     seg=select_segments(uu,frame_s=t['stride'],segment_cost=COST,min_keep_s=MIN);sp.append([[max(0,t['base']+x),min(t['dur'],t['base']+zz)] for x,zz in seg if zz>x])
    for iv in bys[s]:
     yy=1 if iv.label=='KEEP' else 0
     if (s,round(iv.start,6),round(iv.end,6),yy) in ex:continue
     k0=ov(iv.start,iv.end,sp[0]);k1=ov(iv.start,iv.end,sp[1])
     if yy:qb['kt']+=iv.duration;qb['kc']+=k0;qc['kt']+=iv.duration;qc['kc']+=k1
     else:qb['dt']+=iv.duration;qb['dc']+=iv.duration-k0;qc['dt']+=iv.duration;qc['dc']+=iv.duration-k1
   bb=met(qb);cc=met(qc);key=f'm{margin:+.2f}_d{delta:.1f}';out['results'][key]={'baseline':bb,'candidate':cc,'delta_accuracy':cc['accuracy']-bb['accuracy'],'delta_keep':cc['keep_recall']-bb['keep_recall'],'delta_delete':cc['delete_recall']-bb['delete_recall']};print(key,'dA',round(cc['accuracy']-bb['accuracy'],5),'dK',round(cc['keep_recall']-bb['keep_recall'],5),'dD',round(cc['delete_recall']-bb['delete_recall'],5),flush=True)
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
