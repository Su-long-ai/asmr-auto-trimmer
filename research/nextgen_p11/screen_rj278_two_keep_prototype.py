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
DATA=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz';LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack';PROD=ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines';LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json');OUT=ROOT/'research'/'nextgen_p11'/'rj278_two_keep_prototype_v1.json';GG='RJ278165';A=.15;B=.25;BIAS=.25;COST=4.;MIN=6.
def nr(X):return X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-8)
def met(q):return {'accuracy':(q['kc']+q['dc'])/(q['kt']+q['dt']),'keep_recall':q['kc']/q['kt'],'delete_recall':q['dc']/q['dt'],**q}
def main():
 z=np.load(DATA,allow_pickle=True);X=z['X'].astype('f4');y=z['y'].astype(int);g=z['group'].astype(str);f=z['fold'].astype(int);src=z['source'].astype(str);st=z['start'].astype(float);en=z['end'].astype(float);ids=z['label_id'].astype(str)
 # q1 frozen old P6 boundary KEEP; q2 nearest P5-delete embedding KEEP from retrospective query simulation
 S1=r'D:\ASMR\RJ278165\mp3\02_淫語と耳舐めでオナニー我慢しようね.wav';a1=833.25;b1=849.578
 S2=r'D:\ASMR\RJ278165\mp3\03_手コキ＆両耳舐めでも射精我慢だよ.wav';a2=597.;b2=609.
 i1=np.where((src==S1)&(abs(st-a1)<1e-6)&(abs(en-b1)<1e-6)&(y==1))[0];i2=np.where((src==S2)&(abs(st-a2)<1e-6)&(abs(en-b2)<1e-6)&(y==1))[0];assert len(i1)==1 and len(i2)==1,(i1,i2);q1=int(i1[0]);q2=int(i2[0]);hold=int(f[q1]);mu=X[f!=hold].mean(0,keepdims=True);Z=nr(X[[q1,q2]]-mu);proto=nr(Z.mean(0,keepdims=True))[0]
 _,raw=load_raw_intervals(LABELS);truth=[iv for iv in canonicalize(raw) if iv.primary_eligible and iv.group==GG];bys=defaultdict(list)
 for iv in truth:bys[iv.source].append(iv)
 li=json.load(open(LOCAL/'index.json',encoding='utf-8'));pi=json.load(open(PROD/'index.json',encoding='utf-8'));lm={r['source']:r for r in li['rows']};pm={r['source']:r for r in pi['rows']};cache={};support=[]
 for s in sorted(bys):
  z1=np.load(LOCAL/lm[s]['file']);z2=np.load(PROD/pm[s]['file']);c=z1['centers'].astype(float);p1=z1['p_keep'].astype(float);p2=z2['p_keep'].astype(float);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;base=max(0.,c[0]-stride/2);l1=logit(p1);l2=logit(p2);u=A*l1+(1-A)*l2+B*(l1-mov(l1,max(1,round(60/stride))))+BIAS;F,cc,dur,info=core.extract_decision_features(Path(s));sim=nr(np.asarray(F,'f4')-mu)@proto;cache[s]={'c':c,'u':u,'sim':sim,'stride':stride,'base':base,'dur':float(dur)}
 for qi in (q1,q2):
  t=cache[src[qi]];m=(t['c']>=st[qi])&(t['c']<en[qi]);support.extend(t['sim'][m].tolist())
 ex={(src[q1],round(st[q1],6),round(en[q1],6),1),(src[q2],round(st[q2],6),round(en[q2],6),1)}
 out={'schema':'asmr_nextgen_p11_rj278_two_keep_prototype_v1','authority':'EXPLORATORY_SINGLE_ALBUM_DIAGNOSTIC','q1_id':ids[q1],'q2_id':ids[q2],'query_similarity':float(Z[0]@Z[1]),'support':{'p10':float(np.quantile(support,.1)),'median':float(np.median(support)),'max':float(np.max(support))},'results':{}}
 for margin in (0.,.02,.04,.06,.08,.10):
  simthr=float(np.quantile(support,.1)-margin)
  for delta in (.5,1.,1.5,2.,3.):
   qb={'kt':0.,'dt':0.,'kc':0.,'dc':0.};qc=dict(qb)
   for s,t in cache.items():
    act=np.clip((t['sim']-simthr)/max(1e-6,1-simthr),0,1);uc=t['u']+delta*act;sp=[]
    for uu in (t['u'],uc):
     seg=select_segments(uu,frame_s=t['stride'],segment_cost=COST,min_keep_s=MIN);sp.append([[max(0,t['base']+x),min(t['dur'],t['base']+z)] for x,z in seg if z>x])
    for iv in bys[s]:
     yy=1 if iv.label=='KEEP' else 0
     if (s,round(iv.start,6),round(iv.end,6),yy) in ex:continue
     k0=ov(iv.start,iv.end,sp[0]);k1=ov(iv.start,iv.end,sp[1])
     if yy:qb['kt']+=iv.duration;qb['kc']+=k0;qc['kt']+=iv.duration;qc['kc']+=k1
     else:qb['dt']+=iv.duration;qb['dc']+=iv.duration-k0;qc['dt']+=iv.duration;qc['dc']+=iv.duration-k1
   bb=met(qb);cc=met(qc);key=f'm{margin:.2f}_d{delta:.1f}';out['results'][key]={'baseline':bb,'candidate':cc,'delta_accuracy':cc['accuracy']-bb['accuracy'],'delta_keep':cc['keep_recall']-bb['keep_recall'],'delta_delete':cc['delete_recall']-bb['delete_recall']};print(key,'dA',round(cc['accuracy']-bb['accuracy'],5),'dK',round(cc['keep_recall']-bb['keep_recall'],5),'dD',round(cc['delete_recall']-bb['delete_recall'],5),flush=True)
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
