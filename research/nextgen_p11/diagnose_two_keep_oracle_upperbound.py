from __future__ import annotations
import json,sys,itertools,time
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[2];LEG=Path(r'D:\cpod\speech_vad_eval');sys.path.insert(0,str(LEG));sys.path.insert(0,str(ROOT/'research'/'nextgen_p0'));sys.path.insert(0,str(ROOT/'research'/'nextgen_p2'))
import asmr_v2_shadow as core
from benchmark import load_raw_intervals,canonicalize
from segment_dp import select_segments
from eval_dualhead_dp_oof import logit,mov,ov
DATA=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz';LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack';PROD=ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines';LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json');OUT=ROOT/'research'/'nextgen_p11'/'two_keep_oracle_upperbound_v1.json'
GROUPS=['RJ343489','RJ375969','RJ278165','RJ377583','RJ01562477','RJ307073'];A=.15;B=.25;BIAS=.25;COST=4.;MIN=6.;MARGINS=(0.,.04,.08);DELTAS=(1.,1.5,2.,3.)
def nr(X):return X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-8)
def met(q):
 d=q['kt']+q['dt'];return {'accuracy':(q['kc']+q['dc'])/d,'keep_recall':q['kc']/q['kt'] if q['kt'] else None,'delete_recall':q['dc']/q['dt'] if q['dt'] else None,**q}
def main():
 z=np.load(DATA,allow_pickle=True);X=z['X'].astype('f4');y=z['y'].astype(int);g=z['group'].astype(str);f=z['fold'].astype(int);src=z['source'].astype(str);st=z['start'].astype(float);en=z['end'].astype(float);ids=z['label_id'].astype(str)
 _,raw=load_raw_intervals(LABELS);truth=[iv for iv in canonicalize(raw) if iv.primary_eligible];T=defaultdict(list)
 for iv in truth:T[iv.group].append(iv)
 V={(iv.source,round(iv.start,6),round(iv.end,6),1 if iv.label=='KEEP' else 0) for iv in truth};eligible=np.array([(s,round(a,6),round(b,6),int(q)) in V for s,a,b,q in zip(src,st,en,y)])
 li=json.load(open(LOCAL/'index.json',encoding='utf-8'));pi=json.load(open(PROD/'index.json',encoding='utf-8'));lm={r['source']:r for r in li['rows']};pm={r['source']:r for r in pi['rows']};out={'schema':'asmr_nextgen_p11_two_keep_oracle_upperbound_v1','authority':'ORACLE_DIAGNOSTIC_NOT_DEPLOYABLE','grid':{'margins':MARGINS,'deltas':DELTAS},'groups':{}};t0=time.time()
 for gg in GROUPS:
  keep_ix=np.where((g==gg)&eligible&(y==1))[0];hold=int(f[keep_ix[0]]);mu=X[f!=hold].mean(0,keepdims=True);Z=nr(X-mu);bys=defaultdict(list)
  for iv in T[gg]:bys[iv.source].append(iv)
  cache={}
  for s in sorted(bys):
   z1=np.load(LOCAL/lm[s]['file']);z2=np.load(PROD/pm[s]['file']);c=z1['centers'].astype(float);p1=z1['p_keep'].astype(float);p2=z2['p_keep'].astype(float);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;base=max(0.,c[0]-stride/2);l1=logit(p1);l2=logit(p2);u=A*l1+(1-A)*l2+B*(l1-mov(l1,max(1,round(60/stride))))+BIAS;F,cc,dur,info=core.extract_decision_features(Path(s));cache[s]={'c':c,'u':u,'Fz':nr(np.asarray(F,'f4')-mu),'stride':stride,'base':base,'dur':float(dur)}
  # baseline spans once; metrics re-evaluated excluding each oracle pair
  for s,t in cache.items():
   seg=select_segments(t['u'],frame_s=t['stride'],segment_cost=COST,min_keep_s=MIN);t['base_sp']=[[max(0,t['base']+a),min(t['dur'],t['base']+b)] for a,b in seg if b>a]
  pair_rows=[]
  for ia,ib in itertools.combinations(keep_ix.tolist(),2):
   proto=nr(Z[[ia,ib]].mean(0,keepdims=True))[0];psim=float(Z[ia]@Z[ib]);support=[]
   for qi in (ia,ib):
    t=cache[src[qi]];m=(t['c']>=st[qi])&(t['c']<en[qi]);support.extend((t['Fz'][m]@proto).tolist())
   if not support:continue
   ex={(src[ia],round(st[ia],6),round(en[ia],6),1),(src[ib],round(st[ib],6),round(en[ib],6),1)}
   # baseline excluding pair
   qb={'kt':0.,'dt':0.,'kc':0.,'dc':0.}
   for s,ivs in bys.items():
    for iv in ivs:
     yy=1 if iv.label=='KEEP' else 0
     if (s,round(iv.start,6),round(iv.end,6),yy) in ex:continue
     k=ov(iv.start,iv.end,cache[s]['base_sp'])
     if yy:qb['kt']+=iv.duration;qb['kc']+=k
     else:qb['dt']+=iv.duration;qb['dc']+=iv.duration-k
   bm=met(qb);best=None;safe=None
   for margin in MARGINS:
    th=float(np.quantile(support,.10)-margin)
    simact={s:np.clip((t['Fz']@proto-th)/max(1e-6,1-th),0,1) for s,t in cache.items()}
    for delta in DELTAS:
     qc={'kt':0.,'dt':0.,'kc':0.,'dc':0.};sp={}
     for s,t in cache.items():
      seg=select_segments(t['u']+delta*simact[s],frame_s=t['stride'],segment_cost=COST,min_keep_s=MIN);sp[s]=[[max(0,t['base']+a),min(t['dur'],t['base']+b)] for a,b in seg if b>a]
     for s,ivs in bys.items():
      for iv in ivs:
       yy=1 if iv.label=='KEEP' else 0
       if (s,round(iv.start,6),round(iv.end,6),yy) in ex:continue
       k=ov(iv.start,iv.end,sp[s])
       if yy:qc['kt']+=iv.duration;qc['kc']+=k
       else:qc['dt']+=iv.duration;qc['dc']+=iv.duration-k
     cm=met(qc);row={'margin':margin,'delta':delta,'candidate':cm,'d_accuracy':cm['accuracy']-bm['accuracy'],'d_keep':cm['keep_recall']-bm['keep_recall'],'d_delete':cm['delete_recall']-bm['delete_recall']}
     if best is None or (row['d_accuracy'],row['d_keep'],row['d_delete'])>(best['d_accuracy'],best['d_keep'],best['d_delete']):best=row
     if row['d_delete']>=-.02 and (safe is None or (row['d_keep'],row['d_accuracy'])>(safe['d_keep'],safe['d_accuracy'])):safe=row
   pair_rows.append({'q1':ids[ia],'q2':ids[ib],'pair_similarity':psim,'baseline':bm,'best_accuracy':best,'best_delete_loss_le_2pp':safe})
  bestA=max(pair_rows,key=lambda r:r['best_accuracy']['d_accuracy']);safe_rows=[r for r in pair_rows if r['best_delete_loss_le_2pp'] is not None];bestS=max(safe_rows,key=lambda r:(r['best_delete_loss_le_2pp']['d_keep'],r['best_delete_loss_le_2pp']['d_accuracy'])) if safe_rows else None
  out['groups'][gg]={'keep_candidates':int(len(keep_ix)),'pairs':len(pair_rows),'oracle_best_accuracy':bestA,'oracle_best_safe':bestS}
  print('\nGROUP',gg,'K',len(keep_ix),'pairs',len(pair_rows));print(' BEST_A',bestA);print(' BEST_SAFE',bestS,flush=True)
 out['elapsed_s']=time.time()-t0;OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('SAVED',OUT,'elapsed',round(out['elapsed_s'],1),flush=True)
if __name__=='__main__':main()
