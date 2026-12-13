from __future__ import annotations
import json,sys,math,time
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[2];LEG=Path(r'D:\cpod\speech_vad_eval');sys.path.insert(0,str(LEG));sys.path.insert(0,str(ROOT/'research'/'nextgen_p0'))
import asmr_v2_shadow as core
from benchmark import load_raw_intervals,canonicalize
DATA=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz';P5=ROOT/'research'/'nextgen_p5'/'dense_boundary_oof_curves_v1.json';LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json');OUT=ROOT/'research'/'nextgen_p11'/'fulltrack_crossdecision_query_diagnosis_v1.json'
GROUPS=['RJ343489','RJ375969','RJ278165','RJ377583','RJ01562477','RJ307073','RJ277473','RJ352004'];LAM=1.5;TOPN=220;MIN_SEP=18.
def nr(X):return X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-8)
def top5(A,yy,B,chunk=1024):
 out=[];P=A[yy==1];N=A[yy==0];kp=min(5,len(P));kn=min(5,len(N))
 for s in range(0,len(B),chunk):
  Q=B[s:s+chunk];sp=Q@P.T;sn=Q@N.T;pp=np.partition(sp,sp.shape[1]-kp,1)[:,-kp:].mean(1);nn=np.partition(sn,sn.shape[1]-kn,1)[:,-kn:].mean(1);out.append(pp-nn)
 return np.concatenate(out)
def choose(yy,s):
 v=np.unique(s);c=np.r_[v[0]-1e-6,(v[:-1]+v[1:])/2,v[-1]+1e-6];best=None
 for t in c:
  p=s>=t;kr=np.mean(p[yy==1]);dr=np.mean(~p[yy==0]);acc=np.mean(p==yy);key=(kr>=.9,acc,dr,-abs(t))
  if best is None or key>best[0]:best=(key,float(t))
 return best[1]
def kept(c,sp):return np.array([any(a<=x<b for a,b in sp) for x in c],bool)
def truth_at(src,c,truth):
 hits=[]
 for iv in truth.get(src,[]):
  if iv.start<=c<iv.end:
   overlap=max(0.,min(c+6,iv.end)-max(c-6,iv.start))/12.
   hits.append((overlap,iv.label,float(iv.start),float(iv.end)))
 if not hits:return None
 hits.sort(reverse=True);o,l,a,b=hits[0]
 return {'label':l,'overlap12':o,'truth_start':a,'truth_end':b,'reliable':bool(o>=.75)}
def main():
 z=np.load(DATA,allow_pickle=True);X=z['X'].astype('f4');y=z['y'].astype(int);g=z['group'].astype(str);f=z['fold'].astype(int)
 _,raw=load_raw_intervals(LABELS);truth=[iv for iv in canonicalize(raw) if iv.primary_eligible];bys=defaultdict(list)
 for iv in truth:bys[iv.source].append(iv)
 pd=json.load(open(P5,encoding='utf-8'));recs={r['source']:r for r in pd['source_records']};out={'schema':'asmr_nextgen_p11_fulltrack_crossdecision_query_diagnosis_v1','authority':'DEPLOYABLE_QUERY_SELECTION_RETROSPECTIVE_LABEL_CHECK','policy':{'lambda_memory':LAM,'topn_each_side':TOPN,'same_source_min_center_sep_s':MIN_SEP,'query_window_s':12,'truth_not_used_until_after_pair_selected':True},'groups':{}};t0=time.time()
 for gg in GROUPS:
  # fold derived from interval assets for this album
  inds=np.where(g==gg)[0];hold=int(f[inds[0]]);tr=f!=hold;mu=X[tr].mean(0,keepdims=True);A=nr(X[tr]-mu);yt=y[tr];gt=g[tr];inn=np.full(tr.sum(),np.nan)
  for tg in sorted(set(gt.tolist())):
   va=gt==tg;inn[va]=top5(A[~va],yt[~va],A[va])
  mt=choose(yt,inn);rows=[]
  for rec in recs.values():
   if rec['group']!=gg:continue
   s=rec['source'];F,c,dur,info=core.extract_decision_features(Path(s));Fz=nr(np.asarray(F,'f4')-mu);c=np.asarray(c,float);mm=top5(A,yt,Fz)-mt;dec=kept(c,rec['coarse_keep'])
   for i in range(len(c)):rows.append({'source':s,'center':float(c[i]),'z':Fz[i],'mm':float(mm[i]),'decision_keep':bool(dec[i])})
  K=[r for r in rows if r['decision_keep']];D=[r for r in rows if not r['decision_keep']]
  K=sorted(K,key=lambda r:r['mm'],reverse=True)[:TOPN];D=sorted(D,key=lambda r:r['mm'],reverse=True)[:TOPN]
  ZK=np.stack([r['z'] for r in K]);ZD=np.stack([r['z'] for r in D]);S=ZK@ZD.T;M=np.array([r['mm'] for r in K])[:,None]+np.array([r['mm'] for r in D])[None,:];score=S+LAM*M;flat=np.argsort(score.ravel())[::-1];pairs=[]
  for q in flat:
   a=int(q//len(D));b=int(q%len(D));ka,db=K[a],D[b]
   if ka['source']==db['source'] and abs(ka['center']-db['center'])<MIN_SEP:continue
   tk=truth_at(ka['source'],ka['center'],bys);td=truth_at(db['source'],db['center'],bys)
   pairs.append({'score':float(score[a,b]),'similarity':float(S[a,b]),'keep_side':{'source':ka['source'],'center':ka['center'],'memory_margin':ka['mm'],'truth':tk},'delete_side':{'source':db['source'],'center':db['center'],'memory_margin':db['mm'],'truth':td}})
   if len(pairs)>=10:break
  out['groups'][gg]={'windows':len(rows),'kept_windows':len([r for r in rows if r['decision_keep']]),'deleted_windows':len([r for r in rows if not r['decision_keep']]),'selected':pairs[0] if pairs else None,'top10':pairs}
  sel=pairs[0] if pairs else None;print('\nGROUP',gg,'windows',len(rows));print('SELECTED',json.dumps(sel,ensure_ascii=False) if sel else None,flush=True)
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('SAVED',OUT,'elapsed',round(time.time()-t0,1),flush=True)
if __name__=='__main__':main()


