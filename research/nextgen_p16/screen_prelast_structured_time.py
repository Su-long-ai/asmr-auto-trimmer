from __future__ import annotations
import json,pathlib,time
from collections import defaultdict
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
ROOT=pathlib.Path(__file__).resolve().parents[2];SUM=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz';TOK=pathlib.Path(r'D:\ASMR\_P7_CACHE\m2d_prelast_2s_crops_v1.npz');OF=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\openflam_exact12_center10_v1.npz');OUT=ROOT/'research'/'nextgen_p16'/'prelast_structured_time_teacher_predictability_v1.json';ALPHAS=(1.,10.,100.,1000.)
def teacher_basic(S):S=S.astype(np.float32);return np.concatenate([S.mean(1),S.std(1),np.abs(np.diff(S,axis=1)).mean(1)],1).astype(np.float32)
def interp_time_features(t,v,a,b,nout):
 order=np.argsort(t);t=np.asarray(t)[order];v=np.asarray(v,np.float32)[order];tt=np.linspace(a,b,nout,endpoint=False)+(b-a)/(2*nout);o=np.empty((nout,v.shape[1]),np.float32)
 # deduplicate identical positions by averaging
 u=np.unique(t); vv=np.stack([v[t==x].mean(0) for x in u])
 if len(u)==1:o[:]=vv[0]
 else:
  for d in range(v.shape[1]):o[:,d]=np.interp(tt,u,vv[:,d],left=vv[0,d],right=vv[-1,d])
 return o.reshape(-1)
def build(z,smap,ids,nout):
 zid=z['label_id'].astype(str);starts=z['start'].astype(float);H=z['tokens'];by=defaultdict(list)
 for i,x in enumerate(zid):
  if x in ids:by[x].append(i)
 out={}
 for x in ids:
  ix=by[x];ts=[];vs=[]
  for i in ix:
   A=H[i,1:].astype(np.float32).reshape(5,12,768).mean(0)
   pos=starts[i]+(np.arange(12)+.5)*(2.0/12.0);ts.extend(pos.tolist());vs.extend(A)
  j=smap[x];a=float(S['start'][j]);b=float(S['end'][j]);out[x]=interp_time_features(np.array(ts),np.stack(vs),a,b,nout)
 return np.stack([out[x] for x in ids])
def evalx(X,T,g,fold):
 rr=[]
 for of in sorted(set(fold.tolist())):
  tr=fold!=of;te=fold==of;st=StandardScaler().fit(T[tr]);TT=st.transform(T[tr]);TV=st.transform(T[te]);tp=PCA(n_components=8,svd_solver='randomized',random_state=0).fit(TT);Z=tp.transform(TT);V=tp.transform(TV);sx=StandardScaler().fit(X[tr]);A=sx.transform(X[tr]);B=sx.transform(X[te]);xp=PCA(n_components=min(128,A.shape[0]-1,A.shape[1]),whiten=True,svd_solver='randomized',random_state=0).fit(A);A=xp.transform(A);B=xp.transform(B);inner=GroupKFold(n_splits=4);best=None
  for al in ALPHAS:
   sq=var=0.;cs=[]
   for it,iv in inner.split(np.zeros(len(A)),None,g[tr]):
    m=Ridge(alpha=al).fit(A[it],Z[it]);q=m.predict(A[iv]);zz=Z[iv];sq+=float(np.sum((q-zz)**2));var+=float(np.sum((zz-zz.mean(0))**2));cs += [float(np.corrcoef(q[:,k],zz[:,k])[0,1]) for k in range(8) if np.std(q[:,k])>1e-8 and np.std(zz[:,k])>1e-8]
   key=(1-sq/max(var,1e-12),float(np.mean(cs)),-al)
   if best is None or key>best[0]:best=(key,al)
  al=best[1];m=Ridge(alpha=al).fit(A,Z);q=m.predict(B);mse=float(np.mean((q-V)**2));den=float(np.mean((V-Z.mean(0))**2));cs=[float(np.corrcoef(q[:,k],V[:,k])[0,1]) for k in range(8) if np.std(q[:,k])>1e-8 and np.std(V[:,k])>1e-8];rr.append({'fold':int(of),'alpha':al,'r2':1-mse/max(den,1e-12),'corr_mean':float(np.mean(cs)),'held_groups':sorted(set(g[te].tolist()))})
 return {'r2_mean':float(np.mean([x['r2'] for x in rr])),'r2_median':float(np.median([x['r2'] for x in rr])),'corr_mean':float(np.mean([x['corr_mean'] for x in rr])),'folds':rr}
def main():
 global S
 t0=time.time();S=np.load(SUM,allow_pickle=True);O=np.load(OF,allow_pickle=True);Tz=np.load(TOK,allow_pickle=True);smap={x:i for i,x in enumerate(S['label_id'].astype(str))};oid=O['ids'].astype(str);avail=set(Tz['label_id'].astype(str));ids=[x for x in oid if x in smap and x in avail];si=np.array([smap[x] for x in ids]);om={x:i for i,x in enumerate(oid)};oj=np.array([om[x] for x in ids]);T=teacher_basic(O['local'][oj]);g=S['group'][si].astype(str);fold=S['fold'][si].astype(int);out={'schema':'asmr_nextgen_p16_prelast_structured_time_teacher_predictability_v1','authority':'LABEL_FREE_OUTER_ALBUM_FOLD_HELDOUT; FREQUENCY-POOLED PRELAST PATCH TOKENS RETAIN ABSOLUTE TEMPORAL ORDER','rows':len(ids),'baseline_same_fold_summary3840_r2':0.5235356095916475,'recipes':{}}
 for n in (16,32):
  X=build(Tz,smap,ids,n);print('TIME',n,'shape',X.shape,flush=True);res=evalx(X,T,g,fold);out['recipes'][f'prelast_time{n}_flat']=res;print('TIME',n,json.dumps({k:v for k,v in res.items() if k!='folds'},ensure_ascii=False),flush=True)
 out['elapsed_s']=time.time()-t0;OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('SAVED',OUT,'elapsed',round(out['elapsed_s'],2),flush=True)
if __name__=='__main__':main()
