from __future__ import annotations
import json
from pathlib import Path
import numpy as np

DATA=Path(r'research/nextgen_p1/generated/m2d_interval_dataset_v1.npz')
P5=Path(r'research/nextgen_p5/dense_boundary_oof_curves_v1.json')
OUT=Path(r'research/nextgen_p6/m2d_memory_zero_harm_rescue_oof_v1.json')

def normalize(X): return X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-8)
def top10_score(A,ya,B):
    S=B@A.T; p=S[:,ya==1]; n=S[:,ya==0]; kp=min(10,p.shape[1]);kn=min(10,n.shape[1])
    return np.partition(p,p.shape[1]-kp,axis=1)[:,-kp:].mean(1)-np.partition(n,n.shape[1]-kn,axis=1)[:,-kn:].mean(1)

def keepfrac(src,a,b,rec):
    kept=sum(max(0.,min(float(b),float(z))-max(float(a),float(x))) for x,z in rec[src]['coarse_keep'])
    return min(1.,max(0.,kept/(float(b)-float(a))))

def main():
 z=np.load(DATA,allow_pickle=True);X=z['X'].astype(np.float32);y=z['y'].astype(int);g=z['group'].astype(str);f=z['fold'].astype(int);src=z['source'].astype(str);st=z['start'];en=z['end'];dur=z['duration']
 d=json.loads(P5.read_text(encoding='utf-8'));rec={r['source']:r for r in d['source_records']};pf=np.array([keepfrac(s,a,b,rec) for s,a,b in zip(src,st,en)]);base=pf>=.5
 final=base.copy();folds=[]
 for hold in sorted(set(f.tolist())):
  tr=f!=hold;te=f==hold;mu=X[tr].mean(0,keepdims=True);Atr=normalize(X[tr]-mu);Ate=normalize(X[te]-mu);ytr=y[tr];gtr=g[tr]
  inner=np.full(tr.sum(),np.nan)
  for gg in sorted(set(gtr.tolist())):
   va=gtr==gg;rr=~va;inner[va]=top10_score(Atr[rr],ytr[rr],Atr[va])
  pool=(~base[tr]); vals=np.unique(inner[pool]); best=None
  # strict zero observed DELETE harm on training rescue pool; maximize rescued KEEP seconds, then count, then higher threshold
  for t in vals:
   r0=pool&(inner>=t); harm=int(np.sum(r0&(ytr==0))); fix=int(np.sum(r0&(ytr==1))); fixs=float(dur[tr][r0&(ytr==1)].sum())
   if harm==0 and fix>0:
    key=(fixs,fix,float(t))
    if best is None or key>best[0]: best=(key,float(t),fix,fixs)
  testscore=top10_score(Atr,ytr,Ate)
  if best is None:
   t=float('inf');trainfix=0;trainfixs=0.;rescue=np.zeros(te.sum(),bool)
  else:
   _,t,trainfix,trainfixs=best;rescue=(~base[te])&(testscore>=t)
  final[np.where(te)[0][rescue]]=True
  fix=int(np.sum(rescue&(y[te]==1)));harm=int(np.sum(rescue&(y[te]==0)));fixs=float(dur[te][rescue&(y[te]==1)].sum());harms=float(dur[te][rescue&(y[te]==0)].sum())
  folds.append({'fold':int(hold),'test_groups':sorted(set(g[te].tolist())),'threshold':None if not np.isfinite(t) else float(t),'train_zero_harm_fix':trainfix,'train_zero_harm_fix_s':trainfixs,'heldout_fix':fix,'heldout_harm':harm,'heldout_fix_s':fixs,'heldout_harm_s':harms})
  print('FOLD',folds[-1],flush=True)
 def met(p):return {'accuracy':float(np.mean(p==y)),'keep_recall':float(np.mean(p[y==1])),'delete_recall':float(np.mean(~p[y==0]))}
 out={'schema':'asmr_nextgen_p6_m2d_memory_zero_harm_rescue_oof_v1','protocol':'outer album-group fold; centered top10 cosine memory; rescue threshold chosen only on training-group OOF scores with zero observed DELETE harm; applies only where frozen P5 predicts DELETE','baseline':met(base),'candidate':met(final),'folds':folds,'net_count':int(np.sum((final!=base)&(y==1))-np.sum((final!=base)&(y==0))),'rescued_keep_s':float(dur[(final!=base)&(y==1)].sum()),'new_false_keep_s':float(dur[(final!=base)&(y==0)].sum())}
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('FINAL',json.dumps(out,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
