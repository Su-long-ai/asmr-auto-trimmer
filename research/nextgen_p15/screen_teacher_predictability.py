from __future__ import annotations
import json, pathlib, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

ROOT=pathlib.Path(__file__).resolve().parents[2]
M2D=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz'
OF=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\openflam_exact12_center10_v1.npz')
OUT=ROOT/'research'/'nextgen_p15'/'m2d_to_openflam_teacher_predictability_v1.json'
DIMS=(8,16,32);ALPHAS=(1.,10.,100.,1000.)

def align():
 m=np.load(M2D,allow_pickle=True);o=np.load(OF,allow_pickle=True);mid=m['label_id'].astype(str);oid=o['ids'].astype(str);mi={x:i for i,x in enumerate(mid)};pairs=[]
 for j,x in enumerate(oid):
  if x in mi:pairs.append((mi[x],j,x))
 return m,o,pairs

def teacher_basic(S):
 S=S.astype(np.float32);return np.concatenate([S.mean(1),S.std(1),np.abs(np.diff(S,axis=1)).mean(1)],1).astype(np.float32)

def main():
 t0=time.time();m,o,pairs=align();ii=np.array([a for a,b,x in pairs]);jj=np.array([b for a,b,x in pairs]);X=m['X'][ii].astype(np.float32);T=teacher_basic(o['local'][jj]);g=m['group'][ii].astype(str);ids=np.array([x for a,b,x in pairs]);print('MATCH',len(X),'groups',len(set(g.tolist())),'X',X.shape,'T',T.shape,flush=True)
 outer=GroupKFold(n_splits=5);results={str(d):[] for d in DIMS};preds={str(d):np.full((len(X),d),np.nan,np.float32) for d in DIMS}
 folds=[]
 for fi,(tr,te) in enumerate(outer.split(np.zeros(len(X)),None,g)):
  # teacher PCA is fitted only on training albums; student input scaler also train-only.
  st=StandardScaler().fit(T[tr]);Ttr=st.transform(T[tr]);Tte=st.transform(T[te]);pmax=max(DIMS);tp=PCA(n_components=pmax,whiten=False,svd_solver='randomized',random_state=0).fit(Ttr);Ztr=tp.transform(Ttr);Zte=tp.transform(Tte)
  sx=StandardScaler().fit(X[tr]);A=sx.transform(X[tr]);B=sx.transform(X[te]);xp=PCA(n_components=min(128,len(tr)-1,A.shape[1]),whiten=True,svd_solver='randomized',random_state=0).fit(A);A=xp.transform(A);B=xp.transform(B)
  fd={'fold':fi,'held_groups':sorted(set(g[te].tolist())),'teacher_explained_32':float(tp.explained_variance_ratio_[:32].sum()),'dims':{}}
  inner=GroupKFold(n_splits=4)
  for d in DIMS:
   best=None
   for alpha in ALPHAS:
    sq=[];var=[];cors=[]
    for itr,iva in inner.split(np.zeros(len(tr)),None,g[tr]):
     # reuse outer train transforms; no label leakage, but validation remains held by album.
     reg=Ridge(alpha=alpha).fit(A[itr],Ztr[itr,:d]);q=reg.predict(A[iva]);z=Ztr[iva,:d]
     sq.append(float(np.sum((q-z)**2)));var.append(float(np.sum((z-z.mean(0,keepdims=True))**2)))
     cs=[]
     for k in range(d):
      if np.std(q[:,k])>1e-8 and np.std(z[:,k])>1e-8:cs.append(float(np.corrcoef(q[:,k],z[:,k])[0,1]))
     cors += cs
    score=1-sum(sq)/max(sum(var),1e-12);key=(score,float(np.mean(cors)) if cors else -1,-alpha)
    if best is None or key>best[0]:best=(key,alpha)
   alpha=best[1];reg=Ridge(alpha=alpha).fit(A,Ztr[:,:d]);q=reg.predict(B);preds[str(d)][te]=q
   mse=float(np.mean((q-Zte[:,:d])**2));den=float(np.mean((Zte[:,:d]-Ztr[:,:d].mean(0))**2));r2=1-mse/max(den,1e-12);cs=[]
   for k in range(d):
    if np.std(q[:,k])>1e-8 and np.std(Zte[:,k])>1e-8:cs.append(float(np.corrcoef(q[:,k],Zte[:,k])[0,1]))
   fd['dims'][str(d)]={'alpha':alpha,'held_r2_global':r2,'held_component_corr_mean':float(np.mean(cs)),'held_component_corr_median':float(np.median(cs))}
  folds.append(fd);print('FOLD',fi,json.dumps(fd,ensure_ascii=False),flush=True)
 # Aggregate is intentionally component-wise correlation only; teacher PCA bases differ by fold so raw predicted coordinates cannot be pooled across folds.
 agg={}
 for d in DIMS:
  vals=[f['dims'][str(d)] for f in folds];agg[str(d)]={'fold_r2_mean':float(np.mean([v['held_r2_global'] for v in vals])),'fold_r2_median':float(np.median([v['held_r2_global'] for v in vals])),'component_corr_mean':float(np.mean([v['held_component_corr_mean'] for v in vals])),'component_corr_median_of_folds':float(np.median([v['held_component_corr_median'] for v in vals]))}
 out={'schema':'asmr_nextgen_p15_m2d_to_openflam_teacher_predictability_v1','authority':'LABEL_FREE_OUTER_ALBUM_GROUP_HELDOUT_SCREEN','matched_rows':len(X),'groups':len(set(g.tolist())),'student':'frozen existing 3840D M2D interval features -> train-only StandardScaler/PCA128 -> Ridge','teacher':'OpenFLAM local basic 1536D -> train-only StandardScaler/PCA; no KEEP/DELETE labels used','dims':agg,'folds':folds,'elapsed_s':time.time()-t0,'next_gate':'Only if teacher axes have meaningful positive heldout predictability; then test distilled teacher coordinates as a P5 residual feature under nested album-heldout classification.'};OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('FINAL',json.dumps(agg,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
