from __future__ import annotations
import json,pathlib,time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT=pathlib.Path('.').resolve()
MX=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\m2d_p5_candidate_band_stride5_v1.npz')
OF=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\openflam_p5_candidate_band_stride5_v1.npz')
OUT=ROOT/'research'/'nextgen_p17'/'unlabeled_teacher_scaling_curve_v1.json'
SIZES=(256,512,1024,2048)
ALPHAS=(10.,100.,1000.)
SEEDS=(17,43,89)

def balanced_subset(indices, groups, n, seed):
    if n>=len(indices):return indices.copy()
    rng=np.random.default_rng(seed); ug=sorted(set(groups[indices].tolist())); buckets={g:indices[groups[indices]==g].copy() for g in ug}
    for g in ug:rng.shuffle(buckets[g])
    chosen=[]; ptr={g:0 for g in ug}
    while len(chosen)<n:
        progressed=False
        for g in ug:
            if len(chosen)>=n:break
            if ptr[g]<len(buckets[g]):chosen.append(int(buckets[g][ptr[g]]));ptr[g]+=1;progressed=True
        if not progressed:break
    return np.array(chosen,dtype=int)

def eval_pair(A,B,Z,V,gtr,train_global,test_global):
    # alpha is selected by 4-way group CV within the selected pair set only.
    best=None
    if len(set(gtr.tolist()))>=4:
      cv=GroupKFold(n_splits=4)
      for al in ALPHAS:
        sq=var=0.;cs=[]
        for it,iv in cv.split(np.zeros(len(A)),None,gtr):
          m=Ridge(alpha=al).fit(A[it],Z[it]);q=m.predict(A[iv]);zz=Z[iv];sq+=float(np.sum((q-zz)**2));var+=float(np.sum((zz-zz.mean(0))**2))
          for k in range(Z.shape[1]):
            if np.std(q[:,k])>1e-8 and np.std(zz[:,k])>1e-8:cs.append(float(np.corrcoef(q[:,k],zz[:,k])[0,1]))
        key=(1-sq/max(var,1e-12),float(np.mean(cs)) if cs else -1,-al)
        if best is None or key>best[0]:best=(key,al)
      al=best[1]
    else: al=100.
    m=Ridge(alpha=al).fit(A,Z);q=m.predict(B);mse=float(np.mean((q-V)**2));den=float(np.mean((V-Z.mean(0))**2));cs=[]
    for k in range(V.shape[1]):
      if np.std(q[:,k])>1e-8 and np.std(V[:,k])>1e-8:cs.append(float(np.corrcoef(q[:,k],V[:,k])[0,1]))
    return {'alpha':float(al),'r2':1-mse/max(den,1e-12),'corr_mean':float(np.mean(cs)),'corr_median':float(np.median(cs))}

def main():
    t0=time.time();mz=np.load(MX,allow_pickle=True);oz=np.load(OF,allow_pickle=True);X=mz['X'].astype(np.float32);T=oz['features'].astype(np.float32);g=mz['groups'].astype(str);assert len(X)==len(T)==3380;assert np.array_equal(g,oz['groups'].astype(str));print('DATA',X.shape,T.shape,'groups',len(set(g.tolist())),flush=True)
    outer=GroupKFold(n_splits=5);folds=[];agg={str(n):[] for n in SIZES};agg['all']=[]
    for fi,(tr,te) in enumerate(outer.split(np.zeros(len(X)),None,g)):
      # Transforms fit on all outer-train unlabeled pairs; pair-count experiment only changes regression supervision count.
      ts=StandardScaler().fit(T[tr]);TT=ts.transform(T[tr]);TV=ts.transform(T[te]);tp=PCA(n_components=8,svd_solver='randomized',random_state=0).fit(TT);Zall=tp.transform(TT);V=tp.transform(TV)
      xs=StandardScaler().fit(X[tr]);AX=xs.transform(X[tr]);BX=xs.transform(X[te]);xp=PCA(n_components=128,whiten=True,svd_solver='randomized',random_state=0).fit(AX);Aall=xp.transform(AX);B=xp.transform(BX)
      # map global index -> row in Aall/Zall
      loc={int(v):i for i,v in enumerate(tr)};fd={'fold':fi,'held_groups':sorted(set(g[te].tolist())),'train_n':len(tr),'test_n':len(te),'teacher_explained8':float(tp.explained_variance_ratio_[:8].sum()),'sizes':{}}
      for n in SIZES:
        rr=[]
        for sd in SEEDS:
          sub=balanced_subset(tr,g,min(n,len(tr)),1000*fi+sd);li=np.array([loc[int(x)] for x in sub]);res=eval_pair(Aall[li],B,Zall[li],V,g[sub],sub,te);rr.append(res)
        m={'r2_mean_seeds':float(np.mean([x['r2'] for x in rr])),'r2_min_seed':float(np.min([x['r2'] for x in rr])),'corr_mean_seeds':float(np.mean([x['corr_mean'] for x in rr])),'runs':rr};fd['sizes'][str(n)]=m;agg[str(n)].append(m)
      res=eval_pair(Aall,B,Zall,V,g[tr],tr,te);fd['sizes']['all']=res;agg['all'].append(res);folds.append(fd);print('FOLD',fi,json.dumps({'held':fd['held_groups'],'sizes':{k:{kk:vv for kk,vv in v.items() if kk!='runs'} if isinstance(v,dict) else v for k,v in fd['sizes'].items()}},ensure_ascii=False),flush=True)
    summary={}
    for k,vals in agg.items():
      if k=='all':summary[k]={'r2_mean':float(np.mean([v['r2'] for v in vals])),'r2_median':float(np.median([v['r2'] for v in vals])),'corr_mean':float(np.mean([v['corr_mean'] for v in vals]))}
      else:summary[k]={'r2_mean':float(np.mean([v['r2_mean_seeds'] for v in vals])),'r2_median_fold':float(np.median([v['r2_mean_seeds'] for v in vals])),'corr_mean':float(np.mean([v['corr_mean_seeds'] for v in vals])),'r2_worst_seed_fold_mean':float(np.mean([v['r2_min_seed'] for v in vals]))}
    out={'schema':'asmr_nextgen_p17_unlabeled_teacher_scaling_curve_v1','authority':'LABEL_FREE_OUTER_ALBUM_GROUP_HELDOUT; 3380 P5-CANDIDATE WINDOWS; TRANSFORMS TRAIN-FOLD ONLY','data':{'rows':len(X),'groups':len(set(g.tolist())),'student_dim':X.shape[1],'teacher_dim':T.shape[1]},'reference_exact246':{'p15_groupkfold_r2_mean':0.4735607263186177,'p16_samefold_r2_mean':0.5235356095916475},'sizes':summary,'folds':folds,'elapsed_s':time.time()-t0};OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('FINAL',json.dumps(summary,ensure_ascii=False,indent=2),'elapsed',round(out['elapsed_s'],1),flush=True)
if __name__=='__main__':main()
