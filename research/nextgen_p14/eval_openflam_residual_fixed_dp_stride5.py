from __future__ import annotations
import json,pathlib,math
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
import sys
ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str((ROOT/'research/nextgen_p2').resolve()))
from segment_dp import select_segments
TRAIN=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\openflam_exact12_center10_v1.npz');TMETA=TRAIN.with_suffix('.json')
CAND=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\openflam_p5_candidate_band_stride5_v1.npz')
P5=ROOT/'research/nextgen_p5'/'dense_boundary_oof_curves_v1.json';FOLDRES=ROOT/'research/nextgen_p14'/'openflam_p5_exact12_nested_groupcv_v1.json'
LIDX=ROOT/'research/nextgen_p2/generated/oof_window_model_fulltrack/index.json';IIDX=ROOT/'research/nextgen_p2/generated/oof_timelines/index.json'
LDIR=LIDX.parent;IDIR=IIDX.parent;OUT=ROOT/'research/nextgen_p14'/'openflam_residual_fixed_dp_outer5_stride5_v1.json'
LAM=np.array([0,.02,.05,.08,.10,.15,.20,.30,.40,.50,.75,1.0],float)

def logit(p):p=np.clip(np.asarray(p,float),1e-6,1-1e-6);return np.log(p/(1-p))
def p5in(f):p=np.clip(.02+.96*np.asarray(f,float),1e-5,1-1e-5);return np.log(p/(1-p))
def overlap(sp,a,b):return sum(max(0.,min(b,float(z))-max(a,float(x))) for x,z in sp)
def rates(y,p):
 y=np.asarray(y,int);p=np.asarray(p,bool);return {'accuracy':float(np.mean(y==p)),'keep_recall':float(np.mean(p[y==1])) if np.any(y==1) else None,'delete_recall':float(np.mean(~p[y==0])) if np.any(y==0) else None,'tp':int(np.sum(p&(y==1))),'tn':int(np.sum((~p)&(y==0))),'fp':int(np.sum(p&(y==0))),'fn':int(np.sum((~p)&(y==1)))}
def mov(x,n):
 x=np.asarray(x,float);cs=np.r_[0.,np.cumsum(x)];o=np.empty_like(x)
 for i in range(len(x)):
  a=max(0,i-n//2);b=min(len(x),a+n);a=max(0,b-n);o[i]=(cs[b]-cs[a])/max(1,b-a)
 return o
def main():
 z=np.load(TRAIN,allow_pickle=True);S=z['local'].astype(np.float32);y=z['y'].astype(int);g=z['groups'].astype(str);tm=json.load(open(TMETA,encoding='utf-8'))['rows_meta'];X=np.concatenate([S.mean(1),S.std(1),np.abs(np.diff(S,axis=1)).mean(1)],1).astype(np.float32)
 p5=json.load(open(P5,encoding='utf-8'));rec={r['source']:r for r in p5['source_records']};gf={r['group']:int(r['fold']) for r in p5['source_records']}
 tf=np.array([overlap(rec[r['source']]['coarse_keep'],float(r['start_s']),float(r['end_s']))/(float(r['end_s'])-float(r['start_s'])) for r in tm]);tl=p5in(tf);rowfold=np.array([gf[x] for x in g],int)
 cz=np.load(CAND,allow_pickle=True);CX=cz['features'].astype(np.float32);cc=cz['centers'].astype(float);cg=cz['groups'].astype(str);cs=cz['sources'].astype(str);cf=np.array([overlap(rec[s]['coarse_keep'],max(0,c-6),c+6)/12. for s,c in zip(cs,cc)]);cl=p5in(cf);cp=np.full(len(CX),np.nan)
 fr=json.load(open(FOLDRES,encoding='utf-8'));foldsel={int(f['fold']):f['recipes']['p5_plus_local_basic'] for f in fr['folds']}
 # strict outer-fold OpenFLAM probabilities: every candidate window is scored by a model excluding its entire P5 fold.
 for fold,s in foldsel.items():
  held=set(fr['folds'][fold]['held_groups']);tr=~np.isin(g,list(held));ix=np.where(np.isin(cg,list(held)))[0]
  if not len(ix):continue
  pc=int(s['pca']);C=float(s['C']);sc=StandardScaler().fit(X[tr]);A=sc.transform(X[tr]);B=sc.transform(CX[ix]);pca=PCA(n_components=pc,whiten=True,svd_solver='randomized',random_state=0).fit(A);A=pca.transform(A);B=pca.transform(B);m=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(np.c_[tl[tr],A],y[tr]);cp[ix]=m.predict_proba(np.c_[cl[ix],B])[:,1]
 assert np.isfinite(cp).all(),np.sum(~np.isfinite(cp))
 cres=logit(cp)-cl
 # reconstruct exact frozen P5 full timeline utility.
 li=json.load(open(LIDX,encoding='utf-8'));ii=json.load(open(IIDX,encoding='utf-8'));lm={r['source']:r for r in li['rows']};im={r['source']:r for r in ii['rows']}
 sources=sorted(set(r['source'] for r in tm));curves={};maxerr=0.
 for src in sources:
  if src not in lm or src not in im:continue
  a=np.load(LDIR/lm[src]['file']);b=np.load(IDIR/im[src]['file']);c=a['centers'].astype(float);p1=a['p_keep'].astype(float);p2=b['p_keep'].astype(float);stride=float(np.median(np.diff(c)));l1=logit(p1);l2=logit(p2);ctx=mov(l1,max(1,round(60/stride)));u=.15*l1+.85*l2+.25*(l1-ctx)+.25
  # residual is piecewise on the exact 10s teacher windows; overlap at edges is averaged.
  rr=np.zeros_like(u);cnt=np.zeros_like(u);ix=np.where(cs==src)[0]
  for j in ix:
   m=np.abs(c-cc[j])<=5.000001;rr[m]+=cres[j];cnt[m]+=1
  m=cnt>0;rr[m]/=cnt[m]
  curves[src]=(c,u,rr,stride,float(a['duration']))
  # validate lambda0 against stored coarse geometry via exact labeled fraction rather than boundary equality.
 print('CURVES',len(curves),'cand_prob_range',float(cp.min()),float(cp.max()),'residual_q',np.quantile(cres,[0,.05,.25,.5,.75,.95,1]).round(3).tolist(),flush=True)
 # spans + exact-row predictions for every lambda
 pred_by={};frac_by={};geom={}
 for lam in LAM:
  spans={};total=0;segs=0
  for src,r in rec.items():
   if src not in curves:sp=[tuple(x) for x in r['coarse_keep']]
   else:
    c,u,rr,stride,dur=curves[src];sg=select_segments(u+lam*rr,frame_s=stride,segment_cost=4.,min_keep_s=6.);base=max(0.,float(c[0]-stride/2));sp=[(max(0.,base+a),min(dur,base+b)) for a,b in sg if b>a]
   spans[src]=sp;total+=sum(b-a for a,b in sp);segs+=len(sp)
  frac=np.array([overlap(spans[r['source']],float(r['start_s']),float(r['end_s']))/(float(r['end_s'])-float(r['start_s'])) for r in tm]);pred=frac>=.5;pred_by[float(lam)]=pred;frac_by[float(lam)]=frac;geom[float(lam)]={'keep_hours':total/3600,'segments':segs,'metrics':rates(y,pred)}
 print('LAMBDA_TABLE',json.dumps({str(k):v for k,v in geom.items()},ensure_ascii=False),flush=True)
 # outer fold selects lambda on other folds; KEEP cannot underperform lambda0 on training rows.
 final=np.zeros(len(y),bool);chosen={}
 for fold in sorted(set(rowfold.tolist())):
  tr=rowfold!=fold;te=rowfold==fold;base=rates(y[tr],pred_by[0.0][tr]);best=None
  for lam in LAM:
   m=rates(y[tr],pred_by[float(lam)][tr]);safe=m['keep_recall']+1e-12>=base['keep_recall'];key=(1 if safe else 0,m['accuracy'],m['delete_recall'],-float(lam))
   if best is None or key>best[0]:best=(key,float(lam),m)
  _,lam,m=best;final[te]=pred_by[lam][te];chosen[fold]={'lambda':lam,'train':m,'held':rates(y[te],final[te]),'held_groups':sorted(set(g[te].tolist()))}
 basepred=pred_by[0.0];bm=rates(y,basepred);fm=rates(y,final);changes=[]
 for i,r in enumerate(tm):
  if basepred[i]!=final[i]:changes.append({'id':r['id'],'group':r['group'],'kind':r['kind'],'source':r['source'],'fold':int(rowfold[i]),'lambda':chosen[int(rowfold[i])]['lambda'],'base_fraction':float(frac_by[0.0][i]),'selected_fraction':float(frac_by[chosen[int(rowfold[i])]['lambda']][i]),'fix':bool(basepred[i]!=(y[i]==1) and final[i]==(y[i]==1)),'harm':bool(basepred[i]==(y[i]==1) and final[i]!=(y[i]==1))})
 # independent A/B geometry uses the lambda selected without fold-4 labels? The selected lambda for fold4 uses folds0-3 only; report only geometry outcome.
 ab=[];src=r'D:\ASMR\RJ343489\03 左耳.wav';lf=gf['RJ343489'];lam=chosen[lf]['lambda']
 if src in curves:
  c,u,rr,stride,dur=curves[src];sg=select_segments(u+lam*rr,frame_s=stride,segment_cost=4.,min_keep_s=6.);base=max(0.,float(c[0]-stride/2));sp=[(max(0.,base+a),min(dur,base+b)) for a,b in sg if b>a]
  for name,a,b in [('A',1434.967741935484,1446.967741935484),('B',1524.,1536.)]:
   bf=overlap(rec[src]['coarse_keep'],a,b)/(b-a);nf=overlap(sp,a,b)/(b-a);ab.append({'clip':name,'human_truth':'DELETE','fold':lf,'lambda_selected_without_fold_labels':lam,'p5_fraction':bf,'residual_dp_fraction':nf,'p5_pred':'KEEP' if bf>=.5 else 'DELETE','residual_dp_pred':'KEEP' if nf>=.5 else 'DELETE'})
 out={'schema':'asmr_nextgen_p14_openflam_residual_fixed_dp_outer5_stride5_v1','authority':'OUTER_P5_FOLD_HELDOUT; OPENFLAM_HEAD_EXCLUDES_ENTIRE_HELD_FOLD; LAMBDA_SELECTED_ON_OTHER_FOLDS; CURRENT_AB_LABELS_UNUSED','residual_definition':'logit(P5+OpenFLAM interval probability) - transformed P5 keep-fraction logit; applied as lambda*residual to frozen P5 full-frame utility only inside 10s teacher windows; original DP cost=4,min_keep=6 unchanged','lambda_grid':LAM.tolist(),'lambda_table':{str(k):v for k,v in geom.items()},'fold_selection':chosen,'p5_reconstructed':bm,'residual_dp':fm,'delta':{'accuracy':fm['accuracy']-bm['accuracy'],'keep_recall':fm['keep_recall']-bm['keep_recall'],'delete_recall':fm['delete_recall']-bm['delete_recall']},'changes':{'n':len(changes),'fixes':sum(x['fix'] for x in changes),'harms':sum(x['harm'] for x in changes),'rows':changes},'independent_AB':ab,'candidate_residual_quantiles':np.quantile(cres,[0,.05,.25,.5,.75,.95,1]).tolist()}
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('FINAL',json.dumps({k:v for k,v in out.items() if k not in ('lambda_table','fold_selection')},ensure_ascii=False,indent=2)[:30000],flush=True);print('FOLDS',json.dumps(chosen,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()

