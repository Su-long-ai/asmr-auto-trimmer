from __future__ import annotations
import json, pathlib, sys, math, time
import numpy as np
from scipy.ndimage import convolve1d
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

ROOT=pathlib.Path('.').resolve();sys.path.insert(0,str((ROOT/'research/nextgen_p2').resolve()));from segment_dp import select_segments
LEG=pathlib.Path(r'D:\cpod\speech_vad_eval');sys.path.insert(0,str(LEG));import asmr_v2_shadow as core
PAIRX=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\m2d_p5_candidate_band_stride5_v1.npz');PAIRT=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\openflam_p5_candidate_band_stride5_v1.npz');EX=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\m2d_exact12_all251_v1.npz');P5=ROOT/'research/nextgen_p5/dense_boundary_oof_curves_v1.json';LIDX=ROOT/'research/nextgen_p2/generated/oof_window_model_fulltrack/index.json';IIDX=ROOT/'research/nextgen_p2/generated/oof_timelines/index.json';OUT=ROOT/'research/nextgen_p17/groupbalanced_student_fulltrack_residual_dp_supportgated_v1.json'
LAM=np.array([0,.01,.02,.03,.05,.08,.10,.15,.20,.30,.40,.50,.75,1.0],float);CS=(.01,.03,.1,.3,1.);RIDGE_ALPHA=10.

def logit(p):p=np.clip(np.asarray(p,float),1e-6,1-1e-6);return np.log(p/(1-p))
def overlap(sp,a,b):return sum(max(0.,min(float(b),float(z))-max(float(a),float(x))) for x,z in sp)
def rates(y,p):
 y=np.asarray(y,int);p=np.asarray(p,bool);return {'accuracy':float(np.mean(y==p)),'keep_recall':float(np.mean(p[y==1])) if np.any(y==1) else None,'delete_recall':float(np.mean(~p[y==0])) if np.any(y==0) else None,'tp':int(np.sum(p&(y==1))),'tn':int(np.sum((~p)&(y==0))),'fp':int(np.sum(p&(y==0))),'fn':int(np.sum((~p)&(y==1)))}
def macro(g,y,p):
 by={}
 for gg in sorted(set(g.tolist())):
  q=g==gg;by[gg]=rates(y[q],p[q])
 ks=[(gg,v['keep_recall']) for gg,v in by.items() if v['keep_recall'] is not None];ds=[v['delete_recall'] for v in by.values() if v['delete_recall'] is not None];qn=max(1,math.ceil(len(ks)*.25));wk=sorted(ks,key=lambda z:z[1])[:qn]
 return {'album_equal_accuracy':float(np.mean([v['accuracy'] for v in by.values()])), 'album_equal_keep_recall':float(np.mean([v for _,v in ks])), 'album_equal_delete_recall':float(np.mean(ds)), 'worst_keep_quartile_recall':float(np.mean([v for _,v in wk])), 'worst_keep_groups':wk, 'keep_groups_below_0_80':int(sum(v<.8 for _,v in ks)), 'groups':by}
def choose(y,p,keep_floor):
 best=None
 for t in np.linspace(.05,.95,181):
  m=rates(y,p>=t);safe=m['keep_recall'] is not None and m['keep_recall']+1e-12>=keep_floor;key=(1 if safe else 0,m['accuracy'],m['delete_recall'] if m['delete_recall'] is not None else -1,-abs(t-.5))
  if best is None or key>best[0]:best=(key,float(t),m)
 return best[1],best[2]
def pref_inner(F,y,g,keep_floor):
 cv=GroupKFold(n_splits=4);best=None
 for C in CS:
  pr=np.full(len(y),np.nan)
  for tr,va in cv.split(np.zeros(len(y)),y,g):
   m=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(F[tr],y[tr]);pr[va]=m.predict_proba(F[va])[:,1]
  th,met=choose(y,pr,keep_floor);auc=float(roc_auc_score(y,pr));key=(1 if met['keep_recall']+1e-12>=keep_floor else 0,met['accuracy'],met['delete_recall'],auc,-abs(np.log10(C)-np.log10(.03)))
  if best is None or key>best[0]:best=(key,C,th,met,auc)
 return best
def p5frac(src,st,en,rec):return np.asarray([overlap(rec[s]['coarse_keep'],a,b)/(b-a) for s,a,b in zip(src,st,en)],float)
def moving_mean(x,n):
 x=np.asarray(x,float);cs=np.r_[0.,np.cumsum(x)];o=np.empty_like(x)
 for i in range(len(x)):
  a=max(0,i-n//2);b=min(len(x),a+n);a=max(0,b-n);o[i]=(cs[b]-cs[a])/max(1,b-a)
 return o
def coverage_array(c,dur,spans,half=6.):
 a=np.maximum(0.,c-half);b=np.minimum(float(dur),c+half);v=np.zeros(len(c),float)
 for x,z in spans:v += np.maximum(0.,np.minimum(b,float(z))-np.maximum(a,float(x)))
 return v/np.maximum(b-a,1e-9)
def rolling_interval_unit(F,c,dur,span=12.):
 F=np.asarray(F,np.float32);c=np.asarray(c,float);n=len(F);stride=float(np.median(np.diff(c))) if n>1 else 1.;ht=span/2.;hs=float(core.POOL_S)/2.;K=int(math.ceil((ht+hs)/max(stride,1e-9)));offs=np.arange(-K,K+1);dist=np.abs(offs*stride);w=np.maximum(0.,np.minimum(2*hs,ht+hs-dist)).astype(np.float32)
 num=convolve1d(F,w,axis=0,mode='constant',cval=0.0);den=convolve1d(np.ones(n,np.float32),w,axis=0,mode='constant',cval=0.0);X=num/np.maximum(den[:,None],1e-9)
 edge=np.where((c<ht+1e-9)|(c>float(dur)-ht-1e-9))[0]
 for i in edge:
  a=max(0.,float(c[i]-ht));b=min(float(dur),float(c[i]+ht));ov=np.maximum(0.,np.minimum(c+hs,b)-np.maximum(c-hs,a));ix=np.flatnonzero(ov>0)
  if len(ix):X[i]=np.average(F[ix],axis=0,weights=ov[ix])
 X/=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-9);return X.astype(np.float32)
def combine_linear(xs,pca,ridge,head):
 beta=head.coef_[0].astype(float);beta_pl=float(beta[0]);bq=beta[1:];v=bq @ ridge.coef_.astype(float);scale=np.sqrt(np.maximum(pca.explained_variance_.astype(float),1e-12));u=pca.components_.astype(float).T @ (v/scale);w=u/xs.scale_.astype(float);const=float(head.intercept_[0] + bq @ ridge.intercept_.astype(float) - pca.mean_.astype(float) @ u - (xs.mean_.astype(float)/xs.scale_.astype(float)) @ u);return beta_pl,w,const

def main():
 t0=time.time();px=np.load(PAIRX,allow_pickle=True);pt=np.load(PAIRT,allow_pickle=True);ez=np.load(EX,allow_pickle=True);Xp=px['X'].astype(np.float32);Tp=pt['features'].astype(np.float32);gp=px['groups'].astype(str);Xe=ez['X'].astype(np.float32);y=ez['y'].astype(int);g=ez['groups'].astype(str);src=ez['sources'].astype(str);st=ez['starts'].astype(float);en=ez['ends'].astype(float);p5=json.load(open(P5,encoding='utf-8'));rec={r['source']:r for r in p5['source_records']};pf=p5frac(src,st,en,rec);pl=logit(np.clip(.02+.96*pf,1e-6,1-1e-6));base_direct=pf>=.5
 # exact outer folds = same GroupKFold protocol as P17 exact gate.
 outer=GroupKFold(n_splits=5);splits=list(outer.split(np.zeros(len(y)),y,g));group_to_fold={};models=[]
 for fi,(tr,te) in enumerate(splits):
  held=set(g[te].tolist());[group_to_fold.__setitem__(gg,fi) for gg in held];ptr=~np.isin(gp,list(held));keep_floor=rates(y[tr],base_direct[tr])['keep_recall'];ts=StandardScaler().fit(Tp[ptr]);TT=ts.transform(Tp[ptr]);tpca=PCA(n_components=8,svd_solver='randomized',random_state=0).fit(TT);Zp=tpca.transform(TT);xs=StandardScaler().fit(Xp[ptr]);AX=xs.transform(Xp[ptr]);pca=PCA(n_components=128,whiten=True,svd_solver='randomized',random_state=0).fit(AX);Ap=pca.transform(AX);gptr=gp[ptr];cnt={gg:int(np.sum(gptr==gg)) for gg in set(gptr.tolist())};sw=np.asarray([1./cnt[gg] for gg in gptr],float);sw*=len(sw)/sw.sum();ridge=Ridge(alpha=RIDGE_ALPHA).fit(Ap,Zp,sample_weight=sw);E128=pca.transform(xs.transform(Xe));Q=ridge.predict(E128);Ftr=np.c_[pl[tr],Q[tr]];_,C,th,im,ia=pref_inner(Ftr,y[tr],g[tr],keep_floor);head=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(Ftr,y[tr]);beta_pl,w,const=combine_linear(xs,pca,ridge,head);direct=head.decision_function(np.c_[pl,Q]);comb=beta_pl*pl+Xe@w+const;err=float(np.max(np.abs(direct-comb)));assert err<1e-4,err;models.append({'fold':fi,'held_groups':sorted(held),'C':float(C),'threshold':float(th),'beta_pl':beta_pl,'w':w,'const':const,'linear_equiv_maxerr':err,'inner':im,'inner_auc':float(ia),'keep_floor_train':keep_floor,'paired_train_n':int(ptr.sum())});print('MODEL',fi,'held',sorted(held),'C',C,'eqerr',err,flush=True)
 W=np.stack([m['w'] for m in models],axis=1);BPL=np.array([m['beta_pl'] for m in models]);CONST=np.array([m['const'] for m in models])
 # frozen P5 OOF utility timeline + student residuals, one 12s rolling M2D feature pass per source.
 li=json.load(open(LIDX,encoding='utf-8'));ii=json.load(open(IIDX,encoding='utf-8'));lm={r['source']:r for r in li['rows']};im={r['source']:r for r in ii['rows']};curves={};sources=sorted(set(src.tolist()));cache_stats={};max_center_err=0.;prep=time.time()
 for si,s in enumerate(sources,1):
  za=np.load(LIDX.parent/lm[s]['file']);zb=np.load(IIDX.parent/im[s]['file']);c=za['centers'].astype(float);p1=za['p_keep'].astype(float);p2=zb['p_keep'].astype(float);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;l1=logit(p1);l2=logit(p2);ctx=moving_mean(l1,max(1,round(60./stride)));u=.15*l1+.85*l2+.25*(l1-ctx)+.25;dur=float(za['duration']);F,cc,dd,info=core.extract_decision_features(pathlib.Path(s));cc=np.asarray(cc,float);max_center_err=max(max_center_err,float(np.max(np.abs(cc-c))) if len(c)==len(cc) else 999.);assert len(F)==len(c) and np.max(np.abs(cc-c))<1e-6,(s,len(F),len(c),np.max(np.abs(cc-c)) if len(F)==len(c) else None);X12=rolling_interval_unit(F,cc,dur,12.);frac=coverage_array(c,dur,rec[s]['coarse_keep'],6.);pll=logit(np.clip(.02+.96*frac,1e-6,1-1e-6));headlog= X12@W + pll[:,None]*BPL[None,:] + CONST[None,:];resid=headlog-pll[:,None]
  # Distribution-support gate: the student was distilled only on centers inside frozen P5 KEEP +/-10s.
  support=np.zeros(len(c),dtype=bool)
  for aa,bb in rec[s]['coarse_keep']: support |= (c>=max(0.,float(aa)-10.0)) & (c<=min(dur,float(bb)+10.0))
  resid[~support,:]=0.0
  curves[s]=(c,u,resid,stride,dur);cache_stats[str(info.get('cache_kind'))]=cache_stats.get(str(info.get('cache_kind')),0)+1
  if si%20==0 or si==len(sources):print('CURVE',si,'/',len(sources),'elapsed',round(time.time()-prep,1),flush=True)
 print('CURVES_READY',len(curves),'center_err',max_center_err,'cache',cache_stats,'resid_q',np.quantile(np.concatenate([v[2].ravel() for v in curves.values()]),[0,.01,.05,.25,.5,.75,.95,.99,1]).round(3).tolist(),flush=True)
 # Exact row maps.
 bysrc={}
 for i,s in enumerate(src):bysrc.setdefault(s,[]).append(i)
 pred=np.zeros((5,len(LAM),len(y)),bool);fracout=np.zeros((5,len(LAM),len(y)),np.float32);geom={}
 baseline_spans={s:[tuple(x) for x in rec[s]['coarse_keep']] for s in sources};baseline_frac=np.asarray([overlap(baseline_spans[s],a,b)/(b-a) for s,a,b in zip(src,st,en)]);baseline_pred=baseline_frac>=.5;lambda0_mismatch=int(np.sum(baseline_pred!=base_direct));assert lambda0_mismatch==0,lambda0_mismatch
 for fi in range(5):
  geom[fi]={}
  for lj,la in enumerate(LAM):
   keep_s=0.;segs=0
   for s in sources:
    c,u,r,stride,dur=curves[s];sg=select_segments(u+float(la)*r[:,fi],frame_s=stride,segment_cost=4.,min_keep_s=6.);base=max(0.,float(c[0]-stride/2));sp=[(max(0.,base+a),min(dur,base+b)) for a,b in sg if b>a];keep_s+=sum(b-a for a,b in sp);segs+=len(sp)
    for ix in bysrc[s]:fracout[fi,lj,ix]=overlap(sp,st[ix],en[ix])/(en[ix]-st[ix])
   pred[fi,lj]=fracout[fi,lj]>=.5;geom[fi][str(float(la))]={'keep_hours':keep_s/3600.,'segments':segs,'metrics_all':rates(y,pred[fi,lj])}
  print('DP_FOLD',fi,'done',flush=True)
 # lambda selection only on outer train exact rows; KEEP cannot drop below frozen P5 on those rows.
 chosen={};final=np.zeros(len(y),bool);final_frac=np.zeros(len(y),np.float32)
 for fi,(tr,te) in enumerate(splits):
  floor=rates(y[tr],baseline_pred[tr])['keep_recall'];best=None
  for lj,la in enumerate(LAM):
   m=rates(y[tr],pred[fi,lj,tr]);safe=m['keep_recall']+1e-12>=floor;key=(1 if safe else 0,m['accuracy'],m['delete_recall'],-float(la))
   if best is None or key>best[0]:best=(key,lj,float(la),m)
  _,lj,la,tm=best;final[te]=pred[fi,lj,te];final_frac[te]=fracout[fi,lj,te];chosen[fi]={'lambda':la,'train':tm,'held':rates(y[te],final[te]),'held_groups':sorted(set(g[te].tolist())),'geometry':geom[fi][str(float(la))]};print('SELECT',fi,'lambda',la,'train',tm,'held',chosen[fi]['held'],flush=True)
 bm=rates(y,baseline_pred);fm=rates(y,final);bmac=macro(g,y,baseline_pred);fmac=macro(g,y,final);changes=[]
 for i in range(len(y)):
  if baseline_pred[i]!=final[i]:changes.append({'id':str(ez['ids'][i]),'group':str(g[i]),'source':str(src[i]),'kind':'KEEP' if y[i] else 'DELETE','fold':int(group_to_fold[g[i]]),'lambda':chosen[group_to_fold[g[i]]]['lambda'],'base_fraction':float(baseline_frac[i]),'final_fraction':float(final_frac[i]),'fix':bool(baseline_pred[i]!=(y[i]==1) and final[i]==(y[i]==1)),'harm':bool(baseline_pred[i]==(y[i]==1) and final[i]!=(y[i]==1))})
 # Cross-fitted plan geometry and independent A/B.
 cross_spans={};keep_s=0.;segs=0
 for s in sources:
  gg=rec[s]['group'];fi=group_to_fold[gg];la=chosen[fi]['lambda'];c,u,r,stride,dur=curves[s];sg=select_segments(u+la*r[:,fi],frame_s=stride,segment_cost=4.,min_keep_s=6.);base=max(0.,float(c[0]-stride/2));sp=[(max(0.,base+a),min(dur,base+b)) for a,b in sg if b>a];cross_spans[s]=sp;keep_s+=sum(b-a for a,b in sp);segs+=len(sp)
 base_keep_s=sum(sum(float(b)-float(a) for a,b in rec[s]['coarse_keep']) for s in sources);base_segs=sum(len(rec[s]['coarse_keep']) for s in sources)
 ab=[];absrc=next((s for s in sources if 'RJ343489' in s and pathlib.Path(s).name.startswith('03 ')),None)
 if absrc:
  for name,a,b in [('A',1434.967741935484,1446.967741935484),('B',1524.,1536.)]:
   bf=overlap(rec[absrc]['coarse_keep'],a,b)/(b-a);nf=overlap(cross_spans[absrc],a,b)/(b-a);ab.append({'clip':name,'human_truth':'DELETE','fold':group_to_fold['RJ343489'],'lambda_selected_without_held_labels':chosen[group_to_fold['RJ343489']]['lambda'],'p5_fraction':bf,'student_dp_fraction':nf,'p5_pred':'KEEP' if bf>=.5 else 'DELETE','student_dp_pred':'KEEP' if nf>=.5 else 'DELETE'})
 out={'schema':'asmr_nextgen_p17_groupbalanced_student_fulltrack_residual_dp_supportgated_v1','authority':'STRICT_OUTER_ALBUM_HELDOUT_AT_UNLABELED_DISTILLATION, PREFERENCE HEAD, AND LAMBDA; STUDENT_ONLY_RUNTIME; ORIGINAL P5 DP COST/MINKEEP FROZEN','residual':'12s rolling M2D -> group-balanced distilled semantic8 -> exact-trained preference logit; residual=head_logit - transformed frozen-P5 12s keep-fraction logit; add lambda*residual to frozen P5 frame utility','lambda_grid':LAM.tolist(),'model_summaries':[{k:v for k,v in m.items() if k!='w'} for m in models],'linear_equiv_maxerr':max(m['linear_equiv_maxerr'] for m in models),'lambda0_geometry_mismatch_rows':lambda0_mismatch,'fold_selection':chosen,'p5':{**bm,**{k:v for k,v in bmac.items() if k!='groups'}},'student_dp':{**fm,**{k:v for k,v in fmac.items() if k!='groups'}},'delta':{'accuracy':fm['accuracy']-bm['accuracy'],'keep_recall':fm['keep_recall']-bm['keep_recall'],'delete_recall':fm['delete_recall']-bm['delete_recall'],'album_equal_accuracy':fmac['album_equal_accuracy']-bmac['album_equal_accuracy'],'album_equal_keep':fmac['album_equal_keep_recall']-bmac['album_equal_keep_recall'],'album_equal_delete':fmac['album_equal_delete_recall']-bmac['album_equal_delete_recall'],'worst_keep_quartile':fmac['worst_keep_quartile_recall']-bmac['worst_keep_quartile_recall']},'changes':{'n':len(changes),'fixes':sum(x['fix'] for x in changes),'harms':sum(x['harm'] for x in changes),'rows':changes},'geometry':{'p5_keep_hours':base_keep_s/3600.,'student_keep_hours':keep_s/3600.,'delta_hours':(keep_s-base_keep_s)/3600.,'p5_segments':base_segs,'student_segments':segs},'independent_AB':ab,'elapsed_s':time.time()-t0}
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('FINAL',json.dumps({k:v for k,v in out.items() if k not in ('fold_selection','model_summaries')},ensure_ascii=False,indent=2)[:40000],flush=True);print('FOLDS',json.dumps(chosen,ensure_ascii=False,indent=2),flush=True);print('SAVED',OUT,'elapsed',round(out['elapsed_s'],1),flush=True)
if __name__=='__main__':main()
