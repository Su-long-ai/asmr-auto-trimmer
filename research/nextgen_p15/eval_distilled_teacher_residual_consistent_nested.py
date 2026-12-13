from __future__ import annotations
import json,pathlib,math,time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT=pathlib.Path(__file__).resolve().parents[2]
M2D=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz'; OF=pathlib.Path(r'D:\ASMR\_EXTERNAL_RESEARCH_20261209\openflam_exact12_center10_v1.npz'); P5=ROOT/'research'/'nextgen_p5'/'dense_boundary_oof_curves_v1.json'; OUT=ROOT/'research'/'nextgen_p15'/'distill_teacher_preference_residual_consistent_nested_v1.json'
PCS=(8,16,32);CS=(.01,.03,.1,.3);LAM=np.array([0,.1,.2,.3,.5,.75,1,1.5,2.],float);ALPHAS=(10.,100.,1000.)

def basic(S):S=S.astype(np.float32);return np.concatenate([S.mean(1),S.std(1),np.abs(np.diff(S,axis=1)).mean(1)],1).astype(np.float32)
def logit(p):p=np.clip(np.asarray(p,float),1e-6,1-1e-6);return np.log(p/(1-p))
def rates(y,p):
 y=np.asarray(y,int);p=np.asarray(p,bool);return {'accuracy':float(np.mean(y==p)),'keep_recall':float(np.mean(p[y==1])) if np.any(y==1) else None,'delete_recall':float(np.mean(~p[y==0])) if np.any(y==0) else None,'tp':int(np.sum(p&(y==1))),'tn':int(np.sum((~p)&(y==0))),'fp':int(np.sum(p&(y==0))),'fn':int(np.sum((~p)&(y==1)))}
def p5frac(src,st,en):
 d=json.load(open(P5,encoding='utf-8'));rec={r['source']:r for r in d['source_records']};o=[]
 for s,a,b in zip(src,st,en):o.append(sum(max(0.,min(b,float(z))-max(a,float(x))) for x,z in rec[s]['coarse_keep'])/(b-a))
 return np.asarray(o,float)
def align():
 m=np.load(M2D,allow_pickle=True);o=np.load(OF,allow_pickle=True);mi={x:i for i,x in enumerate(m['label_id'].astype(str))};pairs=[(mi[x],j,x) for j,x in enumerate(o['ids'].astype(str)) if x in mi];ii=np.array([a for a,b,x in pairs]);jj=np.array([b for a,b,x in pairs]);return m,o,ii,jj

def choose_lambda(y,base_logit,resid,keep_floor):
 best=None
 for la in LAM:
  p=(base_logit+la*resid)>=0;m=rates(y,p);safe=m['keep_recall']+1e-12>=keep_floor;key=(1 if safe else 0,m['accuracy'],m['delete_recall'],-la)
  if best is None or key>best[0]:best=(key,float(la),m)
 return best[1],best[2]

def teacher_fit_predict(T,pl,y,g,tr,te,pc,C):
 sc=StandardScaler().fit(T[tr]);A=sc.transform(T[tr]);B=sc.transform(T[te]);pca=PCA(n_components=pc,whiten=True,svd_solver='randomized',random_state=0).fit(A);A=pca.transform(A);B=pca.transform(B);model=LogisticRegression(C=C,max_iter=4000,solver='liblinear',random_state=0).fit(np.c_[pl[tr],A],y[tr]);return logit(model.predict_proba(np.c_[pl[te],B])[:,1])-pl[te]

def main():
 t0=time.time();m,o,ii,jj=align();X=m['X'][ii].astype(np.float32);T=basic(o['local'][jj]);y=m['y'][ii].astype(int);g=m['group'][ii].astype(str);fold=m['fold'][ii].astype(int);src=m['source'][ii].astype(str);st=m['start'][ii].astype(float);en=m['end'][ii].astype(float);pf=p5frac(src,st,en);pp=np.clip(.02+.96*pf,1e-6,1-1e-6);pl=logit(pp);base=pf>=.5
 final_student=np.zeros(len(y),bool);final_teacher=np.zeros(len(y),bool);student_res=np.full(len(y),np.nan);teacher_res=np.full(len(y),np.nan);folds=[]
 for of in sorted(set(fold.tolist())):
  tr=np.where(fold!=of)[0];te=np.where(fold==of)[0];keep_floor=rates(y[tr],base[tr])['keep_recall'];inner=GroupKFold(n_splits=4)
  # Select a teacher head using only outer-train group OOF and the same keep-safe criterion.
  best=None
  for pc in PCS:
   for C in CS:
    rr=np.full(len(tr),np.nan)
    for itr,iva in inner.split(np.zeros(len(tr)),y[tr],g[tr]):
     rr[iva]=teacher_fit_predict(T,pl,y,g,tr[itr],tr[iva],pc,C)
    la,met=choose_lambda(y[tr],pl[tr],rr,keep_floor);key=(1 if met['keep_recall']+1e-12>=keep_floor else 0,met['accuracy'],met['delete_recall'],-pc,-abs(np.log10(C)-np.log10(.03)),-la)
    if best is None or key>best[0]:best=(key,pc,C,la,met,rr)
  _,pc,C,teacher_la,teacher_train,_teacher_oof_selection=best
  # Fit ONE frozen teacher on the complete outer-train set. Distillation target is this single function on train and test.
  teacher_train_target=teacher_fit_predict(T,pl,y,g,tr,tr,pc,C)
  teacher_test=teacher_fit_predict(T,pl,y,g,tr,te,pc,C);teacher_res[te]=teacher_test;final_teacher[te]=(pl[te]+teacher_la*teacher_test)>=0
  # Student basis label-free, fit only outer train.
  sx=StandardScaler().fit(X[tr]);AX=sx.transform(X[tr]);BX=sx.transform(X[te]);xp=PCA(n_components=min(128,len(tr)-1,X.shape[1]),whiten=True,svd_solver='randomized',random_state=0).fit(AX);A=xp.transform(AX);B=xp.transform(BX)
  # Cross-fit student prediction of the already OOF teacher residual on outer-train groups. Alpha selected by residual MSE only.
  sbest=None;Q_by={}
  for alpha in ALPHAS:
   q=np.full(len(tr),np.nan)
   for itr,iva in inner.split(np.zeros(len(tr)),None,g[tr]):
    reg=Ridge(alpha=alpha).fit(A[itr],teacher_train_target[itr]);q[iva]=reg.predict(A[iva])
   mse=float(np.mean((q-teacher_train_target)**2));corr=float(np.corrcoef(q,teacher_train_target)[0,1]);key=(-mse,corr,-alpha);Q_by[alpha]=q
   if sbest is None or key>sbest[0]:sbest=(key,alpha,q,mse,corr)
  _,alpha,q,mse,corr=sbest;reg=Ridge(alpha=alpha).fit(A,teacher_train_target);qte=reg.predict(B);student_res[te]=qte;student_la,student_train=choose_lambda(y[tr],pl[tr],q,keep_floor);final_student[te]=(pl[te]+student_la*qte)>=0
  tcorr=float(np.corrcoef(qte,teacher_test)[0,1]) if len(te)>1 and np.std(qte)>1e-8 and np.std(teacher_test)>1e-8 else None;mse_te=float(np.mean((qte-teacher_test)**2));var_te=float(np.mean((teacher_test-teacher_train_target.mean())**2));r2_te=1-mse_te/max(var_te,1e-12)
  fr={'fold':int(of),'held_groups':sorted(set(g[te].tolist())),'keep_floor_train':keep_floor,'teacher':{'pca':pc,'C':C,'lambda':teacher_la,'train':teacher_train,'held':rates(y[te],final_teacher[te])},'student':{'ridge_alpha':alpha,'train_residual_mse':mse,'train_residual_corr':corr,'held_residual_r2':r2_te,'held_residual_corr':tcorr,'lambda':student_la,'train':student_train,'held':rates(y[te],final_student[te])},'p5_held':rates(y[te],base[te])};folds.append(fr);print('FOLD',of,json.dumps(fr,ensure_ascii=False),flush=True)
 bm=rates(y,base);tm=rates(y,final_teacher);sm=rates(y,final_student);out={'schema':'asmr_nextgen_p15_distill_teacher_preference_residual_consistent_nested_v1','authority':'OUTER_ALBUM_FOLD_HELDOUT; TEACHER_HEAD_AND_STUDENT_LAMBDA_SELECTED_TRAIN_ONLY; SINGLE_OUTER_TRAIN_TEACHER_TARGET; STUDENT_GROUP_CROSSFIT; HELDOUT_UNSEEN','matched_rows':len(y),'p5':bm,'teacher_upper_bound':tm,'student':sm,'student_delta':{'accuracy':sm['accuracy']-bm['accuracy'],'keep_recall':sm['keep_recall']-bm['keep_recall'],'delete_recall':sm['delete_recall']-bm['delete_recall']},'folds':folds,'elapsed_s':time.time()-t0};OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('FINAL',json.dumps({k:v for k,v in out.items() if k!='folds'},ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
