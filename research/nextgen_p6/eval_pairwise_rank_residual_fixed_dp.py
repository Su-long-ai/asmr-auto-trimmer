from __future__ import annotations
import json, math, sys, time
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

ROOT=Path(__file__).resolve().parents[2]
LEGACY=Path(r'D:\cpod\speech_vad_eval'); sys.path.insert(0,str(LEGACY))
for q in (ROOT/'research'/'nextgen_p0',ROOT/'research'/'nextgen_p2'):
    if str(q) not in sys.path: sys.path.insert(0,str(q))
import asmr_v2_shadow as core
from benchmark import load_raw_intervals, canonicalize
from segment_dp import select_segments
from eval_dualhead_dp_oof import logit, mov, ov

DATA=ROOT/'research'/'nextgen_p1'/'generated'/'m2d_interval_dataset_v1.npz'
LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack'
PROD=ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines'
LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json')
OUT=ROOT/'research'/'nextgen_p6'/'pairwise_rank_residual_fixed_dp_v1.json'
GAMMAS=(0.,.05,.1,.2,.3,.5,1.)
A=.15;B=.25;BIAS=.25;COST=4.;MIN=6.

def zero(): return {'kt':0.,'dt':0.,'kc':0.,'dc':0.}
def met(q):
    den=q['kt']+q['dt']
    return {'accuracy':(q['kc']+q['dc'])/den if den else None,'keep_recall':q['kc']/q['kt'] if q['kt'] else None,'delete_recall':q['dc']/q['dt'] if q['dt'] else None,**q}
def macro(per):
    vals=[m for m in per.values() if m['accuracy'] is not None]
    ks=[(g,m['keep_recall']) for g,m in per.items() if m['keep_recall'] is not None]
    ds=[m['delete_recall'] for m in per.values() if m['delete_recall'] is not None]
    qn=max(1,math.ceil(len(ks)*.25));wk=sorted(ks,key=lambda x:x[1])[:qn]
    return {'album_equal_accuracy':float(np.mean([m['accuracy'] for m in vals])),'album_equal_keep_recall':float(np.mean([v for _,v in ks])),'album_equal_delete_recall':float(np.mean(ds)),'worst_keep_quartile':float(np.mean([v for _,v in wk])),'worst_keep_groups':wk,'keep_groups_below_0_80':int(sum(v<.8 for _,v in ks))}
def summarize(per):
    q=zero()
    for m in per.values():
        for k in q:q[k]+=m[k]
    x=met(q);x.update(macro(per));return x

def fit_rank(Z,y,w,groups):
    dif=[]; lab=[]; ww=[]
    for g in sorted(set(groups.tolist())):
        ii=np.where(groups==g)[0]; kp=ii[y[ii]==1]; dp=ii[y[ii]==0]
        for i in kp:
            for j in dp:
                d=(Z[i]-Z[j]).astype(np.float32); wt=float(np.sqrt(w[i]*w[j]))
                dif.extend([d,-d]); lab.extend([1,0]); ww.extend([wt,wt])
    D=np.asarray(dif,np.float32); yy=np.asarray(lab,int); sw=np.asarray(ww,float)
    rank=LogisticRegression(C=.3,max_iter=4000,solver='liblinear',fit_intercept=False,random_state=0)
    rank.fit(D,yy,sample_weight=sw)
    score=Z@rank.coef_[0]
    cal=LogisticRegression(C=1.0,max_iter=4000,solver='liblinear',random_state=0)
    cal.fit(score.reshape(-1,1),y,sample_weight=w)
    lp=logit(cal.predict_proba(score.reshape(-1,1))[:,1]); center=float(np.average(lp,weights=w))
    return rank,cal,center,len(D)

def main():
    z=np.load(DATA,allow_pickle=True);X=z['X'].astype(np.float32);y=z['y'].astype(int);w=z['duration'].astype(float);groups=z['group'].astype(str)
    ug=sorted(set(groups.tolist()));_,raw=load_raw_intervals(LABELS);truth=[x for x in canonicalize(raw) if x.primary_eligible];bysrc=defaultdict(list)
    for x in truth:bysrc[x.source].append(x)
    li=json.loads((LOCAL/'index.json').read_text(encoding='utf-8'));pi=json.loads((PROD/'index.json').read_text(encoding='utf-8'));lm={r['source']:r for r in li['rows']};pm={r['source']:r for r in pi['rows']}
    feat={}
    def getf(src):
        if src not in feat:
            F,c,dur,info=core.extract_decision_features(Path(src));feat[src]=(np.asarray(F,np.float32),np.asarray(c,float),float(dur))
        return feat[src]
    per={str(g):{} for g in GAMMAS};folds=[];t0=time.time()
    for gi,hold in enumerate(ug):
        tr=groups!=hold;ncomp=min(64,int(tr.sum())-1,X.shape[1]);pca=PCA(n_components=ncomp,svd_solver='randomized',random_state=0);Z=pca.fit_transform(X[tr]);rank,cal,center,npairs=fit_rank(Z,y[tr],w[tr],groups[tr]);srcs=sorted({x.source for x in truth if x.group==hold});qg={str(g):zero() for g in GAMMAS}
        for src in srcs:
            if src not in lm or src not in pm:continue
            F,c,dur=getf(src);s=pca.transform(F)@rank.coef_[0];pr=cal.predict_proba(s.reshape(-1,1))[:,1];rlog=np.clip(logit(pr)-center,-3.,3.)
            z1=np.load(LOCAL/lm[src]['file']);z2=np.load(PROD/pm[src]['file']);cc=z1['centers'].astype(float);p1=z1['p_keep'].astype(float);p2=z2['p_keep'].astype(float)
            if len(c)!=len(cc) or not np.allclose(c,cc,atol=1e-6):raise RuntimeError(src)
            stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;base=max(0.,float(c[0]-stride/2));l1=logit(p1);l2=logit(p2);con=l1-mov(l1,max(1,round(60/stride)));u0=A*l1+(1-A)*l2+B*con+BIAS
            for gam in GAMMAS:
                seg=select_segments(u0+gam*rlog,frame_s=stride,segment_cost=COST,min_keep_s=MIN);sp=[[max(0.,base+a),min(dur,base+b)] for a,b in seg if b>a];q=qg[str(gam)]
                for iv in bysrc[src]:
                    kept=ov(iv.start,iv.end,sp)
                    if iv.label=='KEEP':q['kt']+=iv.duration;q['kc']+=kept
                    else:q['dt']+=iv.duration;q['dc']+=iv.duration-kept
        for gam in GAMMAS:per[str(gam)][hold]=met(qg[str(gam)])
        folds.append({'group':hold,'train_intervals':int(tr.sum()),'pair_rows':int(npairs),'pca':int(ncomp)})
        print('GROUP',gi+1,'/',len(ug),hold,'pairs',npairs,'elapsed',round(time.time()-t0,1),flush=True)
    out={'schema':'asmr_nextgen_p6_pairwise_rank_residual_fixed_dp_v1','authority':'RESEARCH_ALBUM_HELDOUT_FIXED_DP_NO_PRODUCTION_CHANGE','protocol':'leave-one-album-out; PCA64 on other albums; pairwise logistic on within-album KEEP-DELETE differences; scalar calibration on training intervals; centered rank logit residual added to frozen P5 utility','results':{},'folds':folds,'elapsed_s':time.time()-t0}
    for gam,p in per.items():
        m=summarize(p);out['results'][gam]={'metrics':m,'groups':p};print('GAMMA',gam,json.dumps(m,ensure_ascii=False),flush=True)
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
