from __future__ import annotations
import json, math, sys, hashlib, time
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
OUT=ROOT/'research'/'nextgen_p6'/'fewshot_preference_residual_fixed_dp_v1.json'
ALPHA=.15; BETA=.25; BIAS=.25; COST=4.; MIN=6.; K=2
BOOSTS=(1.,3.,10.)
GAMMAS=(.25,.5,1.0)

def fit_head(Z,y,w):
    m=LogisticRegression(C=1.0,max_iter=4000,solver='liblinear',random_state=0)
    m.fit(Z,y,sample_weight=w); return m

def zero(): return {'kt':0.,'dt':0.,'kc':0.,'dc':0.}
def add(a,b): return {k:a[k]+b[k] for k in a}
def met(q):
    den=q['kt']+q['dt']
    return {'accuracy':(q['kc']+q['dc'])/den if den else None,
            'keep_recall':q['kc']/q['kt'] if q['kt'] else None,
            'delete_recall':q['dc']/q['dt'] if q['dt'] else None,
            **q}

def macro(per):
    vals=[v for v in per.values() if v['accuracy'] is not None]
    ks=[(g,v['keep_recall']) for g,v in per.items() if v['keep_recall'] is not None]
    ds=[v['delete_recall'] for v in per.values() if v['delete_recall'] is not None]
    qn=max(1,math.ceil(len(ks)*.25)); wk=sorted(ks,key=lambda x:x[1])[:qn]
    return {'album_equal_accuracy':float(np.mean([v['accuracy'] for v in vals])) if vals else None,
            'album_equal_keep_recall':float(np.mean([v for _,v in ks])) if ks else None,
            'album_equal_delete_recall':float(np.mean(ds)) if ds else None,
            'worst_keep_quartile':float(np.mean([v for _,v in wk])) if wk else None,
            'worst_keep_groups':wk,
            'keep_groups_below_0_80':int(sum(v<.8 for _,v in ks))}

def summarize(per):
    q=zero()
    for v in per.values():
        for k in q: q[k]+=v[k]
    m=met(q); m.update(macro(per)); return m

def main():
    z=np.load(DATA,allow_pickle=True)
    X=z['X'].astype(np.float32); y=z['y'].astype(int); w=z['duration'].astype(float)
    groups=z['group'].astype(str); ids=z['label_id'].astype(str); srcs=z['source'].astype(str)
    starts=z['start'].astype(float); ends=z['end'].astype(float)
    ug=sorted(set(groups.tolist()))
    _,raw=load_raw_intervals(LABELS); truth=[x for x in canonicalize(raw) if x.primary_eligible]
    bysrc=defaultdict(list)
    for iv in truth: bysrc[iv.source].append(iv)
    lidx=json.loads((LOCAL/'index.json').read_text(encoding='utf-8')); pidx=json.loads((PROD/'index.json').read_text(encoding='utf-8'))
    lm={r['source']:r for r in lidx['rows']}; pm={r['source']:r for r in pidx['rows']}
    feat_cache={}
    def fullfeat(src):
        if src not in feat_cache:
            F,c,dur,info=core.extract_decision_features(Path(src)); feat_cache[src]=(np.asarray(F,np.float32),np.asarray(c,float),float(dur))
        return feat_cache[src]
    results={f'b{b:g}_g{ga:g}':{'baseline':{},'candidate':{},'queries':{}} for b in BOOSTS for ga in GAMMAS}
    t0=time.time()
    for gi,g in enumerate(ug):
        tr=groups!=g; te=groups==g
        ncomp=min(64,int(tr.sum())-1,X.shape[1]); pca=PCA(n_components=ncomp,svd_solver='randomized',random_state=0)
        A=pca.fit_transform(X[tr]); B=pca.transform(X[te]); yt=y[te]; wt=w[te]
        base=fit_head(A,y[tr],w[tr])
        base_te=base.predict_proba(B)[:,1]
        src_group=sorted({iv.source for iv in truth if iv.group==g})
        for boost in BOOSTS:
            selected=[]; remaining=list(range(len(yt))); cur=base
            for _ in range(min(K,len(remaining))):
                pr=cur.predict_proba(B[remaining])[:,1]
                jj=int(np.argmin(np.abs(pr-.5))); pick=remaining.pop(jj); selected.append(pick)
                Z=np.concatenate([A,B[selected]],axis=0); yy=np.concatenate([y[tr],yt[selected]])
                ww=np.concatenate([w[tr],wt[selected]*boost]); cur=fit_head(Z,yy,ww)
            query_keys={(str(srcs[te][j]),round(float(starts[te][j]),6),round(float(ends[te][j]),6),int(yt[j])) for j in selected}
            qdesc=[{'label_id':str(ids[te][j]),'source':str(srcs[te][j]),'start':float(starts[te][j]),'end':float(ends[te][j]),'y':int(yt[j]),'initial_p':float(base_te[j])} for j in selected]
            for gamma in GAMMAS:
                key=f'b{boost:g}_g{gamma:g}'; qb=zero(); qc=zero()
                for src in src_group:
                    if src not in lm or src not in pm: continue
                    F,c,dur=fullfeat(src); zbase=pca.transform(F); p0=base.predict_proba(zbase)[:,1]; pk=cur.predict_proba(zbase)[:,1]
                    zl=np.load(LOCAL/lm[src]['file']); zp=np.load(PROD/pm[src]['file'])
                    cc=zl['centers'].astype(float); p1=zl['p_keep'].astype(float); p2=zp['p_keep'].astype(float)
                    if len(c)!=len(cc) or not np.allclose(c,cc,atol=1e-6): raise RuntimeError('feature centers mismatch '+src)
                    stride=float(np.median(np.diff(c))) if len(c)>1 else 1.; base_t=max(0.,float(c[0]-stride/2))
                    l1=logit(p1); l2=logit(p2); con=l1-mov(l1,max(1,round(60/stride)))
                    adapt=np.clip(logit(pk)-logit(p0),-3.,3.)
                    ub=ALPHA*l1+(1-ALPHA)*l2+BETA*con+BIAS
                    uc=ALPHA*l1+(1-ALPHA)*(l2+gamma*adapt)+BETA*con+BIAS
                    sb=select_segments(ub,frame_s=stride,segment_cost=COST,min_keep_s=MIN)
                    sc=select_segments(uc,frame_s=stride,segment_cost=COST,min_keep_s=MIN)
                    spb=[[max(0.,base_t+a),min(dur,base_t+b)] for a,b in sb if b>a]
                    spc=[[max(0.,base_t+a),min(dur,base_t+b)] for a,b in sc if b>a]
                    for iv in bysrc[src]:
                        # Exclude queried labels from honest post-query evaluation.
                        if (iv.source,round(float(iv.start),6),round(float(iv.end),6),1 if iv.label=='KEEP' else 0) in query_keys: continue
                        kb=ov(iv.start,iv.end,spb); kc=ov(iv.start,iv.end,spc)
                        if iv.label=='KEEP':
                            qb['kt']+=iv.duration; qb['kc']+=kb; qc['kt']+=iv.duration; qc['kc']+=kc
                        else:
                            qb['dt']+=iv.duration; qb['dc']+=iv.duration-kb; qc['dt']+=iv.duration; qc['dc']+=iv.duration-kc
                results[key]['baseline'][g]=met(qb); results[key]['candidate'][g]=met(qc); results[key]['queries'][g]=qdesc
        print('GROUP',gi+1,'/',len(ug),g,'elapsed',round(time.time()-t0,1),flush=True)
    out={'schema':'asmr_nextgen_p6_fewshot_preference_residual_fixed_dp_v1','authority':'RETROSPECTIVE_SIMULATION_NOT_DEPLOYABLE','protocol':{'outer':'leave-one-album-out','queries':K,'selection':'sequential most-uncertain labeled interval under current adapted head','queried_intervals':'excluded from evaluation','backbone':'frozen M2D interval embedding','pca':'64 fit on other albums only','adaptation':'refit linear head only','fusion':'production interval logit + gamma*(adapted_head_logit-base_head_logit), clipped residual +/-3','production_dp':{'alpha':ALPHA,'beta':BETA,'bias':BIAS,'segment_cost':COST,'min_keep_s':MIN}},'results':{},'elapsed_s':time.time()-t0}
    for key,v in results.items():
        out['results'][key]={'baseline':summarize(v['baseline']),'candidate':summarize(v['candidate']),'delta_accuracy':summarize(v['candidate'])['accuracy']-summarize(v['baseline'])['accuracy'],'per_group_baseline':v['baseline'],'per_group_candidate':v['candidate'],'queries':v['queries']}
        print(key,'BASE',json.dumps(out['results'][key]['baseline'],ensure_ascii=False),'CAND',json.dumps(out['results'][key]['candidate'],ensure_ascii=False),flush=True)
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print('SAVED',OUT,'elapsed',round(time.time()-t0,1),flush=True)
if __name__=='__main__': main()

