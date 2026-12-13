from __future__ import annotations
import json, math, time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

DATA=Path(r'research/nextgen_p1/generated/m2d_interval_dataset_v1.npz')
OUT=Path(r'research/nextgen_p6/fewshot_preference_head_replay_v1.json')
KS=(0,1,2,4)
BOOSTS=(1.,3.,10.,30.)

def metrics(y,p,w):
    keep=y==1; dele=~keep
    return {'accuracy':float(np.sum(w*(p==y))/np.sum(w)),
            'keep_recall':float(np.sum(w[keep]*p[keep])/np.sum(w[keep])) if np.any(keep) else None,
            'delete_recall':float(np.sum(w[dele]*(~p[dele]))/np.sum(w[dele])) if np.any(dele) else None,
            'keep_s':float(np.sum(w[keep])),'delete_s':float(np.sum(w[dele]))}

def fit(Z,y,w):
    m=LogisticRegression(C=1.0,max_iter=4000,solver='liblinear',random_state=0)
    m.fit(Z,y,sample_weight=w);return m

def main():
    z=np.load(DATA,allow_pickle=True);X=z['X'].astype(np.float32);y=z['y'].astype(int);w=z['duration'].astype(float);groups=z['group'].astype(str);ids=z['label_id'].astype(str);sources=z['source'].astype(str);starts=z['start'].astype(float);ends=z['end'].astype(float)
    ug=sorted(set(groups.tolist())); raw={str(k):{str(b):[] for b in BOOSTS} for k in KS}
    t0=time.time()
    for gi,g in enumerate(ug):
        tr=groups!=g; te=groups==g
        ncomp=min(64,int(tr.sum())-1,X.shape[1]);pca=PCA(n_components=ncomp,svd_solver='randomized',random_state=0);A=pca.fit_transform(X[tr]);B=pca.transform(X[te]);yt=y[te];wt=w[te]
        base=fit(A,y[tr],w[tr]);pbase=base.predict_proba(B)[:,1]
        for boost in BOOSTS:
            selected=[]; remaining=list(range(len(yt))); cur=base
            for k in range(max(KS)+1):
                if k in KS:
                    rem=np.array([j for j in range(len(yt)) if j not in selected],int)
                    if len(rem):
                        pred=cur.predict_proba(B[rem])[:,1]>=.5;m=metrics(yt[rem],pred,wt[rem]); base_same=metrics(yt[rem],pbase[rem]>=.5,wt[rem])
                    else:m={'accuracy':None,'keep_recall':None,'delete_recall':None,'keep_s':0.,'delete_s':0.}; base_same=dict(m)
                    raw[str(k)][str(boost)].append({'group':g,'selected':[{'label_id':ids[te][j],'source':sources[te][j],'start':float(starts[te][j]),'end':float(ends[te][j]),'y':int(yt[j]),'initial_p':float(pbase[j])} for j in selected],'metrics':m,'baseline_same_remaining':base_same})
                if k==max(KS) or not remaining:continue
                # Query the currently most uncertain unqueried target interval.
                pr=cur.predict_proba(B[remaining])[:,1];jj=int(np.argmin(np.abs(pr-.5)));pick=remaining.pop(jj);selected.append(pick)
                # Refit only the light head; PCA/backbone stays frozen. Few-shot examples get a controlled weight boost.
                Z=np.concatenate([A,B[selected]],axis=0);yy=np.concatenate([y[tr],yt[selected]]);ww=np.concatenate([w[tr],wt[selected]*boost])
                cur=fit(Z,yy,ww)
        print('GROUP',gi+1,'/',len(ug),g,flush=True)
    summary={}
    for k in KS:
        summary[str(k)]={}
        for boost in BOOSTS:
            rows=raw[str(k)][str(boost)]; nums={'correct':0.,'total':0.,'kc':0.,'kt':0.,'dc':0.,'dt':0.}; macro={'a':[],'k':[],'d':[]}
            for r in rows:
                m=r['metrics'];
                if m['accuracy'] is None:continue
                total=m['keep_s']+m['delete_s'];nums['correct']+=m['accuracy']*total;nums['total']+=total
                if m['keep_recall'] is not None:nums['kc']+=m['keep_recall']*m['keep_s'];nums['kt']+=m['keep_s'];macro['k'].append(m['keep_recall'])
                if m['delete_recall'] is not None:nums['dc']+=m['delete_recall']*m['delete_s'];nums['dt']+=m['delete_s'];macro['d'].append(m['delete_recall'])
                macro['a'].append(m['accuracy'])
            summary[str(k)][str(boost)]={'accuracy':nums['correct']/nums['total'],'keep_recall':nums['kc']/nums['kt'],'delete_recall':nums['dc']/nums['dt'],'album_equal_accuracy':float(np.mean(macro['a'])),'album_equal_keep_recall':float(np.mean(macro['k'])),'album_equal_delete_recall':float(np.mean(macro['d']))}
            print('K',k,'BOOST',boost,summary[str(k)][str(boost)],flush=True)
    OUT.write_text(json.dumps({'schema':'asmr_nextgen_p6_fewshot_preference_head_replay_v1','authority':'RETROSPECTIVE_SIMULATION_NOT_DEPLOYABLE','protocol':'leave-one-album-out; PCA64 fit on other albums only; global duration-weighted logistic head; sequentially query most uncertain target interval; refit only linear head; queried intervals excluded from evaluation','summary':summary,'per_group':raw,'elapsed_s':time.time()-t0},ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()


