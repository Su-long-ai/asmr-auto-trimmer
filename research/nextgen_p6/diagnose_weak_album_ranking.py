from __future__ import annotations
import json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
for q in (ROOT/'research'/'nextgen_p0', ROOT/'research'/'nextgen_p2'):
    if str(q) not in sys.path: sys.path.insert(0,str(q))
from benchmark import load_raw_intervals, canonicalize
from eval_dualhead_dp_oof import logit, mov

LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack'
INTERVAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines'
LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json')
BASE=ROOT/'research'/'nextgen_p6'/'album_generalization_baseline_v1.json'
OUT=ROOT/'research'/'nextgen_p6'/'weak_album_ranking_diagnosis_v1.json'
ALPHA=.15; BETA=.25; BIAS=.25

def load_maps():
    a=json.loads((LOCAL/'index.json').read_text(encoding='utf-8'))
    b=json.loads((INTERVAL/'index.json').read_text(encoding='utf-8'))
    return {r['source']:r for r in a['rows']},{r['source']:r for r in b['rows']}

def threshold_oracle(y,s,w):
    order=np.argsort(s); vals=np.unique(s)
    cand=np.r_[vals[0]-1e-8,(vals[:-1]+vals[1:])/2,vals[-1]+1e-8]
    best=None
    for t in cand:
        p=s>=t
        acc=float(np.sum(w*(p==y))/np.sum(w))
        kr=float(np.sum(w[(y==1)]*p[(y==1)])/np.sum(w[y==1])) if np.any(y==1) else None
        dr=float(np.sum(w[(y==0)]*(~p[(y==0)])/np.sum(w[y==0]))) if np.any(y==0) else None
        # Primary diagnostic: best weighted accuracy; tie -> keep balance.
        key=(acc, min(kr if kr is not None else 1., dr if dr is not None else 1.))
        if best is None or key>best[0]: best=(key,float(t),acc,kr,dr)
    return {'threshold':best[1],'accuracy':best[2],'keep_recall':best[3],'delete_recall':best[4]}

def main():
    lm,im=load_maps(); _,raw=load_raw_intervals(LABELS); truth=[x for x in canonicalize(raw) if x.primary_eligible]
    base=json.loads(BASE.read_text(encoding='utf-8'))['all_album_groups']
    cache={}
    def timeline(src):
        if src in cache:return cache[src]
        a=lm[src]; b=im[src]; z1=np.load(LOCAL/a['file']); z2=np.load(INTERVAL/b['file'])
        c=z1['centers'].astype(float); p1=z1['p_keep'].astype(float); p2=z2['p_keep'].astype(float)
        if len(c)!=len(p2) or not np.allclose(c,z2['centers'],atol=1e-6):raise RuntimeError(src)
        stride=float(np.median(np.diff(c))) if len(c)>1 else 1.
        l1=logit(p1); l2=logit(p2); con=l1-mov(l1,max(1,round(60/stride)))
        u=ALPHA*l1+(1-ALPHA)*l2+BETA*con+BIAS
        cache[src]=(c,u,l1,l2,con);return cache[src]
    rows=[]
    for iv in truth:
        c,u,l1,l2,con=timeline(iv.source); m=(c>=iv.start)&(c<iv.end)
        if not np.any(m):
            j=int(np.argmin(np.abs(c-(iv.start+iv.end)/2)));m=np.zeros(len(c),bool);m[j]=True
        rows.append({'group':iv.group,'source':iv.source,'label':1 if iv.label=='KEEP' else 0,'duration':float(iv.duration),
                     'u_mean':float(np.mean(u[m])),'u_p90':float(np.quantile(u[m],.9)),'u_max':float(np.max(u[m])),
                     'local_mean':float(np.mean(l1[m])),'interval_mean':float(np.mean(l2[m])),'contrast_mean':float(np.mean(con[m]))})
    groups={}
    for g in sorted({r['group'] for r in rows}):
        rr=[r for r in rows if r['group']==g]; y=np.array([r['label'] for r in rr],int); w=np.array([r['duration'] for r in rr],float)
        rec={'n_intervals':len(rr),'keep_intervals':int(y.sum()),'delete_intervals':int((y==0).sum()),
             'keep_s':float(w[y==1].sum()),'delete_s':float(w[y==0].sum()),
             'current':base[g]}
        for key in ('u_mean','u_p90','u_max','local_mean','interval_mean'):
            s=np.array([r[key] for r in rr],float)
            if np.any(y==1) and np.any(y==0):
                auc=float(roc_auc_score(y,s,sample_weight=w))
                oracle=threshold_oracle(y,s,w)
                km=float(np.average(s[y==1],weights=w[y==1])); dm=float(np.average(s[y==0],weights=w[y==0]))
                rec[key]={'auc_duration_weighted':auc,'keep_mean':km,'delete_mean':dm,'separation':km-dm,'oracle':oracle}
            else:rec[key]=None
        groups[g]=rec
    # Classify failure phenotype using current KEEP/DELETE and utility AUC where defined.
    for g,r in groups.items():
        cur=r['current']; u=r['u_mean']; phenotype='insufficient_both_classes'
        if u is not None:
            auc=u['auc_duration_weighted']; kr=cur['keep_recall']; dr=cur['delete_recall']
            if kr is not None and kr<.80 and dr is not None and dr>=.80:
                phenotype='overdelete_calibration_like' if auc>=.80 else ('mixed_ranking_calibration' if auc>=.70 else 'ranking_failure')
            elif kr is not None and kr<.80 and dr is not None and dr<.80:
                phenotype='broad_domain_failure' if auc<.75 else 'operating_point_mismatch'
            elif auc<.70: phenotype='ranking_weak_despite_current_metrics'
            else: phenotype='ranking_healthy'
        r['phenotype']=phenotype
    weak=sorted(groups.items(),key=lambda kv:(kv[1]['current']['keep_recall'] if kv[1]['current']['keep_recall'] is not None else 9))[:10]
    out={'schema':'asmr_nextgen_p6_weak_album_ranking_diagnosis_v1','authority':'DIAGNOSTIC_ONLY_NO_PRODUCTION_CHANGE','utility':'exact frozen P5 pre-DP utility alpha=.15 beta=.25 bias=.25 using correct head order','groups':groups,
         'weak_keep_groups':[{'group':g,'phenotype':r['phenotype'],'current_keep':r['current']['keep_recall'],'current_delete':r['current']['delete_recall'],'u_mean':r['u_mean']} for g,r in weak]}
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    for x in out['weak_keep_groups']:
        u=x['u_mean']; print(x['group'],'phen=',x['phenotype'],'curK=',x['current_keep'],'curD=',x['current_delete'],'AUC=',None if u is None else round(u['auc_duration_weighted'],3),'oracle=',None if u is None else round(u['oracle']['accuracy'],3),'sep=',None if u is None else round(u['separation'],3))
if __name__=='__main__':main()
