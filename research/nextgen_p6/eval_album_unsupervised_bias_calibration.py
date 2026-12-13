from __future__ import annotations
import json, itertools, sys, math
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
for q in (ROOT/'research'/'nextgen_p0',ROOT/'research'/'nextgen_p2'):
    if str(q) not in sys.path: sys.path.insert(0,str(q))
from benchmark import load_raw_intervals, canonicalize
from eval_dualhead_dp_oof import logit,mov,ov
from segment_dp import select_segments

LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack'
INTERVAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines'
LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json')
OUT=ROOT/'research'/'nextgen_p6'/'album_unsupervised_bias_calibration_oof_v1.json'
ALPHA=.15;BETA=.25;BIAS=.25;COST=4.;MIN_KEEP=6.
QUANTILES=(.1,.25,.5,.75,.9)
GAMMAS=(0.,.25,.5,.75,1.,1.25,1.5)

def zero():return {'kt':0.,'dt':0.,'kc':0.,'dc':0.,'segments':0}
def add(a,b):return {k:a[k]+b[k] for k in a}
def met(q):
    return {'accuracy':(q['kc']+q['dc'])/(q['kt']+q['dt']), 'keep_recall':q['kc']/q['kt'] if q['kt'] else None, 'delete_recall':q['dc']/q['dt'] if q['dt'] else None,'segments':int(q['segments'])}

def main():
    A=json.loads((LOCAL/'index.json').read_text(encoding='utf-8'));B=json.loads((INTERVAL/'index.json').read_text(encoding='utf-8')); bm={r['source']:r for r in B['rows']}
    _,raw=load_raw_intervals(LABELS); truth=[x for x in canonicalize(raw) if x.primary_eligible]; bysrc=defaultdict(list)
    for x in truth:bysrc[x.source].append(x)
    data=[]; group_fold={}
    for r in A['rows']:
        src=r['source'];g=r['group'];fold=int(r['fold']);group_fold[g]=fold;z1=np.load(LOCAL/r['file']);z2=np.load(INTERVAL/bm[src]['file']);c=z1['centers'].astype(float);p1=z1['p_keep'].astype(float);p2=z2['p_keep'].astype(float);dur=float(z1['duration']);stride=float(np.median(np.diff(c))) if len(c)>1 else 1.;base=max(0.,float(c[0]-stride/2));l1=logit(p1);l2=logit(p2);con=l1-mov(l1,max(1,round(60/stride)));u=ALPHA*l1+(1-ALPHA)*l2+BETA*con+BIAS
        data.append({'source':src,'group':g,'fold':fold,'duration':dur,'stride':stride,'base':base,'u':u.astype(np.float32),'truth':bysrc[src]})
    groups=sorted(group_fold); gutil={g:np.concatenate([d['u'] for d in data if d['group']==g]).astype(float) for g in groups}
    anchors={g:{q:float(np.quantile(gutil[g],q)) for q in QUANTILES} for g in groups}
    def eval_groups(gs,q,gamma,refs):
        total=zero(); per={}
        for g in gs:
            delta=float(gamma)*(float(refs[q])-anchors[g][q]); qq=zero()
            for d in [x for x in data if x['group']==g]:
                seg=select_segments(d['u']+delta,frame_s=d['stride'],segment_cost=COST,min_keep_s=MIN_KEEP);sp=[[max(0.,d['base']+a),min(d['duration'],d['base']+b)] for a,b in seg if b>a];qq['segments']+=len(sp)
                for iv in d['truth']:
                    kept=ov(iv.start,iv.end,sp)
                    if iv.label=='KEEP':qq['kt']+=iv.duration;qq['kc']+=kept
                    else:qq['dt']+=iv.duration;qq['dc']+=iv.duration-kept
            per[g]={'delta':delta,**met(qq)};total=add(total,qq)
        return met(total),per
    folds=sorted(set(group_fold.values())); final=zero(); basefinal=zero(); choices=[]; allper={};allbase={}
    for hold in folds:
        train=[g for g in groups if group_fold[g]!=hold];test=[g for g in groups if group_fold[g]==hold]
        # equal-group reference anchor from train albums, avoiding domination by long albums
        refs={q:float(np.median([anchors[g][q] for g in train])) for q in QUANTILES}
        # frozen baseline on train
        bm0,_=eval_groups(train,.5,0.,refs)
        opts=[]
        for q,gamma in itertools.product(QUANTILES,GAMMAS):
            mm,_=eval_groups(train,q,gamma,refs)
            pareto=mm['keep_recall']>=bm0['keep_recall']-1e-12 and mm['delete_recall']>=bm0['delete_recall']-1e-12
            opts.append((1 if pareto else 0,mm['accuracy'],-abs(gamma),q,gamma,mm))
        viable=[x for x in opts if x[0]];best=max(viable,key=lambda x:(x[1],x[2]))
        _,_,_,q,gamma,trainm=best
        held,per=eval_groups(test,q,gamma,refs);base,bper=eval_groups(test,q,0.,refs)
        # exact accumulated seconds from metrics aren't available; recompute group q by inverse using evaluation helper internal would be cumbersome.
        # Aggregate heldout fold metrics by replay into q helper below.
        def evalq(gs,gam):
            tt=zero()
            for g in gs:
                delta=gam*(refs[q]-anchors[g][q]);qq=zero()
                for d in [x for x in data if x['group']==g]:
                    seg=select_segments(d['u']+delta,frame_s=d['stride'],segment_cost=COST,min_keep_s=MIN_KEEP);sp=[[max(0.,d['base']+a),min(d['duration'],d['base']+b)] for a,b in seg if b>a];qq['segments']+=len(sp)
                    for iv in d['truth']:
                        kept=ov(iv.start,iv.end,sp)
                        if iv.label=='KEEP':qq['kt']+=iv.duration;qq['kc']+=kept
                        else:qq['dt']+=iv.duration;qq['dc']+=iv.duration-kept
                tt=add(tt,qq)
            return tt
        final=add(final,evalq(test,gamma));basefinal=add(basefinal,evalq(test,0.));allper.update(per);allbase.update(bper)
        rec={'fold':hold,'test_groups':test,'anchor_quantile':q,'gamma':gamma,'reference_anchor':refs[q],'train_baseline':bm0,'train_selected':trainm,'heldout':held,'baseline':base,'per_group':per};choices.append(rec);print('FOLD',json.dumps(rec,ensure_ascii=False),flush=True)
    cand=met(final);base=met(basefinal)
    def macro(per):
        ks=[x['keep_recall'] for x in per.values() if x['keep_recall'] is not None];ds=[x['delete_recall'] for x in per.values() if x['delete_recall'] is not None];ac=[x['accuracy'] for x in per.values()];qn=max(1,math.ceil(len(ks)*.25));return {'album_equal_accuracy':float(np.mean(ac)),'album_equal_keep_recall':float(np.mean(ks)),'album_equal_delete_recall':float(np.mean(ds)),'worst_keep_quartile':float(np.mean(np.sort(ks)[:qn])),'keep_groups_below_0_80':int(np.sum(np.array(ks)<.8))}
    cand.update(macro(allper));base.update(macro(allbase))
    out={'schema':'asmr_nextgen_p6_album_unsupervised_bias_calibration_oof_v1','authority':'RESEARCH_SCREEN_NO_PRODUCTION_CHANGE','protocol':'outer album-group folds; album bias uses only unlabeled heldout utility quantile relative to median training-album anchor; quantile/gamma selected on training labels with Pareto-to-frozen rule','candidate':cand,'baseline':base,'folds':choices,'anchors':anchors}
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('FINAL',json.dumps({'candidate':cand,'baseline':base},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
