from __future__ import annotations
import json, math, sys
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
for q in (ROOT/'research'/'nextgen_p0', ROOT/'research'/'nextgen_p2'):
    if str(q) not in sys.path:
        sys.path.insert(0,str(q))
from benchmark import load_raw_intervals, canonicalize
from segment_dp import select_segments
from eval_dualhead_dp_oof import logit, mov, ov

LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack'
PROD=ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines'
LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json')
OUT=ROOT/'research'/'nextgen_p6'/'twoquery_rescue_gate_fixed_dp_v1.json'
A=.15; B=.25; BIAS=.25; COST=4.; MIN=6.
DELTAS=(.25,.5,.75,1.0)

def zero():
    return {'kt':0.,'dt':0.,'kc':0.,'dc':0.}

def met(q):
    den=q['kt']+q['dt']
    return {'accuracy':(q['kc']+q['dc'])/den if den else None,
            'keep_recall':q['kc']/q['kt'] if q['kt'] else None,
            'delete_recall':q['dc']/q['dt'] if q['dt'] else None,
            **q}

def macro(per):
    vals=[m for m in per.values() if m['accuracy'] is not None]
    ks=[(g,m['keep_recall']) for g,m in per.items() if m['keep_recall'] is not None]
    ds=[m['delete_recall'] for m in per.values() if m['delete_recall'] is not None]
    qn=max(1,math.ceil(len(ks)*.25)); wk=sorted(ks,key=lambda x:x[1])[:qn]
    return {'album_equal_accuracy':float(np.mean([m['accuracy'] for m in vals])) if vals else None,
            'album_equal_keep_recall':float(np.mean([v for _,v in ks])) if ks else None,
            'album_equal_delete_recall':float(np.mean(ds)) if ds else None,
            'worst_keep_quartile':float(np.mean([v for _,v in wk])) if wk else None,
            'worst_keep_groups':wk,
            'keep_groups_below_0_80':int(sum(v<.8 for _,v in ks))}

def summarize(per):
    q=zero()
    for m in per.values():
        for k in q: q[k]+=m[k]
    x=met(q); x.update(macro(per)); return x

def main():
    li=json.loads((LOCAL/'index.json').read_text(encoding='utf-8'))
    pi=json.loads((PROD/'index.json').read_text(encoding='utf-8'))
    pm={r['source']:r for r in pi['rows']}
    _,raw=load_raw_intervals(LABELS)
    truth=[x for x in canonicalize(raw) if x.primary_eligible]
    bysrc=defaultdict(list)
    for x in truth: bysrc[x.source].append(x)

    timelines={}; rows=[]
    for r in li['rows']:
        src=r['source']; z1=np.load(LOCAL/r['file']); z2=np.load(PROD/pm[src]['file'])
        c=z1['centers'].astype(float); p1=z1['p_keep'].astype(float); p2=z2['p_keep'].astype(float)
        stride=float(np.median(np.diff(c))) if len(c)>1 else 1.; base=max(0.,float(c[0]-stride/2))
        l1=logit(p1); l2=logit(p2); con=l1-mov(l1,max(1,round(60/stride)))
        u=A*l1+(1-A)*l2+B*con+BIAS
        timelines[src]={'c':c,'u':u,'stride':stride,'base':base,'dur':float(z1['duration']),'group':r['group']}
    for iv in truth:
        t=timelines[iv.source]; m=(t['c']>=iv.start)&(t['c']<iv.end)
        if not np.any(m): m[np.argmin(np.abs(t['c']-(iv.start+iv.end)/2))]=True
        rows.append({'iv':iv,'group':iv.group,'source':iv.source,'score':float(np.mean(t['u'][m])),'y':1 if iv.label=='KEEP' else 0})

    groups=sorted({r['group'] for r in rows})
    out={'schema':'asmr_nextgen_p6_twoquery_rescue_gate_fixed_dp_v1',
         'authority':'RETROSPECTIVE_SIMULATION_NOT_DEPLOYABLE',
         'policy':'query two intervals closest to frozen P5 utility boundary, preferring source diversity; enable fixed positive utility bias only when both answers are KEEP; queried intervals excluded from evaluation',
         'results':{}}
    for delta in DELTAS:
        pb={}; pc={}; qlog={}; gated=[]
        for g in groups:
            rr=[r for r in rows if r['group']==g]
            ordered=sorted(rr,key=lambda r:(abs(r['score']),-r['iv'].duration))
            sel=[]
            if ordered: sel.append(ordered[0])
            if len(ordered)>1:
                diff=[r for r in ordered[1:] if r['source']!=sel[0]['source']]
                sel.append(diff[0] if diff else ordered[1])
            gate=(len(sel)==2 and all(r['y']==1 for r in sel))
            if gate: gated.append(g)
            ex={(r['source'],round(float(r['iv'].start),6),round(float(r['iv'].end),6),r['y']) for r in sel}
            qb=zero(); qc=zero()
            for src in sorted({r['source'] for r in rr}):
                t=timelines[src]
                spans=[]
                for addv in (0., delta if gate else 0.):
                    seg=select_segments(t['u']+addv,frame_s=t['stride'],segment_cost=COST,min_keep_s=MIN)
                    spans.append([[max(0.,t['base']+a),min(t['dur'],t['base']+b)] for a,b in seg if b>a])
                for iv in bysrc[src]:
                    yy=1 if iv.label=='KEEP' else 0
                    if (src,round(float(iv.start),6),round(float(iv.end),6),yy) in ex: continue
                    kb=ov(iv.start,iv.end,spans[0]); kc=ov(iv.start,iv.end,spans[1])
                    if yy:
                        qb['kt']+=iv.duration; qb['kc']+=kb; qc['kt']+=iv.duration; qc['kc']+=kc
                    else:
                        qb['dt']+=iv.duration; qb['dc']+=iv.duration-kb; qc['dt']+=iv.duration; qc['dc']+=iv.duration-kc
            pb[g]=met(qb); pc[g]=met(qc)
            qlog[g]=[{'source':r['source'],'start':float(r['iv'].start),'end':float(r['iv'].end),'y':r['y'],'score':r['score']} for r in sel]
        b=summarize(pb); c=summarize(pc)
        out['results'][str(delta)]={'baseline':b,'candidate':c,'delta_accuracy':c['accuracy']-b['accuracy'],'gated_groups':gated,'queries':qlog,'per_group_baseline':pb,'per_group_candidate':pc}
        print('DELTA',delta,'GATED',gated,'BASE',json.dumps(b,ensure_ascii=False),'CAND',json.dumps(c,ensure_ascii=False),flush=True)
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__': main()
