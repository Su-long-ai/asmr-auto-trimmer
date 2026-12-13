from __future__ import annotations
import json, math, random, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[2]
for q in (ROOT/'research'/'nextgen_p0',ROOT/'research'/'nextgen_p2'):
    if str(q) not in sys.path: sys.path.insert(0,str(q))
from benchmark import load_raw_intervals, canonicalize
from segment_dp import select_segments

LOCAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_window_model_fulltrack'
INTERVAL=ROOT/'research'/'nextgen_p2'/'generated'/'oof_timelines'
LABELS=Path(r'D:\cpod\speech_vad_eval\asmr_user_labels_fresh_v1.json')
OUT=ROOT/'research'/'nextgen_p6'/'temporal_residual_tcn_oof_v1.json'
ALPHA=.15; BETA=.25; BIAS=.25; COST=4.; MIN_KEEP=6.
SCALES=(0.,.125,.25,.5,.75,1.)
SEED=20261213

def logit(p):
    p=np.clip(np.asarray(p,float),1e-5,1-1e-5); return np.log(p/(1-p))
def mov(x,n):
    if n<=1:return x.copy()
    l=n//2;r=n-1-l;xp=np.pad(x,(l,r),mode='edge');cs=np.r_[0.,np.cumsum(xp,dtype=np.float64)]
    return (cs[n:]-cs[:-n])/n

def overlap(a,b,spans):
    return min(sum(max(0.,min(b,z)-max(a,x)) for x,z in spans),max(0.,b-a))

def zero(): return {'kt':0.,'dt':0.,'kc':0.,'dc':0.,'segments':0}
def add(a,b): return {k:a[k]+b[k] for k in a}
def metric(q):
    den=q['kt']+q['dt']
    return {'accuracy':(q['kc']+q['dc'])/den if den else None,
            'keep_recall':q['kc']/q['kt'] if q['kt'] else None,
            'delete_recall':q['dc']/q['dt'] if q['dt'] else None,
            'segments':int(q['segments'])}

class TinyResidualTCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv1d(4,16,5,padding=2,dilation=1),nn.GELU(),
            nn.Conv1d(16,16,5,padding=8,dilation=4),nn.GELU(),
            nn.Conv1d(16,16,5,padding=32,dilation=16),nn.GELU(),
            nn.Conv1d(16,1,1),
        )
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,x): return self.net(x).squeeze(1)

def build_data():
    A=json.loads((LOCAL/'index.json').read_text(encoding='utf-8')); B=json.loads((INTERVAL/'index.json').read_text(encoding='utf-8')); bm={r['source']:r for r in B['rows']}
    _,raw=load_raw_intervals(LABELS); truth=[x for x in canonicalize(raw) if x.primary_eligible]; by=defaultdict(list)
    for iv in truth: by[iv.source].append(iv)
    data=[]
    for r in A['rows']:
        src=r['source']; z1=np.load(LOCAL/r['file']); z2=np.load(INTERVAL/bm[src]['file'])
        c=z1['centers'].astype(float); p1=z1['p_keep'].astype(float); p2=z2['p_keep'].astype(float); dur=float(z1['duration'])
        if len(c)!=len(p2) or not np.allclose(c,z2['centers'],atol=1e-6): raise RuntimeError('timeline mismatch '+src)
        stride=float(np.median(np.diff(c))) if len(c)>1 else 1.; l1=logit(p1); l2=logit(p2); ctx=mov(l1,max(1,round(60/stride))); con=l1-ctx
        u0=ALPHA*l1+(1-ALPHA)*l2+BETA*con+BIAS
        # Robust per-track standardized context channel; absolute evidence remains in l1/l2/u0.
        med=float(np.median(u0)); mad=float(np.median(np.abs(u0-med)))+1e-3; rel=np.clip((u0-med)/(1.4826*mad),-8,8)
        X=np.stack([np.clip(l1,-12,12),np.clip(l2,-12,12),np.clip(con,-12,12),rel],axis=0).astype(np.float32)
        y=np.zeros(len(c),np.float32); mask=np.zeros(len(c),bool)
        for iv in by[src]:
            m=(c>=iv.start)&(c<iv.end); y[m]=1. if iv.label=='KEEP' else 0.; mask[m]=True
        data.append({'source':src,'group':r['group'],'fold':int(r['fold']),'centers':c,'duration':dur,'stride':stride,'X':X,'u0':u0.astype(np.float32),'y':y,'mask':mask,'truth':by[src]})
    return data

def spans_from_u(d,u):
    seg=select_segments(np.asarray(u,float),frame_s=d['stride'],segment_cost=COST,min_keep_s=MIN_KEEP)
    base=max(0.,float(d['centers'][0]-d['stride']/2))
    return [[max(0.,base+a),min(d['duration'],base+b)] for a,b in seg if b>a]

def eval_sources(ds, residuals, scale):
    q=zero(); per_group=defaultdict(zero)
    for d,res in zip(ds,residuals):
        spans=spans_from_u(d,d['u0']+float(scale)*res); qq=zero(); qq['segments']=len(spans)
        for iv in d['truth']:
            kept=overlap(iv.start,iv.end,spans)
            if iv.label=='KEEP': qq['kt']+=iv.duration; qq['kc']+=kept
            else: qq['dt']+=iv.duration; qq['dc']+=iv.duration-kept
        q=add(q,qq); per_group[d['group']]=add(per_group[d['group']],qq)
    return metric(q),{g:metric(v) for g,v in per_group.items()}

def train_model(train,seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'; m=TinyResidualTCN().to(device); opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=2e-3)
    # Training examples are full tracks, but loss exists only where user truth is defined.
    order=list(range(len(train))); hist=[]
    for epoch in range(18):
        random.Random(seed+epoch).shuffle(order); m.train(); loss_sum=0.; nlab=0
        opt.zero_grad(set_to_none=True); accum=0
        for j in order:
            d=train[j]
            if not d['mask'].any(): continue
            x=torch.from_numpy(d['X'])[None].to(device); y=torch.from_numpy(d['y']).to(device); mask=torch.from_numpy(d['mask']).to(device)
            res=m(x)[0]; base=torch.from_numpy(d['u0']).to(device); logits=base+res
            bce=nn.functional.binary_cross_entropy_with_logits(logits[mask],y[mask],reduction='mean')
            reg=.01*torch.mean(res[mask]**2); loss=bce+reg
            (loss/8).backward(); accum+=1; loss_sum+=float(loss.detach())*int(mask.sum()); nlab+=int(mask.sum())
            if accum%8==0:
                torch.nn.utils.clip_grad_norm_(m.parameters(),2.0);opt.step();opt.zero_grad(set_to_none=True)
        if accum%8:
            torch.nn.utils.clip_grad_norm_(m.parameters(),2.0);opt.step();opt.zero_grad(set_to_none=True)
        hist.append(loss_sum/max(1,nlab))
    return m,hist

def predict(m,ds):
    device=next(m.parameters()).device;m.eval();out=[]
    with torch.inference_mode():
        for d in ds: out.append(m(torch.from_numpy(d['X'])[None].to(device))[0].cpu().numpy().astype(np.float32))
    return out

def macro_summary(per):
    ks=[m['keep_recall'] for m in per.values() if m['keep_recall'] is not None]; ds=[m['delete_recall'] for m in per.values() if m['delete_recall'] is not None]; ac=[m['accuracy'] for m in per.values()]
    q=max(1,math.ceil(len(ks)*.25)); return {'album_equal_accuracy':float(np.mean(ac)),'album_equal_keep_recall':float(np.mean(ks)),'album_equal_delete_recall':float(np.mean(ds)),'worst_keep_quartile':float(np.mean(np.sort(ks)[:q])),'keep_groups_below_0_80':int(np.sum(np.asarray(ks)<.8))}

def main():
    t0=time.time(); data=build_data(); folds=sorted(set(d['fold'] for d in data)); total=zero(); total_base=zero(); all_per={}; all_base_per={}; choices=[]
    for hold in folds:
        tr=[d for d in data if d['fold']!=hold]; te=[d for d in data if d['fold']==hold]
        m,h=train_model(tr,SEED+hold); rtr=predict(m,tr); rte=predict(m,te)
        train_base,_=eval_sources(tr,[np.zeros_like(x) for x in rtr],0.)
        opts=[]
        for s in SCALES:
            mm,_=eval_sources(tr,rtr,s)
            pareto=(mm['keep_recall'] >= train_base['keep_recall']-1e-12 and mm['delete_recall'] >= train_base['delete_recall']-1e-12)
            opts.append((1 if pareto else 0,mm['accuracy'],-s,s,mm))
        viable=[x for x in opts if x[0]==1]
        chosen=max(viable,key=lambda x:(x[1],x[2])) if viable else next(x for x in opts if x[3]==0.)
        scale=chosen[-2]; trainm=chosen[-1]; held,per=eval_sources(te,rte,scale); base,bper=eval_sources(te,[np.zeros_like(x) for x in rte],0.)
        # accumulate from exact seconds by recomputing q via helper-like loop
        def q_for(ds,rr,s):
            q=zero()
            for d,res in zip(ds,rr):
                spans=spans_from_u(d,d['u0']+s*res); q['segments']+=len(spans)
                for iv in d['truth']:
                    kept=overlap(iv.start,iv.end,spans)
                    if iv.label=='KEEP':q['kt']+=iv.duration;q['kc']+=kept
                    else:q['dt']+=iv.duration;q['dc']+=iv.duration-kept
            return q
        total=add(total,q_for(te,rte,scale)); total_base=add(total_base,q_for(te,rte,0.)); all_per.update(per);all_base_per.update(bper)
        rec={'fold':hold,'test_groups':sorted({d['group'] for d in te}),'scale':scale,'train_selected':trainm,'heldout':held,'baseline':base,'loss_first':h[0],'loss_last':h[-1]};choices.append(rec);print('FOLD',json.dumps(rec,ensure_ascii=False),flush=True)
    cand=metric(total);base=metric(total_base); cand.update(macro_summary(all_per));base.update(macro_summary(all_base_per))
    out={'schema':'asmr_nextgen_p6_temporal_residual_tcn_oof_v1','authority':'RESEARCH_SCREEN_NO_PRODUCTION_CHANGE','protocol':'5-fold album-group held-out residual TCN on already-OOF local/interval timelines; fixed DP; residual scale selected only on training folds; scale 0 is frozen baseline','architecture':{'channels':4,'hidden':16,'kernel':5,'dilations':[1,4,16],'epochs':18,'params':sum(p.numel() for p in TinyResidualTCN().parameters()),'receptive_field_approx_s':82},'candidate':cand,'baseline':base,'folds':choices,'elapsed_s':time.time()-t0}
    OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');print('FINAL',json.dumps({'candidate':cand,'baseline':base,'elapsed_s':out['elapsed_s']},ensure_ascii=False),flush=True)
if __name__=='__main__': main()




