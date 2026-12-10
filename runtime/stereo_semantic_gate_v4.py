from __future__ import annotations
import inspect, sys
from pathlib import Path
import numpy as np, librosa, torch, joblib
from runtime_paths import model_root

ROOT=Path(__file__).resolve().parent
HEAD=ROOT/"stereo_pair_preference_head_v4_textonly.joblib"
MODEL_ID="laion/clap-htsat-unfused"
LOCAL_MODEL=model_root()/"clap_htsat_unfused"


def model_ref():
    return str(LOCAL_MODEL) if (LOCAL_MODEL/"config.json").is_file() else MODEL_ID
SR=48000
WIN_S=2.0
HOP_S=1.0

from runtime_paths import audiosetfit_src
sys.path.insert(0,str(audiosetfit_src()))
from audiosetfit import AudioSetFitModel

_MODEL=None
_HEAD=None

def load(device="cuda"):
    global _MODEL,_HEAD
    if _HEAD is None:
        _HEAD=joblib.load(HEAD)
    if _MODEL is None:
        _MODEL=AudioSetFitModel.from_pretrained(model_ref(),labels=["not_preferred","preferred"],device=device)
    return _MODEL,_HEAD

def _rms(x):
    return float(np.sqrt(np.mean(np.asarray(x,dtype=np.float32)**2)+1e-12))

def _features(el,er,text_emb,left_rms,right_rms):
    el=np.asarray(el,dtype=np.float32);er=np.asarray(er,dtype=np.float32);te=np.asarray(text_emb,dtype=np.float32)
    sl=el@te.T;sr=er@te.T
    txt=[]
    for k in range(te.shape[0]):
        txt.extend([np.maximum(sl[:,k],sr[:,k]),np.minimum(sl[:,k],sr[:,k]),
                    np.abs(sl[:,k]-sr[:,k]),(sl[:,k]+sr[:,k])*.5])
    txt=np.stack(txt,axis=1)
    cross=np.maximum(sl[:,0]+sr[:,2],sr[:,0]+sl[:,2])
    cross2=np.maximum(sl[:,1]+sr[:,3],sr[:,1]+sl[:,3])
    same=np.maximum(sl[:,0]+sl[:,2],sr[:,0]+sr[:,2])
    same2=np.maximum(sl[:,1]+sl[:,3],sr[:,1]+sr[:,3])
    opp1=(sl[:,0]-sl[:,2])+(sr[:,2]-sr[:,0])
    opp2=(sr[:,0]-sr[:,2])+(sl[:,2]-sl[:,0])
    opposed=np.maximum(opp1,opp2)
    cross_mat=np.stack([cross,cross2,same,same2,cross-same,cross2-same2,opposed],axis=1)
    lr=np.asarray(left_rms,dtype=np.float32);rr=np.asarray(right_rms,dtype=np.float32)
    rms=np.stack([np.log10(lr+1e-8),np.log10(rr+1e-8),
                  np.abs(np.log10(lr+1e-8)-np.log10(rr+1e-8))],axis=1)
    return np.concatenate([txt,cross_mat,rms],axis=1).astype(np.float32)

def score_spans(source,spans,device="cuda"):
    model,head=load(device)
    source=Path(source)
    need=int(round(WIN_S*SR))
    all_left=[]; all_right=[]; all_lr=[]; all_rr=[]; all_meta=[]; owners=[]
    span_defs=[]
    for si,(a,b) in enumerate(spans):
        a=float(a); b=float(b); span_defs.append((a,b))
        wave,_=librosa.load(str(source),sr=SR,mono=False,offset=a,duration=max(0.0,b-a))
        if wave.ndim==1: wave=np.stack([wave,wave],axis=0)
        elif wave.shape[0]==1: wave=np.repeat(wave,2,axis=0)
        elif wave.shape[0]>2: wave=wave[:2]
        starts=list(np.arange(a,max(a,b-WIN_S)+1e-6,HOP_S))
        if not starts: starts=[a]
        last=max(a,b-WIN_S)
        if abs(starts[-1]-last)>.05: starts.append(last)
        for st in starts:
            en=min(b,st+WIN_S)
            i0=max(0,int(round((st-a)*SR))); i1=i0+need
            l=np.asarray(wave[0,i0:i1],dtype=np.float32)
            r=np.asarray(wave[1,i0:i1],dtype=np.float32)
            if len(l)<need: l=np.pad(l,(0,need-len(l)))
            if len(r)<need: r=np.pad(r,(0,need-len(r)))
            all_left.append(l); all_right.append(r)
            all_lr.append(_rms(l)); all_rr.append(_rms(r))
            all_meta.append((float(st),float(en))); owners.append(si)
    if not all_left:
        return []
    emb=np.asarray(model.encode(all_left+all_right,batch_size=8,show_progress_bar=False),dtype=np.float32)
    n=len(all_left); el=emb[:n]; er=emb[n:]
    feat=_features(el,er,head["text_embeddings"],all_lr,all_rr)
    scores=head["classifier"].predict_proba(feat)[:,1]
    results=[]
    owners=np.asarray(owners,dtype=np.int32)
    for si,(a,b) in enumerate(span_defs):
        ids=np.flatnonzero(owners==si)
        ss=scores[ids]
        windows=[{"start":all_meta[i][0],"end":all_meta[i][1],"score":float(scores[i])} for i in ids]
        results.append({"span":[a,b],"windows":windows,"mean":float(np.mean(ss)),
                        "median":float(np.median(ss)),"max":float(np.max(ss)),
                        "min":float(np.min(ss)),"p10":float(np.quantile(ss,.1)),
                        "p25":float(np.quantile(ss,.25))})
    return results
