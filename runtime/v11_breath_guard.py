from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import librosa

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import stereo_semantic_gate_v4 as gate

THRESHOLD=0.210
FEATURE_INDEX=20
FEATURE_NAME="breathing.channel_max"
SCHEMA="v11_breathing_channel_guard_v2"

def score_spans(source,spans,device="cuda"):
    """Mirror the production/V58 CLAP window extraction and interleaved encode path."""
    source=Path(source).resolve()
    spans=[(float(a),float(b)) for a,b in spans]
    if not spans:return []
    model,head=gate.load(device)
    need=int(round(gate.WIN_S*gate.SR))
    hop=int(round(gate.HOP_S*gate.SR))
    out=[]
    for a,b in spans:
        dur=max(0.0,b-a)
        wave,_=librosa.load(str(source),sr=gate.SR,mono=False,offset=a,duration=dur)
        if wave.ndim==1:wave=np.stack([wave,wave],axis=0)
        elif wave.shape[0]==1:wave=np.repeat(wave,2,axis=0)
        elif wave.shape[0]>2:wave=wave[:2]
        n=int(round(dur*gate.SR))
        if wave.shape[1]<n:wave=np.pad(wave,((0,0),(0,n-wave.shape[1])))
        elif wave.shape[1]>n:wave=wave[:,:n]
        starts=list(range(0,max(1,n-need+1),hop))
        last=max(0,n-need)
        if not starts:starts=[0]
        if abs(starts[-1]-last)>int(.05*gate.SR):starts.append(last)
        wavs=[];lr=[];rr=[]
        for st in starts:
            l=np.asarray(wave[0,st:st+need],np.float32)
            r=np.asarray(wave[1,st:st+need],np.float32)
            if len(l)<need:l=np.pad(l,(0,need-len(l)))
            if len(r)<need:r=np.pad(r,(0,need-len(r)))
            # Exact production cache order: L,R,L,R,...
            wavs.extend([l,r]);lr.append(gate._rms(l));rr.append(gate._rms(r))
        chunks=[]
        for j in range(0,len(wavs),64):
            chunks.append(np.asarray(model.encode(wavs[j:j+64],batch_size=16,show_progress_bar=False),np.float32))
        E=np.concatenate(chunks,axis=0)
        L=E[0::2];R=E[1::2]
        feat=gate._features(L,R,head["text_embeddings"],lr,rr)
        vals=np.asarray(feat[:,FEATURE_INDEX],float)
        s=float(vals.min())
        out.append({"span":[a,b],"feature":FEATURE_NAME,"feature_index":FEATURE_INDEX,
                    "min_over_windows":s,"threshold":THRESHOLD,"guard_keep":bool(s>=THRESHOLD),
                    "window_values":[float(x) for x in vals]})
    return out
