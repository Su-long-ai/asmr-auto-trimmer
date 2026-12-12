from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence
import numpy as np


@dataclass(frozen=True)
class SelectorConfig:
    transition_cost: float = 2.0
    keep_bias: float = 0.0
    min_keep_s: float = 4.0
    min_drop_s: float = 1.0
    bridge_drop_s: float = 2.0


def multiscale_score(prob: Sequence[float], step_s: float) -> np.ndarray:
    """Fuse local preference with 1-3s, 6-12s and 30-60s continuity context."""
    p=np.clip(np.asarray(prob,dtype=np.float64),1e-5,1-1e-5)
    logit=np.log(p/(1-p))

    def avg(seconds):
        n=max(1,int(round(seconds/max(step_s,1e-9))))
        if n<=1:
            return logit.copy()
        ker=np.ones(n,dtype=np.float64)/n
        # edge pad avoids artificial low score at track boundaries.
        left=n//2
        right=n-1-left
        z=np.pad(logit,(left,right),mode="edge")
        return np.convolve(z,ker,mode="valid")

    # Local evidence remains dominant. Longer contexts stabilize continuity.
    return (
        .48*logit
        +.20*avg(2.0)
        +.20*avg(9.0)
        +.12*avg(45.0)
    )


def binary_dp(utility: Sequence[float], transition_cost: float, keep_bias: float=0.0):
    """Exact two-state DP: maximize utility of KEEP while charging every state switch."""
    u=np.asarray(utility,dtype=np.float64)+float(keep_bias)
    n=len(u)
    if n==0:
        return np.zeros(0,dtype=bool)
    # State 0=DROP, 1=KEEP.
    score=np.full((n,2),-np.inf,dtype=np.float64)
    back=np.zeros((n,2),dtype=np.int8)
    score[0,0]=0.0
    score[0,1]=u[0]
    c=float(transition_cost)
    for i in range(1,n):
        # DROP
        stay=score[i-1,0]
        switch=score[i-1,1]-c
        if stay>=switch:
            score[i,0]=stay; back[i,0]=0
        else:
            score[i,0]=switch; back[i,0]=1
        # KEEP
        stay=score[i-1,1]+u[i]
        switch=score[i-1,0]-c+u[i]
        if stay>=switch:
            score[i,1]=stay; back[i,1]=1
        else:
            score[i,1]=switch; back[i,1]=0
    state=int(score[-1,1]>score[-1,0])
    mask=np.zeros(n,dtype=bool)
    for i in range(n-1,-1,-1):
        mask[i]=state==1
        if i:
            state=int(back[i,state])
    return mask


def _runs(mask):
    mask=np.asarray(mask,dtype=bool)
    if not len(mask):
        return []
    out=[];a=0;v=bool(mask[0])
    for i in range(1,len(mask)):
        if bool(mask[i])!=v:
            out.append([a,i,v]);a=i;v=bool(mask[i])
    out.append([a,len(mask),v])
    return out


def regularize_mask(mask: Sequence[bool], step_s: float, cfg: SelectorConfig):
    """Apply listening-oriented duration constraints after exact DP.

    Short DROP islands are bridged first; very short KEEP islands are then
    removed. This intentionally tolerates brief low-quality moments inside a
    long good segment instead of fragmenting the product.
    """
    m=np.asarray(mask,dtype=bool).copy()
    bridge_n=max(0,int(round(cfg.bridge_drop_s/step_s)))
    min_keep_n=max(1,int(np.ceil(cfg.min_keep_s/step_s)))
    min_drop_n=max(1,int(np.ceil(cfg.min_drop_s/step_s)))

    for a,b,v in _runs(m):
        if not v and a>0 and b<len(m) and (b-a)<=bridge_n:
            m[a:b]=True
    for a,b,v in _runs(m):
        if v and (b-a)<min_keep_n:
            m[a:b]=False
    for a,b,v in _runs(m):
        if not v and a>0 and b<len(m) and (b-a)<min_drop_n:
            m[a:b]=True
    return m


def select_keep(prob: Sequence[float], centers: Sequence[float], duration: float,
                cfg: SelectorConfig=SelectorConfig(), apply_multiscale: bool=True):
    centers=np.asarray(centers,dtype=np.float64)
    if len(centers)==0:
        return [],np.zeros(0,dtype=bool),np.zeros(0,dtype=float)
    if len(centers)>1:
        step=float(np.median(np.diff(centers)))
    else:
        step=max(float(duration),1.0)
    if apply_multiscale:
        utility=multiscale_score(prob,step)
    else:
        p=np.clip(np.asarray(prob,dtype=np.float64),1e-5,1-1e-5)
        utility=np.log(p/(1-p))
    mask=binary_dp(utility,cfg.transition_cost,cfg.keep_bias)
    mask=regularize_mask(mask,step,cfg)

    # Convert center decisions to continuous track intervals.
    half=step/2.0
    spans=[]
    for a,b,v in _runs(mask):
        if not v:
            continue
        lo=max(0.0,float(centers[a]-half))
        hi=min(float(duration),float(centers[b-1]+half))
        if hi>lo:
            if spans and lo<=spans[-1][1]+1e-6:
                spans[-1][1]=max(spans[-1][1],hi)
            else:
                spans.append([lo,hi])
    return spans,mask,utility
