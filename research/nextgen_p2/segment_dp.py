from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import math
import numpy as np

try:
    from numba import njit
except Exception:
    njit=None

if njit is not None:
    @njit(cache=True)
    def _select_indices_numba(u, frame_s, segment_cost, min_frames):
        n=u.size
        P=np.empty(n+1,dtype=np.float64)
        P[0]=0.0
        acc=0.0
        for i in range(n):
            acc+=u[i]*frame_s
            P[i+1]=acc

        best=np.zeros(n+1,dtype=np.float64)
        prev=np.empty(n+1,dtype=np.int64)
        kind=np.zeros(n+1,dtype=np.int8)
        prev[0]=-1
        cand_val=-1e300
        cand_j=-1

        for i in range(1,n+1):
            j=i-min_frames
            if j>=0:
                v=best[j]-P[j]
                if v>cand_val:
                    cand_val=v
                    cand_j=j

            best[i]=best[i-1]
            prev[i]=i-1
            kind[i]=0
            if cand_j>=0:
                v=cand_val+P[i]-segment_cost
                if v>best[i]+1e-12:
                    best[i]=v
                    prev[i]=cand_j
                    kind[i]=1

        starts=np.empty(n,dtype=np.int64)
        ends=np.empty(n,dtype=np.int64)
        count=0
        i=n
        while i>0:
            if kind[i]==1:
                j=prev[i]
                starts[count]=j
                ends[count]=i
                count+=1
                i=j
            else:
                i=prev[i]

        rs=np.empty(count,dtype=np.int64)
        re=np.empty(count,dtype=np.int64)
        for k in range(count):
            rs[k]=starts[count-1-k]
            re[k]=ends[count-1-k]
        return rs,re
else:
    _select_indices_numba=None


@dataclass(frozen=True)
class Weights:
    target: float = 1.0
    preference: float = 1.0
    interference: float = 1.0
    quality: float = 0.35
    continuity: float = 0.35
    bias: float = 0.0


def _logit(p):
    p=np.clip(np.asarray(p,dtype=np.float64),1e-5,1-1e-5)
    return np.log(p/(1-p))


def compose_utility(
    *,
    target: Sequence[float],
    preference: Sequence[float],
    interference: Sequence[float],
    quality: Sequence[float] | None = None,
    continuity: Sequence[float] | None = None,
    weights: Weights = Weights(),
) -> np.ndarray:
    """Compose one per-frame keep utility on a common timeline.

    Probabilistic heads are converted to logits so 0.5 is neutral.
    Interference is a probability of undesirable content and is subtracted.
    Quality and continuity are expected in [0,1] and centered at 0.5.
    """
    t=np.asarray(target,dtype=np.float64)
    p=np.asarray(preference,dtype=np.float64)
    bad=np.asarray(interference,dtype=np.float64)
    if not (len(t)==len(p)==len(bad)):
        raise ValueError("score arrays must share one timeline")
    q=np.full(len(t),.5,dtype=np.float64) if quality is None else np.asarray(quality,dtype=np.float64)
    c=np.full(len(t),.5,dtype=np.float64) if continuity is None else np.asarray(continuity,dtype=np.float64)
    if len(q)!=len(t) or len(c)!=len(t):
        raise ValueError("quality/continuity length mismatch")
    return (
        weights.target*_logit(t)
        + weights.preference*_logit(p)
        - weights.interference*_logit(bad)
        + weights.quality*(2*np.clip(q,0,1)-1)
        + weights.continuity*(2*np.clip(c,0,1)-1)
        + weights.bias
    )


def select_segments(
    utility: Sequence[float],
    *,
    frame_s: float,
    segment_cost: float,
    min_keep_s: float = 3.0,
) -> list[list[float]]:
    """Globally maximize kept utility minus a fixed cost per kept segment.

    Objective:
        sum(utility[i] * frame_s for kept i) - segment_cost * number_of_segments

    A kept segment must last at least min_keep_s. Negative utility inside a
    good segment is allowed; the DP bridges a short bad patch when doing so is
    cheaper than ending one segment and starting another.

    Complexity is O(n). Numba is used when available; the fallback is identical.
    """
    u=np.asarray(utility,dtype=np.float64).reshape(-1)
    n=len(u)
    if n==0:
        return []
    if not math.isfinite(frame_s) or frame_s<=0:
        raise ValueError("frame_s must be positive")
    if segment_cost<0 or not math.isfinite(segment_cost):
        raise ValueError("segment_cost must be finite and nonnegative")
    m=max(1,int(math.ceil(min_keep_s/frame_s-1e-12)))

    if _select_indices_numba is not None:
        starts,ends=_select_indices_numba(u,float(frame_s),float(segment_cost),int(m))
        return [[float(a*frame_s),float(min(n*frame_s,b*frame_s))] for a,b in zip(starts,ends)]

    P=np.empty(n+1,dtype=np.float64);P[0]=0.0
    np.cumsum(u*frame_s,out=P[1:])
    best=np.zeros(n+1,dtype=np.float64)
    prev=np.full(n+1,-1,dtype=np.int64)
    kind=np.zeros(n+1,dtype=np.int8)
    cand_val=-np.inf
    cand_j=-1
    for i in range(1,n+1):
        j=i-m
        if j>=0:
            v=best[j]-P[j]
            if v>cand_val:
                cand_val=float(v);cand_j=int(j)
        best[i]=best[i-1]
        prev[i]=i-1
        kind[i]=0
        if cand_j>=0:
            v=cand_val+P[i]-segment_cost
            if v>best[i]+1e-12:
                best[i]=v
                prev[i]=cand_j
                kind[i]=1

    segs=[]
    i=n
    while i>0:
        if kind[i]==1:
            j=int(prev[i])
            segs.append([j*frame_s,min(n*frame_s,i*frame_s)])
            i=j
        else:
            i=int(prev[i])
    segs.reverse()
    return segs

def mask_from_segments(n: int, frame_s: float, segments: Sequence[Sequence[float]]) -> np.ndarray:
    m=np.zeros(n,dtype=bool)
    for a,b in segments:
        ia=max(0,int(math.floor(float(a)/frame_s+1e-9)))
        ib=min(n,int(math.ceil(float(b)/frame_s-1e-9)))
        if ib>ia:
            m[ia:ib]=True
    return m


def objective(
    utility: Sequence[float],
    segments: Sequence[Sequence[float]],
    *,
    frame_s: float,
    segment_cost: float,
) -> float:
    u=np.asarray(utility,dtype=np.float64).reshape(-1)
    m=mask_from_segments(len(u),frame_s,segments)
    return float((u[m]*frame_s).sum()-segment_cost*len(segments))
