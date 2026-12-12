from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import hashlib
import json
import os
import sys
import numpy as np

RUNTIME=Path(__file__).resolve().parents[2]/"runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0,str(RUNTIME))

import v070_boundary_raw1_shadow as raw1


@dataclass(frozen=True)
class BoundaryAdapterConfig:
    edge_context_s: float = 6.0
    min_delete_s: float = 0.75


def merge_spans(spans):
    xs=sorted(
        [[float(a),float(b)] for a,b in spans if float(b)>float(a)]
    )
    out=[]
    for a,b in xs:
        if not out or a>out[-1][1]+1e-7:
            out.append([a,b])
        else:
            out[-1][1]=max(out[-1][1],b)
    return out


def keep_to_cuts(keep: Sequence[Sequence[float]], duration: float):
    keep=merge_spans(keep)
    cuts=[];cur=0.0
    for a,b in keep:
        a=max(0.0,min(float(duration),a))
        b=max(a,min(float(duration),b))
        if a>cur+1e-7:
            cuts.append([cur,a])
        cur=max(cur,b)
    if float(duration)>cur+1e-7:
        cuts.append([cur,float(duration)])
    return cuts


def cuts_to_keep(cuts: Sequence[Sequence[float]], duration: float):
    cuts=merge_spans(cuts)
    keep=[];cur=0.0
    for a,b in cuts:
        if a>cur+1e-7:
            keep.append([cur,a])
        cur=max(cur,b)
    if duration>cur+1e-7:
        keep.append([cur,float(duration)])
    return keep


def _local_refine(a,b,centers,p_keep,direction,cfg):
    if b-a < cfg.min_delete_s+raw1.MIN_SHRINK_S:
        return None
    z=raw1.refine_from_scores(
        a,b,centers,p_keep,direction_hint=direction
    )
    return z if z.get("action")=="SHRINK" else None


def refine_coarse_cuts_from_scores(
    cuts: Sequence[Sequence[float]],
    duration: float,
    centers: Sequence[float],
    p_keep: Sequence[float],
    cfg: BoundaryAdapterConfig=BoundaryAdapterConfig(),
):
    """Shrink coarse P2 DROP spans near their edges only.

    This is a research adapter around the frozen v0.7 raw1 boundary head.
    It can only rescue audio from a coarse DROP; it never creates or expands
    deletion. Each edge is inspected in a bounded local context so the old
    "last crossing" logic cannot jump across a long P2 DROP region.
    """
    centers=np.asarray(centers,dtype=float)
    p_keep=np.asarray(p_keep,dtype=float)
    out=[];details=[]
    for a0,b0 in merge_spans(cuts):
        a=float(a0);b=float(b0)
        new_a=a;new_b=b
        left=None;right=None
        # Track edges cannot be rescued beyond the source boundary.
        if a>1e-7:
            la=a
            lb=min(b,a+float(cfg.edge_context_s))
            left=_local_refine(
                la,lb,centers,p_keep,"LEFT_KEEP",cfg
            )
            if left is not None:
                new_a=max(new_a,float(left["proposal"][0]))
        if b<float(duration)-1e-7:
            ra=max(a,b-float(cfg.edge_context_s))
            rb=b
            right=_local_refine(
                ra,rb,centers,p_keep,"RIGHT_KEEP",cfg
            )
            if right is not None:
                new_b=min(new_b,float(right["proposal"][1]))

        # If both rescues would consume too much of a short DROP, retain only
        # the smaller rescue. This preserves the original destructive intent.
        if new_b-new_a < float(cfg.min_delete_s):
            candidates=[]
            if left is not None:
                candidates.append((
                    float(left.get("rescued_s",0.0)),
                    max(a,float(left["proposal"][0])),b,"left"
                ))
            if right is not None:
                candidates.append((
                    float(right.get("rescued_s",0.0)),
                    a,min(b,float(right["proposal"][1])),"right"
                ))
            valid=[x for x in candidates if x[2]-x[1]>=cfg.min_delete_s]
            if valid:
                _,new_a,new_b,_=min(valid,key=lambda x:x[0])
            else:
                new_a,new_b=a,b

        if new_b-new_a>=float(cfg.min_delete_s):
            out.append([new_a,new_b])
        details.append({
            "original":[a,b],
            "proposal":[new_a,new_b],
            "rescued_s":max(0.0,(b-a)-(new_b-new_a)),
            "left":left,
            "right":right,
            "subset_ok":bool(new_a>=a-1e-7 and new_b<=b+1e-7),
        })

    return merge_spans(out),details


def _load_raw_frames(source: Path):
    """Load V298 raw frames from an explicit read-only research cache when set.

    This avoids re-running M2D just because the production runtime has a
    different cache root. Without the override, production behavior is
    unchanged and falls back to asmr_v2_shadow.extract_fulltrack_frames.
    """
    root=os.environ.get("ASMR_NEXTGEN_RAW_FRAME_CACHE","").strip()
    if root:
        cache=Path(root)
        st=source.stat()
        k=hashlib.sha256(
            f"{source.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()
        ).hexdigest()
        fp=cache/f"{k}.npy"
        mp=cache/f"{k}.json"
        if fp.is_file() and mp.is_file():
            meta=json.loads(mp.read_text(encoding="utf-8"))
            return (
                np.load(fp).astype(np.float32),
                float(meta["duration_s"]),
                {"cache_hit":True,"cache_kind":"nextgen_raw_override"},
            )
        raise FileNotFoundError(
            f"explicit ASMR_NEXTGEN_RAW_FRAME_CACHE entry missing: {fp}"
        )

    from asmr_v2_shadow import extract_fulltrack_frames
    return extract_fulltrack_frames(source)


def refine_keep_plan(
    source: Path,
    keep: Sequence[Sequence[float]],
    cfg: BoundaryAdapterConfig=BoundaryAdapterConfig(),
):
    """Refine one P2 KEEP plan using the frozen raw-frame boundary model."""
    source=Path(source).resolve()
    frames,duration,timing=_load_raw_frames(source)
    _,_,_,frame_s,_=raw1._load_model()
    centers=(np.arange(len(frames),dtype=float)+.5)*float(frame_s)
    p_keep=raw1.score_raw_frames(np.asarray(frames,dtype=np.float32))
    coarse_cuts=keep_to_cuts(keep,float(duration))
    refined_cuts,details=refine_coarse_cuts_from_scores(
        coarse_cuts,float(duration),centers,p_keep,cfg
    )
    return {
        "source":str(source),
        "duration":float(duration),
        "coarse_keep":merge_spans(keep),
        "coarse_cuts":coarse_cuts,
        "refined_cuts":refined_cuts,
        "refined_keep":cuts_to_keep(refined_cuts,float(duration)),
        "details":details,
        "raw_frame_timing":timing,
        "authority":"NEXTGEN_P3_RESEARCH_SHRINK_ONLY",
    }
