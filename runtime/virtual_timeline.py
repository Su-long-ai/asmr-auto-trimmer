from __future__ import annotations

from typing import Iterable, Sequence
import numpy as np


def merge_cuts(cuts: Iterable[Sequence[float]], duration: float, gap: float = 0.0):
    xs=[]
    for c in cuts:
        if len(c)<2:
            continue
        a=max(0.0,min(float(duration),float(c[0])))
        b=max(0.0,min(float(duration),float(c[1])))
        if b>a:
            xs.append([a,b])
    xs.sort()
    out=[]
    for a,b in xs:
        if not out or a>out[-1][1]+float(gap):
            out.append([a,b])
        else:
            out[-1][1]=max(out[-1][1],b)
    return out


def cuts_to_keep(cuts: Iterable[Sequence[float]], duration: float, min_keep: float = 0.0):
    merged=merge_cuts(cuts,duration)
    keep=[]
    cur=0.0
    for a,b in merged:
        if a-cur>=float(min_keep):
            keep.append([cur,a])
        cur=max(cur,b)
    if float(duration)-cur>=float(min_keep):
        keep.append([cur,float(duration)])
    return keep


def output_duration(keep: Iterable[Sequence[float]], xfade: float = 0.65):
    keep=[[float(a),float(b)] for a,b in keep if float(b)>float(a)]
    if not keep:
        return 0.0
    total=sum(b-a for a,b in keep)
    for i in range(1,len(keep)):
        left=keep[i-1][1]-keep[i-1][0]
        right=keep[i][1]-keep[i][0]
        total-=max(0.08,min(float(xfade),left/3.0,right/3.0))
    return max(0.0,total)


def apply_keep_crossfade(audio: np.ndarray, keep: Iterable[Sequence[float]],
                         sr: int, xfade: float = 0.65) -> np.ndarray:
    """Build a mono analysis proxy entirely in memory.

    This is an analysis path, not the final export renderer. The final output
    remains an FFmpeg render from the source timeline.
    """
    x=np.asarray(audio,dtype=np.float32)
    if x.ndim!=1:
        raise ValueError("analysis proxy expects mono audio")
    parts=[]
    for a,b in keep:
        i=max(0,int(round(float(a)*sr)))
        j=min(len(x),int(round(float(b)*sr)))
        if j>i:
            parts.append(x[i:j])
    if not parts:
        return np.empty(0,dtype=np.float32)
    if len(parts)==1:
        return parts[0].copy()

    fade_sizes=[]
    for i in range(1,len(parts)):
        n=min(
            int(round(float(xfade)*sr)),
            max(1,len(parts[i-1])//3),
            max(1,len(parts[i])//3),
        )
        n=max(min(int(round(0.08*sr)),len(parts[i-1]),len(parts[i])),n)
        n=min(n,len(parts[i-1]),len(parts[i]))
        fade_sizes.append(n)

    out_n=sum(len(p) for p in parts)-sum(fade_sizes)
    out=np.empty(out_n,dtype=np.float32)
    pos=0
    out[:len(parts[0])]=parts[0]
    pos=len(parts[0])
    for i,p in enumerate(parts[1:]):
        n=fade_sizes[i]
        if n:
            # Match FFmpeg acrossfade qsin sample-for-sample.  FFmpeg's
            # incoming curve is sin(i/n*pi/2), while the outgoing curve is
            # cos((i+1)/n*pi/2).  Using linspace(..., endpoint=True) shifts
            # both curves and is enough to perturb long-context ASR after a
            # join, even though the waveform difference looks tiny.
            idx=np.arange(n,dtype=np.float64)
            fi=np.sin(idx/n*(np.pi/2.0)).astype(np.float32)
            fo=np.cos((idx+1.0)/n*(np.pi/2.0)).astype(np.float32)
            out[pos-n:pos]=out[pos-n:pos]*fo+p[:n]*fi
        rest=p[n:]
        out[pos:pos+len(rest)]=rest
        pos+=len(rest)
    return out


def ffmpeg_stage(input_label: str, keep: Iterable[Sequence[float]],
                 output_label: str, prefix: str, xfade: float = 0.65):
    """Return one composable FFmpeg filter stage.

    Unlike the legacy per-file render, this can be chained repeatedly inside
    one filter graph so stage1 -> speech audit -> cleanup is rendered once.
    """
    keep=[[float(a),float(b)] for a,b in keep if float(b)>float(a)]
    if not keep:
        raise ValueError("stage has no keep intervals")
    inp=input_label.strip("[]")
    out=output_label.strip("[]")
    lines=[]
    sources=[]
    if len(keep)==1:
        sources=[inp]
    else:
        sources=[f"{prefix}s{i}" for i in range(len(keep))]
        pads="".join(f"[{s}]" for s in sources)
        lines.append(f"[{inp}]asplit={len(keep)}{pads}")
    trimmed=[]
    for i,((a,b),src) in enumerate(zip(keep,sources)):
        lab=f"{prefix}k{i}"
        lines.append(
            f"[{src}]atrim=start={a:.6f}:end={b:.6f},"
            f"asetpts=PTS-STARTPTS[{lab}]"
        )
        trimmed.append(lab)
    if len(trimmed)==1:
        lines.append(f"[{trimmed[0]}]anull[{out}]")
        return lines
    prev=trimmed[0]
    for i in range(1,len(trimmed)):
        left=keep[i-1][1]-keep[i-1][0]
        right=keep[i][1]-keep[i][0]
        d=max(.08,min(float(xfade),left/3.0,right/3.0))
        lab=f"{prefix}x{i}"
        lines.append(
            f"[{prev}][{trimmed[i]}]acrossfade=d={d:.6f}:"
            f"c1=qsin:c2=qsin[{lab}]"
        )
        prev=lab
    lines.append(f"[{prev}]anull[{out}]")
    return lines


def chained_filter(stages, source_label: str = "0:a", final_label: str = "out"):
    """Compose [(keep, prefix), ...] into one FFmpeg filter graph."""
    if not stages:
        return [f"[{source_label.strip('[]')}]anull[{final_label.strip('[]')}]"]
    lines=[]
    current=source_label.strip("[]")
    for i,(keep,prefix) in enumerate(stages):
        out=final_label.strip("[]") if i==len(stages)-1 else f"vtstage{i}"
        lines.extend(ffmpeg_stage(current,keep,out,prefix))
        current=out
    return lines


def apply_cuts_crossfade(audio: np.ndarray, cuts: Iterable[Sequence[float]],
                         sr: int, xfade: float = 0.65,
                         min_keep: float = 0.5):
    """Apply one stage of cuts to a mono analysis proxy in memory.

    Returns (new_audio, keep, merged_cuts). Coordinates in cuts are on the
    current proxy clock, exactly like each legacy destructive stage.
    """
    duration=len(audio)/float(sr)
    merged=merge_cuts(cuts,duration)
    keep=cuts_to_keep(merged,duration,min_keep=min_keep)
    if not keep:
        return np.empty(0,dtype=np.float32),[],merged
    return apply_keep_crossfade(audio,keep,sr,xfade=xfade),keep,merged
