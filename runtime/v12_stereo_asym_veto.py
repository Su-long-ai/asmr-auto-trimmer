from __future__ import annotations
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import librosa

SR=24000
HOP=240
FRAME=1200
QFLUX_THRESHOLD=1.75
RMS_CV_GAP_THRESHOLD=0.806281476020813
MAX_PARALLEL_SPANS=4

def _decode_stereo(source: str|Path, start: float, end: float) -> np.ndarray:
    start=float(start); end=float(end); dur=max(0.05,end-start)
    q=subprocess.run([
        "ffmpeg","-v","error","-ss",f"{start:.6f}","-t",f"{dur:.6f}",
        "-i",str(source),"-map","0:a:0","-ac","2","-ar",str(SR),
        "-f","f32le","pipe:1"
    ],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
      creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    x=np.frombuffer(q.stdout,dtype="<f4")
    if x.size%2:x=x[:-1]
    if x.size==0:raise RuntimeError(f"empty decode: {source} {start}-{end}")
    return x.reshape(-1,2).T.copy()

def _channel_stats(y: np.ndarray) -> tuple[float,float,float]:
    rms=librosa.feature.rms(y=y,frame_length=FRAME,hop_length=HOP,center=True)[0]+1e-8
    flux=librosa.onset.onset_strength(y=y,sr=SR,hop_length=HOP,aggregate=np.mean)
    n=min(len(rms),len(flux))
    if n<=0:
        raise RuntimeError("empty temporal frames")
    rms=rms[:n]; flux=flux[:n]
    rms_mean=float(rms.mean())
    rms_cv=float(rms.std()/max(rms_mean,1e-8))
    flux_mean=float(flux.mean())
    flux_cv=float(flux.std()/max(flux_mean,1e-8))
    return rms_mean,rms_cv,flux_cv

def score_span(source: str|Path, start: float, end: float) -> dict:
    w=_decode_stereo(source,start,end)
    lm,lcv,lfcv=_channel_stats(w[0])
    rm,rcv,rfcv=_channel_stats(w[1])
    quiet_flux_cv=float(lfcv if lm<=rm else rfcv)
    channel_rms_cv_gap=float(abs(lcv-rcv))
    veto=bool(quiet_flux_cv>=QFLUX_THRESHOLD and channel_rms_cv_gap>=RMS_CV_GAP_THRESHOLD)
    return {
        "quiet_flux_cv":quiet_flux_cv,
        "channel_rms_cv_gap":channel_rms_cv_gap,
        "qflux_threshold":QFLUX_THRESHOLD,
        "rms_cv_gap_threshold":RMS_CV_GAP_THRESHOLD,
        "veto":veto,
    }

def score_spans(source: str|Path, spans, max_workers: int=MAX_PARALLEL_SPANS) -> list[dict]:
    spans=[(float(a),float(b)) for a,b in spans]
    if not spans:
        return []
    workers=max(1,min(int(max_workers),len(spans)))
    if workers==1:
        return [score_span(source,a,b) for a,b in spans]
    # Exact same per-span decoder/feature path, only scheduled concurrently.
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures=[ex.submit(score_span,source,a,b) for a,b in spans]
        return [f.result() for f in futures]
