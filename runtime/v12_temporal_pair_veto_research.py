from __future__ import annotations
from pathlib import Path
import subprocess
import numpy as np
import librosa

SR=24000
HOP=240
FRAME=1200
DLOG_DIFF_THRESHOLD=0.0
RMS_RATIO_DIFF_THRESHOLD=-2.9

def _decode(source,start,end):
    q=subprocess.run(["ffmpeg","-v","error","-ss",f"{float(start):.6f}","-t",f"{max(.05,float(end)-float(start)):.6f}",
      "-i",str(source),"-map","0:a:0","-ac","2","-ar",str(SR),"-f","f32le","pipe:1"],
      check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
      creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    x=np.frombuffer(q.stdout,dtype="<f4")
    if x.size%2:x=x[:-1]
    if not x.size:raise RuntimeError("empty decode")
    return x.reshape(-1,2).T.copy()

def _rms_summary(y):
    rms=librosa.feature.rms(y=y,frame_length=FRAME,hop_length=HOP,center=True)[0]+1e-8
    logr=np.log(rms+1e-8)
    dlog=np.diff(logr,prepend=logr[0])
    q=np.quantile(rms,[.5,.95])
    return {
      "rms_mean":float(rms.mean()),
      "rms_p95_p50":float(q[1]/max(q[0],1e-8)),
      "dlog_pos_p95":float(np.quantile(dlog,.95)),
    }

def score_span(source,start,end):
    w=_decode(source,start,end)
    L=_rms_summary(w[0]);R=_rms_summary(w[1])
    quiet,loud=(L,R) if L["rms_mean"]<=R["rms_mean"] else (R,L)
    f1=float(quiet["dlog_pos_p95"]-loud["dlog_pos_p95"])
    f2=float(quiet["rms_p95_p50"]-loud["rms_p95_p50"])
    return {
      "q_minus_l_dlog_pos_p95":f1,
      "q_minus_l_rms_p95_p50":f2,
      "veto":bool(f1>=DLOG_DIFF_THRESHOLD and f2<=RMS_RATIO_DIFF_THRESHOLD),
      "thresholds":{"q_minus_l_dlog_pos_p95_ge":DLOG_DIFF_THRESHOLD,
                    "q_minus_l_rms_p95_p50_le":RMS_RATIO_DIFF_THRESHOLD},
    }
