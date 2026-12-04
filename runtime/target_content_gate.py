from __future__ import annotations
import json, os, subprocess
from pathlib import Path
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

def run_hidden(*args, **kwargs):
    if os.name == "nt":
        kwargs.setdefault(
            "creationflags",
            getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
        if "startupinfo" not in kwargs:
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 0
            kwargs["startupinfo"] = si
    return subprocess.run(*args, **kwargs)

MODEL_ID="MIT/ast-finetuned-audioset-10-10-0.4593"
SR=16000
WIN=10.0
TARGET_LABEL="Chewing, mastication"
STRONG_ACCEPT=0.020
CONFIDENT_REJECT_MAX=0.004
CONFIDENT_REJECT_MEAN=0.0015
INITIAL_WINDOWS=12
EXTRA_WINDOWS=8
TARGET_NAME_HINTS=("耳舐","耳舐め","耳舔","舔耳","舐め","lick","licking","mouth sound","mouthsound")

def probe_duration(path:Path)->float:
    q=run_hidden(["ffprobe","-v","error","-show_entries","format=duration",
                      "-of","default=nw=1:nk=1",str(path)],
                     stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,check=True)
    return float(q.stdout.strip())

def decode_window(path:Path,start:float,dur:float=WIN):
    q=run_hidden(["ffmpeg","-v","error","-ss",f"{max(0,start):.3f}","-i",str(path),
                      "-t",f"{dur:.3f}","-ac","1","-ar",str(SR),"-f","f32le","pipe:1"],
                     stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
    x=np.frombuffer(q.stdout,dtype=np.float32).copy()
    need=int(SR*dur)
    if len(x)<need:x=np.pad(x,(0,need-len(x)))
    return x

class TargetContentGate:
    def __init__(self,log=print):
        self.log=log
        self.extractor=None
        self.model=None
        self.label_id=None

    def _load(self):
        if self.model is not None:return
        self.log("目标内容 gate: 加载 AST")
        self.extractor=AutoFeatureExtractor.from_pretrained(MODEL_ID,local_files_only=True)
        self.model=AutoModelForAudioClassification.from_pretrained(MODEL_ID,local_files_only=True)
        self.model.eval()
        id2={int(k):v for k,v in self.model.config.id2label.items()} if isinstance(next(iter(self.model.config.id2label.keys())),str) else self.model.config.id2label
        l2={v:k for k,v in id2.items()}
        self.label_id=l2[TARGET_LABEL]

    def _score_many(self,path,starts):
        self._load()
        audios=[decode_window(path,float(st)) for st in starts]
        inp=self.extractor(audios,sampling_rate=SR,return_tensors="pt")
        with torch.inference_mode():
            pr=torch.sigmoid(self.model(**inp).logits)[:,self.label_id].cpu().numpy()
        return [float(x) for x in pr]

    @staticmethod
    def _starts(duration,n,phase=0.0):
        if duration<=WIN:return [0.0]
        lo=min(max(0.0,duration*.04),max(0.0,duration-WIN))
        hi=max(lo,min(duration-WIN,duration*.96-WIN))
        if n<=1:return [(lo+hi)/2]
        base=np.linspace(lo,hi,n)
        if phase and n>1:
            step=(hi-lo)/(n-1)
            base=np.clip(base+phase*step,0,max(0,duration-WIN))
        # de-dup rounded
        out=[];seen=set()
        for x in base:
            k=round(float(x),3)
            if k not in seen:seen.add(k);out.append(float(x))
        return out

    def evaluate(self,path:Path):
        path=Path(path)
        duration=probe_duration(path)
        name_hint=any(k.lower() in path.stem.lower() for k in TARGET_NAME_HINTS)
        rows=[]
        # 12 distributed windows in one AST batch.
        starts=self._starts(duration,INITIAL_WINDOWS)
        scores=self._score_many(path,starts)
        rows=[{"start":float(st),"score":float(sc)} for st,sc in zip(starts,scores)]
        if max(scores)>=STRONG_ACCEPT:
            return {"decision":"ACCEPT_TARGET_CONTENT","accepted":True,
                    "reason":"strong_chewing_like_audio","duration":duration,
                    "max_score":max(scores),
                    "mean_score":float(np.mean(scores)),
                    "name_hint":name_hint,"windows":rows}
        vals=[r["score"] for r in rows]
        mx=max(vals);mean=float(np.mean(vals))
        # A target-like filename is treated conservatively: do not reject solely
        # because the generic AudioSet label missed it.
        if name_hint:
            return {"decision":"ACCEPT_TARGET_NAME_HINT","accepted":True,
                    "reason":"target_name_hint_overrides_low_generic_score",
                    "duration":duration,"max_score":mx,"mean_score":mean,
                    "name_hint":True,"windows":rows}
        # Very low score has a large empirical margin vs known ear-lick/mouth ASMR.
        if mx<CONFIDENT_REJECT_MAX and mean<CONFIDENT_REJECT_MEAN:
            return {"decision":"REJECT_NO_TARGET_CONTENT","accepted":False,
                    "reason":"chewing_like_evidence_absent","duration":duration,
                    "max_score":mx,"mean_score":mean,"name_hint":False,"windows":rows}
        # Borderline: inspect an offset grid; if no strong hit, KEEP rather than
        # falsely rejecting sparse target content.
        extra=[st for st in self._starts(duration,EXTRA_WINDOWS,phase=.5)
               if not any(abs(st-r["start"])<1.0 for r in rows)]
        if extra:
            esc=self._score_many(path,extra)
            rows.extend({"start":float(st),"score":float(sc)} for st,sc in zip(extra,esc))
            if max(esc)>=STRONG_ACCEPT:
                return {"decision":"ACCEPT_TARGET_CONTENT","accepted":True,
                        "reason":"strong_chewing_like_audio_extra_scan",
                        "duration":duration,"max_score":max(r["score"] for r in rows),
                        "mean_score":float(np.mean([r["score"] for r in rows])),
                        "name_hint":False,"windows":rows}
        vals=[r["score"] for r in rows];mx=max(vals);mean=float(np.mean(vals))
        if mx<CONFIDENT_REJECT_MAX and mean<CONFIDENT_REJECT_MEAN:
            return {"decision":"REJECT_NO_TARGET_CONTENT","accepted":False,
                    "reason":"chewing_like_evidence_absent_after_extra_scan",
                    "duration":duration,"max_score":mx,"mean_score":mean,
                    "name_hint":False,"windows":rows}
        return {"decision":"ACCEPT_UNCERTAIN_TARGET","accepted":True,
                "reason":"borderline_keep_to_avoid_false_reject",
                "duration":duration,"max_score":mx,"mean_score":mean,
                "name_hint":False,"windows":rows}
