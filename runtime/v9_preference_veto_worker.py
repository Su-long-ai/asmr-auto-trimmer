from __future__ import annotations
import json, math, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import librosa
import numpy as np
from transformers.audio_utils import window_function, power_to_db
from transformers.feature_extraction_utils import BatchFeature

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from runtime_paths import audiosetfit_src
sys.path.insert(0,str(audiosetfit_src()))

import fresh_preference_ranker_final_v8_composite as v8
import fresh_preference_ranker_final_v9_conditional as v9
import stereo_semantic_gate_v4 as clap_gate

WINDOW_S=12.0
STRIDE_S=6.0
PHASE_S=3.0
CLAP_SUBWIN_S=2.0
CLAP_HOP_S=1.0
CLAP_BATCH=64
CLAP_ENCODE_BATCH=max(8,int(os.environ.get("ASMR_CLAP_ENCODE_BATCH","32")))
CLAP_DECODE_WORKERS=max(1,int(os.environ.get("ASMR_CLAP_DECODE_WORKERS","4")))
SCHEMA="user_preference_v9_incremental_veto_worker_v1"


def _probe_duration(path:Path)->float:
    q=subprocess.run(
        ["ffprobe","-v","error","-show_entries","format=duration",
         "-of","default=nw=1:nk=1",str(path)],
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,check=True,
        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),
    )
    return float(q.stdout.strip())


def _scan_starts(duration:float)->list[float]:
    last=float(duration)-WINDOW_S
    if last<PHASE_S-1e-6:
        return []
    out=[]
    st=PHASE_S
    while st<=last+1e-6:
        out.append(round(float(st),3)); st+=STRIDE_S
    return out


def _v7_candidates(path:Path, spans:list[tuple[float,float]]):
    if not spans:
        return []
    model=v8.load_v7()
    feats=np.stack([v8.interval_feature(path,a,b) for a,b in spans]).astype(np.float32)
    probs=model.predict_proba(feats)[:,1]
    return [
        {"span":[float(a),float(b)],"v7_p_keep":float(p),"v7_keep":bool(p>=v8.V7_THRESHOLD)}
        for (a,b),p in zip(spans,probs)
    ]


def _merge_decode_runs(starts:list[float], max_gap:float=1.01):
    if not starts:return []
    runs=[];cur=[starts[0]]
    for st in starts[1:]:
        if st-cur[-1]<=max_gap:
            cur.append(st)
        else:
            runs.append(cur);cur=[st]
    runs.append(cur)
    return runs


def _decode_clap_group(path:Path, ss:list[float]):
    a=float(ss[0]); b=float(ss[-1]+CLAP_SUBWIN_S)
    wave,_=librosa.load(
        str(path),sr=clap_gate.SR,mono=False,
        offset=a,duration=max(0.0,b-a)
    )
    if wave.ndim==1: wave=np.stack([wave,wave],axis=0)
    elif wave.shape[0]==1: wave=np.repeat(wave,2,axis=0)
    elif wave.shape[0]>2: wave=wave[:2]
    required_samples=int(round((b-a)*clap_gate.SR))
    if wave.shape[1]<required_samples:
        wave=np.pad(wave,((0,0),(0,required_samples-wave.shape[1])))
    need=int(round(CLAP_SUBWIN_S*clap_gate.SR))
    rows=[]
    for st in ss:
        i0=max(0,int(round((float(st)-a)*clap_gate.SR)))
        l=np.asarray(wave[0,i0:i0+need],np.float32)
        r=np.asarray(wave[1,i0:i0+need],np.float32)
        if len(l)<need:l=np.pad(l,(0,need-len(l)))
        if len(r)<need:r=np.pad(r,(0,need-len(r)))
        rows.append((
            round(float(st),3),l,r,
            clap_gate._rms(l),clap_gate._rms(r)
        ))
    return rows


def _periodic_clap_prepare(body, waveforms, fallback):
    """Exact fast prepare for V9's fixed 2 s CLAP windows.

    CLAP's current processor repeat-pads each 2 s window to 10 s before
    computing a centered STFT. Here 2 s == 200 hops exactly, so all interior
    STFT frames repeat every 200 frames. Compute one period plus the true
    reflected edge frames, then reconstruct the exact 1001-frame feature map.
    Falls back to the upstream processor whenever its geometry/config changes.
    """
    fe=body.processor.feature_extractor
    try:
        need=int(round(CLAP_SUBWIN_S*clap_gate.SR))
        frame=int(fe.fft_window_size)
        hop=int(fe.hop_length)
        maxlen=int(fe.nb_max_samples)
        if (
            str(fe.truncation)!="rand_trunc"
            or str(fe.padding)!="repeatpad"
            or int(fe.sampling_rate)!=int(clap_gate.SR)
            or need<=0 or hop<=0 or frame<=0
            or maxlen%need!=0
            or need%hop!=0
            or not waveforms
            or any(len(np.asarray(w))!=need for w in waveforms)
        ):
            return fallback(waveforms)

        cycle=need//hop
        left=frame//2
        # Centered STFT total frames for the even CLAP window geometry.
        total_frames=1+(maxlen//hop)
        first_interior=int(math.ceil(left/hop))
        last_interior=int(math.floor((maxlen-frame+left)/hop))
        base=cycle
        if (
            base<first_interior
            or base+cycle-1>last_interior
            or last_interior>=total_frames
        ):
            return fallback(waveforms)

        pre=np.arange(0,first_interior,dtype=np.int64)
        reps=base+np.arange(cycle,dtype=np.int64)
        post=np.arange(last_interior+1,total_frames,dtype=np.int64)
        unique_t=np.concatenate([pre,reps,post])

        lookup=np.empty(total_frames,dtype=np.int64)
        pre_n=len(pre)
        lookup[:first_interior]=np.arange(pre_n,dtype=np.int64)
        for t in range(first_interior,last_interior+1):
            lookup[t]=pre_n+(t%cycle)
        post_base=pre_n+cycle
        for j,t in enumerate(range(last_interior+1,total_frames)):
            lookup[t]=post_base+j

        win=window_function(frame,"hann").astype(np.float64)
        mel=np.asarray(fe.mel_filters_slaney)
        repeat=maxlen//need
        feats=[]
        for w in waveforms:
            x=np.asarray(w,dtype=np.float32).astype(np.float64)
            x=np.tile(x,repeat)
            if len(x)<maxlen:
                x=np.pad(x,(0,maxlen-len(x)),mode="constant")
            xp=np.pad(x,(left,left),mode="reflect")
            view=np.lib.stride_tricks.sliding_window_view(xp,frame)
            frames=view[unique_t*hop]
            # Match transformers.audio_utils.spectrogram exactly:
            # float64 input/window -> rfft -> complex64 storage -> abs^2.
            z=np.fft.rfft(frames*win[None,:],axis=-1).astype(np.complex64)
            power=np.abs(z,dtype=np.float64)**2.0
            fb=np.maximum(1e-10,power @ mel)
            fb=power_to_db(fb,1.0,1e-10,None).astype(np.float32)
            feats.append(fb[lookup][None,:,:])

        return BatchFeature({
            "input_features":feats,
            "is_longer":[[False] for _ in feats],
        }).convert_to_tensors("pt")
    except Exception:
        # Compatibility first: any unforeseen transformer/config drift goes
        # through the upstream implementation rather than changing decisions.
        return fallback(waveforms)


def _encode_clap_windows(model, waveforms, batch_size):
    body=model.model_body
    original_prepare=body.prepare

    def fast_prepare(waves):
        return _periodic_clap_prepare(body,waves,original_prepare)

    body.prepare=fast_prepare
    try:
        return model.encode(
            waveforms,
            batch_size=batch_size,
            show_progress_bar=False,
        )
    finally:
        body.prepare=original_prepare


def _score_required_clap_windows(path:Path, required_starts:list[float],
                                 device="cuda", return_feature20=False):
    """Score each unique 2 s stereo CLAP window exactly once.

    Preserve the historical 64-start decode grouping, decode independent
    groups concurrently, then batch the identical windows through CLAP.
    """
    required=sorted({round(float(x),3) for x in required_starts})
    if not required:
        return ({},{}) if return_feature20 else {}

    groups=[]
    for run in _merge_decode_runs(required):
        for base in range(0,len(run),CLAP_BATCH):
            groups.append(run[base:base+CLAP_BATCH])

    workers=max(1,min(CLAP_DECODE_WORKERS,len(groups)))
    if workers==1:
        parts=[_decode_clap_group(path,g) for g in groups]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            parts=list(ex.map(lambda g:_decode_clap_group(path,g),groups))

    rows=sorted(
        [x for part in parts for x in part],
        key=lambda x:x[0],
    )
    if not rows:
        return ({},{}) if return_feature20 else {}

    model,head=clap_gate.load(device)
    L=[x[1] for x in rows]
    R=[x[2] for x in rows]
    lr=[x[3] for x in rows]
    rr=[x[4] for x in rows]
    emb=np.asarray(
        _encode_clap_windows(
            model,L+R,batch_size=CLAP_ENCODE_BATCH
        ),
        np.float32,
    )
    n=len(rows)
    feat=clap_gate._features(
        emb[:n],emb[n:],head["text_embeddings"],lr,rr
    )
    scores=head["classifier"].predict_proba(feat)[:,1]
    out={st:float(score) for (st,*_),score in zip(rows,scores)}
    if not return_feature20:
        return out
    feature20={st:float(feat[i,20]) for i,(st,*_) in enumerate(rows)}
    return out,feature20

def _score_candidate_clap_means(path:Path, candidates:list[dict], device="cuda", keep_internal=False):
    cand=[x for x in candidates if x["v7_keep"]]
    required=[]
    per={}
    for i,x in enumerate(cand):
        a,b=x["span"]
        starts=[round(a+j*CLAP_HOP_S,3) for j in range(int(round((b-a-CLAP_SUBWIN_S)/CLAP_HOP_S))+1)]
        per[i]=starts;required.extend(starts)
    score_map,feature20_map=_score_required_clap_windows(
        path,required,device=device,return_feature20=True
    )
    for i,x in enumerate(cand):
        ss=per[i]
        vals=np.asarray([score_map[s] for s in ss],np.float64)
        if keep_internal:
            x["_internal_v11_breath_values"]=[
                float(feature20_map[s]) for s in ss
            ]
        x["clap_mean"]=float(vals.mean())
        x["clap_min"]=float(vals.min())
        x["clap_p10"]=float(np.quantile(vals,.1))
        x["v9_keep"]=bool(
            x["clap_mean"]>=v8.CLAP_THRESHOLD
            and (x["v7_p_keep"]>=v9.LOW_V7_CUTOFF or x["clap_mean"]>=v9.LOW_V7_CLAP_THRESHOLD)
        )
        x["incremental_veto"]=bool(not x["v9_keep"])
        x["decision"]=("DELETE_V9_INCREMENTAL_VETO" if x["incremental_veto"] else "KEEP")
    return candidates


def _merge_vetoes(rows:list[dict]):
    veto=[x for x in rows if x.get("v7_keep") and x.get("incremental_veto")]
    veto.sort(key=lambda x:x["span"][0])
    merged=[]
    for x in veto:
        a,b=x["span"]
        detail={
            "v7_p_keep":x["v7_p_keep"],"clap_mean":x["clap_mean"],
            "clap_min":x["clap_min"],"clap_p10":x["clap_p10"],
            "decision":x["decision"],
        }
        if not merged or a>merged[-1]["end"]+1e-6:
            merged.append({
                "start":float(a),"end":float(b),
                "type":"v9_incremental_preference_veto",
                "detail":{"windows":[detail],"support_count":1},
            })
        else:
            merged[-1]["end"]=max(float(b),float(merged[-1]["end"]))
            merged[-1]["detail"]["windows"].append(detail)
            merged[-1]["detail"]["support_count"]+=1
    return merged


def score_path(path:Path, explicit_spans=None, device="cuda", keep_internal=False):
    path=Path(path).resolve()
    dur=_probe_duration(path)
    if explicit_spans is None:
        starts=_scan_starts(dur)
        spans=[(st,st+WINDOW_S) for st in starts]
    else:
        spans=[(float(a),float(b)) for a,b in explicit_spans if float(b)>float(a)]
    rows=_v7_candidates(path,spans)
    rows=_score_candidate_clap_means(path,rows,device=device,keep_internal=keep_internal)
    return {
        "schema":SCHEMA,"source":str(path),"duration_s":dur,
        "window_s":WINDOW_S,"stride_s":STRIDE_S,"phase_s":PHASE_S,
        "authority":"INCREMENTAL_VETO_ONLY_WHEN_V7_KEEP",
        "rule":"V7>=0.5 AND (CLAP<0.35 OR (V7<0.95 AND CLAP<0.53))",
        "candidate_count":len(rows),
        "v7_keep_count":sum(bool(x.get("v7_keep")) for x in rows),
        "v9_keep_count":sum(bool(x.get("v9_keep")) for x in rows if x.get("v7_keep")),
        "veto_window_count":sum(bool(x.get("incremental_veto")) for x in rows),
        "cuts":_merge_vetoes(rows),
        "windows":rows,
    }


def main():
    req=Path(sys.argv[1])
    data=json.loads(req.read_text(encoding="utf-8"))
    paths=[Path(x).resolve() for x in data.get("paths",[])]
    explicit=data.get("spans_by_path") or {}
    out={}
    for path in paths:
        try:
            spans=explicit.get(str(path)) or explicit.get(str(path).lower())
            out[str(path)]=score_path(path,explicit_spans=spans,device=data.get("device","cuda"))
        except Exception as exc:
            out[str(path)]={"schema":SCHEMA,"source":str(path),"decision":"ERROR",
                            "error":f"{type(exc).__name__}: {exc}"}
    print("__V9_JSON__"+json.dumps(out,ensure_ascii=False))


if __name__=="__main__":
    main()
