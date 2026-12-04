from __future__ import annotations
import csv, importlib.util, json, os, subprocess, sys, types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import onnxruntime as ort

ROOT=Path(__file__).resolve().parent
SR=16000
SAMPLE_COUNT=24
CLIP_SECONDS=2.0
DENSE_STEP_SECONDS=2.0
X3C_RMS_DBFS_MIN=-30.0
X3C_TOP_PROB_MIN=0.5
YAMNET_SEVERE_MIN=0.10
X3C_BATCH_SAMPLES=2*int(CLIP_SECONDS*SR)  # 2 short windows / GPU batch
YAMNET_WORKERS=8
YAMNET_PARALLEL_MIN_WINDOWS=64
BOUNDARY_JOINT_MIN=6
BOUNDARY_JOINT_MAX=11
BOUNDARY_DENSE_MIN_RATIO=0.25
SALVAGE_MERGE_GAP=10.0
FRAGMENT_FLOOR_MERGE_GAP=16.0
CUT_PAD=0.5
MIN_KEEP_SEGMENT=8.0
AUTO_SALVAGE_MIN_KEEP_FRAC=0.45
AUTO_SALVAGE_MAX_SEGMENTS=8
AUTO_REJECT_MAX_KEEP_FRAC=0.40
AUTO_REJECT_MIN_SEGMENTS=11

SEVERE_NAMES={
    "Shout","Yell","Children shouting","Screaming",
    "Laughter","Baby laughter","Giggle","Snicker","Belly laugh",
    "Crying, sobbing","Baby cry, infant cry","Whimper",
}

def run_hidden(*args,**kwargs):
    if os.name=="nt":
        kwargs.setdefault("creationflags",getattr(subprocess,"CREATE_NO_WINDOW",0x08000000))
        if "startupinfo" not in kwargs:
            si=subprocess.STARTUPINFO(); si.dwFlags|=subprocess.STARTF_USESHOWWINDOW; si.wShowWindow=0
            kwargs["startupinfo"]=si
    return subprocess.run(*args,**kwargs)

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,str(path))
    mod=importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod

def decode_full(path:Path)->np.ndarray:
    q=run_hidden(
        ["ffmpeg","-hide_banner","-loglevel","error","-i",str(path),
         "-ac","1","-ar",str(SR),"-f","f32le","pipe:1"],
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True
    )
    return np.frombuffer(q.stdout,dtype="<f4").copy().astype(np.float32,copy=False)

def load_labels(path:Path):
    rows=list(csv.DictReader(path.open("r",encoding="utf-8")))
    labels=[None]*len(rows)
    for r in rows: labels[int(r["index"])]=r["display_name"]
    return labels

def _merge_bad(rows,duration,gap_s):
    bad=sorted((float(r["start"]),float(r["end"])) for r in rows if r.get("joint_bad"))
    if not bad:
        return []
    out=[]; s,e=bad[0]
    for a,b in bad[1:]:
        if a<=e+gap_s:
            e=max(e,b)
        else:
            out.append([max(0.0,s-CUT_PAD),min(duration,e+CUT_PAD)])
            s,e=a,b
    out.append([max(0.0,s-CUT_PAD),min(duration,e+CUT_PAD)])
    merged=[]
    for a,b in out:
        if merged and a<=merged[-1][1]:
            merged[-1][1]=max(merged[-1][1],b)
        else:
            merged.append([a,b])
    return merged

def _keep_from_cuts(cuts,duration):
    keep=[]; p=0.0
    for a,b in cuts:
        if a>p:
            keep.append([p,a])
        p=max(p,b)
    if p<duration:
        keep.append([p,duration])
    return [x for x in keep if x[1]-x[0]>=MIN_KEEP_SEGMENT]

def _cuts_from_keep(keep,duration):
    cuts=[]; p=0.0
    for a,b in keep:
        if a>p:
            cuts.append([p,a])
        p=max(p,b)
    if p<duration:
        cuts.append([p,duration])
    return cuts

def _boundary_plan(rows,duration):
    n=len(rows); bad=sum(bool(r.get("joint_bad")) for r in rows)
    ratio=bad/n if n else 0.0
    if ratio<BOUNDARY_DENSE_MIN_RATIO:
        return {
            "action":"KEEP_BELOW_DENSE_BOUNDARY",
            "joint_bad_count":bad,"joint_bad_ratio":ratio,
        }

    salvage_cuts=_merge_bad(rows,duration,SALVAGE_MERGE_GAP)
    salvage_keep=_keep_from_cuts(salvage_cuts,duration)
    salvage_keep_s=sum(b-a for a,b in salvage_keep)
    salvage_frac=salvage_keep_s/duration if duration>0 else 0.0

    floor_cuts=_merge_bad(rows,duration,FRAGMENT_FLOOR_MERGE_GAP)
    floor_keep=_keep_from_cuts(floor_cuts,duration)
    floor_keep_s=sum(b-a for a,b in floor_keep)
    floor_frac=floor_keep_s/duration if duration>0 else 0.0

    if (len(floor_keep)>=AUTO_REJECT_MIN_SEGMENTS
            and floor_frac<=AUTO_REJECT_MAX_KEEP_FRAC):
        action="REJECT_FRAGMENTED"
    elif (len(salvage_keep)<=AUTO_SALVAGE_MAX_SEGMENTS
            and salvage_frac>=AUTO_SALVAGE_MIN_KEEP_FRAC):
        action="SALVAGE"
    else:
        action="KEEP_REVIEW_BOUNDARY"

    return {
        "action":action,
        "joint_bad_count":bad,
        "joint_bad_ratio":ratio,
        "salvage_merge_gap_s":SALVAGE_MERGE_GAP,
        "salvage_keep_segments":salvage_keep,
        "salvage_cuts":_cuts_from_keep(salvage_keep,duration),
        "salvage_keep_seconds":salvage_keep_s,
        "salvage_keep_fraction":salvage_frac,
        "fragment_floor_merge_gap_s":FRAGMENT_FLOOR_MERGE_GAP,
        "fragment_floor_keep_segments":floor_keep,
        "fragment_floor_keep_seconds":floor_keep_s,
        "fragment_floor_keep_fraction":floor_frac,
        "thresholds":{
            "dense_ratio_min":BOUNDARY_DENSE_MIN_RATIO,
            "min_keep_segment_s":MIN_KEEP_SEGMENT,
            "auto_salvage_min_keep_fraction":AUTO_SALVAGE_MIN_KEEP_FRAC,
            "auto_salvage_max_segments":AUTO_SALVAGE_MAX_SEGMENTS,
            "auto_reject_max_keep_fraction":AUTO_REJECT_MAX_KEEP_FRAC,
            "auto_reject_min_segments":AUTO_REJECT_MIN_SEGMENTS,
        },
    }

def _select_voiceclap_backend(requested,commercial):
    requested=str(requested or "auto").strip().lower()
    if requested not in {"auto","audio_only","full"}:
        raise ValueError(
            "ASMR_DUAL_VOICECLAP_BACKEND must be auto, audio_only or full"
        )
    audio_error=""
    if requested in {"auto","audio_only"}:
        try:
            vc=load_module(
                "dual_gate_voiceclap_audio_only",
                ROOT/"voiceclap_audio_only.py",
            )
            return vc.VoiceCLAPAudioOnly,"audio_only_exact_weights",audio_error
        except Exception as exc:
            if requested=="audio_only":
                raise
            audio_error=f"{type(exc).__name__}: {exc}"
    vc=load_module("dual_gate_bs_vcsmall",commercial/"bs_vcsmall.py")
    return vc.VoiceCLAPSmall,"full_transformers_dual_tower",audio_error


class DualVocalGate:
    def __init__(self):
        ext=ROOT/"external"/"vocalburst_x3"
        commercial=ext/"commercial"; production=ext/"production"
        requested=os.environ.get(
            "ASMR_DUAL_VOICECLAP_BACKEND","auto"
        ).strip().lower()
        voiceclap_cls,self.voiceclap_backend,self.voiceclap_fallback_reason=(
            _select_voiceclap_backend(requested,commercial)
        )
        adapter=types.ModuleType("bs_vclap"); adapter.VoiceCLAP=voiceclap_cls
        sys.modules["bs_vclap"]=adapter
        sys.path.insert(0,str(production))
        bs=load_module("dual_gate_bs_score",production/"bs_score.py")
        self.x3=bs.ProductionBurstScorer(
            device="cuda",ckpt_dir=str(commercial),want_locator=False,
            encoder_path="laion/voiceclap-commercial",
        )
        self.labels=load_labels(ROOT/"external"/"yamnet"/"yamnet_class_map.csv")
        self.severe_idx=[i for i,n in enumerate(self.labels) if n in SEVERE_NAMES]
        self.yam=ort.InferenceSession(
            str(ROOT/"external"/"yamnet"/"yamnet.onnx"),
            providers=["CPUExecutionProvider"],
        )

    def _clips(self,x,starts,duration):
        need=int(round(CLIP_SECONDS*SR))
        clips=[]; meta=[]
        for st in starts:
            a=max(0,int(round(float(st)*SR)))
            seg=x[a:a+need]
            if len(seg)<need: seg=np.pad(seg,(0,need-len(seg)))
            elif len(seg)>need: seg=seg[:need]
            seg=np.ascontiguousarray(seg,dtype=np.float32)
            rms=float(np.sqrt(np.mean(seg*seg)+1e-12))
            clips.append(seg)
            meta.append({
                "start":float(st),
                "end":float(min(duration,float(st)+CLIP_SECONDS)),
                "rms_dbfs":float(20*np.log10(max(rms,1e-9))),
            })
        return meta,clips

    def _sample24_from_audio(self,x,duration):
        starts=np.linspace(
            0.0,max(0.0,float(duration)-CLIP_SECONDS),SAMPLE_COUNT
        )
        return self._clips(x,starts,float(duration))

    def _dense_from_audio(self,x,duration):
        starts=np.arange(
            0.0,max(0.0,float(duration)-1e-9),
            DENSE_STEP_SECONDS,dtype=float,
        )
        return self._clips(x,starts,float(duration))

    def _sample24(self,path):
        # Compatibility wrapper for direct callers.  evaluate_many() keeps the
        # decoded waveform so boundary densification does not decode it again.
        x=decode_full(path); dur=len(x)/SR
        meta,clips=self._sample24_from_audio(x,dur)
        return dur,meta,clips

    def _dense(self,path):
        x=decode_full(path); dur=len(x)/SR
        meta,clips=self._dense_from_audio(x,dur)
        return dur,meta,clips

    def _yamnet(self,clip):
        outs=self.yam.run(None,{
            self.yam.get_inputs()[0].name:np.ascontiguousarray(clip,dtype=np.float32)
        })
        scores=next(x for x in outs
                    if isinstance(x,np.ndarray) and x.ndim==2
                    and x.shape[-1]==len(self.labels))
        severe=float(scores[:,self.severe_idx].max()) if self.severe_idx else 0.0
        top=int(np.argmax(scores.mean(axis=0)))
        return severe,self.labels[top],float(scores[:,top].mean())

    def _score_batch(self,meta,clips):
        """Exact joint score with cheap YAMNet/RMS prefilter before VoiceCLAP.

        The destructive signal is an intersection:
          RMS >= threshold AND YAMNet severe >= threshold AND x3c risky.
        Therefore x3c is mathematically unnecessary on windows that fail either
        cheap prerequisite.  Skipping them preserves joint_bad exactly while
        avoiding VoiceCLAP's expensive 30 s zero-padded encode.
        """
        # ONNX Runtime sessions are safe for concurrent run() calls.  Dense
        # boundary scans contain hundreds of independent 2 s windows, where
        # an 8-worker pool cuts local YAMNet wall time substantially with
        # bit-identical outputs.  Keep small sample24 calls serial to avoid
        # paying thread-pool overhead on the common path.
        if len(clips)>=YAMNET_PARALLEL_MIN_WINDOWS:
            with ThreadPoolExecutor(max_workers=YAMNET_WORKERS) as pool:
                yam=list(pool.map(self._yamnet,clips))
        else:
            yam=[self._yamnet(clip) for clip in clips]
        eligible=[
            i for i,(m,(sev,_,_)) in enumerate(zip(meta,yam))
            if m["rms_dbfs"]>=X3C_RMS_DBFS_MIN and sev>=YAMNET_SEVERE_MIN
        ]
        named=(self.x3.classify(
            [clips[i] for i in eligible],topk=3,
            batch_samples=X3C_BATCH_SAMPLES
        ) if eligible else [])
        x3_by={i:r for i,r in zip(eligible,named)}

        rows=[]
        for i,(m,(sev,top,topscore)) in enumerate(zip(meta,yam)):
            xr=x3_by.get(i)
            if xr is None:
                rows.append({
                    **m,
                    "x3c_scored":False,
                    "x3c_label":"","x3c_family":"",
                    "x3c_prob":0.0,"x3c_risky":False,
                    "yamnet_severe":sev,"yamnet_top":top,
                    "yamnet_top_score":topscore,
                    "joint_bad":False,
                })
                continue
            x3bad=bool(
                xr.get("family") in {"scream","laugh"}
                and float(xr["prob"])>=X3C_TOP_PROB_MIN
            )
            rows.append({
                **m,
                "x3c_scored":True,
                "x3c_label":xr["label"],"x3c_family":xr.get("family"),
                "x3c_prob":float(xr["prob"]),"x3c_risky":x3bad,
                "yamnet_severe":sev,"yamnet_top":top,
                "yamnet_top_score":topscore,
                "joint_bad":x3bad,
            })
        return rows

    def _summary(self,duration,rows):
        xcount=sum(bool(r["x3c_risky"]) for r in rows)
        jcount=sum(bool(r["joint_bad"]) for r in rows)
        xscored=sum(bool(r.get("x3c_scored",True)) for r in rows)
        sev=np.asarray([r["yamnet_severe"] for r in rows],dtype=float)
        return {
            "duration":duration,
            "sample_count":len(rows),
            "clip_seconds":CLIP_SECONDS,
            "x3c_scored_count":xscored,
            "x3c_prefilter_skipped_count":len(rows)-xscored,
            "x3c_prefilter_reduction":(
                1.0-xscored/len(rows) if rows else 0.0
            ),
            "x3c_risky_count":xcount,
            "x3c_risky_ratio":xcount/len(rows) if rows else 0.0,
            "joint_bad_count":jcount,
            "joint_bad_ratio":jcount/len(rows) if rows else 0.0,
            "yamnet_severe_median":float(np.median(sev)) if len(sev) else 0.0,
            "yamnet_severe_max":float(sev.max()) if len(sev) else 0.0,
            "voiceclap_backend":getattr(
                self,"voiceclap_backend","unknown_test"
            ),
            "voiceclap_fallback_reason":getattr(
                self,"voiceclap_fallback_reason",""
            ),
            "thresholds":{
                "x3c_rms_dbfs_min":X3C_RMS_DBFS_MIN,
                "x3c_top_prob_min":X3C_TOP_PROB_MIN,
                "x3c_families":["scream","laugh"],
                "yamnet_severe_min":YAMNET_SEVERE_MIN,
            },
            "samples":rows,
        }

    def evaluate_many(self,paths):
        paths=[Path(p).resolve() for p in paths]
        sample_data=[]; all_meta=[]; all_clips=[]; owners=[]
        for pi,p in enumerate(paths):
            # Decode each final product once.  Boundary tracks reuse this exact
            # waveform for the 2 s dense pass instead of paying a second
            # ffmpeg decode of the same immutable file.
            x=decode_full(p); dur=len(x)/SR
            meta,clips=self._sample24_from_audio(x,dur)
            sample_data.append((dur,meta,clips,x))
            for si,(m,c) in enumerate(zip(meta,clips)):
                owners.append((pi,si)); all_meta.append(m); all_clips.append(c)

        all_rows=self._score_batch(all_meta,all_clips)
        rows_by=[[] for _ in paths]
        for (pi,_),row in zip(owners,all_rows):
            rows_by[pi].append(row)

        out={}
        boundary=[]
        for pi,p in enumerate(paths):
            dur=sample_data[pi][0]
            item=self._summary(dur,rows_by[pi])
            item["engine"]="laion_x3c_yamnet_prefilter_batch2_sample24_boundary_v7"
            out[str(p)]=item
            if BOUNDARY_JOINT_MIN<=item["joint_bad_count"]<=BOUNDARY_JOINT_MAX:
                boundary.append((pi,p))

        # Boundary tracks are densified without reloading either model.
        if boundary:
            dense_meta=[]; dense_clips=[]; dense_owners=[]; dense_durs={}
            for pi,p in boundary:
                dur=sample_data[pi][0]
                x=sample_data[pi][3]
                meta,clips=self._dense_from_audio(x,dur)
                dense_durs[pi]=dur
                for si,(m,c) in enumerate(zip(meta,clips)):
                    dense_owners.append((pi,si)); dense_meta.append(m); dense_clips.append(c)
            dense_rows=self._score_batch(dense_meta,dense_clips)
            dense_by={pi:[] for pi,_ in boundary}
            for (pi,_),row in zip(dense_owners,dense_rows):
                dense_by[pi].append(row)
            for pi,p in boundary:
                rows=dense_by[pi]; dur=dense_durs[pi]
                dense=self._summary(dur,rows)
                dense["engine"]="laion_x3c_yamnet_prefilter_batch2_dense2s_boundary_v7"
                dense["step_seconds"]=DENSE_STEP_SECONDS
                dense["plan"]=_boundary_plan(rows,dur)
                out[str(p)]["boundary_dense"]=dense

        return out

def main():
    if len(sys.argv)!=2:
        raise SystemExit("usage: dual_vocal_gate_worker.py <request.json>")
    req=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    paths=req.get("paths",[])
    try:
        out=DualVocalGate().evaluate_many(paths)
    except Exception as exc:
        out={str(Path(p).resolve()):{
            "engine":"laion_x3c_yamnet_prefilter_batch2_sample24_boundary_v7",
            "decision":"ERROR",
            "error":f"{type(exc).__name__}: {exc}",
        } for p in paths}
    sys.stdout.write(json.dumps(out,ensure_ascii=False))

if __name__=="__main__":
    main()
