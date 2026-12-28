from __future__ import annotations
import json, os, subprocess, tempfile, time, unicodedata, wave
from dataclasses import replace
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

# faster-whisper/CTranslate2 can use the CUDA runtime DLLs already shipped
# with the existing PyTorch environment.  The GUI uses the system Python, so
# those DLLs are not on its PATH unless we add the directory explicitly.
from runtime_paths import model_root, torch_lib_dirs
_CUDA_DLL_DIRS=torch_lib_dirs()
_DLL_HANDLES=[]
for _d in _CUDA_DLL_DIRS:
    if _d.exists():
        os.environ["PATH"]=str(_d)+os.pathsep+os.environ.get("PATH","")
        if hasattr(os,"add_dll_directory"):
            try:
                _DLL_HANDLES.append(os.add_dll_directory(str(_d)))
            except OSError:
                pass

# Import CTranslate2/faster-whisper only after CUDA DLL directories are
# registered. This makes a clean repo-local CUDA venv self-contained on Windows.
from faster_whisper import WhisperModel, BatchedInferencePipeline

_HERE=Path(__file__).resolve().parent
_MODEL_ROOT=model_root()
_LOCAL_WHISPER={
    "base": _MODEL_ROOT/"faster_whisper_base",
    "small": _MODEL_ROOT/"faster_whisper_small",
}


def _whisper_ref(size:str)->str:
    env=os.environ.get(f"ASMR_WHISPER_{size.upper()}_DIR")
    if env and Path(env).is_dir():
        return str(Path(env).resolve())
    local=_LOCAL_WHISPER[size]
    required=("config.json","model.bin","tokenizer.json","vocabulary.txt")
    if local.is_dir() and all((local/x).is_file() for x in required):
        return str(local)
    return f"Systran/faster-whisper-{size}"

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

INTERMEDIATE_FLAC_COMPRESSION=max(
    0,min(12,int(os.environ.get("ASMR_INTERMEDIATE_FLAC_COMPRESSION","5")))
)

def _render_temp_and_codec(path:Path,tag:str):
    """Keep destructive audit renders lossless in the input container.

    Standard mode can use FLAC as its internal working container.  FLAC is
    lossless, so this changes storage/I/O only; decoded PCM stays identical.
    Legacy/aggressive WAV paths remain pcm_s24le.
    """
    path=Path(path)
    if path.suffix.lower()==".flac":
        return (
            path.with_name(path.stem+f".{tag}.tmp.flac"),
            ["-c:a","flac","-compression_level",
             str(INTERMEDIATE_FLAC_COMPRESSION)],
        )
    return (
        path.with_name(path.stem+f".{tag}.tmp.wav"),
        ["-c:a","pcm_s24le"],
    )

SR=16000
WORD_GAP=1.0
PHRASE_GAP=6.0
JOIN_VERIFY_CONTEXT_S=float(os.environ.get("ASMR_JOIN_VERIFY_CONTEXT_S","8.0"))
JOIN_VERIFY_MAX_WINDOW_S=float(os.environ.get("ASMR_JOIN_VERIFY_MAX_WINDOW_S","32.0"))
LONG_SPAN=3.0  # aggressive / legacy threshold
# Standard mode now removes only dense speech. Short isolated speech can stay.
STD_DENSE_CONTIG_SPAN=6.0
STD_SMALL_SEMANTIC_RESCUE_MIN_LOGPROB=-0.80
STD_SMALL_SEMANTIC_RESCUE_MAX_NO_SPEECH=0.25
STD_SMALL_SEMANTIC_RESCUE_MIN_COVERAGE=4.0
STD_SMALL_SEMANTIC_RESCUE_MIN_BLOCK_SPAN=6.0
STD_REJECTED_BASE_FAINT_MIN_SPAN=12.0
STD_REJECTED_BASE_FAINT_PEAK_DBFS=-14.5
STD_REJECTED_BASE_FAINT_RMS_DBFS=-33.0
STD_REJECTED_BASE_FAINT_MAX_CREST_DB=20.0
STD_BASE_VAD_FALLBACK_MIN_SPAN=8.0
STD_BASE_VAD_FALLBACK_MIN_SPEECH=4.5
STD_BASE_VAD_FALLBACK_MIN_RATIO=0.45
STD_FAST_EXTRA_FULLTRACK_TRIGGER_RATIO=0.20
STD_FAST_EXTRA_FULLTRACK_TRIGGER_CANDIDATES=5
STD_FAST_EXTRA_FULLTRACK_MAX_EXTRA_PASSES=3
STD_FAST_EXTRA_FULLTRACK_MAX_EXTRA_PASSES_HARD=6
# Near-total independently verified dense speech is not exported as tiny fragments.
STD_NEAR_ALL_DENSE_SPEECH_REJECT_RATIO=0.90
INTERMITTENT_SPAN=10.0
INTERMITTENT_SPEECH=6.0
# One-shot residual safety net for the fast standard path.  This is a second
# Base discovery view (VAD-filtered) only; Small keeps all deletion authority.
SECONDARY_VAD_WORD_GAP=0.85
SECONDARY_VAD_CLUSTER_GAP=3.0
SECONDARY_VAD_MIN_SPAN=8.5
SECONDARY_VAD_MIN_SPEECH=5.0
SECONDARY_VAD_MIN_GROUPS=3
SECONDARY_VAD_MIN_WORDS=10
SECONDARY_VAD_MIN_MEAN_PROB=0.70
# Independent CPU-int8 residual discovery.  The user's final-FLAC blind review
# confirmed 11/11 of these non-repetitive lexical clusters as speech to remove.
# This path only proposes candidates; GPU Small still owns deletion authority.
SECONDARY_CPU_MIN_WORD_PROB=0.30
SECONDARY_CPU_MIN_GROUP_MEAN_PROB=0.30
SECONDARY_CPU_MIN_GROUP_MAX_PROB=0.40
SECONDARY_CPU_MIN_TEXT_CHARS=2
SECONDARY_CPU_THREADS=6
# Residual-boundary refinement may use the Small context already decoded around
# a CPU proposal, but it must stay local and protect vocal-only ASMR edges.
SECONDARY_SHORT_CONTEXT_LINK_GAP=0.85
SECONDARY_SHORT_VOCAL_EDGE_CAP=0.55
SECONDARY_SHORT_NATURAL_PRE_CAP=0.10
SECONDARY_SHORT_NATURAL_POST_CAP=0.75
SECONDARY_RESIDUAL_MAX_PASSES=6
# Long tracks used to repeat whole-track ASR + full WAV renders after each edit.
# For >=20 min products, collect both authoritative discovery views on the same
# pre-edit timeline, render all confirmed cuts once, then verify only new joins.
LONG_TRACK_FAST_MIN_S=float(os.environ.get("ASMR_LONG_TRACK_FAST_MIN_S","1200"))
LONG_TRACK_FAST_ENABLED=os.environ.get("ASMR_LONG_TRACK_FAST","1").strip().lower() not in ("0","false","off","no")
LONG_TRACK_PARALLEL_DISCOVERY=os.environ.get("ASMR_LONG_TRACK_PARALLEL_DISCOVERY","1").strip().lower() not in ("0","false","off","no")
LONG_TRACK_RESIDUAL_BACKEND=os.environ.get(
    "ASMR_LONG_TRACK_RESIDUAL_BACKEND","cpu_int8"
).strip().lower()
VERIFY_BATCH_SIZE=max(1,int(os.environ.get("ASMR_VERIFY_BATCH_SIZE","8")))
VERIFY_BATCH_ENABLED=os.environ.get(
    "ASMR_VERIFY_BATCH","1"
).strip().lower() not in ("0","false","off","no")
MIN_WORDS=3
MIN_PROB=0.45
# A short, high-confidence Small-model phrase can be a real continuation of a
# verified >=3 s speech phrase.  Keep the bridge narrow so a meaningful
# 3-4 s licking island still survives as its own keep region.
SATELLITE_MIN_SPAN=1.20
SATELLITE_MIN_WORDS=3
SATELLITE_MIN_PROB=0.70
SATELLITE_MAX_GAP=3.00
SEARCH=1.25
# Standard post-audit boundary search is deliberately local.  A wider search
# was able to find acoustically smooth joins several seconds inside adjacent
# licking, which made otherwise-correct speech decisions over-cut target audio.
WIN=.34
STEP=.04
XFADE=.65

# Aggressive mode: remove nearly all confidently recognized language while
# preserving non-language vocalizations/mouth sounds via text/confidence gates.
AGGR_WORD_GAP=.70
AGGR_MERGE_GAP=1.50
AGGR_MIN_WORD_PROB=.42
AGGR_MIN_MEAN_PROB=.50
AGGR_MAX_NO_SPEECH=.68
AGGR_MIN_SEG_LOGPROB=-1.05
AGGR_MIN_SPAN=.25
AGGR_MIN_ISLAND=3.0

PUNCT=set("、。！？!?…・,. ")
VOCAL=set("んンあぁアァうぅウゥえぇエェおぉオォはぁハァふぅフゥっッー〜~")

def run(cmd):
    return run_hidden(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)

def probe(path:Path):
    d=json.loads(run(["ffprobe","-v","error","-select_streams","a:0","-show_entries",
                      "stream=sample_rate,channels","-show_entries","format=duration",
                      "-of","json",str(path)]).stdout)
    st=d["streams"][0]
    return float(d["format"]["duration"]),int(st["sample_rate"]),int(st["channels"])

def decode16(path:Path):
    q=run(["ffmpeg","-v","error","-i",str(path),"-ac","1","-ar",str(SR),"-f","f32le","pipe:1"])
    return np.frombuffer(q.stdout,dtype=np.float32).copy()

def decode16_segment(path:Path,start_s:float,end_s:float):
    """Decode one bounded 16 kHz mono window without materializing the track."""
    start_s=max(0.0,float(start_s)); end_s=max(start_s,float(end_s))
    if end_s<=start_s:
        return np.empty(0,dtype=np.float32)
    q=run([
        "ffmpeg","-v","error","-ss",f"{start_s:.6f}",
        "-t",f"{end_s-start_s:.6f}","-i",str(path),
        "-ac","1","-ar",str(SR),"-f","f32le","pipe:1"
    ])
    return np.frombuffer(q.stdout,dtype=np.float32).copy()

def has_jp(s):
    return any(('\u3040'<=c<='\u30ff') or ('\u4e00'<=c<='\u9fff') for c in s)

def norm_text(s):
    return "".join(c for c in s if c not in PUNCT and not c.isspace())

def lexical_text(s):
    return "".join(c for c in s if unicodedata.category(c)[0] in ("L","N"))

def repetitive_or_vocal(s):
    z=norm_text(s)
    if len(z)<2:return True
    if all(c in VOCAL for c in z):return True
    if len(z)>=10 and len(set(z))/len(z)<.28:return True
    # repeated n-grams: catches mouth-sound hallucinations such as タッファン... repeated.
    for n in range(2,min(7,len(z)//2+1)):
        counts={}
        for i in range(len(z)-n+1):
            g=z[i:i+n]
            counts[g]=counts.get(g,0)+1
        if any(c>=3 and n*c>=max(6,int(len(z)*.35)) for c in counts.values()):
            return True
    return False

def _secondary_vad_dense_candidates_from_groups(groups):
    """Build narrow residual-speech proposals from VAD-filtered Base groups.

    This helper grants discovery only.  Every returned proposal must still pass
    the existing Small-model verifier before it can delete audio.
    """
    valid=[
        dict(g) for g in (groups or [])
        if not g.get("reject_text",False)
        and float(g.get("mean_p",0.0))>=MIN_PROB
        and float(g.get("end",0.0))>float(g.get("start",0.0))
    ]
    valid.sort(key=lambda g:float(g["start"]))
    blocks=[];cur=[]
    for g in valid:
        if not cur or float(g["start"])-float(cur[-1]["end"])<=SECONDARY_VAD_CLUSTER_GAP:
            cur.append(g)
        else:
            blocks.append(cur);cur=[g]
    if cur:blocks.append(cur)

    out=[]
    for blk in blocks:
        if len(blk)<SECONDARY_VAD_MIN_GROUPS:
            continue
        a=float(blk[0]["start"]); b=float(blk[-1]["end"]); span=b-a
        speech=sum(max(0.0,float(g["end"])-float(g["start"])) for g in blk)
        n=sum(int(g.get("n",0)) for g in blk)
        weighted=sum(float(g.get("mean_p",0.0))*int(g.get("n",0)) for g in blk)
        mean_p=(weighted/n) if n else 0.0
        text="".join(str(g.get("text","")) for g in blk)
        if (span<SECONDARY_VAD_MIN_SPAN
                or speech<SECONDARY_VAD_MIN_SPEECH
                or n<SECONDARY_VAD_MIN_WORDS
                or mean_p<SECONDARY_VAD_MIN_MEAN_PROB
                or repetitive_or_vocal(text)):
            continue
        out.append({
            "start":a,"end":b,
            "reasons":[{
                "start":a,"end":b,
                "reason":"secondary_vad_fulltrack_dense",
                "span":span,"speech":speech,"n":n,"mean_p":mean_p,
                "groups":blk,
            }],
        })
    return out


def _secondary_vad_lexical_candidates_from_groups(groups):
    """Build residual lexical clusters from an independent VAD-Base view.

    This deliberately mirrors the validated final-FLAC CPU scanner: keep
    non-repetitive lexical groups with modest word confidence, then cluster
    nearby phrases.  It is proposal-only; Small must independently confirm.
    """
    valid=[]
    for g0 in (groups or []):
        g=dict(g0)
        a=float(g.get("start",0.0)); b=float(g.get("end",0.0))
        text=str(g.get("text",""))
        mean_p=float(g.get("mean_p",0.0))
        max_p=float(g.get("max_p",mean_p))
        if (b<=a or g.get("reject_text",False)
                or len(lexical_text(text))<SECONDARY_CPU_MIN_TEXT_CHARS
                or mean_p<SECONDARY_CPU_MIN_GROUP_MEAN_PROB
                or max_p<SECONDARY_CPU_MIN_GROUP_MAX_PROB
                or repetitive_or_vocal(text)):
            continue
        valid.append(g)
    valid.sort(key=lambda g:float(g["start"]))

    blocks=[];cur=[]
    for g in valid:
        if not cur or float(g["start"])-float(cur[-1]["end"])<=SECONDARY_VAD_CLUSTER_GAP:
            cur.append(g)
        else:
            blocks.append(cur);cur=[g]
    if cur:blocks.append(cur)

    out=[]
    for blk in blocks:
        a=float(blk[0]["start"]); b=float(blk[-1]["end"])
        speech=sum(max(0.0,float(g["end"])-float(g["start"])) for g in blk)
        n=sum(int(g.get("n",0)) for g in blk)
        weighted=sum(float(g.get("mean_p",0.0))*max(1,int(g.get("n",0))) for g in blk)
        weight=sum(max(1,int(g.get("n",0))) for g in blk)
        mean_p=weighted/max(1,weight)
        max_p=max(float(g.get("max_p",g.get("mean_p",0.0))) for g in blk)
        out.append({
            "start":a,"end":b,
            "reasons":[{
                "start":a,"end":b,
                "reason":"secondary_cpu_vad_lexical",
                "span":b-a,"speech":speech,"n":n,
                "mean_p":mean_p,"max_p":max_p,"groups":blk,
            }],
        })
    return out


def _semantic_dense_segment_rescue(segmeta):
    """Second-chance Small evidence for segmentation-sensitive real speech.

    Repeated mouth/vocal hallucinations remain rejected.  The rescue requires
    high-confidence Small segments with meaningful Japanese text, >=4 s total
    coverage across >=6 s, plus either two distinct phrases or one substantial
    phrase.  It therefore catches speech-dominant 2-phrase blocks without
    turning a pure repeated vocalization into speech.
    """
    good=[]
    for sg in (segmeta or []):
        text=str(sg.get("text",""))
        z=norm_text(text)
        if (float(sg.get("avg_logprob",-99.0))>=STD_SMALL_SEMANTIC_RESCUE_MIN_LOGPROB
                and float(sg.get("no_speech_prob",1.0))<=STD_SMALL_SEMANTIC_RESCUE_MAX_NO_SPEECH
                and has_jp(text) and not repetitive_or_vocal(text)
                and len(z)>=4):
            good.append({
                "start":float(sg.get("start",0.0)),
                "end":float(sg.get("end",0.0)),
                "text":text,
                "norm":z,
            })
    if not good:
        return {"passed":False,"segments":[],"coverage":0.0,"span":0.0,
                "distinct":0,"max_text_len":0}
    good.sort(key=lambda x:x["start"])
    coverage=sum(max(0.0,g["end"]-g["start"]) for g in good)
    span=max(0.0,good[-1]["end"]-good[0]["start"])
    distinct=len(set(g["norm"] for g in good))
    max_text_len=max(len(g["norm"]) for g in good)
    passed=bool(
        coverage>=STD_SMALL_SEMANTIC_RESCUE_MIN_COVERAGE
        and span>=STD_SMALL_SEMANTIC_RESCUE_MIN_BLOCK_SPAN
        and (distinct>=2 or max_text_len>=8)
    )
    return {"passed":passed,"segments":good,"coverage":coverage,"span":span,
            "distinct":distinct,"max_text_len":max_text_len}


def _candidate_level_dbfs(audio,start_s,end_s):
    a=max(0,int(float(start_s)*SR))
    b=min(len(audio),int(float(end_s)*SR))
    x=audio[a:b]
    if len(x)==0:
        return {"peak_dbfs":-120.0,"rms_dbfs":-120.0}
    peak=float(np.max(np.abs(x)))
    rms=float(np.sqrt(np.mean(np.square(x,dtype=np.float64))))
    peak_db=20.0*np.log10(max(peak,1e-6))
    rms_db=20.0*np.log10(max(rms,1e-6))
    return {"peak_dbfs":float(peak_db),"rms_dbfs":float(rms_db)}


def _faint_rejected_base_rescue(span_s,level,segmeta):
    """Treat extremely faint long rejected Base spans as low-volume content.

    This is not a speech override: deletion authority is the standard
    low-volume policy.  It is intentionally restricted to a long Base proposal
    that already reached Small, has some Small evidence, and never peaks above
    the faint ceiling.
    """
    peak=float((level or {}).get("peak_dbfs",0.0))
    rms=float((level or {}).get("rms_dbfs",0.0))
    crest=peak-rms
    return bool(
        float(span_s)>=STD_REJECTED_BASE_FAINT_MIN_SPAN
        and bool(segmeta)
        and peak<=STD_REJECTED_BASE_FAINT_PEAK_DBFS
        and rms<=STD_REJECTED_BASE_FAINT_RMS_DBFS
        and crest<=STD_REJECTED_BASE_FAINT_MAX_CREST_DB
    )


def _select_short_satellite_groups(base_candidate, groups, anchors):
    """Recover short verified speech tails/heads supported by the Base span.

    Small remains the confirming model.  This only admits a short group when
    it is high-confidence, close to an already accepted Small long group, and
    covered by one of the Base candidate's own speech reasons.  It therefore
    fixes split sentences without bridging a real multi-second licking island.
    """
    if not anchors:
        return []
    reasons=base_candidate.get("reasons",[]) or []
    out=[]
    for g in groups:
        if g.get("reject_text",False):
            continue
        if (float(g.get("span",0.0))<SATELLITE_MIN_SPAN
            or int(g.get("n",0))<SATELLITE_MIN_WORDS
            or float(g.get("mean_p",0.0))<SATELLITE_MIN_PROB):
            continue
        # Already-authoritative long groups do not need satellite handling.
        if any(abs(float(g["start"])-float(a["start"]))<1e-6
               and abs(float(g["end"])-float(a["end"]))<1e-6 for a in anchors):
            continue
        covered=False
        for r in reasons:
            if r.get("start") is None or r.get("end") is None:
                continue
            if (float(r["start"])<=float(g["start"])+0.25
                and float(r["end"])>=float(g["end"])-0.25):
                covered=True
                break
        if not covered:
            continue
        gap=min(
            max(0.0,
                float(g["start"])-float(a["end"]),
                float(a["start"])-float(g["end"]))
            for a in anchors
        )
        if gap<=SATELLITE_MAX_GAP:
            out.append(g)
    return out


def feature_builder(x):
    cache={}
    def f(t):
        k=round(float(t),4)
        if k in cache:return cache[k]
        h=int(WIN*SR/2);c=int(t*SR);a=max(0,c-h);b=min(len(x),c+h);y=x[a:b]
        if len(y)<64:return None
        rms=float(np.sqrt(np.mean(y*y)+1e-12))
        n=8192; yy=np.zeros(n,np.float32); yy[:len(y)]=y*np.hanning(len(y)).astype(np.float32)
        lg=np.log(np.abs(np.fft.rfft(yy))+1e-8)
        z=np.array([q.mean() for q in np.array_split(lg,96)],np.float32)
        z=(z-z.mean())/(z.std()+1e-6)
        cache[k]=(rms,z);return cache[k]
    return f

def natural_cut(audio,a,b):
    dur=len(audio)/SR;feat=feature_builder(audio)
    def cand(lo,hi,bound):
        rows=[]
        for t in np.arange(max(0,lo),min(dur,hi)+1e-9,STEP):
            fr=feat(float(t))
            if fr:
                rms,z=fr;rows.append((float(t),rms,z,abs(float(t)-bound)))
        if not rows:return []
        vals=np.array([r[1] for r in rows]);q=np.quantile(vals,.55)
        return [r for r in rows if r[1]<=q or r[3]<=.35]
    L=cand(a-SEARCH,a-.08,a);R=cand(b+.08,b+SEARCH,b)
    if not L or not R:return max(0,a-.15),min(dur,b+.15),{"fallback":True}
    er=[r[1] for r in L+R];mn=min(er);mx=max(er)
    def en(v):return (v-mn)/(mx-mn+1e-9)
    rf=np.stack([r[2] for r in R]);rn=np.linalg.norm(rf,axis=1)+1e-9
    re=np.array([en(r[1]) for r in R]);rp=np.array([r[3]/SEARCH for r in R])
    best=None
    for l in L:
        spec=1-(rf@l[2])/((np.linalg.norm(l[2])+1e-9)*rn)
        sc=1.25*(en(l[1])+re)+2.6*spec+.30*((l[3]/SEARCH)+rp)/2
        j=int(np.argmin(sc));cur=(float(sc[j]),l,R[j],float(spec[j]))
        if best is None or cur[0]<best[0]:best=cur
    _,l,r,sd=best
    return l[0],r[0],{"fallback":False,"spectral_distance":sd}

def should_run_extra_standard_fulltrack(speech_removed, source_duration, candidate_count=0):
    try:
        ratio=(
            float(speech_removed)/float(source_duration)
            if float(source_duration)>0 else 0.0
        )
        return (
            int(candidate_count)>=STD_FAST_EXTRA_FULLTRACK_TRIGGER_CANDIDATES or
            ratio>=STD_FAST_EXTRA_FULLTRACK_TRIGGER_RATIO
        )
    except Exception:
        return False


def should_reject_near_all_dense_speech(removed_seconds, source_duration):
    try:
        total=float(source_duration)
        if total<=0:
            return False
        return float(removed_seconds)/total >= STD_NEAR_ALL_DENSE_SPEECH_REJECT_RATIO
    except Exception:
        return False


def standard_extra_fulltrack_pass_budget(candidate_count=0, trigger_ratio=0.0):
    """Adaptive safety budget for speech-heavy standard files.

    Normal files keep the historical 3-extra-pass cap. Very speech-heavy files
    get up to 6 passes, based only on already-verified first-pass evidence.
    This changes scheduling only; every destructive edit still requires the
    same Base->Small verification.
    """
    try:
        c=max(0,int(candidate_count))
        r=max(0.0,float(trigger_ratio))
        by_candidates=int(np.ceil(c/10.0))+1 if c>0 else 0
        by_ratio=int(np.ceil(r/0.10)) if r>0 else 0
        return int(min(
            STD_FAST_EXTRA_FULLTRACK_MAX_EXTRA_PASSES_HARD,
            max(STD_FAST_EXTRA_FULLTRACK_MAX_EXTRA_PASSES,
                by_candidates,by_ratio)
        ))
    except Exception:
        return STD_FAST_EXTRA_FULLTRACK_MAX_EXTRA_PASSES


class PostAuditor:
    def __init__(self,log=print):
        self.log=log
        self.asr_backend="cpu_int8"
        try:
            self.model=WhisperModel(
                _whisper_ref("base"),device="cuda",compute_type="float16",
                local_files_only=True
            )
            self.asr_backend="cuda_float16"
            self.log("ASR: faster-whisper-base -> CUDA FP16")
        except Exception as e:
            self.log(f"ASR CUDA 不可用，回退 CPU int8: {e}")
            self.model=WhisperModel(
                _whisper_ref("base"),device="cpu",compute_type="int8",
                local_files_only=True,cpu_threads=8
            )
        self.verify_model=None
        self.verify_backend=None
        self.verify_batched=None
        self.residual_cpu_model=None
        self._fallback_vad=None
        self._decoded_audio_cache_key=None
        self._decoded_audio_cache=None

    def _decode16_cached(self,path:Path):
        """Decode a track once per file version and reuse the 16 kHz mono float audio.

        The standard pipeline used to decode the same file independently for
        Small verification, SED clip extraction, natural-boundary search and
        join checks.  Cache invalidation is tied to size+mtime so an edit that
        replaces the WAV automatically forces one fresh decode.
        """
        path=Path(path)
        st=path.stat()
        key=(str(path.resolve()).lower(),int(st.st_size),int(st.st_mtime_ns))
        if key!=self._decoded_audio_cache_key or self._decoded_audio_cache is None:
            self._decoded_audio_cache=decode16(path)
            self._decoded_audio_cache_key=key
        return self._decoded_audio_cache

    def _get_verify_model(self):
        if self.verify_model is None:
            if self.asr_backend=="cuda_float16":
                try:
                    self.log("ASR 二次确认: 加载 faster-whisper-small -> CUDA FP16")
                    self.verify_model=WhisperModel(
                        _whisper_ref("small"),device="cuda",compute_type="float16",
                        local_files_only=True
                    )
                    self.verify_backend="cuda_float16"
                except Exception as e:
                    self.log(f"Small CUDA 不可用，回退 CPU int8: {e}")
            if self.verify_model is None:
                self.log("ASR 二次确认: 加载 faster-whisper-small -> CPU int8")
                self.verify_model=WhisperModel(
                    _whisper_ref("small"),device="cpu",compute_type="int8",
                    local_files_only=True,cpu_threads=8
                )
                self.verify_backend="cpu_int8"
        return self.verify_model

    def _get_verify_batched(self):
        if self.verify_batched is None:
            self.verify_batched=BatchedInferencePipeline(self._get_verify_model())
        return self.verify_batched

    def _get_residual_cpu_model(self):
        """Lazy independent CPU-int8 Base view used only for final residual discovery."""
        if self.asr_backend=="cpu_int8":
            return self.model
        if self.residual_cpu_model is None:
            self.log("ASR 残留发现: 加载 independent faster-whisper-base -> CPU int8")
            self.residual_cpu_model=WhisperModel(
                _whisper_ref("base"),device="cpu",compute_type="int8",
                local_files_only=True,cpu_threads=SECONDARY_CPU_THREADS
            )
        return self.residual_cpu_model

    def _base_vad_dense_fallback(self,path:Path,candidate,audio=None):
        span=max(0.0,float(candidate["end"])-float(candidate["start"]))
        if span<STD_BASE_VAD_FALLBACK_MIN_SPAN:
            return {"passed":False,"reason":"candidate_too_short","span":span}
        if audio is None:
            audio=self._decode16_cached(Path(path))
        a=max(0.0,float(candidate["start"]))
        b=min(len(audio)/SR,float(candidate["end"]))
        clip=audio[int(a*SR):int(b*SR)]
        if len(clip)<SR:
            return {"passed":False,"reason":"clip_too_short","span":b-a}
        if self._fallback_vad is None:
            from silero_vad import load_silero_vad
            self._fallback_vad=load_silero_vad(onnx=True)
        from silero_vad import get_speech_timestamps
        import torch
        segs=get_speech_timestamps(
            torch.from_numpy(clip.copy()),self._fallback_vad,
            threshold=0.50,sampling_rate=SR,
            min_speech_duration_ms=250,min_silence_duration_ms=150,
            speech_pad_ms=100,return_seconds=True
        )
        speech=sum(float(z["end"])-float(z["start"]) for z in segs)
        local_span=max(1e-6,b-a)
        ratio=speech/local_span
        passed=(speech>=STD_BASE_VAD_FALLBACK_MIN_SPEECH and
                ratio>=STD_BASE_VAD_FALLBACK_MIN_RATIO)
        return {
            "passed":bool(passed),"span":local_span,"speech":speech,
            "ratio":ratio,
            "segments":[{"start":a+float(z["start"]),"end":a+float(z["end"])}
                        for z in segs],
        }

    def _verify_candidates(self,path:Path,candidates,allow_short=False,audio_override=None):
        """Use the stronger Small model only on Base-model candidates.

        Normal standard candidates still require dense/long language.  The
        allow_short branch is reserved for the independent CPU-VAD residual
        proposer: short language may delete only when Base and Small agree,
        while repetitive/vocal-only text remains protected.
        """
        if not candidates:
            return [],[]
        audio=(np.asarray(audio_override,dtype=np.float32)
               if audio_override is not None else self._decode16_cached(Path(path)))
        model=self._get_verify_model()

        # Batch the common short-candidate case. Each clip is exactly the same
        # context window the legacy verifier would transcribe; only scheduling
        # changes. Longer candidates keep the historical core-by-core path.
        batched_segments={}
        if (VERIFY_BATCH_ENABLED and self.verify_backend=="cuda_float16"
                and len(candidates)>=2):
            records=[]
            context=1.5
            max_clip=29.5
            for ci0,c0 in enumerate(candidates):
                cs=max(0.0,float(c0["start"]))
                ce=min(len(audio)/SR,float(c0["end"]))
                # Legacy verifier uses one core for <=35 s. Batch only clips
                # that stay under faster-whisper's 30 s clip limit.
                a0=max(0.0,cs-context)
                b0=min(len(audio)/SR,ce+context)
                if ce-cs<=35.0 and b0-a0<=max_clip:
                    records.append((ci0,a0,b0))
            if len(records)>=2:
                bp=self._get_verify_batched()
                gen_b,_=bp.transcribe(
                    audio,language="ja",beam_size=1,vad_filter=False,
                    condition_on_previous_text=False,word_timestamps=True,
                    without_timestamps=False,temperature=0.0,
                    clip_timestamps=[
                        {"start":a0,"end":b0} for _,a0,b0 in records
                    ],
                    batch_size=VERIFY_BATCH_SIZE,
                )
                tmp={ci0:[] for ci0,_,_ in records}
                for sg in gen_b:
                    mid=(float(sg.start)+float(sg.end))/2.0
                    for ci0,a0,b0 in records:
                        if a0-1e-6<=mid<=b0+1e-6:
                            words=None
                            if sg.words is not None:
                                words=[
                                    replace(
                                        w,
                                        start=float(w.start)-a0,
                                        end=float(w.end)-a0,
                                    )
                                    for w in sg.words
                                ]
                            tmp[ci0].append(replace(
                                sg,
                                start=float(sg.start)-a0,
                                end=float(sg.end)-a0,
                                words=words,
                            ))
                for ci0,rows in tmp.items():
                    seen=set(); uniq=[]
                    for sg in rows:
                        key=(round(float(sg.start),2),round(float(sg.end),2),
                             sg.text.strip())
                        if key in seen:
                            continue
                        seen.add(key); uniq.append(sg)
                    batched_segments[ci0]=uniq

        accepted=[]; checks=[]
        for ci,c in enumerate(candidates):
            cand_start=max(0.0,float(c["start"]))
            cand_end=min(len(audio)/SR,float(c["end"]))
            # Very long Base timestamps are often hallucinated. Verify them in
            # bounded cores with small context, while preserving absolute time.
            core_len=25.0
            context=1.5
            cores=[]
            if cand_end-cand_start<=35.0:
                cores=[(cand_start,cand_end)]
            else:
                cs=cand_start
                while cs<cand_end-1e-6:
                    ce=min(cand_end,cs+core_len)
                    cores.append((cs,ce))
                    cs=ce
            words=[]
            segmeta=[]
            short_words=[]
            short_segments=[]
            for core_start,core_end in cores:
                a=max(0.0,core_start-context)
                b=min(len(audio)/SR,core_end+context)
                clip=audio[int(a*SR):int(b*SR)]
                if ci in batched_segments and len(cores)==1:
                    gen=iter(batched_segments[ci])
                    info=None
                else:
                    gen,info=model.transcribe(
                        clip,language="ja",beam_size=1,vad_filter=False,
                        condition_on_previous_text=False,word_timestamps=True,
                        temperature=0.0
                    )
                for sg in gen:
                    sg_lp=float(sg.avg_logprob)
                    sg_ns=float(sg.no_speech_prob)
                    abs_start=a+float(sg.start); abs_end=a+float(sg.end)
                    # Keep legacy segment metadata only if its midpoint belongs to
                    # this core. Residual-short boundary evidence below is allowed
                    # to use the already-decoded context outside the core.
                    mid=(abs_start+abs_end)/2
                    tx_seg=sg.text.strip()
                    if core_start<=mid<=core_end:
                        segmeta.append({"start":abs_start,"end":abs_end,
                                        "text":tx_seg,"avg_logprob":sg_lp,
                                        "no_speech_prob":sg_ns})
                    if allow_short:
                        text_ok=has_jp(tx_seg) and not repetitive_or_vocal(tx_seg)
                        aggr_seg_ok=(text_ok and sg_lp>AGGR_MIN_SEG_LOGPROB
                                     and sg_ns<AGGR_MAX_NO_SPEECH)
                        ov=max(0.0,min(core_end,abs_end)-max(core_start,abs_start))
                        if aggr_seg_ok:
                            # Small words anywhere in the local context may refine
                            # the sentence boundary. They still need to link back
                            # to the CPU proposal below before becoming destructive.
                            for w in (sg.words or []):
                                wt=w.word.strip(); p=float(w.probability or 0)
                                ws=a+float(w.start); we=a+float(w.end)
                                if (wt and has_jp(wt) and p>=AGGR_MIN_WORD_PROB):
                                    short_words.append({
                                        "start":ws,"end":we,"word":wt,"p":p,
                                    })
                            if ov>=.15 and len(norm_text(tx_seg))>=2 and sg_ns<.65:
                                z=norm_text(tx_seg)
                                lead=0
                                for ch in z:
                                    if ch in VOCAL: lead+=1
                                    else: break
                                trail=0
                                for ch in reversed(z):
                                    if ch in VOCAL: trail+=1
                                    else: break
                                ss=abs_start
                                ee=abs_end
                                if lead>=2:
                                    ss=max(ss,core_start-SECONDARY_SHORT_VOCAL_EDGE_CAP)
                                if trail>=2:
                                    ee=min(ee,core_end+SECONDARY_SHORT_VOCAL_EDGE_CAP)
                                if ee>ss:
                                    short_segments.append({
                                        "start":ss,"end":ee,"span":ee-ss,
                                        "text":tx_seg,"avg_logprob":sg_lp,
                                        "no_speech_prob":sg_ns,
                                        "leading_vocal_chars":lead,
                                        "trailing_vocal_chars":trail,
                                    })
                    if sg_lp<=-1.20 or sg_ns>=0.45:
                        continue
                    for w in (sg.words or []):
                        tx=w.word.strip()
                        ws=a+float(w.start); we=a+float(w.end); wm=(ws+we)/2
                        # Core ownership removes overlap duplicates.
                        if not (core_start<=wm<=core_end):
                            continue
                        if tx and has_jp(tx) and (w.probability or 0)>=.30:
                            words.append({"start":ws,"end":we,
                                          "word":tx,"p":float(w.probability or 0)})
            words.sort(key=lambda x:x["start"])
            groups=[];cur=[]
            for w in words:
                if not cur or w["start"]-cur[-1]["end"]<=WORD_GAP:
                    cur.append(w)
                else:
                    groups.append(cur);cur=[w]
            if cur:groups.append(cur)
            gi=[]
            for g in groups:
                text="".join(w["word"] for w in g)
                gi.append({"start":g[0]["start"],"end":g[-1]["end"],
                           "span":g[-1]["end"]-g[0]["start"],
                           "n":len(g),"mean_p":sum(w["p"] for w in g)/len(g),
                           "text":text,"reject_text":repetitive_or_vocal(text)})
            long_ok=[g for g in gi if g["span"]>=STD_DENSE_CONTIG_SPAN and g["n"]>=MIN_WORDS
                     and g["mean_p"]>=MIN_PROB and not g["reject_text"]]
            valid=[g for g in gi if not g["reject_text"] and g["mean_p"]>=MIN_PROB]
            blocks=[];cur=[]
            for g in valid:
                if not cur or g["start"]-cur[-1]["end"]<=PHRASE_GAP:
                    cur.append(g)
                else:
                    blocks.append(cur);cur=[g]
            if cur:blocks.append(cur)
            intermittent_ok=[]
            for blk in blocks:
                aa=blk[0]["start"];ee=blk[-1]["end"];span=ee-aa
                speech=sum(g["span"] for g in blk);n=sum(g["n"] for g in blk)
                text="".join(g["text"] for g in blk)
                if (len(blk)>=3 and span>=INTERMITTENT_SPAN and
                    speech>=INTERMITTENT_SPEECH and n>=8 and
                    not repetitive_or_vocal(text)):
                    intermittent_ok.append({"start":aa,"end":ee,"span":span,
                                            "speech":speech,"n":n,"text":text,
                                            "groups":blk})
            satellite_ok=_select_short_satellite_groups(c,gi,long_ok)

            residual_short_groups=[]
            if allow_short:
                # Build a second set of Small word groups from the full local
                # context, then keep only groups linked to the CPU proposal.
                short_words.sort(key=lambda x:x["start"])
                sgroups=[];scur=[]
                for w in short_words:
                    if not scur or w["start"]-scur[-1]["end"]<=AGGR_WORD_GAP:
                        scur.append(w)
                    else:
                        sgroups.append(scur);scur=[w]
                if scur:sgroups.append(scur)
                for g0 in sgroups:
                    text="".join(w["word"] for w in g0)
                    g={"start":g0[0]["start"],"end":g0[-1]["end"],
                       "span":g0[-1]["end"]-g0[0]["start"],
                       "n":len(g0),
                       "mean_p":sum(w["p"] for w in g0)/len(g0),
                       "text":text,"reject_text":repetitive_or_vocal(text)}
                    z=norm_text(text)
                    if g["end"]<cand_start:
                        link_gap=cand_start-g["end"]
                    elif g["start"]>cand_end:
                        link_gap=g["start"]-cand_end
                    else:
                        link_gap=0.0
                    strong_single=(
                        len(z)>=2 or int(g.get("n",0))>=2
                        or float(g.get("mean_p",0.0))>=.75
                    )
                    if (link_gap<=SECONDARY_SHORT_CONTEXT_LINK_GAP
                            and float(g.get("span",0.0))>=AGGR_MIN_SPAN
                            and float(g.get("mean_p",0.0))>=AGGR_MIN_MEAN_PROB
                            and strong_single and not g.get("reject_text",False)):
                        g["link_gap"]=link_gap
                        residual_short_groups.append(g)
                # A segment may extend the word boundary, but only if it overlaps
                # the CPU proposal. This is boundary evidence, not a new proposal.
                short_segments=[
                    s for s in short_segments
                    if max(0.0,min(cand_end,s["end"])-max(cand_start,s["start"]))>=.15
                ]
            residual_short_ok=bool(residual_short_groups or short_segments)
            ok=bool(long_ok or intermittent_ok or residual_short_ok)
            semantic_rescue=_semantic_dense_segment_rescue(segmeta) if not ok else {
                "passed":False,"segments":[],"coverage":0.0,"span":0.0,
                "distinct":0,"max_text_len":0
            }
            level=_candidate_level_dbfs(audio,cand_start,cand_end)
            faint_rescue=(
                _faint_rejected_base_rescue(cand_end-cand_start,level,segmeta)
                if not ok and not semantic_rescue.get("passed",False) else False
            )
            if semantic_rescue.get("passed",False) or faint_rescue:
                ok=True
            vad_dense=None
            if not ok and not gi and (cand_end-cand_start)>=STD_BASE_VAD_FALLBACK_MIN_SPAN:
                vad_dense=self._base_vad_dense_fallback(path,c,audio=audio)
                ok=bool(vad_dense.get("passed",False))
            check={"base_candidate":c,"accepted":ok,"segments":segmeta,
                   "word_groups":gi,"long_ok":long_ok,
                   "satellite_ok":satellite_ok,
                   "intermittent_ok":intermittent_ok,
                   "residual_short_enabled":bool(allow_short),
                   "residual_short_groups":residual_short_groups,
                   "residual_short_segments":short_segments,
                   "semantic_dense_rescue":semantic_rescue,
                   "faint_rejected_base_rescue":bool(faint_rescue),
                   "candidate_level_dbfs":level,
                   "vad_dense_fallback":vad_dense}
            checks.append(check)
            if ok:
                # Build deletion islands from verified speech groups instead of
                # spanning one cut across every pause in an intermittent block.
                # A >=2.5 s gap can be a real licking island (observed in the
                # a historical regression human review), so preserve it and let later speech
                # become its own candidate.  Short pauses remain inside a speech
                # island so the output does not become needlessly choppy.
                components=[]
                if semantic_rescue.get("passed",False):
                    components.append((cand_start,cand_end,
                                       float(semantic_rescue.get("coverage",0.0)),
                                       len(semantic_rescue.get("segments",[]) or [])))
                elif faint_rescue:
                    components.append((cand_start,cand_end,cand_end-cand_start,0))
                if vad_dense and vad_dense.get("passed",False):
                    components.append((cand_start,cand_end,
                                       float(vad_dense.get("speech",0.0)),0))
                if allow_short:
                    for g in residual_short_groups:
                        components.append((g["start"],g["end"],g["span"],g["n"]))
                    for sg in short_segments:
                        components.append((sg["start"],sg["end"],sg["span"],0))
                for g in long_ok+satellite_ok:
                    components.append((g["start"],g["end"],g["span"],g["n"]))
                for ib in intermittent_ok:
                    gs=ib.get("groups",[])
                    parts=[]; part=[]
                    for g in gs:
                        if part and g["start"]-part[-1]["end"]>=2.5:
                            parts.append(part); part=[]
                        part.append(g)
                    if part: parts.append(part)
                    for part in parts:
                        pa=part[0]["start"]; pb=part[-1]["end"]
                        pspan=pb-pa
                        pspeech=sum(x["span"] for x in part)
                        pn=sum(x["n"] for x in part)
                        if pspan>=LONG_SPAN and pspeech>=2.5 and pn>=MIN_WORDS:
                            components.append((pa,pb,pspeech,pn))
                components.sort()
                merged_components=[]
                for ca,cb,_,_ in components:
                    if not merged_components or ca>merged_components[-1][1]+.25:
                        merged_components.append([ca,cb])
                    else:
                        merged_components[-1][1]=max(merged_components[-1][1],cb)
                for va,vb in merged_components:
                    accepted.append({"start":va,"end":vb,
                                     "reasons":c.get("reasons",[]),
                                     "verification":check})
            else:
                self.log(f'ASR 二次确认排除短句/低置信候选: {c["start"]:.1f}-{c["end"]:.1f}s')
        # Merge verified overlaps.
        accepted.sort(key=lambda x:x["start"])
        merged=[]
        for c in accepted:
            if not merged or c["start"]>merged[-1]["end"]+.25:
                merged.append(c)
            else:
                merged[-1]["end"]=max(merged[-1]["end"],c["end"])
                merged[-1].setdefault("merged_verifications",[]).append(c["verification"])
        return merged,checks

    def analyze(self,path:Path,verify_candidates=True,audio_override=None):
        path=Path(path)
        # Do not pre-gate Whisper with Silero here. Quiet/close-mic ASMR speech can
        # be clearly linguistic to Whisper while Silero marks almost all of it as
        # non-speech. Candidate confidence + Small-model verification remain the
        # safety gates against mouth-sound hallucinations.
        transcribe_source=(np.asarray(audio_override,dtype=np.float32)
                           if audio_override is not None else str(path))
        gen,info=self.model.transcribe(transcribe_source,language="ja",beam_size=1,vad_filter=False,
            condition_on_previous_text=False,word_timestamps=True,temperature=0.0)
        words=[]
        coarse_segments=[]
        for sg in gen:
            sg_start=float(sg.start); sg_end=float(sg.end)
            sg_text=sg.text.strip()
            sg_lp=float(sg.avg_logprob); sg_ns=float(sg.no_speech_prob)
            coarse_segments.append({
                "start":sg_start,"end":sg_end,"span":sg_end-sg_start,
                "text":sg_text,"avg_logprob":sg_lp,"no_speech_prob":sg_ns
            })
            for w in (sg.words or []):
                tx=w.word.strip()
                if tx and has_jp(tx) and (w.probability or 0)>=.30:
                    words.append({"start":float(w.start),"end":float(w.end),
                                  "word":tx,"p":float(w.probability or 0)})
        words.sort(key=lambda x:x["start"])
        groups=[];cur=[]
        for w in words:
            if not cur or w["start"]-cur[-1]["end"]<=WORD_GAP:cur.append(w)
            else:groups.append(cur);cur=[w]
        if cur:groups.append(cur)
        gi=[]
        for g in groups:
            text="".join(w["word"] for w in g)
            gi.append({"start":g[0]["start"],"end":g[-1]["end"],
                       "span":g[-1]["end"]-g[0]["start"],
                       "word_duration":sum(max(0,w["end"]-w["start"]) for w in g),
                       "n":len(g),"mean_p":sum(w["p"] for w in g)/len(g),
                       "text":text,"reject_text":repetitive_or_vocal(text)})
        candidates=[]
        # Coarse-segment safety net: Base sometimes emits a trustworthy 8-12s
        # sentence whose word timestamps are split by pauses. Such a segment must
        # still reach the stronger Small-model verifier.
        coarse_good=[]
        for sg in coarse_segments:
            good=(sg["avg_logprob"]>-1.20 and sg["no_speech_prob"]<.45
                  and has_jp(sg["text"]) and not repetitive_or_vocal(sg["text"]))
            if good:
                coarse_good.append(sg)
            if good and sg["span"]>=STD_DENSE_CONTIG_SPAN:
                candidates.append({"start":sg["start"],"end":sg["end"],
                                   "reason":"coarse_segment_long",
                                   "segments":[sg]})
        # Whisper can split one continuous sentence into two 1-2.5 s segments.
        # Cluster adjacent trustworthy segments before applying the 3 s rule;
        # this catches real 42.5-46.0-style speech without a Small full-track pass.
        seg_blocks=[];cur=[]
        for sg in coarse_good:
            if not cur or sg["start"]-cur[-1]["end"]<=1.0:
                cur.append(sg)
            else:
                seg_blocks.append(cur);cur=[sg]
        if cur: seg_blocks.append(cur)
        for blk in seg_blocks:
            if len(blk)<2:
                continue
            aa=blk[0]["start"]; ee=blk[-1]["end"]; span=ee-aa
            text="".join(x["text"] for x in blk)
            if span>=STD_DENSE_CONTIG_SPAN and not repetitive_or_vocal(text):
                candidates.append({"start":aa,"end":ee,
                                   "reason":"coarse_segment_cluster",
                                   "segments":blk})
        for g in gi:
            if (g["span"]>=STD_DENSE_CONTIG_SPAN and g["n"]>=MIN_WORDS and
                g["mean_p"]>=MIN_PROB and not g["reject_text"]):
                candidates.append({"start":g["start"],"end":g["end"],
                                   "reason":"word_level_long","groups":[g]})
        # intermittent phrases: several shorter utterances repeatedly occurring within one stretch.
        blocks=[];cur=[]
        for g in gi:
            if g["reject_text"] or g["mean_p"]<MIN_PROB:continue
            if not cur or g["start"]-cur[-1]["end"]<=PHRASE_GAP:cur.append(g)
            else:blocks.append(cur);cur=[g]
        if cur:blocks.append(cur)
        for b in blocks:
            a=b[0]["start"];e=b[-1]["end"];span=e-a
            speech=sum(g["span"] for g in b);n=sum(g["n"] for g in b)
            text="".join(g["text"] for g in b)
            if (len(b)>=3 and span>=INTERMITTENT_SPAN and speech>=INTERMITTENT_SPEECH
                and n>=8 and not repetitive_or_vocal(text)):
                candidates.append({"start":a,"end":e,"reason":"word_level_intermittent","groups":b})
        # union candidates
        candidates.sort(key=lambda x:x["start"])
        merged=[]
        for c in candidates:
            if not merged or c["start"]>merged[-1]["end"]+.25:
                merged.append({"start":c["start"],"end":c["end"],"reasons":[c]})
            else:
                merged[-1]["end"]=max(merged[-1]["end"],c["end"]);merged[-1]["reasons"].append(c)
        if verify_candidates:
            verified,verification_checks=self._verify_candidates(
                path,merged,audio_override=audio_override
            )
        else:
            verified=[]; verification_checks=[]
        return {"words":words,"word_groups":gi,
                "coarse_segments":coarse_segments,
                "base_candidates":merged,
                "verification_checks":verification_checks,
                "candidates":verified,
                "verification_deferred":bool(not verify_candidates)}

    def analyze_secondary_vad_residual(self,path:Path,verify_candidates=True,
                                       discovery_backend="cpu_int8",
                                       audio_override=None):
        """VAD-filtered residual discovery with Small retaining deletion authority."""
        path=Path(path)
        backend=str(discovery_backend or "cpu_int8").strip().lower()
        if backend=="cuda_vad" and self.asr_backend=="cuda_float16":
            model=self.model
            backend_name="cuda_float16_vad"
        else:
            model=self._get_residual_cpu_model()
            backend_name="cpu_int8"
        transcribe_source=(np.asarray(audio_override,dtype=np.float32)
                           if audio_override is not None else str(path))
        gen,info=model.transcribe(
            transcribe_source,language="ja",beam_size=1,vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=300),
            condition_on_previous_text=False,word_timestamps=True,temperature=0.0
        )
        words=[]
        segments=[]
        for sg in gen:
            segments.append({
                "start":float(sg.start),"end":float(sg.end),
                "text":sg.text.strip(),
                "avg_logprob":float(sg.avg_logprob),
                "no_speech_prob":float(sg.no_speech_prob),
            })
            # Deliberately do not pre-filter on segment logprob/no_speech here.
            # The validated CPU scanner found genuine short language inside
            # segments that fail those coarse gates; word confidence + Small
            # verification are the safety layers.
            for w in (sg.words or []):
                tx=w.word.strip(); p=float(w.probability or 0)
                if lexical_text(tx) and p>=SECONDARY_CPU_MIN_WORD_PROB:
                    words.append({
                        "start":float(w.start),"end":float(w.end),
                        "word":tx,"p":p,
                    })
        words.sort(key=lambda x:x["start"])
        groups=[];cur=[]
        for w in words:
            if not cur or w["start"]-cur[-1]["end"]<=SECONDARY_VAD_WORD_GAP:
                cur.append(w)
            else:
                groups.append(cur);cur=[w]
        if cur:groups.append(cur)

        gi=[]
        for g in groups:
            text="".join(w["word"] for w in g).strip()
            probs=[w["p"] for w in g]
            gi.append({
                "start":g[0]["start"],"end":g[-1]["end"],
                "span":g[-1]["end"]-g[0]["start"],
                "n":len(g),"mean_p":sum(probs)/len(probs),
                "max_p":max(probs),
                "text":text,"reject_text":repetitive_or_vocal(text),
            })
        base=_secondary_vad_lexical_candidates_from_groups(gi)
        if verify_candidates:
            verified,checks=self._verify_candidates(
                path,base,allow_short=True,audio_override=audio_override
            )
        else:
            verified=[]; checks=[]
        return {
            "engine":(
                "base_cuda_vad_fulltrack_small_local_residual_v3"
                if backend_name=="cuda_float16_vad"
                else "base_cpu_int8_vad_fulltrack_small_local_residual_v2"
            ),
            "discovery_backend":backend_name,
            "segments":segments,"words":words,"word_groups":gi,
            "base_candidates":base,
            "verification_checks":checks,
            "candidates":verified,
            "verification_deferred":bool(not verify_candidates),
        }

    def audit_secondary_vad_residual(self,path:Path,apply=True):
        """Final one-shot residual safety net for standard mode.

        The independent CPU-int8 VAD view proposes residual lexical speech
        missed by the ordinary CUDA/no-VAD path, but Small still authorizes cuts.
        """
        path=Path(path)
        analysis=self.analyze_secondary_vad_residual(path)
        verified=list(analysis.get("candidates",[]) or [])
        if not verified:
            return {"applied":False,"removed_seconds":0.0,**analysis}
        if not apply:
            return {"applied":False,"removed_seconds":0.0,**analysis}

        duration,sr,ch=probe(path)
        audio=self._decode16_cached(path)
        cuts=[];decisions=[]
        for c in verified:
            ca=float(c["start"]); cb=float(c["end"])
            a,b,meta=natural_cut(audio,ca,cb)
            # Residual candidates already carry CPU+Small timing evidence.
            # Do not let the generic natural-boundary search drift a full 1.25 s
            # into neighboring ASMR. Human review found that this can eat valid
            # prefixes; keep only a small acoustic join allowance outside the
            # refined residual interval.
            raw_a,raw_b=a,b
            a=max(a,ca-SECONDARY_SHORT_NATURAL_PRE_CAP)
            b=min(b,cb+SECONDARY_SHORT_NATURAL_POST_CAP)
            meta=dict(meta)
            meta.update({
                "raw_natural_cut":[raw_a,raw_b],
                "residual_pre_cap_s":SECONDARY_SHORT_NATURAL_PRE_CAP,
                "residual_post_cap_s":SECONDARY_SHORT_NATURAL_POST_CAP,
                "boundary_capped":bool(a!=raw_a or b!=raw_b),
            })
            cuts.append([a,b])
            decisions.append({"candidate":c,"cut":[a,b],**meta})
        cuts.sort();merged=[]
        for a,b in cuts:
            if not merged or a>merged[-1][1]+2.0:
                merged.append([a,b])
            else:
                merged[-1][1]=max(merged[-1][1],b)

        keep=[];cur=0.0
        for a,b in merged:
            if a-cur>=.5:
                keep.append([cur,a])
            cur=max(cur,b)
        if duration-cur>=.5:
            keep.append([cur,duration])
        if not keep:
            return {
                "applied":True,"reject_all_dense_speech":True,
                "removed_seconds":duration,"cuts":[[0.0,duration]],
                "source_duration_before":duration,
                "decisions":decisions,**analysis,
            }

        filt=[]
        for i,(a,b) in enumerate(keep):
            filt.append(
                f"[0:a]atrim=start={a:.6f}:end={b:.6f},asetpts=PTS-STARTPTS[k{i}]"
            )
        if len(keep)==1:
            filt.append("[k0]anull[out]")
        else:
            prev="k0"
            for i in range(1,len(keep)):
                d=min(XFADE,(keep[i-1][1]-keep[i-1][0])/3,
                      (keep[i][1]-keep[i][0])/3)
                d=max(.08,d)
                lab=f"x{i}"
                filt.append(
                    f"[{prev}][k{i}]acrossfade=d={d:.6f}:c1=qsin:c2=qsin[{lab}]"
                )
                prev=lab
            filt.append(f"[{prev}]anull[out]")

        fp=path.with_suffix(".secondaryvad.filter.txt")
        fp.write_text(";\n".join(filt),encoding="utf-8")
        tmp,codec_args=_render_temp_and_codec(path,"secondaryvad")
        run_hidden([
            "ffmpeg","-y","-v","error","-i",str(path),
            "-filter_complex_script",str(fp),"-map","[out]",
            *codec_args,"-ar",str(sr),"-ac",str(ch),str(tmp)
        ],check=True)
        tmp.replace(path)
        removed=sum(b-a for a,b in merged)
        return {
            "applied":True,"removed_seconds":removed,"cuts":merged,
            "source_duration_before":duration,
            "decisions":decisions,**analysis,
        }

    def converge_secondary_vad_residual(
            self,path:Path,max_passes=SECONDARY_RESIDUAL_MAX_PASSES):
        """Repeat the independent residual pass until a no-edit pass.

        A residual cut changes the local timeline and can expose another short
        spoken phrase.  One pass was not sufficient on the a historical regression final FLACs
        (7 right-ear and 4 left-ear Small-confirmed candidates remained).
        Keep the same CPU-Base -> Small authority on every pass, stop
        immediately on a no-edit pass, and cap the loop for safety.
        """
        path=Path(path)
        initial_duration=float(probe(path)[0])
        passes=[]
        all_checks=[];all_candidates=[];all_base=[];all_decisions=[]
        speech_removed=0.0;join_removed=0.0
        last=None

        for pass_idx in range(1,int(max_passes)+1):
            sec=self.audit_secondary_vad_residual(path,apply=True)
            last=sec
            all_checks.extend(sec.get("verification_checks",[]) or [])
            all_candidates.extend(sec.get("candidates",[]) or [])
            all_base.extend(sec.get("base_candidates",[]) or [])
            all_decisions.extend(sec.get("decisions",[]) or [])
            rec={
                "pass":pass_idx,
                "phase":"secondary_cpu_residual_converge",
                "candidate_count":len(sec.get("candidates",[]) or []),
                "base_candidate_count":len(sec.get("base_candidates",[]) or []),
                "applied":bool(sec.get("applied",False)),
                "removed_seconds":float(sec.get("removed_seconds",0.0)),
                "cuts":sec.get("cuts",[]),
                "verification_checks":sec.get("verification_checks",[]),
                "decisions":sec.get("decisions",[]),
            }
            passes.append(rec)

            if sec.get("reject_all_dense_speech",False):
                return {
                    "engine":"base_cpu_int8_vad_fulltrack_small_local_residual_converge_v3",
                    "applied":True,"converged":True,
                    "reject_all_dense_speech":True,
                    "removed_seconds":initial_duration,
                    "speech_removed_seconds":initial_duration,
                    "join_removed_seconds":join_removed,
                    "source_duration_before":initial_duration,
                    "pass_count":pass_idx,"max_passes":int(max_passes),
                    "passes":passes,
                    "verification_checks":all_checks,
                    "candidates":all_candidates,
                    "base_candidates":all_base,
                    "decisions":all_decisions,
                    "last_pass":sec,
                }

            if not sec.get("applied",False):
                return {
                    "engine":"base_cpu_int8_vad_fulltrack_small_local_residual_converge_v3",
                    "applied":bool(speech_removed or join_removed),
                    "converged":True,
                    "reject_all_dense_speech":False,
                    "removed_seconds":speech_removed+join_removed,
                    "speech_removed_seconds":speech_removed,
                    "join_removed_seconds":join_removed,
                    "source_duration_before":initial_duration,
                    "pass_count":pass_idx,"max_passes":int(max_passes),
                    "passes":passes,
                    "verification_checks":all_checks,
                    "candidates":all_candidates,
                    "base_candidates":all_base,
                    "decisions":all_decisions,
                    "last_pass":sec,
                }

            speech_removed+=float(sec.get("removed_seconds",0.0))
            join=self.converge_joins(
                path,sec.get("cuts",[]),sec.get("source_duration_before"),
                max_rounds=3
            )
            rec["join_convergence"]=join
            join_removed+=float(join.get("removed_seconds",0.0))

        # Every destructive pass at the cap still found confirmed residual
        # speech.  A final verification-only pass decides whether the cap was
        # sufficient without making a fourth destructive edit.
        verify=self.audit_secondary_vad_residual(path,apply=False)
        all_checks.extend(verify.get("verification_checks",[]) or [])
        remaining=list(verify.get("candidates",[]) or [])
        all_base.extend(verify.get("base_candidates",[]) or [])
        passes.append({
            "pass":int(max_passes)+1,
            "phase":"secondary_cpu_residual_final_verification",
            "verification_only":True,
            "candidate_count":len(remaining),
            "base_candidate_count":len(verify.get("base_candidates",[]) or []),
            "candidates":remaining,
            "verification_checks":verify.get("verification_checks",[]),
        })
        return {
            "engine":"base_cpu_int8_vad_fulltrack_small_local_residual_converge_v3",
            "applied":bool(speech_removed or join_removed),
            "converged":not bool(remaining),
            "reject_all_dense_speech":False,
            "removed_seconds":speech_removed+join_removed,
            "speech_removed_seconds":speech_removed,
            "join_removed_seconds":join_removed,
            "source_duration_before":initial_duration,
            "pass_count":int(max_passes),
            "max_passes":int(max_passes),
            "passes":passes,
            "verification_checks":all_checks,
            "candidates":all_candidates,
            "base_candidates":all_base,
            "decisions":all_decisions,
            "remaining_candidates":remaining,
            "last_pass":verify,
        }

    def converge_joins_audio(self,audio,initial_cuts,source_duration_before=None,max_rounds=3):
        """Memory-only equivalent of converge_joins for the v0.7.5 virtual path.

        The same batched Small verifier keeps deletion authority.  Corrections
        update only the 16 kHz mono analysis proxy; the caller records each
        stage and renders high quality once at the end.
        """
        from virtual_timeline import apply_cuts_crossfade

        audio=np.asarray(audio,dtype=np.float32)
        if not initial_cuts:
            return {
                "converged":True,"removed_seconds":0.0,"rounds":[],
                "stages":[],"audio":audio,
            }

        def join_positions(duration_before,cuts):
            cuts=sorted([list(map(float,c)) for c in cuts])
            keep=[];cur=0.0
            for a,b in cuts:
                if a-cur>=.05:
                    keep.append([cur,a])
                cur=max(cur,b)
            if duration_before-cur>=.05:
                keep.append([cur,duration_before])
            joins=[];cum=0.0
            for i,(a,b) in enumerate(keep):
                L=b-a
                if i==0:
                    cum=L
                else:
                    joins.append(max(0.0,cum-XFADE/2))
                    cum=cum+L-XFADE
            return joins

        def verify(current,joins):
            model=self._get_verify_batched()
            joins=sorted(float(j) for j in joins)
            details_map={j:[] for j in joins}
            bad=[]
            duration=len(current)/SR
            windows=[]
            max_batch_window=min(float(JOIN_VERIFY_MAX_WINDOW_S),29.5)
            for j in joins:
                a=max(0.0,j-JOIN_VERIFY_CONTEXT_S)
                b=min(duration,j+JOIN_VERIFY_CONTEXT_S)
                if (windows and a<=windows[-1][1]
                        and max(windows[-1][1],b)-windows[-1][0]
                            <=max_batch_window):
                    windows[-1][1]=max(windows[-1][1],b)
                    windows[-1][2].append(j)
                else:
                    windows.append([a,b,[j]])
            if not windows:
                return [],[]
            clips=[{"start":float(a),"end":float(b)} for a,b,_ in windows]
            gen,_=model.transcribe(
                current,language="ja",beam_size=1,vad_filter=False,
                condition_on_previous_text=False,word_timestamps=True,
                without_timestamps=False,temperature=0.0,
                clip_timestamps=clips,batch_size=VERIFY_BATCH_SIZE,
            )
            by_window=[[] for _ in windows]
            for sg in gen:
                mid=(float(sg.start)+float(sg.end))/2.0
                wi=None
                for k,(a,b,_) in enumerate(windows):
                    if a-1e-6<=mid<=b+1e-6:
                        wi=k;break
                if wi is None:
                    continue
                lp=float(sg.avg_logprob);ns=float(sg.no_speech_prob)
                if lp<=-1.20 or ns>=.45:
                    continue
                for w in (sg.words or []):
                    tx=w.word.strip()
                    if tx and has_jp(tx) and (w.probability or 0)>=.30:
                        by_window[wi].append({
                            "start":float(w.start),"end":float(w.end),
                            "word":tx,"p":float(w.probability or 0),
                        })
            for wi,(a,b,wjoins) in enumerate(windows):
                words=sorted(by_window[wi],key=lambda x:x["start"])
                groups=[];cur=[]
                for w in words:
                    if not cur or w["start"]-cur[-1]["end"]<=WORD_GAP:
                        cur.append(w)
                    else:
                        groups.append(cur);cur=[w]
                if cur:
                    groups.append(cur)
                for g in groups:
                    text="".join(w["word"] for w in g)
                    rec={
                        "start":g[0]["start"],"end":g[-1]["end"],
                        "span":g[-1]["end"]-g[0]["start"],
                        "n":len(g),
                        "mean_p":sum(w["p"] for w in g)/len(g),
                        "text":text,"reject_text":repetitive_or_vocal(text),
                    }
                    if not (
                        rec["span"]>=STD_DENSE_CONTIG_SPAN
                        and rec["n"]>=MIN_WORDS
                        and rec["mean_p"]>=MIN_PROB
                        and not rec["reject_text"]
                    ):
                        continue
                    hits=[j for j in wjoins
                          if rec["start"]<=j+3.0 and rec["end"]>=j-3.0]
                    for j in hits:
                        details_map[j].append(rec)
                    if hits:
                        bad.append({
                            "start":rec["start"],"end":rec["end"],
                            "joins":hits,"join":hits[0],"group":rec,
                        })
            details=[{"join":j,"bad":details_map[j]} for j in joins]
            bad.sort(key=lambda x:x["start"])
            merged=[]
            for x in bad:
                if not merged or x["start"]>merged[-1]["end"]+.25:
                    merged.append({
                        "start":x["start"],"end":x["end"],"members":[x],
                    })
                else:
                    merged[-1]["end"]=max(merged[-1]["end"],x["end"])
                    merged[-1]["members"].append(x)
            return merged,details

        duration_now=len(audio)/SR
        if source_duration_before is None:
            removed=sum(float(b)-float(a) for a,b in initial_cuts)
            source_duration_before=duration_now+removed+XFADE*len(initial_cuts)
        joins=join_positions(float(source_duration_before),initial_cuts)
        rounds=[];stages=[];removed_total=0.0
        current=audio
        for ri in range(1,int(max_rounds)+1):
            bad,details=verify(current,joins)
            rec={"round":ri,"joins":joins,"checks":details,"bad":bad}
            rounds.append(rec)
            if not bad:
                return {
                    "converged":True,"removed_seconds":removed_total,
                    "rounds":rounds,"stages":stages,"audio":current,
                }
            duration_before=len(current)/SR
            cuts=[]
            for c in bad:
                a,b,_=natural_cut(current,c["start"],c["end"])
                cuts.append([a,b])
            cuts.sort();merged=[]
            for a,b in cuts:
                if not merged or a>merged[-1][1]+.2:
                    merged.append([a,b])
                else:
                    merged[-1][1]=max(merged[-1][1],b)
            new_audio,keep,merged=apply_cuts_crossfade(
                current,merged,SR,xfade=XFADE,min_keep=.5
            )
            rec["applied_cuts"]=merged
            rec["keep"]=keep
            removed_total+=sum(b-a for a,b in merged)
            stages.append({"cuts":merged,"keep":keep})
            current=new_audio
            joins=join_positions(duration_before,merged)

        bad,details=verify(current,joins)
        rounds.append({
            "round":int(max_rounds)+1,"joins":joins,"checks":details,
            "bad":bad,"verification_only":True,
        })
        return {
            "converged":not bool(bad),"removed_seconds":removed_total,
            "rounds":rounds,"stages":stages,"audio":current,
        }

    def converge_joins(self,path:Path,initial_cuts,source_duration_before=None,max_rounds=3):
        """Verify only newly-created edit joins after a full-track audit.

        A new >=3s spoken phrase can only be created by concatenating material
        across a cut, so repeated full-track ASR passes are unnecessary.
        """
        path=Path(path)
        if not initial_cuts:
            return {"converged":True,"removed_seconds":0.0,"rounds":[]}

        def join_positions(duration_before,cuts):
            cuts=sorted([list(map(float,c)) for c in cuts])
            keep=[];cur=0.0
            for a,b in cuts:
                if a-cur>=.05: keep.append([cur,a])
                cur=max(cur,b)
            if duration_before-cur>=.05: keep.append([cur,duration_before])
            joins=[];cum=0.0
            for i,(a,b) in enumerate(keep):
                L=b-a
                if i==0:
                    cum=L
                else:
                    joins.append(max(0.0,cum-XFADE/2))
                    cum=cum+L-XFADE
            return joins

        def verify(path,joins):
            model=self._get_verify_batched()
            joins=sorted(float(j) for j in joins)
            details_map={j:[] for j in joins}
            bad=[]

            windows=[]
            duration=float(probe(path)[0])
            max_batch_window=min(float(JOIN_VERIFY_MAX_WINDOW_S),29.5)
            for j in joins:
                a=max(0.0,j-JOIN_VERIFY_CONTEXT_S)
                b=min(duration,j+JOIN_VERIFY_CONTEXT_S)
                if (windows and a<=windows[-1][1]
                        and max(windows[-1][1],b)-windows[-1][0]
                            <=max_batch_window):
                    windows[-1][1]=max(windows[-1][1],b)
                    windows[-1][2].append(j)
                else:
                    windows.append([a,b,[j]])

            if not windows:
                return [],[]

            # Decode once, then verify all join windows in one batched Small call.
            # The previous implementation launched one transcribe per window,
            # which dominated long-track wall time when dozens of cuts existed.
            audio=self._decode16_cached(path)
            clips=[{"start":float(a),"end":float(b)} for a,b,_ in windows]
            gen,info=model.transcribe(
                audio,language="ja",beam_size=1,vad_filter=False,
                condition_on_previous_text=False,word_timestamps=True,
                without_timestamps=False,temperature=0.0,
                clip_timestamps=clips,batch_size=VERIFY_BATCH_SIZE,
            )
            by_window=[[] for _ in windows]
            for sg in gen:
                mid=(float(sg.start)+float(sg.end))/2.0
                wi=None
                for k,(a,b,_) in enumerate(windows):
                    if a-1e-6<=mid<=b+1e-6:
                        wi=k
                        break
                if wi is None:
                    continue
                lp=float(sg.avg_logprob); ns=float(sg.no_speech_prob)
                if lp<=-1.20 or ns>=.45:
                    continue
                for w in (sg.words or []):
                    tx=w.word.strip()
                    if tx and has_jp(tx) and (w.probability or 0)>=.30:
                        by_window[wi].append({
                            "start":float(w.start),"end":float(w.end),
                            "word":tx,"p":float(w.probability or 0),
                        })

            for wi,(a,b,wjoins) in enumerate(windows):
                words=sorted(by_window[wi],key=lambda x:x["start"])
                groups=[];cur=[]
                for w in words:
                    if not cur or w["start"]-cur[-1]["end"]<=WORD_GAP:
                        cur.append(w)
                    else:
                        groups.append(cur);cur=[w]
                if cur: groups.append(cur)
                for g in groups:
                    text="".join(w["word"] for w in g)
                    rec={"start":g[0]["start"],"end":g[-1]["end"],
                         "span":g[-1]["end"]-g[0]["start"],
                         "n":len(g),"mean_p":sum(w["p"] for w in g)/len(g),
                         "text":text,"reject_text":repetitive_or_vocal(text)}
                    if not (rec["span"]>=STD_DENSE_CONTIG_SPAN and rec["n"]>=MIN_WORDS
                            and rec["mean_p"]>=MIN_PROB and not rec["reject_text"]):
                        continue
                    hits=[j for j in wjoins
                          if rec["start"]<=j+3.0 and rec["end"]>=j-3.0]
                    for j in hits:
                        details_map[j].append(rec)
                    if hits:
                        bad.append({"start":rec["start"],"end":rec["end"],
                                    "joins":hits,"join":hits[0],"group":rec})
            details=[{"join":j,"bad":details_map[j]} for j in joins]
            bad.sort(key=lambda x:x["start"])
            merged=[]
            for x in bad:
                if not merged or x["start"]>merged[-1]["end"]+.25:
                    merged.append({"start":x["start"],"end":x["end"],"members":[x]})
                else:
                    merged[-1]["end"]=max(merged[-1]["end"],x["end"])
                    merged[-1]["members"].append(x)
            return merged,details

        def render_current(path,bad):
            duration,sr,ch=probe(path);audio=self._decode16_cached(path)
            cuts=[]
            for c in bad:
                a,b,meta=natural_cut(audio,c["start"],c["end"])
                cuts.append([a,b])
            cuts.sort();merged=[]
            for a,b in cuts:
                if not merged or a>merged[-1][1]+.2: merged.append([a,b])
                else: merged[-1][1]=max(merged[-1][1],b)
            keep=[];cur=0.0
            for a,b in merged:
                if a-cur>=.5:keep.append([cur,a])
                cur=max(cur,b)
            if duration-cur>=.5:keep.append([cur,duration])
            filt=[]
            for i,(a,b) in enumerate(keep):
                filt.append(f"[0:a]atrim=start={a:.6f}:end={b:.6f},asetpts=PTS-STARTPTS[k{i}]")
            if len(keep)==1:
                filt.append("[k0]anull[out]")
            else:
                prev="k0"
                for i in range(1,len(keep)):
                    d=min(XFADE,(keep[i-1][1]-keep[i-1][0])/3,(keep[i][1]-keep[i][0])/3);d=max(.08,d)
                    lab=f"x{i}";filt.append(f"[{prev}][k{i}]acrossfade=d={d:.6f}:c1=qsin:c2=qsin[{lab}]");prev=lab
                filt.append(f"[{prev}]anull[out]")
            fp=path.with_suffix(".joinaudit.filter.txt")
            fp.write_text(";\n".join(filt),encoding="utf-8")
            tmp,codec_args=_render_temp_and_codec(path,"joinaudit")
            run_hidden(["ffmpeg","-y","-v","error","-i",str(path),
                            "-filter_complex_script",str(fp),"-map","[out]",
                            *codec_args,"-ar",str(sr),"-ac",str(ch),str(tmp)],check=True)
            tmp.replace(path)
            return duration,merged,sum(b-a for a,b in merged)

        duration_now=probe(path)[0]
        if source_duration_before is None:
            # reconstruct previous duration for ordinary internal cuts
            removed=sum(float(b)-float(a) for a,b in initial_cuts)
            source_duration_before=duration_now+removed+XFADE*len(initial_cuts)
        joins=join_positions(float(source_duration_before),initial_cuts)
        rounds=[];removed_total=0.0
        for ri in range(1,max_rounds+1):
            bad,details=verify(path,joins)
            rec={"round":ri,"joins":joins,"checks":details,"bad":bad}
            rounds.append(rec)
            if not bad:
                return {"converged":True,"removed_seconds":removed_total,"rounds":rounds}
            duration_before,cuts,removed=render_current(path,bad)
            rec["applied_cuts"]=cuts
            removed_total+=removed
            joins=join_positions(duration_before,cuts)
        # one final check after the last allowed edit round
        bad,details=verify(path,joins)
        rounds.append({"round":max_rounds+1,"joins":joins,"checks":details,"bad":bad,"verification_only":True})
        return {"converged":not bool(bad),"removed_seconds":removed_total,"rounds":rounds}

    def analyze_small_direct(self,path:Path):
        """One-pass Small-model word-level analysis for aggressive 3s policy."""
        path=Path(path)
        model=self._get_verify_model()
        gen,info=model.transcribe(
            str(path),language="ja",beam_size=1,vad_filter=False,
            condition_on_previous_text=False,word_timestamps=True,temperature=0.0
        )
        words=[];segments=[];aggr_words=[];aggr_good_segments=[]
        for sg in gen:
            lp=float(sg.avg_logprob); ns=float(sg.no_speech_prob)
            tx_seg=sg.text.strip()
            rec={"start":float(sg.start),"end":float(sg.end),"text":tx_seg,
                 "avg_logprob":lp,"no_speech_prob":ns}
            segments.append(rec)

            # Reuse this exact Small pass for the later joint-residual audit.
            # This avoids a second full-track Small transcription after the
            # >=3 s standard pass is already clean.
            text_ok=has_jp(tx_seg) and not repetitive_or_vocal(tx_seg)
            aggr_seg_ok=(text_ok and lp>AGGR_MIN_SEG_LOGPROB and
                         ns<AGGR_MAX_NO_SPEECH and
                         (float(sg.end)-float(sg.start))>=AGGR_MIN_SPAN)
            if aggr_seg_ok:
                aggr_good_segments.append(rec)
                for w in (sg.words or []):
                    wt=w.word.strip(); p=float(w.probability or 0)
                    if wt and has_jp(wt) and p>=AGGR_MIN_WORD_PROB:
                        aggr_words.append({"start":float(w.start),"end":float(w.end),
                                           "word":wt,"p":p,
                                           "segment_start":float(sg.start),
                                           "segment_end":float(sg.end)})

            if lp<=-1.20 or ns>=0.45:
                continue
            for w in (sg.words or []):
                tx=w.word.strip()
                if tx and has_jp(tx) and (w.probability or 0)>=.30:
                    words.append({"start":float(w.start),"end":float(w.end),
                                  "word":tx,"p":float(w.probability or 0)})
        words.sort(key=lambda x:x["start"])
        groups=[];cur=[]
        for w in words:
            if not cur or w["start"]-cur[-1]["end"]<=WORD_GAP:
                cur.append(w)
            else:
                groups.append(cur);cur=[w]
        if cur:groups.append(cur)
        gi=[];candidates=[]
        for g in groups:
            text="".join(w["word"] for w in g)
            rec={"start":g[0]["start"],"end":g[-1]["end"],
                 "span":g[-1]["end"]-g[0]["start"],
                 "word_duration":sum(max(0.0,w["end"]-w["start"]) for w in g),
                 "n":len(g),"mean_p":sum(w["p"] for w in g)/len(g),
                 "text":text,"reject_text":repetitive_or_vocal(text)}
            gi.append(rec)
            if (rec["span"]>=LONG_SPAN and rec["n"]>=MIN_WORDS
                and rec["mean_p"]>=MIN_PROB and not rec["reject_text"]):
                candidates.append({"start":rec["start"],"end":rec["end"],
                                   "reason":"small_direct_continuous_3s",
                                   "group":rec})
        # Merge overlapping / near-identical candidates only; do not bridge a real pause.
        candidates.sort(key=lambda x:x["start"])
        merged=[]
        for c in candidates:
            if not merged or c["start"]>merged[-1]["end"]+.20:
                merged.append({"start":c["start"],"end":c["end"],"reasons":[c]})
            else:
                merged[-1]["end"]=max(merged[-1]["end"],c["end"])
                merged[-1]["reasons"].append(c)
        # Build aggressive/short residual proposals from the same
        # Small transcript. These are not auto-delete decisions; the joint layer
        # still requires Base and/or ASMR-SED confirmation.
        aggr_words.sort(key=lambda x:x["start"])
        agroups=[];cur=[]
        for w in aggr_words:
            if not cur or w["start"]-cur[-1]["end"]<=AGGR_WORD_GAP:
                cur.append(w)
            else:
                agroups.append(cur);cur=[w]
        if cur: agroups.append(cur)
        agi=[];acandidates=[]
        for g in agroups:
            text="".join(w["word"] for w in g); z=norm_text(text)
            rec={"start":g[0]["start"],"end":g[-1]["end"],
                 "span":g[-1]["end"]-g[0]["start"],"n":len(g),
                 "mean_p":sum(w["p"] for w in g)/len(g),
                 "text":text,"reject_text":repetitive_or_vocal(text)}
            agi.append(rec)
            strong_single=(len(z)>=2 or rec["n"]>=2 or rec["mean_p"]>=.75)
            if (rec["span"]>=AGGR_MIN_SPAN and rec["mean_p"]>=AGGR_MIN_MEAN_PROB
                and strong_single and not rec["reject_text"]):
                acandidates.append({"start":rec["start"],"end":rec["end"],
                                    "reason":"aggressive_word_speech","group":rec})
        for sg in aggr_good_segments:
            z=norm_text(sg["text"]); span=sg["end"]-sg["start"]
            if (len(z)>=2 and span>=.45 and sg["avg_logprob"]>-.80
                and sg["no_speech_prob"]<.65):
                acandidates.append({"start":sg["start"],"end":sg["end"],
                                    "reason":"aggressive_segment_speech",
                                    "segment":sg})
        acandidates.sort(key=lambda x:x["start"])
        amerge=[]
        for c in acandidates:
            if not amerge or c["start"]>amerge[-1]["end"]+AGGR_MERGE_GAP:
                amerge.append({"start":c["start"],"end":c["end"],"reasons":[c]})
            else:
                amerge[-1]["end"]=max(amerge[-1]["end"],c["end"])
                amerge[-1]["reasons"].append(c)
        residual={"segments":segments,"good_segments":aggr_good_segments,
                  "words":aggr_words,"word_groups":agi,"candidates":amerge}
        return {"segments":segments,"words":words,"word_groups":gi,
                "candidates":merged,"residual_analysis":residual}

    def _base_candidate_evidence(self,path:Path,candidate,audio=None):
        """Independent Base-model check for one Small-model speech candidate."""
        path=Path(path)
        if audio is None:
            audio=self._decode16_cached(path)
        dur=len(audio)/SR
        core_a=max(0.0,float(candidate["start"])); core_b=min(dur,float(candidate["end"]))
        a=max(0.0,core_a-1.5); b=min(dur,core_b+1.5)
        clip=audio[int(a*SR):int(b*SR)]
        gen,info=self.model.transcribe(
            clip,language="ja",beam_size=1,vad_filter=False,
            condition_on_previous_text=False,word_timestamps=True,temperature=0.0
        )
        rows=[]; overlap_total=0.0; meaningful_chars=0
        for sg in gen:
            sa=a+float(sg.start); sb=a+float(sg.end)
            ov=max(0.0,min(core_b,sb)-max(core_a,sa))
            tx=sg.text.strip(); lp=float(sg.avg_logprob); ns=float(sg.no_speech_prob)
            text_ok=has_jp(tx) and not repetitive_or_vocal(tx)
            ok=(ov>=.35 and text_ok and lp>-1.15 and ns<.55)
            rec={"start":sa,"end":sb,"text":tx,"avg_logprob":lp,
                 "no_speech_prob":ns,"overlap":ov,"accepted":ok}
            rows.append(rec)
            if ok:
                overlap_total+=ov
                meaningful_chars+=len(norm_text(tx))
        accepted=[r for r in rows if r["accepted"]]
        strong=(overlap_total>=2.0 and meaningful_chars>=4) or len(accepted)>=2
        return {"strong":bool(strong),"overlap_total":overlap_total,
                "meaningful_chars":meaningful_chars,"segments":rows}

    @staticmethod
    def _candidate_key(c):
        return (round(float(c["start"]),3),round(float(c["end"]),3))

    def _sed_candidate_evidence_batch(self,path:Path,candidates):
        """Run one ASMR-SED worker over all candidate-local clips.

        The track is decoded only once. Candidate WAVs are written directly from
        the cached 16 kHz mono buffer, avoiding one ffmpeg process per candidate.
        """
        if not candidates:
            return []
        from asmr_sed_gate_bridge import evaluate_support_batch
        path=Path(path)
        audio=self._decode16_cached(path)
        duration=len(audio)/SR
        rows=[]
        with tempfile.TemporaryDirectory(prefix="asmr_joint_sed_") as td:
            td=Path(td); clips=[]; metas=[]
            for i,c in enumerate(candidates):
                ca=max(0.0,float(c["start"])); cb=min(duration,float(c["end"]))
                # Keep enough context for the 10 s SED window but avoid letting
                # distant licking dominate a short speech candidate.
                mid=(ca+cb)/2; span=max(10.0,min(18.0,(cb-ca)+3.0))
                a=max(0.0,mid-span/2); b=min(duration,a+span)
                a=max(0.0,b-span)
                clip=td/f"cand_{i:03d}.wav"
                pcm=np.clip(
                    audio[int(a*SR):int(b*SR)]*32767.0,-32768,32767
                ).astype("<i2",copy=False)
                with wave.open(str(clip),"wb") as wf:
                    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
                    wf.writeframes(pcm.tobytes())
                clips.append(clip); metas.append((a,b))
            result=evaluate_support_batch(clips,log=lambda *x:None)
            for i,clip in enumerate(clips):
                r=result.get(str(clip.resolve()),{})
                wins=r.get("windows",[]) if isinstance(r,dict) else []
                mouth=[float(x.get("mouth_fraction_ge_0_5",0.0)) for x in wins]
                speech=[float(x.get("speech_fraction_ge_0_5",0.0)) for x in wins]
                mouth_avg=float(np.mean(mouth)) if mouth else 0.0
                speech_avg=float(np.mean(speech)) if speech else 0.0
                mouth_max=max(mouth) if mouth else 0.0
                speech_max=max(speech) if speech else 0.0
                clip_a=metas[i][0]
                timeline=[]
                for t in (r.get("timeline",[]) if isinstance(r,dict) else []):
                    tt=dict(t)
                    tt["start"]=clip_a+float(t.get("start",0.0))
                    tt["end"]=clip_a+float(t.get("end",0.0))
                    timeline.append(tt)
                rows.append({
                    "clip_start":metas[i][0],"clip_end":metas[i][1],
                    "mouth_fraction_mean":mouth_avg,"mouth_fraction_max":mouth_max,
                    "speech_fraction_mean":speech_avg,"speech_fraction_max":speech_max,
                    "timeline":timeline,
                    "raw":r,
                })
        return rows

    def analyze_joint_standard(self,path:Path,small_proposed=None):
        """Find residual real speech missed by the >=3 s standard sweep.

        Small proposes speech; Base independently confirms coherent language;
        ASMR-SED arbitrates Mouth_Sounds vs Speech. Strong mouth evidence only
        vetoes a weak/ambiguous Base result, so genuine speech mixed with ASMR is
        still removable while wet-mouth ASR hallucinations are preserved.
        """
        path=Path(path)
        # Bidirectional proposal: Small catches short/fragmented language while
        # Base catches coherent spans that Small can occasionally miss because
        # Whisper segmentation itself is not perfectly stable on ASMR audio.
        if small_proposed is None:
            small_proposed=self.analyze_aggressive(path)
        base_proposed=self.analyze(path)
        raw=[]
        for source,items in (
            ("small_aggressive",small_proposed.get("candidates",[])),
            ("base_verified",base_proposed.get("candidates",[])),
        ):
            for c in items:
                raw.append({"start":float(c["start"]),"end":float(c["end"]),
                            "reasons":c.get("reasons",[]),
                            "proposal_sources":[source],"proposal":c})
        raw.sort(key=lambda x:x["start"])
        candidates=[]
        for c in raw:
            if not candidates or c["start"]>candidates[-1]["end"]+.35:
                candidates.append(c)
            else:
                candidates[-1]["end"]=max(candidates[-1]["end"],c["end"])
                candidates[-1]["reasons"].extend(c.get("reasons",[]))
                candidates[-1]["proposal_sources"].extend(c.get("proposal_sources",[]))
                candidates[-1].setdefault("merged_proposals",[]).append(c.get("proposal"))
        for c in candidates:
            c["proposal_sources"]=sorted(set(c["proposal_sources"]))
        proposed={"small":small_proposed,"base":base_proposed,
                  "candidate_count":len(candidates)}
        if not candidates:
            return {"proposed":proposed,"checks":[],"candidates":[]}
        sed_rows=self._sed_candidate_evidence_batch(path,candidates)
        # Reuse the exact 16 kHz mono decode populated by the SED batch above.
        # This avoids a redundant full-track ffmpeg decode without changing audio.
        audio=self._decode16_cached(path)
        accepted=[]; checks=[]
        for i,c in enumerate(candidates):
            base=self._base_candidate_evidence(path,c,audio=audio)
            sed=sed_rows[i] if i<len(sed_rows) else {}
            mf=float(sed.get("mouth_fraction_mean",0.0)); mm=float(sed.get("mouth_fraction_max",0.0))
            sf=float(sed.get("speech_fraction_mean",0.0)); sm=float(sed.get("speech_fraction_max",0.0))
            mouth_strong=(mf>=.25 and mm>=.45 and mf>=max(.10,sf*1.7))
            sed_speech=(sf>=.18 and sm>=.30 and sf>=max(.06,mf*1.15))
            protect_mouth=bool(mouth_strong and not base["strong"])
            ok=bool((base["strong"] or sed_speech) and not protect_mouth)
            check={"candidate":c,"base":base,"sed":sed,
                   "mouth_strong":mouth_strong,"sed_speech":sed_speech,
                   "protect_mouth":protect_mouth,"accepted":ok}
            checks.append(check)
            if ok:
                cc={"start":float(c["start"]),"end":float(c["end"]),
                    "reasons":c.get("reasons",[]),"joint_check":check}
                accepted.append(cc)
            elif protect_mouth:
                self.log(f'联合语音裁决保护 Mouth 区: {c["start"]:.1f}-{c["end"]:.1f}s')
        accepted.sort(key=lambda x:x["start"])
        merged=[]
        for c in accepted:
            if not merged or c["start"]>merged[-1]["end"]+.35:
                merged.append(c)
            else:
                merged[-1]["end"]=max(merged[-1]["end"],c["end"])
                merged[-1].setdefault("merged_checks",[]).append(c["joint_check"])
        return {"proposed":proposed,"checks":checks,"candidates":merged}

    def analyze_aggressive(self,path:Path):
        """Detect even short real-language utterances using Small-model evidence.

        Unlike the standard >=3s policy, this accepts short/isolated speech when
        the segment and word evidence agree. Repetitive/vocal-only ASR output is
        still rejected to protect licking, breath and moan sounds.
        """
        path=Path(path)
        model=self._get_verify_model()
        gen,info=model.transcribe(
            str(path),language="ja",beam_size=1,vad_filter=False,
            condition_on_previous_text=False,word_timestamps=True,temperature=0.0
        )
        words=[];segments=[];good_segments=[]
        for sg in gen:
            lp=float(sg.avg_logprob); ns=float(sg.no_speech_prob)
            tx=sg.text.strip()
            rec={"start":float(sg.start),"end":float(sg.end),"text":tx,
                 "avg_logprob":lp,"no_speech_prob":ns}
            segments.append(rec)
            text_ok=has_jp(tx) and not repetitive_or_vocal(tx)
            seg_ok=(text_ok and lp>AGGR_MIN_SEG_LOGPROB and
                    ns<AGGR_MAX_NO_SPEECH and (float(sg.end)-float(sg.start))>=AGGR_MIN_SPAN)
            if not seg_ok:
                continue
            good_segments.append(rec)
            for w in (sg.words or []):
                wt=w.word.strip(); p=float(w.probability or 0)
                if wt and has_jp(wt) and p>=AGGR_MIN_WORD_PROB:
                    words.append({"start":float(w.start),"end":float(w.end),
                                  "word":wt,"p":p,
                                  "segment_start":float(sg.start),
                                  "segment_end":float(sg.end)})
        words.sort(key=lambda x:x["start"])

        groups=[];cur=[]
        for w in words:
            if not cur or w["start"]-cur[-1]["end"]<=AGGR_WORD_GAP:
                cur.append(w)
            else:
                groups.append(cur);cur=[w]
        if cur: groups.append(cur)

        gi=[];candidates=[]
        for g in groups:
            text="".join(w["word"] for w in g)
            z=norm_text(text)
            rec={"start":g[0]["start"],"end":g[-1]["end"],
                 "span":g[-1]["end"]-g[0]["start"],
                 "n":len(g),"mean_p":sum(w["p"] for w in g)/len(g),
                 "text":text,"reject_text":repetitive_or_vocal(text)}
            gi.append(rec)
            strong_single=(len(z)>=2 or rec["n"]>=2 or rec["mean_p"]>=.75)
            if (rec["span"]>=AGGR_MIN_SPAN and
                rec["mean_p"]>=AGGR_MIN_MEAN_PROB and
                strong_single and not rec["reject_text"]):
                candidates.append({"start":rec["start"],"end":rec["end"],
                                   "reason":"aggressive_word_speech","group":rec})

        # Safety net for short phrases whose word timestamps are poor but whose
        # whole segment has strong, non-vocal Japanese evidence.
        for sg in good_segments:
            z=norm_text(sg["text"])
            span=sg["end"]-sg["start"]
            if (len(z)>=2 and span>=.45 and sg["avg_logprob"]>-.80
                and sg["no_speech_prob"]<.65):
                candidates.append({"start":sg["start"],"end":sg["end"],
                                   "reason":"aggressive_segment_speech",
                                   "segment":sg})

        # Merge nearby utterances into one edit so dialogue is removed as a
        # coherent block instead of producing many tiny audible cuts.
        candidates.sort(key=lambda x:x["start"])
        merged=[]
        for c in candidates:
            if not merged or c["start"]>merged[-1]["end"]+AGGR_MERGE_GAP:
                merged.append({"start":c["start"],"end":c["end"],"reasons":[c]})
            else:
                merged[-1]["end"]=max(merged[-1]["end"],c["end"])
                merged[-1]["reasons"].append(c)
        return {"segments":segments,"good_segments":good_segments,
                "words":words,"word_groups":gi,"candidates":merged}

    def _render_aggressive_candidates(self,path:Path,analysis,min_island=AGGR_MIN_ISLAND):
        path=Path(path)
        duration,sr,ch=probe(path); audio=self._decode16_cached(path)
        cuts=[];decisions=[]
        for c in analysis["candidates"]:
            a,b,meta=natural_cut(audio,c["start"],c["end"])
            cuts.append([a,b]); decisions.append({"candidate":c,"cut":[a,b],**meta})
        cuts.sort(); merged=[]
        for a,b in cuts:
            if not merged or a>merged[-1][1]+.20:
                merged.append([a,b])
            else:
                merged[-1][1]=max(merged[-1][1],b)

        # In aggressive mode tiny islands between speech edits sound more
        # distracting than useful, so absorb them into the surrounding edit.
        changed=True
        while changed and len(merged)>1:
            changed=False; out=[]; i=0
            while i<len(merged):
                if i<len(merged)-1 and merged[i+1][0]-merged[i][1]<min_island:
                    out.append([merged[i][0],merged[i+1][1]])
                    i+=2; changed=True
                else:
                    out.append(merged[i]); i+=1
            merged=out

        keep=[];cur=0.0
        for a,b in merged:
            if a-cur>=.50: keep.append([cur,a])
            cur=max(cur,b)
        if duration-cur>=.50: keep.append([cur,duration])
        if not keep:
            raise RuntimeError("激进语音过滤判定全部删除，已中止以保护源文件")

        filt=[]
        for i,(a,b) in enumerate(keep):
            filt.append(f"[0:a]atrim=start={a:.6f}:end={b:.6f},asetpts=PTS-STARTPTS[k{i}]")
        if len(keep)==1:
            filt.append("[k0]anull[out]")
        else:
            prev="k0"
            for i in range(1,len(keep)):
                d=min(XFADE,(keep[i-1][1]-keep[i-1][0])/3,(keep[i][1]-keep[i][0])/3)
                d=max(.12,d); lab=f"x{i}"
                filt.append(f"[{prev}][k{i}]acrossfade=d={d:.6f}:c1=qsin:c2=qsin[{lab}]")
                prev=lab
            filt.append(f"[{prev}]anull[out]")
        fp=path.with_suffix(".aggressive.filter.txt")
        fp.write_text(";\n".join(filt),encoding="utf-8")
        tmp,codec_args=_render_temp_and_codec(path,"aggressive")
        run_hidden(["ffmpeg","-y","-v","error","-i",str(path),
                        "-filter_complex_script",str(fp),"-map","[out]",
                        *codec_args,"-ar",str(sr),"-ac",str(ch),str(tmp)],check=True)
        tmp.replace(path)
        removed=sum(b-a for a,b in merged)
        return {"removed_seconds":removed,"cuts":merged,
                "source_duration_before":duration,"decisions":decisions}

    def audit_aggressive_converge(self,path:Path,max_rounds=3):
        """Repeated full-track aggressive speech filtering until no speech remains."""
        path=Path(path)
        rounds=[];removed_total=0.0
        for ri in range(1,max_rounds+1):
            self.log(f"激进语音过滤 第 {ri} 轮: {path.name}")
            analysis=self.analyze_aggressive(path)
            rec={"round":ri,
                 "candidate_count":len(analysis["candidates"]),
                 "candidates":analysis["candidates"],
                 "word_groups":analysis["word_groups"]}
            rounds.append(rec)
            if not analysis["candidates"]:
                self.log(f"激进语音过滤收敛: {path.name}，未发现可靠真实语言")
                return {"applied":removed_total>0,"converged":True,
                        "removed_seconds":removed_total,"rounds":rounds}
            rendered=self._render_aggressive_candidates(path,analysis)
            rec["applied_cuts"]=rendered["cuts"]
            rec["removed_seconds"]=rendered["removed_seconds"]
            removed_total+=rendered["removed_seconds"]
            self.log(f"激进语音过滤: 本轮删除约 {rendered['removed_seconds']:.1f}s，"
                     f"{len(rendered['cuts'])} 个自然剪区")

        # Verification-only pass after the final edit round.
        final=self.analyze_aggressive(path)
        rounds.append({"round":max_rounds+1,"verification_only":True,
                       "candidate_count":len(final["candidates"]),
                       "candidates":final["candidates"],
                       "word_groups":final["word_groups"]})
        converged=not bool(final["candidates"])
        return {"applied":removed_total>0,"converged":converged,
                "removed_seconds":removed_total,"rounds":rounds}

    def audit_small_direct(self,path:Path,apply=True,min_island=2.0):
        path=Path(path)
        self.log(f"Small 整轨 3s 自检: {path.name}")
        analysis=self.analyze_small_direct(path)
        if not analysis["candidates"]:
            self.log(f"Small 整轨自检通过: {path.name}，未发现 >=3s 连续说话")
            return {"applied":False,"removed_seconds":0.0,**analysis}
        if not apply:
            return {"applied":False,"removed_seconds":0.0,**analysis}
        duration,sr,ch=probe(path);audio=self._decode16_cached(path)
        cuts=[];decisions=[]
        for c in analysis["candidates"]:
            a,b,meta=natural_cut(audio,c["start"],c["end"])
            cuts.append([a,b]);decisions.append({"candidate":c,"cut":[a,b],**meta})
        cuts.sort();merged=[]
        for a,b in cuts:
            if not merged or a>merged[-1][1]+.2:
                merged.append([a,b])
            else:
                merged[-1][1]=max(merged[-1][1],b)
        # Avoid a "keep 1 second -> cut again" rhythm: absorb tiny retained islands.
        changed=True
        while changed and len(merged)>1:
            changed=False;out=[];i=0
            while i<len(merged):
                if i<len(merged)-1 and merged[i+1][0]-merged[i][1]<min_island:
                    out.append([merged[i][0],merged[i+1][1]])
                    i+=2;changed=True
                else:
                    out.append(merged[i]);i+=1
            merged=out
        keep=[];cur=0.0
        for a,b in merged:
            if a-cur>=.50: keep.append([cur,a])
            cur=max(cur,b)
        if duration-cur>=.50: keep.append([cur,duration])
        if not keep:
            raise RuntimeError("3s 语义自检判定全部删除，已中止以保护源文件")
        filt=[]
        for i,(a,b) in enumerate(keep):
            filt.append(f"[0:a]atrim=start={a:.6f}:end={b:.6f},asetpts=PTS-STARTPTS[k{i}]")
        if len(keep)==1:
            filt.append("[k0]anull[out]")
        else:
            prev="k0"
            for i in range(1,len(keep)):
                d=min(XFADE,(keep[i-1][1]-keep[i-1][0])/3,(keep[i][1]-keep[i][0])/3)
                d=max(.10,d);lab=f"x{i}"
                filt.append(f"[{prev}][k{i}]acrossfade=d={d:.6f}:c1=qsin:c2=qsin[{lab}]")
                prev=lab
            filt.append(f"[{prev}]anull[out]")
        fp=path.with_suffix(".postaudit3s.filter.txt")
        fp.write_text(";\n".join(filt),encoding="utf-8")
        tmp,codec_args=_render_temp_and_codec(path,"postaudit3s")
        run_hidden(["ffmpeg","-y","-v","error","-i",str(path),
                        "-filter_complex_script",str(fp),"-map","[out]",
                        *codec_args,"-ar",str(sr),"-ac",str(ch),str(tmp)],check=True)
        tmp.replace(path)
        removed=sum(b-a for a,b in merged)
        self.log(f"Small 3s 自检修正: {path.name}，再删除约 {removed:.1f}s，{len(merged)} 个自然剪区")
        return {"applied":True,"removed_seconds":removed,"cuts":merged,
                "source_duration_before":duration,"decisions":decisions,**analysis}

    def audit_standard_converge(self,path:Path,max_rounds=5,min_island=2.0):
        """Converge standard speech removal with a joint residual verifier.

        Phase A removes ordinary >=3 s Small-model language.  Once that pass is
        clean, Phase B deliberately searches for shorter/intermittent residual
        speech and accepts it only when independent Base or ASMR-SED Speech
        evidence supports the Small proposal. Strong Mouth_Sounds evidence
        protects likely ASR hallucinations.
        """
        path=Path(path)
        rounds=[]; speech_removed=0.0; joint_removed=0.0; join_removed=0.0
        for ri in range(1,max_rounds+1):
            self.log(f"标准语音过滤 第 {ri} 轮: {path.name}")
            post=self.audit_small_direct(path,apply=True,min_island=min_island)
            rec={"round":ri,"phase":"continuous_3s",
                 "candidate_count":len(post.get("candidates",[])),
                 "candidates":post.get("candidates",[]),
                 "applied":bool(post.get("applied",False)),
                 "removed_seconds":float(post.get("removed_seconds",0.0)),
                 "cuts":post.get("cuts",[])}
            rounds.append(rec)
            if post.get("applied",False):
                speech_removed+=float(post.get("removed_seconds",0.0))
                join=self.converge_joins(
                    path,post.get("cuts",[]),post.get("source_duration_before"),max_rounds=3
                )
                rec["join_convergence"]=join
                join_removed+=float(join.get("removed_seconds",0.0))
                if not join.get("converged",False):
                    return {"applied":True,"converged":False,
                            "removed_seconds":speech_removed+joint_removed+join_removed,
                            "speech_removed_seconds":speech_removed,
                            "joint_removed_seconds":joint_removed,
                            "join_removed_seconds":join_removed,
                            "rounds":rounds,"cuts":[]}
                continue

            self.log(f"联合残留语音验收: {path.name}")
            joint=self.analyze_joint_standard(
                path,small_proposed=post.get("residual_analysis")
            )
            jrec={"round":ri,"phase":"joint_residual",
                  "candidate_count":len(joint.get("candidates",[])),
                  "candidates":joint.get("candidates",[]),
                  "checks":joint.get("checks",[])}
            rounds.append(jrec)
            if not joint.get("candidates",[]):
                self.log(f"标准语音过滤收敛: {path.name}，连续/短句联合验收均通过")
                return {"applied":speech_removed>0 or joint_removed>0 or join_removed>0,
                        "converged":True,
                        "removed_seconds":speech_removed+joint_removed+join_removed,
                        "speech_removed_seconds":speech_removed,
                        "joint_removed_seconds":joint_removed,
                        "join_removed_seconds":join_removed,
                        "rounds":rounds,"cuts":[]}

            rendered=self._render_aggressive_candidates(
                path,{"candidates":joint["candidates"]},min_island=min_island
            )
            jrec["applied"]=True
            jrec["applied_cuts"]=rendered["cuts"]
            jrec["removed_seconds"]=rendered["removed_seconds"]
            joint_removed+=float(rendered["removed_seconds"])
            join=self.converge_joins(
                path,rendered.get("cuts",[]),rendered.get("source_duration_before"),max_rounds=3
            )
            jrec["join_convergence"]=join
            join_removed+=float(join.get("removed_seconds",0.0))
            if not join.get("converged",False):
                return {"applied":True,"converged":False,
                        "removed_seconds":speech_removed+joint_removed+join_removed,
                        "speech_removed_seconds":speech_removed,
                        "joint_removed_seconds":joint_removed,
                        "join_removed_seconds":join_removed,
                        "rounds":rounds,"cuts":[]}

        # Verification only after the edit budget is exhausted. Both layers must
        # be empty; a clean >=3 s pass alone is no longer a completion criterion.
        final=self.audit_small_direct(path,apply=False,min_island=min_island)
        final_joint=None
        if not final.get("candidates",[]):
            final_joint=self.analyze_joint_standard(
                path,small_proposed=final.get("residual_analysis")
            )
        converged=(not bool(final.get("candidates",[])) and
                   not bool((final_joint or {}).get("candidates",[])))
        rounds.append({"round":max_rounds+1,"verification_only":True,
                       "candidate_count":len(final.get("candidates",[])),
                       "candidates":final.get("candidates",[]),
                       "joint_candidate_count":len((final_joint or {}).get("candidates",[])),
                       "joint_candidates":(final_joint or {}).get("candidates",[])})
        if converged:
            self.log(f"标准语音过滤最终联合验证通过: {path.name}")
        return {"applied":speech_removed>0 or joint_removed>0 or join_removed>0,
                "converged":converged,
                "removed_seconds":speech_removed+joint_removed+join_removed,
                "speech_removed_seconds":speech_removed,
                "joint_removed_seconds":joint_removed,
                "join_removed_seconds":join_removed,
                "rounds":rounds,"cuts":[],
                "verification_checks":post.get("verification_checks",[]),
                "candidates":post.get("candidates",[]),
                "decisions":post.get("decisions",[])}

    def _rescue_sed_speech_islands(self,path:Path,analysis,sed_lookup=None):
        """Recover clear speech that Base proposed but Small locally missed.

        This is intentionally stricter than the ordinary ASR path: the dedicated
        ASMR SED must show a >=3 s frame-level Speech island, Speech must dominate
        Mouth, and only that island is returned.  It is designed for mixed
        speech/licking passages where Whisper segmentation changes after edits.
        """
        rejected=[]
        prechecks=[]
        for check in analysis.get("verification_checks",[]):
            if not check.get("accepted",False) and check.get("base_candidate"):
                c=check["base_candidate"]
                small_text="".join(str(s.get("text","")) for s in check.get("segments",[]))
                # Never let SED override Small's non-language rejection.  A
                # repeated moan/"んんん…" can look speech-like acoustically but
                # is explicitly target-adjacent vocal content in this product.
                if small_text and repetitive_or_vocal(small_text):
                    prechecks.append({"base_candidate":c,"sed":{},"rescued":[],
                                      "skipped_reason":"small_repetitive_or_vocal"})
                    continue
                rejected.append(c)
        if not rejected:
            return [],prechecks
        if sed_lookup is None:
            sed_rows=self._sed_candidate_evidence_batch(Path(path),rejected)
            sed_lookup={self._candidate_key(c):sed_rows[i]
                        for i,c in enumerate(rejected) if i<len(sed_rows)}
        rescued=[]; checks=list(prechecks)
        for i,c in enumerate(rejected):
            s=sed_lookup.get(self._candidate_key(c),{})
            tl=s.get("timeline",[]) or []
            ca=float(c["start"]); cb=float(c["end"])
            # Rescue only a very specific mixed-content topology:
            # sustained Mouth/licking immediately BEFORE and AFTER a >=3 s
            # strong Speech island.  Human review of a historical regression showed this is
            # the useful case ("lick -> speech -> lick").  A pure speech block
            # followed by licking, or fragmented speech/mouth alternation, stays
            # conservative when Small rejected it.
            strong=[]
            for t in tl:
                a=float(t.get("start",0.0))
                b=float(t.get("end",0.0))
                if b<=a or b<ca-1.0 or a>cb+4.0:
                    continue
                sm=float(t.get("speech_mean",0.0))
                sf=float(t.get("speech_fraction_ge_0_5",0.0))
                mm=float(t.get("mouth_mean",0.0))
                if sm>=.65 and sf>=.60 and mm<=.30 and sm>=max(.45,mm*1.8):
                    strong.append([a,b])
            islands=[]
            for a,b in strong:
                if not islands or a>islands[-1][1]+.55:
                    islands.append([a,b])
                else:
                    islands[-1][1]=max(islands[-1][1],b)

            mouth_bins=[t for t in tl if float(t.get("mouth_mean",0.0))>=.15]
            accepted=[]
            for a,b in islands:
                overlap=max(0.0,min(b,cb)-max(a,ca))
                if b-a<3.0 or overlap<.5:
                    continue
                pre=[t for t in mouth_bins
                     if float(t.get("end",0.0))<=a+.05 and
                        0.0<=a-float(t.get("end",0.0))<=2.5]
                post=[t for t in mouth_bins
                      if float(t.get("start",0.0))>=b-.05 and
                         0.0<=float(t.get("start",0.0))-b<=2.5]
                # Two 0.5 s bins on each side means at least about one second
                # of sustained target context, enough to avoid accidental rescue.
                if len(pre)<2 or len(post)<2:
                    continue
                cc={"start":a,"end":b,
                    "reasons":[{"reason":"sed_bracketed_speech_rescue",
                                "base_candidate":c}],
                    "sed_rescue":s}
                rescued.append(cc);accepted.append([a,b])
                self.log(f'SED Speech 夹心兜底: {a:.1f}-{b:.1f}s（Mouth→Speech→Mouth）')
            checks.append({"base_candidate":c,"sed":s,"rescued":accepted,
                           "skipped_reason":None if accepted else "no_bracketed_speech_island"})
        rescued.sort(key=lambda x:x["start"])
        merged=[]
        for c in rescued:
            if not merged or c["start"]>merged[-1]["end"]+.25:
                merged.append(c)
            else:
                merged[-1]["end"]=max(merged[-1]["end"],c["end"])
                merged[-1].setdefault("merged_rescues",[]).append(c)
        return merged,checks

    def _protect_mouth_verified_candidates(self,path:Path,candidates,sed_lookup=None):
        """Protect obvious Mouth_Sounds even when ASR produced language.

        This runs only on already verified deletion candidates, so clean tracks
        pay zero SED cost.  It specifically covers wet-mouth/ear-licking regions
        that can make both Whisper models hallucinate plausible Japanese.
        """
        if not candidates:
            return [],[]
        if sed_lookup is None:
            sed_rows=self._sed_candidate_evidence_batch(Path(path),candidates)
            sed_lookup={self._candidate_key(c):sed_rows[i]
                        for i,c in enumerate(candidates) if i<len(sed_rows)}
        kept=[];checks=[]
        for i,c in enumerate(candidates):
            s=sed_lookup.get(self._candidate_key(c),{})
            mf=float(s.get("mouth_fraction_mean",0.0))
            mm=float(s.get("mouth_fraction_max",0.0))
            sf=float(s.get("speech_fraction_mean",0.0))
            sm=float(s.get("speech_fraction_max",0.0))
            protect_mouth=(mf>=.25 and mm>=.45 and sf<.10 and mf>=max(.20,sf*2.5))
            # Human review showed a second failure mode: quiet speech mixed with
            # continuous licking can be linguistically clear to both Whisper
            # models while the dedicated SED sees almost no sustained Speech.
            # Standard mode should keep that mixture rather than sacrifice the
            # target content.  This is intentionally conservative; aggressive
            # mode remains available for users who want those regions removed.
            tl=s.get("timeline",[]) or []
            tl_mouth_max=max((float(t.get("mouth_mean",0.0)) for t in tl),default=0.0)
            # Quiet spoken phrases are preserved only when the frame-level SED
            # also sees real mouth/licking activity nearby.  This avoids turning
            # a generic low-Speech miss into a blanket exemption for quiet speech.
            protect_low_speech=(sf<.25 and sm<.30 and tl_mouth_max>=.15)
            protect=bool(protect_mouth or protect_low_speech)
            cc=dict(c)
            if s.get("timeline"):
                cc["sed_timeline"]=s["timeline"]
            row={"candidate":cc,"sed":s,"protect_mouth":bool(protect_mouth),
                 "protect_low_speech":bool(protect_low_speech),"protected":protect,
                 "timeline_mouth_mean_max":tl_mouth_max,
                 "mouth_fraction_mean":mf,"mouth_fraction_max":mm,
                 "speech_fraction_mean":sf,"speech_fraction_max":sm}
            checks.append(row)
            if protect:
                why="Mouth" if protect_mouth else "低 Speech 混合内容"
                self.log(f'{why} 保护: {c["start"]:.1f}-{c["end"]:.1f}s '
                         f'(mouth={mf:.2f}, speech={sf:.2f})')
            else:
                kept.append(cc)
        return kept,checks

    def audit(self,path:Path,apply=True):
        path=Path(path)
        self.log(f"ASR 快速自检: {path.name}")
        analysis=self.analyze(path)
        raw_candidates=analysis.get("candidates",[])
        analysis["raw_verified_candidates"]=raw_candidates
        analysis["mouth_protection_checks"]=[]
        analysis["sed_speech_rescue_checks"]=[]
        # Standard policy is content-agnostic. Deletion authority comes from
        # coherent dense language independently confirmed by Base+Small, plus
        # a narrowly gated long/very-faint Base proposal when Small has already
        # inspected it. Sound-type semantics never grant deletion authority.
        combined=list(raw_candidates)
        combined.sort(key=lambda x:x["start"])
        merged=[]
        for c in combined:
            if not merged or c["start"]>merged[-1]["end"]+.25:
                merged.append(c)
            else:
                merged[-1]["end"]=max(merged[-1]["end"],c["end"])
                merged[-1].setdefault("merged_candidates",[]).append(c)
        analysis["candidates"]=merged
        if not analysis["candidates"]:
            self.log(f"ASR 快速自检通过: {path.name}，未发现需删除的长讲话残留")
            return {"applied":False,"removed_seconds":0.0,**analysis}
        if not apply:
            return {"applied":False,"removed_seconds":0.0,**analysis}
        duration,sr,ch=probe(path);audio=self._decode16_cached(path)
        cuts=[];decisions=[]
        for c in analysis["candidates"]:
            a,b,meta=natural_cut(audio,c["start"],c["end"])
            cuts.append([a,b]);decisions.append({"candidate":c,"cut":[a,b],**meta})
        cuts.sort();merged=[]
        # Do not create a choppy keep/delete rhythm around tiny pauses.  Human
        # review prefers discarding sub-2 s islands inside a speech-heavy block,
        # while meaningful ~3-4 s licking islands should survive.
        for a,b in cuts:
            if not merged or a>merged[-1][1]+2.0:merged.append([a,b])
            else:merged[-1][1]=max(merged[-1][1],b)
        keep=[];cur=0.
        for a,b in merged:
            if a-cur>=.5:keep.append([cur,a])
            cur=max(cur,b)
        if duration-cur>=.5:keep.append([cur,duration])
        if not keep:
            self.log(f"ASR 自检: {path.name} 基本全为密集人声，整条丢弃")
            return {"applied":True,"reject_all_dense_speech":True,
                    "removed_seconds":duration,"cuts":[[0.0,duration]],
                    "source_duration_before":duration,
                    "decisions":decisions,**analysis}
        filt=[]
        for i,(a,b) in enumerate(keep):
            filt.append(f"[0:a]atrim=start={a:.6f}:end={b:.6f},asetpts=PTS-STARTPTS[k{i}]")
        if len(keep)==1:filt.append("[k0]anull[out]")
        else:
            prev="k0"
            for i in range(1,len(keep)):
                d=min(XFADE,(keep[i-1][1]-keep[i-1][0])/3,(keep[i][1]-keep[i][0])/3);d=max(.08,d)
                lab=f"x{i}";filt.append(f"[{prev}][k{i}]acrossfade=d={d:.6f}:c1=qsin:c2=qsin[{lab}]");prev=lab
            filt.append(f"[{prev}]anull[out]")
        fp=path.with_suffix(".postaudit.filter.txt");fp.write_text(";\n".join(filt),encoding="utf-8")
        tmp,codec_args=_render_temp_and_codec(path,"postaudit")
        run_hidden(["ffmpeg","-y","-v","error","-i",str(path),
                        "-filter_complex_script",str(fp),"-map","[out]",
                        *codec_args,"-ar",str(sr),"-ac",str(ch),str(tmp)],check=True)
        tmp.replace(path)
        removed=sum(b-a for a,b in merged)
        self.log(f"ASR 自检修正: {path.name}，再删除约 {removed:.1f}s")
        return {"applied":True,"removed_seconds":removed,"cuts":merged,
                "source_duration_before":duration,
                "decisions":decisions,**analysis}

    def _audit_long_standard_single_render(self,path:Path):
        """Two authoritative discoveries on one timeline, one full-track render.

        Long products are expensive mainly because legacy convergence repeatedly
        transcribed and re-rendered the entire edited WAV.  Deletions cannot
        expose previously-hidden source audio; only newly-created joins need
        fresh local inspection.  Run the normal CUDA/no-VAD Base view and the
        independent CPU-int8/VAD residual view against the same pre-edit file,
        union their Small-confirmed candidates, render once, then use the
        existing Small join verifier locally.
        """
        path=Path(path)
        t_all=time.perf_counter()
        duration,sr,ch=probe(path)
        self.log(
            f"长音频极速路径: {duration/60.0:.1f} 分钟；"
            "双视角各整轨发现一次，随后单次剪辑 + 局部接缝复核"
        )

        t_discovery=time.perf_counter()
        if LONG_TRACK_PARALLEL_DISCOVERY:
            self.log("长音频阶段 1/4: GPU Base 与 CPU-VAD Base 并行发现")
            t0=time.perf_counter()
            with ThreadPoolExecutor(max_workers=2) as pool:
                fp=pool.submit(self.analyze,path,False)
                if LONG_TRACK_RESIDUAL_BACKEND=="cpu_int8":
                    fs=pool.submit(
                        self.analyze_secondary_vad_residual,path,False,"cpu_int8"
                    )
                else:
                    fs=None
                primary=fp.result()
                if fs is not None:
                    secondary=fs.result()
                else:
                    secondary=None
            t_base_discovery=time.perf_counter()-t0
            if secondary is None:
                t1=time.perf_counter()
                secondary=self.analyze_secondary_vad_residual(
                    path,False,"cuda_vad"
                )
                t_secondary_discovery=time.perf_counter()-t1
            else:
                t_secondary_discovery=t_base_discovery

            # Deletion authority remains the same Small verifier and is kept
            # sequential to avoid concurrent use of the shared GPU verifier.
            t0=time.perf_counter()
            p_verified,p_checks=self._verify_candidates(
                path,primary.get("base_candidates",[]) or [],allow_short=False
            )
            primary["candidates"]=p_verified
            primary["verification_checks"]=p_checks
            t_primary_verify=time.perf_counter()-t0

            t0=time.perf_counter()
            s_verified,s_checks=self._verify_candidates(
                path,secondary.get("base_candidates",[]) or [],allow_short=True
            )
            secondary["candidates"]=s_verified
            secondary["verification_checks"]=s_checks
            t_secondary_verify=time.perf_counter()-t0
            t_primary=t_base_discovery+t_primary_verify
            t_secondary=t_secondary_discovery+t_secondary_verify
            if LONG_TRACK_RESIDUAL_BACKEND=="cpu_int8":
                self.log(
                    f"长音频阶段 1/4: GPU Base + CPU-VAD Base 并行 "
                    f"{t_base_discovery:.1f}s；主候选 Small 复核 "
                    f"{t_primary_verify:.1f}s，残留候选 Small 复核 "
                    f"{t_secondary_verify:.1f}s"
                )
            else:
                self.log(
                    f"长音频阶段 1/4: GPU Base {t_base_discovery:.1f}s + "
                    f"GPU-VAD residual {t_secondary_discovery:.1f}s；"
                    f"Small 复核 {t_primary_verify+t_secondary_verify:.1f}s"
                )
        else:
            t0=time.perf_counter()
            primary=self.analyze(path)
            t_primary=time.perf_counter()-t0
            t0=time.perf_counter()
            secondary=self.analyze_secondary_vad_residual(
                path,discovery_backend=LONG_TRACK_RESIDUAL_BACKEND
            )
            t_secondary=time.perf_counter()-t0
            t_base_discovery=t_primary+t_secondary
            t_primary_verify=0.0
            t_secondary_verify=0.0

        self.log(
            f"长音频阶段 2/4: 发现完成；主确认 "
            f"{len(primary.get('candidates',[]) or [])}，残留确认 "
            f"{len(secondary.get('candidates',[]) or [])}"
        )

        audio=self._decode16_cached(path)
        cuts=[];decisions=[]
        for c in primary.get("candidates",[]) or []:
            ca=float(c["start"]); cb=float(c["end"])
            a,b,meta=natural_cut(audio,ca,cb)
            cuts.append([a,b])
            decisions.append({
                "source":"primary_cuda_base_small",
                "candidate":c,"cut":[a,b],**meta,
            })

        for c in secondary.get("candidates",[]) or []:
            ca=float(c["start"]); cb=float(c["end"])
            a,b,meta=natural_cut(audio,ca,cb)
            raw_a,raw_b=a,b
            a=max(a,ca-SECONDARY_SHORT_NATURAL_PRE_CAP)
            b=min(b,cb+SECONDARY_SHORT_NATURAL_POST_CAP)
            meta=dict(meta)
            meta.update({
                "raw_natural_cut":[raw_a,raw_b],
                "residual_pre_cap_s":SECONDARY_SHORT_NATURAL_PRE_CAP,
                "residual_post_cap_s":SECONDARY_SHORT_NATURAL_POST_CAP,
                "boundary_capped":bool(a!=raw_a or b!=raw_b),
            })
            cuts.append([a,b])
            decisions.append({
                "source":"secondary_cpu_vad_small",
                "candidate":c,"cut":[a,b],**meta,
            })

        cuts.sort()
        merged=[]
        for a,b in cuts:
            a=max(0.0,float(a)); b=min(duration,float(b))
            if b<=a:
                continue
            if not merged or a>merged[-1][1]+2.0:
                merged.append([a,b])
            else:
                merged[-1][1]=max(merged[-1][1],b)

        verification_checks=(
            list(primary.get("verification_checks",[]) or [])
            + list(secondary.get("verification_checks",[]) or [])
        )
        all_candidates=(
            list(primary.get("candidates",[]) or [])
            + list(secondary.get("candidates",[]) or [])
        )
        base_candidates=(
            list(primary.get("base_candidates",[]) or [])
            + list(secondary.get("base_candidates",[]) or [])
        )

        if not merged:
            total=time.perf_counter()-t_all
            self.log(f"长音频极速路径通过: 无需讲话剪辑，总耗时 {total:.1f}s")
            return {
                "engine":"long_dualview_single_render_v1",
                "verification_scope":"dual_fulltrack_discovery_no_edits",
                "long_track_fast":True,
                "applied":False,"converged":True,
                "removed_seconds":0.0,"speech_removed_seconds":0.0,
                "join_removed_seconds":0.0,"joint_removed_seconds":0.0,
                "source_duration_before":duration,
                "rounds":[{
                    "round":1,"phase":"dual_discovery_same_timeline",
                    "primary_candidate_count":len(primary.get("candidates",[]) or []),
                    "secondary_candidate_count":len(secondary.get("candidates",[]) or []),
                }],
                "cuts":[],"candidates":all_candidates,
                "base_candidates":base_candidates,
                "verification_checks":verification_checks,
                "decisions":decisions,
                "secondary_vad_residual":secondary,
                "timing_seconds":{
                    "primary_fulltrack":t_primary,
                    "secondary_fulltrack":t_secondary,
                    "base_discovery_wall":t_base_discovery,
                    "primary_verify":t_primary_verify,
                    "secondary_verify":t_secondary_verify,
                    "parallel_discovery":bool(LONG_TRACK_PARALLEL_DISCOVERY),
                    "render":0.0,"join_verify":0.0,"total":total,
                },
                "extra_fulltrack_triggered":False,
                "extra_fulltrack_passes":0,
                "extra_fulltrack_pass_budget":0,
            }

        speech_removed=sum(b-a for a,b in merged)
        if should_reject_near_all_dense_speech(speech_removed,duration):
            total=time.perf_counter()-t_all
            self.log(
                f"长音频极速路径整轨拒绝: 确认讲话区间占 "
                f"{speech_removed/max(duration,1e-9):.1%}"
            )
            return {
                "engine":"long_dualview_single_render_v1",
                "verification_scope":"dual_fulltrack_discovery_near_all_reject",
                "long_track_fast":True,
                "applied":True,"converged":True,
                "reject_all_dense_speech":True,
                "near_all_dense_speech_reject":True,
                "removed_seconds":duration,
                "speech_removed_seconds":speech_removed,
                "join_removed_seconds":0.0,"joint_removed_seconds":0.0,
                "source_duration_before":duration,
                "rounds":[],"cuts":[[0.0,duration]],
                "candidates":all_candidates,"base_candidates":base_candidates,
                "verification_checks":verification_checks,"decisions":decisions,
                "secondary_vad_residual":secondary,
                "timing_seconds":{
                    "primary_fulltrack":t_primary,
                    "secondary_fulltrack":t_secondary,
                    "base_discovery_wall":t_base_discovery,
                    "primary_verify":t_primary_verify,
                    "secondary_verify":t_secondary_verify,
                    "parallel_discovery":bool(LONG_TRACK_PARALLEL_DISCOVERY),
                    "render":0.0,"join_verify":0.0,"total":total,
                },
                "extra_fulltrack_triggered":False,
                "extra_fulltrack_passes":0,
                "extra_fulltrack_pass_budget":0,
            }

        keep=[];cur=0.0
        for a,b in merged:
            if a-cur>=.5:
                keep.append([cur,a])
            cur=max(cur,b)
        if duration-cur>=.5:
            keep.append([cur,duration])
        if not keep:
            total=time.perf_counter()-t_all
            return {
                "engine":"long_dualview_single_render_v1",
                "verification_scope":"dual_fulltrack_discovery_all_reject",
                "long_track_fast":True,
                "applied":True,"converged":True,
                "reject_all_dense_speech":True,
                "removed_seconds":duration,"speech_removed_seconds":duration,
                "join_removed_seconds":0.0,"joint_removed_seconds":0.0,
                "source_duration_before":duration,
                "rounds":[],"cuts":[[0.0,duration]],
                "candidates":all_candidates,"base_candidates":base_candidates,
                "verification_checks":verification_checks,"decisions":decisions,
                "secondary_vad_residual":secondary,
                "timing_seconds":{
                    "primary_fulltrack":t_primary,
                    "secondary_fulltrack":t_secondary,
                    "base_discovery_wall":t_base_discovery,
                    "primary_verify":t_primary_verify,
                    "secondary_verify":t_secondary_verify,
                    "parallel_discovery":bool(LONG_TRACK_PARALLEL_DISCOVERY),
                    "render":0.0,"join_verify":0.0,"total":total,
                },
                "extra_fulltrack_triggered":False,
                "extra_fulltrack_passes":0,
                "extra_fulltrack_pass_budget":0,
            }

        self.log(
            f"长音频阶段 3/4: 合并 {len(merged)} 个讲话区间，"
            f"一次性重编码（预计删除 {speech_removed:.1f}s）"
        )
        filt=[]
        for i,(a,b) in enumerate(keep):
            filt.append(
                f"[0:a]atrim=start={a:.6f}:end={b:.6f},asetpts=PTS-STARTPTS[k{i}]"
            )
        if len(keep)==1:
            filt.append("[k0]anull[out]")
        else:
            prev="k0"
            for i in range(1,len(keep)):
                d=min(XFADE,(keep[i-1][1]-keep[i-1][0])/3,
                      (keep[i][1]-keep[i][0])/3)
                d=max(.08,d)
                lab=f"x{i}"
                filt.append(
                    f"[{prev}][k{i}]acrossfade=d={d:.6f}:c1=qsin:c2=qsin[{lab}]"
                )
                prev=lab
            filt.append(f"[{prev}]anull[out]")

        fp=path.with_suffix(".postaudit-long-fast.filter.txt")
        fp.write_text(";\n".join(filt),encoding="utf-8")
        tmp,codec_args=_render_temp_and_codec(path,"postaudit-long-fast")
        t0=time.perf_counter()
        run_hidden([
            "ffmpeg","-y","-v","error","-i",str(path),
            "-filter_complex_script",str(fp),"-map","[out]",
            *codec_args,"-ar",str(sr),"-ac",str(ch),str(tmp)
        ],check=True)
        tmp.replace(path)
        t_render=time.perf_counter()-t0

        self.log("长音频阶段 4/4: 只复核新接缝附近，不再整轨 ASR")
        t0=time.perf_counter()
        join=self.converge_joins(
            path,merged,duration,max_rounds=3
        )
        t_join=time.perf_counter()-t0
        join_removed=float(join.get("removed_seconds",0.0))
        converged=bool(join.get("converged",False))
        total=time.perf_counter()-t_all
        self.log(
            f"长音频极速路径完成: 主发现 {t_primary:.1f}s + "
            f"残留发现 {t_secondary:.1f}s + 单次重编码 {t_render:.1f}s + "
            f"局部接缝 {t_join:.1f}s = {total:.1f}s"
        )
        return {
            "engine":"long_dualview_single_render_v1",
            "verification_scope":"dual_fulltrack_discovery_single_render_local_join",
            "long_track_fast":True,
            "applied":True,"converged":converged,
            "removed_seconds":speech_removed+join_removed,
            "speech_removed_seconds":speech_removed,
            "join_removed_seconds":join_removed,
            "joint_removed_seconds":0.0,
            "source_duration_before":duration,
            "rounds":[{
                "round":1,"phase":"dual_discovery_same_timeline",
                "primary_candidate_count":len(primary.get("candidates",[]) or []),
                "secondary_candidate_count":len(secondary.get("candidates",[]) or []),
                "cuts":merged,
                "join_convergence":join,
            }],
            "cuts":merged,"candidates":all_candidates,
            "base_candidates":base_candidates,
            "verification_checks":verification_checks,
            "decisions":decisions,
            "secondary_vad_residual":secondary,
            "timing_seconds":{
                "primary_fulltrack":t_primary,
                "secondary_fulltrack":t_secondary,
                "base_discovery_wall":t_base_discovery,
                "primary_verify":t_primary_verify,
                "secondary_verify":t_secondary_verify,
                "parallel_discovery":bool(LONG_TRACK_PARALLEL_DISCOVERY),
                "render":t_render,"join_verify":t_join,"total":total,
            },
            "extra_fulltrack_triggered":False,
            "extra_fulltrack_passes":0,
            "extra_fulltrack_pass_budget":0,
        }


    def audit_long_standard_audio(self,path:Path,audio):
        """Memory-only equivalent of the long-track fast standard path.

        Discovery and deletion authority are unchanged: CUDA/no-VAD Base plus
        the independent residual Base view, both confirmed by the same Small
        verifier.  Only rendering/data flow changes.
        """
        from virtual_timeline import apply_cuts_crossfade

        path=Path(path)
        current=np.asarray(audio,dtype=np.float32)
        duration=len(current)/float(SR)
        t_all=time.perf_counter()
        self.log(
            f"Long-track virtual audit: {duration/60.0:.1f} min; "
            "dual discovery + Small verification, no file render"
        )

        if LONG_TRACK_PARALLEL_DISCOVERY:
            t0=time.perf_counter()
            with ThreadPoolExecutor(max_workers=2) as pool:
                fp=pool.submit(
                    self.analyze,path,False,current
                )
                if LONG_TRACK_RESIDUAL_BACKEND=="cpu_int8":
                    fs=pool.submit(
                        self.analyze_secondary_vad_residual,
                        path,False,"cpu_int8",current
                    )
                else:
                    fs=None
                primary=fp.result()
                secondary=fs.result() if fs is not None else None
            t_base_discovery=time.perf_counter()-t0
            if secondary is None:
                t1=time.perf_counter()
                secondary=self.analyze_secondary_vad_residual(
                    path,False,"cuda_vad",current
                )
                t_secondary_discovery=time.perf_counter()-t1
            else:
                t_secondary_discovery=t_base_discovery

            t0=time.perf_counter()
            p_verified,p_checks=self._verify_candidates(
                path,primary.get("base_candidates",[]) or [],
                allow_short=False,audio_override=current
            )
            primary["candidates"]=p_verified
            primary["verification_checks"]=p_checks
            t_primary_verify=time.perf_counter()-t0

            t0=time.perf_counter()
            s_verified,s_checks=self._verify_candidates(
                path,secondary.get("base_candidates",[]) or [],
                allow_short=True,audio_override=current
            )
            secondary["candidates"]=s_verified
            secondary["verification_checks"]=s_checks
            t_secondary_verify=time.perf_counter()-t0
            t_primary=t_base_discovery+t_primary_verify
            t_secondary=t_secondary_discovery+t_secondary_verify
        else:
            t0=time.perf_counter()
            primary=self.analyze(path,audio_override=current)
            t_primary=time.perf_counter()-t0
            t0=time.perf_counter()
            secondary=self.analyze_secondary_vad_residual(
                path,discovery_backend=LONG_TRACK_RESIDUAL_BACKEND,
                audio_override=current
            )
            t_secondary=time.perf_counter()-t0
            t_base_discovery=t_primary+t_secondary
            t_primary_verify=0.0
            t_secondary_verify=0.0

        cuts=[];decisions=[]
        for c in primary.get("candidates",[]) or []:
            ca=float(c["start"]);cb=float(c["end"])
            a,b,meta=natural_cut(current,ca,cb)
            cuts.append([a,b])
            decisions.append({
                "source":"primary_cuda_base_small",
                "candidate":c,"cut":[a,b],**meta,
            })
        for c in secondary.get("candidates",[]) or []:
            ca=float(c["start"]);cb=float(c["end"])
            a,b,meta=natural_cut(current,ca,cb)
            raw_a,raw_b=a,b
            a=max(a,ca-SECONDARY_SHORT_NATURAL_PRE_CAP)
            b=min(b,cb+SECONDARY_SHORT_NATURAL_POST_CAP)
            meta=dict(meta)
            meta.update({
                "raw_natural_cut":[raw_a,raw_b],
                "residual_pre_cap_s":SECONDARY_SHORT_NATURAL_PRE_CAP,
                "residual_post_cap_s":SECONDARY_SHORT_NATURAL_POST_CAP,
                "boundary_capped":bool(a!=raw_a or b!=raw_b),
            })
            cuts.append([a,b])
            decisions.append({
                "source":"secondary_cpu_vad_small",
                "candidate":c,"cut":[a,b],**meta,
            })

        cuts.sort()
        merged=[]
        for a,b in cuts:
            a=max(0.0,float(a));b=min(duration,float(b))
            if b<=a:
                continue
            if not merged or a>merged[-1][1]+2.0:
                merged.append([a,b])
            else:
                merged[-1][1]=max(merged[-1][1],b)

        verification_checks=(
            list(primary.get("verification_checks",[]) or [])
            + list(secondary.get("verification_checks",[]) or [])
        )
        all_candidates=(
            list(primary.get("candidates",[]) or [])
            + list(secondary.get("candidates",[]) or [])
        )
        base_candidates=(
            list(primary.get("base_candidates",[]) or [])
            + list(secondary.get("base_candidates",[]) or [])
        )
        speech_removed=sum(b-a for a,b in merged)

        common={
            "engine":"long_dualview_virtual_v1",
            "long_track_fast":True,
            "source_duration_before":duration,
            "candidates":all_candidates,
            "base_candidates":base_candidates,
            "verification_checks":verification_checks,
            "decisions":decisions,
            "secondary_vad_residual":secondary,
            "extra_fulltrack_triggered":False,
            "extra_fulltrack_passes":0,
            "extra_fulltrack_pass_budget":0,
        }

        if not merged:
            total=time.perf_counter()-t_all
            return {
                **common,
                "verification_scope":"dual_fulltrack_discovery_virtual_no_edits",
                "applied":False,"converged":True,
                "removed_seconds":0.0,"speech_removed_seconds":0.0,
                "join_removed_seconds":0.0,"joint_removed_seconds":0.0,
                "rounds":[{"round":1,"phase":"dual_discovery_same_timeline",
                           "primary_candidate_count":len(primary.get("candidates",[]) or []),
                           "secondary_candidate_count":len(secondary.get("candidates",[]) or [])}],
                "cuts":[],"stages":[],"audio":current,
                "timing_seconds":{
                    "primary_fulltrack":t_primary,
                    "secondary_fulltrack":t_secondary,
                    "base_discovery_wall":t_base_discovery,
                    "primary_verify":t_primary_verify,
                    "secondary_verify":t_secondary_verify,
                    "parallel_discovery":bool(LONG_TRACK_PARALLEL_DISCOVERY),
                    "render":0.0,"join_verify":0.0,"total":total,
                },
            }

        if should_reject_near_all_dense_speech(speech_removed,duration):
            total=time.perf_counter()-t_all
            return {
                **common,
                "verification_scope":"dual_fulltrack_discovery_virtual_near_all_reject",
                "applied":True,"converged":True,
                "reject_all_dense_speech":True,
                "near_all_dense_speech_reject":True,
                "removed_seconds":duration,
                "speech_removed_seconds":speech_removed,
                "join_removed_seconds":0.0,"joint_removed_seconds":0.0,
                "rounds":[],"cuts":[[0.0,duration]],"stages":[],
                "audio":np.empty(0,dtype=np.float32),
                "timing_seconds":{
                    "primary_fulltrack":t_primary,
                    "secondary_fulltrack":t_secondary,
                    "base_discovery_wall":t_base_discovery,
                    "primary_verify":t_primary_verify,
                    "secondary_verify":t_secondary_verify,
                    "parallel_discovery":bool(LONG_TRACK_PARALLEL_DISCOVERY),
                    "render":0.0,"join_verify":0.0,"total":total,
                },
            }

        new_audio,keep,merged2=apply_cuts_crossfade(
            current,merged,SR,xfade=XFADE,min_keep=.5
        )
        if not keep:
            total=time.perf_counter()-t_all
            return {
                **common,
                "verification_scope":"dual_fulltrack_discovery_virtual_all_reject",
                "applied":True,"converged":True,
                "reject_all_dense_speech":True,
                "removed_seconds":duration,"speech_removed_seconds":duration,
                "join_removed_seconds":0.0,"joint_removed_seconds":0.0,
                "rounds":[],"cuts":[[0.0,duration]],"stages":[],
                "audio":np.empty(0,dtype=np.float32),
                "timing_seconds":{
                    "primary_fulltrack":t_primary,
                    "secondary_fulltrack":t_secondary,
                    "base_discovery_wall":t_base_discovery,
                    "primary_verify":t_primary_verify,
                    "secondary_verify":t_secondary_verify,
                    "parallel_discovery":bool(LONG_TRACK_PARALLEL_DISCOVERY),
                    "render":0.0,"join_verify":0.0,"total":total,
                },
            }

        stage={
            "kind":"speech",
            "cuts":merged2,
            "keep":keep,
        }
        t0=time.perf_counter()
        join=self.converge_joins_audio(
            new_audio,merged2,source_duration_before=duration,max_rounds=3
        )
        t_join=time.perf_counter()-t0
        join_removed=float(join.get("removed_seconds",0.0) or 0.0)
        stages=[stage]
        for st in join.get("stages",[]) or []:
            stages.append({
                "kind":"speech_join",
                "cuts":st.get("cuts",[]) or [],
                "keep":st.get("keep",[]) or [],
            })
        final_audio=np.asarray(join.get("audio",new_audio),dtype=np.float32)
        total=time.perf_counter()-t_all
        return {
            **common,
            "verification_scope":"dual_fulltrack_discovery_virtual_local_join",
            "applied":True,
            "converged":bool(join.get("converged",False)),
            "removed_seconds":speech_removed+join_removed,
            "speech_removed_seconds":speech_removed,
            "join_removed_seconds":join_removed,
            "joint_removed_seconds":0.0,
            "rounds":[{
                "round":1,"phase":"dual_discovery_same_timeline",
                "primary_candidate_count":len(primary.get("candidates",[]) or []),
                "secondary_candidate_count":len(secondary.get("candidates",[]) or []),
                "cuts":merged2,
                "join_convergence":{k:v for k,v in join.items() if k!="audio"},
            }],
            "cuts":merged2,"stages":stages,"audio":final_audio,
            "timing_seconds":{
                "primary_fulltrack":t_primary,
                "secondary_fulltrack":t_secondary,
                "base_discovery_wall":t_base_discovery,
                "primary_verify":t_primary_verify,
                "secondary_verify":t_secondary_verify,
                "parallel_discovery":bool(LONG_TRACK_PARALLEL_DISCOVERY),
                "render":0.0,"join_verify":t_join,"total":total,
            },
        }

    def audit_fast_standard_converge(self,path:Path,max_rounds=6):
        """Single full-track standard pass + local join convergence.

        Standard mode discovers dense speech once over the full track, applies
        all accepted cuts together, then rechecks only newly-created joins.
        """
        path=Path(path)
        if LONG_TRACK_FAST_ENABLED:
            try:
                duration=float(probe(path)[0])
            except Exception:
                duration=0.0
            if duration>=LONG_TRACK_FAST_MIN_S:
                return self._audit_long_standard_single_render(path)

        def reject_result(post,round_no=1):
            removed=float(post.get("removed_seconds",0.0))
            return {
                "engine":"base_gpu_small_local_vad_conflict_v4",
                "verification_scope":"dense_speech_whole_track_reject",
                "applied":True,"converged":True,
                "reject_all_dense_speech":True,
                "removed_seconds":removed,
                "speech_removed_seconds":removed,
                "joint_removed_seconds":0.0,
                "join_removed_seconds":0.0,
                "rounds":[{
                    "round":round_no,
                    "phase":"single_fulltrack_discovery",
                    "candidate_count":len(post.get("candidates",[])),
                    "base_candidate_count":len(post.get("base_candidates",[])),
                    "applied":True,
                    "removed_seconds":removed,
                    "cuts":post.get("cuts",[]),
                    "reject_all_dense_speech":True,
                }],
                "cuts":post.get("cuts",[]),
                "candidates":post.get("candidates",[]),
                "verification_checks":post.get("verification_checks",[]),
                "decisions":post.get("decisions",[]),
            }

        if os.environ.get("ASMR_STANDARD_EXHAUSTIVE","").strip()=="1":
            self.log("标准模式: exhaustive 诊断开关已启用")
            rounds=[];speech_removed=0.0;join_removed=0.0
            for ri in range(1,max_rounds+1):
                self.log(f"标准语音过滤 exhaustive 第 {ri} 轮: {path.name}")
                post=self.audit(path,apply=True)
                if post.get("reject_all_dense_speech",False):
                    return reject_result(post,ri)
                rec={"round":ri,
                     "candidate_count":len(post.get("candidates",[])),
                     "base_candidate_count":len(post.get("base_candidates",[])),
                     "applied":bool(post.get("applied",False)),
                     "removed_seconds":float(post.get("removed_seconds",0.0)),
                     "cuts":post.get("cuts",[])}
                rounds.append(rec)
                if not post.get("applied",False):
                    return {"engine":"base_gpu_small_local_vad_conflict_exhaustive_v4",
                            "verification_scope":"fulltrack_repeated",
                            "applied":speech_removed>0 or join_removed>0,
                            "converged":True,
                            "removed_seconds":speech_removed+join_removed,
                            "speech_removed_seconds":speech_removed,
                            "joint_removed_seconds":0.0,
                            "join_removed_seconds":join_removed,
                            "rounds":rounds,"cuts":[]}
                speech_removed+=float(post.get("removed_seconds",0.0))
                join=self.converge_joins(
                    path,post.get("cuts",[]),post.get("source_duration_before"),
                    max_rounds=3
                )
                rec["join_convergence"]=join
                join_removed+=float(join.get("removed_seconds",0.0))
                if not join.get("converged",False):
                    break
            final=self.audit(path,apply=False)
            if final.get("reject_all_dense_speech",False):
                return reject_result(final,max_rounds+1)
            converged=not bool(final.get("candidates",[]))
            rounds.append({"round":max_rounds+1,"verification_only":True,
                           "candidate_count":len(final.get("candidates",[])),
                           "base_candidate_count":len(final.get("base_candidates",[])),
                           "candidates":final.get("candidates",[])})
            return {"engine":"base_gpu_small_local_vad_conflict_exhaustive_v4",
                    "verification_scope":"fulltrack_repeated",
                    "applied":speech_removed>0 or join_removed>0,
                    "converged":converged,
                    "removed_seconds":speech_removed+join_removed,
                    "speech_removed_seconds":speech_removed,
                    "joint_removed_seconds":0.0,
                    "join_removed_seconds":join_removed,
                    "rounds":rounds,"cuts":[]}

        self.log(f"标准极速语音过滤: 单次整轨发现 + 局部接缝复核: {path.name}")
        post=self.audit(path,apply=True)
        if post.get("reject_all_dense_speech",False):
            return reject_result(post)

        rec={"round":1,"phase":"single_fulltrack_discovery",
             "candidate_count":len(post.get("candidates",[])),
             "base_candidate_count":len(post.get("base_candidates",[])),
             "applied":bool(post.get("applied",False)),
             "removed_seconds":float(post.get("removed_seconds",0.0)),
             "cuts":post.get("cuts",[]),
             "verification_checks":post.get("verification_checks",[]),
             "decisions":post.get("decisions",[])}
        rounds=[rec]
        speech_removed=float(post.get("removed_seconds",0.0))
        if not post.get("applied",False):
            # The independent CPU residual view must itself converge. A single
            # residual pass left verified speech in both a historical regression final FLACs.
            secondary=self.converge_secondary_vad_residual(path)
            for pidx,prec0 in enumerate(secondary.get("passes",[]) or [],start=2):
                prec=dict(prec0)
                prec["round"]=pidx
                prec["phase"]="secondary_cpu_residual_"+str(
                    prec.get("phase","converge")
                )
                rounds.append(prec)

            if secondary.get("reject_all_dense_speech",False):
                duration=float(secondary.get("source_duration_before",0.0) or 0.0)
                return {
                    "engine":"base_gpu_small_local_cpu_residual_v9",
                    "verification_scope":"single_fulltrack_plus_secondary_cpu_residual_converge_reject",
                    "applied":True,"converged":True,
                    "reject_all_dense_speech":True,
                    "removed_seconds":duration,
                    "speech_removed_seconds":duration,
                    "joint_removed_seconds":0.0,
                    "join_removed_seconds":float(
                        secondary.get("join_removed_seconds",0.0)
                    ),
                    "rounds":rounds,"cuts":[],
                    "verification_checks":(
                        list(post.get("verification_checks",[]) or [])
                        + list(secondary.get("verification_checks",[]) or [])
                    ),
                    "candidates":secondary.get("candidates",[]),
                    "decisions":secondary.get("decisions",[]),
                    "secondary_vad_residual":secondary,
                }

            if secondary.get("applied",False):
                sec_speech=float(secondary.get("speech_removed_seconds",0.0))
                sec_join_removed=float(secondary.get("join_removed_seconds",0.0))
                total_removed=float(secondary.get("removed_seconds",0.0))
                source_before=float(secondary.get("source_duration_before",0.0) or 0.0)
                converged=bool(secondary.get("converged",False))
                near_all=bool(
                    converged and source_before>0 and
                    should_reject_near_all_dense_speech(total_removed,source_before)
                )
                return {
                    "engine":"base_gpu_small_local_cpu_residual_v9",
                    "verification_scope":"single_fulltrack_plus_secondary_cpu_residual_converge",
                    "applied":True,"converged":converged,
                    "reject_all_dense_speech":near_all,
                    "near_all_dense_speech_reject":near_all,
                    "near_all_dense_speech_ratio":(
                        total_removed/max(source_before,1e-9) if source_before>0 else 0.0
                    ),
                    "removed_seconds":source_before if near_all else total_removed,
                    "speech_removed_seconds":sec_speech,
                    "joint_removed_seconds":0.0,
                    "join_removed_seconds":sec_join_removed,
                    "rounds":rounds,"cuts":[],
                    "verification_checks":(
                        list(post.get("verification_checks",[]) or [])
                        + list(secondary.get("verification_checks",[]) or [])
                    ),
                    "candidates":secondary.get("candidates",[]),
                    "decisions":secondary.get("decisions",[]),
                    "secondary_vad_residual":secondary,
                    "extra_fulltrack_triggered":False,
                    "extra_fulltrack_trigger_ratio":0.0,
                    "extra_fulltrack_trigger_candidate_count":0,
                    "extra_fulltrack_passes":0,
                    "extra_fulltrack_pass_budget":0,
                }

            self.log(f"标准极速语音过滤通过: {path.name}")
            return {
                "engine":"base_gpu_small_local_cpu_residual_v9",
                "verification_scope":"single_fulltrack_plus_secondary_cpu_residual_converged_no_edits",
                "applied":False,"converged":bool(secondary.get("converged",True)),
                "removed_seconds":0.0,
                "speech_removed_seconds":0.0,
                "joint_removed_seconds":0.0,
                "join_removed_seconds":0.0,
                "rounds":rounds,"cuts":[],
                "verification_checks":(
                    list(post.get("verification_checks",[]) or [])
                    + list(secondary.get("verification_checks",[]) or [])
                ),
                "candidates":[],
                "secondary_vad_residual":secondary,
            }

        join=self.converge_joins(
            path,post.get("cuts",[]),post.get("source_duration_before"),
            max_rounds=3
        )
        rec["join_convergence"]=join
        join_removed=float(join.get("removed_seconds",0.0))
        converged=bool(join.get("converged",False))

        verification_checks=list(post.get("verification_checks",[]) or [])
        all_candidates=list(post.get("candidates",[]) or [])
        all_decisions=list(post.get("decisions",[]) or [])
        source_before=float(post.get("source_duration_before",0.0) or 0.0)
        trigger_ratio=(speech_removed/max(source_before,1e-9)) if source_before>0 else 0.0
        # Heavy speech is precisely the case where local join convergence can
        # fail: every cut can expose another sentence. Do not require the local
        # join pass to converge before allowing another authoritative full-track
        # Base+Small scan. Final convergence is still decided by a whole-track
        # verification pass, so this changes scheduling, not deletion authority.
        extra_fulltrack_triggered=bool(
            should_run_extra_standard_fulltrack(
                speech_removed,source_before,len(post.get("candidates",[]) or [])
            )
        )

        extra_fulltrack_passes=0
        initial_extra_fulltrack_pass_budget=(
            standard_extra_fulltrack_pass_budget(
                len(post.get("candidates",[]) or []),trigger_ratio
            )
            if extra_fulltrack_triggered else 0
        )
        # A pass that still finds verified dense speech should never fail merely
        # because the initial scheduling estimate was too small. Continue to the
        # existing hard cap; every extra edit still requires the same Base->Small
        # authority. A no-edit pass exits immediately, so ordinary files do not
        # pay for all six rounds.
        extra_fulltrack_pass_budget=(
            STD_FAST_EXTRA_FULLTRACK_MAX_EXTRA_PASSES_HARD
            if extra_fulltrack_triggered else 0
        )
        if extra_fulltrack_triggered:
            self.log(
                f"标准模式自适应复扫: 首轮讲话删除 {trigger_ratio:.1%}，"
                f"确认候选 {len(post.get('candidates',[]) or [])} 个；"
                f"初始预算 {initial_extra_fulltrack_pass_budget} 轮，"
                f"若仍有确认讲话则最多延长到 {extra_fulltrack_pass_budget} 轮"
            )
            for extra_idx in range(1,extra_fulltrack_pass_budget+1):
                full_round=1+extra_idx
                postx=self.audit(path,apply=True)
                extra_fulltrack_passes=extra_idx
                verification_checks.extend(postx.get("verification_checks",[]) or [])
                all_candidates.extend(postx.get("candidates",[]) or [])
                all_decisions.extend(postx.get("decisions",[]) or [])
                extra_speech=float(postx.get("removed_seconds",0.0))
                recx={
                    "round":full_round,
                    "phase":"adaptive_extra_fulltrack",
                    "candidate_count":len(postx.get("candidates",[])),
                    "base_candidate_count":len(postx.get("base_candidates",[])),
                    "applied":bool(postx.get("applied",False)),
                    "removed_seconds":extra_speech,
                    "cuts":postx.get("cuts",[]),
                    "verification_checks":postx.get("verification_checks",[]),
                    "decisions":postx.get("decisions",[]),
                }
                rounds.append(recx)

                if postx.get("reject_all_dense_speech",False):
                    speech_removed+=extra_speech
                    return {
                        "engine":"base_gpu_small_local_vad_conflict_v5",
                        "verification_scope":"adaptive_fulltrack_until_converged",
                        "applied":True,"converged":True,
                        "reject_all_dense_speech":True,
                        "removed_seconds":speech_removed+join_removed,
                        "speech_removed_seconds":speech_removed,
                        "joint_removed_seconds":0.0,
                        "join_removed_seconds":join_removed,
                        "rounds":rounds,"cuts":postx.get("cuts",[]),
                        "verification_checks":verification_checks,
                        "candidates":all_candidates,
                        "decisions":all_decisions,
                        "extra_fulltrack_triggered":True,
                        "extra_fulltrack_trigger_ratio":trigger_ratio,
                        "extra_fulltrack_trigger_candidate_count":len(post.get("candidates",[]) or []),
                        "extra_fulltrack_passes":extra_fulltrack_passes,
                        "extra_fulltrack_pass_budget":extra_fulltrack_pass_budget,
                    }

                if not postx.get("applied",False):
                    converged=True
                    break

                speech_removed+=extra_speech
                joinx=self.converge_joins(
                    path,postx.get("cuts",[]),postx.get("source_duration_before"),
                    max_rounds=3
                )
                recx["join_convergence"]=joinx
                join_removed+=float(joinx.get("removed_seconds",0.0))
                converged=bool(joinx.get("converged",False))
                # A non-converged local join on a speech-heavy file is not a
                # terminal failure. Continue to the next whole-track scan; it
                # sees a broader context and can absorb speech exposed by the
                # previous edits. The safety cap + final verification below
                # still prevent falsely marking an unfinished file complete.
            else:
                # We consumed the safety cap with edits on every pass. Do one
                # final verification-only scan so "converged" means no verified
                # dense-speech candidate remains, rather than merely "hit cap".
                final_verify=self.audit(path,apply=False)
                verification_checks.extend(final_verify.get("verification_checks",[]) or [])
                remaining=list(final_verify.get("candidates",[]) or [])
                rounds.append({
                    "round":2+extra_fulltrack_pass_budget,
                    "phase":"adaptive_final_verification",
                    "verification_only":True,
                    "candidate_count":len(remaining),
                    "base_candidate_count":len(final_verify.get("base_candidates",[])),
                    "candidates":remaining,
                    "verification_checks":final_verify.get("verification_checks",[]),
                })
                converged=not bool(remaining)

        # Dense-speech convergence is not the final speech authority anymore:
        # the independent CPU-int8 VAD view found human-confirmed short
        # residuals, and one residual pass still left verified speech in both
        # a historical regression final FLACs.  Converge this independent view too.
        final_secondary=None
        if converged:
            final_secondary=self.converge_secondary_vad_residual(path)
            for prec0 in final_secondary.get("passes",[]) or []:
                prec=dict(prec0)
                prec["round"]=len(rounds)+1
                prec["phase"]="final_"+str(
                    prec.get("phase","secondary_cpu_residual_converge")
                )
                rounds.append(prec)
            verification_checks.extend(final_secondary.get("verification_checks",[]) or [])
            all_candidates.extend(final_secondary.get("candidates",[]) or [])
            all_decisions.extend(final_secondary.get("decisions",[]) or [])

            if final_secondary.get("reject_all_dense_speech",False):
                self.log(f"标准模式最终残留审计整轨丢弃: {path.name}")
                return {
                    "engine":"base_gpu_small_local_cpu_residual_v9",
                    "verification_scope":"adaptive_fulltrack_plus_final_cpu_residual_converge_reject",
                    "applied":True,"converged":True,
                    "reject_all_dense_speech":True,
                    "removed_seconds":source_before,
                    "speech_removed_seconds":max(0.0,source_before-join_removed),
                    "joint_removed_seconds":0.0,
                    "join_removed_seconds":join_removed,
                    "rounds":rounds,"cuts":[[0.0,source_before]],
                    "verification_checks":verification_checks,
                    "candidates":all_candidates,
                    "decisions":all_decisions,
                    "secondary_vad_residual":final_secondary,
                    "extra_fulltrack_triggered":extra_fulltrack_triggered,
                    "extra_fulltrack_trigger_ratio":trigger_ratio,
                    "extra_fulltrack_trigger_candidate_count":len(post.get("candidates",[]) or []),
                    "extra_fulltrack_passes":extra_fulltrack_passes,
                    "extra_fulltrack_pass_budget":extra_fulltrack_pass_budget,
                }

            if final_secondary.get("applied",False):
                speech_removed+=float(
                    final_secondary.get("speech_removed_seconds",0.0)
                )
                join_removed+=float(
                    final_secondary.get("join_removed_seconds",0.0)
                )
            converged=bool(final_secondary.get("converged",False))

        confirmed_removed=speech_removed+join_removed
        collapse_ratio=(confirmed_removed/max(source_before,1e-9)) if source_before>0 else 0.0
        near_all_dense=bool(
            converged and
            should_reject_near_all_dense_speech(confirmed_removed,source_before)
        )
        if near_all_dense:
            self.log(
                f"标准模式整轨丢弃: {path.name} 确认讲话删除占比 {collapse_ratio:.1%}，"
                "剩余有效内容过少"
            )
            return {
                "engine":"base_gpu_small_local_cpu_residual_v9",
                "verification_scope":"adaptive_fulltrack_plus_final_cpu_residual_converge_near_all_reject",
                "applied":True,"converged":True,
                "reject_all_dense_speech":True,
                "near_all_dense_speech_reject":True,
                "near_all_dense_speech_ratio":collapse_ratio,
                "near_all_dense_speech_threshold":STD_NEAR_ALL_DENSE_SPEECH_REJECT_RATIO,
                "removed_seconds":source_before,
                "speech_removed_seconds":speech_removed,
                "joint_removed_seconds":0.0,
                "join_removed_seconds":join_removed,
                "rounds":rounds,"cuts":[[0.0,source_before]],
                "verification_checks":verification_checks,
                "candidates":all_candidates,
                "decisions":all_decisions,
                "extra_fulltrack_triggered":extra_fulltrack_triggered,
                "extra_fulltrack_trigger_ratio":trigger_ratio,
                "extra_fulltrack_trigger_candidate_count":len(post.get("candidates",[]) or []),
                "extra_fulltrack_passes":extra_fulltrack_passes,
                "extra_fulltrack_pass_budget":extra_fulltrack_pass_budget,
                "secondary_vad_residual":final_secondary}

        if converged:
            nfull=1+extra_fulltrack_passes if extra_fulltrack_triggered else 1
            self.log(f"标准极速语音过滤收敛: {path.name}（整轨共 {nfull} 轮）")
        return {"engine":"base_gpu_small_local_cpu_residual_v9",
                "verification_scope":(
                    "adaptive_fulltrack_plus_final_cpu_residual_converge"
                    if final_secondary is not None else
                    "adaptive_fulltrack_until_converged"
                ),
                "applied":True,
                "converged":converged,
                "removed_seconds":speech_removed+join_removed,
                "speech_removed_seconds":speech_removed,
                "joint_removed_seconds":0.0,
                "join_removed_seconds":join_removed,
                "rounds":rounds,"cuts":[],
                "verification_checks":verification_checks,
                "candidates":all_candidates,
                "decisions":all_decisions,
                "extra_fulltrack_triggered":extra_fulltrack_triggered,
                "extra_fulltrack_trigger_ratio":trigger_ratio,
                "extra_fulltrack_trigger_candidate_count":len(post.get("candidates",[]) or []),
                "extra_fulltrack_passes":extra_fulltrack_passes,
                "extra_fulltrack_pass_budget":extra_fulltrack_pass_budget,
                "secondary_vad_residual":final_secondary}

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--dry-run",action="store_true")
    args=ap.parse_args()
    a=PostAuditor(print)
    r=a.audit(Path(args.path),apply=not args.dry_run)
    print(json.dumps({k:v for k,v in r.items() if k not in ("words","word_groups")},ensure_ascii=False,indent=2))
