from __future__ import annotations
import json, math, os, subprocess, sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor, ClapConfig, ClapModel
from huggingface_hub import hf_hub_download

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

MODEL_ID = "laion/clap-htsat-unfused"
ROOT = Path(__file__).resolve().parent
def _model_root():
    env=os.environ.get("ASMR_MODEL_ROOT")
    if env and Path(env).is_dir():
        return Path(env).resolve()
    return ROOT / "models"
LOCAL_MODEL = _model_root() / "clap_htsat_unfused"
MODEL_REF = str(LOCAL_MODEL) if (LOCAL_MODEL / "config.json").is_file() else MODEL_ID
MODEL_WEIGHT = (
    LOCAL_MODEL / "pytorch_model.bin"
    if (LOCAL_MODEL / "pytorch_model.bin").is_file()
    else Path(hf_hub_download(MODEL_ID, "pytorch_model.bin", local_files_only=True))
)
REFERENCE_BANK = Path(__file__).with_name("clap_reference_bank.npz")
SR = 48000
WIN = 10.0
INITIAL_WINDOWS = 8
EXTRA_WINDOWS = 8
BATCH_WINDOWS = 16
DENSE_STEP = 10.0
REFINE_STEP = 5.0
SUBSTANTIVE_MARGIN_MIN = 0.05
SUBSTANTIVE_TARGET_MIN = 0.20
NON_TARGET_GAP_MIN = 90.0
TRAILING_CONTEXT = 30.0
MIN_TARGET_GAP_CUT = 30.0
# Standard-mode shorter gaps are not deleted by CLAP alone. They are emitted
# as candidates and require a second ASMR-SED no-Mouth confirmation in the
# parent pipeline before becoming destructive cuts.
SHORT_GAP_MIN = 45.0
SHORT_GAP_MIN_CUT = 20.0
# Long non-target lead-ins need their own rule because pairwise gap detection
# only sees spaces *between* target anchors. Require a stable target cluster,
# then keep a few seconds before the first substantive anchor.
PREFIX_NON_TARGET_MIN = 45.0
PREFIX_TARGET_CONTEXT = 5.0
PREFIX_CONFIRM_WITHIN = 30.0
HARD_NEGATIVE_MARGIN_MIN = 0.15
# A hard negative may share surface texture (e.g. carbonated/ear-pick sounds)
# with true ear licking. Strong direct positive evidence can override that
# similarity, but only when it is both acoustically strong and non-speech.
STRONG_POSITIVE_REF_MARGIN = 0.20
STRONG_POSITIVE_TARGET_MIN = 0.35
STRONG_POSITIVE_SPEECH_MAX = 0.15
# Strong-positive is a hard-negative escape hatch, not a generic wet-mouth
# bypass. Require direct ear-licking text evidence so fellatio / ordinary
# mouth-sound tracks cannot pass solely because `wet mouth sounds` is high.
STRONG_POSITIVE_EAR_MIN = 0.15
STRONG_POSITIVE_INITIAL_HITS = 2
STRONG_POSITIVE_EXTENDED_HITS = 2

# Broader product target: continuous wet/oily rubbing and ordinary close-up
# mouth sounds are useful too. Ear specificity remains diagnostic, but broad
# acceptance needs low speech plus an independent fine continuity check.
BROAD_TEXTURE_TARGET_MIN = 0.50
# Search seeds are intentionally looser than final acceptance.  Fixed distributed
# CLAP grids can shift after a small upstream cut; a near-positive, low-speech
# row should trigger local 5 s refinement, but cannot itself authorize KEEP.
BROAD_TEXTURE_SEED_TARGET_MIN = 0.25
BROAD_TEXTURE_SPEECH_MAX = 0.25
BROAD_TEXTURE_REGION_S = 15.0
BROAD_TEXTURE_CLAP_STEP_S = 2.5
BROAD_TEXTURE_FINE_STEP_S = 0.5
BROAD_CONT_FRAME_S = 0.25

def _aligned_grid_starts(start: float, end: float, step: float, max_start: float) -> list[float]:
    """Return an absolute-time phase-locked scan grid within [start, end]."""
    st=math.ceil((float(start)-1e-9)/float(step))*float(step)
    out=[]
    while st <= float(end)+1e-6:
        out.append(max(0.0,min(float(max_start),st)))
        st += float(step)
    return list(dict.fromkeys(round(x,3) for x in out))
BROAD_CONT_LOW_RATIO = 0.12
BROAD_CONT_MAX_LOW_FRAC = 0.45
BROAD_CONT_MAX_LOW_RUN_S = 1.50
BROAD_CONT_MIN_Q90 = 1e-5
BROAD_CONT_ENV_FRAME_S = 0.05
BROAD_CONT_ENV_CV_MIN = 0.90
BROAD_CONT_ENV_MED_Q90_MAX = 0.45

AGGR_NON_TARGET_GAP_MIN = 45.0
AGGR_TRAILING_CONTEXT = 15.0
AGGR_MIN_TARGET_GAP_CUT = 15.0

LABELS = [
    "ear licking ASMR close to the microphone",
    "wet mouth sounds ASMR",
    "mouth sounds close to the microphone",
    "Japanese spoken voice",
    "whispered speech",
    "breathing and moaning",
    "silence or very quiet background",
    "background music",
]
TARGET_IDX = (0, 1, 2)
SPEECH_IDX = (3, 4)

# Independent subtype head.  It does not alter the main LABELS softmax, so
# existing target/speech calibration stays stable.
SUBTYPE_LABELS = [
    "ear licking ASMR",
    "wet mouth sounds ASMR",
    "oily wet skin rubbing massage ASMR",
    "wet rubbing ASMR",
    "carbonated fizzy liquid ASMR",
    "ear cleaning and ear picking ASMR",
]
SUBTYPE_ALLOWED = (
    "ear licking ASMR",
    "wet mouth sounds ASMR",
    "oily wet skin rubbing massage ASMR",
    "wet rubbing ASMR",
)
SUBTYPE_BLOCKED = (
    "carbonated fizzy liquid ASMR",
    "ear cleaning and ear picking ASMR",
)
TARGET_NAME_HINTS = (
    "耳舐", "耳舐め", "耳なめ", "みみなめ", "耳舔", "舔耳", "舐め",
    "lick", "licking", "mouth sound", "mouthsound",
)


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def probe_duration(path: Path) -> float:
    q = run_hidden(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=nw=1:nk=1", str(path),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True,
    )
    return float(q.stdout.strip())


def decode_full(path: Path) -> np.ndarray:
    """Decode one source once for all CLAP windows in this worker."""
    q = run_hidden(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    )
    return np.frombuffer(q.stdout, dtype=np.float32).copy()


def decode_window(path: Path, start: float, track_audio: np.ndarray | None = None) -> np.ndarray:
    need = int(SR * WIN)
    if track_audio is not None:
        a=max(0,int(round(max(0.0,start)*SR)))
        x=track_audio[a:a+need]
        if len(x)<need:
            x=np.pad(x,(0,need-len(x)))
        return np.ascontiguousarray(x,dtype=np.float32)
    q = run_hidden(
        [
            "ffmpeg", "-v", "error", "-ss", f"{max(0.0, start):.3f}",
            "-i", str(path), "-t", f"{WIN:.3f}", "-ac", "1", "-ar", str(SR),
            "-f", "f32le", "pipe:1",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    )
    x = np.frombuffer(q.stdout, dtype=np.float32).copy()
    if len(x) < need:
        x = np.pad(x, (0, need - len(x)))
    return x


def distributed_starts(duration: float, n: int, phase: float = 0.0) -> list[float]:
    if duration <= WIN:
        return [0.0]
    lo = min(max(0.0, duration * 0.05), max(0.0, duration - WIN))
    hi = max(lo, min(duration - WIN, duration * 0.95 - WIN))
    if n <= 1:
        return [(lo + hi) / 2]
    base = np.linspace(lo, hi, n)
    if phase:
        step = (hi - lo) / (n - 1)
        base = np.clip(base + phase * step, 0, max(0.0, duration - WIN))
    out, seen = [], set()
    for value in base:
        key = round(float(value), 3)
        if key not in seen:
            seen.add(key)
            out.append(float(value))
    return out


class ClapGate:
    def __init__(self):
        if not MODEL_WEIGHT.exists():
            raise FileNotFoundError(f"CLAP weight missing: {MODEL_WEIGHT}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in CLAP worker environment")
        self.device = torch.device("cuda")
        log("CLAP gate: loading processor/model on CUDA")
        self.processor = AutoProcessor.from_pretrained(MODEL_REF, local_files_only=True)
        config = ClapConfig.from_pretrained(MODEL_REF, local_files_only=True)
        model = ClapModel(config)
        state = torch.load(MODEL_WEIGHT, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"CLAP state mismatch: missing={len(missing)} unexpected={len(unexpected)}"
            )
        self.model = model.to(self.device).eval()

        # LABELS are constant for the lifetime of this worker.  ClapModel.forward
        # would otherwise rerun the text transformer for every 8 audio windows.
        # Precompute the normalized text embeddings once and reuse the exact
        # cosine/logit-scale formula from ClapModel.forward.
        text_inp=self.processor(text=LABELS,return_tensors="pt",padding=True)
        text_inp={
            key:value.to(self.device) if hasattr(value,"to") else value
            for key,value in text_inp.items()
        }
        with torch.inference_mode():
            text_out=self.model.text_model(
                input_ids=text_inp.get("input_ids"),
                attention_mask=text_inp.get("attention_mask"),
                position_ids=text_inp.get("position_ids"),
                return_dict=True,
            )
            text_emb=self.model.text_projection(text_out.pooler_output).float()
            self.text_embeds=torch.nn.functional.normalize(text_emb,dim=-1)

            subtype_inp=self.processor(text=SUBTYPE_LABELS,return_tensors="pt",padding=True)
            subtype_inp={
                key:value.to(self.device) if hasattr(value,"to") else value
                for key,value in subtype_inp.items()
            }
            subtype_out=self.model.text_model(
                input_ids=subtype_inp.get("input_ids"),
                attention_mask=subtype_inp.get("attention_mask"),
                position_ids=subtype_inp.get("position_ids"),
                return_dict=True,
            )
            subtype_emb=self.model.text_projection(subtype_out.pooler_output).float()
            self.subtype_text_embeds=torch.nn.functional.normalize(subtype_emb,dim=-1)
            self.audio_logit_scale=self.model.logit_scale_a.exp().detach().float()
        self.reference_enabled = REFERENCE_BANK.exists()
        if self.reference_enabled:
            bank = np.load(REFERENCE_BANK)
            self.pos_centroid = bank["pos_centroid"].astype(np.float32)
            self.neg_centroid = bank["neg_centroid"].astype(np.float32)
            self.pos_centroid /= np.linalg.norm(self.pos_centroid) + 1e-9
            self.neg_centroid /= np.linalg.norm(self.neg_centroid) + 1e-9
            if "hard_neg_centroids" in bank.files:
                self.hard_neg_centroids = bank["hard_neg_centroids"].astype(np.float32)
                if self.hard_neg_centroids.ndim == 1:
                    self.hard_neg_centroids = self.hard_neg_centroids[None, :]
                if len(self.hard_neg_centroids):
                    self.hard_neg_centroids /= (
                        np.linalg.norm(self.hard_neg_centroids, axis=1, keepdims=True) + 1e-9
                    )
            else:
                self.hard_neg_centroids = np.zeros((0, len(self.pos_centroid)), np.float32)
            self.hard_negative_enabled = bool(len(self.hard_neg_centroids))
            log(
                "CLAP gate: reference bank loaded"
                + (f" + {len(self.hard_neg_centroids)} hard-negative prototype(s)"
                   if self.hard_negative_enabled else "")
            )
        else:
            self.pos_centroid = None
            self.neg_centroid = None
            self.hard_neg_centroids = np.zeros((0, 512), np.float32)
            self.hard_negative_enabled = False
            log("CLAP gate: reference bank missing; zero-shot fallback")
        log("CLAP gate: ready")

    def score_many(self, path: Path, starts: list[float], track_audio: np.ndarray | None = None) -> list[dict]:
        rows = []
        for base in range(0, len(starts), BATCH_WINDOWS):
            ss = starts[base : base + BATCH_WINDOWS]
            audio = [decode_window(path, st, track_audio=track_audio) for st in ss]
            inp = self.processor(
                audio=audio,
                sampling_rate=SR,
                return_tensors="pt",
                padding=True,
            )
            inp = {
                key: value.to(self.device) if hasattr(value, "to") else value
                for key, value in inp.items()
            }
            with torch.inference_mode():
                audio_out=self.model.audio_model(
                    input_features=inp.get("input_features"),
                    is_longer=inp.get("is_longer"),
                    return_dict=True,
                )
                audio_emb=self.model.audio_projection(audio_out.pooler_output).float()
                audio_emb=torch.nn.functional.normalize(audio_emb,dim=-1)
                logits=audio_emb @ self.text_embeds.t() * self.audio_logit_scale
                probs=logits.softmax(-1).cpu().numpy()
                subtype_logits=audio_emb @ self.subtype_text_embeds.t() * self.audio_logit_scale
                subtype_probs=subtype_logits.softmax(-1).cpu().numpy()
                emb=audio_emb.cpu().numpy()
            for st, pr, spr, ev in zip(ss, probs, subtype_probs, emb):
                target = float(max(pr[i] for i in TARGET_IDX))
                speech = float(max(pr[i] for i in SPEECH_IDX))
                margin = None
                hard_negative_margin = None
                hard_negative_similarity = None
                if self.reference_enabled:
                    pos_similarity = float(ev @ self.pos_centroid)
                    margin = float(pos_similarity - ev @ self.neg_centroid)
                    if self.hard_negative_enabled:
                        hard_negative_similarity = float(
                            np.max(self.hard_neg_centroids @ ev)
                        )
                        hard_negative_margin = float(
                            pos_similarity - hard_negative_similarity
                        )
                rows.append(
                    {
                        "start": float(st),
                        "target_score": target,
                        "speech_score": speech,
                        "target_vs_speech": target / (speech + 1e-9),
                        "reference_margin": margin,
                        "hard_negative_margin": hard_negative_margin,
                        "hard_negative_similarity": hard_negative_similarity,
                        "scores": {
                            label: float(value) for label, value in zip(LABELS, pr)
                        },
                        "subtype_scores": {
                            label: float(value) for label, value in zip(SUBTYPE_LABELS, spr)
                        },
                    }
                )
        return rows

    @staticmethod
    def summarize(rows: list[dict]) -> dict:
        target = np.asarray([r["target_score"] for r in rows], dtype=np.float64)
        speech = np.asarray([r["speech_score"] for r in rows], dtype=np.float64)
        summary = {
            "max_score": float(target.max()),
            "mean_score": float(target.mean()),
            "median_score": float(np.median(target)),
            "speech_mean": float(speech.mean()),
            "target_hits_ge_0_5": int(np.sum(target >= 0.5)),
        }
        margins = [r.get("reference_margin") for r in rows]
        if margins and all(x is not None for x in margins):
            ref = np.asarray(margins, dtype=np.float64)
            ear = np.asarray([
                float(r.get("scores", {}).get(
                    "ear licking ASMR close to the microphone", 0.0
                ))
                for r in rows
            ], dtype=np.float64)
            strong = (
                (ref >= STRONG_POSITIVE_REF_MARGIN)
                & (target >= STRONG_POSITIVE_TARGET_MIN)
                & (speech <= STRONG_POSITIVE_SPEECH_MAX)
                & (ear >= STRONG_POSITIVE_EAR_MIN)
            )
            summary.update({
                "reference_margin_median": float(np.median(ref)),
                "reference_margin_max": float(ref.max()),
                "reference_hits_ge_0_05": int(np.sum(ref >= 0.05)),
                "reference_hits_ge_0_10": int(np.sum(ref >= 0.10)),
                "strong_positive_hits": int(np.sum(strong)),
                "strong_positive_ref_margin": STRONG_POSITIVE_REF_MARGIN,
                "strong_positive_target_min": STRONG_POSITIVE_TARGET_MIN,
                "strong_positive_speech_max": STRONG_POSITIVE_SPEECH_MAX,
                "strong_positive_ear_min": STRONG_POSITIVE_EAR_MIN,
            })
            hard = [r.get("hard_negative_margin") for r in rows]
            if hard and all(x is not None for x in hard):
                hm = np.asarray(hard, dtype=np.float64)
                specific = hm >= HARD_NEGATIVE_MARGIN_MIN
                summary.update({
                    "hard_negative_margin_median": float(np.median(hm)),
                    "hard_negative_margin_min": float(hm.min()),
                    "hard_negative_margin_max": float(hm.max()),
                    "specific_hits_ge_0_05": int(np.sum((ref >= 0.05) & specific)),
                    "specific_hits_ge_0_10": int(np.sum((ref >= 0.10) & specific)),
                    "hard_negative_margin_required": HARD_NEGATIVE_MARGIN_MIN,
                })
            else:
                summary.update({
                    "specific_hits_ge_0_05": int(np.sum(ref >= 0.05)),
                    "specific_hits_ge_0_10": int(np.sum(ref >= 0.10)),
                })
        return summary

    @staticmethod
    def positive(summary: dict) -> bool:
        return (
            summary["target_hits_ge_0_5"] >= 2
            or summary["median_score"] >= 0.20
            or summary["max_score"] >= 0.80
        )

    @staticmethod
    def confidently_negative(summary: dict) -> bool:
        return (
            summary["target_hits_ge_0_5"] <= 1
            and summary["median_score"] < 0.12
            and summary["max_score"] < 0.75
            and summary["speech_mean"] > 0.55
        )

    @staticmethod
    def strong_positive_row(row: dict) -> bool:
        margin = row.get("reference_margin")
        ear_score = float(
            row.get("scores", {}).get(
                "ear licking ASMR close to the microphone", 0.0
            )
        )
        return (
            margin is not None
            and margin >= STRONG_POSITIVE_REF_MARGIN
            and row.get("target_score", 0.0) >= STRONG_POSITIVE_TARGET_MIN
            and row.get("speech_score", 1.0) <= STRONG_POSITIVE_SPEECH_MAX
            and ear_score >= STRONG_POSITIVE_EAR_MIN
        )

    @staticmethod
    def subtype_summary(row: dict) -> dict:
        scores=row.get("subtype_scores",{}) or {}
        allowed=max((float(scores.get(k,0.0)) for k in SUBTYPE_ALLOWED),default=0.0)
        blocked=max((float(scores.get(k,0.0)) for k in SUBTYPE_BLOCKED),default=0.0)
        return {
            "allowed_max":allowed,
            "blocked_max":blocked,
            "allowed_minus_blocked":allowed-blocked,
            "winner":max(scores,key=scores.get) if scores else "",
        }

    @staticmethod
    def broad_texture_row(row: dict) -> bool:
        return (
            float(row.get("target_score", 0.0)) >= BROAD_TEXTURE_TARGET_MIN
            and float(row.get("speech_score", 1.0)) <= BROAD_TEXTURE_SPEECH_MAX
        )

    @staticmethod
    def broad_texture_seed_row(row: dict) -> bool:
        """Loose search trigger only; final broad_texture_row stays strict."""
        return (
            float(row.get("target_score", 0.0)) >= BROAD_TEXTURE_SEED_TARGET_MIN
            and float(row.get("speech_score", 1.0)) <= BROAD_TEXTURE_SPEECH_MAX
        )

    @staticmethod
    def continuity_metrics(audio: np.ndarray) -> dict:
        frame=max(1,int(round(BROAD_CONT_FRAME_S*SR)))
        vals=[]
        for i in range(0,max(0,len(audio)-frame+1),frame):
            y=audio[i:i+frame]
            vals.append(float(np.sqrt(np.mean(y*y)+1e-12)))
        if not vals:
            return {
                "q90_rms":0.0,
                "low_fraction":1.0,
                "longest_low_run_s":float(len(audio)/SR),
                "frames":0,
                "passed":False,
            }
        arr=np.asarray(vals,dtype=np.float64)
        q90=float(np.quantile(arr,0.90))
        low=arr <= max(1e-9,q90*BROAD_CONT_LOW_RATIO)
        longest=cur=0
        for flag in low:
            cur=cur+1 if bool(flag) else 0
            longest=max(longest,cur)
        low_frac=float(np.mean(low))
        longest_s=float(longest*BROAD_CONT_FRAME_S)

        # Tactile wet/oily/mouth ASMR is locally modulated rather than a
        # stationary liquid/noise bed.  A 50 ms envelope separates the known
        # carbonated/ear-cleaning hard negative from confirmed licking/oil/mouth
        # examples without changing the semantic CLAP head.
        env_frame=max(1,int(round(BROAD_CONT_ENV_FRAME_S*SR)))
        env=[]
        for i in range(0,max(0,len(audio)-env_frame+1),env_frame):
            y=audio[i:i+env_frame]
            env.append(float(np.sqrt(np.mean(y*y)+1e-12)))
        env_arr=np.asarray(env,dtype=np.float64)
        if len(env_arr):
            env_q90=float(np.quantile(env_arr,0.90))
            env_med=float(np.median(env_arr))
            env_cv=float(np.std(env_arr)/(np.mean(env_arr)+1e-9))
            env_med_q90=float(env_med/(env_q90+1e-9))
        else:
            env_q90=env_med=env_cv=0.0
            env_med_q90=1.0

        passed=(
            q90>=BROAD_CONT_MIN_Q90
            and low_frac<=BROAD_CONT_MAX_LOW_FRAC
            and longest_s<=BROAD_CONT_MAX_LOW_RUN_S
            and env_cv>=BROAD_CONT_ENV_CV_MIN
            and env_med_q90<=BROAD_CONT_ENV_MED_Q90_MAX
        )
        return {
            "q90_rms":q90,
            "low_fraction":low_frac,
            "longest_low_run_s":longest_s,
            "env_cv":env_cv,
            "env_median_q90":env_med_q90,
            "frames":int(len(arr)),
            "passed":bool(passed),
        }

    def find_broad_continuous_texture(
        self, path: Path, rows: list[dict],
        track_audio: np.ndarray | None, duration: float,
    ) -> dict | None:
        seeds=sorted(
            [r for r in rows if self.broad_texture_seed_row(r)],
            key=lambda r:float(r.get("target_score",0.0)),
            reverse=True,
        )[:4]
        if not seeds:
            return None

        owned_audio=False
        audio=track_audio
        if audio is None:
            audio=decode_full(path)
            owned_audio=True
            duration=len(audio)/SR

        max_region_start=max(0.0,float(duration)-BROAD_TEXTURE_REGION_S)
        checked=[]
        try:
            for seed in seeds:
                center=float(seed["start"])+WIN/2
                nominal=max(0.0,min(max_region_start,center-BROAD_TEXTURE_REGION_S/2))
                starts=[]
                for off in (-5.0,-2.5,0.0,2.5,5.0):
                    rs=max(0.0,min(max_region_start,nominal+off))
                    if not any(abs(rs-old)<0.5 for old in starts):
                        starts.append(rs)
                for rs in starts:
                    re=min(float(duration),rs+BROAD_TEXTURE_REGION_S)
                    if re-rs < 10.0:
                        continue
                    a=max(0,int(round(rs*SR)))
                    b=min(len(audio),int(round(re*SR)))
                    cont=self.continuity_metrics(audio[a:b])
                    checked.append({"start":rs,"end":re,"continuity":cont})
                    if not cont["passed"]:
                        continue

                    local_starts=[]
                    st=rs
                    last=max(0.0,float(duration)-WIN)
                    while st <= re-WIN+1e-6:
                        local_starts.append(max(0.0,min(last,st)))
                        st += BROAD_TEXTURE_CLAP_STEP_S
                    local_starts=list(dict.fromkeys(round(x,3) for x in local_starts))
                    local=[]
                    missing=[]
                    for st in local_starts:
                        hit=next((r for r in rows if abs(float(r["start"])-st)<0.55),None)
                        if hit is not None:
                            local.append(hit)
                        else:
                            missing.append(float(st))
                    if missing:
                        local.extend(self.score_many(path,missing,track_audio=audio))
                    local=sorted(local,key=lambda r:float(r["start"]))
                    good=[r for r in local if self.broad_texture_row(r)]

                    # Timeline edits can shift a narrow CLAP peak by <1 s.  If
                    # this acoustically continuous region has a near-positive
                    # coarse row but the 2.5 s grid found fewer than two strict
                    # positives, refine only this region at 0.5 s.  The fine
                    # rows still need the unchanged strict broad_texture_row
                    # gate; this is search-resolution recovery, not acceptance
                    # relaxation.
                    if (
                        len(good)<2
                        and any(self.broad_texture_seed_row(r) for r in local)
                    ):
                        last=max(0.0,float(duration)-WIN)
                        # Phase-lock the fine grid to absolute track time.
                        # In the a historical regression regression, inheriting a region
                        # phase of .417 s found only one strict-positive window,
                        # while the equivalent global .0/.5 grid found two.
                        # A global phase makes the gate stable under small
                        # upstream timeline edits.
                        fine_starts=_aligned_grid_starts(
                            rs,re-WIN,BROAD_TEXTURE_FINE_STEP_S,last
                        )
                        fine_missing=[]
                        for fst in fine_starts:
                            # Fine refinement must not alias a 0.5 s neighbor;
                            # CLAP target scores can change sharply at this scale.
                            if not any(abs(float(r["start"])-fst)<0.20 for r in local):
                                fine_missing.append(float(fst))
                        if fine_missing:
                            local.extend(self.score_many(path,fine_missing,track_audio=audio))
                            by_start={}
                            for r in local:
                                by_start[round(float(r["start"]),3)]=r
                            local=sorted(by_start.values(),key=lambda r:float(r["start"]))
                            good=[r for r in local if self.broad_texture_row(r)]

                    if len(local)>=2 and len(good)>=2:
                        speech_mean=float(np.mean([r["speech_score"] for r in local]))
                        target_mean=float(np.mean([r["target_score"] for r in local]))
                        if speech_mean <= BROAD_TEXTURE_SPEECH_MAX:
                            return {
                                "start":rs,
                                "end":re,
                                "target_mean":target_mean,
                                "speech_mean":speech_mean,
                                "good_windows":len(good),
                                "total_windows":len(local),
                                "continuity":cont,
                                "windows":local,
                                "checked_regions":checked,
                            }
        finally:
            if owned_audio:
                del audio
        return None

    @staticmethod
    def substantive_row(row: dict) -> bool:
        margin = row.get("reference_margin")
        hard_margin = row.get("hard_negative_margin")
        specific = (
            margin is not None
            and margin >= SUBSTANTIVE_MARGIN_MIN
            and row.get("target_score", 0.0) >= SUBSTANTIVE_TARGET_MIN
            and (hard_margin is None or hard_margin >= HARD_NEGATIVE_MARGIN_MIN)
        )
        return (
            specific
            or ClapGate.strong_positive_row(row)
            or ClapGate.broad_texture_row(row)
        )

    @staticmethod
    def reference_positive_initial(summary: dict) -> bool:
        specific = (
            summary.get("reference_hits_ge_0_05", 0) >= 4
            and summary.get("reference_hits_ge_0_10", 0) >= 2
            and summary.get("specific_hits_ge_0_05", 0) >= 4
            and summary.get("specific_hits_ge_0_10", 0) >= 2
        )
        return specific

    @staticmethod
    def reference_positive_extended(summary: dict) -> bool:
        specific = (
            summary.get("reference_hits_ge_0_05", 0) >= 6
            and summary.get("reference_hits_ge_0_10", 0) >= 3
            and summary.get("specific_hits_ge_0_05", 0) >= 6
            and summary.get("specific_hits_ge_0_10", 0) >= 3
        )
        return specific

    def evaluate(self, path: Path, track_audio: np.ndarray | None = None, duration: float | None = None) -> dict:
        path = Path(path)
        duration = float(duration if duration is not None else probe_duration(path))
        name_hint = any(x.lower() in path.stem.lower() for x in TARGET_NAME_HINTS)

        starts = distributed_starts(duration, INITIAL_WINDOWS)
        rows = self.score_many(path, starts, track_audio=track_audio)
        summary = self.summarize(rows)

        engine = (
            "clap_reference_v7_target_family_texture"
            if self.reference_enabled and self.hard_negative_enabled
            else ("clap_reference_v2" if self.reference_enabled else "clap_zero_shot")
        )

        # With a learned reference bank, filename hints are metadata only:
        # they must not bypass acoustic confirmation. Keep the old name-hint
        # shortcut only as a compatibility fallback when the bank is absent.
        if name_hint and not self.reference_enabled:
            return {
                "engine": engine,
                "decision": "ACCEPT_TARGET_NAME_HINT",
                "accepted": True,
                "reason": "explicit_target_name_hint_fallback",
                "duration": duration,
                "name_hint": True,
                **summary,
                "windows": rows,
            }

        if self.reference_enabled:
            if self.reference_positive_initial(summary):
                return {
                    "engine": engine,
                    "decision": "ACCEPT_TARGET_CONTENT",
                    "accepted": True,
                    "reason": "reference_embedding_match",
                    "duration": duration,
                    "name_hint": False,
                    **summary,
                    "windows": rows,
                }

            # A zero-shot positive that does not resemble the confirmed target
            # sound is exactly the failure mode seen in a historical regression. Give such
            # files a denser second grid, but require stronger accumulated
            # reference evidence before allowing them through.
            if (
                self.positive(summary)
                or summary.get("reference_hits_ge_0_05", 0) >= 2
            ):
                extra = [
                    st for st in distributed_starts(duration, EXTRA_WINDOWS, phase=0.5)
                    if not any(abs(st - old["start"]) < 1.0 for old in rows)
                ]
                if extra:
                    rows.extend(self.score_many(path, extra, track_audio=track_audio))
                    summary = self.summarize(rows)
                    if self.reference_positive_extended(summary):
                        return {
                            "engine": engine,
                            "decision": "ACCEPT_TARGET_CONTENT",
                            "accepted": True,
                            "reason": "reference_embedding_match_extra_scan",
                            "duration": duration,
                            "name_hint": False,
                            **summary,
                            "windows": rows,
                        }

            broad=self.find_broad_continuous_texture(
                path,rows,track_audio=track_audio,duration=duration
            )
            if broad is not None:
                return {
                    "engine": engine,
                    "decision": "ACCEPT_TARGET_CONTENT",
                    "accepted": True,
                    "reason": "broad_continuous_target_family",
                    "duration": duration,
                    "name_hint": False,
                    **summary,
                    "broad_continuous_evidence": broad,
                    "windows": rows,
                }

            return {
                "engine": engine,
                "decision": "REJECT_NO_TARGET_CONTENT",
                "accepted": False,
                "reason": "target_family_not_continuous_or_speech_too_high",
                "duration": duration,
                "name_hint": False,
                **summary,
                "windows": rows,
            }

        # Compatibility fallback if the reference bank is unavailable.
        if self.positive(summary):
            return {
                "engine": engine,
                "decision": "ACCEPT_TARGET_CONTENT",
                "accepted": True,
                "reason": "multi_window_clap_target_evidence",
                "duration": duration,
                "name_hint": False,
                **summary,
                "windows": rows,
            }

        if self.confidently_negative(summary):
            return {
                "engine": engine,
                "decision": "REJECT_NO_TARGET_CONTENT",
                "accepted": False,
                "reason": "clap_target_absent_speech_dominant",
                "duration": duration,
                "name_hint": False,
                **summary,
                "windows": rows,
            }

        return {
            "engine": engine,
            "decision": "ACCEPT_UNCERTAIN_TARGET",
            "accepted": True,
            "reason": "zero_shot_fallback_borderline_keep",
            "duration": duration,
            "name_hint": False,
            **summary,
            "windows": rows,
        }

    def find_non_target_gaps(self, path: Path, aggressive: bool = False, track_audio: np.ndarray | None = None, duration: float | None = None) -> dict:
        path = Path(path)
        duration = float(duration if duration is not None else probe_duration(path))
        gap_min = AGGR_NON_TARGET_GAP_MIN if aggressive else NON_TARGET_GAP_MIN
        trailing_context = AGGR_TRAILING_CONTEXT if aggressive else TRAILING_CONTEXT
        min_cut = AGGR_MIN_TARGET_GAP_CUT if aggressive else MIN_TARGET_GAP_CUT
        if not self.reference_enabled:
            return {
                "engine": "clap_reference_gap_v2",
                "status": "SKIP_NO_REFERENCE_BANK",
                "duration": duration,
                "cuts": [],
                "strong_windows": [],
            }

        last_start = max(0.0, duration - WIN)
        coarse_starts = [
            float(x) for x in np.arange(0.0, last_start + 1e-9, DENSE_STEP)
        ]
        if not coarse_starts:
            coarse_starts = [0.0]
        rows = self.score_many(path, coarse_starts, track_audio=track_audio)
        strong = [r for r in rows if self.substantive_row(r)]

        cuts = []
        short_candidates = []
        refined_rows = []

        # Prefix gap: locate the first substantive target anchor that is
        # confirmed by another substantive window soon after it. Without this,
        # a long breathing/speech lead-in survives forever because there is no
        # target anchor to its left. Keep a small context margin before target.
        first_stable = None
        for idx,row in enumerate(strong):
            if any(
                0.0 < float(nxt["start"])-float(row["start"]) <= PREFIX_CONFIRM_WITHIN
                for nxt in strong[idx+1:]
            ):
                first_stable=row
                break
        if first_stable is not None:
            cut_end=max(0.0,float(first_stable["start"])-PREFIX_TARGET_CONTEXT)
            if cut_end >= PREFIX_NON_TARGET_MIN:
                cuts.append({
                    "start":0.0,
                    "end":float(cut_end),
                    "type":"long_no_substantive_target_prefix",
                    "detail":{
                        "first_substantive_start":float(first_stable["start"]),
                        "prefix_context":PREFIX_TARGET_CONTEXT,
                        "prefix_min":PREFIX_NON_TARGET_MIN,
                        "confirm_within":PREFIX_CONFIRM_WITHIN,
                        "aggressive":aggressive,
                    },
                })

        for left, right in zip(strong, strong[1:]):
            if right["start"] - left["start"] < gap_min:
                continue

            left_probe = [
                float(x) for x in np.arange(
                    max(0.0, left["start"] - 10.0),
                    min(last_start, left["start"] + 30.0) + 1e-9,
                    REFINE_STEP,
                )
            ]
            right_probe = [
                float(x) for x in np.arange(
                    max(0.0, right["start"] - 30.0),
                    min(last_start, right["start"] + 10.0) + 1e-9,
                    REFINE_STEP,
                )
            ]
            seen = {round(r["start"], 3): r for r in rows}
            need = []
            for st in left_probe + right_probe:
                if round(st, 3) not in seen:
                    need.append(st)
            if need:
                extra = self.score_many(path, need, track_audio=track_audio)
                refined_rows.extend(extra)
                for r in extra:
                    seen[round(r["start"], 3)] = r

            left_candidates = [
                seen[round(st, 3)] for st in left_probe
                if round(st, 3) in seen
                and self.substantive_row(seen[round(st, 3)])
            ]
            right_candidates = [
                seen[round(st, 3)] for st in right_probe
                if round(st, 3) in seen
                and self.substantive_row(seen[round(st, 3)])
            ]
            last_positive = (
                max(left_candidates, key=lambda r: r["start"])
                if left_candidates else left
            )
            next_positive = (
                min(right_candidates, key=lambda r: r["start"])
                if right_candidates else right
            )
            cut_start = min(duration, last_positive["start"] + trailing_context)
            cut_end = max(0.0, next_positive["start"])
            if cut_end - cut_start >= min_cut:
                cuts.append({
                    "start": float(cut_start),
                    "end": float(cut_end),
                    "type": "long_no_substantive_target",
                    "detail": {
                        "last_substantive_start": float(last_positive["start"]),
                        "next_substantive_start": float(next_positive["start"]),
                        "coarse_gap": float(right["start"] - left["start"]),
                        "margin_min": SUBSTANTIVE_MARGIN_MIN,
                        "target_min": SUBSTANTIVE_TARGET_MIN,
                        "trailing_context": trailing_context,
                        "aggressive": aggressive,
                    },
                })

        # Standard-mode shorter gaps (45-90 s between target anchors):
        # CLAP may propose them, but it may not delete them alone.  These are
        # confirmed later by ASMR-SED and only become cuts if Mouth is absent.
        if not aggressive:
            seen = {round(r["start"], 3): r for r in rows}
            for left, right in zip(strong, strong[1:]):
                coarse_gap=float(right["start"]-left["start"])
                if coarse_gap < SHORT_GAP_MIN or coarse_gap >= gap_min:
                    continue
                left_probe=[
                    float(x) for x in np.arange(
                        max(0.0,left["start"]-10.0),
                        min(last_start,left["start"]+20.0)+1e-9,
                        REFINE_STEP,
                    )
                ]
                right_probe=[
                    float(x) for x in np.arange(
                        max(0.0,right["start"]-20.0),
                        min(last_start,right["start"]+10.0)+1e-9,
                        REFINE_STEP,
                    )
                ]
                need=[
                    st for st in left_probe+right_probe
                    if round(st,3) not in seen
                ]
                if need:
                    extra=self.score_many(path,need,track_audio=track_audio)
                    refined_rows.extend(extra)
                    for rr in extra:
                        seen[round(rr["start"],3)]=rr
                left_candidates=[
                    seen[round(st,3)] for st in left_probe
                    if round(st,3) in seen
                    and self.substantive_row(seen[round(st,3)])
                ]
                right_candidates=[
                    seen[round(st,3)] for st in right_probe
                    if round(st,3) in seen
                    and self.substantive_row(seen[round(st,3)])
                ]
                last_positive=(
                    max(left_candidates,key=lambda rr:rr["start"])
                    if left_candidates else left
                )
                next_positive=(
                    min(right_candidates,key=lambda rr:rr["start"])
                    if right_candidates else right
                )
                cut_start=min(duration,last_positive["start"]+TRAILING_CONTEXT)
                cut_end=max(0.0,next_positive["start"])
                if cut_end-cut_start >= SHORT_GAP_MIN_CUT:
                    short_candidates.append({
                        "start":float(cut_start),
                        "end":float(cut_end),
                        "type":"short_no_substantive_target_candidate",
                        "detail":{
                            "last_substantive_start":float(last_positive["start"]),
                            "next_substantive_start":float(next_positive["start"]),
                            "coarse_gap":coarse_gap,
                            "requires":"asmr_sed_no_mouth_confirmation",
                        },
                    })

        # De-duplicate/merge overlapping cuts.
        merged = []
        for cut in sorted(cuts, key=lambda x: x["start"]):
            if not merged or cut["start"] > merged[-1]["end"]:
                merged.append(cut)
            else:
                merged[-1]["end"] = max(merged[-1]["end"], cut["end"])
        return {
            "engine": "clap_reference_gap_v2",
            "status": "OK",
            "duration": duration,
            "step": DENSE_STEP,
            "substantive_margin_min": SUBSTANTIVE_MARGIN_MIN,
            "substantive_target_min": SUBSTANTIVE_TARGET_MIN,
            "non_target_gap_min": gap_min,
            "trailing_context": trailing_context,
            "aggressive": aggressive,
            "strong_windows": [
                {
                    "start": r["start"],
                    "target_score": r["target_score"],
                    "reference_margin": r["reference_margin"],
                }
                for r in strong
            ],
            "cuts": merged,
            "short_candidates": short_candidates,
            "coarse_windows": len(rows),
            "refined_windows": len(refined_rows),
        }


def main():
    if len(sys.argv) > 1:
        request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    else:
        request = json.loads(sys.stdin.read())
    paths = [Path(p) for p in request.get("paths", [])]
    mode = request.get("mode", "gate")
    gate = ClapGate()
    out = {}
    for i, path in enumerate(paths, 1):
        log(f"CLAP {mode} [{i}/{len(paths)}]: {path.name}")
        try:
            if mode in ("gate_gaps","gate_gaps_aggressive"):
                # Decode once, reuse for both sparse file-level gate and dense
                # gap localization. This also keeps the CLAP model loaded once.
                track_audio=decode_full(path)
                duration=len(track_audio)/SR
                gate_result=gate.evaluate(
                    path,track_audio=track_audio,duration=duration
                )
                gap_result=None
                if gate_result.get("accepted",False):
                    gap_result=gate.find_non_target_gaps(
                        path,aggressive=(mode=="gate_gaps_aggressive"),
                        track_audio=track_audio,duration=duration
                    )
                out[str(path.resolve())]={
                    "gate":gate_result,
                    "gaps":gap_result,
                }
                del track_audio
            elif mode in ("gaps","gaps_aggressive"):
                out[str(path.resolve())] = gate.find_non_target_gaps(
                    path, aggressive=(mode=="gaps_aggressive")
                )
            else:
                out[str(path.resolve())] = gate.evaluate(path)
        except Exception as exc:
            if mode in ("gate_gaps","gate_gaps_aggressive"):
                out[str(path.resolve())] = {
                    "gate":{
                        "engine":"clap_zero_shot","decision":"ERROR","accepted":None,
                        "reason":"worker_file_error",
                        "error":f"{type(exc).__name__}: {exc}",
                    },
                    "gaps":None,
                }
            else:
                out[str(path.resolve())] = {
                    "engine": "clap_reference_gap_v1" if mode in ("gaps","gaps_aggressive") else "clap_zero_shot",
                    "decision": "ERROR",
                    "accepted": None,
                    "reason": "worker_file_error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
    sys.stdout.write(json.dumps(out, ensure_ascii=False))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
