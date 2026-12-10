from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download

MODEL_REPO = "laion/vocal-burst-detector-v2"
VOICECLAP_REPO = "laion/voiceclap-commercial"
SAMPLE_COUNT = 24
CLIP_SECONDS = 2.0
SR = 16000

# Vocal-burst detector classes 0..56 cover laughter/crying/breathing/moaning/
# mumbling/coughing/etc.; 76..77 are scream/shriek. 57..75 are mouth-action
# classes (kissing/licking/sucking/tongue/etc.) and are treated as target-side
# counterevidence, not unwanted vocal prominence.
VOCAL_CLASS_RANGES = tuple(list(range(0, 57)) + [76, 77])
MOUTH_CLASS_RANGES = tuple(range(57, 76))
LICKING_CLASS = "Licking Sound"
HERE = Path(__file__).resolve().parent
def _model_root():
    env=os.environ.get("ASMR_MODEL_ROOT")
    if env and Path(env).is_dir():
        return Path(env).resolve()
    return HERE / "models"
LOCAL_VOCAL_BURST_HEAD = _model_root() / "vocal_burst_detector_v2" / "vocal_burst_mlp_v2.pt"


def vocal_burst_checkpoint_path() -> Path:
    env = os.environ.get("ASMR_VOCAL_BURST_HEAD")
    if env and Path(env).is_file():
        return Path(env).resolve()
    if LOCAL_VOCAL_BURST_HEAD.is_file():
        return LOCAL_VOCAL_BURST_HEAD
    return Path(hf_hub_download(
        MODEL_REPO, "vocal_burst_mlp_v2.pt", local_files_only=True
    ))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _select_voiceclap_backend(requested):
    requested = str(requested or "auto").strip().lower()
    if requested not in {"auto", "audio_only", "full"}:
        raise ValueError(
            "ASMR_VOCAL_V2_VOICECLAP_BACKEND must be "
            "auto, audio_only or full"
        )
    audio_error = ""
    if requested in {"auto", "audio_only"}:
        try:
            mod = load_module(
                "vocal_v2_voiceclap_audio_only",
                Path(__file__).with_name("voiceclap_audio_only.py"),
            )
            return (
                mod.VoiceCLAPAudioOnly(
                    path=VOICECLAP_REPO,
                    device=torch.device(
                        "cuda" if torch.cuda.is_available() else "cpu"
                    ),
                ),
                "audio_only_exact_weights",
                audio_error,
            )
        except Exception as exc:
            if requested == "audio_only":
                raise
            audio_error = f"{type(exc).__name__}: {exc}"
    from transformers import AutoModel
    model = AutoModel.from_pretrained(
        VOICECLAP_REPO, trust_remote_code=True, local_files_only=True
    ).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return model, "full_transformers_dual_tower", audio_error


def _old_vocal_whole_reject(item):
    n = int(item.get("sample_count", 0) or 0)
    ratio = float(item.get("strong_vocal_ratio", 0.0) or 0.0)
    vocal_median = float(item.get("vocal_median", 0.0) or 0.0)
    mouth_median = float(item.get("mouth_median", 0.0) or 0.0)
    return bool(
        n >= 20
        and ratio >= 0.90
        and vocal_median >= 0.95
        and mouth_median <= 0.04
    )


def _needs_shared_dual(item):
    if _old_vocal_whole_reject(item):
        return False
    n = int(item.get("sample_count", 0) or 0)
    ratio = float(item.get("strong_vocal_ratio", 0.0) or 0.0)
    return bool(n >= 20 and ratio >= 0.60)


def _licking_shadow_summary(values):
    x = np.asarray(list(values), dtype=float)
    if not len(x):
        return {
            "licking_max": 0.0,
            "licking_top3_mean": 0.0,
            "licking_top5_mean": 0.0,
            "licking_median": 0.0,
            "licking_hits_ge_0_005": 0,
            "licking_hits_ge_0_01": 0,
            "licking_hits_ge_0_02": 0,
        }
    desc = np.sort(x)[::-1]
    return {
        "licking_max": float(desc[0]),
        "licking_top3_mean": float(desc[: min(3, len(desc))].mean()),
        "licking_top5_mean": float(desc[: min(5, len(desc))].mean()),
        "licking_median": float(np.median(x)),
        "licking_hits_ge_0_005": int(np.sum(x >= 0.005)),
        "licking_hits_ge_0_01": int(np.sum(x >= 0.01)),
        "licking_hits_ge_0_02": int(np.sum(x >= 0.02)),
    }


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


class MLP(nn.Module):
    def __init__(self, D=768, H=256, C=83, p=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(D, H),
            nn.BatchNorm1d(H),
            nn.GELU(),
            nn.Dropout(p),
            nn.Linear(H, C),
        )

    def forward(self, x):
        return self.net(x)


def decode_full(path: Path) -> np.ndarray:
    q = run_hidden(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(path),
            "-ac", "1", "-ar", str(SR),
            "-f", "f32le", "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return np.frombuffer(q.stdout, dtype="<f4").copy().astype(np.float32, copy=False)


class VocalProminenceGate:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt_path = vocal_burst_checkpoint_path()
        ckpt = torch.load(
            ckpt_path, map_location="cpu", weights_only=False
        )
        arch = ckpt["arch"]
        self.classes = ckpt["classes"]
        self.mlp = MLP(
            arch["D"], arch["H"], arch["C"], arch["dropout"]
        )
        self.mlp.load_state_dict(ckpt["state_dict"])
        self.mlp.to(self.device).eval()
        requested = os.environ.get(
            "ASMR_VOCAL_V2_VOICECLAP_BACKEND", "auto"
        )
        (
            self.voiceclap,
            self.voiceclap_backend,
            self.voiceclap_fallback_reason,
        ) = _select_voiceclap_backend(requested)
        self.no_burst_idx = self.classes.index("no_burst")
        self.vocal_idx = list(VOCAL_CLASS_RANGES)
        self.mouth_idx = list(MOUTH_CLASS_RANGES)
        self.licking_idx = self.classes.index(LICKING_CLASS)

    @staticmethod
    def _sample_track(path: Path):
        x = decode_full(path)
        duration = len(x) / SR
        starts = np.linspace(
            0.0, max(0.0, duration - CLIP_SECONDS), SAMPLE_COUNT
        )
        need = int(round(CLIP_SECONDS * SR))
        clips = []
        for st in starts:
            a = max(0, int(round(float(st) * SR)))
            seg = x[a:a + need]
            if len(seg) < need:
                seg = np.pad(seg, (0, need - len(seg)))
            elif len(seg) > need:
                seg = seg[:need]
            clips.append(np.ascontiguousarray(seg, dtype=np.float32))
        return duration, starts.astype(float).tolist(), clips

    def evaluate_many(self, paths):
        paths = [Path(p).resolve() for p in paths]
        all_meta = []
        all_clips = []
        durations = {}
        clips_by_path = {}
        embeddings_by_path = {
            str(path): [] for path in paths
        }
        for path in paths:
            duration, starts, clips = self._sample_track(path)
            key = str(path)
            durations[key] = float(duration)
            clips_by_path[key] = clips
            for st, clip in zip(starts, clips):
                all_meta.append((str(path), float(st)))
                all_clips.append(clip)

        rows = []
        # VoiceCLAP pads every short clip to a 30 s chunk internally.  On the
        # RTX 4060 Laptop, 48-window batches enter a severe throughput cliff;
        # 24 is the measured fastest safe whole-track batch and keeps numeric
        # drift far below any frozen decision margin.
        batch_size = 24
        with torch.no_grad():
            for b0 in range(0, len(all_clips), batch_size):
                clips = all_clips[b0:b0 + batch_size]
                wt = torch.from_numpy(np.stack(clips)).to(self.device)
                emb = self.voiceclap.encode_waveform(wt)
                if emb.dim() == 1:
                    emb = emb.unsqueeze(0)
                probs = torch.softmax(self.mlp(emb.float()), dim=-1)
                probs = probs.cpu().numpy()
                for (path, start), clip, pr, embedding in zip(
                    all_meta[b0:b0 + batch_size],
                    clips,
                    probs,
                    emb,
                ):
                    embeddings_by_path[path].append(
                        embedding.detach()
                    )
                    vocal = float(pr[self.vocal_idx].sum())
                    mouth = float(pr[self.mouth_idx].sum())
                    no_burst = float(pr[self.no_burst_idx])
                    licking = float(pr[self.licking_idx])
                    rms = float(np.sqrt(np.mean(clip * clip) + 1e-12))
                    rms_dbfs = float(20.0 * np.log10(max(rms, 1e-9)))
                    strong = bool(
                        vocal >= 0.60
                        and (vocal - mouth) >= 0.35
                        and rms_dbfs >= -30.0
                    )
                    top = np.argsort(pr)[::-1][:5]
                    rows.append({
                        "path": path,
                        "start": start,
                        "vocal": vocal,
                        "mouth": mouth,
                        "no_burst": no_burst,
                        "licking": licking,
                        "vocal_minus_mouth": vocal - mouth,
                        "rms_dbfs": rms_dbfs,
                        "strong_vocal": strong,
                        "top5": [
                            {
                                "class": self.classes[int(i)],
                                "prob": float(pr[int(i)]),
                            }
                            for i in top
                        ],
                    })

        out = {}
        for path in paths:
            key = str(path)
            rr = [r for r in rows if r["path"] == key]
            vocal = np.asarray([r["vocal"] for r in rr], dtype=float)
            mouth = np.asarray([r["mouth"] for r in rr], dtype=float)
            strong_ratio = float(np.mean([
                r["strong_vocal"] for r in rr
            ])) if rr else 0.0
            licking_shadow = _licking_shadow_summary(
                r["licking"] for r in rr
            )
            out[key] = {
                "engine": "laion_voiceclap_vocalburst_sample24_v2_audioonly_shadow",
                "duration": durations[key],
                "sample_count": len(rr),
                "clip_seconds": CLIP_SECONDS,
                "strong_vocal_ratio": strong_ratio,
                "strong_vocal_count": int(sum(
                    bool(r["strong_vocal"]) for r in rr
                )),
                "vocal_mean": float(vocal.mean()) if len(vocal) else 0.0,
                "vocal_median": float(np.median(vocal)) if len(vocal) else 0.0,
                "vocal_p25": float(np.quantile(vocal, 0.25)) if len(vocal) else 0.0,
                "mouth_mean": float(mouth.mean()) if len(mouth) else 0.0,
                "mouth_median": float(np.median(mouth)) if len(mouth) else 0.0,
                "voiceclap_backend": self.voiceclap_backend,
                "voiceclap_fallback_reason": self.voiceclap_fallback_reason,
                "licking_shadow_only": True,
                "licking_shadow_decision_authority": False,
                **licking_shadow,
                "samples": rr,
            }

        # Reuse the exact sample24 VoiceCLAP embeddings for the independent
        # X3 + YAMNet confirmation instead of starting a second VoiceCLAP
        # worker and encoding the same 24 windows again.  Dense boundary
        # escalation still runs YAMNet/RMS first and encodes only eligible
        # windows.  Any failure is non-destructive: the caller sees no shared
        # result and falls back to the legacy dual_vocal_gate_bridge.
        shared_enabled = os.environ.get(
            "ASMR_SHARED_DUAL", "1"
        ).strip().lower() not in {"0", "false", "off", "no"}
        candidates = [
            path for path in paths
            if _needs_shared_dual(out[str(path)])
        ]
        if shared_enabled and candidates:
            try:
                shared_mod = load_module(
                    "vocal_v2_shared_dual_heads",
                    Path(__file__).with_name(
                        "dual_vocal_shared_heads.py"
                    ),
                )
                shared = shared_mod.SharedDualVocalEvaluator(
                    self.voiceclap, self.device
                )
                for path in candidates:
                    key = str(path)
                    item = out[key]
                    try:
                        rr = item.get("samples") or []
                        meta = [{
                            "start": float(r["start"]),
                            "end": float(min(
                                durations[key],
                                float(r["start"]) + CLIP_SECONDS,
                            )),
                            "rms_dbfs": float(r["rms_dbfs"]),
                        } for r in rr]
                        E = torch.stack(embeddings_by_path[key])
                        dual = shared.sample24_from_embeddings(
                            durations[key],
                            meta,
                            clips_by_path[key],
                            E,
                        )
                        joint = int(
                            dual.get("joint_bad_count", 0) or 0
                        )
                        if 6 <= joint <= 11:
                            dual["boundary_dense"] = (
                                shared.dense_from_path(path)
                            )
                        item["shared_dual_confirmation"] = dual
                        item["shared_dual_acceleration"] = {
                            "status": "OK",
                            "sample24_embedding_reused": True,
                            "legacy_fallback_available": True,
                        }
                    except Exception as exc:
                        item["shared_dual_acceleration"] = {
                            "status": "ERROR_FALLBACK_LEGACY",
                            "error": f"{type(exc).__name__}: {exc}",
                            "legacy_fallback_available": True,
                        }
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                for path in candidates:
                    out[str(path)]["shared_dual_acceleration"] = {
                        "status": "ERROR_FALLBACK_LEGACY",
                        "error": error,
                        "legacy_fallback_available": True,
                    }
        return out


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: vocal_prominence_gate_worker.py <request.json>")
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    paths = request.get("paths", [])
    gate = VocalProminenceGate()
    try:
        out = gate.evaluate_many(paths)
    except Exception as exc:
        out = {
            str(Path(p).resolve()): {
                "engine": "laion_voiceclap_vocalburst_sample24_v2_audioonly_shadow",
                "decision": "ERROR",
                "error": f"{type(exc).__name__}: {exc}",
            }
            for p in paths
        }
    sys.stdout.write(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
