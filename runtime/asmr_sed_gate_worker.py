from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
THIRD_PARTY = HERE / "third_party" / "ASMR-Sound-Event-Detection"
THIRD_SRC = THIRD_PARTY / "src"
CHECKPOINT = THIRD_PARTY / "last_checkpoint.pth"
if str(THIRD_SRC) not in sys.path:
    sys.path.insert(0, str(THIRD_SRC))

from model import ResNetConformerSED

SR = 16000
WINDOW_SECONDS = 10.0
WINDOWS_PER_GRID = 8
FRAME_THRESHOLD = 0.50
WINDOW_MOUTH_FRACTION = 0.10
MIN_SUPPORT_WINDOWS = 2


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


def safe_load_checkpoint(path: Path):
    # The public checkpoint was serialized with a NumPy 2.x module path while
    # this environment uses NumPy 1.x. Keep torch.load in weights_only mode and
    # allow-list only the NumPy scalar/dtype objects required by the checkpoint.
    ma = importlib.import_module("numpy.core.multiarray")
    dtype_types = list({
        type(np.dtype(x))
        for x in (
            "bool", "int8", "int16", "int32", "int64",
            "uint8", "uint16", "uint32", "uint64",
            "float16", "float32", "float64", "complex64", "complex128",
        )
    })
    safe = [(ma.scalar, "numpy._core.multiarray.scalar"), np.dtype, *dtype_types]
    with torch.serialization.safe_globals(safe):
        return torch.load(path, map_location="cpu", weights_only=True)


def probe_duration(path: Path) -> float:
    q = run_hidden(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return float(q.stdout.strip())


def distributed_starts(duration: float, phase: float = 0.0) -> list[float]:
    if duration <= WINDOW_SECONDS:
        return [0.0]
    lo = min(max(0.0, duration * 0.05), max(0.0, duration - WINDOW_SECONDS))
    hi = max(lo, min(duration - WINDOW_SECONDS, duration * 0.95 - WINDOW_SECONDS))
    if WINDOWS_PER_GRID <= 1:
        return [(lo + hi) / 2.0]
    base = np.linspace(lo, hi, WINDOWS_PER_GRID)
    if phase:
        step = (hi - lo) / (WINDOWS_PER_GRID - 1)
        base = np.clip(base + phase * step, 0.0, max(0.0, duration - WINDOW_SECONDS))
    out: list[float] = []
    seen = set()
    for x in base:
        k = round(float(x), 3)
        if k not in seen:
            seen.add(k)
            out.append(float(x))
    return out


def decode_full(path: Path) -> np.ndarray:
    """Decode one candidate/file once; all SED windows are sliced in memory."""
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


def decode_window(path: Path, start: float, track_audio: np.ndarray | None = None) -> np.ndarray:
    need = int(round(SR * WINDOW_SECONDS))
    if track_audio is not None:
        a=max(0,int(round(max(0.0,start)*SR)))
        x=track_audio[a:a+need]
        if len(x)<need:
            x=np.pad(x,(0,need-len(x)))
        elif len(x)>need:
            x=x[:need]
        return np.ascontiguousarray(x,dtype=np.float32)
    q = run_hidden(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-ss", f"{max(0.0, start):.3f}",
            "-t", f"{WINDOW_SECONDS:.3f}",
            "-i", str(path),
            "-ac", "1", "-ar", str(SR),
            "-f", "f32le", "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    x = np.frombuffer(q.stdout, dtype="<f4").copy()
    if len(x) < need:
        x = np.pad(x, (0, need - len(x)))
    elif len(x) > need:
        x = x[:need]
    return x.astype(np.float32, copy=False)


class AsmrSedSupport:
    def __init__(self):
        if not CHECKPOINT.exists():
            raise FileNotFoundError(f"ASMR SED checkpoint missing: {CHECKPOINT}")
        ckpt = safe_load_checkpoint(CHECKPOINT)
        self.label_to_idx = ckpt["label_to_idx"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = ResNetConformerSED(
            num_classes=len(self.label_to_idx),
            sample_rate=int(ckpt.get("sample_rate", SR)),
            feature_extractor="melspec",
            use_specaug=False,
            audio_channels=1,
            n_fft=1024,
            hop_length=320,
            win_length=1024,
            n_mels=64,
            conformer_dim=256,
        )
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.to(self.device).eval()

    def evaluate(self, path: Path) -> dict:
        track_audio=decode_full(path)
        duration=len(track_audio)/SR
        starts = distributed_starts(duration, 0.0) + distributed_starts(duration, 0.5)
        seen = set()
        starts = [
            s for s in starts
            if round(s, 3) not in seen and not seen.add(round(s, 3))
        ]
        audio = np.stack([
            decode_window(path, s, track_audio=track_audio) for s in starts
        ]).astype(np.float32)
        with torch.inference_mode():
            logits = self.model(torch.from_numpy(audio).to(self.device))
            probs = torch.sigmoid(logits).float().cpu().numpy()

        mi = self.label_to_idx["Mouth_Sounds"]
        si = self.label_to_idx["Speech"]
        material_labels = ("Chewing", "Breathing", "Water_Bottle", "Rub", "Scrub", "Rasp")
        material_idx = [self.label_to_idx[x] for x in material_labels]
        ni = [self.label_to_idx[x] for x in ("Rub", "Scrub", "Rasp")]
        rows = []
        for i, start in enumerate(starts):
            mouth = probs[i, :, mi]
            speech = probs[i, :, si]
            noise = [probs[i, :, j] for j in ni]
            material = [probs[i, :, j] for j in material_idx]
            mouth_mean = float(mouth.mean())
            material_means = [float(x.mean()) for x in material]
            material_max_mean = max(material_means) if material_means else 0.0
            material_share = mouth_mean / (mouth_mean + material_max_mean + 1e-9)
            material_ratio = mouth_mean / (material_max_mean + 1e-6)
            mouth_frac = float((mouth >= FRAME_THRESHOLD).mean())
            rows.append(
                {
                    "start": float(start),
                    "end": float(min(duration, start + WINDOW_SECONDS)),
                    "mouth_mean": mouth_mean,
                    "mouth_max": float(mouth.max()),
                    "mouth_fraction_ge_0_5": mouth_frac,
                    "material_max_mean": material_max_mean,
                    "mouth_material_share": float(material_share),
                    "mouth_material_ratio": float(material_ratio),
                    "material_means": {
                        lab: float(val) for lab, val in zip(material_labels, material_means)
                    },
                    "speech_fraction_ge_0_5": float((speech >= FRAME_THRESHOLD).mean()),
                    "rub_fraction_ge_0_5": float((noise[0] >= FRAME_THRESHOLD).mean()),
                    "scrub_fraction_ge_0_5": float((noise[1] >= FRAME_THRESHOLD).mean()),
                    "rasp_fraction_ge_0_5": float((noise[2] >= FRAME_THRESHOLD).mean()),
                }
            )

        # Candidate-local post-audit clips are short (<=18 s).  Preserve a
        # dense 0.5 s Mouth/Speech timeline for them so the caller can distinguish
        # speech islands from licking islands instead of deleting one coarse span.
        timeline=[]
        if duration <= 45.0:
            bin_s=0.5
            n_bins=max(1,int(np.ceil(duration/bin_s)))
            bucket_m=[[] for _ in range(n_bins)]
            bucket_s=[[] for _ in range(n_bins)]
            n_frames=probs.shape[1]
            frame_step=WINDOW_SECONDS/max(1,n_frames)
            for wi,start in enumerate(starts):
                ts=float(start)+(np.arange(n_frames,dtype=np.float32)+0.5)*frame_step
                mouth=probs[wi,:,mi]
                speech=probs[wi,:,si]
                for fi,t in enumerate(ts):
                    if t<0 or t>=duration:
                        continue
                    bi=min(n_bins-1,int(t/bin_s))
                    bucket_m[bi].append(float(mouth[fi]))
                    bucket_s[bi].append(float(speech[fi]))
            for bi in range(n_bins):
                if not bucket_m[bi]:
                    continue
                ma=np.asarray(bucket_m[bi],dtype=np.float32)
                sa=np.asarray(bucket_s[bi],dtype=np.float32)
                timeline.append({
                    "start":float(bi*bin_s),
                    "end":float(min(duration,(bi+1)*bin_s)),
                    "mouth_mean":float(ma.mean()),
                    "mouth_fraction_ge_0_5":float((ma>=FRAME_THRESHOLD).mean()),
                    "speech_mean":float(sa.mean()),
                    "speech_fraction_ge_0_5":float((sa>=FRAME_THRESHOLD).mean()),
                })

        mouth_fractions = np.asarray(
            [r["mouth_fraction_ge_0_5"] for r in rows], dtype=np.float32
        )
        mouth_means = sorted((r["mouth_mean"] for r in rows), reverse=True)
        material_shares = sorted((r["mouth_material_share"] for r in rows), reverse=True)
        material_ratios = sorted((r["mouth_material_ratio"] for r in rows), reverse=True)
        hits_05 = int((mouth_fractions >= 0.05).sum())
        hits_10 = int((mouth_fractions >= WINDOW_MOUTH_FRACTION).sum())
        hits_20 = int((mouth_fractions >= 0.20).sum())
        support = hits_10 >= MIN_SUPPORT_WINDOWS
        return {
            "engine": "asmr_sed_mouth_support_v1",
            "support": bool(support),
            "decision": "SUPPORT_TARGET" if support else "NO_SUPPORT",
            "duration": float(duration),
            "frame_probability_threshold": FRAME_THRESHOLD,
            "window_mouth_fraction_threshold": WINDOW_MOUTH_FRACTION,
            "min_support_windows": MIN_SUPPORT_WINDOWS,
            "mouth_hits_ge_0_05": hits_05,
            "mouth_hits_ge_0_10": hits_10,
            "mouth_hits_ge_0_20": hits_20,
            "mouth_fraction_mean": float(mouth_fractions.mean()) if len(mouth_fractions) else 0.0,
            "mouth_fraction_max": float(mouth_fractions.max()) if len(mouth_fractions) else 0.0,
            "mouth_mean_top3": float(np.mean(mouth_means[:3])) if mouth_means else 0.0,
            "mouth_material_share_max": float(material_shares[0]) if material_shares else 0.0,
            "mouth_material_share_top3_mean": float(np.mean(material_shares[:3])) if material_shares else 0.0,
            "mouth_material_ratio_max": float(material_ratios[0]) if material_ratios else 0.0,
            "windows": rows,
            "timeline_bin_seconds": 0.5 if timeline else None,
            "timeline": timeline,
        }


def evaluate_paths(detector: AsmrSedSupport, paths) -> dict:
    out = {}
    for path in paths:
        path = Path(path).resolve()
        try:
            out[str(path)] = detector.evaluate(path)
        except Exception as exc:
            out[str(path)] = {
                "engine": "asmr_sed_mouth_support_v1",
                "decision": "ERROR",
                "support": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
    return out


def server_main():
    """Persistent JSON-lines server: load the SED model once per batch."""
    detector = AsmrSedSupport()
    sys.stdout.write(json.dumps({
        "ready": True,
        "engine": "asmr_sed_mouth_support_v1",
        "device": detector.device,
    }, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            if request.get("shutdown"):
                sys.stdout.write(json.dumps({"ok": True}, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                return
            out = evaluate_paths(detector, request.get("paths", []))
            sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({
                "__server_error__": f"{type(exc).__name__}: {exc}"
            }, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--server":
        server_main()
        return
    if len(sys.argv) != 2:
        raise SystemExit("usage: asmr_sed_gate_worker.py <request.json> | --server")
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    detector = AsmrSedSupport()
    out = evaluate_paths(detector, request.get("paths", []))
    sys.stdout.write(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
