from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import ClapModel, ClapProcessor
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
AOXO_DIR = HERE / "external" / "aoxo_asmr_v2"
AOXO_CLASSES = ["breathing", "kissing", "mouth sounds", "reject", "whispering"]
AOXO_SR = 48000
AOXO_WIN = 10.0
AOXO_SAMPLES = 12

LAION_SR = 16000
LAION_WIN = 2.0
LAION_SAMPLES = 24

from semantic_target_evidence import classify_semantic_target_evidence
from vocal_prominence_gate_worker import (
    MLP, MODEL_REPO, VOICECLAP_REPO, VOCAL_CLASS_RANGES,
    MOUTH_CLASS_RANGES, LICKING_CLASS, vocal_burst_checkpoint_path,
    decode_full as vocal_decode_full,
)
from voiceclap_audio_only import VoiceCLAPAudioOnly


def run_hidden(*args, **kwargs):
    if os.name == "nt":
        kwargs.setdefault("creationflags", getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
        if "startupinfo" not in kwargs:
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 0
            kwargs["startupinfo"] = si
    return subprocess.run(*args, **kwargs)


def probe_duration(path: Path) -> float:
    q = run_hidden(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        encoding="utf-8", errors="replace", check=True,
    )
    return float(q.stdout.strip())


def distributed_spans(duration: float, win: float, n: int):
    if duration <= win:
        return [(0.0, max(0.05, duration))]
    starts = np.linspace(0.0, max(0.0, duration - win), n)
    return [(float(s), min(duration, float(s) + win)) for s in starts]


def decode_span(path: Path, start: float, end: float, sr: int) -> np.ndarray:
    span = max(0.05, float(end) - float(start))
    q = run_hidden(
        ["ffmpeg", "-hide_banner", "-loglevel", "error",
         "-ss", f"{max(0.0, start):.6f}", "-t", f"{span:.6f}",
         "-i", str(path), "-ac", "1", "-ar", str(sr),
         "-f", "f32le", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    )
    return np.frombuffer(q.stdout, dtype="<f4").copy().astype(np.float32, copy=False)


def pad_or_trim(x: np.ndarray, samples: int) -> np.ndarray:
    if len(x) < samples:
        x = np.pad(x, (0, samples - len(x)))
    elif len(x) > samples:
        x = x[:samples]
    return np.ascontiguousarray(x, dtype=np.float32)


def _mean_top3(x):
    a = np.sort(np.asarray(x, dtype=float))[::-1]
    return float(a[: min(3, len(a))].mean()) if len(a) else 0.0


def eval_aoxo(paths):
    required = (
        AOXO_DIR / "config.json",
        AOXO_DIR / "model.safetensors",
        AOXO_DIR / "preprocessor_config.json",
    )
    if not all(p.is_file() for p in required):
        return {str(Path(path).resolve()): None for path in paths}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ClapModel.from_pretrained(AOXO_DIR, local_files_only=True).to(device).eval()
    proc = ClapProcessor.from_pretrained(AOXO_DIR, local_files_only=True)

    ti = proc(text=AOXO_CLASSES, return_tensors="pt", padding=True)
    ti = {k: v.to(device) for k, v in ti.items()}
    with torch.inference_mode():
        to = model.text_model(
            input_ids=ti.get("input_ids"),
            attention_mask=ti.get("attention_mask"),
            return_dict=True,
        )
        te = torch.nn.functional.normalize(model.text_projection(to.pooler_output).float(), dim=-1)

    out = {}
    for path in paths:
        dur = probe_duration(path)
        spans = distributed_spans(dur, AOXO_WIN, AOXO_SAMPLES)
        rows = []
        for b0 in range(0, len(spans), 4):
            ss = spans[b0:b0 + 4]
            clips = [
                pad_or_trim(decode_span(path, st, en, AOXO_SR), int(AOXO_WIN * AOXO_SR))
                for st, en in ss
            ]
            ai = proc(audio=clips, sampling_rate=AOXO_SR, return_tensors="pt", padding=True)
            ai = {k: v.to(device) for k, v in ai.items()}
            with torch.inference_mode():
                ao = model.audio_model(
                    input_features=ai.get("input_features"),
                    is_longer=ai.get("is_longer"),
                    return_dict=True,
                )
                ae = torch.nn.functional.normalize(model.audio_projection(ao.pooler_output).float(), dim=-1)
                logits = (ae @ te.T) * model.logit_scale_a.exp().float()
                probs = logits.softmax(-1).cpu().numpy()
            for (st, en), pr in zip(ss, probs):
                scores = {c: float(v) for c, v in zip(AOXO_CLASSES, pr)}
                rows.append({"start": st, "end": en, "scores": scores})

        mouth = np.asarray([r["scores"]["mouth sounds"] for r in rows], float)
        kiss = np.asarray([r["scores"]["kissing"] for r in rows], float)
        breath = np.asarray([r["scores"]["breathing"] for r in rows], float)
        reject = np.asarray([r["scores"]["reject"] for r in rows], float)
        whisper = np.asarray([r["scores"]["whispering"] for r in rows], float)
        target = mouth + kiss
        negative = np.maximum.reduce([breath, reject, whisper])
        margin = target - negative
        out[str(path)] = {
            "engine": "aoxo_clap_htsat_unfused_asmr_v2",
            "duration": dur,
            "sample_count": len(rows),
            "window_seconds": AOXO_WIN,
            "target_union_mean": float(target.mean()),
            "target_union_top3_mean": _mean_top3(target),
            "union_margin_mean": float(margin.mean()),
            "union_margin_top3_mean": _mean_top3(margin),
            "mouth_mean": float(mouth.mean()),
            "mouth_max": float(mouth.max()),
            "kissing_mean": float(kiss.mean()),
            "top_class_counts": {
                c: int(sum(max(r["scores"], key=r["scores"].get) == c for r in rows))
                for c in AOXO_CLASSES
            },
            "windows": rows,
        }

    del model, proc, te
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def eval_laion(paths):
    """LAION target evidence + exact reusable vocal-gate sample24 evidence.

    This intentionally mirrors VocalProminenceGate._sample_track: decode the
    cleaned product once at 16 kHz, then slice the same 24 linspace windows.
    That removes 24 independent ffmpeg seeks and makes the resulting
    VoiceCLAP+vocal-burst probabilities exactly reusable by the final vocal
    gate whenever no independent dual-vocal escalation is required.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = vocal_burst_checkpoint_path()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    classes = ckpt["classes"]
    mlp = MLP(arch["D"], arch["H"], arch["C"], arch["dropout"])
    mlp.load_state_dict(ckpt["state_dict"])
    mlp.to(device).eval()
    vc = VoiceCLAPAudioOnly(path=VOICECLAP_REPO, device=device)
    lick_idx = classes.index(LICKING_CLASS)
    mouth_idx = list(MOUTH_CLASS_RANGES)
    vocal_idx = list(VOCAL_CLASS_RANGES)
    no_burst_idx = classes.index("no_burst")

    out = {}
    for path in paths:
        path = Path(path).resolve()
        full = vocal_decode_full(path)
        dur = len(full) / LAION_SR
        starts = np.linspace(
            0.0, max(0.0, dur - LAION_WIN), LAION_SAMPLES
        ).astype(float).tolist()
        need = int(round(LAION_WIN * LAION_SR))
        clips = []
        for st in starts:
            a = max(0, int(round(float(st) * LAION_SR)))
            seg = full[a:a + need]
            if len(seg) < need:
                seg = np.pad(seg, (0, need - len(seg)))
            elif len(seg) > need:
                seg = seg[:need]
            clips.append(np.ascontiguousarray(seg, dtype=np.float32))

        rows = []
        for b0 in range(0, len(clips), 24):
            cc = clips[b0:b0 + 24]
            wt = torch.from_numpy(np.stack(cc)).to(device)
            with torch.inference_mode():
                emb = vc.encode_waveform(wt)
                if emb.dim() == 1:
                    emb = emb.unsqueeze(0)
                probs = torch.softmax(mlp(emb.float()), dim=-1).cpu().numpy()
            for st, clip, pr in zip(starts[b0:b0 + 24], cc, probs):
                vocal = float(pr[vocal_idx].sum())
                mouth = float(pr[mouth_idx].sum())
                licking = float(pr[lick_idx])
                no_burst = float(pr[no_burst_idx])
                rms = float(np.sqrt(np.mean(clip * clip) + 1e-12))
                rms_dbfs = float(20.0 * np.log10(max(rms, 1e-9)))
                strong = bool(
                    vocal >= 0.60
                    and (vocal - mouth) >= 0.35
                    and rms_dbfs >= -30.0
                )
                top = np.argsort(pr)[::-1][:5]
                rows.append({
                    "path": str(path),
                    "start": float(st),
                    "end": float(min(dur, float(st) + LAION_WIN)),
                    "licking": licking,
                    "mouth": mouth,
                    "vocal": vocal,
                    "no_burst": no_burst,
                    "vocal_minus_mouth": vocal - mouth,
                    "rms_dbfs": rms_dbfs,
                    "strong_vocal": strong,
                    "top5": [
                        {
                            "class": classes[int(i)],
                            "prob": float(pr[int(i)]),
                        }
                        for i in top
                    ],
                })

        licking = np.asarray([r["licking"] for r in rows], float)
        mouth = np.asarray([r["mouth"] for r in rows], float)
        vocal = np.asarray([r["vocal"] for r in rows], float)
        desc = np.sort(licking)[::-1]
        licking_shadow = {
            "licking_max": float(desc[0]) if len(desc) else 0.0,
            "licking_top3_mean": float(desc[:min(3,len(desc))].mean()) if len(desc) else 0.0,
            "licking_top5_mean": float(desc[:min(5,len(desc))].mean()) if len(desc) else 0.0,
            "licking_median": float(np.median(licking)) if len(licking) else 0.0,
            "licking_hits_ge_0_005": int(np.sum(licking >= 0.005)),
            "licking_hits_ge_0_01": int(np.sum(licking >= 0.01)),
            "licking_hits_ge_0_02": int(np.sum(licking >= 0.02)),
        }
        strong_count = int(sum(bool(r["strong_vocal"]) for r in rows))
        vocal_reuse = {
            "engine": "laion_voiceclap_vocalburst_sample24_v2_audioonly_shadow",
            "duration": float(dur),
            "sample_count": len(rows),
            "clip_seconds": LAION_WIN,
            "strong_vocal_ratio": (
                float(strong_count / len(rows)) if rows else 0.0
            ),
            "strong_vocal_count": strong_count,
            "vocal_mean": float(vocal.mean()) if len(vocal) else 0.0,
            "vocal_median": float(np.median(vocal)) if len(vocal) else 0.0,
            "vocal_p25": float(np.quantile(vocal, 0.25)) if len(vocal) else 0.0,
            "mouth_mean": float(mouth.mean()) if len(mouth) else 0.0,
            "mouth_median": float(np.median(mouth)) if len(mouth) else 0.0,
            "voiceclap_backend": "audio_only_exact_weights",
            "voiceclap_fallback_reason": "",
            "licking_shadow_only": True,
            "licking_shadow_decision_authority": False,
            **licking_shadow,
            "samples": rows,
            "semantic_sample24_reuse": {
                "status": "EXACT_SHARED_AUDIO_ONLY",
                "full_track_decode_once": True,
                "sample_grid": "linspace_24x2s",
            },
        }
        out[str(path)] = {
            "engine": "laion_vocal_burst_v2_specific_licking",
            "duration": float(dur),
            "sample_count": len(rows),
            "window_seconds": LAION_WIN,
            "licking_mean": float(licking.mean()) if len(licking) else 0.0,
            "licking_max": float(licking.max()) if len(licking) else 0.0,
            "licking_top3_mean": _mean_top3(licking),
            "mouth_mean": float(mouth.mean()) if len(mouth) else 0.0,
            "mouth_max": float(mouth.max()) if len(mouth) else 0.0,
            "mouth_top3_mean": _mean_top3(mouth),
            "licking_hits_ge_0_005": int(np.sum(licking >= 0.005)),
            "licking_hits_ge_0_01": int(np.sum(licking >= 0.01)),
            "windows": rows,
            "vocal_gate_reuse": vocal_reuse,
        }

    del mlp, vc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def evaluate_many(paths):
    paths = [Path(p).resolve() for p in paths]
    aoxo = eval_aoxo(paths)
    laion = {}
    laion_error = None
    try:
        laion = eval_laion(paths)
    except Exception as exc:
        # LAION v2 is auxiliary. Missing/corrupt optional evidence must not
        # fail the whole semantic worker; the bridge can still use Aoxo and
        # its positive-only SED tie-break.
        laion_error = f"{type(exc).__name__}: {exc}"
    out = {}
    for path in paths:
        key = str(path)
        a = aoxo.get(key)
        l = laion.get(key)
        fused = classify_semantic_target_evidence(a, l)
        out[key] = {
            "engine": "asmr_semantic_target_evidence_v2_sed_confirmed",
            "decision_authority": "whole_track_target_evidence_only_no_interval_cuts",
            "state": fused["state"],
            "reason": fused["reason"],
            "fusion": fused,
            "aoxo": a,
            "laion": l,
            "laion_optional_error": laion_error,
        }
    return out


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: semantic_target_evidence_worker.py <request.json>")
    req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    paths = req.get("paths") or []
    try:
        out = evaluate_many(paths)
    except Exception as exc:
        out = {
            str(Path(p).resolve()): {
                "engine": "asmr_semantic_target_evidence_v2_sed_confirmed",
                "decision": "ERROR",
                "error": f"{type(exc).__name__}: {exc}",
            }
            for p in paths
        }
    sys.stdout.write(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
