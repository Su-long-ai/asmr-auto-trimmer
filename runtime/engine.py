from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None
import joblib
import numpy as np
import torch

APP_VERSION = "0.2.0"
HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
M2D_REPO = HERE / "third_party" / "m2d"
M2D_WEIGHT = HERE / "external" / "m2d_clap_2025" / "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025" / "checkpoint-30.pth"
MODEL_V13 = MODELS / "fresh_preference_ranker_candidate_v13.joblib"
MODEL_V17 = MODELS / "fresh_preference_ranker_candidate_v17_machine.joblib"
MODEL_V7 = MODELS / "fresh_preference_ranker_final_v7.joblib"
MODEL_STEREO_V4 = MODELS / "stereo_pair_preference_head_v4_textonly.joblib"
CLAP_MODEL_ID = "laion/clap-htsat-unfused"
V7_KEEP_THRESHOLD = 0.50
V8_CLAP_FLOOR = 0.35
V9_LOW_V7_CUTOFF = 0.95
V9_LOW_V7_CLAP_THRESHOLD = 0.53
V9_SCAN_WINDOW_S = 12.0
V9_SCAN_STRIDE_S = 6.0
V9_SCAN_PHASE_S = 3.0
CLAP_SR = 48000
CLAP_SUBWINDOW_S = 2.0
CLAP_SUBWINDOW_HOP_S = 1.0
CACHE = HERE / "cache" / "decision_features"

SR = 16000
BLOCK_S = 10.0
BLOCK_N = int(SR * BLOCK_S)
FRAME_S = 10 / 62
POOL_S = 2.0
STRIDE_S = 1.0
WIN = max(1, round(POOL_S / FRAME_S))
STR = max(1, round(STRIDE_S / FRAME_S))

AUDIO_EXTS = {
    ".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".alac"
}

_M2D = None
_SENSEVOICE = None
_CLAP_MODEL = None
_CLAP_PROCESSOR = None
_STEREO_HEAD = None


def log(msg: str) -> None:
    print(msg, flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def hidden_run(args, **kwargs):
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs.setdefault("creationflags", subprocess.CREATE_NO_WINDOW)
    return subprocess.run(args, **kwargs)


def ffmpeg() -> str:
    if imageio_ffmpeg is not None:
        return imageio_ffmpeg.get_ffmpeg_exe()
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise RuntimeError("ffmpeg not found; run setup.ps1 to install the bundled runtime dependency.")


def merge_spans(spans, gap=0.0):
    out = []
    for a, b in sorted((float(a), float(b)) for a, b in spans if float(b) > float(a)):
        if not out or a > out[-1][1] + gap:
            out.append([a, b])
        else:
            out[-1][1] = max(out[-1][1], b)
    return out


def subtract_spans(spans, cuts, min_len=0.0):
    cur = merge_spans(spans, 0.001)
    for ca, cb in merge_spans(cuts, 0.001):
        nxt = []
        for a, b in cur:
            if cb <= a or ca >= b:
                nxt.append([a, b])
                continue
            if ca > a:
                nxt.append([a, ca])
            if cb < b:
                nxt.append([cb, b])
        cur = nxt
    return [[a, b] for a, b in cur if b - a >= min_len]


def overlap(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def unit(v):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def feature_cache_key(src: Path) -> str:
    st = src.stat()
    raw = f"{src.resolve()}|{st.st_size}|{st.st_mtime_ns}|v1"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_m2d_model(device: torch.device):
    global _M2D
    if _M2D is None:
        if not M2D_REPO.is_dir():
            raise RuntimeError(
                f"M2D runtime missing: {M2D_REPO}. Run setup.ps1 from the runtime folder."
            )
        if not M2D_WEIGHT.is_file():
            raise RuntimeError(
                f"M2D-CLAP weight missing: {M2D_WEIGHT}. Run setup.ps1 from the runtime folder."
            )
        sys.path.insert(0, str(M2D_REPO))
        from examples.portable_m2d import PortableM2D

        log(f"[model] Loading M2D-CLAP-2025 on {device} ...")
        _M2D = PortableM2D(str(M2D_WEIGHT)).to(device).eval()
    return _M2D


def decode_and_encode_frames(src: Path, device: torch.device):
    model = get_m2d_model(device)
    batch_size = 6 if device.type == "cuda" else 1
    proc = subprocess.Popen(
        [
            ffmpeg(),
            "-v", "error",
            "-i", str(src),
            "-ac", "1",
            "-ar", str(SR),
            "-f", "f32le",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW") else 0),
    )
    assert proc.stdout is not None
    bytes_per_block = BLOCK_N * 4
    blocks = []
    valids = []
    parts = []
    total_samples = 0

    def flush():
        nonlocal blocks, valids, parts
        if not blocks:
            return
        b = torch.from_numpy(np.stack(blocks)).to(device)
        with torch.inference_mode():
            features = model(b).float().cpu().numpy()
        for one, valid in zip(features, valids):
            nv = max(1, min(len(one), int(np.ceil(valid / BLOCK_N * len(one)))))
            parts.append(one[:nv].astype(np.float16))
        blocks = []
        valids = []

    while True:
        buf = proc.stdout.read(bytes_per_block)
        if not buf:
            break
        audio = np.frombuffer(buf, dtype="<f4").copy()
        valid = len(audio)
        total_samples += valid
        if valid < BLOCK_N:
            audio = np.pad(audio, (0, BLOCK_N - valid))
        blocks.append(audio[:BLOCK_N].astype(np.float32))
        valids.append(valid)
        if len(blocks) >= batch_size:
            flush()

    flush()
    stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr is not None else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg decode failed for {src}:\n{stderr[-2000:]}")
    if not parts:
        raise RuntimeError(f"No decodable audio in {src}")
    return np.concatenate(parts, axis=0), total_samples / SR


def pool_frames(frames16):
    total = len(frames16)
    if total <= WIN:
        starts = [0]
        width = min(WIN, total)
    else:
        starts = list(range(0, total - WIN + 1, STR))
        width = WIN
        if starts[-1] != total - WIN:
            starts.append(total - WIN)
    xs = []
    for start in starts:
        x = np.asarray(frames16[start:start + width], dtype=np.float32).mean(axis=0)
        xs.append(unit(x))
    x = np.stack(xs).astype(np.float32)
    centers = np.asarray(starts, dtype=float) * FRAME_S + width * FRAME_S / 2
    return x, centers


def extract_decision_features(src: Path, device: torch.device):
    CACHE.mkdir(parents=True, exist_ok=True)
    cp = CACHE / f"{feature_cache_key(src)}.npz"
    if cp.is_file() and cp.stat().st_size > 0:
        z = np.load(cp)
        return (
            z["features"].astype(np.float32),
            z["centers"].astype(np.float64),
            float(z["duration"]),
            True,
        )

    t0 = time.perf_counter()
    frames16, duration = decode_and_encode_frames(src, device)
    x, centers = pool_frames(frames16)
    np.savez_compressed(
        cp,
        features=x.astype(np.float16),
        centers=centers.astype(np.float32),
        duration=np.float64(duration),
    )
    log(f"[features] {src.name}: {duration:.1f}s encoded in {time.perf_counter()-t0:.1f}s")
    return x, centers, duration, False


def score_interval(model, x, centers, a, b):
    half = POOL_S / 2
    weights = np.maximum(0, np.minimum(centers + half, b) - np.maximum(centers - half, a))
    idx = np.flatnonzero(weights > 0)
    if len(idx) == 0:
        feat = x[int(np.argmin(np.abs(centers - (a + b) / 2)))].copy()
    else:
        feat = unit(np.average(x[idx], axis=0, weights=weights[idx]))
    return float(model.predict_proba(feat.reshape(1, -1))[0, 1])



def get_stereo_clap(device: torch.device):
    """Load the exact LAION CLAP path used to validate the V9 stereo head."""
    global _CLAP_MODEL, _CLAP_PROCESSOR, _STEREO_HEAD
    if _CLAP_MODEL is None:
        from transformers import ClapModel, ClapProcessor

        target = "cuda" if device.type == "cuda" else "cpu"
        log(f"[model] Loading LAION CLAP stereo V9 encoder on {target} ...")
        _CLAP_PROCESSOR = ClapProcessor.from_pretrained(CLAP_MODEL_ID)
        _CLAP_MODEL = ClapModel.from_pretrained(CLAP_MODEL_ID).to(device).eval()
    if _STEREO_HEAD is None:
        _STEREO_HEAD = joblib.load(MODEL_STEREO_V4)
    return _CLAP_MODEL, _CLAP_PROCESSOR, _STEREO_HEAD


def stereo_v9_features(el, er, text_emb, left_rms, right_rms):
    el = np.asarray(el, dtype=np.float32)
    er = np.asarray(er, dtype=np.float32)
    te = np.asarray(text_emb, dtype=np.float32)
    sl = el @ te.T
    sr = er @ te.T
    txt = []
    for k in range(te.shape[0]):
        txt.extend([
            np.maximum(sl[:, k], sr[:, k]),
            np.minimum(sl[:, k], sr[:, k]),
            np.abs(sl[:, k] - sr[:, k]),
            (sl[:, k] + sr[:, k]) * 0.5,
        ])
    txt = np.stack(txt, axis=1)
    cross = np.maximum(sl[:, 0] + sr[:, 2], sr[:, 0] + sl[:, 2])
    cross2 = np.maximum(sl[:, 1] + sr[:, 3], sr[:, 1] + sl[:, 3])
    same = np.maximum(sl[:, 0] + sl[:, 2], sr[:, 0] + sr[:, 2])
    same2 = np.maximum(sl[:, 1] + sl[:, 3], sr[:, 1] + sr[:, 3])
    opp1 = (sl[:, 0] - sl[:, 2]) + (sr[:, 2] - sr[:, 0])
    opp2 = (sr[:, 0] - sr[:, 2]) + (sl[:, 2] - sl[:, 0])
    opposed = np.maximum(opp1, opp2)
    cross_mat = np.stack(
        [cross, cross2, same, same2, cross - same, cross2 - same2, opposed],
        axis=1,
    )
    lr = np.asarray(left_rms, dtype=np.float32)
    rr = np.asarray(right_rms, dtype=np.float32)
    rms = np.stack([
        np.log10(lr + 1e-8),
        np.log10(rr + 1e-8),
        np.abs(np.log10(lr + 1e-8) - np.log10(rr + 1e-8)),
    ], axis=1)
    return np.concatenate([txt, cross_mat, rms], axis=1).astype(np.float32)


def v9_scan_starts(duration: float, candidate_spans):
    last = float(duration) - V9_SCAN_WINDOW_S
    if last < V9_SCAN_PHASE_S - 1e-6:
        return []
    starts = []
    st = V9_SCAN_PHASE_S
    while st <= last + 1e-6:
        en = st + V9_SCAN_WINDOW_S
        if any(overlap(st, en, a, b) > 0 for a, b in candidate_spans):
            starts.append(round(float(st), 3))
        st += V9_SCAN_STRIDE_S
    return starts


def _rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float32) ** 2) + 1e-12))


def _merge_contiguous_starts(starts, max_gap=1.01):
    if not starts:
        return []
    starts = sorted(float(x) for x in starts)
    runs = []
    cur = [starts[0]]
    for st in starts[1:]:
        if st - cur[-1] <= max_gap:
            cur.append(st)
        else:
            runs.append(cur)
            cur = [st]
    runs.append(cur)
    return runs


def score_clap_subwindows(src: Path, starts, device: torch.device):
    """Score each unique 2 s stereo subwindow once using exact V9 CLAP preprocessing."""
    if not starts:
        return {}
    import librosa

    clap, processor, head = get_stereo_clap(device)
    required = sorted({round(float(x), 3) for x in starts})
    out = {}
    need = int(round(CLAP_SUBWINDOW_S * CLAP_SR))

    for run in _merge_contiguous_starts(required):
        for base in range(0, len(run), 64):
            ss = run[base:base + 64]
            a = float(ss[0])
            b = float(ss[-1] + CLAP_SUBWINDOW_S)
            wave, _ = librosa.load(
                str(src), sr=CLAP_SR, mono=False, offset=a, duration=max(0.0, b - a)
            )
            if wave.ndim == 1:
                wave = np.stack([wave, wave], axis=0)
            elif wave.shape[0] == 1:
                wave = np.repeat(wave, 2, axis=0)
            elif wave.shape[0] > 2:
                wave = wave[:2]
            required_samples = int(round((b - a) * CLAP_SR))
            if wave.shape[1] < required_samples:
                wave = np.pad(wave, ((0, 0), (0, required_samples - wave.shape[1])))
            wave = np.asarray(wave, dtype=np.float32)

            left = []
            right = []
            left_rms = []
            right_rms = []
            for st in ss:
                i0 = max(0, int(round((float(st) - a) * CLAP_SR)))
                l = np.asarray(wave[0, i0:i0 + need], dtype=np.float32)
                r = np.asarray(wave[1, i0:i0 + need], dtype=np.float32)
                if len(l) < need:
                    l = np.pad(l, (0, need - len(l)))
                if len(r) < need:
                    r = np.pad(r, (0, need - len(r)))
                left.append(l)
                right.append(r)
                left_rms.append(_rms(l))
                right_rms.append(_rms(r))

            # This exact call (not padding=True) is numerically equivalent to
            # the AudioSetFit path used during V9 validation.
            inputs = processor(
                audio=left + right,
                sampling_rate=CLAP_SR,
                return_tensors="pt",
            )
            inputs = {
                k: v.to(device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }
            with torch.inference_mode():
                emb = clap.get_audio_features(**inputs)
                if not isinstance(emb, torch.Tensor):
                    emb = emb.pooler_output if hasattr(emb, "pooler_output") else emb[0]
                emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
                emb = emb.detach().cpu().numpy().astype(np.float32)

            n = len(left)
            feat = stereo_v9_features(
                emb[:n], emb[n:], head["text_embeddings"], left_rms, right_rms
            )
            prob = head["classifier"].predict_proba(feat)[:, 1]
            for st, value in zip(ss, prob):
                out[round(float(st), 3)] = float(value)
    return out


def apply_v9_preference_veto(src: Path, track, model7, device: torch.device):
    """Apply V9 only as a deletion layer on already discovered machine-V3 candidates.

    This deliberately preserves the prospective contract: V9 never promotes a V7 reject.
    """
    candidate = track["candidate"]
    if not candidate:
        return [], [], []

    starts = v9_scan_starts(track["duration"], candidate)
    probes = []
    needed = []
    for st in starts:
        en = st + V9_SCAN_WINDOW_S
        v7 = score_interval(model7, track["x"], track["centers"], st, en)
        row = {
            "source": [st, en],
            "v7_p_keep": v7,
            "v7_keep": bool(v7 >= V7_KEEP_THRESHOLD),
            "clap_mean": None,
            "v9_keep": None,
            "incremental_veto": False,
        }
        probes.append(row)
        if row["v7_keep"]:
            sub = [
                round(st + i * CLAP_SUBWINDOW_HOP_S, 3)
                for i in range(
                    int(round(
                        (V9_SCAN_WINDOW_S - CLAP_SUBWINDOW_S) / CLAP_SUBWINDOW_HOP_S
                    )) + 1
                )
            ]
            row["_substarts"] = sub
            needed.extend(sub)

    clap_scores = score_clap_subwindows(src, needed, device)
    cuts = []
    for row in probes:
        if not row["v7_keep"]:
            row["decision"] = "NO_V9_AUTHORITY_V7_REJECT"
            continue
        vals = np.asarray([clap_scores[x] for x in row.pop("_substarts")], dtype=np.float64)
        cm = float(vals.mean())
        row["clap_mean"] = cm
        row["clap_min"] = float(vals.min())
        row["clap_p10"] = float(np.quantile(vals, 0.10))
        keep = (
            cm >= V8_CLAP_FLOOR
            and (
                row["v7_p_keep"] >= V9_LOW_V7_CUTOFF
                or cm >= V9_LOW_V7_CLAP_THRESHOLD
            )
        )
        row["v9_keep"] = bool(keep)
        row["incremental_veto"] = not keep
        row["decision"] = "KEEP" if keep else "DELETE_V9_INCREMENTAL_VETO"
        if not keep:
            cuts.append(row["source"])

    cuts = merge_spans(cuts, 0.0)
    remaining = subtract_spans(candidate, cuts, 4.0)
    return remaining, cuts, probes


def machine_v3_candidates(src: Path, model13, model17, device: torch.device):
    x, centers, duration, cache_hit = extract_decision_features(src, device)
    log(f"[score] {src.name}: {'cache' if cache_hit else 'fresh'}")

    core_windows = []
    for st in np.arange(0, max(0, duration - 12) + 1e-6, 3.0):
        st = float(st)
        en = st + 12
        s13 = score_interval(model13, x, centers, st, en)
        s17 = score_interval(model17, x, centers, st, en)
        if s13 >= 0.85 and s17 >= 0.98:
            core_windows.append([st, en])
    core = merge_spans(core_windows, 1.0)

    micro = []
    for a, b in core:
        lo = max(0.0, a - 3.0)
        hi = min(duration, b + 3.0)
        for st in np.arange(lo, max(lo, hi - 3.0) + 1e-6, 1.0):
            st = float(st)
            en = st + 3.0
            s13 = score_interval(model13, x, centers, st, en)
            s17 = score_interval(model17, x, centers, st, en)
            strong = s13 >= 0.85 and s17 >= 0.98
            salvage = s13 >= 0.80 and s17 >= 0.995
            if strong or salvage:
                micro.append([st, en])
    local_micro = merge_spans(micro, 1.01)

    candidate = []
    for a, b in local_micro:
        if any(overlap(a, b, x0 - 3, y0 + 3) > 0 for x0, y0 in core):
            candidate.append([a, b])
    candidate = [[a, b] for a, b in merge_spans(candidate, 1.01) if b - a >= 4.0]
    return {
        "x": x,
        "centers": centers,
        "duration": duration,
        "core": core,
        "candidate": candidate,
    }


def get_sensevoice(device: torch.device):
    global _SENSEVOICE
    if _SENSEVOICE is None:
        from funasr import AutoModel

        target = "cuda:0" if device.type == "cuda" else "cpu"
        log(f"[model] Loading SenseVoiceSmall/FSMN-VAD on {target} ...")
        _SENSEVOICE = AutoModel(
            model="iic/SenseVoiceSmall",
            trust_remote_code=False,
            vad_model="fsmn-vad",
            vad_kwargs={"max_single_segment_time": 30000},
            device=target,
            disable_update=True,
        )
    return _SENSEVOICE


def extract_channel_window(src: Path, a: float, b: float, ch: int, out: Path):
    hidden_run(
        [
            ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{a:.6f}", "-t", f"{b-a:.6f}",
            "-i", str(src), "-vn",
            "-af", f"pan=mono|c0=c{ch}",
            "-ar", "16000", "-c:a", "pcm_s16le",
            str(out),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def speech_intervals(result, duration):
    spans = []
    for z in result.get("timestamp") or []:
        if isinstance(z, (list, tuple)) and len(z) >= 2:
            a = max(0.0, float(z[0]) / 1000)
            b = min(duration, float(z[1]) / 1000)
            if b > a:
                spans.append([a, b])
    return merge_spans(spans, 0.20)


def speech_stats(result, duration):
    spans = speech_intervals(result, duration)
    total = sum(b - a for a, b in spans)
    count = len(spans)
    extent = (spans[-1][1] - spans[0][0]) if spans else 0.0
    reject = (
        total >= 3.0
        or (count >= 3 and extent >= 3.0 and total >= 0.5)
        or (count >= 6 and extent >= 2.0)
        or extent >= 5.0
    )
    return {
        "intervals": spans,
        "total_s": total,
        "count": count,
        "span_s": extent,
        "text": result.get("text", ""),
        "reject_raw": bool(reject),
    }


def apply_speech_veto(src: Path, track, model17, device: torch.device):
    candidate = track["candidate"]
    if not candidate:
        return [], [], []

    with tempfile.TemporaryDirectory(prefix="asmr_speech_") as td:
        temp = Path(td)
        probes = []
        meta = []
        for si, (a, b) in enumerate(candidate):
            width = min(12.0, b - a)
            starts = list(np.arange(a, max(a, b - width) + 1e-6, 6.0))
            if not starts:
                starts = [a]
            last = max(a, b - width)
            if abs(starts[-1] - last) > 0.05:
                starts.append(last)
            for wi, st in enumerate(starts):
                en = min(b, float(st) + width)
                for ch in (0, 1):
                    f = temp / f"s{si:03d}_w{wi:03d}_c{ch}.wav"
                    extract_channel_window(src, float(st), en, ch, f)
                    probes.append(str(f))
                    meta.append((si, wi, ch, float(st), en))

        sv = get_sensevoice(device)
        results = sv.generate(
            input=probes,
            language="ja",
            use_itn=True,
            batch_size_s=180,
            merge_vad=True,
            merge_length_s=12,
            output_timestamp=True,
            disable_pbar=True,
        )

        grouped = {}
        for m, r in zip(meta, results):
            si, wi, ch, a, b = m
            grouped.setdefault((si, wi, a, b), []).append(
                {"channel": "L" if ch == 0 else "R", **speech_stats(r, b - a)}
            )

        checks = []
        cuts = []
        for (si, wi, a, b), channels in grouped.items():
            raw_reject = any(z["reject_raw"] for z in channels)
            max_total = max(z["total_s"] for z in channels)
            s17 = score_interval(model17, track["x"], track["centers"], a, b)
            sparse_rescue = raw_reject and max_total <= 0.25 and s17 >= 0.98
            reject = raw_reject and not sparse_rescue
            checks.append(
                {
                    "source": [a, b],
                    "channels": channels,
                    "v17": s17,
                    "raw_reject": raw_reject,
                    "sparse_rescue": sparse_rescue,
                    "reject": reject,
                }
            )
            if reject:
                cuts.append([a, b])

    cuts = merge_spans(cuts, 1.5)
    final = subtract_spans(candidate, cuts, 4.0)
    return final, cuts, checks


def collect_audio(input_path: Path):
    if input_path.is_file():
        if input_path.suffix.lower() not in AUDIO_EXTS:
            raise ValueError(f"Unsupported audio file: {input_path}")
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(input_path)
    files = [
        p for p in input_path.rglob("*")
        if p.is_file()
        and p.suffix.lower() in AUDIO_EXTS
        and "_ASMR_" not in p.name
        and "_processed" not in str(p.parent).lower()
    ]
    return sorted(files, key=lambda p: str(p.relative_to(input_path)).lower())


def crossfade_length(prev_len, next_len):
    return max(0.03, min(0.08, prev_len / 4, next_len / 4))


def render_segments(segments, output: Path):
    if not segments:
        return None
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="asmr_render_") as td:
        temp = Path(td)
        extracted = []
        for i, seg in enumerate(segments):
            src = Path(seg["source"])
            a = float(seg["start"])
            b = float(seg["end"])
            wav = temp / f"{i:04d}.wav"
            hidden_run(
                [
                    ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
                    "-ss", f"{a:.6f}", "-t", f"{b-a:.6f}", "-i", str(src),
                    "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(wav)
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            extracted.append((wav, b - a))

        args = [ffmpeg(), "-hide_banner", "-loglevel", "error", "-y"]
        for wav, _ in extracted:
            args += ["-i", str(wav)]

        filt = []
        for i in range(len(extracted)):
            filt.append(f"[{i}:a]asetpts=PTS-STARTPTS[k{i}]")
        if len(extracted) == 1:
            filt.append("[k0]anull[out]")
        else:
            prev = "k0"
            for i in range(1, len(extracted)):
                d = crossfade_length(extracted[i - 1][1], extracted[i][1])
                lab = f"x{i}"
                filt.append(f"[{prev}][k{i}]acrossfade=d={d:.6f}:c1=qsin:c2=qsin[{lab}]")
                prev = lab
            filt.append(f"[{prev}]anull[out]")

        fs = temp / "render.filter.txt"
        fs.write_text(";\n".join(filt), encoding="utf-8")
        tmp = output.with_suffix(".tmp.m4a")
        args += [
            "-filter_complex_script", str(fs),
            "-map", "[out]",
            "-ar", "48000", "-ac", "2",
            "-c:a", "aac", "-b:a", "128k",
            str(tmp),
        ]
        hidden_run(args, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        hidden_run(
            [ffmpeg(), "-hide_banner", "-v", "error", "-i", str(tmp), "-f", "null", "-"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        os.replace(tmp, output)
    return output


def main():
    ap = argparse.ArgumentParser(description="Preference-trained automatic ASMR trimmer (Machine-Only V4 / V9 veto)")
    ap.add_argument("--input", required=True, help="Audio file or album folder")
    ap.add_argument("--output", required=True, help="Output directory")
    ap.add_argument("--cpu", action="store_true", help="Force CPU (much slower)")
    args = ap.parse_args()

    src_root = Path(args.input).expanduser().resolve()
    out_dir = Path(args.output).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for required in (MODEL_V13, MODEL_V17, MODEL_V7, MODEL_STEREO_V4):
        if not required.is_file():
            raise FileNotFoundError(f"Missing model: {required}")

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda:0")
    log(f"[app] ASMR Auto Trimmer v{APP_VERSION}")
    log(f"[device] {device}")
    if device.type == "cuda":
        log(f"[gpu] {torch.cuda.get_device_name(0)}")
    else:
        log("[warning] CUDA unavailable; CPU mode works but M2D inference can be slow.")

    model13 = joblib.load(MODEL_V13)["model"]
    model17 = joblib.load(MODEL_V17)["model"]
    model7 = joblib.load(MODEL_V7)["model"]

    files = collect_audio(src_root)
    if not files:
        raise RuntimeError("No supported audio files found.")
    log(f"[input] {len(files)} audio file(s)")

    all_segments = []
    tracks_manifest = []
    for idx, src in enumerate(files, 1):
        log(f"[{idx}/{len(files)}] {src.name}")
        track = machine_v3_candidates(src, model13, model17, device)
        v9_candidate, preference_cuts, preference_checks = apply_v9_preference_veto(
            src, track, model7, device
        )
        track_after_v9 = dict(track)
        track_after_v9["candidate"] = v9_candidate
        final, speech_cuts, speech_checks = apply_speech_veto(
            src, track_after_v9, model17, device
        )
        log(
            f"[keep] {src.name}: {sum(b-a for a,b in final):.1f}s / "
            f"{track['duration']:.1f}s ({len(final)} segment(s)); "
            f"V9 veto={len(preference_cuts)}"
        )
        for a, b in final:
            all_segments.append({"source": str(src), "start": a, "end": b})
        tracks_manifest.append(
            {
                "source": str(src),
                "source_sha256": sha256(src),
                "duration_s": track["duration"],
                "core_spans": track["core"],
                "candidate_spans_machine_v3": track["candidate"],
                "candidate_spans_after_v9": v9_candidate,
                "preference_v9_cuts": preference_cuts,
                "preference_v9_checks": preference_checks,
                "speech_cuts": speech_cuts,
                "final_spans": final,
                "final_source_s": sum(b - a for a, b in final),
                "speech_checks": speech_checks,
            }
        )

    if not all_segments:
        raise RuntimeError("The Machine-Only V4 policy found no segments worth keeping.")

    if src_root.is_dir():
        base = src_root.name
    else:
        base = src_root.stem
    safe = "".join(c if c not in '<>:"/\\|?*' else "_" for c in base).strip()[:100] or "ASMR"
    output = out_dir / f"{safe}_ASMR_machine_v4_128k.m4a"

    log(f"[render] {len(all_segments)} segment(s) -> {output.name}")
    render_segments(all_segments, output)

    manifest = {
        "schema": "asmr_auto_trimmer_machine_v4_v1",
        "app_version": APP_VERSION,
        "inference_authority": "FULLY_AUTOMATIC_NO_PER_ALBUM_HUMAN_OVERRIDE",
        "policy": {
            "discovery": "trusted Machine-V3 core: 12s/3s V13+V17 with local 3s boundary refinement",
            "preference_v9": "12s/6s phase=3; V9 has incremental veto authority only when V7>=0.5; require CLAP>=0.35 and, when V7<0.95, CLAP>=0.53",
            "stereo_v9": "LAION CLAP left/right embeddings + project stereo semantic head; whole-stereo preference semantics",
            "speech_veto": "per-channel SenseVoice/FSMN-VAD after V9; whole stereo window rejected on dense/long speech; sparse rescue only with V17>=0.98",
            "channel_policy": "no single-channel rescue; a bad channel rejects the whole stereo window",
            "output": "AAC 128k, 48kHz stereo, qsin crossfades",
        },
        "device": str(device),
        "input": str(src_root),
        "output": str(output),
        "output_sha256": sha256(output),
        "output_size_bytes": output.stat().st_size,
        "model_heads": {
            "v13_sha256": sha256(MODEL_V13),
            "v17_sha256": sha256(MODEL_V17),
            "v7_sha256": sha256(MODEL_V7),
            "stereo_v4_sha256": sha256(MODEL_STEREO_V4),
        },
        "tracks": tracks_manifest,
        "total_final_source_s": sum(seg["end"] - seg["start"] for seg in all_segments),
        "segments": all_segments,
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    log(f"[done] {output}")
    log(f"[manifest] {manifest_path}")
    log(f"[size] {output.stat().st_size / 1024 / 1024:.2f} MiB")


if __name__ == "__main__":
    main()
