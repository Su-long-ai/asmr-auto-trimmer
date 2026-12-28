from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REFINER = HERE / "resources" / "atst_partial_shadow_v1.npz"
GOOD_ISLAND_ENSEMBLE = HERE / "resources" / "atst_good_island_meta_ensemble_v1.joblib"
SR = 16000
WINDOW_S = 8.0
STRIDE_S = 8.0

STAGE_MEDIAN_MAX = -0.95
TRANSITION_PROB_MIN = 0.30
GMEAN_SCORE_MIN = 0.20
CANDIDATE_RATIO = 0.50

SPEECH_MEAN_MIN = 0.15
SPEECH_EXPAND_S = 0.25

_ATST = None
_SED = None
_GOOD_ISLAND = None


def _existing(*paths: Path) -> Path | None:
    for p in paths:
        if p and Path(p).exists():
            return Path(p)
    return None



def precise_model_pack_status() -> dict:
    """Cheap readiness check for the optional guarded FULL_DELETE model pack."""
    repo = _existing(
        Path(os.environ["ASMR_ATST_REPO"]).expanduser()
        if os.environ.get("ASMR_ATST_REPO") else None,
        HERE / "vendor" / "PretrainedSED",
        HERE / "third_party" / "PretrainedSED",
    )
    checkpoint = None
    if repo is not None:
        checkpoint = _existing(
            Path(os.environ["ASMR_ATST_CHECKPOINT"]).expanduser()
            if os.environ.get("ASMR_ATST_CHECKPOINT") else None,
            repo / "resources" / "ATST-F_strong_1.pt",
            HERE / "models" / "atst" / "ATST-F_strong_1.pt",
        )
    checkpoint_ok = bool(
        checkpoint is not None
        and checkpoint.is_file()
        and checkpoint.stat().st_size == 344480550
    )
    torchaudio_ok = False
    torchaudio_version = None
    torchaudio_error = None
    torchaudio_checked = bool(repo is not None and checkpoint_ok)
    if torchaudio_checked:
        try:
            import torchaudio
            torchaudio_version = str(getattr(torchaudio, "__version__", "unknown"))
            # Import the exact transforms required by the vendored ATST wrapper.
            from torchaudio.transforms import AmplitudeToDB, MelSpectrogram  # noqa:F401
            torchaudio_ok = True
        except Exception as exc:
            torchaudio_error = f"{type(exc).__name__}: {exc}"
    else:
        torchaudio_error = "not checked: optional ATST source/checkpoint unavailable"
    installer = HERE / "install_precise_model_pack.ps1"
    return {
        "ready": bool(repo is not None and checkpoint_ok and torchaudio_ok),
        "repo": str(repo) if repo is not None else None,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "checkpoint_ok": checkpoint_ok,
        "torchaudio_checked": torchaudio_checked,
        "torchaudio_ok": torchaudio_ok,
        "torchaudio_version": torchaudio_version,
        "torchaudio_error": torchaudio_error,
        "installer": str(installer) if installer.is_file() else None,
    }


def _atst_repo() -> Path:
    env = os.environ.get("ASMR_ATST_REPO")
    p = _existing(
        Path(env).expanduser() if env else None,
        HERE / "vendor" / "PretrainedSED",
        HERE / "third_party" / "PretrainedSED",
    )
    if p is None:
        raise FileNotFoundError(
            "ATST source not found. Set ASMR_ATST_REPO or install PretrainedSED "
            "under runtime/vendor/PretrainedSED."
        )
    return p.resolve()


def _atst_checkpoint(repo: Path) -> Path:
    env = os.environ.get("ASMR_ATST_CHECKPOINT")
    p = _existing(
        Path(env).expanduser() if env else None,
        repo / "resources" / "ATST-F_strong_1.pt",
        HERE / "models" / "atst" / "ATST-F_strong_1.pt",
    )
    if p is None:
        raise FileNotFoundError(
            "ATST-F_strong_1 checkpoint not found. Set ASMR_ATST_CHECKPOINT."
        )
    return p.resolve()


def _sed_repo() -> Path:
    env = os.environ.get("ASMR_ASMRSED_REPO")
    p = _existing(
        Path(env).expanduser() if env else None,
        HERE / "vendor" / "ASMR-Sound-Event-Detection",
        HERE / "third_party" / "ASMR-Sound-Event-Detection",
    )
    if p is None:
        raise FileNotFoundError(
            "ASMR SED source not found. Set ASMR_ASMRSED_REPO."
        )
    return p.resolve()


def _run(args):
    kw = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW
    return subprocess.run(args, **kw)


def _decode_mono(source: Path, start_s: float, *, bounded: bool = False) -> np.ndarray:
    ffmpeg_workers = ["-threads", "1", "-filter_threads", "1"] if bounded else []
    q = _run([
        "ffmpeg", "-v", "error", *ffmpeg_workers,
        "-ss", f"{float(start_s):.6f}", "-t", "8",
        "-i", str(source),
        "-ac", "1", "-ar", str(SR),
        "-f", "f32le", "pipe:1",
    ])
    if q.returncode:
        raise RuntimeError(q.stderr.decode("utf-8", "replace"))
    x = np.frombuffer(q.stdout, np.float32).copy()
    need = int(WINDOW_S * SR)
    if len(x) < need:
        x = np.pad(x, (0, need - len(x)))
    return np.ascontiguousarray(x[:need], dtype=np.float32)


def _decode_mono_batch(source: Path, rows: list[dict]) -> np.ndarray:
    # Keep independent input seeks/resampling: merged decode can change PCM.
    # Each FFmpeg process is limited to one decoder and filter worker.
    starts = [row["start_s"] for row in rows]
    if len(starts) == 1:
        return np.stack([_decode_mono(source, starts[0])])
    workers = min(4, len(starts), max(1, os.cpu_count() or 1))
    if workers == 1:
        return np.stack([_decode_mono(source, st) for st in starts])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        wav = list(pool.map(lambda st: _decode_mono(source, st, bounded=True), starts))
    return np.stack(wav)


def _decode_stereo(source: Path, start_s: float, seconds: float = 10.0) -> np.ndarray:
    q = _run([
        "ffmpeg", "-v", "error",
        "-ss", f"{float(start_s):.6f}", "-t", "8",
        "-i", str(source),
        "-ac", "2", "-ar", str(SR),
        "-f", "f32le", "pipe:1",
    ])
    if q.returncode:
        raise RuntimeError(q.stderr.decode("utf-8", "replace"))
    a = np.frombuffer(q.stdout, np.float32).copy()
    a = a[: len(a) // 2 * 2].reshape(-1, 2)
    need = int(seconds * SR)
    if len(a) < need:
        a = np.pad(a, ((0, need - len(a)), (0, 0)))
    return np.ascontiguousarray(a[:need], dtype=np.float32)


def _internal_windows(keep) -> list[dict]:
    out = []
    for seg_i, pair in enumerate(keep or []):
        a, b = map(float, pair)
        lo = a + 4.0
        hi = b - 12.0
        if hi < lo:
            continue
        starts = list(np.arange(lo, hi + 1e-6, STRIDE_S, dtype=float))
        last = b - 12.0
        if starts and abs(starts[-1] - last) > 1e-3:
            starts.append(last)
        for st in starts:
            out.append({
                "segment_index": int(seg_i),
                "start_s": float(st),
                "end_s": float(st + WINDOW_S),
            })
    return out


def _smooth(x, dt, sec=0.24):
    x = np.asarray(x, float)
    n = max(1, int(round(sec / max(float(dt), 1e-6))))
    if n <= 1:
        return x
    return np.convolve(x, np.ones(n) / n, mode="same")


def _locate(t, s, width=0.5, smooth_s=0.24):
    t = np.asarray(t, float)
    s = np.asarray(s, float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.04
    ss = _smooth(s, dt, smooth_s)
    lo = float(t.min() + 1.0)
    hi = float(t.max() - 1.0)
    center_idx = np.flatnonzero((t >= lo) & (t <= hi))
    if not len(center_idx):
        return None

    # ATST runtime trajectories are uniformly sampled. Vectorize the fixed
    # left/right median windows; retain the original loop as fallback for any
    # nonuniform caller.
    uniform = (
        len(t) > 2
        and np.allclose(np.diff(t), dt, rtol=0.0, atol=1e-9)
    )
    if uniform:
        # Match exactly:
        # left  = (t >= tc-width) & (t < tc)
        # right = (t >= tc)       & (t < tc+width)
        # Counts are constant for grid-aligned centers away from boundaries.
        i0 = int(center_idx[0])
        left0 = int(np.searchsorted(t, t[i0] - width, side="left"))
        right0 = int(np.searchsorted(t, t[i0], side="left"))
        right1 = int(np.searchsorted(t, t[i0] + width, side="left"))
        left_n = right0 - left0
        right_n = right1 - right0
        if left_n >= 2 and right_n >= 2:
            from numpy.lib.stride_tricks import sliding_window_view
            left_all = sliding_window_view(ss, left_n)
            right_all = sliding_window_view(ss, right_n)
            left_start = center_idx - left_n
            right_start = center_idx
            valid = (
                (left_start >= 0)
                & (right_start >= 0)
                & (right_start + right_n <= len(ss))
            )
            ci = center_idx[valid]
            if len(ci):
                ml = np.median(left_all[left_start[valid]], axis=1)
                mr = np.median(right_all[right_start[valid]], axis=1)
                signed = mr - ml
                contrast = np.abs(signed)
                order = np.lexsort((
                    np.abs(t[ci] - 4.0),
                    -contrast,
                ))
                k = int(order[0])
                return {
                    "pred_local_s": float(t[ci[k]]),
                    "contrast": float(contrast[k]),
                    "signed_contrast": float(signed[k]),
                    "pred_direction": "0->1" if signed[k] > 0 else "1->0",
                    "left_median": float(ml[k]),
                    "right_median": float(mr[k]),
                }

    cand = []
    for tc in t[center_idx]:
        left = (t >= tc - width) & (t < tc)
        right = (t >= tc) & (t < tc + width)
        if left.sum() < 2 or right.sum() < 2:
            continue
        ml = float(np.median(ss[left]))
        mr = float(np.median(ss[right]))
        signed = mr - ml
        cand.append((abs(signed), float(tc), signed, ml, mr))
    if not cand:
        return None
    cand.sort(key=lambda z: (-z[0], abs(z[1] - 4.0)))
    contrast, tc, signed, ml, mr = cand[0]
    return {
        "pred_local_s": tc,
        "contrast": float(contrast),
        "signed_contrast": float(signed),
        "pred_direction": "0->1" if signed > 0 else "1->0",
        "left_median": ml,
        "right_median": mr,
    }


_LOCATE_NOT_PROVIDED = object()


def _transition_features(t, s, located=_LOCATE_NOT_PROVIDED):
    t = np.asarray(t, float)
    s = np.asarray(s, float)
    q = lambda x: float(np.quantile(s, x))
    vals = [
        float(np.mean(s)), float(np.median(s)), float(np.std(s)),
        q(.1), q(.25), q(.75), q(.9),
        float(np.min(s)), float(np.max(s)),
        float(np.mean(s > 0)), float(np.mean(s > -1.2)),
        float(np.mean(s > -.95)), float(np.mean(s > -.5)),
    ]
    for a, b in ((0, 4), (4, 8)):
        vals.append(float(np.mean(s[(t >= a) & (t < b)])))
    for a, b in ((0, 4), (4, 8)):
        vals.append(float(np.median(s[(t >= a) & (t < b)])))
    for a, b in ((0, 8 / 3), (8 / 3, 16 / 3), (16 / 3, 8)):
        vals.append(float(np.median(s[(t >= a) & (t < b)])))
    for a, b in ((0, 2), (2, 4), (4, 6), (6, 8)):
        vals.append(float(np.median(s[(t >= a) & (t < b)])))
    vals.append(float(np.polyfit(t, s, 1)[0]) if len(t) > 1 else 0.0)
    vals.append(float(np.mean(np.abs(np.diff(s)))) if len(s) > 1 else 0.0)
    sm = _smooth(s, float(np.median(np.diff(t))), .24)
    vals.append(float(np.max(np.abs(np.diff(sm)))) if len(sm) > 1 else 0.0)
    p = (
        _locate(t, s, .5, .24)
        if located is _LOCATE_NOT_PROVIDED else located
    )
    if p is None:
        # This is not expected for normal 8s/200-frame inputs, but keep the
        # feature contract total if a degenerate trajectory is ever supplied.
        p = {
            "pred_local_s": 4.0,
            "contrast": 0.0,
            "signed_contrast": 0.0,
            "left_median": float(np.median(s)),
            "right_median": float(np.median(s)),
        }
    vals.extend([
        float(p["pred_local_s"] / 8),
        float(p["contrast"]),
        float(p["signed_contrast"]),
        float(max(p["left_median"], p["right_median"])),
        float(min(p["left_median"], p["right_median"])),
    ])
    return np.asarray(vals, dtype=np.float64)


def _candidates(t, s):
    t = np.asarray(t, float)
    ss = _smooth(s, float(np.median(np.diff(t))), .24)
    out = []
    for tc in t[(t >= 1.5) & (t <= 6.5)]:
        left = t < tc
        right = t >= tc
        if left.sum() < 2 or right.sum() < 2:
            continue
        ml = float(np.mean(ss[left]))
        mr = float(np.mean(ss[right]))
        diff = mr - ml
        balance = np.sqrt(left.sum() * right.sum()) / len(t)
        score = abs(diff) * balance
        out.append({
            "t": float(tc),
            "score": float(score),
            "signed": float(diff),
            "direction": "0->1" if diff > 0 else "1->0",
        })
    return out


def _pick(cand, ratio=CANDIDATE_RATIO):
    strongest = max(cand, key=lambda z: z["score"])
    direction = strongest["direction"]
    good = [
        z for z in cand
        if z["direction"] == direction
        and z["score"] >= ratio * strongest["score"]
    ]
    if direction == "0->1":
        return min(good, key=lambda z: z["t"]), strongest
    return max(good, key=lambda z: z["t"]), strongest


def _sigmoid(x):
    return float(1.0 / (1.0 + np.exp(-np.clip(float(x), -60, 60))))


def _load_atst():
    global _ATST
    if _ATST is not None:
        return _ATST
    import torch

    repo = _atst_repo()
    checkpoint = _atst_checkpoint(repo)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    import config
    import models.prediction_wrapper as prediction_wrapper
    from models.atstframe.ATSTF_wrapper import ATSTWrapper

    config.RESOURCES_FOLDER = str(checkpoint.parent)
    prediction_wrapper.RESOURCES_FOLDER = str(checkpoint.parent)
    net = prediction_wrapper.PredictionsWrapper(
        ATSTWrapper(), checkpoint=checkpoint.stem
    ).cuda().eval()

    if not REFINER.is_file():
        raise FileNotFoundError(f"frozen ATST refiner missing: {REFINER}")
    z0 = np.load(REFINER, allow_pickle=False)
    z = {k: np.asarray(z0[k]) for k in z0.files}
    _ATST = (torch, net, z)
    return _ATST


def _good_island_shape_features(t, s):
    """P67 shape vector, kept local to runtime so the frozen ensemble is portable."""
    t = np.asarray(t, float)
    s = np.asarray(s, float)
    q = np.isfinite(t) & np.isfinite(s)
    t, s = t[q], s[q]
    if not len(s):
        raise ValueError("empty ATST score trajectory")
    order = np.argsort(t)
    t, s = t[order], s[order]

    def max_roll_mean(width):
        # Same centered-window definition as the frozen P67 research feature,
        # but O(n) via prefix sums instead of materializing an O(n^2) mask.
        half = float(width) / 2.0
        lo = np.searchsorted(t, t - half - 1e-9, side="left")
        hi = np.searchsorted(t, t + half + 1e-9, side="right")
        count = hi - lo
        need = max(2, int(round((float(width) / .04) * .55)))
        prefix = np.r_[0.0, np.cumsum(s, dtype=np.float64)]
        means = (prefix[hi] - prefix[lo]) / np.maximum(count, 1)
        valid = count >= need
        if np.any(valid):
            return float(np.max(means[valid]))
        return float(np.mean(s))

    def run_stats(threshold):
        best = 0.0
        cur_start = None
        last = None
        count = 0
        for ti, si in zip(t, s):
            good = si >= threshold
            contiguous = last is None or ti - last <= .081
            if good and (cur_start is None or contiguous):
                if cur_start is None:
                    cur_start = float(ti)
            elif good:
                cur_start = float(ti)
            else:
                if cur_start is not None and last is not None:
                    dur = float(last - cur_start + .04)
                    best = max(best, dur)
                    if dur >= .20:
                        count += 1
                cur_start = None
            last = float(ti)
        if cur_start is not None and last is not None:
            dur = float(last - cur_start + .04)
            best = max(best, dur)
            if dur >= .20:
                count += 1
        return best, count

    vals = [
        float(np.mean(s)), float(np.median(s)),
        float(np.quantile(s, .1)), float(np.quantile(s, .25)),
        float(np.quantile(s, .75)), float(np.quantile(s, .9)),
        float(np.min(s)), float(np.max(s)), float(np.mean(s >= 0)),
    ]
    names = [
        "mean", "median", "q10", "q25", "q75", "q90",
        "min", "max", "frac_ge0",
    ]
    for width in (.25, .5, 1.0, 1.5, 2.0, 3.0):
        vals.append(max_roll_mean(width))
        names.append(f"max_roll_mean_{width:g}s")
    for threshold in (-1.0, -.5, 0.0, .5):
        vals.append(float(np.mean(s >= threshold)))
        names.append(f"frac_ge_{threshold:g}")
        longest, count = run_stats(threshold)
        vals.extend([float(longest), float(count)])
        names.extend([
            f"longest_ge_{threshold:g}_s",
            f"island_count_ge_{threshold:g}",
        ])
    vals.extend([
        vals[11] - vals[1],
        vals[13] - vals[1],
        float(np.std(s)),
        float(np.mean(np.abs(np.diff(s)))) if len(s) > 1 else 0.0,
    ])
    names.extend([
        "peak_1s_minus_median", "peak_2s_minus_median",
        "std", "mean_abs_diff",
    ])
    return np.asarray(vals, dtype=np.float64), names


def _load_good_island_ensemble():
    global _GOOD_ISLAND
    if _GOOD_ISLAND is not None:
        return _GOOD_ISLAND
    if not GOOD_ISLAND_ENSEMBLE.is_file():
        raise FileNotFoundError(
            f"frozen good-island ensemble missing: {GOOD_ISLAND_ENSEMBLE}"
        )
    import joblib
    _GOOD_ISLAND = joblib.load(GOOD_ISLAND_ENSEMBLE)
    # RF experts were trained with n_jobs=-1; for one-window inference,
    # thread scheduling dominates. Single-thread prediction is equivalent.
    for expert in _GOOD_ISLAND.get("experts", []):
        model = expert.get("bundle", (None, None, None))[2]
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1
    return _GOOD_ISLAND


def _ensemble_predict(bundle, X):
    typ, scaler, model = bundle
    A = scaler.transform(X) if scaler is not None else X
    return model.predict_proba(A)[:, 1]


def _full_delete_candidate_decision(frame_embedding, z):
    """Return an unguarded P44 FULL_DELETE candidate plus its shape vector."""
    X = (
        frame_embedding - z["stage_scaler_mean"].astype(np.float32)
    ) / np.maximum(z["stage_scaler_scale"].astype(np.float32), 1e-12)
    raw = (
        X @ z["stage_coef"].astype(np.float32)
        + float(z["stage_intercept"][0])
    ).astype(float)
    a, b = z["stage_score_calibration"].astype(float)
    score = a * raw + b
    stage_median = float(np.median(score))
    if stage_median > STAGE_MEDIAN_MAX:
        return {"action": "ABSTAIN", "stage_median": stage_median}

    t = (np.arange(len(score)) + .5) * (8.0 / len(score))
    f = _transition_features(t, score)
    ft = (
        f - z["transition_scaler_mean"].astype(float)
    ) / np.maximum(z["transition_scaler_scale"].astype(float), 1e-12)
    raw_logit = float(
        ft @ z["transition_coef"].astype(float)
        + float(z["transition_intercept"][0])
    )
    ca, cb = z["transition_logit_calibration"].astype(float)
    prob = _sigmoid(ca * raw_logit + cb)
    loc = _locate(t, score, .5, .24)
    if loc is None:
        return {
            "action": "ABSTAIN",
            "stage_median": stage_median,
            "transition_probability": prob,
        }
    keep_side = float(max(loc["left_median"], loc["right_median"]))
    if not (prob < TRANSITION_PROB_MIN and keep_side <= -1.30):
        return {
            "action": "ABSTAIN",
            "stage_median": stage_median,
            "transition_probability": prob,
            "keep_side": keep_side,
        }

    shape, names = _good_island_shape_features(t, score)
    ensemble = _load_good_island_ensemble()
    if names != list(ensemble["feature_names"]):
        raise RuntimeError("good-island feature contract mismatch")
    return {
        "action": "FULL_DELETE_CANDIDATE",
        "candidate_action": "FULL_DELETE",
        "stage_median": stage_median,
        "transition_probability": prob,
        "keep_side": keep_side,
        "_good_island_shape": shape,
        "good_island_shape_summary": {
            "q90": float(shape[names.index("q90")]),
            "peak_1s_minus_median": float(
                shape[names.index("peak_1s_minus_median")]
            ),
        },
    }


def _guard_full_delete_candidates(candidates):
    """Batch frozen P77 voting; preserves exact expert probabilities."""
    if not candidates:
        return []
    ensemble = _load_good_island_ensemble()
    X = np.stack([
        np.asarray(x["_good_island_shape"], dtype=np.float64)
        for x in candidates
    ])
    probs = []
    for expert in ensemble["experts"]:
        probs.append(_ensemble_predict(expert["bundle"], X))
    probs = np.stack(probs, axis=1)
    need = int(ensemble["rescue_votes_required"])

    out = []
    for i, row in enumerate(candidates):
        votes = []
        for j, expert in enumerate(ensemble["experts"]):
            p = float(probs[i, j])
            th = float(expert["threshold"])
            votes.append({
                "fold": int(expert["fold"]),
                "keep_probability": p,
                "threshold": th,
                "rescue": bool(p >= th),
            })
        n_rescue = sum(int(x["rescue"]) for x in votes)
        rescued = n_rescue >= need
        clean = {k: v for k, v in row.items() if k != "_good_island_shape"}
        clean.update({
            "good_island_rescue": bool(rescued),
            "good_island_rescue_votes": int(n_rescue),
            "good_island_votes_required": int(need),
            "good_island_vote_details": votes,
        })
        if rescued:
            clean["action"] = "ABSTAIN"
        else:
            clean["action"] = "FULL_DELETE"
            clean["base_delete_local_s"] = [0.0, 8.0]
        out.append(clean)
    return out


def _full_delete_shadow_decision(frame_embedding, z):
    """Single-window compatibility wrapper; run_shadow uses batched voting."""
    candidate = _full_delete_candidate_decision(frame_embedding, z)
    if candidate.get("candidate_action") != "FULL_DELETE":
        return candidate
    return _guard_full_delete_candidates([candidate])[0]


def _partial_decision(frame_embedding, z):
    X = (
        frame_embedding - z["stage_scaler_mean"].astype(np.float32)
    ) / np.maximum(z["stage_scaler_scale"].astype(np.float32), 1e-12)
    raw = (
        X @ z["stage_coef"].astype(np.float32)
        + float(z["stage_intercept"][0])
    ).astype(float)
    a, b = z["stage_score_calibration"].astype(float)
    score = a * raw + b
    stage_median = float(np.median(score))
    if stage_median > STAGE_MEDIAN_MAX:
        return {"action": "ABSTAIN", "stage_median": stage_median}

    t = (np.arange(len(score)) + .5) * (8.0 / len(score))
    f = _transition_features(t, score)
    ft = (
        f - z["transition_scaler_mean"].astype(float)
    ) / np.maximum(z["transition_scaler_scale"].astype(float), 1e-12)
    raw_logit = float(
        ft @ z["transition_coef"].astype(float)
        + float(z["transition_intercept"][0])
    )
    ca, cb = z["transition_logit_calibration"].astype(float)
    prob = _sigmoid(ca * raw_logit + cb)
    cand = _candidates(t, score)
    if not cand:
        return {
            "action": "ABSTAIN",
            "stage_median": stage_median,
            "transition_probability": prob,
        }
    pick, strongest = _pick(cand)
    if prob < TRANSITION_PROB_MIN or strongest["score"] < GMEAN_SCORE_MIN:
        return {
            "action": "ABSTAIN",
            "stage_median": stage_median,
            "transition_probability": prob,
            "strongest_gmean_score": float(strongest["score"]),
        }

    cut = float(pick["t"])
    direction = pick["direction"]
    local_delete = (
        [0.0, cut] if direction == "0->1" else [cut, 8.0]
    )
    return {
        "action": "PARTIAL",
        "stage_median": stage_median,
        "transition_probability": prob,
        "strongest_gmean_score": float(strongest["score"]),
        "cut_local_s": cut,
        "direction": direction,
        "base_delete_local_s": local_delete,
    }


def _combined_shadow_candidate_decision(frame_embedding, z):
    """Shared P44 computation for run_shadow with identical frozen semantics."""
    X = (
        frame_embedding - z["stage_scaler_mean"].astype(np.float32)
    ) / np.maximum(z["stage_scaler_scale"].astype(np.float32), 1e-12)
    raw = (
        X @ z["stage_coef"].astype(np.float32)
        + float(z["stage_intercept"][0])
    ).astype(float)
    a, b = z["stage_score_calibration"].astype(float)
    score = a * raw + b
    stage_median = float(np.median(score))
    if stage_median > STAGE_MEDIAN_MAX:
        return {"action": "ABSTAIN", "stage_median": stage_median}

    t = (np.arange(len(score)) + .5) * (8.0 / len(score))
    # P44 transition features already contain this locator. Compute once and
    # reuse it for the FULL_DELETE keep-side condition.
    loc = _locate(t, score, .5, .24)
    f = _transition_features(t, score, located=loc)
    ft = (
        f - z["transition_scaler_mean"].astype(float)
    ) / np.maximum(z["transition_scaler_scale"].astype(float), 1e-12)
    raw_logit = float(
        ft @ z["transition_coef"].astype(float)
        + float(z["transition_intercept"][0])
    )
    ca, cb = z["transition_logit_calibration"].astype(float)
    prob = _sigmoid(ca * raw_logit + cb)

    # FULL_DELETE is impossible when p>=0.30. Only then pay for the PARTIAL
    # candidate search. This is algebraically identical to the old order.
    if prob >= TRANSITION_PROB_MIN:
        cand = _candidates(t, score)
        if cand:
            pick, strongest = _pick(cand)
            if strongest["score"] >= GMEAN_SCORE_MIN:
                cut = float(pick["t"])
                direction = pick["direction"]
                local_delete = (
                    [0.0, cut] if direction == "0->1" else [cut, 8.0]
                )
                return {
                    "action": "PARTIAL",
                    "stage_median": stage_median,
                    "transition_probability": prob,
                    "strongest_gmean_score": float(strongest["score"]),
                    "cut_local_s": cut,
                    "direction": direction,
                    "base_delete_local_s": local_delete,
                }
            return {
                "action": "ABSTAIN",
                "stage_median": stage_median,
                "transition_probability": prob,
                "strongest_gmean_score": float(strongest["score"]),
            }
        return {
            "action": "ABSTAIN",
            "stage_median": stage_median,
            "transition_probability": prob,
        }

    keep_side = (
        float(max(loc["left_median"], loc["right_median"]))
        if loc is not None else None
    )
    if keep_side is not None and keep_side <= -1.30:
        shape, names = _good_island_shape_features(t, score)
        ensemble = _load_good_island_ensemble()
        if names != list(ensemble["feature_names"]):
            raise RuntimeError("good-island feature contract mismatch")
        return {
            "action": "FULL_DELETE_CANDIDATE",
            "candidate_action": "FULL_DELETE",
            "stage_median": stage_median,
            "transition_probability": prob,
            "keep_side": keep_side,
            "_good_island_shape": shape,
            "good_island_shape_summary": {
                "q90": float(shape[names.index("q90")]),
                "peak_1s_minus_median": float(
                    shape[names.index("peak_1s_minus_median")]
                ),
            },
        }

    return {
        "action": "ABSTAIN",
        "stage_median": stage_median,
        "transition_probability": prob,
        **({"keep_side": keep_side} if keep_side is not None else {}),
    }


def _load_sed():
    global _SED
    if _SED is not None:
        return _SED
    import torch

    repo = _sed_repo()
    src = repo / "src"
    checkpoint = repo / "last_checkpoint.pth"
    if not checkpoint.is_file():
        env = os.environ.get("ASMR_ASMRSED_CHECKPOINT")
        if env:
            checkpoint = Path(env).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError("ASMR SED checkpoint not found.")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from model import ResNetConformerSED

    ma = importlib.import_module("numpy.core.multiarray")
    dtype_types = list({
        type(np.dtype(x))
        for x in (
            "bool", "int8", "int16", "int32", "int64",
            "uint8", "uint16", "uint32", "uint64",
            "float16", "float32", "float64",
            "complex64", "complex128",
        )
    })
    safe = [(ma.scalar, "numpy._core.multiarray.scalar"), np.dtype, *dtype_types]
    with torch.serialization.safe_globals(safe):
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ResNetConformerSED(
        num_classes=len(ckpt["label_to_idx"]),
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
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    _SED = (torch, model, ckpt["label_to_idx"]["Speech"], device)
    return _SED


def _speech_max_mean(source: Path, start_s: float) -> float:
    torch, model, speech_i, device = _load_sed()
    stereo = _decode_stereo(source, start_s, 10.0)
    audio = np.stack([stereo[:, 0], stereo[:, 1]]).astype(np.float32)
    with torch.inference_mode():
        logits = model(torch.from_numpy(audio).to(device))
        prob = torch.sigmoid(logits).float().cpu().numpy()[:, :, speech_i]
    return float(max(prob[0].mean(), prob[1].mean()))


def run_shadow(source: Path, keep) -> dict:
    source = Path(source)
    windows = _internal_windows(keep)
    t0 = time.perf_counter()
    if not windows:
        return {
            "schema": "asmr_nextgen_atst_shadow_v1",
            "status": "NO_INTERNAL_WINDOWS",
            "production_applied": False,
            "windows_scored": 0,
            "partial_actions": [],
            "full_delete_actions": [],
            "full_delete_rescues": [],
            "timing_s": {"total": time.perf_counter() - t0},
        }

    torch, net, z = _load_atst()
    batch_size = int(os.environ.get("ASMR_ATST_BATCH", "16"))
    actions = []
    full_delete_actions = []
    full_delete_rescues = []
    full_delete_pending = []
    decode_s = infer_s = speech_s = guard_s = 0.0

    for bi in range(0, len(windows), batch_size):
        batch = windows[bi: bi + batch_size]
        td = time.perf_counter()
        wav = _decode_mono_batch(source, batch)
        decode_s += time.perf_counter() - td

        ti = time.perf_counter()
        with torch.inference_mode():
            x = torch.from_numpy(wav).cuda()
            # ATST's AmplitudeToDB(top_db=80) uses the tensor maximum when
            # applying its floor. Running mel_forward on a whole batch therefore
            # makes one window depend on unrelated batch neighbours. Normalize
            # each window independently, then batch only the transformer pass.
            spec = torch.cat(
                [net.mel_forward(x[j:j + 1]) for j in range(len(x))],
                dim=0,
            )
            H = net.model(spec).float().cpu().numpy()
        infer_s += time.perf_counter() - ti

        for row, emb in zip(batch, H):
            d = _combined_shadow_candidate_decision(emb, z)
            if d.get("action") != "PARTIAL":
                if d.get("candidate_action") == "FULL_DELETE":
                    full_delete_pending.append({**row, **d})
                continue

            cut = float(d["cut_local_s"])
            direction = d["direction"]
            base_local = list(d["base_delete_local_s"])

            speech_enabled = os.environ.get(
                "ASMR_NEXTGEN_SPEECH_EXPANSION", "0"
            ).strip().lower() in ("1", "true", "yes", "on")
            speech_mean = None
            speech_status = "DISABLED"
            expanded = False
            if speech_enabled:
                ts = time.perf_counter()
                try:
                    speech_mean = _speech_max_mean(source, row["start_s"])
                    speech_status = "OK"
                    expanded = speech_mean >= SPEECH_MEAN_MIN
                except Exception as exc:
                    speech_status = f"UNAVAILABLE: {type(exc).__name__}: {exc}"
                speech_s += time.perf_counter() - ts
            expanded_cut = cut
            if expanded:
                if direction == "0->1":
                    expanded_cut = min(8.0, cut + SPEECH_EXPAND_S)
                else:
                    expanded_cut = max(0.0, cut - SPEECH_EXPAND_S)
            expanded_local = (
                [0.0, expanded_cut]
                if direction == "0->1"
                else [expanded_cut, 8.0]
            )

            start = float(row["start_s"])
            actions.append({
                **row,
                **d,
                "max_channel_speech_mean": speech_mean,
                "speech_expansion_status": speech_status,
                "p60_speech_gate": bool(expanded),
                "p60_delta_s": SPEECH_EXPAND_S if expanded else 0.0,
                "expanded_cut_local_s": float(expanded_cut),
                "expanded_delete_local_s": expanded_local,
                "base_delete_source_s": [
                    start + base_local[0], start + base_local[1]
                ],
                "expanded_delete_source_s": [
                    start + expanded_local[0], start + expanded_local[1]
                ],
            })

    if full_delete_pending:
        tg = time.perf_counter()
        guarded = _guard_full_delete_candidates(full_delete_pending)
        guard_s += time.perf_counter() - tg
        for fd in guarded:
            start = float(fd["start_s"])
            audit = {
                **fd,
                "base_delete_source_s": [start, start + 8.0],
            }
            if fd.get("good_island_rescue"):
                full_delete_rescues.append(audit)
            elif fd.get("action") == "FULL_DELETE":
                full_delete_actions.append(audit)

    return {
        "schema": "asmr_nextgen_atst_shadow_v1",
        "authority": (
            "P44 PARTIAL behavior is unchanged. P44 FULL_DELETE is restored "
            "only as a shadow candidate and vetoed by the frozen P77 3/5 "
            "good-island meta ensemble. Optional P60 250ms Speech-guided "
            "expansion affects PARTIAL only when "
            "ASMR_NEXTGEN_SPEECH_EXPANSION=1. Shadow never changes KEEP."
        ),
        "status": "OK",
        "production_applied": False,
        "windows_scored": len(windows),
        "partial_actions": actions,
        "partial_action_count": len(actions),
        "full_delete_actions": full_delete_actions,
        "full_delete_action_count": len(full_delete_actions),
        "full_delete_rescues": full_delete_rescues,
        "full_delete_rescue_count": len(full_delete_rescues),
        "suggested_delete_s": float(sum(
            b - a
            for x in actions
            for a, b in [x["expanded_delete_source_s"]]
        )),
        "suggested_full_delete_s": float(sum(
            b - a
            for x in full_delete_actions
            for a, b in [x["base_delete_source_s"]]
        )),
        "timing_s": {
            "decode": decode_s,
            "atst_infer": infer_s,
            "speech_followup": speech_s,
            "full_delete_guard": guard_s,
            "total": time.perf_counter() - t0,
        },
    }



def _subtract_intervals(keep, deletes):
    """Subtract source-time delete intervals from a KEEP interval list."""
    cur = [
        [float(a), float(b)]
        for a, b in (keep or [])
        if float(b) - float(a) > 1e-9
    ]
    for da, db in sorted(
        ([float(a), float(b)] for a, b in (deletes or [])),
        key=lambda x: (x[0], x[1]),
    ):
        if db <= da:
            continue
        nxt = []
        for a, b in cur:
            if db <= a or da >= b:
                nxt.append([a, b])
                continue
            if da > a + 1e-9:
                nxt.append([a, min(da, b)])
            if db < b - 1e-9:
                nxt.append([max(db, a), b])
        cur = nxt
    return [
        [float(a), float(b)]
        for a, b in cur
        if float(b) - float(a) > 1e-6
    ]


def maybe_apply_guarded_full_delete_candidate(
    plan: dict, *, enabled=None
) -> dict:
    """Opt-in candidate application of guarded FULL_DELETE shadow actions.

    This never applies PARTIAL shadow actions. It is intentionally disabled by
    default and fail-safe: missing/error shadow data leaves KEEP untouched.
    The optional enabled argument overrides the environment fallback so
    batch/UI callers can be explicit and thread-safe.
    """
    if enabled is None:
        enabled = os.environ.get(
            "ASMR_NEXTGEN_GUARDED_FULLDELETE_CANDIDATE", "0"
        ).strip().lower() in ("1", "true", "yes", "on")
    enabled = bool(enabled)
    if not enabled:
        return plan

    shadow = plan.get("atst_partial_shadow") or {}
    original_keep = [
        [float(a), float(b)]
        for a, b in (plan.get("keep") or [])
    ]
    original_keep_s = float(sum(b - a for a, b in original_keep))
    meta = {
        "schema": "asmr_nextgen_guarded_fulldelete_candidate_v1",
        "enabled": True,
        "applied": False,
        "rollback_keep": original_keep,
        "rollback_keep_s": original_keep_s,
        "delete_intervals_source_s": [],
        "removed_s": 0.0,
        "reason": None,
    }

    if shadow.get("status") != "OK":
        meta["reason"] = "SHADOW_NOT_OK"
        plan["guarded_full_delete_candidate"] = meta
        return plan

    actions = shadow.get("full_delete_actions") or []
    deletes = []
    for row in actions:
        pair = row.get("base_delete_source_s")
        if (
            isinstance(pair, (list, tuple))
            and len(pair) == 2
            and float(pair[1]) > float(pair[0])
        ):
            deletes.append([float(pair[0]), float(pair[1])])

    if not deletes:
        meta["reason"] = "NO_GUARDED_FULL_DELETE_ACTIONS"
        plan["guarded_full_delete_candidate"] = meta
        return plan

    new_keep = _subtract_intervals(original_keep, deletes)
    new_keep_s = float(sum(b - a for a, b in new_keep))
    removed_s = max(0.0, original_keep_s - new_keep_s)
    meta.update({
        "applied": removed_s > 1e-9,
        "delete_intervals_source_s": deletes,
        "removed_s": removed_s,
        "reason": "APPLIED" if removed_s > 1e-9 else "NO_KEEP_OVERLAP",
    })
    plan["keep"] = new_keep
    plan["keep_s"] = new_keep_s
    duration = float(plan.get("duration_s") or 0.0)
    plan["keep_ratio"] = float(new_keep_s / max(duration, 1e-9))
    plan["guarded_full_delete_candidate"] = meta
    shadow["candidate_applied"] = bool(meta["applied"])
    shadow["candidate_removed_s"] = float(removed_s)
    # Keep the historical meaning of production_applied=False. This is an
    # explicit opt-in candidate path, not the default production behavior.
    shadow["production_applied"] = False
    return plan


def maybe_attach_shadow(source: Path, plan: dict, *, enabled=None) -> dict:
    if enabled is None:
        shadow_enabled = os.environ.get(
            "ASMR_NEXTGEN_ATST_SHADOW", "0"
        ).strip().lower() in ("1", "true", "yes", "on")
        candidate_enabled = os.environ.get(
            "ASMR_NEXTGEN_GUARDED_FULLDELETE_CANDIDATE", "0"
        ).strip().lower() in ("1", "true", "yes", "on")
        enabled = shadow_enabled or candidate_enabled
    if not bool(enabled):
        return plan
    try:
        plan["atst_partial_shadow"] = run_shadow(source, plan.get("keep") or [])
    except Exception as exc:
        plan["atst_partial_shadow"] = {
            "schema": "asmr_nextgen_atst_shadow_v1",
            "status": "ERROR",
            "production_applied": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return plan
