from __future__ import annotations

import math
from typing import Iterable

import numpy as np

FRAME_S = 0.5
WINDOW_S = 8.0
STEP_S = 1.0
ACTIVE_DBFS = -50.0
MAX_ACTIVE_FRAC = 0.85
MAX_MEDIAN_DBFS = -42.5
PERCEPTUAL_MAX_MEDIAN_DBFS = -38.0
MIN_CONSECUTIVE_BAD_WINDOWS = 2
EXTREME_MAX_WINDOW_RMS_DBFS = -45.0
EXTREME_MAX_P90_DBFS = -38.0
EXTREME_MIN_CONSECUTIVE_WINDOWS = 2


def _to_dbfs(rms):
    a = np.asarray(list(rms), dtype=float)
    return 20.0 * np.log10(np.maximum(a, 1e-12))


def analyze_from_rms(times: Iterable[float], rms: Iterable[float], duration: float):
    """Human-calibrated absolute loudness detector.

    Broad perceptual-quiet candidates remain shadow-only.  A much stricter
    extreme-quiet core has interval-cut authority: at least two consecutive
    8 s windows must have RMS <= -45 dBFS and p90 frame loudness <= -38 dBFS.
    This split is calibrated from blinded human review so useful quiet edges
    are not swallowed by the broader proposal envelope.
    """
    t = np.asarray(list(times), dtype=float)
    v = np.asarray(list(rms), dtype=float)
    if len(t) == 0 or len(t) != len(v):
        return {
            "engine": "absolute_quiet_shadow_v3_extreme_core",
            "decision_authority": "EXTREME_CORE_ONLY",
            "global": {},
            "candidates": [],
            "extreme_candidates": [],
        }
    db = _to_dbfs(v)
    frame_s = float(np.median(np.diff(t))) if len(t) > 1 else FRAME_S
    frame_s = max(0.05, frame_s)
    win_n = max(2, int(round(WINDOW_S / frame_s)))
    step_n = max(1, int(round(STEP_S / frame_s)))

    global_metrics = {
        "active_gt_m50": float(np.mean(db > ACTIVE_DBFS)),
        "median_dbfs": float(np.median(db)),
        "p25_dbfs": float(np.percentile(db, 25)),
        "frame_seconds": frame_s,
        "frame_count": int(len(db)),
    }

    rows = []
    if len(db) < win_n:
        starts = [0]
        win_n = len(db)
    else:
        starts = list(range(0, len(db) - win_n + 1, step_n))

    for i in starts:
        j = min(len(db), i + win_n)
        w = db[i:j]
        active = float(np.mean(w > ACTIVE_DBFS))
        median = float(np.median(w))
        window_rms = float(
            20.0 * np.log10(max(float(np.sqrt(np.mean(v[i:j] ** 2))), 1e-12))
        )
        p90 = float(np.percentile(w, 90))
        sparse_quiet = active <= MAX_ACTIVE_FRAC and median <= MAX_MEDIAN_DBFS
        sustained_low_level = median <= PERCEPTUAL_MAX_MEDIAN_DBFS
        extreme_quiet = (
            window_rms <= EXTREME_MAX_WINDOW_RMS_DBFS
            and p90 <= EXTREME_MAX_P90_DBFS
        )
        bad = sparse_quiet or sustained_low_level
        a = max(0.0, float(t[i]) - frame_s / 2.0)
        b = min(float(duration), float(t[j - 1]) + frame_s / 2.0)
        rows.append({
            "start": a,
            "end": b,
            "active_gt_m50": active,
            "median_dbfs": median,
            "window_rms_dbfs": window_rms,
            "p90_dbfs": p90,
            "sparse_quiet": bool(sparse_quiet),
            "sustained_low_level": bool(sustained_low_level),
            "extreme_quiet": bool(extreme_quiet),
            "bad": bool(bad),
        })

    # Require consecutive bad rolling windows, then merge their coverage.
    groups = []
    i = 0
    while i < len(rows):
        if not rows[i]["bad"]:
            i += 1
            continue
        j = i + 1
        while j < len(rows) and rows[j]["bad"]:
            j += 1
        if j - i >= MIN_CONSECUTIVE_BAD_WINDOWS:
            block = rows[i:j]
            groups.append({
                "start": float(block[0]["start"]),
                "end": float(block[-1]["end"]),
                "span": float(block[-1]["end"] - block[0]["start"]),
                "bad_window_count": int(len(block)),
                "min_active_gt_m50": float(min(x["active_gt_m50"] for x in block)),
                "median_active_gt_m50": float(np.median([x["active_gt_m50"] for x in block])),
                "max_median_dbfs": float(max(x["median_dbfs"] for x in block)),
                "median_dbfs": float(np.median([x["median_dbfs"] for x in block])),
            })
        i = max(j, i + 1)

    extreme_groups = []
    i = 0
    while i < len(rows):
        if not rows[i]["extreme_quiet"]:
            i += 1
            continue
        j = i + 1
        while j < len(rows) and rows[j]["extreme_quiet"]:
            j += 1
        if j - i >= EXTREME_MIN_CONSECUTIVE_WINDOWS:
            block = rows[i:j]
            extreme_groups.append({
                "start": float(block[0]["start"]),
                "end": float(block[-1]["end"]),
                "span": float(block[-1]["end"] - block[0]["start"]),
                "strong_window_count": int(len(block)),
                "max_window_rms_dbfs": float(max(x["window_rms_dbfs"] for x in block)),
                "max_p90_dbfs": float(max(x["p90_dbfs"] for x in block)),
                "median_window_rms_dbfs": float(
                    np.median([x["window_rms_dbfs"] for x in block])
                ),
            })
        i = max(j, i + 1)

    return {
        "engine": "absolute_quiet_shadow_v3_extreme_core",
        "decision_authority": "EXTREME_CORE_ONLY",
        "thresholds": {
            "window_s": WINDOW_S,
            "step_s": STEP_S,
            "active_dbfs": ACTIVE_DBFS,
            "max_active_frac": MAX_ACTIVE_FRAC,
            "max_median_dbfs": MAX_MEDIAN_DBFS,
            "perceptual_max_median_dbfs": PERCEPTUAL_MAX_MEDIAN_DBFS,
            "min_consecutive_bad_windows": MIN_CONSECUTIVE_BAD_WINDOWS,
            "extreme_max_window_rms_dbfs": EXTREME_MAX_WINDOW_RMS_DBFS,
            "extreme_max_p90_dbfs": EXTREME_MAX_P90_DBFS,
            "extreme_min_consecutive_windows": EXTREME_MIN_CONSECUTIVE_WINDOWS,
        },
        "global": global_metrics,
        "candidates": groups,
        "extreme_candidates": extreme_groups,
    }
