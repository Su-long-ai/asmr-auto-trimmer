from __future__ import annotations

from collections.abc import Callable

import numpy as np

from absolute_quiet_shadow import analyze_from_rms
from product_quality_short_island import classify_short_island

TARGET_ANCHOR_CONTEXT_SECONDS = 14.0
TARGET_ANCHOR_PRE_SECONDS = 5.0
TARGET_ANCHOR_SCORE_MIN = 0.80
TARGET_ANCHOR_REFERENCE_MARGIN_MIN = 0.15
TARGET_ANCHOR_SPEECH_MAX = 0.05
TARGET_ANCHOR_GLOBAL_MEDIAN_MAX_DBFS = -38.0
FRAME_SECONDS = 0.5


def _context_interval(
    anchor_start: float,
    duration_s: float,
    *,
    context_s: float = TARGET_ANCHOR_CONTEXT_SECONDS,
    pre_s: float = TARGET_ANCHOR_PRE_SECONDS,
) -> tuple[float, float]:
    duration_s = max(0.0, float(duration_s))
    context_s = max(0.0, min(float(context_s), duration_s))
    if context_s <= 0.0:
        return 0.0, 0.0
    a = max(0.0, float(anchor_start) - float(pre_s))
    b = min(duration_s, a + context_s)
    if b - a < context_s:
        a = max(0.0, b - context_s)
    return float(a), float(b)


def target_anchor_candidates(target_gate: dict) -> list[dict]:
    """Build bounded local-quality candidates from existing target evidence."""
    duration = float(target_gate.get("duration", 0.0) or 0.0)
    out: list[dict] = []
    for w in target_gate.get("windows", []) or []:
        score = float(w.get("target_score", 0.0) or 0.0)
        speech = float(w.get("speech_score", 0.0) or 0.0)
        margin = float(w.get("reference_margin", 0.0) or 0.0)
        if (
            score < TARGET_ANCHOR_SCORE_MIN
            or speech > TARGET_ANCHOR_SPEECH_MAX
            or margin < TARGET_ANCHOR_REFERENCE_MARGIN_MIN
        ):
            continue
        anchor = float(w.get("start", 0.0) or 0.0)
        a, b = _context_interval(anchor, duration)
        if b <= a:
            continue
        out.append(
            {
                "start": a,
                "end": b,
                "duration": b - a,
                "anchor_start": anchor,
                "target_score": score,
                "speech_score": speech,
                "reference_margin": margin,
                "source": "post_clean_target_high_confidence",
            }
        )
    return out


def _analyze_candidate_audio(audio: np.ndarray, sr: int) -> dict:
    """Run the existing absolute-quiet detector on one candidate waveform."""
    sr = int(sr)
    y = np.asarray(audio, dtype=np.float32)
    if sr <= 0 or not len(y):
        return {
            "engine": "absolute_quiet_shadow_v3_extreme_core",
            "decision_authority": "EXTREME_CORE_ONLY",
            "global": {},
            "candidates": [],
            "extreme_candidates": [],
        }
    hop = max(1, int(round(FRAME_SECONDS * sr)))
    times: list[float] = []
    rms: list[float] = []
    for i in range(0, len(y), hop):
        chunk = y[i : min(len(y), i + hop)]
        if len(chunk) < max(16, hop // 4):
            continue
        times.append((i + len(chunk) / 2.0) / sr)
        rms.append(float(np.sqrt(np.mean(chunk * chunk) + 1e-12)))
    return analyze_from_rms(times, rms, len(y) / sr)


def _candidate_quiet_analysis(
    audio: np.ndarray,
    sr: int,
    start_s: float,
    end_s: float,
) -> dict:
    """Compatibility helper for callers that already decoded the full track."""
    sr = int(sr)
    a = max(0, int(round(float(start_s) * sr)))
    b = min(len(audio), int(round(float(end_s) * sr)))
    return _analyze_candidate_audio(np.asarray(audio)[a:b], sr)


def _evaluate_candidate(candidate: dict, audio: np.ndarray, sr: int) -> dict:
    quiet = _analyze_candidate_audio(audio, sr)
    broad_quiet_raw = bool(quiet.get("candidates") or [])
    quiet_global = quiet.get("global") or {}
    global_median_dbfs = float(quiet_global.get("median_dbfs", 0.0) or 0.0)
    broad_quiet = bool(
        broad_quiet_raw
        and global_median_dbfs <= TARGET_ANCHOR_GLOBAL_MEDIAN_MAX_DBFS
    )
    decision, reason = classify_short_island(
        duration_s=float(candidate["duration"]),
        broad_quiet=broad_quiet,
        yamnet_severe_max=0.0,
    )
    return {
        **candidate,
        "decision": decision,
        "reason": reason,
        "broad_quiet": broad_quiet,
        "broad_quiet_raw": broad_quiet_raw,
        "global_median_guard_dbfs": TARGET_ANCHOR_GLOBAL_MEDIAN_MAX_DBFS,
        "quiet_global": quiet_global,
        "quiet_candidate_count": len(quiet.get("candidates") or []),
        "extreme_quiet": bool(quiet.get("extreme_candidates") or []),
    }


def evaluate_target_anchor_quality_from_loader(
    target_gate: dict,
    load_segment: Callable[[float, float], np.ndarray],
    sr: int,
) -> dict:
    """Evaluate target-anchored quality while decoding only candidate windows."""
    rows = []
    for candidate in target_anchor_candidates(target_gate):
        audio = load_segment(float(candidate["start"]), float(candidate["end"]))
        rows.append(_evaluate_candidate(candidate, audio, sr))
    reject = [r for r in rows if r["decision"] == "REJECT_FINAL_QUALITY"]
    return {
        "engine": "product_quality_target_anchor_v2_global_median_guard",
        "authority": "TARGET_ANCHORED_SHORT_ISLAND_SHADOW",
        "candidate_count": len(rows),
        "reject_count": len(reject),
        "candidates": rows,
        "reject_intervals": [[float(r["start"]), float(r["end"])] for r in reject],
    }


def evaluate_target_anchor_quality(
    audio: np.ndarray,
    sr: int,
    target_gate: dict,
) -> dict:
    """Compatibility wrapper for already-decoded whole-track audio."""
    sr = int(sr)

    def load_segment(start_s: float, end_s: float) -> np.ndarray:
        a = max(0, int(round(float(start_s) * sr)))
        b = min(len(audio), int(round(float(end_s) * sr)))
        return np.asarray(audio)[a:b]

    return evaluate_target_anchor_quality_from_loader(target_gate, load_segment, sr)
