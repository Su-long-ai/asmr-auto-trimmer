from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parent
ASSET = ROOT / "v070_boundary_raw1_head_v1.npz"
META = ROOT / "v070_boundary_raw1_head_v1.json"

EDGE_S = 0.8
KEEP_THRESHOLD = 0.5
RAW_EDGE_MEAN_KEEP = 0.60
MIN_EDGE_KEEP_RUN_S = 0.75
MIN_SHRINK_S = 1.00
MIN_DELETE_REMAIN_S = 0.75
AUTHORITY = "V070_RAW1_SHRINK_ONLY_SHADOW_NOT_PRODUCTION"

_MODEL = None


def _load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    if not ASSET.is_file() or not META.is_file():
        raise FileNotFoundError("v0.7 boundary raw1 runtime asset is missing")
    meta = json.loads(META.read_text(encoding="utf-8"))
    got = hashlib.sha256(ASSET.read_bytes()).hexdigest()
    if got.lower() != str(meta.get("artifact_sha256") or "").lower():
        raise RuntimeError("v0.7 boundary raw1 artifact hash mismatch")
    z = np.load(ASSET)
    proj = z["projection"].astype(np.float32)
    coef = z["coef"].astype(np.float32).reshape(-1)
    intercept = float(z["intercept"].reshape(-1)[0])
    frame_s = float(z["frame_s"])
    _MODEL = (proj, coef, intercept, frame_s, meta)
    return _MODEL


def score_raw_frames(frames: np.ndarray) -> np.ndarray:
    """Return frozen final p_keep for M2D raw frame vectors."""
    proj, coef, intercept, _, _ = _load_model()
    x = np.asarray(frames, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != proj.shape[1]:
        raise ValueError(f"unexpected raw-frame shape {x.shape}; expected (*,{proj.shape[1]})")
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    q = x @ proj.T
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    logit = q @ coef + intercept
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0)))


def _edge_stats(p: np.ndarray, frame_s: float, left: bool):
    n = max(1, int(np.ceil(EDGE_S / frame_s)))
    q = p[:n] if left else p[-n:][::-1]
    run = 0
    for v in q:
        if float(v) >= KEEP_THRESHOLD:
            run += 1
        else:
            break
    return {
        "mean": float(np.mean(q)),
        "keep_run_s": float(run * frame_s),
        "strong_keep": bool(
            run * frame_s >= MIN_EDGE_KEEP_RUN_S
            or float(np.mean(q)) >= RAW_EDGE_MEAN_KEEP
        ),
        "frames": int(len(q)),
    }


def refine_from_scores(start: float, end: float, centers: Iterable[float], p_keep: Iterable[float], direction_hint: str | None = None):
    """Propose a shrink-only replacement for one existing production delete span.

    The proposal can only remove deletion from one edge. It can never extend the
    production deletion or create a new delete span.
    """
    start = float(start)
    end = float(end)
    c = np.asarray(list(centers), dtype=float)
    p = np.asarray(list(p_keep), dtype=float)
    if end <= start or len(c) < 2 or len(c) != len(p):
        return {"action": "NO_CHANGE", "reason": "invalid_scores", "original": [start, end]}

    inside = (c >= start) & (c <= end)
    c = c[inside]
    p = p[inside]
    if len(c) < 2:
        return {"action": "NO_CHANGE", "reason": "insufficient_frames", "original": [start, end]}

    _, _, _, frame_s, _ = _load_model()
    L = _edge_stats(p, frame_s, True)
    R = _edge_stats(p, frame_s, False)
    meta = {
        "authority": AUTHORITY,
        "original": [start, end],
        "left_edge": L,
        "right_edge": R,
        "threshold": KEEP_THRESHOLD,
        "shrink_only": True,
    }

    meta["direction_hint"] = direction_hint

    # Runtime may provide a direction hint from adjacent 6 s lattice windows.
    # A hint is only permission to inspect that edge; the raw edge itself must
    # still independently look KEEP-like. Without a hint we require exactly one
    # KEEP-like edge, preserving the conservative standalone behavior.
    if direction_hint == "RIGHT_KEEP":
        if not R["strong_keep"]:
            return {**meta, "action": "NO_CHANGE", "reason": "hinted_right_edge_not_keep"}
        use_right = True
    elif direction_hint == "LEFT_KEEP":
        if not L["strong_keep"]:
            return {**meta, "action": "NO_CHANGE", "reason": "hinted_left_edge_not_keep"}
        use_right = False
    else:
        if L["strong_keep"] == R["strong_keep"]:
            return {**meta, "action": "NO_CHANGE", "reason": "edge_ambiguous"}
        use_right = bool(R["strong_keep"])

    if use_right:
        # Existing delete is LEFT of a KEEP transition. The last upward crossing
        # is the keep-protective raw boundary used by the frozen envelope family.
        idx = [
            i for i in range(len(p) - 1)
            if p[i] < KEEP_THRESHOLD <= p[i + 1]
        ]
        if not idx:
            return {**meta, "action": "NO_CHANGE", "reason": "no_up_keep_crossing"}
        i = idx[-1]
        boundary = float(c[i] + (KEEP_THRESHOLD - p[i]) * (c[i + 1] - c[i]) / (p[i + 1] - p[i]))
        new = [start, min(end, boundary)]
        direction = "TRIM_RIGHT_KEEP"
    else:
        # Existing delete is RIGHT of a KEEP transition. The last downward
        # crossing is conservative for preserving the KEEP edge.
        idx = [
            i for i in range(len(p) - 1)
            if p[i] >= KEEP_THRESHOLD > p[i + 1]
        ]
        if not idx:
            return {**meta, "action": "NO_CHANGE", "reason": "no_down_delete_crossing"}
        i = idx[-1]
        boundary = float(c[i] + (KEEP_THRESHOLD - p[i]) * (c[i + 1] - c[i]) / (p[i + 1] - p[i]))
        new = [max(start, boundary), end]
        direction = "TRIM_LEFT_KEEP"

    if new[1] - new[0] < MIN_DELETE_REMAIN_S:
        return {**meta, "action": "NO_CHANGE", "reason": "delete_remainder_too_short", "candidate": new}
    shrink = (end - start) - (new[1] - new[0])
    if shrink < MIN_SHRINK_S:
        return {**meta, "action": "NO_CHANGE", "reason": "shrink_below_minimum", "candidate": new}

    # Hard subset assertion: the shadow proposal must be contained by production.
    if new[0] < start - 1e-9 or new[1] > end + 1e-9:
        raise AssertionError("shrink-only contract violated")
    return {
        **meta,
        "action": "SHRINK",
        "direction": direction,
        "boundary": boundary,
        "proposal": new,
        "rescued_s": float(shrink),
    }


def _source_raw_frames(path: Path):
    # Reuse the established M2D raw-frame cache/extractor. New sources get one
    # decode + one M2D pass; existing sources are cache hits.
    from asmr_v2_shadow import extract_fulltrack_frames
    return extract_fulltrack_frames(Path(path).resolve())


def refine_region(path: Path, region: dict, direction_hint: str | None = None):
    """Score a production V13 residual region and return a non-destructive shadow proposal."""
    a = float(region["start"])
    b = float(region["end"])
    frames, duration, timing = _source_raw_frames(Path(path))
    _, _, _, frame_s, _ = _load_model()
    centers = (np.arange(len(frames), dtype=float) + 0.5) * frame_s
    lo = max(0, int(np.searchsorted(centers, a - EDGE_S, side="left")))
    hi = min(len(frames), int(np.searchsorted(centers, b + EDGE_S, side="right")))
    if hi - lo < 2:
        return {"action": "NO_CHANGE", "reason": "insufficient_source_frames", "original": [a, b]}
    p = score_raw_frames(np.asarray(frames[lo:hi], dtype=np.float32))
    out = refine_from_scores(a, b, centers[lo:hi], p, direction_hint=direction_hint)
    out["source"] = str(Path(path).resolve())
    out["duration_s"] = float(duration)
    out["timing"] = timing
    return out


def infer_direction_hint(windows: list[dict], region: dict, stride_s: float = 6.0):
    """Infer which edge is KEEP from the already-computed production lattice."""
    a = float(region["start"])
    by_start = {round(float(w.get("span", [0, 0])[0]), 6): w for w in windows or []}

    def state(w):
        if not isinstance(w, dict):
            return "UNKNOWN"
        if bool(w.get("v12_stereoasym_veto")) or bool(w.get("v13_temporal_pair_veto")):
            return "DELETE"
        if bool(w.get("v12_stereoasym_eligible")):
            return "KEEP"
        # Interior exact-12 windows that never reached V12 eligibility are
        # V11/V7-side non-KEEP support. Terminal/unknown geometry stays unknown.
        sp = w.get("span") or []
        if len(sp) == 2 and abs((float(sp[1]) - float(sp[0])) - 12.0) <= 0.15:
            return "DELETE"
        return "UNKNOWN"

    left = state(by_start.get(round(a - stride_s, 6)))
    right = state(by_start.get(round(a + stride_s, 6)))
    if left == "DELETE" and right == "KEEP":
        return "RIGHT_KEEP", {"left": left, "right": right}
    if left == "KEEP" and right == "DELETE":
        return "LEFT_KEEP", {"left": left, "right": right}
    return None, {"left": left, "right": right}


def refine_v13_regions(path: Path, regions: list[dict], windows: list[dict] | None = None):
    out = []
    for r in regions or []:
        if r.get("type") != "v13_temporal_pair_second_family_veto":
            continue
        hint, neighbor = infer_direction_hint(windows or [], r) if windows is not None else (None, {})
        z = refine_region(Path(path), r, direction_hint=hint)
        z["neighbor_context"] = neighbor
        out.append({**z, "region": r})
    return out
