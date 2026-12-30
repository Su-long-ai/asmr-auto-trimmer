from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
HEADS_NPZ = HERE / "nextgen_runtime_heads_v1.npz"
HEADS_META = HERE / "nextgen_runtime_heads_v1.json"
DECISION_CACHE = HERE / ".v2_shadow_cache" / "m2d_decision_v1"


def _apply_launcher_reuse_profile():
    """Mirror launcher environment injection for direct CLI/shadow execution."""
    from inference_backend import backend
    if os.environ.get("ASMR_BACKEND") or backend()=="directml":return
    local = os.environ.get("LOCALAPPDATA")
    if not local:
        return
    profile = Path(local) / "ASMR-Auto-Trimmer" / "reuse-profile.env"
    if not profile.is_file():
        return
    try:
        for raw in profile.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"')
            if key and value and key.startswith("ASMR_"):
                os.environ.setdefault(key, value)
    except Exception:
        # Direct CLI fallback only. The launcher remains the authoritative
        # validator/injector for packaged product execution.
        return


_apply_launcher_reuse_profile()


def _source_key(source):
    p=Path(source)
    st=p.stat()
    payload=f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha256(payload.encode()).hexdigest()


def _load_decision_cache(source):
    """Light cache path that avoids importing torch/M2D on cache hits."""
    from inference_backend import backend,cache_path
    cp=cache_path(source) if backend()=="directml" else DECISION_CACHE/f"{_source_key(source)}.npz"
    if not cp.is_file() or cp.stat().st_size<=0:
        return None
    z=np.load(cp)
    return (
        z["features"].astype(np.float32),
        z["centers"].astype(np.float64),
        float(z["duration"]),
        {"cache_hit":True,"cache_kind":"decision","decode_s":0.0,"encode_s":0.0},
    )


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def _unit_rows(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def _rolling_unit(features, centers, span_s):
    """Match the frozen P1/P2 local multiscale feature recipe."""
    F = np.asarray(features, dtype=np.float32)
    c = np.asarray(centers, dtype=np.float64)
    n = len(F)
    if n == 0:
        return F.copy()
    stride = float(np.median(np.diff(c))) if n > 1 else 1.0
    half = max(0, int(round((float(span_s) / stride - 1.0) / 2.0)))
    cs = np.vstack([
        np.zeros((1, F.shape[1]), dtype=np.float32),
        np.cumsum(F, axis=0, dtype=np.float32),
    ])
    ii = np.arange(n)
    a = np.maximum(0, ii - half)
    b = np.minimum(n, ii + half + 1)
    out = (cs[b] - cs[a]) / (b - a)[:, None]
    return _unit_rows(out).astype(np.float32)


def _rolling_units(features, centers, spans_s):
    """Compute multiple rolling-unit views from one float32 prefix sum.

    This is algebraically and numerically identical to calling _rolling_unit
    once per span: the shared prefix sum is produced by the exact same
    np.cumsum call and only the downstream window indexing differs.
    """
    F=np.asarray(features,dtype=np.float32)
    c=np.asarray(centers,dtype=np.float64)
    spans=tuple(float(x) for x in spans_s)
    n=len(F)
    if n==0:
        return [F.copy() for _ in spans]
    stride=float(np.median(np.diff(c))) if n>1 else 1.0
    cs=np.empty((n+1,F.shape[1]),dtype=np.float32)
    cs[0]=0.0
    np.cumsum(F,axis=0,dtype=np.float32,out=cs[1:])
    ii=np.arange(n)
    out=[]
    for span_s in spans:
        half=max(0,int(round((span_s/stride-1.0)/2.0)))
        a=np.maximum(0,ii-half)
        b=np.minimum(n,ii+half+1)
        A=(cs[b]-cs[a])/(b-a)[:,None]
        out.append(_unit_rows(A).astype(np.float32))
    return out


def _rolling_units_serial(features, centers, spans_s, *,block_rows=128):
    """Yield one C-ordered rolling view at a time from the stock float32 prefix.

    Working temporaries contain at most block_rows rows. Keep stock division
    promotion and row normalization order; do not replace with a reciprocal
    multiplication. Caller should release each view after its fitted projection.
    """
    if type(block_rows) is not int or block_rows<1:
        raise ValueError("block_rows must be a positive integer")
    F=np.asarray(features,dtype=np.float32)
    c=np.asarray(centers,dtype=np.float64)
    spans=tuple(float(x) for x in spans_s)
    n=len(F)
    if n==0:
        for _ in spans:yield F.copy()
        return
    stride=float(np.median(np.diff(c))) if n>1 else 1.0
    cs=np.empty((n+1,F.shape[1]),dtype=np.float32,order="C")
    cs[0]=0.
    np.cumsum(F,axis=0,dtype=np.float32,out=cs[1:])
    for seconds in spans:
        view=np.empty(F.shape,dtype=np.float32,order="C")
        half=max(0,int(round((seconds/stride-1.0)/2.0)))
        for lo in range(0,n,block_rows):
            hi=min(n,lo+block_rows)
            i=np.arange(lo,hi)
            a=np.maximum(0,i-half)
            b=np.minimum(n,i+half+1)
            value=(cs[b]-cs[a])/(b-a)[:,None]
            view[lo:hi]=_unit_rows(value)
            del value
        yield view
        del view


def _moving_mean(x, n):
    x = np.asarray(x, dtype=np.float64)
    if n <= 1:
        return x.copy()
    n = int(n)
    left = n // 2
    right = n - 1 - left
    xp = np.pad(x, (left, right), mode="edge")
    cs = np.r_[0.0, np.cumsum(xp, dtype=np.float64)]
    return (cs[n:] - cs[:-n]) / n


def _select_segments(utility, frame_s, segment_cost, min_keep_s):
    """O(n) exact DP: kept utility minus fixed cost per kept segment."""
    u = np.asarray(utility, dtype=np.float64).reshape(-1)
    n = len(u)
    if n == 0:
        return []
    if frame_s <= 0:
        raise ValueError("frame_s must be positive")
    if segment_cost < 0:
        raise ValueError("segment_cost must be non-negative")
    min_frames = max(1, int(math.ceil(float(min_keep_s) / frame_s - 1e-12)))

    P = np.empty(n + 1, dtype=np.float64)
    P[0] = 0.0
    np.cumsum(u * frame_s, out=P[1:])
    best = np.zeros(n + 1, dtype=np.float64)
    prev = np.full(n + 1, -1, dtype=np.int64)
    kind = np.zeros(n + 1, dtype=np.int8)

    cand_val = -np.inf
    cand_j = -1
    for i in range(1, n + 1):
        j = i - min_frames
        if j >= 0:
            v = best[j] - P[j]
            if v > cand_val:
                cand_val = float(v)
                cand_j = int(j)

        best[i] = best[i - 1]
        prev[i] = i - 1
        if cand_j >= 0:
            v = cand_val + P[i] - segment_cost
            if v > best[i] + 1e-12:
                best[i] = v
                prev[i] = cand_j
                kind[i] = 1

    segs = []
    i = n
    while i > 0:
        if kind[i] == 1:
            j = int(prev[i])
            segs.append([j * frame_s, i * frame_s])
            i = j
        else:
            i = int(prev[i])
    segs.reverse()
    return segs


class NextgenSelector:
    def __init__(self, heads_npz=HEADS_NPZ, heads_meta=HEADS_META):
        self.heads_npz = Path(heads_npz)
        self.heads_meta = Path(heads_meta)
        if not self.heads_npz.is_file() or not self.heads_meta.is_file():
            raise FileNotFoundError("nextgen runtime heads are missing")
        self.meta = json.loads(self.heads_meta.read_text(encoding="utf-8"))
        if self.meta.get("schema") != "asmr_nextgen_runtime_heads_v1":
            raise RuntimeError(
                f"unexpected nextgen head schema: {self.meta.get('schema')}"
            )
        z = np.load(self.heads_npz, allow_pickle=False)
        self.z = {k: np.asarray(z[k]) for k in z.files}
        self.selector = dict(self.meta["selector"])

    @staticmethod
    def _pca(x, mean, components):
        x = np.asarray(x, dtype=np.float32)
        return (x - mean.astype(np.float32)) @ components.astype(np.float32).T

    def score_features(self, features, centers):
        F = np.asarray(features, dtype=np.float32)
        c = np.asarray(centers, dtype=np.float64)
        if F.ndim != 2 or F.shape[1] != self.z["interval_mean"].shape[0]:
            raise ValueError(f"unexpected M2D feature shape {F.shape}")
        if len(F) != len(c):
            raise ValueError("features/centers length mismatch")

        iz = self._pca(
            F,
            self.z["interval_mean"],
            self.z["interval_components"],
        )
        ilogit = (
            iz @ self.z["interval_coef"].astype(np.float32)
            + float(self.z["interval_intercept"])
        ).astype(np.float64)
        p_interval = _sigmoid(ilogit)

        parts = [self._pca(F, self.z["local2_mean"], self.z["local2_components"])]
        for name, view in zip(("local6", "local12"), _rolling_units_serial(F, c, (6.0, 12.0))):
            parts.append(self._pca(view, self.z[f"{name}_mean"], self.z[f"{name}_components"]))
            del view
        W = np.concatenate(parts, axis=1).astype(np.float32)
        W = (
            W - self.z["local_scaler_mean"].astype(np.float32)
        ) / np.maximum(
            self.z["local_scaler_scale"].astype(np.float32),
            1e-12,
        )
        llogit = (
            W @ self.z["local_coef"].astype(np.float32)
            + float(self.z["local_intercept"])
        ).astype(np.float64)
        p_local = _sigmoid(llogit)

        stride = float(np.median(np.diff(c))) if len(c) > 1 else 1.0
        local_logit = _logit(p_local)
        interval_logit = _logit(p_interval)
        ctx = _moving_mean(
            local_logit,
            max(1, round(60.0 / stride)),
        )
        contrast = local_logit - ctx

        s = self.selector
        utility = (
            float(s["alpha_local"]) * local_logit
            + float(s["alpha_interval"]) * interval_logit
            + float(s["beta_contrast60"]) * contrast
            + float(s["bias"])
        )
        return {
            "p_local": p_local,
            "p_interval": p_interval,
            "local_logit": local_logit,
            "interval_logit": interval_logit,
            "contrast60": contrast,
            "utility": utility,
            "stride_s": stride,
        }

    def plan_features(self, features, centers, duration):
        t0 = time.perf_counter()
        c = np.asarray(centers, dtype=np.float64)
        score = self.score_features(features, c)
        stride = float(score["stride_s"])
        base = max(0.0, float(c[0] - stride / 2.0)) if len(c) else 0.0
        s = self.selector
        seg = _select_segments(
            score["utility"],
            frame_s=stride,
            segment_cost=float(s["segment_cost"]),
            min_keep_s=float(s["min_keep_s"]),
        )
        duration = float(duration)
        keep = [
            [max(0.0, base + a), min(duration, base + b)]
            for a, b in seg
            if b > a
        ]
        keep = [
            [float(a), float(b)]
            for a, b in keep
            if b - a > 1e-6
        ]
        keep_s = float(sum(b - a for a, b in keep))
        return {
            "schema": "asmr_nextgen_selector_plan_v1",
            "authority": "PRODUCTION_DEFAULT_OOF_GATED",
            "duration_s": duration,
            "parameters": dict(s),
            "keep": keep,
            "keep_s": keep_s,
            "keep_ratio": float(keep_s / max(duration, 1e-9)),
            "score_summary": {
                "local_p50": (
                    float(np.quantile(score["p_local"], .5))
                    if len(c) else None
                ),
                "local_p90": (
                    float(np.quantile(score["p_local"], .9))
                    if len(c) else None
                ),
                "interval_p50": (
                    float(np.quantile(score["p_interval"], .5))
                    if len(c) else None
                ),
                "interval_p90": (
                    float(np.quantile(score["p_interval"], .9))
                    if len(c) else None
                ),
                "utility_p50": (
                    float(np.quantile(score["utility"], .5))
                    if len(c) else None
                ),
                "utility_p90": (
                    float(np.quantile(score["utility"], .9))
                    if len(c) else None
                ),
            },
            "timing_s": {
                "selector": time.perf_counter() - t0,
            },
        }

    def plan_source(self, source, *, guarded_full_delete_candidate=None, allow_atst_shadow=True):
        source = Path(source)
        cached=_load_decision_cache(source)
        if cached is not None:
            X,c,duration,timing=cached
        else:
            # Heavy torch/M2D import is paid only for genuinely uncached audio.
            from inference_backend import backend
            if backend()=="directml":from m2d_dml_runtime import extract_decision_features
            else:from asmr_v2_shadow import extract_decision_features
            X, c, duration, timing = extract_decision_features(source)
        out = self.plan_features(X, c, duration)
        out["source"] = str(source)
        out["timing_s"]["features_decode"] = float(
            timing.get("decode_s", 0.0) or 0.0
        )
        out["timing_s"]["features_encode"] = float(
            timing.get("encode_s", 0.0) or 0.0
        )
        out["feature_cache_hit"] = bool(timing.get("cache_hit"))
        out["feature_cache_kind"] = timing.get("cache_kind")
        shadow_enabled = bool(allow_atst_shadow) and os.environ.get(
            "ASMR_NEXTGEN_ATST_SHADOW", "0"
        ).strip().lower() in ("1", "true", "yes", "on")
        if guarded_full_delete_candidate is None:
            candidate_enabled = os.environ.get(
                "ASMR_NEXTGEN_GUARDED_FULLDELETE_CANDIDATE", "0"
            ).strip().lower() in ("1", "true", "yes", "on")
        else:
            candidate_enabled = bool(guarded_full_delete_candidate)
        if shadow_enabled or candidate_enabled:
            from nextgen_atst_shadow import (
                maybe_attach_shadow,
                maybe_apply_guarded_full_delete_candidate,
            )
            out = maybe_attach_shadow(
                source, out, enabled=(shadow_enabled or candidate_enabled)
            )
            if candidate_enabled:
                out = maybe_apply_guarded_full_delete_candidate(
                    out, enabled=True
                )
        return out


_DEFAULT = None


def get_selector():
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = NextgenSelector()
    return _DEFAULT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="+")
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args()
    selector = get_selector()
    for item in args.input:
        p = Path(item)
        plan = selector.plan_source(p)
        if args.out_dir:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            out = args.out_dir / f"{p.stem[:80]}_nextgen_plan.json"
            out.write_text(
                json.dumps(plan, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            plan["plan_path"] = str(out)
        print(json.dumps(plan, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
