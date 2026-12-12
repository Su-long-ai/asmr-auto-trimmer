from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
P0 = REPO / "research" / "nextgen_p0"
if str(P0) not in sys.path:
    sys.path.insert(0, str(P0))
from benchmark import canonicalize, load_raw_intervals, make_group_folds

LEGACY_ROOT = Path(r"D:\cpod\speech_vad_eval")
if str(LEGACY_ROOT) not in sys.path:
    sys.path.insert(0, str(LEGACY_ROOT))
import asmr_v2_shadow as core


def unit(x):
    x = np.asarray(x, np.float32).reshape(-1)
    return x / max(float(np.linalg.norm(x)), 1e-9)


def interval_feature(cache, source: str, a: float, b: float):
    if source not in cache:
        X, c, duration, info = core.extract_decision_features(Path(source))
        cache[source] = (
            np.asarray(X, np.float32),
            np.asarray(c, np.float64),
            float(duration),
            dict(info),
        )
    X, c, _, _ = cache[source]
    half = core.POOL_S / 2.0
    ov = np.maximum(0.0, np.minimum(c + half, b) - np.maximum(c - half, a))
    if len(ov) == 0:
        raise RuntimeError(f"empty feature timeline: {source}")
    if float(ov.max()) <= 0:
        return unit(X[int(np.argmin(np.abs(c - (a + b) / 2.0)))])
    ix = np.flatnonzero(ov > 0)
    return unit(np.average(X[ix], axis=0, weights=ov[ix]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    _, raw = load_raw_intervals(args.labels)
    truth = [x for x in canonicalize(raw) if x.primary_eligible]
    folds = make_group_folds(truth, args.folds)

    cache = {}
    feats = []
    for i, iv in enumerate(truth, 1):
        feats.append(interval_feature(cache, iv.source, iv.start, iv.end))
        if i % 50 == 0 or i == len(truth):
            print(f"{i}/{len(truth)} intervals, {len(cache)} sources", flush=True)

    X = np.stack(feats).astype(np.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        X=X,
        source=np.asarray([x.source for x in truth]),
        group=np.asarray([x.group for x in truth]),
        start=np.asarray([x.start for x in truth], np.float64),
        end=np.asarray([x.end for x in truth], np.float64),
        duration=np.asarray([x.duration for x in truth], np.float64),
        y=np.asarray([1 if x.label == "KEEP" else 0 for x in truth], np.int8),
        label_id=np.asarray([x.label_id for x in truth]),
        fold=np.asarray([folds[x.group] for x in truth], np.int8),
    )
    meta = {
        "schema": "asmr_nextgen_p1_m2d_interval_dataset_v1",
        "rows": len(truth),
        "sources": len(cache),
        "groups": len({x.group for x in truth}),
        "dim": int(X.shape[1]),
        "all_feature_cache_hits": all(
            bool(v[3].get("cache_hit")) for v in cache.values()
        ),
        "cache_kinds": {
            str(k): sum(1 for v in cache.values() if v[3].get("cache_kind") == k)
            for k in sorted({v[3].get("cache_kind") for v in cache.values()})
        },
    }
    args.out.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
