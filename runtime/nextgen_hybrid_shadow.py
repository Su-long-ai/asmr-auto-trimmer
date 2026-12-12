from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from nextgen_selector import get_selector

CONFIG = HERE / "nextgen_hybrid_shadow_v1.json"


def _merge(spans, eps=1e-8):
    xs = sorted(
        (float(a), float(b))
        for a, b in spans
        if float(b) > float(a)
    )
    out = []
    for a, b in xs:
        if not out or a > out[-1][1] + eps:
            out.append([a, b])
        else:
            out[-1][1] = max(out[-1][1], b)
    return out


def _subtract(spans, cuts):
    spans = _merge(spans)
    cuts = _merge(cuts)
    out = []
    for a, b in spans:
        parts = [(a, b)]
        for x, z in cuts:
            nxt = []
            for p, q in parts:
                if z <= p or x >= q:
                    nxt.append((p, q))
                    continue
                if x > p:
                    nxt.append((p, min(x, q)))
                if z < q:
                    nxt.append((max(z, p), q))
            parts = nxt
            if not parts:
                break
        out.extend(parts)
    return _merge(out)


def _overlap_s(a, b, spans):
    return min(
        max(0.0, float(b) - float(a)),
        sum(
            max(0.0, min(float(b), z) - max(float(a), x))
            for x, z in spans
        ),
    )


def _clip(spans, duration):
    duration = max(0.0, float(duration))
    return _merge(
        [
            [max(0.0, float(a)), min(duration, float(b))]
            for a, b in spans
            if min(duration, float(b)) > max(0.0, float(a))
        ]
    )


def _legacy_result(source, log=None):
    # The fixed hybrid candidate does not use P3 boundary refinement. Disable
    # that optional layer here so standalone shadow evaluation does not trigger
    # a second raw-frame M2D pass.
    old_shadow = os.environ.get("ASMR_V070_BOUNDARY_SHADOW")
    old_apply = os.environ.get("ASMR_V070_BOUNDARY_APPLY")
    os.environ["ASMR_V070_BOUNDARY_SHADOW"] = "0"
    os.environ["ASMR_V070_BOUNDARY_APPLY"] = "0"
    try:
        import v13_second_family_dualphase_bridge as bridge
        result = bridge.evaluate_batch_cached([Path(source).resolve()], log=log)
        key = str(Path(source).resolve())
        item = result.get(key)
        if item is None:
            low = key.lower()
            item = next((v for k, v in result.items() if k.lower() == low), None)
        if not isinstance(item, dict):
            raise RuntimeError("legacy V7/V12/V13 result missing")
        return item
    finally:
        if old_shadow is None:
            os.environ.pop("ASMR_V070_BOUNDARY_SHADOW", None)
        else:
            os.environ["ASMR_V070_BOUNDARY_SHADOW"] = old_shadow
        if old_apply is None:
            os.environ.pop("ASMR_V070_BOUNDARY_APPLY", None)
        else:
            os.environ["ASMR_V070_BOUNDARY_APPLY"] = old_apply


class NextgenHybridShadow:
    def __init__(self, config=CONFIG):
        self.config_path = Path(config)
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        if self.config.get("schema") != "asmr_nextgen_hybrid_shadow_v1":
            raise RuntimeError(
                f"unexpected hybrid config schema: {self.config.get('schema')}"
            )
        self.selector = get_selector()
        p = self.config["parameters"]
        self.low = float(p["v7_low_delete_le"])
        self.high = float(p["v7_high_keep_ge"])
        self.support = float(p["nextgen_support_for_v7_high_ge"])

    def combine(self, nextgen_plan, legacy_result):
        duration = float(nextgen_plan["duration_s"])
        base = _clip(nextgen_plan.get("keep", []), duration)
        windows = legacy_result.get("windows", []) or []

        high_supported = []
        low_delete = []
        v12_delete = []
        v13_delete = []
        window_audit = []

        for w in windows:
            span = w.get("span") or []
            if len(span) != 2:
                continue
            a = max(0.0, float(span[0]))
            b = min(duration, float(span[1]))
            if b <= a:
                continue
            pv = float(w.get("v7_p_keep", 0.5))
            support = _overlap_s(a, b, base) / max(b - a, 1e-9)
            high = pv >= self.high and support >= self.support
            low = pv <= self.low
            v12 = bool(w.get("v12_stereoasym_veto"))
            v13 = bool(w.get("v13_temporal_pair_veto"))
            if high:
                high_supported.append([a, b])
            if low:
                low_delete.append([a, b])
            if v12:
                v12_delete.append([a, b])
            if v13:
                v13_delete.append([a, b])
            window_audit.append(
                {
                    "span": [a, b],
                    "v7_p_keep": pv,
                    "nextgen_support": support,
                    "high_keep": high,
                    "low_delete": low,
                    "v12_delete": v12,
                    "v13_delete": v13,
                }
            )

        # Geometry priority:
        # 1) nextgen continuous DP is the base.
        # 2) supported V7-high windows may rescue/add KEEP.
        # 3) V7-low windows win conflicts and delete.
        # 4) fixed V12/V13 guards are final destructive vetoes.
        after_high = _merge(base + high_supported)
        after_low = _subtract(after_high, low_delete)
        final = _subtract(after_low, v12_delete + v13_delete)
        final = _clip(final, duration)

        def dur(xs):
            return float(sum(b - a for a, b in xs))

        return {
            "schema": "asmr_nextgen_hybrid_shadow_plan_v1",
            "authority": "SHADOW_ONLY_NO_PRODUCTION_CHANGE",
            "source": nextgen_plan.get("source"),
            "duration_s": duration,
            "parameters": {
                "v7_low_delete_le": self.low,
                "v7_high_keep_ge": self.high,
                "nextgen_support_for_v7_high_ge": self.support,
                "priority": (
                    "nextgen_base -> supported_v7_high_keep -> "
                    "v7_low_delete -> v12_v13_delete"
                ),
            },
            "nextgen": {
                "keep": base,
                "keep_s": dur(base),
                "segments": len(base),
            },
            "v7_high_supported": {
                "spans": _merge(high_supported),
                "raw_windows": len(high_supported),
            },
            "v7_low_delete": {
                "spans": _merge(low_delete),
                "raw_windows": len(low_delete),
            },
            "v12_delete": {
                "spans": _merge(v12_delete),
                "raw_windows": len(v12_delete),
            },
            "v13_delete": {
                "spans": _merge(v13_delete),
                "raw_windows": len(v13_delete),
            },
            "final": {
                "keep": final,
                "keep_s": dur(final),
                "keep_ratio": dur(final) / max(duration, 1e-9),
                "segments": len(final),
            },
            "windows": window_audit,
        }

    def plan_source(self, source, log=None, legacy_result=None):
        source = Path(source).resolve()
        t0 = time.perf_counter()
        nextgen = self.selector.plan_source(source)
        t1 = time.perf_counter()
        legacy = (
            legacy_result
            if isinstance(legacy_result, dict)
            else _legacy_result(source, log=log)
        )
        t2 = time.perf_counter()
        out = self.combine(nextgen, legacy)
        out["source"] = str(source)
        out["timing_s"] = {
            "nextgen": t1 - t0,
            "legacy_bridge": t2 - t1,
            "combine": time.perf_counter() - t2,
            "total": time.perf_counter() - t0,
        }
        out["nextgen_feature_cache_hit"] = bool(
            nextgen.get("feature_cache_hit")
        )
        out["legacy_summary"] = {
            "candidate_count": int(legacy.get("candidate_count", 0) or 0),
            "v7_keep_count": int(legacy.get("v7_keep_count", 0) or 0),
            "v12_veto_count": len(
                legacy.get("v12_stereoasym_regions", []) or []
            ),
            "v13_veto_count": int(
                legacy.get("v13_second_family_veto_count", 0) or 0
            ),
        }
        return out


_DEFAULT = None


def get_hybrid():
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = NextgenHybridShadow()
    return _DEFAULT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="+")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument(
        "--legacy-json",
        type=Path,
        help="Optional precomputed V7/V12/V13 result JSON keyed by source path",
    )
    args = ap.parse_args()
    runner = get_hybrid()

    def log(msg):
        print(f"[hybrid] {msg}", file=sys.stderr, flush=True)

    legacy_payload = None
    if args.legacy_json:
        legacy_payload = json.loads(
            args.legacy_json.read_text(encoding="utf-8")
        )
    for item in args.input:
        src = Path(item).resolve()
        legacy_item = None
        if isinstance(legacy_payload, dict):
            legacy_item = legacy_payload.get(str(src))
            if legacy_item is None:
                low = str(src).lower()
                legacy_item = next(
                    (
                        v for k, v in legacy_payload.items()
                        if str(k).lower() == low
                    ),
                    None,
                )
        plan = runner.plan_source(
            src,
            log=log,
            legacy_result=legacy_item,
        )
        if args.out_dir:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            out = args.out_dir / f"{src.stem[:80]}_hybrid_shadow.json"
            out.write_text(
                json.dumps(plan, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            plan["plan_path"] = str(out)
        print(json.dumps(plan, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
