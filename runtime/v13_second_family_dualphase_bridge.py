from __future__ import annotations
import copy
import concurrent.futures
import os
from pathlib import Path

import v12_preference_stereoasym_dualphase_bridge as v12b
import v12_temporal_pair_veto_research as temporal

F1_THRESHOLD = 0.0022
F2_THRESHOLD = -2.8
MAX_WORKERS = 4


def evaluate_batch_cached(paths, log=None):
    """V12 plus the frozen production temporal-pair residual veto."""
    paths = [Path(p).resolve() for p in paths]
    base = v12b.evaluate_batch_cached(paths, log=log)
    results = {
        str(Path(k).resolve()): copy.deepcopy(v)
        for k, v in base.items()
    }

    tasks = []
    for p in paths:
        key = str(p)
        result = results.get(key)
        if not isinstance(result, dict):
            continue
        for window in result.get("windows", []) or []:
            if not window.get("v12_stereoasym_eligible"):
                continue
            if window.get("v12_stereoasym_veto"):
                continue
            span = window.get("span") or []
            if len(span) != 2:
                continue
            tasks.append((key, p, float(span[0]), float(span[1]), window))

    def score_one(item):
        key, p, start, end, window = item
        features = temporal.score_span(p, start, end)
        f1 = float(features["q_minus_l_dlog_pos_p95"])
        f2 = float(features["q_minus_l_rms_p95_p50"])
        return {
            "key": key,
            "start": start,
            "end": end,
            "f1": f1,
            "f2": f2,
            "fire": f1 >= F1_THRESHOLD and f2 <= F2_THRESHOLD,
            "window": window,
        }

    scored = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for i, row in enumerate(pool.map(score_one, tasks), 1):
            scored.append(row)
            if log and i % 20 == 0:
                log(f"V13 Residual Guard scored {i}/{len(tasks)} windows")

    per_source = {}
    for row in scored:
        key = row["key"]
        result = results[key]
        window = row["window"]
        window["v13_temporal_pair_f1"] = row["f1"]
        window["v13_temporal_pair_f2"] = row["f2"]
        window["v13_temporal_pair_veto"] = bool(row["fire"])
        if not row["fire"]:
            continue

        cut = {
            "start": row["start"],
            "end": row["end"],
            "type": "v13_temporal_pair_second_family_veto",
            "detail": {
                "f1": row["f1"],
                "f2": row["f2"],
                "f1_threshold": F1_THRESHOLD,
                "f2_threshold": F2_THRESHOLD,
                "base_rule": "V11 final KEEP + V7 p_keep>=0.5",
                "current_v12_veto_already_absent": True,
                "authority": "V13_RESIDUAL_GUARD_PRODUCTION",
            },
        }
        result.setdefault("v12_proposed_preference_veto_cuts", []).append(cut)
        result.setdefault("v13_temporal_pair_regions", []).append(cut)
        per_source[key] = per_source.get(key, 0) + 1

    for key, result in results.items():
        if not isinstance(result, dict):
            continue
        result["v13_second_family_rule"] = {
            "f1": "q_minus_l_dlog_pos_p95",
            "f1_threshold": F1_THRESHOLD,
            "f2": "q_minus_l_rms_p95_p50",
            "f2_threshold": F2_THRESHOLD,
            "scope": "V11 final KEEP + V7 p_keep>=0.5 phase3 windows not already vetoed by current V12",
            "authority": "V13_RESIDUAL_GUARD_PRODUCTION",
        }
        result["v13_second_family_scored_windows"] = sum(1 for x in scored if x["key"] == key)
        result["v13_second_family_veto_count"] = per_source.get(key, 0)
        result.setdefault("v13_temporal_pair_regions", [])

    # v0.7 Boundary Refiner is deliberately opt-in shadow only. It annotates
    # proposals but never mutates v12_proposed_preference_veto_cuts, so normal
    # v0.6 production output is byte-for-byte policy-equivalent.
    shadow_enabled = os.environ.get("ASMR_V070_BOUNDARY_SHADOW", "1").strip().lower() in ("1", "true", "yes", "on")
    shadow_shrinks = 0
    shadow_rescued_s = 0.0
    if shadow_enabled:
        try:
            from v070_boundary_raw1_shadow import refine_v13_regions
            for p in paths:
                key = str(p)
                result = results.get(key)
                if not isinstance(result, dict):
                    continue
                regions = result.get("v13_temporal_pair_regions", []) or []
                if not regions:
                    result["v070_boundary_shadow"] = []
                    continue
                proposals = refine_v13_regions(p, regions, result.get("windows", []) or [])
                result["v070_boundary_shadow"] = proposals
                for z in proposals:
                    if z.get("action") == "SHRINK":
                        shadow_shrinks += 1
                        shadow_rescued_s += float(z.get("rescued_s", 0.0) or 0.0)
            apply_enabled = os.environ.get("ASMR_V070_BOUNDARY_APPLY", "1").strip().lower() in ("1", "true", "yes", "on")
            if apply_enabled:
                for p in paths:
                    key = str(p)
                    result = results.get(key)
                    if not isinstance(result, dict):
                        continue
                    proposals = result.get("v070_boundary_shadow", []) or []
                    by_span = {}
                    for z in proposals:
                        reg = z.get("region") or {}
                        if z.get("action") == "SHRINK" and z.get("proposal"):
                            by_span[(round(float(reg.get("start", -1)), 6),
                                     round(float(reg.get("end", -1)), 6))] = z
                    candidate = []
                    for cut in result.get("v12_proposed_preference_veto_cuts", []) or []:
                        c = copy.deepcopy(cut)
                        if c.get("type") == "v13_temporal_pair_second_family_veto":
                            k = (round(float(c.get("start", -1)), 6),
                                 round(float(c.get("end", -1)), 6))
                            z = by_span.get(k)
                            if z is not None:
                                a, b = map(float, z["proposal"])
                                c["start"] = a
                                c["end"] = b
                                c["type"] = "v070_boundary_refined_v13_veto"
                                detail = dict(c.get("detail") or {})
                                detail["v070_original_span"] = list(map(float, z["original"]))
                                detail["v070_direction"] = z.get("direction")
                                detail["v070_boundary"] = float(z.get("boundary"))
                                detail["v070_rescued_s"] = float(z.get("rescued_s", 0.0))
                                detail["v070_authority"] = "V070_RC_SHRINK_ONLY_CANDIDATE"
                                c["detail"] = detail
                        candidate.append(c)
                    result["v070_boundary_candidate_cuts"] = candidate
                if log:
                    log("v0.7 boundary candidate APPLY enabled; default production pointer remains v0.6")
            if log:
                log(
                    "v0.7 boundary shadow: "
                    f"shrinks={shadow_shrinks}, proposed_rescue_s={shadow_rescued_s:.3f}; "
                    "production cuts unchanged"
                )
        except Exception as exc:
            for result in results.values():
                if isinstance(result, dict):
                    result["v070_boundary_shadow_error"] = f"{type(exc).__name__}: {exc}"
            if log:
                log(f"v0.7 boundary shadow unavailable; production unchanged ({type(exc).__name__}: {exc})")

    if log:
        log(
            "V13 Residual Guard summary: "
            f"scored={len(scored)}, vetoes={sum(per_source.values())}, "
            f"positive_sources={len(per_source)}"
        )
    return results