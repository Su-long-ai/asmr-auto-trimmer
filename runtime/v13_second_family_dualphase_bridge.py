from __future__ import annotations
import copy
import concurrent.futures
from pathlib import Path

import v12_preference_stereoasym_dualphase_bridge as v12b
import v12_temporal_pair_veto_research as temporal

F1_THRESHOLD = 0.0022
F2_THRESHOLD = -2.8
MAX_WORKERS = 4


def evaluate_batch_cached(paths, log=None):
    """V12 + the frozen second temporal-pair veto, shadow-only."""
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
                log(f"V13 temporal-pair shadow scored {i}/{len(tasks)} windows")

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
                "authority": "V13_SECOND_FAMILY_SHADOW_ONLY",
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
            "authority": "SHADOW_ONLY_NO_PRODUCTION_CHANGE",
        }
        result["v13_second_family_scored_windows"] = sum(1 for x in scored if x["key"] == key)
        result["v13_second_family_veto_count"] = per_source.get(key, 0)
        result.setdefault("v13_temporal_pair_regions", [])

    if log:
        log(
            "V13 temporal-pair summary: "
            f"scored={len(scored)}, vetoes={sum(per_source.values())}, "
            f"positive_sources={len(per_source)}"
        )
    return results