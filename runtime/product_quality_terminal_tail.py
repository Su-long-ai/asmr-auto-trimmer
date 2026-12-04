from __future__ import annotations

TARGET_PROTECT_SCORE_MIN = 0.75
TARGET_PROTECT_REFERENCE_MARGIN_MIN = 0.15
TARGET_PROTECT_SPEECH_MAX = 0.05

SEVERE_VOCAL_MIN = 0.98
SEVERE_VOCAL_MOUTH_MAX = 0.01
SEVERE_VOCAL_LICKING_MAX = 0.001
SEVERE_VOCAL_RMS_MIN_DBFS = -45.0

MIN_TARGET_DESERT_SECONDS = 30.0
MIN_TAIL_SECONDS = 30.0
MIN_SEVERE_VOCAL_NODES = 3
MIN_SEVERE_VOCAL_TAIL_RATIO = 0.30


def _target_protector(window: dict) -> bool:
    return bool(
        float(window.get("target_score", 0.0) or 0.0) >= TARGET_PROTECT_SCORE_MIN
        and float(window.get("reference_margin", 0.0) or 0.0)
        >= TARGET_PROTECT_REFERENCE_MARGIN_MIN
        and float(window.get("speech_score", 0.0) or 0.0)
        <= TARGET_PROTECT_SPEECH_MAX
    )


def _severe_vocal_node(sample: dict) -> bool:
    return bool(
        float(sample.get("vocal", 0.0) or 0.0) >= SEVERE_VOCAL_MIN
        and float(sample.get("mouth", 0.0) or 0.0) <= SEVERE_VOCAL_MOUTH_MAX
        and float(sample.get("licking", 0.0) or 0.0)
        <= SEVERE_VOCAL_LICKING_MAX
        and float(sample.get("rms_dbfs", -999.0) or -999.0)
        >= SEVERE_VOCAL_RMS_MIN_DBFS
    )


def evaluate_terminal_tail_shadow(
    target_gate: dict,
    vocal_gate: dict,
) -> dict:
    """Propose a terminal low-value vocal tail from already-computed evidence.

    This is deliberately shadow-only.  It targets the first-seen F02 failure
    shape: target evidence has been absent for a sustained period, while the
    remaining tail repeatedly looks almost purely vocal rather than mouth/lick
    content.  A wider target protector (0.75) is intentionally used than the
    high-confidence target-anchor trigger (0.80), so uncertain target evidence
    protects content rather than causing deletion.
    """
    target_windows = list(target_gate.get("windows", []) or [])
    vocal_samples = list(vocal_gate.get("samples", []) or [])
    protectors = [w for w in target_windows if _target_protector(w)]
    severe = [w for w in vocal_samples if _severe_vocal_node(w)]

    duration = float(
        vocal_gate.get("duration", target_gate.get("duration", 0.0)) or 0.0
    )
    proposal = None
    for node in severe:
        start = float(node.get("start", 0.0) or 0.0)
        if any(float(w.get("start", 0.0) or 0.0) >= start for w in protectors):
            continue

        future_severe = [
            w for w in severe
            if float(w.get("start", 0.0) or 0.0) >= start
        ]
        tail_samples = [
            w for w in vocal_samples
            if float(w.get("start", 0.0) or 0.0) >= start
        ]
        if len(future_severe) < MIN_SEVERE_VOCAL_NODES or not tail_samples:
            continue
        bad_ratio = len(future_severe) / len(tail_samples)
        if bad_ratio < MIN_SEVERE_VOCAL_TAIL_RATIO:
            continue
        if duration - start < MIN_TAIL_SECONDS:
            continue

        previous_targets = [
            float(w.get("start", 0.0) or 0.0)
            for w in protectors
            if float(w.get("start", 0.0) or 0.0) < start
        ]
        last_target = max(previous_targets) if previous_targets else None
        desert = None if last_target is None else start - last_target
        if desert is not None and desert < MIN_TARGET_DESERT_SECONDS:
            continue

        proposal = {
            "start": start,
            "end": duration,
            "span": max(0.0, duration - start),
            "future_severe_vocal_nodes": len(future_severe),
            "tail_sample_count": len(tail_samples),
            "severe_vocal_tail_ratio": bad_ratio,
            "last_target_protector_start": last_target,
            "target_desert_before_start": desert,
        }
        break

    return {
        "engine": "product_quality_terminal_vocal_tail_shadow_v1",
        "authority": "SHADOW_ONLY_NO_DESTRUCTIVE_AUTHORITY",
        "decision": "PROPOSE_TERMINAL_TAIL" if proposal else "NO_PROPOSAL",
        "proposal": proposal,
        "target_protector_count": len(protectors),
        "severe_vocal_node_count": len(severe),
        "thresholds": {
            "target_protect_score_min": TARGET_PROTECT_SCORE_MIN,
            "target_protect_reference_margin_min":
                TARGET_PROTECT_REFERENCE_MARGIN_MIN,
            "target_protect_speech_max": TARGET_PROTECT_SPEECH_MAX,
            "severe_vocal_min": SEVERE_VOCAL_MIN,
            "severe_vocal_mouth_max": SEVERE_VOCAL_MOUTH_MAX,
            "severe_vocal_licking_max": SEVERE_VOCAL_LICKING_MAX,
            "severe_vocal_rms_min_dbfs": SEVERE_VOCAL_RMS_MIN_DBFS,
            "min_target_desert_seconds": MIN_TARGET_DESERT_SECONDS,
            "min_tail_seconds": MIN_TAIL_SECONDS,
            "min_severe_vocal_nodes": MIN_SEVERE_VOCAL_NODES,
            "min_severe_vocal_tail_ratio": MIN_SEVERE_VOCAL_TAIL_RATIO,
        },
    }
