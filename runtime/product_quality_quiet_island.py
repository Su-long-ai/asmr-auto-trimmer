from __future__ import annotations

from product_quality_terminal_tail import evaluate_terminal_tail_shadow

QUIET_SPAN_MIN_SECONDS = 8.0
QUIET_SPAN_MAX_SECONDS = 30.0
QUIET_MAX_ROLLING_MEDIAN_DBFS = -38.0

TARGET_PROTECT_SCORE_MIN = 0.64
TARGET_PROTECT_REFERENCE_MARGIN_MIN = 0.15
TARGET_PROTECT_SPEECH_MAX = 0.05
TARGET_PROTECT_PRIOR_HALO_SECONDS = 12.0
TARGET_PROTECT_FUTURE_HALO_SECONDS = 6.0

MOUTH_PROTECT_MIN = 0.20
LICKING_PROTECT_MIN = 0.02
VOCAL_SUPPORT_PRIOR_HALO_SECONDS = 7.0
VOCAL_SUPPORT_FUTURE_HALO_SECONDS = 2.0


def _target_protector(window: dict) -> bool:
    return bool(
        float(window.get("target_score", 0.0) or 0.0) >= TARGET_PROTECT_SCORE_MIN
        and float(window.get("reference_margin", 0.0) or 0.0)
        >= TARGET_PROTECT_REFERENCE_MARGIN_MIN
        and float(window.get("speech_score", 0.0) or 0.0)
        <= TARGET_PROTECT_SPEECH_MAX
    )


def _explicit_mouth_support(sample: dict) -> bool:
    return bool(
        float(sample.get("mouth", 0.0) or 0.0) >= MOUTH_PROTECT_MIN
        or float(sample.get("licking", 0.0) or 0.0) >= LICKING_PROTECT_MIN
    )


def evaluate_quiet_island_shadow(
    final_analysis: dict,
    target_gate: dict,
    vocal_gate: dict,
) -> dict:
    """Propose low-value quiet islands using existing product evidence only.

    This is a precision-first shadow rule.  The broad quiet detector is only a
    proposer.  Nearby target evidence or explicit mouth/lick evidence protects
    the candidate, and anything at/after an independently proposed terminal
    vocal tail is left to that tail rule rather than duplicated here.
    """
    absolute = final_analysis.get("absolute_quiet_shadow") or {}
    broad = list(absolute.get("candidates", []) or [])
    targets = [
        w for w in (target_gate.get("windows", []) or [])
        if _target_protector(w)
    ]
    vocals = list(vocal_gate.get("samples", []) or [])

    terminal = evaluate_terminal_tail_shadow(target_gate, vocal_gate)
    terminal_proposal = terminal.get("proposal") or {}
    terminal_start = terminal_proposal.get("start")

    proposals = []
    protected = []
    for candidate in broad:
        a = float(candidate.get("start", 0.0) or 0.0)
        b = float(candidate.get("end", a) or a)
        span = max(0.0, b - a)
        if terminal_start is not None and a >= float(terminal_start):
            protected.append({
                "start": a, "end": b,
                "reason": "covered_by_terminal_tail_shadow",
            })
            continue
        if not (QUIET_SPAN_MIN_SECONDS <= span <= QUIET_SPAN_MAX_SECONDS):
            continue
        if float(candidate.get("max_median_dbfs", 0.0) or 0.0) > (
            QUIET_MAX_ROLLING_MEDIAN_DBFS
        ):
            continue

        target_support = [
            w for w in targets
            if (
                a - TARGET_PROTECT_PRIOR_HALO_SECONDS
                <= float(w.get("start", 0.0) or 0.0)
                <= b + TARGET_PROTECT_FUTURE_HALO_SECONDS
            )
        ]
        if target_support:
            protected.append({
                "start": a, "end": b,
                "reason": "nearby_target_protector",
                "protector_starts": [
                    float(w.get("start", 0.0) or 0.0)
                    for w in target_support
                ],
            })
            continue

        mouth_support = [
            w for w in vocals
            if (
                a - VOCAL_SUPPORT_PRIOR_HALO_SECONDS
                <= float(w.get("start", 0.0) or 0.0)
                <= b + VOCAL_SUPPORT_FUTURE_HALO_SECONDS
                and _explicit_mouth_support(w)
            )
        ]
        if mouth_support:
            protected.append({
                "start": a, "end": b,
                "reason": "nearby_mouth_or_lick_support",
                "protector_starts": [
                    float(w.get("start", 0.0) or 0.0)
                    for w in mouth_support
                ],
            })
            continue

        proposals.append({
            "start": a,
            "end": b,
            "span": span,
            "max_median_dbfs": float(
                candidate.get("max_median_dbfs", 0.0) or 0.0
            ),
            "median_dbfs": float(candidate.get("median_dbfs", 0.0) or 0.0),
            "reason": "broad_quiet_without_nearby_content_support",
        })

    return {
        "engine": "product_quality_quiet_island_shadow_v1",
        "authority": "SHADOW_ONLY_NO_DESTRUCTIVE_AUTHORITY",
        "decision": "PROPOSE_QUIET_ISLANDS" if proposals else "NO_PROPOSAL",
        "proposal_count": len(proposals),
        "proposals": proposals,
        "protected_count": len(protected),
        "protected": protected,
        "terminal_tail_shadow": terminal,
        "thresholds": {
            "quiet_span_min_seconds": QUIET_SPAN_MIN_SECONDS,
            "quiet_span_max_seconds": QUIET_SPAN_MAX_SECONDS,
            "quiet_max_rolling_median_dbfs": QUIET_MAX_ROLLING_MEDIAN_DBFS,
            "target_protect_score_min": TARGET_PROTECT_SCORE_MIN,
            "target_protect_reference_margin_min":
                TARGET_PROTECT_REFERENCE_MARGIN_MIN,
            "target_protect_speech_max": TARGET_PROTECT_SPEECH_MAX,
            "target_protect_prior_halo_seconds":
                TARGET_PROTECT_PRIOR_HALO_SECONDS,
            "target_protect_future_halo_seconds":
                TARGET_PROTECT_FUTURE_HALO_SECONDS,
            "mouth_protect_min": MOUTH_PROTECT_MIN,
            "licking_protect_min": LICKING_PROTECT_MIN,
            "vocal_support_prior_halo_seconds":
                VOCAL_SUPPORT_PRIOR_HALO_SECONDS,
            "vocal_support_future_halo_seconds":
                VOCAL_SUPPORT_FUTURE_HALO_SECONDS,
        },
    }
