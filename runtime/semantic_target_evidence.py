from __future__ import annotations

STATE_PRESENT = "TARGET_PRESENT_STRONG"
STATE_ABSENT = "TARGET_ABSENT_CONSENSUS"
STATE_AMBIGUOUS = "AMBIGUOUS"

# Frozen from high-confidence human truth 2026-11-23.
# These are deliberately buffered away from the razor-thin best-fit thresholds.
AOXO_STRONG_PRESENT_MARGIN = -0.20
LAION_STRONG_MOUTH_TOP3 = 0.39
AOXO_STRONG_ABSENT_MARGIN = -0.72
LAION_ABSENT_LICKING_MAX_MEAN = 0.004
SED_STRONG_MOUTH_TOP3 = 0.10
SED_MIN_MATERIAL_SHARE_MAX = 0.37


def classify_semantic_target_evidence(aoxo: dict | None, laion: dict | None, sed: dict | None = None) -> dict:
    """Fuse two independent target-content signals into a conservative tri-state.

    Aoxo CLAP is good at whole-track ASMR semantics (kissing + mouth sounds).
    LAION vocal-burst-v2 contributes a broader mouth-event score. Human review
    showed its raw Licking Sound probability can be fooled by soft-plastic-film
    texture, so positive authority uses buffered mouth_top3 evidence instead.

    Aoxo/LAION are semantic proposers; positive rescue requires independent
    ASMR-SED confirmation.  SED alone is not target-specific enough to rescue.
    Negative evidence remains conservative/shadow-only. Everything else stays
    ambiguous/fail-open.
    """
    if not isinstance(aoxo, dict) or not isinstance(laion, dict):
        return {
            "state": STATE_AMBIGUOUS,
            "reason": "missing_model_evidence",
            "aoxo_union_margin_mean": None,
            "laion_licking_mean": None,
        }

    try:
        am = float(aoxo["union_margin_mean"])
        lm = float(laion["licking_mean"])
        lmouth3 = float(laion["mouth_top3_mean"])
    except (KeyError, TypeError, ValueError):
        return {
            "state": STATE_AMBIGUOUS,
            "reason": "malformed_model_evidence",
            "aoxo_union_margin_mean": aoxo.get("union_margin_mean"),
            "laion_licking_mean": laion.get("licking_mean"),
            "laion_mouth_top3_mean": laion.get("mouth_top3_mean"),
        }

    aoxo_present = am >= AOXO_STRONG_PRESENT_MARGIN
    laion_present = lmouth3 >= LAION_STRONG_MOUTH_TOP3
    aoxo_absent = am <= AOXO_STRONG_ABSENT_MARGIN
    laion_absent = lm <= LAION_ABSENT_LICKING_MAX_MEAN
    try:
        sed_top3 = float((sed or {}).get("mouth_mean_top3"))
    except (TypeError, ValueError):
        sed_top3 = None
    try:
        sed_material_share = float((sed or {}).get("mouth_material_share_max"))
    except (TypeError, ValueError):
        sed_material_share = None
    sed_present = (
        sed_top3 is not None
        and sed_material_share is not None
        and sed_top3 >= SED_STRONG_MOUTH_TOP3
        and sed_material_share >= SED_MIN_MATERIAL_SHARE_MAX
    )

    proposer_present = aoxo_present or laion_present
    if proposer_present and sed_present:
        state = STATE_PRESENT
        why = []
        if aoxo_present:
            why.append("aoxo_target_side")
        if laion_present:
            why.append("laion_mouth_event_consensus")
        why.append("asmr_sed_confirmed")
        reason = "+".join(why)
    elif proposer_present and sed_top3 is None:
        state = STATE_AMBIGUOUS
        reason = "target_candidate_requires_sed_confirmation"
    elif proposer_present:
        state = STATE_AMBIGUOUS
        reason = "target_candidate_not_confirmed_by_sed"
    elif aoxo_absent and laion_absent:
        state = STATE_ABSENT
        reason = "independent_negative_consensus"
    else:
        state = STATE_AMBIGUOUS
        reason = "models_do_not_reach_safe_consensus"

    return {
        "state": state,
        "reason": reason,
        "aoxo_union_margin_mean": am,
        "laion_licking_mean": lm,
        "laion_mouth_top3_mean": lmouth3,
        "sed_mouth_mean_top3": sed_top3,
        "sed_mouth_material_share_max": sed_material_share,
        "thresholds": {
            "aoxo_present_margin": AOXO_STRONG_PRESENT_MARGIN,
            "laion_present_mouth_top3": LAION_STRONG_MOUTH_TOP3,
            "aoxo_absent_margin": AOXO_STRONG_ABSENT_MARGIN,
            "laion_absent_licking_mean": LAION_ABSENT_LICKING_MAX_MEAN,
            "sed_present_mouth_top3": SED_STRONG_MOUTH_TOP3,
            "sed_min_material_share_max": SED_MIN_MATERIAL_SHARE_MAX,
        },
    }


def apply_to_old_clap_reject(old_reject_reason: str | None, raw_old_clap: dict | None,
                             semantic: dict | None) -> tuple[str | None, str]:
    """Apply precision-first product policy to a post-clean whole-track decision.

    A raw post-clean CLAP reject is now authoritative for product publication
    unless independent semantic evidence reaches TARGET_PRESENT_STRONG.  This
    intentionally removes the old ambiguous fail-open path: in the user's
    product, retaining a speech/non-target-heavy remainder is more costly than
    dropping an uncertain remainder.

    Strong semantic target evidence still has narrow rescue authority.  A raw
    accepted CLAP result is not overturned here; speech/vocal vetoes remain a
    separate downstream axis.
    """
    state = (semantic or {}).get("state", STATE_AMBIGUOUS)
    raw_reject = (
        isinstance(raw_old_clap, dict)
        and raw_old_clap.get("decision") == "REJECT_NO_TARGET_CONTENT"
        and not bool(raw_old_clap.get("accepted", False))
    )

    if state == STATE_PRESENT:
        if old_reject_reason or raw_reject:
            return None, "semantic_target_rescue"
        return None, "semantic_target_support"

    if raw_reject:
        return (
            old_reject_reason or "raw_clap_reject_without_strong_semantic_rescue",
            "precision_first_raw_reject",
        )

    if state == STATE_ABSENT:
        return old_reject_reason, "semantic_absence_shadow_only"

    return old_reject_reason, "semantic_ambiguous_keep_existing_policy"
