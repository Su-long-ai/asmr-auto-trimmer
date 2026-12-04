from __future__ import annotations

SHORT_ISLAND_MAX_SECONDS = 20.0
YAMNET_SEVERE_VETO_MIN = 0.80


def classify_short_island(
    *,
    duration_s: float,
    broad_quiet: bool,
    yamnet_severe_max: float,
) -> tuple[str, str]:
    """Precision-first final-quality veto for already-proposed short islands.

    This deliberately has no authority over long tracks.  It is the small,
    product-level layer supported by blinded human truth: sustained quiet
    low-value islands and severe vocal bursts are vetoes; everything else is
    left to the existing target/vocal pipeline.
    """
    if float(duration_s) > SHORT_ISLAND_MAX_SECONDS:
        return "NO_AUTHORITY_LONG_CONTEXT", "short_island_only"
    if bool(broad_quiet):
        return "REJECT_FINAL_QUALITY", "broad_quiet_short_island"
    if float(yamnet_severe_max or 0.0) >= YAMNET_SEVERE_VETO_MIN:
        return "REJECT_FINAL_QUALITY", "yamnet_severe_short_island"
    return "KEEP", "no_short_island_veto"
