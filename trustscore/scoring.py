"""
trustscore.scoring
==================
Turns the raw signal findings into ONE number a product team can act on, plus a
plain-English list of reasons (so it's never a black box).

Design: start every listing at 100 ("trusted until proven otherwise") and SUBTRACT
a penalty per problem. Penalties and band cutoffs live in trustscore.config so a
non-engineer can tune them per environment. A duplicate posted by a *different*
agent is the strongest fraud tell, so it carries the biggest penalty.
"""

from __future__ import annotations

from typing import Optional

from .config import get_settings
from .models import Listing, ScoredListing


def band(score: int, high: Optional[int] = None, low: Optional[int] = None) -> str:
    settings = get_settings()
    high = settings.band_high if high is None else high
    low = settings.band_low if low is None else low
    if score >= high:
        return "High"
    if score < low:
        return "Low"
    return "Medium"


def score_listing(listing: Listing, dup: dict | None, price: dict | None,
                  photo: dict | None) -> ScoredListing:
    """
    Combine the (possibly None) findings for one listing into a score + reasons.
    Returns the listing enriched with trust_score, trust_band, reasons, flags.
    """
    s = get_settings()
    score = 100
    reasons: list[str] = []
    flags: list[str] = []

    if dup:
        if dup.get("cross_agent"):
            score -= s.penalty_dup_cross_agent
            flags.append("duplicate_image")
            reasons.append(
                f"Photo matches {len(dup['matched_with'])} other listing(s) from a "
                f"DIFFERENT agent (distance {dup['min_distance']}) — likely re-post."
            )
        else:
            score -= s.penalty_dup_same_agent
            flags.append("duplicate_image")
            reasons.append(
                f"Photo reused across {len(dup['matched_with'])} of this agent's own "
                f"listings (distance {dup['min_distance']})."
            )

    if price:
        score -= s.penalty_price_bait
        flags.append("price_bait")
        # Say WHICH yardstick was used: size-adjusted (AED/sqft) when we knew the
        # unit's size, plain area median otherwise.
        typical = ("typical for its size" if price.get("basis") == "price_per_sqft"
                   else "the area median")
        reasons.append(
            f"Priced AED {price['price']:,} vs AED {price['group_median']:,} "
            f"({typical}, {int(price['ratio'] * 100)}% of it) — classic "
            f"'too good to be true' bait."
        )

    if photo:
        score -= s.penalty_photo_text
        flags.append("photo_text_mismatch")
        reasons.append(
            f"Photos weakly match the description (CLIP similarity "
            f"{photo['best_similarity']}) — images may not be of this unit."
        )

    score = max(0, min(100, score))
    enriched: ScoredListing = dict(listing)  # type: ignore[assignment]
    enriched.update(
        {
            "trust_score": score,
            "trust_band": band(score),
            "reasons": reasons,
            "flags": flags,
            "matched_with": dup["matched_with"] if dup else [],
        }
    )
    return enriched
