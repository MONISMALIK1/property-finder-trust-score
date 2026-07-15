"""
trustscore.pipeline
===================
The orchestrator: listings in -> scored listings out. This single ``run`` function
is the one source of truth that the CLI, the dashboard and the API all call.

    run(listings, enable_clip=None) -> list[ScoredListing]  (worst-trust first)
"""

from __future__ import annotations

from typing import Optional

from .logging import get_logger
from .models import Listing, ScoredListing, Summary
from .scoring import score_listing
from .signals import duplicate_image_flags, photo_text_flags, price_outlier_flags

log = get_logger("pipeline")


def run(listings: list[Listing], enable_clip: Optional[bool] = None) -> list[ScoredListing]:
    # 1. Run each detector once over the whole set.
    dup_flags = duplicate_image_flags(listings)
    price_flags = price_outlier_flags(listings)
    photo_flags = photo_text_flags(listings, enable_clip=enable_clip)

    # 2. Score each listing by combining whatever findings apply to it.
    scored = [
        score_listing(
            lst,
            dup=dup_flags.get(lst["id"]),
            price=price_flags.get(lst["id"]),
            photo=photo_flags.get(lst["id"]),
        )
        for lst in listings
    ]

    # 3. Worst (lowest trust) first — that's what a reviewer wants on top.
    scored.sort(key=lambda x: x["trust_score"])
    log.info("Scored %d listings; %d flagged",
             len(scored), sum(1 for s in scored if s["flags"]))
    return scored


def summarise(scored: list[ScoredListing]) -> Summary:
    """Headline numbers for the dashboard/CLI."""
    total = len(scored)
    flagged = sum(1 for s in scored if s["flags"])
    low = sum(1 for s in scored if s["trust_band"] == "Low")
    return {
        "total": total,
        "flagged": flagged,
        "flagged_pct": round(100 * flagged / total, 1) if total else 0.0,
        "low_trust": low,
    }
