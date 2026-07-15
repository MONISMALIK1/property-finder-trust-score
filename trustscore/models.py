"""
trustscore.models
=================
Typed shapes for the data that flows through the system. At runtime listings stay
plain dicts (cheap, JSON-friendly, easy to swap for real exports), but these
TypedDicts make the contract explicit and give editors/mypy something to check.
"""

from __future__ import annotations

from typing import Optional, TypedDict


class Listing(TypedDict, total=False):
    """A property listing as it enters the pipeline."""
    id: str
    title: str
    description: str
    price_aed: int
    bedrooms: int
    size_sqft: int
    location: str
    property_type: str
    listing_type: str
    agent_id: str
    agent_name: str
    photo_id: str
    image_paths: list[str]
    is_planted_problem: Optional[str]  # ground-truth label for the sample set only


class ScoredListing(Listing, total=False):
    """A listing enriched by the pipeline with its trust verdict."""
    trust_score: int
    trust_band: str
    reasons: list[str]
    flags: list[str]
    matched_with: list[str]


class Summary(TypedDict):
    """Headline numbers over a scored set."""
    total: int
    flagged: int
    flagged_pct: float
    low_trust: int
