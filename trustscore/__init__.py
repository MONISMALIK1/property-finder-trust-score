"""
trustscore — Listing Trust Score
===============================
Flags fake, duplicate and bait property listings via perceptual hashing, a robust
price-outlier test, and optional CLIP photo/text matching.

Public API:
    from trustscore import run, summarise, score_listing, build_listings
"""

from __future__ import annotations

from .pipeline import run, summarise
from .sampledata import build_listings
from .scoring import band, score_listing

__version__ = "1.0.0"
__all__ = ["run", "summarise", "score_listing", "band", "build_listings", "__version__"]
