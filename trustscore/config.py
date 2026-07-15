"""
trustscore.config
=================
Central configuration. Every tunable knob in the system lives here, in ONE place,
and can be overridden by environment variables (prefix ``TRUSTSCORE_``) or a
``.env`` file — nothing is hardcoded across the modules anymore.

Why this matters for production: the same image runs in dev, staging and prod with
different thresholds, paths and log levels, set by the environment — not by editing
source. ``get_settings()`` is cached so the whole process shares one instance.

Examples:
    export TRUSTSCORE_BAIT_RATIO=0.6
    export TRUSTSCORE_LOG_LEVEL=DEBUG
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root = the directory that contains the ``trustscore`` package.
REPO_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TRUSTSCORE_", env_file=".env", extra="ignore"
    )

    # --- storage ---
    data_dir: Path = REPO_ROOT / "data"

    # --- signal thresholds (see trustscore.signals) ---
    near_dup_distance: int = 6          # max Hamming distance counted as a duplicate
    bait_ratio: float = 0.65            # flag prices below this fraction of the median
    price_min_group: int = 3            # min comparables before judging a price
    price_use_per_sqft: bool = True     # compare AED/sqft (size-fair) not raw price
    enable_clip: bool = False           # photo/text check is off by default (heavy)
    clip_model: str = "openai/clip-vit-base-patch32"
    clip_min_similarity: float = 0.22
    photo_width: int = 500
    photo_height: int = 360
    download_timeout: int = 20

    # --- scoring penalties + bands (see trustscore.scoring) ---
    penalty_dup_cross_agent: int = 45   # same photo, different agent (strongest tell)
    penalty_dup_same_agent: int = 20
    penalty_price_bait: int = 35
    penalty_photo_text: int = 25
    band_high: int = 70                 # >= this -> High ; < band_low -> Low
    band_low: int = 40

    # --- ops ---
    log_level: str = "INFO"
    api_title: str = "Listing Trust Score"
    api_version: str = "1.0.0"

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def photo_cache_dir(self) -> Path:
        return self.data_dir / "photo_cache"


@lru_cache
def get_settings() -> Settings:
    """Process-wide singleton of the resolved settings."""
    return Settings()
