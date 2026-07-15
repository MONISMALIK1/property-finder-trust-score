"""
Smoke tests proving each detector catches the problem it should.
    pytest -q
"""

from __future__ import annotations

from trustscore.pipeline import run, summarise
from trustscore.sampledata import build_listings
from trustscore.signals import duplicate_image_flags, price_outlier_flags


def test_duplicate_images_caught():
    flags = duplicate_image_flags(build_listings())
    assert any(f.get("cross_agent") for f in flags.values()), "cross-agent dup missed"


def test_price_bait_caught():
    flags = price_outlier_flags(build_listings())
    assert len(flags) >= 1, "price bait not flagged"
    for f in flags.values():
        assert f["ratio"] < 0.65


def test_planted_problems_get_low_scores():
    listings = build_listings()
    by_id = {s["id"]: s for s in run(listings, enable_clip=False)}
    # photo_text_mismatch only fires with CLIP enabled, so exclude it here.
    planted = [x["id"] for x in listings
               if x["is_planted_problem"] and x["is_planted_problem"] != "photo_text_mismatch"]
    for pid in planted:
        assert by_id[pid]["trust_score"] < 100, f"{pid} was not penalised"


def test_summary_counts():
    stats = summarise(run(build_listings()))
    assert stats["total"] >= 30
    assert stats["flagged"] >= 4


def test_settings_override_changes_threshold():
    """Config is wired through: a stricter bait_ratio should not crash and stays valid."""
    listings = build_listings()
    flags = price_outlier_flags(listings, bait_ratio=0.5)
    for f in flags.values():
        assert f["ratio"] < 0.5


def _sized_group():
    """One peer cohort (Marina/2BR/rent) at a steady ~AED 1,000/sqft but with widely
    varying unit SIZES, plus two tricky units that separate per-sqft from raw price."""
    peers = [(1000, 1_000_000), (1100, 1_100_000), (1200, 1_200_000),
             (1300, 1_300_000), (1700, 1_700_000), (1800, 1_800_000)]
    listings = [{"id": f"HON-{i}", "price_aed": price, "bedrooms": 2,
                 "size_sqft": size, "location": "Dubai Marina", "listing_type": "rent"}
                for i, (size, price) in enumerate(peers)]
    # A big unit, genuinely underpriced (AED ~611/sqft) but whose ABSOLUTE price
    # sits near the raw median, so raw-price comparison misses it.
    listings.append({"id": "BIG_BAIT", "price_aed": 1_100_000, "bedrooms": 2,
                     "size_sqft": 1800, "location": "Dubai Marina", "listing_type": "rent"})
    # A small unit, fairly priced (AED ~1,029/sqft) but whose low ABSOLUTE price
    # makes raw-price comparison falsely flag it as a bargain.
    listings.append({"id": "SMALL_FAIR", "price_aed": 720_000, "bedrooms": 2,
                     "size_sqft": 700, "location": "Dubai Marina", "listing_type": "rent"})
    return listings


def test_per_sqft_catches_underpriced_large_unit_raw_misses():
    listings = _sized_group()
    per_sqft = price_outlier_flags(listings, use_per_sqft=True)
    raw = price_outlier_flags(listings, use_per_sqft=False)
    # Size-fair basis catches the real bargain; raw price doesn't.
    assert "BIG_BAIT" in per_sqft, "per-sqft should catch the underpriced large unit"
    assert "BIG_BAIT" not in raw, "raw price is expected to miss it"
    assert per_sqft["BIG_BAIT"]["basis"] == "price_per_sqft"


def test_per_sqft_spares_fairly_priced_small_unit_raw_false_flags():
    listings = _sized_group()
    per_sqft = price_outlier_flags(listings, use_per_sqft=True)
    raw = price_outlier_flags(listings, use_per_sqft=False)
    # Size-fair basis leaves the fairly-priced small unit alone; raw flags it falsely.
    assert "SMALL_FAIR" not in per_sqft, "per-sqft should not flag a fair small unit"
    assert "SMALL_FAIR" in raw, "raw price is expected to false-flag it"
