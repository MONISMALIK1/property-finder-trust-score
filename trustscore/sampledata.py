"""
trustscore.sampledata
=====================
Builds a realistic Property Finder-style listing set on top of REAL apartment
photos (so the duplicate-image and CLIP checks are meaningful), then PLANTS the
exact problems the company's reviews complain about:

  * exact duplicate photo re-posted by another agent
  * near-duplicate photo (lightly edited re-post)
  * bait pricing + stolen photo  (the textbook scam)
  * photo that doesn't match the description (caught by CLIP)

Scraping Property Finder breaks their ToS, so we don't. We wrap genuine Unsplash
apartment photos in synthetic-but-realistic Dubai listing metadata and inject the
known fraud patterns. Swap in real exports later and the pipeline is unchanged.

Photos are downloaded once into the photo cache (config.photo_cache_dir) and
reused, so re-runs are fast and work offline afterwards.
"""

from __future__ import annotations

import random
import shutil
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from .config import get_settings
from .logging import get_logger
from .models import Listing

log = get_logger("sampledata")
random.seed(7)

# Real Unsplash apartment / interior photos (verified to resolve). Each listing
# gets a DISTINCT one so honest listings don't look like duplicates of each other.
PHOTO_IDS = [
    "1502672260266-1c1ef2d93688", "1522708323590-d24dbb6b0267",
    "1560448204-e02f11c3d0e2", "1484154218962-a197022b5858",
    "1556912172-45b7abe8b7e1", "1493809842364-78817add7ffb",
    "1505691938895-1758d7feb511", "1522771739844-6a9f6d5f14af",
    "1567767292278-a4f21aa2d36e", "1554995207-c18c203602cb",
    "1502005229762-cf1b2da7c5d6", "1512917774080-9991f1c4c750",
    "1449844908441-8829872d2607", "1564013799919-ab600027ffc6",
    "1486304873000-235643847519", "1560185007-cde436f6a4d0",
    "1502672023488-70e25813eb80", "1556909114-f6e7ad7d3136",
    "1493663284031-b7e3aefcae8e", "1505693416388-ac5ce068fe85",
    "1522444195799-478538b28823", "1524758631624-e2822e304c36",
    "1513584684374-8bab748fbf90", "1538688525198-9b88f6f53126",
    "1540518614846-7eded433c457", "1556020685-ae41abfc9365",
    "1565182999561-18d7dc61c393", "1571508601891-ca5e7a713859",
    "1583847268964-b28dc8f51f92", "1600210492486-724fe5c67fb0",
    "1600585154340-be6161a56a0c", "1600596542815-ffad4c1539a9",
    "1600607687939-ce8a6c25118c", "1600566753086-00f18fb6b3ea",
    "1600047509807-ba8f99d2cdde", "1600121848594-d8644e57abab",
    "1586023492125-27b2c045efd7", "1502005097973-6a7082348e28",
    "1598928506311-c55ded91a20c", "1560448075-bb485b067938",
]

# Typical Dubai ANNUAL RENT (AED) by area + bedroom count (ballpark 2026).
MARKET_RENT = {
    ("Dubai Marina", 1): 95_000,
    ("Dubai Marina", 2): 140_000,
    ("Downtown Dubai", 1): 120_000,
    ("Downtown Dubai", 2): 185_000,
    ("JVC", 1): 65_000,
}

# (area, bedrooms, how_many_honest_listings) — each group >=4 so price stats hold.
GROUPS = [
    ("Dubai Marina", 1, 6),
    ("Dubai Marina", 2, 5),
    ("Downtown Dubai", 1, 5),
    ("Downtown Dubai", 2, 5),
    ("JVC", 1, 5),
]

AGENTS = [
    ("AG-11", "Sara Properties"),
    ("AG-23", "Gulf Homes RE"),
    ("AG-34", "Skyline Realty"),
    ("AG-47", "Marina Estates"),
    ("AG-58", "Prime Stay"),
]
SCAM_AGENT = ("AG-99", "QuickLet Brokers")  # the planted bad actor


def _cache_path(photo_id: str) -> Path:
    return get_settings().photo_cache_dir / f"{photo_id}.jpg"


def _download(photo_id: str) -> bool:
    """Fetch one real photo into the cache. Returns True on success."""
    s = get_settings()
    url = (f"https://images.unsplash.com/photo-{photo_id}"
           f"?w={s.photo_width}&h={s.photo_height}&fit=crop&q=60")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=s.download_timeout) as r:
            data = r.read()
        if len(data) < 2000:  # too small to be a real photo
            return False
        _cache_path(photo_id).write_bytes(data)
        return True
    except Exception:  # noqa: BLE001 (offline / blocked -> fall back)
        return False


def _placeholder(dst: Path, seed_text: str, seed: int) -> None:
    """Distinct generated image, used only if a real photo can't be downloaded."""
    s = get_settings()
    rng = random.Random(seed)
    img = Image.new("RGB", (s.photo_width, s.photo_height), (rng.randint(0, 255),) * 3)
    d = ImageDraw.Draw(img)
    for _ in range(rng.randint(7, 12)):
        x0, y0 = rng.randint(0, s.photo_width - 40), rng.randint(0, s.photo_height - 40)
        x1, y1 = x0 + rng.randint(40, 180), y0 + rng.randint(40, 180)
        fill = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        (d.rectangle if rng.random() < 0.5 else d.ellipse)([x0, y0, x1, y1], fill=fill)
    d.text((20, 20), seed_text, fill=(255, 255, 255))
    img.filter(ImageFilter.SMOOTH).save(dst, "JPEG")


def _ensure_cache() -> None:
    """Download any missing real photos once. Placeholder-fill on failure."""
    get_settings().photo_cache_dir.mkdir(parents=True, exist_ok=True)
    missing = [pid for pid in PHOTO_IDS if not _cache_path(pid).exists()]
    if missing:
        log.info("Fetching %d real apartment photos (one-time)...", len(missing))
    for i, pid in enumerate(missing):
        if not _download(pid):
            log.warning("Photo %s unavailable; using a generated placeholder", pid)
            _placeholder(_cache_path(pid), pid[:6], seed=i)


def _use_photo(photo_id: str, listing_id: str) -> str:
    """Copy a cached photo into images/ under the listing's name; return its path."""
    dst = get_settings().images_dir / f"{listing_id}.jpg"
    shutil.copy(_cache_path(photo_id), dst)
    return str(dst)


def _near_dup_copy(src: str, dst_path: Path) -> None:
    """A realistic light re-post edit: small brightness bump + tiny watermark.
    Keeps the perceptual hash close (so pHash catches it; a file hash wouldn't)."""
    img = Image.open(src).convert("RGB")
    img = ImageEnhance.Brightness(img).enhance(1.04)
    ImageDraw.Draw(img).text((8, 8), "(c)", fill=(245, 245, 245))
    img.save(dst_path, "JPEG")


def build_listings() -> list[Listing]:
    """Return listing dicts AND materialise their images in the images dir."""
    _ensure_cache()
    images_dir = get_settings().images_dir
    if images_dir.exists():
        shutil.rmtree(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)

    photo_pool = iter(PHOTO_IDS)
    listings: list[Listing] = []
    counter = 1000

    # ---- 1. Honest baseline listings (each a DISTINCT real photo) ----
    for area, beds, n in GROUPS:
        market = MARKET_RENT[(area, beds)]
        for _ in range(n):
            counter += 1
            lid = f"PF-{counter}"
            photo_id = next(photo_pool)
            price = int(market * random.uniform(0.88, 1.12) / 1000) * 1000
            agent_id, agent_name = random.choice(AGENTS)
            listings.append({
                "id": lid,
                "title": f"{beds}BR Apartment in {area}",
                "description": f"Spacious {beds} bedroom apartment in {area}. "
                               "Well maintained, bright, close to metro and amenities.",
                "price_aed": price,
                "bedrooms": beds,
                "size_sqft": 600 + beds * 350 + random.randint(-40, 60),
                "location": area,
                "property_type": "Apartment",
                "listing_type": "rent",
                "agent_id": agent_id,
                "agent_name": agent_name,
                "photo_id": photo_id,
                "image_paths": [_use_photo(photo_id, lid)],
                "is_planted_problem": None,
            })

    def _scam(lid, donor, title, desc, price, problem, photo_path):
        listings.append({
            "id": lid, "title": title, "description": desc, "price_aed": price,
            "bedrooms": donor["bedrooms"], "size_sqft": donor["size_sqft"],
            "location": donor["location"], "property_type": "Apartment",
            "listing_type": "rent", "agent_id": SCAM_AGENT[0],
            "agent_name": SCAM_AGENT[1], "photo_id": donor["photo_id"],
            "image_paths": [photo_path], "is_planted_problem": problem,
        })

    # ---- 2. PLANT: exact duplicate photo from a DIFFERENT agent ----
    donor = listings[0]
    counter += 1
    dup_id = f"PF-{counter}"
    shutil.copy(donor["image_paths"][0], images_dir / f"{dup_id}.jpg")
    _scam(dup_id, donor, f"{donor['bedrooms']}BR {donor['location']} - HOT DEAL",
          "Amazing unit, ready to move in. Same building.", donor["price_aed"],
          "duplicate_image", str(images_dir / f"{dup_id}.jpg"))

    # ---- 3. PLANT: near-duplicate (lightly edited re-post) ----
    donor2 = listings[6]
    counter += 1
    near_id = f"PF-{counter}"
    _near_dup_copy(donor2["image_paths"][0], images_dir / f"{near_id}.jpg")
    _scam(near_id, donor2, f"{donor2['bedrooms']}BR {donor2['location']} - No commission",
          "Direct from owner, same layout, great view.", donor2["price_aed"],
          "duplicate_image", str(images_dir / f"{near_id}.jpg"))

    # ---- 4. PLANT: bait price + STOLEN photo (textbook scam -> LOW trust) ----
    for area, beds, frac in [("Dubai Marina", 1, 0.45), ("Downtown Dubai", 2, 0.5)]:
        src = next(c for c in listings if c["location"] == area
                   and c["bedrooms"] == beds and c["is_planted_problem"] is None)
        counter += 1
        bait_id = f"PF-{counter}"
        shutil.copy(src["image_paths"][0], images_dir / f"{bait_id}.jpg")
        _scam(bait_id, src, f"{beds}BR {area} - LOWEST PRICE GUARANTEED",
              f"Unbelievable price for {area}! Call now before it's gone.",
              int(MARKET_RENT[(area, beds)] * frac / 1000) * 1000,
              "price_bait+duplicate_image", str(images_dir / f"{bait_id}.jpg"))

    # ---- 5. PLANT: photo that contradicts the description (for the CLIP check) ----
    counter += 1
    mismatch_id = f"PF-{counter}"
    photo_id = next(photo_pool)
    listings.append({
        "id": mismatch_id,
        "title": "1BR Dubai Marina - Panoramic Sea View",
        "description": "Direct beachfront with full panoramic sea view from every "
                       "room, steps from the marina promenade and the open ocean.",
        "price_aed": MARKET_RENT[("Dubai Marina", 1)],
        "bedrooms": 1, "size_sqft": 820, "location": "Dubai Marina",
        "property_type": "Apartment", "listing_type": "rent",
        "agent_id": SCAM_AGENT[0], "agent_name": SCAM_AGENT[1],
        "photo_id": photo_id,
        "image_paths": [_use_photo(photo_id, mismatch_id)],  # an indoor photo, no sea
        "is_planted_problem": "photo_text_mismatch",
    })

    return listings
