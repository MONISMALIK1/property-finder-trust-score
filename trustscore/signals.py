"""
trustscore.signals
==================
The three "lie detectors". Each takes the list of listings and returns a dict
mapping listing_id -> a finding (or absence of one). They are deliberately
independent so you can explain, test, and tune each on its own.

  1. duplicate_image_flags  -> perceptual hashing (catches re-posted photos)
  2. price_outlier_flags    -> robust median test (catches bait pricing)
  3. photo_text_flags       -> CLIP image/text similarity (catches mismatched photos)

Thresholds default to trustscore.config (overridable per call for tests/tuning).
THE 'WHY' behind each technique is written above the function — read those first.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from pathlib import Path
from typing import Optional

import imagehash
from PIL import Image

from .config import get_settings
from .logging import get_logger
from .models import Listing

log = get_logger("signals")


# --------------------------------------------------------------------------- #
# 1. DUPLICATE IMAGES  —  perceptual hashing
# --------------------------------------------------------------------------- #
# WHY perceptual hashing (not a normal file hash)?
#   A normal hash (md5/sha) changes completely if even ONE pixel changes, so a
#   re-poster only has to re-save the JPEG to defeat it. A *perceptual* hash
#   (pHash) instead summarises what the image LOOKS like into a 64-bit
#   fingerprint. Two images that look alike get fingerprints that are close in
#   "Hamming distance" (number of differing bits). So:
#       distance 0      -> identical photo
#       distance <= ~6  -> near-duplicate (lightly edited / re-cropped / blurred)
#   That is exactly the "same flat re-posted by 5 agents" pattern.

def _phash(image_path: str):
    """Return the perceptual hash of an image, or None if it can't be read."""
    try:
        with Image.open(image_path) as img:
            return imagehash.phash(img.convert("RGB"))
    except (FileNotFoundError, OSError):
        return None


def duplicate_image_flags(listings: list[Listing],
                          near_dup_distance: Optional[int] = None) -> dict[str, dict]:
    """
    Flag listings whose photo matches another listing's photo (esp. a different
    agent). Returns {listing_id: {"matched_with": [...], "min_distance": int}}.
    """
    if near_dup_distance is None:
        near_dup_distance = get_settings().near_dup_distance

    hashed: list[tuple[str, str, object]] = []  # (listing_id, agent_id, hash)
    for lst in listings:
        for path in lst.get("image_paths", []):
            h = _phash(path)
            if h is not None:
                hashed.append((lst["id"], lst.get("agent_id"), h))

    flags: dict[str, dict] = {}
    # Compare every image to every other (fine for a few hundred listings; for
    # millions you'd swap this O(n^2) loop for an ANN index — see SYSTEM_DESIGN.md).
    for i in range(len(hashed)):
        id_i, agent_i, hash_i = hashed[i]
        for j in range(i + 1, len(hashed)):
            id_j, agent_j, hash_j = hashed[j]
            if id_i == id_j:
                continue
            distance = hash_i - hash_j  # imagehash overloads '-' as Hamming distance
            if distance <= near_dup_distance:
                cross_agent = agent_i != agent_j
                for a, b in ((id_i, id_j), (id_j, id_i)):
                    rec = flags.setdefault(a, {"matched_with": [], "min_distance": 64,
                                               "cross_agent": False})
                    if b not in rec["matched_with"]:
                        rec["matched_with"].append(b)
                    rec["min_distance"] = min(rec["min_distance"], distance)
                    rec["cross_agent"] = rec["cross_agent"] or cross_agent
    if flags:
        log.debug("duplicate_image_flags: %d listings share photos", len(flags))
    return flags


# --------------------------------------------------------------------------- #
# 2. PRICE OUTLIERS  —  robust median test
# --------------------------------------------------------------------------- #
# WHY median + ratio (not mean + standard deviation)?
#   Bait listings are extreme by design, and a handful of extreme values drag the
#   MEAN around and inflate the standard deviation — so the very outliers you want
#   to catch hide the others. The MEDIAN barely moves when a few values are crazy
#   ("robust statistic"). So we group similar homes (same area + bedroom count)
#   and flag any listing priced far BELOW that group's median — the classic
#   "too good to be true" bait that gets people to call.
#
# WHY compare PER-SQFT, not raw price?
#   Bedroom count is a crude size proxy: a 2BR can be 1,100 sqft or 1,800 sqft, and
#   the big one legitimately costs more. Comparing raw prices lets a fairly-priced
#   small unit look like a bargain, and lets a genuinely underpriced big unit hide
#   near the median. AED-per-sqft is the real apples-to-apples unit of value, so we
#   compare on that when size is known (toggle: settings.price_use_per_sqft) and
#   fall back to raw price for any listing missing its size.

def price_outlier_flags(listings: list[Listing], bait_ratio: Optional[float] = None,
                        min_group: Optional[int] = None,
                        use_per_sqft: Optional[bool] = None) -> dict[str, dict]:
    """
    Flag listings priced suspiciously low for their (location, bedrooms) peer group.
    Compares AED/sqft when size is known (size-fair), else raw price.
    Returns {id: {"price": int, "group_median": float, "ratio": float, "basis": str}}
    where group_median is the size-adjusted typical price for THAT unit.
    """
    settings = get_settings()
    if bait_ratio is None:
        bait_ratio = settings.bait_ratio
    if min_group is None:
        min_group = settings.price_min_group
    if use_per_sqft is None:
        use_per_sqft = settings.price_use_per_sqft

    groups: dict[tuple, list[Listing]] = defaultdict(list)
    for lst in listings:
        groups[(lst["location"], lst["bedrooms"], lst["listing_type"])].append(lst)

    flags: dict[str, dict] = {}
    for group in groups.values():
        # Split the peer group by the fairest basis each member supports: AED/sqft
        # when we know its size, raw price otherwise. We never compare the two
        # against the same median — a per-sqft value and a raw price aren't the
        # same scale — so each cohort is judged on its own median.
        per_sqft, raw = [], []
        for g in group:
            size = g.get("size_sqft") or 0
            if use_per_sqft and size > 0:
                per_sqft.append((g, g["price_aed"] / size))
            else:
                raw.append((g, float(g["price_aed"])))

        for cohort, basis in ((per_sqft, "price_per_sqft"), (raw, "price")):
            if len(cohort) < min_group:
                continue  # too few comparables to judge fairly
            median = statistics.median(value for _, value in cohort)
            if median <= 0:
                continue
            for g, value in cohort:
                ratio = value / median
                if ratio < bait_ratio:
                    # For per-sqft, report the typical price for a unit THIS size
                    # (median AED/sqft × its size) so the number stays meaningful.
                    typical = median * (g["size_sqft"] if basis == "price_per_sqft"
                                        else 1)
                    flags[g["id"]] = {
                        "price": g["price_aed"],
                        "group_median": round(typical),
                        "ratio": round(ratio, 2),
                        "basis": basis,
                    }
    return flags


# --------------------------------------------------------------------------- #
# 3. PHOTO vs TEXT MISMATCH  —  CLIP  (optional, needs torch+transformers)
# --------------------------------------------------------------------------- #
# WHY CLIP?
#   CLIP puts an IMAGE and a piece of TEXT into the same "meaning space", so you
#   can measure how well a photo matches a sentence via cosine similarity. If a
#   description screams "full sea view" but the photo's similarity to that phrase
#   is low, the photo probably doesn't back up the claim. Off by default because
#   the model is a ~600MB download; turn it on once you have REAL listing photos.

_CLIP_CACHE: dict = {}


def _load_clip(model_name: str):
    if "model" not in _CLIP_CACHE:
        from transformers import CLIPModel, CLIPProcessor

        _CLIP_CACHE["model"] = CLIPModel.from_pretrained(model_name)
        _CLIP_CACHE["processor"] = CLIPProcessor.from_pretrained(model_name)
    return _CLIP_CACHE["model"], _CLIP_CACHE["processor"]


def photo_text_flags(listings: list[Listing], enable_clip: Optional[bool] = None,
                     min_similarity: Optional[float] = None) -> dict[str, dict]:
    """
    Flag listings whose best photo poorly matches their description text.
    No-op (returns {}) unless CLIP is enabled AND torch/transformers are installed.
    """
    settings = get_settings()
    if enable_clip is None:
        enable_clip = settings.enable_clip
    if min_similarity is None:
        min_similarity = settings.clip_min_similarity
    if not enable_clip:
        return {}
    try:
        import torch
        model, processor = _load_clip(settings.clip_model)
    except ImportError:
        log.warning("CLIP requested but torch/transformers not installed; skipping. "
                    "Install extras with: pip install '.[clip]'")
        return {}

    flags: dict[str, dict] = {}
    for lst in listings:
        text = lst.get("description", "")[:200]
        images = []
        for p in lst.get("image_paths", []):
            if Path(p).exists():
                try:
                    images.append(Image.open(p).convert("RGB"))
                except OSError:
                    pass
        if not text or not images:
            continue
        inputs = processor(text=[text], images=images, return_tensors="pt", padding=True)
        with torch.no_grad():
            out = model(**inputs)
        img_emb = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        txt_emb = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        sims = (img_emb @ txt_emb.T).squeeze(-1)
        best = float(sims.max())
        if best < min_similarity:
            flags[lst["id"]] = {"best_similarity": round(best, 3)}
    return flags
