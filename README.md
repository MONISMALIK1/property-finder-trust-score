# Property Finder — Listing Trust Score

[![tests](https://github.com/MONISMALIK1/property-finder-trust-score/actions/workflows/tests.yml/badge.svg)](https://github.com/MONISMALIK1/property-finder-trust-score/actions/workflows/tests.yml)

A prototype ML layer that flags **fake / duplicate / bait** property listings
*before* a user wastes time on them. It is an independent concept prototype, not
affiliated with Property Finder, and runs on synthetic data.

On the synthetic sample it flags 13% of listings as suspicious, including the planted
stolen-photo and bait-price cases.

**This repo is a proper installable package (`trustscore/`):**
1. **Scoring core** — `trustscore/signals.py`, `scoring.py`, `pipeline.py` (the ML logic),
   with all thresholds in `trustscore/config.py` (env-overridable) and structured
   logging in `trustscore/logging.py`.
2. **Surfaces** — `dashboard.py` (Streamlit), the `trustscore` CLI (`trustscore/cli.py`),
   and `trustscore/service.py` (FastAPI scoring API).
3. **Design** — [`SYSTEM_DESIGN.md`](SYSTEM_DESIGN.md) (how it scales to millions of
   listings: architecture, dedup at scale, MLOps, failure modes, rollout).

---

## Why this project exists (the problem)

Property Finder's own public feedback is full of the same complaints:

- **Fake / duplicate listings** and **photos that don't match reality**
  — [Trustpilot](https://www.trustpilot.com/review/www.propertyfinder.ae),
  [App Store reviews](https://apps.apple.com/ae/app/property-finder-real-estate/id897540233?see-all=reviews).
- **Bait-and-switch** ("that one's gone, but I have another").
- And critically, **Dubai's regulator (RERA / DLD) is actively cracking down on
  fake listings**, and portals are "feeling the pinch"
  — [Gulf News](https://gulfnews.com/business/property/dubais-crackdown-on-fake-property-listings-hits-its-mark---and-online-portals-feel-the-pinch-1.1724731587519).

So this is a problem portals are under real pressure to fix.

---

## How it works (3 independent signals → 1 score)

Each detector lives in `signals.py` and is explained inline. The short version:

| Signal | Technique | Catches |
|---|---|---|
| **Duplicate photos** | **Perceptual hashing** (pHash) — a fingerprint of what an image *looks like*, compared by Hamming distance | The same flat re-posted by several agents, even after a re-save / watermark / brightness tweak |
| **Bait pricing** | **Robust median test** — group by area + bedrooms, flag prices far below the group median | "Too good to be true" prices that exist only to make you call |
| **Photo vs description mismatch** | **CLIP** image/text similarity (optional) | A gorgeous stock photo glued onto a unit that looks nothing like it |

`scoring.py` starts every listing at **100** and subtracts a penalty per problem
found (a cross-agent duplicate is the strongest fraud tell, so it costs the most).
Output bands: **High ≥ 70**, **Medium 40–69**, **Low < 40**.

```
listings ─► signals.py ─► scoring.py ─► pipeline.py ─┬─► trustscore (CLI)
                                                     ├─► dashboard.py (Streamlit)
                                                     └─► service.py   (FastAPI)
        all thresholds & weights ← config.py (env-overridable)
```

---

## Run it

```bash
cd property-finder-trust-score
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dashboard,api]"      # installs the package + deps

trustscore                  # CLI: scores the sample set, prints the worst offenders
streamlit run dashboard.py  # visual dashboard (this is what you screen-record)
```

Expected CLI headline (sample runs on real apartment photos, downloaded once):

```
Scanned 31 listings -> flagged 7 (22.6%) as suspicious, 2 LOW trust.
PF-1029   20  Low   Dubai Marina    Photo matches 2 other listing(s) from a DIFFERENT agent...
```

### Configuration
Every threshold lives in `trustscore/config.py` and is overridable by env vars
(prefix `TRUSTSCORE_`) or a `.env` file — nothing is hardcoded. For example:

```bash
TRUSTSCORE_BAIT_RATIO=0.40 TRUSTSCORE_LOG_LEVEL=DEBUG trustscore
```

### Run the scoring API (the pre-publish gate)

```bash
uvicorn trustscore.service:app --port 8000

curl localhost:8000/healthz
curl -X POST localhost:8000/v1/score -H 'Content-Type: application/json' \
  -d '{"id":"NEW-1","agent_id":"AG-X","location":"Dubai Marina","bedrooms":1,
       "price_aed":42000,"description":"Lowest price!","image_paths":[]}'
```

Returns `{trust_score, band, decision: publish|monitor|review, reasons[]}`.
See [`SYSTEM_DESIGN.md`](SYSTEM_DESIGN.md) for how this scales to ~12M images.

### Optional: turn on the CLIP photo/text check
Only meaningful on **real photos**, and it pulls in PyTorch:
```bash
pip install -e ".[clip]"
trustscore --clip               # or toggle it in the dashboard sidebar
```

### Tests
```bash
pip install -e ".[dev]"
pytest -q
```

---

## Using REAL listings instead of the sample

The sample data is synthetic (scraping Property Finder's live site breaks their
ToS). To run on real exports, just hand `pipeline.run()` a list of dicts shaped
like this — nothing else changes:

```python
{
  "id": "...", "title": "...", "description": "...",
  "price_aed": 95000, "bedrooms": 1, "size_sqft": 850,
  "location": "Dubai Marina", "property_type": "Apartment",
  "listing_type": "rent", "agent_id": "...", "agent_name": "...",
  "image_paths": ["/path/or/url/to/photo.jpg"]
}
```

```python
from trustscore import run, summarise
scored = run(my_real_listings, enable_clip=True)
print(summarise(scored))
```

---

## Limitations

- Data is **synthetic**; real photos make CLIP and dedup far stronger.
- The duplicate scan is O(n²) — fine for a demo; production needs hash-bucketing /
  a BK-tree or a vector index for millions of images.
- Thresholds (`near_dup_distance`, `bait_ratio`, CLIP `min_similarity`) need
  calibration on real labelled data.
