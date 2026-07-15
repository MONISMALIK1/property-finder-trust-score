"""
trustscore.service
==================
The scoring service from SYSTEM_DESIGN.md (section 3): the synchronous pre-publish
gate. The Listing/CMS service POSTs a listing and gets back a trust score, a band,
a decision, and the reasons — reusing the exact same scoring core as the CLI and
dashboard (one source of truth).

Run:
    uvicorn trustscore.service:app --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import get_settings
from .logging import configure_logging, get_logger
from .pipeline import run, summarise
from .sampledata import build_listings

log = get_logger("service")

# Band -> what the Listing Service should do with the listing.
DECISION = {"High": "publish", "Medium": "monitor", "Low": "review"}

STATE: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    configure_logging()
    log.info("Loading scoring corpus...")
    STATE["corpus"] = build_listings()
    STATE["labels"] = []
    log.info("Service ready with %d listings in corpus", len(STATE["corpus"]))
    yield
    STATE.clear()


settings = get_settings()
app = FastAPI(title=settings.api_title, version=settings.api_version, lifespan=lifespan)


class ListingIn(BaseModel):
    id: str
    agent_id: str = "AG-UNKNOWN"
    agent_name: str = "Unknown Agent"
    location: str
    bedrooms: int = 1
    listing_type: str = "rent"
    property_type: str = "Apartment"
    price_aed: int = Field(gt=0)
    size_sqft: int = 800
    description: str = ""
    image_paths: list[str] = []


class ScoreOut(BaseModel):
    listing_id: str
    trust_score: int
    band: str
    decision: str
    reasons: list[str]


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    if not STATE.get("corpus"):
        raise HTTPException(503, "corpus not loaded")
    return {"status": "ready", "corpus_size": len(STATE["corpus"])}


@app.post("/v1/score", response_model=ScoreOut)
def score(listing: ListingIn, enable_clip: bool = False):
    """Score one listing against the current corpus and return a decision."""
    incoming = listing.model_dump()
    incoming["is_planted_problem"] = None
    scored = run(STATE["corpus"] + [incoming], enable_clip=enable_clip)
    me = next((s for s in scored if s["id"] == listing.id), None)
    if me is None:
        raise HTTPException(500, "scoring failed")
    return ScoreOut(
        listing_id=me["id"],
        trust_score=me["trust_score"],
        band=me["trust_band"],
        decision=DECISION[me["trust_band"]],
        reasons=me["reasons"],
    )


@app.get("/v1/listings")
def listings():
    """Current corpus scored, plus headline stats."""
    scored = run(STATE["corpus"])
    return {"summary": summarise(scored),
            "listings": [{"id": s["id"], "trust_score": s["trust_score"],
                          "band": s["trust_band"], "decision": DECISION[s["trust_band"]],
                          "reasons": s["reasons"]} for s in scored]}


@app.post("/v1/review/{listing_id}")
def review(listing_id: str, verdict: str, reviewer_id: str = "rev-1"):
    """Record a reviewer verdict (the label that would feed model retraining)."""
    if verdict not in {"fake", "genuine"}:
        raise HTTPException(422, "verdict must be 'fake' or 'genuine'")
    STATE["labels"].append({"listing_id": listing_id, "verdict": verdict,
                            "reviewer_id": reviewer_id})
    log.info("Recorded verdict '%s' for %s (%d labels total)",
             verdict, listing_id, len(STATE["labels"]))
    return {"recorded": True, "labels_collected": len(STATE["labels"])}
