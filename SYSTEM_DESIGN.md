# System Design — Listing Trust Score Service

> A production design for the service that scores every property listing for
> trustworthiness (fake / duplicate / bait) before it reaches a user.
> Written as a senior-engineer design doc: requirements, scale math, architecture,
> deep dives, failure modes, MLOps, and rollout. The prototype in this repo is the
> "single-box" version of the scoring core described here.

---

## 1. Problem & goals

**Problem.** Listings are uploaded by thousands of independent agents. A meaningful
fraction are fake, duplicated, or baited (under-priced to generate calls). Manual
review cannot keep up, so fakes reach users, erode trust, and now create
**regulatory exposure** (RERA/DLD crackdown on fake listings).

**Goal.** A service that scores each listing's trustworthiness in near-real-time,
**gates publication** of the worst offenders into a human review queue, and
**continuously learns** from reviewer decisions — without harming honest agents
through false positives.

### Functional requirements
1. Score a listing on create **and** on update (photos or price changed).
2. Detect: (a) duplicate/near-duplicate photos across listings & agents,
   (b) bait pricing vs the local market, (c) photo–description mismatch.
3. Return a **0–100 trust score + a band + human-readable reasons** (explainable).
4. Route by policy: auto-publish / publish-and-monitor / hold-for-review.
5. Feed reviewer decisions back as labels to improve the models.

### Non-functional requirements
| Property | Target |
|---|---|
| Pre-publish scoring latency | p99 < 800 ms (else fall back to async "under review") |
| Availability | 99.9% for the scoring API |
| Throughput | handle 10× average write spikes without dropping events |
| Explainability | every score ships the reasons that produced it |
| Correctness bias | optimise to **minimise false positives** (don't block honest listings); recall on fraud is a tunable second priority |
| Auditability | every decision + model version is logged and replayable |

---

## 2. Scale estimation (back-of-envelope)

Assumptions (label them — interviewers reward this):

- Active listings: **~1.5M**; avg **8 images** each → **~12M images**.
- Writes: **40k new + 120k updated listings/day ≈ 160k events/day**
  → avg **~1.9 events/s**, business-hours peak (~5×) **~10 events/s**.
- Each event embeds up to 8 images → **peak ~80 image-embeddings/s**.
- Embedding vector: 512-dim float32 = **2 KB** → 12M × 2 KB = **~24 GB** index
  (fits in RAM for a sharded ANN index).
- pHash: 8 bytes × 12M = **~100 MB** (trivially in-memory).
- Trust scores: 1.5M small rows — negligible.

**Takeaways.** Write QPS is *low*; the cost centre is **GPU image inference** and
**approximate-nearest-neighbour (ANN) search over 12M vectors**. Both are
comfortably served by 1–2 GPUs + an in-memory ANN index with headroom. This is a
**throughput + correctness** problem, not a high-QPS problem.

---

## 3. API design

The service is internal (called by the Listing/CMS service), not public.

```
POST /v1/score
  body: { listing_id, agent_id, location, bedrooms, listing_type,
          price_aed, description, image_urls[] }
  resp: { trust_score: 0-100, band: "Low|Medium|High",
          decision: "publish|monitor|review",
          reasons: [ {code, message, evidence} ],
          model_version, scored_at }

GET  /v1/listings/{id}/score        -> last score + history
POST /v1/review/{id}                -> reviewer verdict (label) {verdict, reviewer_id}
GET  /healthz | /readyz             -> liveness / readiness
```

Design choices: **idempotent** by `(listing_id, content_hash)` so re-delivered
events don't double-score; **synchronous** path returns fast with whatever signals
are ready and degrades gracefully if one is slow (see §7).

---

## 4. High-level architecture

```
                       ┌─────────────────────────────────────────────┐
  Agent / CMS  ──POST──▶  Listing Service  ──emits──▶  Event Bus (Kafka/SQS)
   uploads listing      └─────────────────────────────────────────────┘
                                                          │ listing.created / .updated
                                                          ▼
                                            ┌───────────────────────────┐
                                            │   Trust-Scoring Workers    │  (autoscaled)
                                            │  orchestrate the 3 signals │
                                            └───────────────────────────┘
                    ┌───────────────┬───────────────┬───────────────────┐
                    ▼               ▼               ▼                   ▼
         Image Inference     Vector Index     Price Feature      Decision Engine
         (CLIP/embeds, GPU)  (ANN dedup)      Store (segment     (rules→model,
         Triton/TorchServe   FAISS/Milvus     medians, Redis)    weights, reasons)
                    │               │               │                   │
                    └───────────────┴──────┬────────┴───────────────────┘
                                           ▼
                          Score Store (Postgres + Redis cache)
                                           │
                         decision = review │ ──▶  Human Review Queue (UI)
                                           │            │ verdicts
                                           ▼            ▼
                                  Publish / Monitor   Label Store ──▶ Training Pipeline
                                                                       (retrain, eval,
                                                                        model registry)
```

**Two paths:**
- **Synchronous pre-publish gate** (the `/v1/score` call): fast, returns a decision so
  the Listing Service knows whether to publish or hold.
- **Asynchronous re-scan**: event-driven on update + a nightly batch sweep of the
  whole corpus (catches duplicates created *after* a listing was first scored, and
  re-scores when models change).

---

## 5. Storage & data model

| Data | Store | Why |
|---|---|---|
| Listing metadata | Postgres (their existing DB) | source of truth, relational queries |
| Images | Object store / their CDN (S3) | we **reference URLs**, never re-store |
| Image embeddings + pHash | Vector DB (Milvus / pgvector / FAISS) | ANN dedup search |
| Price segment stats | Redis (hot) + Postgres (cold) | O(1) median/MAD lookup per segment |
| Trust scores + history | Postgres + Redis cache | audit trail + fast reads |
| Reviewer labels | Postgres (append-only) | training data, immutable |
| Events | Kafka / SQS | decoupling, replay, backpressure |

`segment = (location, property_type, bedrooms, listing_type)` is the key unit for
price comparison and is precomputed incrementally.

---

## 6. Component deep dives

### 6.1 Duplicate image detection at scale — the real engineering problem
The prototype compares every image to every other (O(n²)) — fine for 200 listings,
**fatal for 12M images**. Production uses a two-tier funnel:

1. **Tier 1 — cheap exact/near via pHash + LSH.** Compute a 64-bit perceptual hash
   per image; index hashes with **LSH bit-sampling** (or a BK-tree) so a near-dup
   lookup is sublinear instead of scanning 12M. Catches re-saves, watermarks,
   brightness tweaks (Hamming distance ≤ ~6).
2. **Tier 2 — semantic near-dup via embeddings + ANN.** pHash misses crops, rotations,
   and re-shoots of the same room. So also embed each image (CLIP / a fine-tuned
   ResNet) into a 512-dim vector and query an **ANN index (FAISS IVF/HNSW, Milvus)**
   for cosine-near neighbours. Catches "same flat, different angle."

**Cross-agent weighting:** a duplicate across *different agents* is a far stronger
fraud signal than the same agent reusing a hero shot — the decision engine weights
it accordingly (matches the prototype's `cross_agent` penalty).

**Incremental, not batch:** embeddings/hashes are computed once per image and only
recomputed when an image changes (content-addressed by image hash) → big GPU cost
saving.

### 6.2 Bait-price detection
Maintain **streaming aggregates per segment**: median and MAD (median absolute
deviation — robust to the very outliers we hunt). On score, look up the segment's
median in Redis and flag if `price < bait_ratio × median`. Cold-start / thin
segments (< N comparables) abstain rather than guess. Aggregates update
incrementally as listings change; a nightly job recomputes from Postgres for
correctness.

### 6.3 Photo–description mismatch (CLIP)
A GPU inference service (**Triton / TorchServe**) serves CLIP with **dynamic
batching**. Compute similarity between the description (key claims like "sea view",
"furnished") and each image; low max-similarity ⇒ photos may not back the claims.
This is the most expensive signal, so it runs **async/best-effort** and is excluded
from the synchronous gate if it would blow the latency budget.

### 6.4 Decision engine (and its evolution)
- **v1 (now): transparent weighted rules.** Start at 100, subtract per-signal
  penalties, map to bands. Easy to explain to reviewers and regulators — this is
  what the prototype implements.
- **v2: learned model.** Once labels accumulate, train a **gradient-boosted
  classifier** (XGBoost/LightGBM) on engineered features (dup distance, cross-agent
  flag, price ratio, CLIP score, agent reputation, listing age, photo count).
  Output = fraud probability; **explainability via per-feature contributions
  (SHAP)** so every decision still ships reasons. Keep the rules as a guardrail/floor.

### 6.5 Human-in-the-loop & the feedback loop
`decision = review` listings go to a **priority queue** (worst score first).
Reviewer verdicts are written to the **label store** → these are the gold labels
that (a) measure precision/recall and (b) train v2. This closes the loop: the
system gets better precisely where it was uncertain. Reviewer capacity is finite,
so the **threshold for "review" is tuned to their throughput**, not set blindly.

---

## 7. Reliability & graceful degradation

Each signal is **independent and optional** (mirrors the prototype). If a
dependency is down, we **score with the rest and annotate the gap** rather than
fail the listing:

| Failure | Behaviour |
|---|---|
| CLIP/GPU service down | skip photo-text signal, score on dup + price, mark `clip_unavailable` |
| Vector DB unavailable | fall back to Tier-1 pHash-only dedup |
| Price store cold/thin | abstain on price signal (no false bait flags) |
| Scoring exceeds latency budget | return partial score, finish remaining signals async, re-emit |
| Worker overload | Kafka buffers; autoscale consumers; never drop events |

Default-safe policy: when signals are missing, **bias toward publish-and-monitor**,
not block — a wrongly-blocked honest agent is a worse outcome than a briefly-live
suspicious listing that the async re-scan will catch.

---

## 8. MLOps / model lifecycle

- **Model registry + versioning**: every score records `model_version`; decisions
  are replayable.
- **Shadow mode**: new models score in parallel without affecting decisions until
  their precision/recall beats the incumbent on held-out labels.
- **Champion/challenger (A/B)**: gradual rollout by traffic %.
- **Drift detection**: monitor feature distributions and flag-rate; new fraud
  tactics show up as drift → trigger relabel/retrain.
- **Threshold management**: bands/penalties are config, tuned on a labelled
  validation set and against reviewer capacity — not hardcoded in code paths.

---

## 9. Observability

- **Business**: flag rate, % auto-published, reviewer queue depth, complaints-about-
  fakes per 1k listings (the north-star outcome).
- **Quality**: precision/recall on a continuously-sampled audited set; false-positive
  rate on honest agents.
- **System**: scoring p50/p99 latency, GPU utilisation, ANN query latency, event lag,
  signal-availability per request.
- **Alerts**: flag-rate spike (new attack or a bug), precision drop, queue backlog,
  GPU saturation.

---

## 10. Security, privacy & abuse resistance

- **Adversarial agents** will probe thresholds (tiny crops, ±AED nudges). Mitigate
  with the Tier-2 embedding dedup, **agent-reputation features**, and **non-public,
  periodically-rotated thresholds**.
- **Rate-limit** uploads per agent; repeat offenders escalate.
- **PII**: listing photos may contain people/plates → respect retention; embeddings
  are derived data, store only what's needed.
- **Least privilege** between services; signed internal calls.

---

## 11. Cost levers

GPU inference dominates. Controls: **content-addressed caching** (never re-embed an
unchanged image), **dynamic batching**, a **small fast model for Tier-1** with CLIP
reserved for ambiguous cases, and **CPU ANN** (HNSW) where GPU isn't needed.

---

## 12. Rollout plan

1. **Phase 0 (this repo):** offline scoring core proven on a sample → demo + buy-in.
2. **Phase 1:** deploy as an **async shadow** scorer on the live event stream; log
   scores, change nothing; measure precision/recall vs a labelled audit.
3. **Phase 2:** turn on the **review queue** for `Low` scores only (highest precision
   band) — humans stay in control.
4. **Phase 3:** expand to the **synchronous pre-publish gate**; add Tier-2 embedding
   dedup and the learned v2 model behind shadow/A-B.
5. **Phase 4:** automate the safest actions; keep humans on the ambiguous middle.

---

## 13. Key trade-offs (the senior summary)

- **Rules first, ML later.** Explainability + zero training data at launch beat a
  black-box model nobody trusts. Earn the right to ML with labels from Phase 1–2.
- **Async-first, sync where it pays.** Most value comes from catching fakes within
  seconds, not blocking the publish call; the synchronous gate is added only for the
  worst, highest-confidence band.
- **False positives are the expensive error.** The whole policy biases toward
  protecting honest agents and using humans for the ambiguous cases.
- **Dedup is the hard part, not the score.** The scoring formula is simple; doing
  near-duplicate search over 12M images cheaply and incrementally is the real
  engineering, and where a vector index + content-addressed caching earn their keep.
