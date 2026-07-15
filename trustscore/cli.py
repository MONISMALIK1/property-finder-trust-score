"""
trustscore.cli
=============
Command-line entry point (installed as the ``trustscore`` console script). Scores
the sample set and prints the worst offenders + the headline numbers.

    trustscore            # score the sample set
    trustscore --clip     # also run the CLIP photo/text check (needs the model)
"""

from __future__ import annotations

import argparse

from .logging import configure_logging
from .pipeline import run, summarise
from .sampledata import build_listings


def main() -> None:
    parser = argparse.ArgumentParser(description="Listing Trust Score")
    parser.add_argument("--clip", action="store_true",
                        help="enable the CLIP photo/text mismatch check (slow, needs model)")
    parser.add_argument("--limit", type=int, default=12,
                        help="how many flagged listings to print")
    args = parser.parse_args()

    configure_logging()
    listings = build_listings()
    scored = run(listings, enable_clip=args.clip)
    stats = summarise(scored)

    print("\n" + "=" * 70)
    print("  LISTING TRUST SCORE")
    print("=" * 70)
    print(f"  Scanned {stats['total']} listings -> flagged {stats['flagged']} "
          f"({stats['flagged_pct']}%) as suspicious, {stats['low_trust']} LOW trust.")
    print("=" * 70 + "\n")

    print(f"  {'ID':<10}{'Score':>6}  {'Band':<8}{'Location':<16}Why")
    print("  " + "-" * 90)
    shown = 0
    for s in scored:
        if not s["flags"]:
            continue
        reason = s["reasons"][0] if s["reasons"] else ""
        print(f"  {s['id']:<10}{s['trust_score']:>6}  {s['trust_band']:<8}"
              f"{s['location']:<16}{reason[:60]}")
        shown += 1
        if shown >= args.limit:
            break
    print()
    print("  Tip: run the visual dashboard with  ->  streamlit run dashboard.py\n")


if __name__ == "__main__":
    main()
