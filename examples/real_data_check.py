"""
examples/real_data_check.py
==========================
Runs the Trust Score price-outlier signal on REAL Dubai property data to validate
it on genuine market prices (not the synthetic sample).

Data: real DLD sales transactions ("Dubai Residential Formatted.csv" from the
public repo jaezak/dubai_housing_predictions). Download it, then:

    python examples/real_data_check.py --csv "/path/to/Dubai Residential Formatted.csv"

NOTE: this real dataset has no listing photos or marketing descriptions, so the
duplicate-image and CLIP signals are not exercised here — only the price-outlier
signal, which is exactly what real price data is for.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# Make the package importable when run as a standalone script (no install needed).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trustscore.signals import price_outlier_flags  # noqa: E402


def load(path: str, limit: int | None = None, min_price: int = 0,
         per_sqm: bool = False) -> list[dict]:
    """Map the real DLD CSV rows into the pipeline's listing schema.

    `min_price` drops obvious non-market records (token transfers, partial
    registrations) that real transaction data is full of — basic data hygiene.
    `per_sqm` normalises price by size (AED per m²) so the comparison isn't
    confounded by a small unit simply costing less than a large one — finer
    segmentation, exactly as SYSTEM_DESIGN.md recommends.
    """
    listings: list[dict] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, raw in enumerate(reader):
            if limit and i >= limit:
                break
            row = {(k.strip() if k else k): (v or "").strip() for k, v in raw.items()}
            area = row.get("Area", "")
            beds_raw = row.get("Bedrooms", "")
            try:
                amount = int(row.get("Amount", "0").replace(",", ""))
                size = float(row.get("Property Size (sq.m)", "0") or 0)
            except ValueError:
                continue
            if amount < max(1, min_price) or not area:
                continue
            price = amount
            if per_sqm:
                if size < 10:        # skip parking bays / bad sizes
                    continue
                price = round(amount / size)
            listings.append({
                "id": row.get("Transaction Number", f"row-{i}"),
                "location": area,
                "bedrooms": int(beds_raw) if beds_raw.isdigit() else 0,
                "listing_type": "sale",
                "price_aed": price,
                "agent_name": row.get("Project", "") or "Unknown",
                "image_paths": [],
                "description": "",
            })
    return listings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="path to the real Dubai CSV")
    ap.add_argument("--limit", type=int, default=None, help="cap rows (for a quick run)")
    ap.add_argument("--min-price", type=int, default=0,
                    help="drop records below this AED amount (non-market noise)")
    ap.add_argument("--per-sqm", action="store_true",
                    help="normalise price by size (AED/m²) for finer segmentation")
    args = ap.parse_args()

    listings = load(args.csv, args.limit, args.min_price, args.per_sqm)
    flags = price_outlier_flags(listings)
    pct = 100 * len(flags) / len(listings) if listings else 0

    print(f"\nLoaded {len(listings):,} REAL Dubai transactions")
    print(f"Price-outlier signal flagged {len(flags):,} ({pct:.1f}%) as priced well "
          f"below their (area, bedrooms) peer median.\n")

    by_id = {x["id"]: x for x in listings}
    worst = sorted(flags.items(), key=lambda kv: kv[1]["ratio"])[:10]
    print(f"  {'Txn':<16}{'Area':<24}{'Bd':<4}{'Price (AED)':>14}{'Median':>14}{'%med':>7}")
    print("  " + "-" * 80)
    for tid, f in worst:
        lst = by_id[tid]
        print(f"  {tid[:15]:<16}{lst['location'][:23]:<24}{lst['bedrooms']:<4}"
              f"{f['price']:>14,}{f['group_median']:>14,}{int(f['ratio'] * 100):>6}%")
    print()


if __name__ == "__main__":
    main()
