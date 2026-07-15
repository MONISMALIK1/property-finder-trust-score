"""
app.py
======
A product-grade dashboard for the Listing Trust Score -- this is what you
screen-record for the demo. Clean, no emoji.

    streamlit run app.py

Layout:
  - header with a logo mark + headline metrics
  - two charts: trust-band distribution and flag-type breakdown
  - a sortable listings table with real photo thumbnails
  - an "Investigate" panel that shows duplicate photos SIDE BY SIDE (the smoking gun)
"""

from __future__ import annotations

import base64
import io

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

from trustscore.sampledata import build_listings
from trustscore.pipeline import run, summarise

st.set_page_config(page_title="Listing Trust Score", page_icon=None, layout="wide")

BAND_COLOR = {"High": "#1a7f37", "Medium": "#9a6700", "Low": "#cf222e"}
FLAG_LABEL = {
    "duplicate_image": "Duplicate photo",
    "price_bait": "Bait pricing",
    "photo_text_mismatch": "Photo vs description",
}
FLAG_COLOR = {"Duplicate photo": "#b35900", "Bait pricing": "#8250df",
              "Photo vs description": "#0b6e6e"}

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
def _h(s: str) -> str:
    """Strip per-line indentation so Streamlit renders HTML, not a Markdown code block."""
    return "\n".join(line.strip() for line in s.splitlines())


st.markdown(
    _h("""
    <style>
      .block-container { padding-top: 1.6rem; max-width: 1280px; }
      header[data-testid="stHeader"] { background: transparent; }
      .pf-header { display:flex; align-items:center; gap:14px; padding-bottom:14px;
                   border-bottom:1px solid #e6e9ec; margin-bottom:1.4rem; }
      .pf-logo { width:42px; height:42px; flex:0 0 42px; }
      .pf-name { font-size:1.5rem; font-weight:750; line-height:1.1; color:#0f1b24; }
      .pf-tag  { color:#5b6b78; font-size:.92rem; }
      .pf-pill { margin-left:auto; background:#e7f3f3; color:#0b6e6e; font-weight:650;
                 font-size:.72rem; padding:5px 12px; border-radius:999px;
                 border:1px solid #bfe0e0; letter-spacing:.04em; }
      div[data-testid="stMetric"] { background:#f7f9fa; border:1px solid #e6e9ec;
                 border-radius:12px; padding:16px 18px; }
      div[data-testid="stMetricValue"] { font-size:1.7rem; }
      .pf-section { font-size:1.05rem; font-weight:700; color:#0f1b24;
                 margin:.2rem 0 .6rem; }
      .pf-badge { display:inline-block; padding:2px 11px; border-radius:999px;
                 font-size:.76rem; font-weight:650; color:#fff; }
      .pf-reason { background:#fbf7ff; border-left:3px solid #8250df;
                 padding:9px 13px; border-radius:7px; margin:7px 0; font-size:.9rem;
                 color:#2b2438; }
      .pf-evi { color:#5b6b78; font-size:.82rem; margin-top:4px; }
    </style>
    """),
    unsafe_allow_html=True,
)

LOGO_SVG = """
<svg class='pf-logo' viewBox='0 0 24 24' fill='none' xmlns='http://www.w3.org/2000/svg'>
  <path d='M3 11.5 12 4l9 7.5' stroke='#0b6e6e' stroke-width='1.8'
        stroke-linecap='round' stroke-linejoin='round'/>
  <path d='M5 10.5V20h14v-9.5' stroke='#0b6e6e' stroke-width='1.8'
        stroke-linejoin='round'/>
  <path d='M10 20v-5h4v5' stroke='#0b6e6e' stroke-width='1.8' stroke-linejoin='round'/>
  <circle cx='18.5' cy='6' r='3' fill='#cf222e'/>
</svg>
"""


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Scoring listings...")
def load_scored(enable_clip: bool):
    listings = build_listings()
    scored = run(listings, enable_clip=enable_clip)
    return scored, summarise(scored)


@st.cache_data(show_spinner=False)
def thumb_uri(path: str, size: int = 72) -> str:
    """Small base64 JPEG thumbnail so it renders inside the data table."""
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((size, size))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=70)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except OSError:
        return ""


def badge(b: str) -> str:
    return f"<span class='pf-badge' style='background:{BAND_COLOR[b]}'>{b}</span>"


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.markdown(
    _h(f"""
    <div class='pf-header'>
      {LOGO_SVG}
      <div>
        <div class='pf-name'>Listing Trust Score</div>
        <div class='pf-tag'>Flags fake, duplicate and bait listings before a buyer
        ever sees them &middot; built for Property Finder</div>
      </div>
      <span class='pf-pill'>PROTOTYPE</span>
    </div>
    """),
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Controls")
    enable_clip = st.toggle("Run CLIP photo/text check", value=False,
                            help="Needs torch+transformers. Meaningful on real photos.")
    bands_shown = st.multiselect("Trust bands", ["Low", "Medium", "High"],
                                 default=["Low", "Medium"])
    st.markdown("---")
    st.subheader("Signals")
    st.markdown(
        "- **Duplicate photo** &rarr; perceptual hashing\n"
        "- **Bait pricing** &rarr; robust median test\n"
        "- **Photo vs description** &rarr; CLIP similarity"
    )
    st.markdown("---")
    st.caption("Listings are synthetic; photos are real. Swap in real exports via "
               "pipeline.run() unchanged.")

scored, stats = load_scored(enable_clip)
by_id = {s["id"]: s for s in scored}

# --------------------------------------------------------------------------- #
# KPI row
# --------------------------------------------------------------------------- #
k1, k2, k3, k4 = st.columns(4)
k1.metric("Listings scanned", stats["total"])
k2.metric("Flagged suspicious", stats["flagged"], f"{stats['flagged_pct']}% of total")
k3.metric("Low-trust (likely scam)", stats["low_trust"])
k4.metric("Clean", stats["total"] - stats["flagged"])

st.write("")

# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
ch1, ch2 = st.columns(2)

with ch1:
    st.markdown("<div class='pf-section'>Trust-band distribution</div>",
                unsafe_allow_html=True)
    band_df = pd.DataFrame(
        {"Band": b, "Listings": sum(1 for s in scored if s["trust_band"] == b)}
        for b in ["Low", "Medium", "High"]
    )
    chart = (
        alt.Chart(band_df)
        .mark_bar(cornerRadiusEnd=4, height=26)
        .encode(
            x=alt.X("Listings:Q", title=None),
            y=alt.Y("Band:N", sort=["Low", "Medium", "High"], title=None),
            color=alt.Color("Band:N",
                            scale=alt.Scale(domain=list(BAND_COLOR),
                                            range=list(BAND_COLOR.values())),
                            legend=None),
            tooltip=["Band", "Listings"],
        )
        .properties(height=150)
    )
    st.altair_chart(chart, width="stretch")

with ch2:
    st.markdown("<div class='pf-section'>What got flagged</div>",
                unsafe_allow_html=True)
    counts: dict[str, int] = {}
    for s in scored:
        for f in s["flags"]:
            label = FLAG_LABEL.get(f, f)
            counts[label] = counts.get(label, 0) + 1
    if counts:
        flag_df = pd.DataFrame({"Issue": list(counts), "Listings": list(counts.values())})
        fchart = (
            alt.Chart(flag_df)
            .mark_bar(cornerRadiusEnd=4, height=26)
            .encode(
                x=alt.X("Listings:Q", title=None),
                y=alt.Y("Issue:N", sort="-x", title=None),
                color=alt.Color("Issue:N",
                                scale=alt.Scale(domain=list(FLAG_COLOR),
                                                range=list(FLAG_COLOR.values())),
                                legend=None),
                tooltip=["Issue", "Listings"],
            )
            .properties(height=150)
        )
        st.altair_chart(fchart, width="stretch")
    else:
        st.info("No issues flagged.")

st.divider()

# --------------------------------------------------------------------------- #
# Listings table
# --------------------------------------------------------------------------- #
shown = [s for s in scored if s["trust_band"] in bands_shown]
st.markdown(f"<div class='pf-section'>Listings &mdash; {len(shown)} shown</div>",
            unsafe_allow_html=True)

table_df = pd.DataFrame(
    [
        {
            "Photo": thumb_uri(s["image_paths"][0]) if s.get("image_paths") else "",
            "ID": s["id"],
            "Trust": s["trust_score"],
            "Band": s["trust_band"],
            "Location": s["location"],
            "Beds": s["bedrooms"],
            "Price (AED)": s["price_aed"],
            "Agent": s["agent_name"],
            "Top reason": s["reasons"][0] if s["reasons"] else "-",
        }
        for s in shown
    ]
)
st.dataframe(
    table_df,
    width="stretch",
    hide_index=True,
    height=430,
    column_config={
        "Photo": st.column_config.ImageColumn("Photo", width="small"),
        "Trust": st.column_config.ProgressColumn("Trust", min_value=0, max_value=100,
                                                 format="%d"),
        "Price (AED)": st.column_config.NumberColumn(format="%d"),
    },
)

st.divider()

# --------------------------------------------------------------------------- #
# Investigate panel  (the side-by-side duplicate "smoking gun")
# --------------------------------------------------------------------------- #
st.markdown("<div class='pf-section'>Investigate a listing</div>",
            unsafe_allow_html=True)

ids = [s["id"] for s in shown]
if not ids:
    st.info("No listings match the current filter.")
else:
    chosen = st.selectbox("Pick a listing", ids,
                          format_func=lambda i: f"{i}  —  {by_id[i]['trust_band']} "
                                                f"({by_id[i]['trust_score']}/100)")
    rec = by_id[chosen]

    meta, evidence = st.columns([1, 1.4])
    with meta:
        st.markdown(f"**{rec['title']}**")
        st.markdown(f"{badge(rec['trust_band'])} &nbsp; "
                    f"<b>Trust {rec['trust_score']}/100</b>", unsafe_allow_html=True)
        st.write(f"{rec['bedrooms']}BR · {rec['location']} · "
                 f"AED {rec['price_aed']:,} / yr")
        st.write(f"Agent: {rec['agent_name']} ({rec['agent_id']})")
        if rec["reasons"]:
            st.markdown("**Why flagged**")
            for r in rec["reasons"]:
                st.markdown(f"<div class='pf-reason'>{r}</div>", unsafe_allow_html=True)
        else:
            st.success("No problems detected for this listing.")

    with evidence:
        matches = [m for m in rec.get("matched_with", []) if m in by_id]
        if matches:
            st.caption("Same photo across different agents — the duplicate evidence:")
            cols = st.columns(1 + min(len(matches), 2))
            if rec["image_paths"]:
                cols[0].image(rec["image_paths"][0], width="stretch")
                cols[0].markdown(f"<div class='pf-evi'><b>{rec['id']}</b><br>"
                                 f"{rec['agent_name']}</div>", unsafe_allow_html=True)
            for col, mid in zip(cols[1:], matches[:2]):
                mrec = by_id[mid]
                if mrec.get("image_paths"):
                    col.image(mrec["image_paths"][0], width="stretch")
                col.markdown(f"<div class='pf-evi'><b>{mid}</b><br>"
                             f"{mrec['agent_name']}</div>", unsafe_allow_html=True)
        elif rec.get("image_paths"):
            st.image(rec["image_paths"][0], width=360)
