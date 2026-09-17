"""Single source of truth for sector classification corrections.

yfinance / GICS assigns every ticker exactly one sector + industry string.
For conglomerates and mis-filed ADRs that single label is either wrong
(BABA filed as US Consumer Cyclical) or lossy (AMZN filed as Consumer
Cyclical, which hides that AWS is the profit engine). Both cases corrupt
anything that keys off the label: peer-comp selection, sector-relative
percentile ranks, and sector-adjusted fundamental scoring.

This module holds two hand-curated corrections, keyed by ticker:

  PEER_OVERRIDES  — the real economic peer set to comp against, replacing
                    the "top companies in the GICS sector" fetch.
  SECTOR_BLEND    — the revenue-segment mix, so the UI can show an honest
                    "primary · secondary" label instead of a lone tag, and
                    downstream logic can pick the *dominant economic* sector
                    rather than the filed one.

Weights are approximate revenue mixes (they need only be directionally right
to fix the classification, not precise). Keep both maps here so peer_comps
and data_fetcher share one definition without a circular import.
"""
from __future__ import annotations

from typing import Optional

# --- Peer sets --------------------------------------------------------------
# Replaces the sector-top-companies fetch for names whose GICS sector produces
# irrelevant comps. Values are ticker lists to comp the subject against.
PEER_OVERRIDES: dict[str, list[str]] = {
    # Chinese ADRs mis-filed as US Consumer Cyclical / Communication.
    "BABA":  ["JD", "PDD", "SE", "TCEHY", "BIDU", "NTES", "TME"],
    "JD":    ["BABA", "PDD", "SE", "TCEHY", "BIDU", "NTES"],
    "PDD":   ["BABA", "JD", "SE", "TCEHY", "BIDU"],
    "BIDU":  ["BABA", "JD", "PDD", "TCEHY", "NTES"],
    "NTES":  ["BABA", "BIDU", "TCEHY", "TME", "SE"],
    "TME":   ["NTES", "BIDU", "TCEHY", "SE", "BABA"],

    # Mega-cap conglomerates — comp against the platform/cloud cohort, NOT the
    # single GICS bucket (telecom for GOOGL/META, retail for AMZN).
    "GOOGL": ["META", "MSFT", "AMZN", "AAPL"],
    "GOOG":  ["META", "MSFT", "AMZN", "AAPL"],
    "META":  ["GOOGL", "SNAP", "PINS", "AMZN"],
    "AMZN":  ["MSFT", "GOOGL", "WMT", "COST"],   # cloud + retail blend
    "MSFT":  ["GOOGL", "AMZN", "ORCL", "CRM"],
    "AAPL":  ["MSFT", "GOOGL", "SONY", "005930.KS"],  # Samsung Electronics
    "TSLA":  ["BYDDY", "GM", "F", "RIVN", "NVDA"],     # auto + growth-multiple cohort
    "UBER":  ["LYFT", "DASH", "ABNB"],
    "NFLX":  ["DIS", "WBD", "PARA", "GOOGL"],
    "NVDA":  ["AMD", "AVGO", "TSM", "INTC"],
    "AMD":   ["NVDA", "INTC", "AVGO", "TSM"],
}


# --- Dominant economic sector ----------------------------------------------
# Canonical GICS sector string (must match stock_screener.SECTOR_KEYS vocabulary)
# to use for sector-relative scoring/percentiles when the filed GICS sector is
# economically misleading. Only override where the *dominant profit engine*
# differs from the filed bucket — e.g. AMZN files as Consumer Cyclical but its
# economics are cloud-led. Names whose filed sector is defensible (GOOGL as
# Communication Services — ads IS communication) are NOT listed here; their fix
# is the peer set, not the sector label.
DOMINANT_SECTOR: dict[str, str] = {
    "AMZN": "Technology",   # AWS is the profit engine; retail label understates margin/multiple
    "TSLA": "Technology",   # trades on a tech/growth multiple, not an auto-OEM one
    "UBER": "Technology",   # platform economics, not consumer-cyclical
}


# --- Sector blends ----------------------------------------------------------
# Approximate revenue-segment mix. The first entry (highest weight) is the
# dominant economic sector; the GICS-filed sector may or may not match it.
# Used for honest display and to pick the economically-correct sector for
# peer/percentile logic. Weights sum to ~1.0 (directional, not audited).
SECTOR_BLEND: dict[str, list[tuple[str, float]]] = {
    "AMZN":  [("Technology (Cloud)", 0.60), ("Consumer Cyclical (Retail)", 0.25), ("Communication (Ads)", 0.15)],
    "GOOGL": [("Communication (Ads)", 0.75), ("Technology (Cloud)", 0.20), ("Other Bets", 0.05)],
    "GOOG":  [("Communication (Ads)", 0.75), ("Technology (Cloud)", 0.20), ("Other Bets", 0.05)],
    "AAPL":  [("Technology (Hardware)", 0.75), ("Communication (Services)", 0.25)],
    "MSFT":  [("Technology (Cloud+SW)", 0.65), ("Technology (Productivity)", 0.25), ("Gaming", 0.10)],
    "META":  [("Communication (Ads)", 0.98), ("Reality Labs", 0.02)],
    "TSLA":  [("Consumer Cyclical (Auto)", 0.80), ("Energy/Storage", 0.12), ("Technology (AI/FSD)", 0.08)],
    "UBER":  [("Technology (Platform)", 0.60), ("Consumer Cyclical (Delivery)", 0.40)],
    "NVDA":  [("Technology (Data Center)", 0.85), ("Technology (Gaming)", 0.15)],
}


def get_peer_override(ticker: str) -> Optional[list[str]]:
    """Return the curated peer ticker list for a symbol, or None."""
    return PEER_OVERRIDES.get(ticker.upper())


def get_sector_blend(ticker: str) -> Optional[list[tuple[str, float]]]:
    """Return the revenue-segment blend for a symbol, or None if single-sector."""
    return SECTOR_BLEND.get(ticker.upper())


def dominant_sector(ticker: str, filed_sector: str = "") -> str:
    """The economically-dominant sector for peer/percentile logic, as a canonical
    GICS string (matches stock_screener.SECTOR_KEYS).

    Only names in DOMINANT_SECTOR are re-bucketed; everyone else keeps the filed
    GICS sector. We deliberately do NOT derive this from the display blend —
    string-stripping "Technology (Cloud)" → "Technology" is right, but
    "Communication (Ads)" → "Communication" would MISS the GICS key
    "Communication Services" and silently break sector scoring.
    """
    override = DOMINANT_SECTOR.get(ticker.upper())
    if override:
        return override
    return filed_sector


def sector_label(ticker: str, filed_sector: str = "", filed_industry: str = "") -> str:
    """Human display label. Blended names show 'primary · secondary';
    single-sector names fall back to the filed 'sector · industry'."""
    blend = get_sector_blend(ticker)
    if blend:
        top = blend[0][0]
        parts = [f"{top} ({blend[0][1]*100:.0f}%)"]
        if len(blend) > 1:
            parts.append(f"{blend[1][0]} ({blend[1][1]*100:.0f}%)")
        return " · ".join(parts)
    if filed_sector and filed_industry:
        return f"{filed_sector} · {filed_industry}"
    return filed_sector or filed_industry or "—"
