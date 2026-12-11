"""Cyclical-earnings check — the "P/E trap" guard for the Fundamental pillar.

For a cyclical business (memory chips, steel, oil, shipping...) a low P/E at peak
margins is a warning, not a bargain: the earnings in the denominator are
"summer" earnings. FundamentalAnalyzer scores fwd P/E / PEG / growth at face
value, so at a cycle peak it hands out a near-perfect score. This module measures
where current margins sit versus the company's own multi-year average and
returns a damping factor the ReasoningEngine applies to the Fundamental score.

    assess(ticker) -> CycleRead | None

Deterministic ("math decides"). Uses only reported statements via yfinance.
Never fabricates history: the averaging window is whatever annual data exists
(yfinance usually gives 4 years) and is disclosed in .window_years / .note.
Returns None when the data is too thin to judge — the caller then leaves the
Fundamental score untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

# Industry keywords (yfinance `industry`) -> cyclical tier.
# "high": price-taker commodity businesses; "moderate": cyclical but with some
# pricing power. Strength = max share of a positive (or negative) Fundamental
# score that can be damped at an extreme margin reading.
_HIGH = ("steel", "aluminum", "copper", "other industrial metals", "gold", "silver",
         "oil & gas e&p", "oil & gas integrated", "oil & gas drilling",
         "oil & gas equipment", "oil & gas refining", "coking coal", "thermal coal",
         "chemicals", "specialty chemicals", "agricultural inputs", "marine shipping",
         "paper", "lumber", "building materials")
_MODERATE = ("semiconductors", "semiconductor equipment", "auto manufacturers",
             "auto parts", "airlines", "residential construction", "trucking",
             "farm & heavy construction machinery", "travel services", "resorts",
             "lodging", "footwear & accessories", "apparel", "luxury goods")
# Memory makers report under "Semiconductors" but behave like commodities.
_MEMORY_TICKERS = {"SKHY", "000660.KS", "005930.KS", "MU", "SNDK", "WDC", "STX",
                   "285A.T", "2408.TW"}
_MEMORY_NAMES = ("hynix", "micron", "kioxia", "sandisk", "western digital",
                 "nanya", "seagate")
_STRENGTH = {"high": 0.8, "moderate": 0.4}


@dataclass
class CycleRead:
    ticker: str
    tier: str                      # "high" / "moderate"
    tier_reason: str
    current_margin: float          # trailing-4-quarter operating margin (or latest FY)
    avg_margin: float              # mean annual operating margin over the window
    margin_ratio: Optional[float]  # current / avg (None when avg <= ~0)
    window_years: int
    annual_margins: dict = field(default_factory=dict)   # {year: margin}
    phase: str = ""                # "Peak-margin" / "Trough-margin" / "Mid-cycle"
    damping: float = 0.0           # 0..strength; share of Fundamental score removed
    normalized_pe: Optional[float] = None
    note: str = ""


def classify(ticker: str, info: dict) -> Optional[tuple]:
    t = (ticker or "").upper()
    name = str(info.get("longName") or info.get("shortName") or "").lower()
    industry = str(info.get("industry") or "").lower()
    if t in _MEMORY_TICKERS or any(n in name for n in _MEMORY_NAMES):
        return "high", "memory chips (commodity pricing)"
    for kw in _HIGH:
        if kw in industry:
            return "high", f"industry: {info.get('industry')}"
    for kw in _MODERATE:
        if kw in industry:
            return "moderate", f"industry: {info.get('industry')}"
    return None


def _op_margins(inc) -> dict:
    out = {}
    try:
        rev = inc.loc["Total Revenue"]
        oi = inc.loc["Operating Income"]
    except Exception:
        return out
    for col in inc.columns:
        r, o = rev.get(col), oi.get(col)
        try:
            if r and o is not None and float(r) > 0 and o == o:
                out[str(getattr(col, "year", col))] = float(o) / float(r)
        except Exception:
            continue
    return out


def _ttm_margin(qinc) -> Optional[float]:
    try:
        rev = qinc.loc["Total Revenue"].dropna().iloc[:4]
        oi = qinc.loc["Operating Income"].dropna().iloc[:4]
        if len(rev) == 4 and len(oi) == 4 and rev.sum() > 0:
            return float(oi.sum() / rev.sum())
    except Exception:
        pass
    return None


def evaluate(ticker: str, info: dict, inc, qinc) -> Optional[CycleRead]:
    """Pure function over already-fetched data (unit-testable, no network)."""
    cls = classify(ticker, info or {})
    if cls is None:
        return None
    tier, why = cls
    annual = _op_margins(inc)
    if len(annual) < 3:
        return None                     # too thin to call a cycle position
    avg = sum(annual.values()) / len(annual)
    cur = _ttm_margin(qinc)
    cur_src = "trailing 4 quarters"
    if cur is None:
        latest = max(annual)
        cur, cur_src = annual[latest], f"FY{latest}"

    strength = _STRENGTH[tier]
    ratio = cur / avg if avg > 0.03 else None
    if ratio is None:
        # Average near/below zero (a bust inside the window): judge by distance
        # from the average in margin points instead of a ratio.
        gap = cur - avg
        peak_p = min(1.0, max(0.0, (gap - 0.10) / 0.30))
        trough_p = 0.0
    else:
        peak_p = min(1.0, max(0.0, (ratio - 1.25) / 1.75))     # 1.25x -> 0, 3x -> 1
        trough_p = min(1.0, max(0.0, (0.75 - ratio) / 0.60))   # 0.75x -> 0, 0.15x -> 1
    if ratio is not None and cur < 0 < avg:
        trough_p = 1.0

    if peak_p > 0:
        phase, damping = "Peak-margin", round(peak_p * strength, 3)
    elif trough_p > 0:
        phase, damping = "Trough-margin", round(trough_p * strength, 3)
    else:
        phase, damping = "Mid-cycle", 0.0

    npe = None
    pe = info.get("trailingPE")
    if pe and cur > 0 and avg > 0:
        npe = round(float(pe) * cur / avg, 1)

    yrs = sorted(annual)
    note = (f"Op margin {cur:.0%} ({cur_src}) vs {avg:.0%} average over "
            f"{len(annual)} fiscal years ({yrs[0]}–{yrs[-1]})"
            + (f" = {ratio:.1f}× normal" if ratio is not None else "")
            + f". Tier: {tier} ({why}).")
    if phase == "Peak-margin":
        note += (" Earnings look like peak-cycle earnings, so a low P/E flatters; "
                 f"{damping:.0%} of a positive Fundamental score is withheld.")
    elif phase == "Trough-margin":
        note += (" Margins look depressed; a high P/E may overstate the risk "
                 f"(assumes the dip is cyclical, not structural); {damping:.0%} "
                 "of a negative Fundamental score is withheld.")
    if len(annual) < 6:
        note += f" Window is only {len(annual)} years — a full cycle is usually 6–10."

    return CycleRead(ticker=ticker, tier=tier, tier_reason=why, current_margin=cur,
                     avg_margin=avg, margin_ratio=None if ratio is None else round(ratio, 2),
                     window_years=len(annual),
                     annual_margins={k: round(v, 3) for k, v in sorted(annual.items())},
                     phase=phase, damping=damping, normalized_pe=npe, note=note)


def adjust_score(score: float, read: Optional[CycleRead]) -> float:
    """Damp the Fundamental score toward 0 in the direction the cycle distorts it."""
    if read is None or not read.damping:
        return score
    if read.phase == "Peak-margin" and score > 0:
        return round(score * (1 - read.damping), 3)
    if read.phase == "Trough-margin" and score < 0:
        return round(score * (1 - read.damping), 3)
    return score


@lru_cache(maxsize=128)
def assess(ticker: str) -> Optional[CycleRead]:
    """Network wrapper. Any failure -> None (caller leaves the score untouched)."""
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        return evaluate(ticker, t.info or {}, t.income_stmt, t.quarterly_income_stmt)
    except Exception:
        return None
