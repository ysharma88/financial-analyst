"""Sector rotation analysis — ranks GICS sector ETFs by cycle alignment + momentum.

Rebuilt 2026-09-14 to the interface app.py calls:
    SectorAnalyzer().analyze(cycle_phase: str, rates_rising: bool) -> SectorResult
    SectorAnalyzer().score_stock_sector(sector_result, stock_sector) -> SectorResult
    SECTOR_ETFS: dict {sector_name: etf_symbol}
app.py reads: .sectors (list of ranked dicts) .summary .current_sector .cycle_alignment

Deterministic. Momentum blends 1w, 1m, 3m and 6m ETF returns with July's weights.
A cycle-phase preference table and a rate-sensitivity table (July's) adjust the
cycle fit when rates are rising. Relative strength vs the S&P 500 (3m) is reported
per row for information. Best-effort per ETF; the object always constructs.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Optional


SECTOR_ETFS = {
    "Technology": "XLK",
    "Financials": "XLF",
    "Health Care": "XLV",
    "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP",
    "Energy": "XLE",
    "Industrials": "XLI",
    "Materials": "XLB",
    "Utilities": "XLU",
    "Real Estate": "XLRE",
    "Communication Services": "XLC",
}

# which sectors historically lead by cycle phase
_CYCLE_FAVOR = {
    "Early-cycle": {"Financials", "Consumer Discretionary", "Industrials", "Materials"},
    "Mid-cycle": {"Technology", "Communication Services", "Industrials"},
    "Mid-cycle (tightening)": {"Technology", "Energy", "Financials"},
    "Late-cycle": {"Energy", "Materials", "Health Care", "Consumer Staples"},
    "Contraction/Stress": {"Consumer Staples", "Utilities", "Health Care"},
}

# July's rate sensitivity, applied only when rates are rising. Negative sectors lose
# cycle fit (the local rule, now for all five); Financials gain. The additive steps
# are July's multipliers rescaled to this module's 0/1 cycle-fit scale.
_RATE_SENSITIVE = {
    "Financials": ("positive", 0.25),
    "Real Estate": ("negative", -0.5),
    "Utilities": ("negative", -0.5),
    "Technology": ("negative", -0.5),
    "Consumer Discretionary": ("negative", -0.5),
}

# (label, trading days back, weight) — July's horizons and weights.
_HORIZONS = (("1w", 5, 0.15), ("1m", 21, 0.25), ("3m", 63, 0.35), ("6m", 126, 0.25))
_PERIOD = "9mo"      # enough history for the 6-month horizon (126 trading days)
_SP500 = "^GSPC"
_MOMENTUM_SCALE = 0.2  # momentum_score (-1..+1) * 0.2 keeps the old 3m-return scale

# yfinance sector labels -> canonical GICS names used above. Without this,
# "Consumer Cyclical" / "Financial Services" / "Healthcare" / "Consumer Defensive" /
# "Basic Materials" never matched and those stocks got no (or a stale) sector read.
_YF_SECTOR_ALIASES = {
    "consumer cyclical": "Consumer Discretionary",
    "consumer defensive": "Consumer Staples",
    "financial services": "Financials",
    "healthcare": "Health Care",
    "basic materials": "Materials",
}


@dataclass
class SectorResult:
    sectors: list = field(default_factory=list)   # [{sector, etf, momentum_3m, momentum_score, ...}]
    summary: str = ""
    current_sector: Optional[str] = None
    cycle_alignment: Optional[str] = None
    cycle_phase: str = ""
    rates_rising: bool = False
    rotation_recommendation: str = ""             # favour / underweight narrative
    sp500_3m: Optional[float] = None              # S&P 500 3-month return, fraction


def _horizon_returns(close) -> dict:
    """Trailing returns over July's horizons; None where history is too short."""
    cur = float(close.iloc[-1])
    out = {}
    for label, days, _ in _HORIZONS:
        if len(close) > days:
            past = float(close.iloc[-days - 1])
            out[label] = (cur - past) / past if past else None
        else:
            out[label] = None
    return out


def _momentum_score(perf: dict):
    """Weighted read in -1..+1 across the horizons that have data.
    +1 means above +10% on every horizon; -1 means below -10% on every horizon."""
    num = wsum = 0.0
    for label, _, w in _HORIZONS:
        v = perf.get(label)
        if v is None:
            continue
        if v > 0.10:
            s = 1.0
        elif v > 0.03:
            s = 0.5
        elif v > -0.03:
            s = 0.0
        elif v > -0.10:
            s = -0.5
        else:
            s = -1.0
        num += s * w
        wsum += w
    return num / wsum if wsum else None


class SectorAnalyzer:
    def analyze(self, cycle_phase: str = "Mid-cycle", rates_rising: bool = False) -> SectorResult:
        import yfinance as yf

        favored = _CYCLE_FAVOR.get(cycle_phase, set())
        try:
            batch = yf.download(" ".join([*SECTOR_ETFS.values(), _SP500]), period=_PERIOD,
                                progress=False, group_by="ticker")
        except Exception:
            batch = None

        def close_of(symbol):
            s = None
            try:
                if batch is not None:
                    s = batch[symbol]["Close"].dropna()
            except Exception:
                s = None
            if s is None or len(s) <= 63:
                try:
                    alt = yf.Ticker(symbol).history(period=_PERIOD)["Close"].dropna()
                    if s is None or len(alt) > len(s):
                        s = alt
                except Exception:
                    pass
            return s if s is not None and len(s) > 0 else None

        sp = close_of(_SP500)
        sp_perf = _horizon_returns(sp) if sp is not None else {}
        sp_3m = sp_perf.get("3m")

        rows = []
        for name, etf in SECTOR_ETFS.items():
            s = close_of(etf)
            perf = _horizon_returns(s) if s is not None else {}
            mom3 = perf.get("3m")
            mom_score = _momentum_score(perf)
            rel3 = round((mom3 - sp_3m) * 100, 2) if (mom3 is not None and sp_3m is not None) else None

            cycle_fit = 1.0 if name in favored else 0.0
            rate_sens, rate_adj = _RATE_SENSITIVE.get(name, ("neutral", 0.0))
            if rates_rising:
                cycle_fit += rate_adj
            score = (mom_score or 0) * _MOMENTUM_SCALE + cycle_fit * 0.15
            rows.append({"sector": name, "etf": etf,
                         "momentum_3m": round(mom3, 4) if mom3 is not None else None,
                         "momentum_score": round(mom_score, 3) if mom_score is not None else None,
                         "relative_strength_3m": rel3,
                         "rate_sensitivity": rate_sens,
                         "cycle_fit": cycle_fit, "score": round(score, 4)})

        rows.sort(key=lambda r: r["score"], reverse=True)
        top = ", ".join(r["sector"] for r in rows[:3])
        summary = (f"Cycle **{cycle_phase}**{' · rates rising' if rates_rising else ''}. "
                   f"Leadership: {top}.")
        rotation = ""
        if rows:
            rotation = (
                f"**Favor:** {', '.join(r['sector'] for r in rows[:3])} — "
                f"ranked highest on cycle fit and momentum in the {cycle_phase} cycle.\n\n"
                f"**Underweight:** {', '.join(r['sector'] for r in rows[-3:])} — "
                f"misaligned with the current cycle or showing weakness.")
        return SectorResult(sectors=rows, summary=summary,
                            cycle_phase=cycle_phase, rates_rising=rates_rising,
                            rotation_recommendation=rotation, sp500_3m=sp_3m)

    def score_stock_sector(self, sector_result: SectorResult, stock_sector: str) -> SectorResult:
        """Return a COPY of the result annotated with where THIS stock's sector ranks.

        The shared rotation result is never mutated: batch callers reuse one
        sector_result across tickers, and in-place annotation leaked the previous
        ticker's sector into any stock whose label didn't match.
        """
        if not sector_result or not sector_result.sectors:
            return sector_result
        out = dataclasses.replace(sector_result, current_sector=None, cycle_alignment=None)
        # map yfinance labels to canonical names, then fuzzy-match
        match = None
        ss = (stock_sector or "").strip().lower()
        ss = _YF_SECTOR_ALIASES.get(ss, ss).lower()
        if ss:
            for row in sector_result.sectors:
                if row["sector"].lower() in ss or ss in row["sector"].lower():
                    match = row
                    break
        if match is None and "tech" in ss:
            match = next((r for r in sector_result.sectors if r["sector"] == "Technology"), None)
        if match:
            rank = sector_result.sectors.index(match) + 1
            n = len(sector_result.sectors)
            out.current_sector = match["sector"]
            out.cycle_alignment = (
                f"#{rank}/{n} in rotation ranking "
                f"({'favored' if match['cycle_fit'] > 0 else 'neutral/laggard'} this cycle)")
        return out
