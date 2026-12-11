"""Sector rotation analysis — ranks GICS sector ETFs by cycle alignment + momentum.

Rebuilt 2026-09-14 to the interface app.py calls:
    SectorAnalyzer().analyze(cycle_phase: str, rates_rising: bool) -> SectorResult
    SectorAnalyzer().score_stock_sector(sector_result, stock_sector) -> SectorResult
    SECTOR_ETFS: dict {sector_name: etf_symbol}
app.py reads: .sectors (list of ranked dicts) .summary .current_sector .cycle_alignment

Deterministic: 3-month ETF momentum blended with a cycle-phase preference table.
Best-effort per ETF; the object always constructs.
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
    sectors: list = field(default_factory=list)   # [{sector, etf, momentum_3m, cycle_fit, score}]
    summary: str = ""
    current_sector: Optional[str] = None
    cycle_alignment: Optional[str] = None
    cycle_phase: str = ""
    rates_rising: bool = False


class SectorAnalyzer:
    def analyze(self, cycle_phase: str = "Mid-cycle", rates_rising: bool = False) -> SectorResult:
        import yfinance as yf

        favored = _CYCLE_FAVOR.get(cycle_phase, set())
        rows = []
        try:
            data = yf.download(" ".join(SECTOR_ETFS.values()), period="4mo",
                               progress=False, group_by="ticker")
        except Exception:
            data = None

        for name, etf in SECTOR_ETFS.items():
            mom = None
            try:
                if data is not None:
                    s = data[etf]["Close"].dropna()
                    if len(s) > 60:
                        mom = float(s.iloc[-1] / s.iloc[-63] - 1)
            except Exception:
                mom = None
            if mom is None:
                try:
                    s = yf.Ticker(etf).history(period="4mo")["Close"].dropna()
                    if len(s) > 60:
                        mom = float(s.iloc[-1] / s.iloc[-63] - 1)
                except Exception:
                    mom = None
            cycle_fit = 1.0 if name in favored else 0.0
            if rates_rising and name in ("Utilities", "Real Estate"):
                cycle_fit -= 0.5   # rate-sensitive laggards when rates rise
            score = (mom or 0) * 2 + cycle_fit * 0.15
            rows.append({"sector": name, "etf": etf,
                         "momentum_3m": round(mom, 4) if mom is not None else None,
                         "cycle_fit": cycle_fit, "score": round(score, 4)})

        rows.sort(key=lambda r: r["score"], reverse=True)
        top = ", ".join(r["sector"] for r in rows[:3])
        summary = (f"Cycle **{cycle_phase}**{' · rates rising' if rates_rising else ''}. "
                   f"Leadership: {top}.")
        return SectorResult(sectors=rows, summary=summary,
                            cycle_phase=cycle_phase, rates_rising=rates_rising)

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
