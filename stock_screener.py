"""Sector stock screener — ranks a sector's large caps by a quick quality score.

Rebuilt 2026-09-14 to the interface app.py calls:
    StockScreener().screen_sector(sector, max_stocks, min_market_cap, max_pe,
        max_debt_equity, min_roe, min_revenue_growth) -> ScreenResult
app.py reads: result.titans -> list of ScreenRow with
    .ticker .name .composite_score (0-100) .pe_trailing .roe .analyst_rating

Uses a compact per-sector candidate universe (liquid large caps) and scores each
on valuation/quality/growth. Best-effort per name; filters applied when provided.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# yfinance Sector() keys, mapped from the info["sector"] display name.
# Used by peer_comps._fetch_peers to pull yf.Sector(key).top_companies.
SECTOR_KEYS = {
    "Technology": "technology",
    "Communication Services": "communication-services",
    "Consumer Discretionary": "consumer-cyclical",
    "Consumer Cyclical": "consumer-cyclical",
    "Consumer Staples": "consumer-defensive",
    "Consumer Defensive": "consumer-defensive",
    "Financials": "financial-services",
    "Financial Services": "financial-services",
    "Health Care": "healthcare",
    "Healthcare": "healthcare",
    "Energy": "energy",
    "Industrials": "industrials",
    "Materials": "basic-materials",
    "Basic Materials": "basic-materials",
    "Utilities": "utilities",
    "Real Estate": "real-estate",
}

# compact liquid large-cap universe per sector (screening candidates)
_SECTOR_UNIVERSE = {
    "Technology": ["AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "AMD", "ADBE", "CSCO", "QCOM", "TXN", "INTC", "MU", "PANW", "SNPS"],
    "Communication Services": ["GOOGL", "META", "NFLX", "DIS", "TMUS", "VZ", "T", "CMCSA"],
    "Consumer Discretionary": ["AMZN", "TSLA", "HD", "MCD", "NKE", "LOW", "SBUX", "BKNG", "TJX"],
    "Consumer Staples": ["PG", "KO", "PEP", "COST", "WMT", "MDLZ", "CL"],
    "Financials": ["JPM", "BAC", "WFC", "GS", "MS", "SCHW", "BLK", "AXP", "IBKR"],
    "Health Care": ["UNH", "JNJ", "LLY", "MRK", "ABBV", "PFE", "TMO", "ABT"],
    "Energy": ["XOM", "CVX", "COP", "SLB", "EOG", "MPC", "PSX"],
    "Industrials": ["CAT", "GE", "HON", "UNP", "BA", "RTX", "DE", "LMT"],
    "Materials": ["LIN", "SHW", "FCX", "APD", "NUE", "DOW"],
    "Utilities": ["NEE", "DUK", "SO", "D", "AEP"],
    "Real Estate": ["PLD", "AMT", "EQIX", "SPG", "O"],
}


@dataclass
class ScreenRow:
    ticker: str
    name: str = ""
    composite_score: float = 0.0
    price: Optional[float] = None
    pe_trailing: Optional[float] = None
    roe: Optional[float] = None
    revenue_growth: Optional[float] = None
    debt_to_equity: Optional[float] = None
    market_cap: Optional[float] = None
    analyst_rating: str = "—"


@dataclass
class ScreenResult:
    sector: str = ""
    titans: list = field(default_factory=list)


class StockScreener:
    def screen_sector(self, sector: str, max_stocks: int = 25,
                      min_market_cap: float = 0, max_pe=None,
                      max_debt_equity=None, min_roe=None,
                      min_revenue_growth=None) -> ScreenResult:
        import yfinance as yf

        universe = self._match_universe(sector)
        rows = []
        for tk in universe[:max_stocks]:
            try:
                info = yf.Ticker(tk).info or {}
            except Exception:
                continue
            mc = info.get("marketCap") or 0
            pe = info.get("trailingPE")
            roe = info.get("returnOnEquity")
            rg = info.get("revenueGrowth")
            de = info.get("debtToEquity")

            # filters (only applied when provided)
            if min_market_cap and mc < min_market_cap:
                continue
            if max_pe and pe and pe > max_pe:
                continue
            if max_debt_equity and de and de > max_debt_equity:
                continue
            if min_roe and roe is not None and roe < min_roe:
                continue
            if min_revenue_growth and rg is not None and rg < min_revenue_growth:
                continue

            rows.append(ScreenRow(
                ticker=tk, name=info.get("shortName", tk),
                composite_score=self._score(pe, roe, rg, de),
                price=info.get("currentPrice") or info.get("regularMarketPrice"),
                pe_trailing=pe, roe=roe, revenue_growth=rg,
                debt_to_equity=de, market_cap=mc,
                analyst_rating=info.get("recommendationKey", "—"),
            ))

        rows.sort(key=lambda r: r.composite_score, reverse=True)
        return ScreenResult(sector=sector, titans=rows)

    def _match_universe(self, sector: str) -> list:
        s = (sector or "").lower()
        for name, uni in _SECTOR_UNIVERSE.items():
            if name.lower() in s or s in name.lower():
                return uni
        if "tech" in s:
            return _SECTOR_UNIVERSE["Technology"]
        # default: a broad blue-chip blend
        return ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "UNH", "XOM", "PG"]

    @staticmethod
    def _score(pe, roe, rg, de) -> float:
        """0-100 quick quality score (valuation + profitability + growth - leverage)."""
        score = 50.0
        if pe and pe > 0:
            score += max(-20, min(20, (25 - pe)))          # cheaper = better
        if roe is not None:
            score += max(-10, min(20, roe * 60))
        if rg is not None:
            score += max(-10, min(15, rg * 50))
        if de is not None:
            de_ratio = de / 100 if de > 5 else de
            score -= max(0, min(15, (de_ratio - 1) * 8))    # penalize high leverage
        return round(max(0, min(100, score)), 1)
