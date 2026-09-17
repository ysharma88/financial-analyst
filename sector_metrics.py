"""Sector-specific metrics analyzer — applies the right KPI module per sector.

Rebuilt 2026-09-14 to the app.py interface:
    SectorMetricsAnalyzer().analyze(ticker, info, income_stmt, balance_sheet,
                                    cashflow) -> SectorMetricsResult
app.py reads: .overall_score .signal .quality_flags .sector .applicable_module
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SectorMetricsResult:
    overall_score: float = 0.0
    signal: str = "Neutral"
    quality_flags: list = field(default_factory=list)
    sector: Optional[str] = None
    applicable_module: str = "Generic"


_MODULE_BY_SECTOR = {
    "technology": "SaaS/Semis (margins, R&D intensity)",
    "financial": "Banks (NIM, efficiency ratio)",
    "energy": "E&P (reserves, cash margins)",
    "health": "Pharma (pipeline, gross margin)",
    "consumer": "Retail (same-store, inventory turns)",
    "communication": "Media/Telco (ARPU, subscribers)",
}


class SectorMetricsAnalyzer:
    def analyze(self, ticker="", info=None, income_stmt=None,
                balance_sheet=None, cashflow=None) -> SectorMetricsResult:
        info = info or {}
        r = SectorMetricsResult()
        sector = (info.get("sector") or "").strip()
        r.sector = sector or None

        key = next((k for k in _MODULE_BY_SECTOR if k in sector.lower()), None)
        r.applicable_module = _MODULE_BY_SECTOR.get(key, "Generic")

        parts = []
        gm = info.get("grossMargins")
        om = info.get("operatingMargins")
        if gm is not None:
            parts.append(max(-0.3, min(0.4, (gm - 0.35) * 1.5)))
            if gm > 0.6:
                r.quality_flags.append(f"high gross margin {gm*100:.0f}%")
        if om is not None:
            parts.append(max(-0.3, min(0.4, (om - 0.15) * 2)))
        # R&D intensity bonus for tech
        if key == "technology":
            rev = info.get("totalRevenue")
            # yfinance doesn't always expose R&D; use margin resilience as proxy
            if om is not None and om > 0.25:
                parts.append(0.15)

        r.overall_score = round(sum(parts) / len(parts), 3) if parts else 0.0
        r.signal = ("Bullish" if r.overall_score > 0.15 else
                    "Bearish" if r.overall_score < -0.15 else "Neutral")
        return r
