"""Capital-efficiency analyzer — ROIC vs WACC, reinvestment, cash conversion.

Rebuilt 2026-09-14 to the app.py interface:
    CapitalEfficiencyAnalyzer().analyze(info, income_stmt, balance_sheet, cashflow)
    -> CapitalEfficiencyResult
app.py reads: .overall_score .signal .quality_flags
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CapitalEfficiencyResult:
    overall_score: float = 0.0
    signal: str = "Neutral"
    quality_flags: list = field(default_factory=list)
    roic: Optional[float] = None
    roic_less_wacc: Optional[float] = None


class CapitalEfficiencyAnalyzer:
    def analyze(self, info=None, income_stmt=None, balance_sheet=None,
                cashflow=None) -> CapitalEfficiencyResult:
        info = info or {}
        r = CapitalEfficiencyResult()
        parts = []

        roic = info.get("returnOnCapital") or info.get("returnOnAssets")
        r.roic = roic
        beta = info.get("beta") or 1.1
        wacc = max(0.07, min(0.16, 0.045 + beta * 0.05))

        if roic is not None:
            r.roic_less_wacc = round(roic - wacc, 4)
            if r.roic_less_wacc > 0.05:
                r.signal = "Value-creating"
                r.quality_flags.append(f"ROIC {roic*100:.0f}% > WACC {wacc*100:.0f}%")
                parts.append(0.5)
            elif r.roic_less_wacc < 0:
                r.signal = "Value-destroying"
                r.quality_flags.append(f"ROIC {roic*100:.0f}% < WACC {wacc*100:.0f}%")
                parts.append(-0.4)
            else:
                parts.append(0.1)

        roe = info.get("returnOnEquity")
        if roe is not None:
            parts.append(max(-0.3, min(0.4, (roe - 0.10) * 2)))

        r.overall_score = round(sum(parts) / len(parts), 3) if parts else 0.0
        if r.signal == "Neutral":
            r.signal = ("Bullish" if r.overall_score > 0.15 else
                        "Bearish" if r.overall_score < -0.15 else "Neutral")
        return r
