"""Macro regime analysis — business-cycle phase, yield curve, VIX.

Rebuilt 2026-09-14 to the interface app.py calls:
    MacroAnalyzer().analyze() -> MacroResult
app.py reads:
    .cycle (obj with .phase)   .yield_curve (dict: points, status, 10y_change_3m)
    .summary (str)             .vix (float|None)

Pulls live series via yfinance (^TNX 10y, ^IRX 13w, ^VIX). Best-effort — any
missing series degrades that leg; the object always constructs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class CyclePhase:
    phase: str = "Mid-cycle"
    confidence: str = "Medium"
    rationale: str = ""


@dataclass
class MacroResult:
    cycle: CyclePhase = field(default_factory=CyclePhase)
    yield_curve: dict = field(default_factory=dict)
    vix: Optional[float] = None
    summary: str = ""


class MacroAnalyzer:
    def analyze(self) -> MacroResult:
        import yfinance as yf

        def _last(sym, div=1.0):
            try:
                h = yf.Ticker(sym).history(period="6mo")["Close"].dropna()
                return (float(h.iloc[-1]) / div, h) if len(h) else (None, None)
            except Exception:
                return None, None

        # yfinance returns ^TNX/^IRX already as the yield in percent (e.g. ^TNX
        # 5.01 == 5.01%). An earlier /10 divisor turned 5% into 0.50% — silently
        # neutralizing the whole Macro pillar. Divisor is 1.0.
        tnx, tnx_h = _last("^TNX", 1.0)      # 10y yield (percent)
        irx, _ = _last("^IRX", 1.0)          # 13-week T-bill (percent)
        vix, _ = _last("^VIX")

        # yield curve
        yc: dict = {"points": {}}
        if irx is not None:
            yc["points"]["3M"] = round(irx, 2)
        if tnx is not None:
            yc["points"]["10Y"] = round(tnx, 2)
        spread = None
        if tnx is not None and irx is not None:
            spread = tnx - irx
            yc["spread_10y_3m"] = round(spread, 2)
            yc["status"] = ("inverted" if spread < 0 else "flat" if spread < 0.5 else "normal")
        # 3-month change in 10y (drives rates_rising)
        if tnx_h is not None and len(tnx_h) > 63:
            yc["10y_change_3m"] = round(float(tnx_h.iloc[-1] - tnx_h.iloc[-63]), 2)

        cycle = self._cycle(spread, yc.get("10y_change_3m"), vix)
        summary = self._summary(tnx, spread, vix, cycle, yc.get("status"))

        return MacroResult(cycle=cycle, yield_curve=yc, vix=round(vix, 2) if vix else None,
                           summary=summary)

    def _cycle(self, spread, chg10y, vix) -> CyclePhase:
        # crude but honest regime read from curve shape + rate direction + vol
        if spread is not None and spread < 0:
            return CyclePhase("Late-cycle", "Medium",
                              "Inverted curve — classic late-cycle / recession-risk signal.")
        if chg10y is not None and chg10y > 0.2 and (vix or 0) < 20:
            return CyclePhase("Mid-cycle (tightening)", "Medium",
                              "Rising long yields with calm vol — tightening into growth.")
        if (vix or 0) > 28:
            return CyclePhase("Contraction/Stress", "Low",
                              "Elevated VIX — risk-off regime.")
        return CyclePhase("Mid-cycle", "Medium", "No dominant regime signal.")

    def _summary(self, tnx, spread, vix, cycle, status) -> str:
        bits = []
        if tnx is not None:
            bits.append(f"10Y at {tnx:.2f}%")
        if spread is not None:
            bits.append(f"10Y–3M spread {spread:+.2f} ({status})")
        if vix is not None:
            bits.append(f"VIX {vix:.1f}")
        bits.append(f"Cycle: **{cycle.phase}** — {cycle.rationale}")
        return " · ".join(bits)
