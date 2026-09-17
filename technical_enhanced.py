"""Enhanced technical analyzer — momentum, relative strength, market structure.

Rebuilt 2026-09-14 to the app.py interface:
    TechnicalEnhancedAnalyzer().analyze(ticker, history, info) -> TechnicalEnhancedResult
app.py reads: .momentum .rs .structure  (plus overall_score for parity)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class TechnicalEnhancedResult:
    overall_score: float = 0.0
    momentum: str = "—"
    rs: str = "—"                # relative strength vs SPY
    structure: str = "—"
    rsi: Optional[float] = None


class TechnicalEnhancedAnalyzer:
    def analyze(self, ticker="", history=None, info=None) -> TechnicalEnhancedResult:
        r = TechnicalEnhancedResult()
        if history is None or len(history) < 30:
            return r
        close = history["Close"].dropna()
        if len(close) < 30:
            return r

        # momentum: 3-month return
        try:
            m3 = float(close.iloc[-1] / close.iloc[-63] - 1) if len(close) > 63 else \
                 float(close.iloc[-1] / close.iloc[0] - 1)
            r.momentum = ("Strong+" if m3 > 0.15 else "Positive" if m3 > 0.03 else
                          "Flat" if m3 > -0.03 else "Negative" if m3 > -0.15 else "Strong-")
        except Exception:
            m3 = 0.0

        # relative strength vs SPY
        try:
            import yfinance as yf
            spy = yf.Ticker("SPY").history(period="3mo")["Close"].dropna()
            if len(spy) > 20:
                spy_ret = float(spy.iloc[-1] / spy.iloc[0] - 1)
                r.rs = "Outperforming" if m3 > spy_ret else "Lagging"
        except Exception:
            pass

        # structure: position vs 50/200 DMA
        try:
            sma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else None
            sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None
            px = float(close.iloc[-1])
            if sma50 and sma200:
                if px > sma50 > sma200:
                    r.structure = "Uptrend (stacked)"
                elif px < sma50 < sma200:
                    r.structure = "Downtrend (stacked)"
                else:
                    r.structure = "Transitional"
        except Exception:
            pass

        r.overall_score = round(max(-1, min(1, m3 * 3)), 3)
        return r
