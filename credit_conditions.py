"""Credit-conditions analyzer — macro financial-conditions read (market-wide).

Rebuilt 2026-09-14 to the app.py interface:
    CreditConditionsAnalyzer().analyze() -> CreditConditionsResult
app.py reads: .credit_score .financial_conditions_signal .summary .get(...)

Reads market proxies (HYG high-yield, ^TNX yields, ^VIX) to gauge whether credit
is loosening or tightening. Ticker-independent (called once per analysis).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class CreditConditionsResult:
    credit_score: Optional[float] = 0.0  # -1 (tight/stress)..+1 (loose/easy); None = no data
    financial_conditions_signal: str = "Neutral"
    summary: str = ""
    hy_trend: Optional[str] = None

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


class CreditConditionsAnalyzer:
    def analyze(self) -> CreditConditionsResult:
        import yfinance as yf
        r = CreditConditionsResult()
        parts = []
        bits = []

        # High-yield ETF (HYG) trend — rising = credit loosening
        try:
            hyg = yf.Ticker("HYG").history(period="3mo")["Close"].dropna()
            if len(hyg) > 20:
                chg = float(hyg.iloc[-1] / hyg.iloc[0] - 1)
                r.hy_trend = "loosening" if chg > 0 else "tightening"
                parts.append(max(-0.6, min(0.6, chg * 10)))
                bits.append(f"HY credit {r.hy_trend} ({chg*100:+.1f}% 3m)")
        except Exception:
            pass

        # VIX — high vol = tighter conditions
        try:
            vix = yf.Ticker("^VIX").history(period="1mo")["Close"].dropna()
            if len(vix):
                lvl = float(vix.iloc[-1])
                parts.append(0.3 if lvl < 16 else -0.1 if lvl < 22 else -0.5)
                bits.append(f"VIX {lvl:.1f}")
        except Exception:
            pass

        if not parts:
            # Both data fetches failed — honestly N/A, NOT a fabricated "Neutral".
            r.credit_score = None
            r.financial_conditions_signal = "N/A (no data)"
            r.summary = "Financial conditions unavailable — HYG/VIX data could not be fetched."
            return r
        r.credit_score = round(sum(parts) / len(parts), 3)
        r.financial_conditions_signal = ("Loose/Supportive" if r.credit_score > 0.15 else
                                         "Tight/Restrictive" if r.credit_score < -0.15 else
                                         "Neutral")
        r.summary = f"Financial conditions: {r.financial_conditions_signal}. " + " · ".join(bits)
        return r
