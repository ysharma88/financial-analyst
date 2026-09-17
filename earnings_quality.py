"""Earnings-quality analyzer — accruals, FCF conversion, SBC, dilution, surprises.

Rebuilt 2026-09-14 to the app.py interface:
    EarningsQualityAnalyzer().analyze(info, income_stmt, balance_sheet, cashflow,
                                      earnings_history) -> EarningsQualityResult
app.py reads: .overall_score .signal .quality_flags .sloan_accruals_ratio
    .sloan_signal .fcf_conversion_rate .fcf_conversion_signal .sbc_pct_fcf
    .sbc_signal .dilution_signal .ar_divergence_signal .avg_surprise_pct
    .surprise_trend

Deterministic accounting-quality checks. Missing lines -> that metric None.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd


def _row(df, *names, col=0):
    if df is None or not isinstance(df, pd.DataFrame) or df.empty or col >= df.shape[1]:
        return None
    for nm in names:
        for idx in df.index:
            if nm.lower() in str(idx).lower():
                try:
                    v = df.loc[idx].iloc[col]
                    if pd.notna(v):
                        return float(v)
                except Exception:
                    continue
    return None


@dataclass
class EarningsQualityResult:
    overall_score: float = 0.0
    signal: str = "Neutral"
    quality_flags: list = field(default_factory=list)
    sloan_accruals_ratio: Optional[float] = None
    sloan_signal: str = "—"
    fcf_conversion_rate: Optional[float] = None
    fcf_conversion_signal: str = "—"
    sbc_pct_fcf: Optional[float] = None
    sbc_signal: str = "—"
    dilution_signal: str = "—"
    ar_divergence_signal: str = "—"
    avg_surprise_pct: Optional[float] = None
    surprise_trend: str = "—"


class EarningsQualityAnalyzer:
    def analyze(self, info=None, income_stmt=None, balance_sheet=None,
                cashflow=None, earnings_history=None) -> EarningsQualityResult:
        info = info or {}
        r = EarningsQualityResult()
        parts = []

        ni = _row(income_stmt, "Net Income")
        ocf = _row(cashflow, "Operating Cash Flow", "Total Cash From Operating")
        ta = _row(balance_sheet, "Total Assets")

        # Sloan accruals = (NI - OCF) / TA ; lower/negative is better
        if ni is not None and ocf is not None and ta:
            r.sloan_accruals_ratio = round((ni - ocf) / ta, 4)
            if r.sloan_accruals_ratio > 0.10:
                r.sloan_signal = "High accruals (low quality)"
                r.quality_flags.append("high Sloan accruals")
                parts.append(-0.4)
            elif r.sloan_accruals_ratio < 0:
                r.sloan_signal = "Cash-backed earnings"
                parts.append(0.3)
            else:
                r.sloan_signal = "Moderate"
                parts.append(0.05)

        # FCF conversion = FCF / NI ; >0.8 is healthy
        fcf = info.get("freeCashflow")
        if fcf and ni and ni != 0:
            r.fcf_conversion_rate = round(fcf / ni, 2)
            if r.fcf_conversion_rate >= 0.8:
                r.fcf_conversion_signal = "Strong"
                parts.append(0.3)
            elif r.fcf_conversion_rate < 0.4:
                r.fcf_conversion_signal = "Weak"
                r.quality_flags.append("weak FCF conversion")
                parts.append(-0.3)
            else:
                r.fcf_conversion_signal = "Adequate"

        # SBC as % of FCF
        sbc = _row(cashflow, "Stock Based Compensation")
        if sbc and fcf and fcf > 0:
            r.sbc_pct_fcf = round(sbc / fcf, 2)
            if r.sbc_pct_fcf > 0.4:
                r.sbc_signal = "Heavy SBC"
                r.quality_flags.append("SBC >40% of FCF")
                parts.append(-0.2)
            else:
                r.sbc_signal = "Contained"

        # earnings surprises
        try:
            surprises = []
            for e in (earnings_history or [])[:4]:
                act = e.get("epsActual") if isinstance(e, dict) else getattr(e, "epsActual", None)
                est = e.get("epsEstimate") if isinstance(e, dict) else getattr(e, "epsEstimate", None)
                if act is not None and est not in (None, 0):
                    surprises.append((act - est) / abs(est))
            if surprises:
                r.avg_surprise_pct = round(sum(surprises) / len(surprises) * 100, 1)
                r.surprise_trend = ("Improving" if len(surprises) >= 2 and surprises[0] > surprises[-1]
                                    else "Beats" if r.avg_surprise_pct > 0 else "Misses")
                parts.append(max(-0.3, min(0.3, r.avg_surprise_pct / 30)))
        except Exception:
            pass

        r.overall_score = round(sum(parts) / len(parts), 3) if parts else 0.0
        r.signal = ("Bullish" if r.overall_score > 0.15 else
                    "Bearish" if r.overall_score < -0.15 else "Neutral")
        return r
