"""Portfolio-risk analyzer — beta, volatility, VaR, position sizing.

Rebuilt 2026-09-14 to the mcp_server.py interface:
    PortfolioRiskAnalyzer().analyze(ticker, history, info, account_size,
                                    target_beta) -> PortfolioRiskResult
Result is serialized by _text() (dataclasses.asdict) — so it is a plain
@dataclass of JSON-friendly scalars.

All deterministic: beta from covariance vs SPY, annualized vol from daily
returns, 95% historical VaR, and a beta-budget position size that caps the
name's contribution to the account's target beta.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class PortfolioRiskResult:
    ticker: str = ""
    beta: Optional[float] = None
    annualized_volatility: Optional[float] = None
    annualized_return: Optional[float] = None
    sharpe_approx: Optional[float] = None
    var_95_1d: Optional[float] = None          # 1-day 95% historical VaR (fraction, negative)
    var_95_dollar: Optional[float] = None       # on a max-position basis
    max_drawdown: Optional[float] = None
    suggested_position_pct: Optional[float] = None
    suggested_position_dollars: Optional[float] = None
    beta_contribution: Optional[float] = None
    risk_level: str = "Unknown"
    notes: list = field(default_factory=list)


class PortfolioRiskAnalyzer:
    def analyze(self, ticker="", history=None, info=None,
                account_size=100_000.0, target_beta=1.0) -> PortfolioRiskResult:
        r = PortfolioRiskResult(ticker=ticker)
        info = info or {}
        if history is None or len(history) < 20:
            r.notes.append("Insufficient price history.")
            return r

        close = history["Close"].dropna()
        rets = close.pct_change().dropna()
        if len(rets) < 20:
            r.notes.append("Insufficient return series.")
            return r

        # annualized vol & return
        r.annualized_volatility = round(float(rets.std() * np.sqrt(252)), 4)
        r.annualized_return = round(float(rets.mean() * 252), 4)
        rf = 0.043  # ~risk-free, 3m T-bill proxy
        if r.annualized_volatility and r.annualized_volatility > 0:
            r.sharpe_approx = round((r.annualized_return - rf) / r.annualized_volatility, 3)

        # beta vs SPY (fallback to info beta)
        try:
            import yfinance as yf
            spy = yf.Ticker("SPY").history(period="1y")["Close"].dropna()
            spy_rets = spy.pct_change().dropna()
            joined = np.vstack([
                rets.reindex(spy_rets.index).dropna().values[-min(len(rets), len(spy_rets)):],
                spy_rets.reindex(rets.index).dropna().values[-min(len(rets), len(spy_rets)):],
            ]) if False else None
            # simple aligned covariance
            df = rets.to_frame("s").join(spy_rets.rename("m"), how="inner").dropna()
            if len(df) > 30:
                cov = np.cov(df["s"], df["m"])
                if cov[1, 1] > 0:
                    r.beta = round(float(cov[0, 1] / cov[1, 1]), 3)
        except Exception:
            pass
        if r.beta is None:
            b = info.get("beta")
            if isinstance(b, (int, float)):
                r.beta = round(float(b), 3)

        # 95% historical 1-day VaR
        r.var_95_1d = round(float(np.percentile(rets.values, 5)), 4)

        # max drawdown
        cum = (1 + rets).cumprod()
        peak = cum.cummax()
        r.max_drawdown = round(float(((cum - peak) / peak).min()), 4)

        # beta-budgeted position sizing: cap this name's beta contribution
        # so that (pos_weight * beta) stays within target_beta budget slice.
        if r.beta and r.beta > 0:
            # allocate at most a slice equal to target_beta / beta, capped at 20%
            raw = target_beta / r.beta
            pct = max(0.0, min(0.20, raw * 0.20))  # 20% cap, scaled by beta budget
            r.suggested_position_pct = round(pct * 100, 2)
            r.suggested_position_dollars = round(pct * account_size, 2)
            r.beta_contribution = round(pct * r.beta, 4)
            if r.var_95_1d is not None:
                r.var_95_dollar = round(r.suggested_position_dollars * r.var_95_1d, 2)

        # risk-level bucket
        vol = r.annualized_volatility or 0
        r.risk_level = ("Very High" if vol > 0.6 else "High" if vol > 0.4 else
                        "Moderate" if vol > 0.25 else "Low")
        r.notes.append(f"β={r.beta}, σ={vol:.0%} annualized, 1d VaR₉₅={r.var_95_1d:.2%}, "
                       f"maxDD={r.max_drawdown:.1%}.")
        return r
