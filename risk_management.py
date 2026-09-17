"""Risk profile — drawdown, VaR, Sharpe approximation, position sizing.

Rebuilt 2026-09-14 to the interface app.py/mcp_server.py call:
    RiskManager().analyze(df, entry_price, account_size, risk_pct, target_prices) -> RiskProfile
app.py reads: .max_drawdown .sharpe_approx .var_95   (mcp_server does dataclasses.asdict)

Deterministic stats on the price frame. Empty/short frame -> zero-filled profile.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class RiskProfile:
    max_drawdown: Optional[float] = None       # fraction, negative
    var_95: Optional[float] = None             # daily 95% VaR, fraction (negative)
    sharpe_approx: Optional[float] = None
    ann_volatility: Optional[float] = None
    atr_pct: Optional[float] = None
    suggested_stop: Optional[float] = None
    position_shares: Optional[int] = None
    risk_per_share: Optional[float] = None
    targets: list = field(default_factory=list)
    detail: str = ""


class RiskManager:
    def analyze(self, df, entry_price: float = 0.0, account_size: float = 100_000,
                risk_pct: float = 1.0, target_prices=None) -> RiskProfile:
        rp = RiskProfile(targets=list(target_prices or []))
        if df is None or len(df) == 0:
            return rp
        try:
            close = df["Close"].dropna()
        except Exception:
            return rp
        if len(close) < 5:
            return rp

        rets = close.pct_change().dropna()

        # max drawdown
        cummax = close.cummax()
        dd = (close / cummax - 1.0)
        rp.max_drawdown = round(float(dd.min()), 4)

        # 95% historical VaR (daily)
        if len(rets) >= 20:
            rp.var_95 = round(float(np.percentile(rets, 5)), 4)

        # annualised vol + Sharpe approx (rf ~4.5%)
        if len(rets) >= 20:
            vol = float(rets.std() * np.sqrt(252))
            rp.ann_volatility = round(vol, 4)
            ann_ret = float((1 + rets.mean()) ** 252 - 1)
            rp.sharpe_approx = round((ann_ret - 0.045) / vol, 2) if vol > 0 else None

        # ATR% (14) for stop sizing
        if {"High", "Low"}.issubset(df.columns) and len(df) >= 15:
            high, low, prev_close = df["High"], df["Low"], close.shift(1)
            tr = pd.concat([(high - low),
                            (high - prev_close).abs(),
                            (low - prev_close).abs()], axis=1).max(axis=1)
            atr = float(tr.rolling(14).mean().iloc[-1])
            if entry_price:
                rp.atr_pct = round(atr / entry_price, 4)
                rp.suggested_stop = round(entry_price - 2 * atr, 2)
                rp.risk_per_share = round(2 * atr, 2)
                dollar_risk = account_size * (risk_pct / 100)
                if rp.risk_per_share and rp.risk_per_share > 0:
                    rp.position_shares = int(dollar_risk / rp.risk_per_share)

        rp.detail = (f"maxDD {rp.max_drawdown:.0%}" if rp.max_drawdown is not None else "") + \
                    (f", ann vol {rp.ann_volatility:.0%}" if rp.ann_volatility else "")
        return rp
