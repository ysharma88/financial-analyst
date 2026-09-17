"""Signal backtester — walk-forward test of the composite momentum/trend signal.

Rebuilt 2026-09-14 to the mcp_server.py interface:
    backtest.BacktestConfig(ticker, start, end, rebalance_days, long_threshold,
                            allow_short, scaled)
    backtest.run_backtest(cfg, record=False) -> BacktestResult

Only the MCP `backtest_signal` tool uses this — the Streamlit engine (app.py)
never imports it, so it isn't on the holistic-assessment hot path. Kept simple
and deterministic: on each rebalance date compute a trend/momentum signal from
trailing prices, take a long (or scaled/short) position, and mark-to-market.
Compares against buy-and-hold.

"math decides" — pure price mechanics, no LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class BacktestConfig:
    ticker: str
    start: str
    end: str
    rebalance_days: int = 21
    long_threshold: float = 0.2
    allow_short: bool = False
    scaled: bool = False


@dataclass
class BacktestResult:
    ticker: str = ""
    start: str = ""
    end: str = ""
    trades: int = 0
    strategy_return: Optional[float] = None
    buy_hold_return: Optional[float] = None
    excess_return: Optional[float] = None
    sharpe: Optional[float] = None
    max_drawdown: Optional[float] = None
    win_rate: Optional[float] = None
    equity_curve: list = field(default_factory=list)
    error: Optional[str] = None


def _signal(window_close) -> float:
    """Composite trend/momentum in [-1, 1] from a trailing close window."""
    c = window_close.dropna()
    if len(c) < 20:
        return 0.0
    px = float(c.iloc[-1])
    sma20 = float(c.rolling(20).mean().iloc[-1])
    sma50 = float(c.rolling(50).mean().iloc[-1]) if len(c) >= 50 else sma20
    trend = np.tanh(((px / sma50) - 1) * 8) if sma50 else 0.0
    mom = np.tanh(((px / float(c.iloc[-20])) - 1) * 5)
    loc = 1.0 if px > sma20 else -1.0
    return float(max(-1, min(1, 0.45 * trend + 0.35 * mom + 0.20 * loc)))


def run_backtest(cfg: BacktestConfig, record: bool = False) -> BacktestResult:
    import yfinance as yf

    r = BacktestResult(ticker=cfg.ticker, start=cfg.start, end=cfg.end)
    try:
        hist = yf.Ticker(cfg.ticker).history(start=cfg.start, end=cfg.end)
    except Exception as e:
        r.error = f"History fetch failed: {e}"
        return r
    if hist is None or len(hist) < 60:
        r.error = "Insufficient history for backtest."
        return r

    close = hist["Close"].dropna()
    daily = close.pct_change().fillna(0.0)
    n = len(close)

    equity = 1.0
    curve = []
    pos = 0.0
    trades = 0
    wins = 0
    last_equity_at_trade = 1.0

    for i in range(50, n):
        # rebalance
        if (i - 50) % cfg.rebalance_days == 0:
            sig = _signal(close.iloc[max(0, i - 60):i])
            new_pos = 0.0
            if sig >= cfg.long_threshold:
                new_pos = sig if cfg.scaled else 1.0
            elif cfg.allow_short and sig <= -cfg.long_threshold:
                new_pos = sig if cfg.scaled else -1.0
            if new_pos != pos:
                trades += 1
                if equity >= last_equity_at_trade:
                    wins += 1
                last_equity_at_trade = equity
            pos = new_pos
        # mark to market with yesterday's position
        equity *= (1 + pos * float(daily.iloc[i]))
        curve.append(round(equity, 4))

    bh = float(close.iloc[-1] / close.iloc[50] - 1)
    r.trades = trades
    r.strategy_return = round(equity - 1, 4)
    r.buy_hold_return = round(bh, 4)
    r.excess_return = round((equity - 1) - bh, 4)
    r.win_rate = round(wins / trades, 3) if trades else None

    arr = np.array(curve)
    if len(arr) > 2:
        rets = np.diff(arr) / arr[:-1]
        if rets.std() > 0:
            r.sharpe = round(float(rets.mean() / rets.std() * np.sqrt(252)), 3)
        peak = np.maximum.accumulate(arr)
        r.max_drawdown = round(float(((arr - peak) / peak).min()), 4)
    r.equity_curve = curve[-120:]  # cap payload
    return r
