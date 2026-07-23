"""Point-in-time walk-forward backtester for the technical signal.

WHY THIS EXISTS
---------------
The project scores stocks with hand-set weights and thresholds but never
measured whether those signals predict returns. This harness provides the
missing evidence loop: it replays the *real* ``TechnicalAnalyzer`` over history
and compares the resulting strategy to a buy-and-hold benchmark.

POINT-IN-TIME CORRECTNESS
-------------------------
``TechnicalAnalyzer.analyze(df)`` treats the LAST row of ``df`` as "now" and
computes every indicator from prior rows only. So slicing the price history to
``hist.loc[:t]`` produces a signal that uses *no* future data. The forward
return is realised only after the decision at ``t`` — no look-ahead bias.

SCOPE / HONEST LIMITATION
-------------------------
Only the technical pillar is backtested here. yfinance exposes just the current
fundamental snapshot (no as-of/point-in-time financials), so a fundamentals
backtest would be contaminated by restatements and survivorship bias. Wiring in
a point-in-time fundamentals source is the natural next step; until then this
harness deliberately restricts itself to the one signal we can replay cleanly.

USAGE
-----
    python backtest.py AAPL --start 2019-01-01 --end 2024-01-01
    python backtest.py MSFT NVDA --rebalance 21 --long-threshold 0.2 --record
"""

from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from technical_analysis import TechnicalAnalyzer

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252
# TechnicalAnalyzer needs SMA_200; give it comfortable warmup headroom.
MIN_LOOKBACK_ROWS = 200


# ---------------------------------------------------------------------------
# Pure metric functions (unit-tested offline)
# ---------------------------------------------------------------------------

def sharpe_ratio(returns: list[float], periods_per_year: float,
                 risk_free_rate: float = 0.0) -> float:
    """Annualised Sharpe ratio of a per-period return series."""
    arr = np.asarray(returns, dtype=float)
    if arr.size < 2:
        return 0.0
    rf_per_period = risk_free_rate / periods_per_year
    excess = arr - rf_per_period
    sd = excess.std(ddof=1)
    if sd == 0:
        return 0.0
    return float(excess.mean() / sd * math.sqrt(periods_per_year))


def max_drawdown(returns: list[float]) -> float:
    """Largest peak-to-trough decline of the compounded equity curve.

    Returned as a negative fraction (e.g. -0.35 for a 35% drawdown).
    """
    arr = np.asarray(returns, dtype=float)
    if arr.size == 0:
        return 0.0
    equity = np.cumprod(1.0 + arr)
    running_peak = np.maximum.accumulate(equity)
    drawdowns = equity / running_peak - 1.0
    return float(drawdowns.min())


def cagr(returns: list[float], periods_per_year: float) -> float:
    """Compound annual growth rate implied by the per-period returns."""
    arr = np.asarray(returns, dtype=float)
    if arr.size == 0:
        return 0.0
    total_growth = float(np.prod(1.0 + arr))
    if total_growth <= 0:
        return -1.0
    years = arr.size / periods_per_year
    if years <= 0:
        return 0.0
    return total_growth ** (1.0 / years) - 1.0


def total_return(returns: list[float]) -> float:
    arr = np.asarray(returns, dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.prod(1.0 + arr) - 1.0)


def hit_rate(positions: list[float], forward_returns: list[float]) -> Optional[float]:
    """Fraction of non-flat periods where position direction matched the move."""
    hits = 0
    total = 0
    for pos, ret in zip(positions, forward_returns):
        if pos == 0:
            continue
        total += 1
        if (pos > 0) == (ret > 0):
            hits += 1
    return hits / total if total else None


def information_coefficient(scores: list[float], forward_returns: list[float]) -> Optional[float]:
    """Spearman rank correlation between signal score and forward return."""
    from recommendations_store import _spearman  # reuse the dependency-free impl

    if len(scores) < 3:
        return None
    return _spearman(scores, forward_returns)


# ---------------------------------------------------------------------------
# Config + result containers
# ---------------------------------------------------------------------------

@dataclass
class BacktestConfig:
    ticker: str
    start: str                      # ISO date — first decision date
    end: str                        # ISO date — last decision date
    rebalance_days: int = 21        # ~monthly rebalancing
    long_threshold: float = 0.20    # score above this → go long
    short_threshold: float = -0.20  # score below this → go short (if allowed)
    allow_short: bool = False
    scaled: bool = False            # scale position by score magnitude vs binary
    transaction_cost_bps: float = 5.0  # per position change, round-trip approximation


@dataclass
class BacktestResult:
    ticker: str
    n_periods: int = 0
    periods_per_year: float = 0.0
    strategy_total_return: float = 0.0
    benchmark_total_return: float = 0.0
    strategy_cagr: float = 0.0
    benchmark_cagr: float = 0.0
    strategy_sharpe: float = 0.0
    benchmark_sharpe: float = 0.0
    strategy_max_drawdown: float = 0.0
    benchmark_max_drawdown: float = 0.0
    hit_rate: Optional[float] = None
    information_coefficient: Optional[float] = None
    samples: list[dict] = field(default_factory=list)  # per-rebalance detail
    error: str = ""

    def summary(self) -> str:
        if self.error:
            return f"[{self.ticker}] backtest error: {self.error}"
        ic = f"{self.information_coefficient:+.3f}" if self.information_coefficient is not None else "n/a"
        hr = f"{self.hit_rate:.1%}" if self.hit_rate is not None else "n/a"
        return (
            f"[{self.ticker}] {self.n_periods} periods "
            f"(~{self.periods_per_year:.0f}/yr)\n"
            f"  Strategy : return {self.strategy_total_return:+.1%} | "
            f"CAGR {self.strategy_cagr:+.1%} | Sharpe {self.strategy_sharpe:+.2f} | "
            f"MaxDD {self.strategy_max_drawdown:.1%}\n"
            f"  Benchmark: return {self.benchmark_total_return:+.1%} | "
            f"CAGR {self.benchmark_cagr:+.1%} | Sharpe {self.benchmark_sharpe:+.2f} | "
            f"MaxDD {self.benchmark_max_drawdown:.1%}\n"
            f"  Signal   : hit-rate {hr} | IC {ic} | "
            f"excess {self.strategy_total_return - self.benchmark_total_return:+.1%}"
        )


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

def _position_from_score(score: float, cfg: BacktestConfig) -> float:
    if cfg.scaled:
        pos = max(-1.0, min(1.0, score))
        if not cfg.allow_short:
            pos = max(0.0, pos)
        return pos
    if score >= cfg.long_threshold:
        return 1.0
    if cfg.allow_short and score <= cfg.short_threshold:
        return -1.0
    return 0.0


def run_backtest(
    cfg: BacktestConfig,
    history: Optional[pd.DataFrame] = None,
    analyzer: Optional[TechnicalAnalyzer] = None,
    record: bool = False,
) -> BacktestResult:
    """Run a point-in-time walk-forward backtest for one ticker.

    ``history`` may be injected (for tests / caching); otherwise it is fetched
    from yfinance covering the window plus warmup lookback. Set ``record=True``
    to persist each period's signal to the recommendations store.
    """
    result = BacktestResult(ticker=cfg.ticker.upper())
    analyzer = analyzer or TechnicalAnalyzer()

    if history is None:
        history = _fetch_history(cfg)
    if history is None or len(history) == 0:
        result.error = "no price history"
        return result

    history = history.sort_index()
    # Normalise index to tz-naive dates for slicing/comparison.
    idx = pd.to_datetime(history.index).tz_localize(None)
    history = history.copy()
    history.index = idx

    start_dt = pd.Timestamp(cfg.start)
    end_dt = pd.Timestamp(cfg.end)

    # Decision dates: every ``rebalance_days`` trading rows within [start, end].
    window = history.loc[(history.index >= start_dt) & (history.index <= end_dt)]
    if len(window) < 2:
        result.error = "window too short"
        return result
    decision_positions = list(range(0, len(window), cfg.rebalance_days))

    scores: list[float] = []
    positions: list[float] = []
    fwd_returns: list[float] = []
    strat_returns: list[float] = []
    bench_returns: list[float] = []
    prev_pos = 0.0
    cost = cfg.transaction_cost_bps / 10_000.0

    for k, wpos in enumerate(decision_positions):
        t = window.index[wpos]
        # next decision date bounds the holding period
        if k + 1 < len(decision_positions):
            next_t = window.index[decision_positions[k + 1]]
        else:
            next_t = window.index[-1]
        if next_t == t:
            continue

        sliced = history.loc[:t]
        if len(sliced) < MIN_LOOKBACK_ROWS:
            continue

        tech = analyzer.analyze(sliced)
        score = float(tech.overall_score)
        pos = _position_from_score(score, cfg)

        p0 = float(window.loc[t, "Close"])
        p1 = float(window.loc[next_t, "Close"])
        if p0 <= 0:
            continue
        fwd = p1 / p0 - 1.0

        turnover = abs(pos - prev_pos)
        strat_r = pos * fwd - turnover * cost
        prev_pos = pos

        scores.append(score)
        positions.append(pos)
        fwd_returns.append(fwd)
        strat_returns.append(strat_r)
        bench_returns.append(fwd)  # buy & hold

        result.samples.append({
            "date": t.date().isoformat(),
            "score": round(score, 4),
            "position": pos,
            "forward_return": round(fwd, 4),
            "strategy_return": round(strat_r, 4),
        })

        if record:
            try:
                import recommendations_store as store

                store.record(
                    ticker=cfg.ticker,
                    action=_score_to_action(score),
                    composite_score=score,
                    price_at_reco=p0,
                    as_of_date=t.date().isoformat(),
                    source="backtest",
                )
            except Exception as exc:  # pragma: no cover
                logger.warning("record failed: %s", exc)

    if not strat_returns:
        result.error = "no rebalance periods produced (insufficient lookback?)"
        return result

    ppy = TRADING_DAYS_PER_YEAR / cfg.rebalance_days
    result.n_periods = len(strat_returns)
    result.periods_per_year = ppy
    result.strategy_total_return = total_return(strat_returns)
    result.benchmark_total_return = total_return(bench_returns)
    result.strategy_cagr = cagr(strat_returns, ppy)
    result.benchmark_cagr = cagr(bench_returns, ppy)
    result.strategy_sharpe = sharpe_ratio(strat_returns, ppy)
    result.benchmark_sharpe = sharpe_ratio(bench_returns, ppy)
    result.strategy_max_drawdown = max_drawdown(strat_returns)
    result.benchmark_max_drawdown = max_drawdown(bench_returns)
    result.hit_rate = hit_rate(positions, fwd_returns)
    result.information_coefficient = information_coefficient(scores, fwd_returns)
    return result


def _score_to_action(score: float) -> str:
    if score >= 0.5:
        return "STRONG BUY"
    if score >= 0.2:
        return "BUY"
    if score >= -0.2:
        return "HOLD"
    if score >= -0.5:
        return "SELL"
    return "STRONG SELL"


def _fetch_history(cfg: BacktestConfig) -> Optional[pd.DataFrame]:
    try:
        import yfinance as yf

        # Warm up ~MIN_LOOKBACK_ROWS trading days (+buffer) before the start.
        warmup = timedelta(days=int(MIN_LOOKBACK_ROWS * 1.6))
        fetch_start = (datetime.fromisoformat(cfg.start).date() - warmup).isoformat()
        fetch_end = (datetime.fromisoformat(cfg.end).date() + timedelta(days=cfg.rebalance_days * 2)).isoformat()
        hist = yf.Ticker(cfg.ticker).history(start=fetch_start, end=fetch_end)
        return hist if hist is not None and len(hist) else None
    except Exception as exc:  # pragma: no cover - network path
        logger.error("history fetch failed for %s: %s", cfg.ticker, exc)
        return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Point-in-time technical-signal backtester")
    p.add_argument("tickers", nargs="+", help="one or more tickers")
    p.add_argument("--start", default=(date.today() - timedelta(days=365 * 5)).isoformat())
    p.add_argument("--end", default=date.today().isoformat())
    p.add_argument("--rebalance", type=int, default=21, help="trading days between decisions")
    p.add_argument("--long-threshold", type=float, default=0.20)
    p.add_argument("--short-threshold", type=float, default=-0.20)
    p.add_argument("--allow-short", action="store_true")
    p.add_argument("--scaled", action="store_true", help="scale position by score magnitude")
    p.add_argument("--cost-bps", type=float, default=5.0)
    p.add_argument("--record", action="store_true", help="persist signals to the store")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    args = _build_parser().parse_args(argv)
    for ticker in args.tickers:
        cfg = BacktestConfig(
            ticker=ticker,
            start=args.start,
            end=args.end,
            rebalance_days=args.rebalance,
            long_threshold=args.long_threshold,
            short_threshold=args.short_threshold,
            allow_short=args.allow_short,
            scaled=args.scaled,
            transaction_cost_bps=args.cost_bps,
        )
        result = run_backtest(cfg, record=args.record)
        print(result.summary())
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
