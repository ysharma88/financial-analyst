"""Risk profile — stops, targets, position sizing and return/risk statistics.

Interface used by app.py, mcp_server.py, deep_portfolio.py, reasoning_engine.py:
    RiskManager().analyze(df, entry_price, account_size, risk_pct,
                          target_prices, df_3yr) -> RiskProfile

Book rules (trade_plan.py, 2026-10-29):
  * the ATR stop is entry - 2xATR but never more than 10% below entry (p45, p54).
    Every ATR-based stop in this profile is capped the same way; wide_swing
    flags a capped stop so the caller can size down or skip (p45).
  * risk per trade is capped at 2.5% of account (p143).
  * account_size defaults to the last IBKR NetLiq rather than a fixed $100k.

The stop, target and sizing tables and the statistics come from the July
analytics module. Empty or short frames return a profile with unset fields
(None), so the UI shows N/A rather than a misleading zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from trade_plan import ATR_MULT, MAX_LOSS, MAX_RISK

RF_ANNUAL = 0.05        # risk-free rate for Sharpe / Sortino
MIN_RETURNS = 30        # minimum daily returns before a statistic is reported


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class StopLossLevel:
    method: str
    stop_price: float
    distance_pct: float  # % below entry
    risk_per_share: float
    description: str


@dataclass
class PositionSize:
    method: str
    shares: int
    position_value: float
    risk_amount: float
    pct_of_portfolio: float
    description: str


@dataclass
class RiskRewardScenario:
    label: str
    target_price: float
    reward_pct: float
    risk_pct: float
    ratio: float  # reward / risk

    @property
    def risk_reward_ratio(self) -> float:
        """Name read by the trade-plan tab in app.py."""
        return self.ratio


@dataclass
class RiskProfile:
    entry_price: float = 0.0
    # book-rule stop and sizing (trade_plan.py)
    suggested_stop: Optional[float] = None
    risk_per_share: Optional[float] = None
    position_shares: Optional[int] = None
    stop_basis: str = ""                 # "2xATR" or "10% cap"
    wide_swing: bool = False             # 2xATR stop is wider than the cap: size down or skip (p45)
    targets: list = field(default_factory=list)
    detail: str = ""
    # volatility
    atr_pct: Optional[float] = None
    ann_volatility: Optional[float] = None
    volatility_metrics: dict = field(default_factory=dict)
    # tables
    stop_losses: List[StopLossLevel] = field(default_factory=list)
    position_sizes: List[PositionSize] = field(default_factory=list)
    risk_reward: List[RiskRewardScenario] = field(default_factory=list)
    trailing_stops: dict = field(default_factory=dict)
    # return / risk statistics
    max_drawdown: Optional[float] = None     # fraction, negative
    sharpe_approx: Optional[float] = None    # 1-year window
    sharpe_3yr: Optional[float] = None       # 3-year window (primary quality signal)
    sortino: Optional[float] = None
    calmar: Optional[float] = None
    var_95: Optional[float] = None           # daily 95% historical VaR, fraction (negative)
    cvar_95: Optional[float] = None


# ---------------------------------------------------------------------------
# Risk management calculator
# ---------------------------------------------------------------------------
class RiskManager:

    def analyze(self, df, entry_price: float = 0.0, account_size: Optional[float] = None,
                risk_pct: float = 1.0, target_prices=None, df_3yr=None) -> RiskProfile:
        if not account_size:
            from ibkr_sync import account_equity
            account_size = account_equity()
        risk_pct = min(float(risk_pct), MAX_RISK * 100)

        rp = RiskProfile(entry_price=entry_price, targets=list(target_prices or []))
        if df is None or len(df) == 0 or "Close" not in df.columns:
            return rp
        close = df["Close"].dropna()
        if len(close) < 5:
            return rp
        rets = close.pct_change().dropna()
        has_range = {"High", "Low"}.issubset(df.columns)

        # drawdown
        rp.max_drawdown = round(self._compute_max_drawdown(close), 4)

        # return / risk statistics (need enough daily returns)
        if len(rets) >= MIN_RETURNS:
            rp.var_95 = self._compute_var(rets)
            rp.cvar_95 = self._compute_cvar(rets)
            rp.sharpe_approx = self._compute_sharpe(rets)
            rp.sortino = self._compute_sortino(rets)
            rp.calmar = self._compute_calmar(rets, rp.max_drawdown)
            rp.ann_volatility = round(float(rets.std() * math.sqrt(252)), 4)
        if df_3yr is not None and len(df_3yr) >= 60:
            rp.sharpe_3yr = self._compute_sharpe(df_3yr["Close"].pct_change().dropna())

        # ATR for stop sizing
        atr_14 = self._compute_atr(df, period=14) if has_range else 0.0
        atr_21 = self._compute_atr(df, period=21) if has_range else 0.0
        rp.volatility_metrics = {
            "atr_14": atr_14,
            "atr_21": atr_21,
            "daily_volatility": round(float(rets.std()), 6) if len(rets) > 1 else 0.0,
            "annualized_volatility": rp.ann_volatility or 0.0,
            "avg_daily_range": float((df["High"] - df["Low"]).tail(20).mean())
                               if has_range and len(df) >= 20 else 0.0,
        }

        if atr_14 > 0 and entry_price:
            rp.atr_pct = round(atr_14 / entry_price, 4)
            cap = entry_price * (1 - MAX_LOSS)
            atr_stop = entry_price - ATR_MULT * atr_14
            rp.wide_swing = atr_stop < cap
            rp.stop_basis = "10% cap" if rp.wide_swing else "2xATR"
            rp.suggested_stop = round(max(atr_stop, cap), 2)
            rp.risk_per_share = round(entry_price - rp.suggested_stop, 2)

            risk_amount = account_size * (risk_pct / 100)
            if rp.risk_per_share > 0:
                rp.position_shares = int(risk_amount / rp.risk_per_share)

            rp.stop_losses = self._compute_stop_losses(df, entry_price, atr_14, cap)
            rp.trailing_stops = self._compute_trailing_stops(entry_price, atr_14, df, cap)
            rp.position_sizes = self._compute_position_sizes(
                entry_price, account_size, risk_amount, atr_14, rets, rp.stop_losses,
                wide_swing=rp.wide_swing,
            )
            rp.risk_reward = self._compute_risk_reward(
                entry_price, rp.stop_losses, target_prices, df,
            )

        rp.detail = (f"maxDD {rp.max_drawdown:.0%}" if rp.max_drawdown is not None else "") + \
                    (f", ann vol {rp.ann_volatility:.0%}" if rp.ann_volatility else "")
        return rp

    # ----- ATR -----
    def _compute_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        if len(df) < period + 1:
            return 0.0
        high = df["High"]
        low = df["Low"]
        close = df["Close"].shift(1)
        tr = pd.concat([
            high - low,
            (high - close).abs(),
            (low - close).abs(),
        ], axis=1).max(axis=1)
        return float(tr.rolling(period).mean().iloc[-1])

    # ----- Stop Losses -----
    def _compute_stop_losses(
        self, df: pd.DataFrame, entry: float, atr: float, cap: float,
    ) -> List[StopLossLevel]:
        """ATR stops respect the book's 10% cap; the others are reference levels."""
        stops = []

        if atr > 0:
            # 1. ATR (2x) — the book stop
            raw2 = entry - ATR_MULT * atr
            stop2 = max(raw2, cap)
            stops.append(StopLossLevel(
                method="ATR (2x)",
                stop_price=round(stop2, 2),
                distance_pct=round((entry - stop2) / entry * 100, 2),
                risk_per_share=round(entry - stop2, 2),
                description=(f"2x ATR ({atr:.2f}) below entry, capped at 10% (book rule)"
                             if raw2 < cap else
                             f"2x ATR ({atr:.2f}) below entry — adapts to current volatility"),
            ))

            # 1b. ATR (3x) — wider; only a distinct level when not capped
            raw3 = entry - 3 * atr
            if raw3 > cap:
                stops.append(StopLossLevel(
                    method="ATR (3x)",
                    stop_price=round(raw3, 2),
                    distance_pct=round((entry - raw3) / entry * 100, 2),
                    risk_per_share=round(entry - raw3, 2),
                    description="3x ATR — wider stop for volatile stocks, reduces whipsaw risk",
                ))

        # 2. Percentage-based stops
        for pct in [2, 5, 8]:
            pct_stop = entry * (1 - pct / 100)
            stops.append(StopLossLevel(
                method=f"Fixed {pct}%",
                stop_price=round(pct_stop, 2),
                distance_pct=pct,
                risk_per_share=round(entry - pct_stop, 2),
                description=f"Simple {pct}% stop — straightforward, ignores volatility",
            ))

        # 3. Structure-based stops
        if len(df) >= 20:
            recent_low_20 = float(df["Low"].tail(20).min())
            stops.append(StopLossLevel(
                method="20-Day Low",
                stop_price=round(recent_low_20, 2),
                distance_pct=round((entry - recent_low_20) / entry * 100, 2),
                risk_per_share=round(entry - recent_low_20, 2),
                description="Below 20-day swing low — respects recent price structure",
            ))

        if len(df) >= 50:
            recent_low_50 = float(df["Low"].tail(50).min())
            stops.append(StopLossLevel(
                method="50-Day Low",
                stop_price=round(recent_low_50, 2),
                distance_pct=round((entry - recent_low_50) / entry * 100, 2),
                risk_per_share=round(entry - recent_low_50, 2),
                description="Below 50-day swing low — wider support for swing trades",
            ))

            sma50 = float(df["Close"].rolling(50).mean().iloc[-1])
            if sma50 < entry:
                stops.append(StopLossLevel(
                    method="Below SMA 50",
                    stop_price=round(sma50, 2),
                    distance_pct=round((entry - sma50) / entry * 100, 2),
                    risk_per_share=round(entry - sma50, 2),
                    description="Close below 50-day SMA signals trend reversal",
                ))

        return sorted(stops, key=lambda s: s.stop_price, reverse=True)

    # ----- Trailing Stops -----
    def _compute_trailing_stops(self, entry: float, atr: float, df: pd.DataFrame,
                                cap: float) -> dict:
        result = {}
        if atr > 0:
            result["atr_trailing"] = {
                "method": "ATR Trailing (2x)",
                "initial_stop": round(max(entry - ATR_MULT * atr, cap), 2),
                "trail_amount": round(ATR_MULT * atr, 2),
                "description": "Trail stop by 2x ATR below the highest close since entry. "
                               "Locks in profits while giving room for normal volatility.",
            }
            result["atr_trailing_tight"] = {
                "method": "ATR Trailing (1.5x)",
                "initial_stop": round(max(entry - 1.5 * atr, cap), 2),
                "trail_amount": round(1.5 * atr, 2),
                "description": "Tighter trailing stop (1.5x ATR) — captures more profit "
                               "but higher chance of being stopped out on pullbacks.",
            }

        for pct in [5, 10, 15]:
            result[f"pct_trailing_{pct}"] = {
                "method": f"{pct}% Trailing",
                "initial_stop": round(entry * (1 - pct / 100), 2),
                "trail_amount_pct": pct,
                "description": f"Trail stop {pct}% below the highest price since entry.",
            }

        if atr > 0 and len(df) >= 20 and "High" in df.columns:
            chandelier_stop = float(df["High"].tail(22).max()) - 3 * atr
            result["chandelier"] = {
                "method": "Chandelier Exit (3x ATR)",
                "stop_price": round(chandelier_stop, 2),
                "description": "Highest high of last 22 days minus 3x ATR — "
                               "classic trend-following trailing stop.",
            }

        return result

    # ----- Position Sizing -----
    def _compute_position_sizes(
        self,
        entry: float,
        account_size: float,
        risk_amount: float,
        atr: float,
        daily_returns: pd.Series,
        stop_losses: List[StopLossLevel],
        wide_swing: bool = False,
    ) -> List[PositionSize]:
        sizes = []

        # 1. Fixed risk per trade (book stop)
        atr_stop = next((s for s in stop_losses if s.method == "ATR (2x)"), None)
        if atr_stop and atr_stop.risk_per_share > 0:
            shares = int(risk_amount / atr_stop.risk_per_share)
            if shares > 0:
                sizes.append(PositionSize(
                    method="Fixed Risk (ATR Stop)",
                    shares=shares,
                    position_value=round(shares * entry, 2),
                    risk_amount=round(shares * atr_stop.risk_per_share, 2),
                    pct_of_portfolio=round(shares * entry / account_size * 100, 2),
                    description=f"Risk ${risk_amount:,.0f} per trade with 2x ATR stop — "
                                f"sizes position so max loss equals your risk tolerance.",
                ))

        # 2. Fixed risk with percentage stop
        pct5_stop = next((s for s in stop_losses if s.method == "Fixed 5%"), None)
        if pct5_stop and pct5_stop.risk_per_share > 0:
            shares = int(risk_amount / pct5_stop.risk_per_share)
            if shares > 0:
                sizes.append(PositionSize(
                    method="Fixed Risk (5% Stop)",
                    shares=shares,
                    position_value=round(shares * entry, 2),
                    risk_amount=round(shares * pct5_stop.risk_per_share, 2),
                    pct_of_portfolio=round(shares * entry / account_size * 100, 2),
                    description=f"Risk ${risk_amount:,.0f} per trade with 5% stop — "
                                f"simpler approach suitable for less volatile stocks.",
                ))

        # 3. Volatility-based (ATR sizing). Hidden on a wide swing: it is sized
        #    off uncapped 2x ATR, which would exceed the book's size (p45).
        if atr > 0 and not wide_swing:
            shares = int(risk_amount / (2 * atr))
            if shares > 0:
                sizes.append(PositionSize(
                    method="Volatility-Based (ATR)",
                    shares=shares,
                    position_value=round(shares * entry, 2),
                    risk_amount=round(shares * 2 * atr, 2),
                    pct_of_portfolio=round(shares * entry / account_size * 100, 2),
                    description="Sizes position inversely to volatility — "
                                "smaller positions in volatile stocks, larger in calm ones.",
                ))

        # 4. Equal-weight portfolio position
        for n in [10, 15, 20]:
            alloc = account_size / n
            shares = int(alloc / entry) if entry > 0 else 0
            if shares > 0:
                sizes.append(PositionSize(
                    method=f"Equal Weight (1/{n})",
                    shares=shares,
                    position_value=round(shares * entry, 2),
                    risk_amount=round(shares * entry * 0.05, 2),
                    pct_of_portfolio=round(shares * entry / account_size * 100, 2),
                    description=f"Equal allocation assuming {n}-stock portfolio "
                                f"(~{100/n:.1f}% each).",
                ))

        # 5. Half-Kelly (simplified)
        if len(daily_returns) >= 60:
            wins = daily_returns[daily_returns > 0]
            losses = daily_returns[daily_returns < 0]
            if len(wins) > 0 and len(losses) > 0:
                win_rate = len(wins) / len(daily_returns)
                avg_win = float(wins.mean())
                avg_loss = float(abs(losses.mean()))
                if avg_loss > 0:
                    kelly_pct = win_rate - ((1 - win_rate) / (avg_win / avg_loss))
                    kelly_pct = max(0, min(kelly_pct, 0.25))  # cap at 25%
                    half_kelly = kelly_pct / 2                 # half-Kelly is safer
                    shares = int(account_size * half_kelly / entry) if entry > 0 else 0
                    if shares > 0:
                        sizes.append(PositionSize(
                            method="Half-Kelly Criterion",
                            shares=shares,
                            position_value=round(shares * entry, 2),
                            risk_amount=round(shares * entry * avg_loss * 5, 2),
                            pct_of_portfolio=round(half_kelly * 100, 2),
                            description=f"Kelly fraction: {kelly_pct:.1%}, using half-Kelly "
                                        f"({half_kelly:.1%}) for safety. Based on "
                                        f"{len(daily_returns)}-day win rate of {win_rate:.0%}.",
                        ))

        return sizes

    # ----- Risk/Reward -----
    def _compute_risk_reward(
        self,
        entry: float,
        stop_losses: List[StopLossLevel],
        target_prices: Optional[List[float]],
        df: pd.DataFrame,
    ) -> List[RiskRewardScenario]:
        scenarios = []
        primary_stop = next((s for s in stop_losses if s.method == "ATR (2x)"), None)
        if primary_stop is None and stop_losses:
            primary_stop = stop_losses[0]
        if primary_stop is None:
            return scenarios

        risk_pct = primary_stop.distance_pct

        auto_targets = []
        if target_prices:
            auto_targets.extend([(f"Target ${t:.0f}", t) for t in target_prices])
        else:
            for mult in [1.5, 2.0, 3.0]:
                target = entry + (entry - primary_stop.stop_price) * mult
                auto_targets.append((f"{mult:.1f}R Target", target))

        if len(df) >= 50 and "High" in df.columns:
            high_52w = float(df["High"].tail(252).max()) if len(df) >= 252 else float(df["High"].max())
            if high_52w > entry * 1.01:
                auto_targets.append(("52-Week High", high_52w))

        for label, target in auto_targets:
            if target <= entry:
                continue
            reward_pct = (target - entry) / entry * 100
            ratio = reward_pct / risk_pct if risk_pct > 0 else 0
            scenarios.append(RiskRewardScenario(
                label=label,
                target_price=round(target, 2),
                reward_pct=round(reward_pct, 2),
                risk_pct=round(risk_pct, 2),
                ratio=round(ratio, 2),
            ))

        return sorted(scenarios, key=lambda s: s.ratio, reverse=True)

    # ----- Drawdown -----
    @staticmethod
    def _compute_max_drawdown(close: pd.Series) -> float:
        if len(close) < 2:
            return 0.0
        return float((close / close.cummax() - 1.0).min())

    # ----- Sharpe -----
    @staticmethod
    def _compute_sharpe(daily_returns: pd.Series, risk_free_annual: float = RF_ANNUAL) -> Optional[float]:
        if len(daily_returns) < MIN_RETURNS:
            return None
        std_daily = float(daily_returns.std())
        if std_daily == 0:
            return None
        rf_daily = risk_free_annual / 252
        return round((float(daily_returns.mean()) - rf_daily) / std_daily * math.sqrt(252), 2)

    @staticmethod
    def _compute_sortino(daily_returns: pd.Series, risk_free_annual: float = RF_ANNUAL) -> Optional[float]:
        if len(daily_returns) < MIN_RETURNS:
            return None
        rf_daily = risk_free_annual / 252
        excess = daily_returns - rf_daily
        downside = excess[excess < 0]
        if len(downside) == 0:
            return None
        downside_std = float(downside.std())
        if downside_std == 0:
            return None
        return round(float(excess.mean()) / downside_std * math.sqrt(252), 2)

    @staticmethod
    def _compute_calmar(daily_returns: pd.Series, max_drawdown: Optional[float]) -> Optional[float]:
        if not max_drawdown or max_drawdown >= 0 or len(daily_returns) < MIN_RETURNS:
            return None
        annual_return = float(daily_returns.mean()) * 252
        return round(annual_return / abs(max_drawdown), 2)

    # ----- VaR / CVaR -----
    @staticmethod
    def _compute_var(daily_returns: pd.Series, confidence: float = 0.95) -> Optional[float]:
        if len(daily_returns) < MIN_RETURNS:
            return None
        return round(float(np.percentile(daily_returns, (1 - confidence) * 100)), 4)

    @staticmethod
    def _compute_cvar(daily_returns: pd.Series, confidence: float = 0.95) -> Optional[float]:
        if len(daily_returns) < MIN_RETURNS:
            return None
        var = np.percentile(daily_returns, (1 - confidence) * 100)
        tail = daily_returns[daily_returns <= var]
        if len(tail) == 0:
            return None
        return round(float(tail.mean()), 4)
