"""Options market signals.

Uses yfinance options chains to compute:
- Implied Volatility (IV) vs 30-day realized volatility
- IV term-structure rank (current ATM IV vs the next four expiries' ATM IV range).
  This is NOT a 52-week history: yfinance exposes no historical IV series.
- Put/Call open interest ratio
- Put/Call volume ratio
- Max pain price (where total option holder loss is minimized)
- Nearest expiry chain summary
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


@dataclass
class OptionsResult:
    ticker: str
    # IV metrics
    avg_iv: Optional[float] = None           # weighted avg IV of ATM options
    realized_vol_30d: Optional[float] = None # 30-day historical vol
    iv_premium: Optional[float] = None       # avg_iv - realized_vol (IV - RV spread)
    # Term-structure read, NOT a 52-week history (see module docstring).
    iv_rank: Optional[float] = None          # 0-100: where ATM IV sits in the next-4-expiry IV range
    iv_percentile: Optional[float] = None    # % of those term-structure IVs at or below the current one
    # Put/Call
    put_call_oi_ratio: Optional[float] = None   # total put OI / total call OI
    put_call_vol_ratio: Optional[float] = None  # total put vol / total call vol
    # Max pain
    max_pain_price: Optional[float] = None
    # Nearest expiry info
    nearest_expiry: str = ""
    # OI/volume: None = couldn't read the column; 0 = genuinely zero contracts.
    total_call_oi: Optional[int] = None
    total_put_oi: Optional[int] = None
    total_call_volume: Optional[int] = None
    total_put_volume: Optional[int] = None
    # Chain (top strikes near ATM)
    chain_summary: List[dict] = field(default_factory=list)
    signal: str = "Neutral"   # "Bullish", "Bearish", "Neutral", "High IV", "Low IV"
    summary: str = ""
    error: str = ""


class OptionsAnalyzer:

    def analyze(self, ticker: str, history: pd.DataFrame) -> OptionsResult:
        result = OptionsResult(ticker=ticker.upper())
        try:
            self._run(result, ticker, history)
        except Exception as e:
            result.error = str(e)
            logger.warning("Options analysis failed for %s: %s", ticker, e)
        return result

    def _run(self, result: OptionsResult, ticker: str, history: pd.DataFrame):
        stock = yf.Ticker(ticker)

        # Realized vol from price history
        if history is not None and len(history) >= 30:
            rets = history["Close"].pct_change().dropna()
            result.realized_vol_30d = float(rets.tail(30).std() * math.sqrt(252))

        # Options chain
        expirations = stock.options
        if not expirations:
            result.error = "No options data available"
            return

        result.nearest_expiry = expirations[0]
        chain = stock.option_chain(expirations[0])
        calls = chain.calls
        puts = chain.puts

        if calls.empty and puts.empty:
            result.error = "Empty options chain"
            return

        current_price = None
        if history is not None and len(history) > 0:
            current_price = float(history["Close"].iloc[-1])

        # HONESTY GATE — yfinance frequently returns a "chain" that is structurally
        # present but garbage: all-zero bid/ask, zero open interest everywhere, and
        # impossible implied vols (yfinance's 1e-5 placeholder, or absurd >500% IV).
        # It also returns STALE snapshots when the market is closed: OI persists and
        # only deep-ITM/OTM contracts carry a lingering two-sided quote, whose "IV"
        # is meaningless as an ATM read. Computing avg_iv / a "Sell Premium" signal
        # on either produces a confident number built on nothing. Refuse instead:
        # set .error and bail, so the UI/MCP shows N/A rather than a fabricated read.
        usable, why = self._chain_is_usable(calls, puts, current_price)
        if not usable:
            result.error = f"Options chain unusable ({why}); yfinance data unreliable — treat as N/A"
            return

        # Put/Call OI and Volume — None (not 0) when the column is absent, so a
        # consumer can tell "no OI data" from "genuinely zero open interest".
        result.total_call_oi = int(calls["openInterest"].sum()) if "openInterest" in calls else None
        result.total_put_oi = int(puts["openInterest"].sum()) if "openInterest" in puts else None
        result.total_call_volume = int(calls["volume"].fillna(0).sum()) if "volume" in calls else None
        result.total_put_volume = int(puts["volume"].fillna(0).sum()) if "volume" in puts else None

        if result.total_call_oi and result.total_put_oi is not None:
            result.put_call_oi_ratio = round(result.total_put_oi / result.total_call_oi, 3)
        if result.total_call_volume and result.total_put_volume is not None:
            result.put_call_vol_ratio = round(result.total_put_volume / result.total_call_volume, 3)

        # ATM IV (weighted average of nearest strikes)
        if current_price:
            result.avg_iv = self._compute_atm_iv(calls, puts, current_price)
            result.max_pain_price = self._compute_max_pain(calls, puts)
            result.chain_summary = self._build_chain_summary(calls, puts, current_price)

        # IV term-structure rank: compare to the next expiries (up to 4 for speed).
        # This is a spread across expiries, not a history of this contract's IV.
        if result.avg_iv:
            iv_history = [result.avg_iv]
            for exp in expirations[1:5]:
                try:
                    ch = stock.option_chain(exp)
                    if current_price:
                        iv = self._compute_atm_iv(ch.calls, ch.puts, current_price)
                        if iv:
                            iv_history.append(iv)
                except Exception:
                    pass
            if len(iv_history) >= 2:
                iv_min, iv_max = min(iv_history), max(iv_history)
                if iv_max > iv_min:
                    result.iv_rank = round((result.avg_iv - iv_min) / (iv_max - iv_min) * 100, 1)
                result.iv_percentile = round(
                    sum(1 for v in iv_history if v <= result.avg_iv) / len(iv_history) * 100, 1
                )

        if result.avg_iv and result.realized_vol_30d:
            result.iv_premium = round(result.avg_iv - result.realized_vol_30d, 4)

        result.signal = self._derive_signal(result)
        result.summary = self._build_summary(result)

    # Minimum evidence a chain must show to be trusted at all. yfinance garbage
    # trips at least one of these; a real chain clears all three.
    _MIN_REAL_CONTRACTS = 4       # rows with a plausible IV AND a live two-sided quote
    _IV_FLOOR = 0.01              # 1% — below this is a placeholder, not a real quote
    _IV_CEIL = 3.0                # 300% — above this is nonsense for a listed equity name
    _ATM_BAND = 0.15              # near-the-money = strike within ±15% of spot. Deep
                                  # ITM/OTM contracts that happen to carry a stale
                                  # two-sided quote are NOT a valid ATM IV read.

    def _chain_is_usable(self, calls: pd.DataFrame, puts: pd.DataFrame,
                         price: Optional[float] = None) -> tuple[bool, str]:
        """Reject structurally-present-but-garbage OR stale yfinance chains.

        Returns (usable, reason_if_not). A chain is usable only if it has at least
        _MIN_REAL_CONTRACTS rows carrying a plausible IV (within [_IV_FLOOR,_IV_CEIL])
        together with LIVE liquidity evidence.

        Liquidity test note (DATA-1 hardening): 'volume>0' alone is NOT sufficient —
        when the market is closed/pre-open, yfinance returns a stale snapshot where
        bid=ask=0 (no live quotes) but the prior session's volume is carried over,
        and impliedVolatility is filled with placeholders (1e-5, 0.03126, 0.125...).
        That stale-but-populated chain slipped the old volume-based test and produced
        a confident sub-1% ATM IV built on dead quotes. Real liquidity = a live
        two-sided quote (bid>0 AND ask>0) OR genuine resting open interest (oi>0);
        stale carried-over volume is deliberately excluded."""
        try:
            both = pd.concat([calls, puts], ignore_index=True)
        except Exception:
            return False, "chain concat failed"
        if "impliedVolatility" not in both.columns:
            return False, "no impliedVolatility column"

        iv = pd.to_numeric(both["impliedVolatility"], errors="coerce")
        plausible_iv = iv.between(self._IV_FLOOR, self._IV_CEIL)

        bid = pd.to_numeric(both["bid"], errors="coerce").fillna(0) if "bid" in both.columns else pd.Series(0, index=both.index)
        ask = pd.to_numeric(both["ask"], errors="coerce").fillna(0) if "ask" in both.columns else pd.Series(0, index=both.index)
        # LIVE two-sided quote only. Open interest is deliberately NOT a fallback:
        # OI persists from the prior session, so 'oi>0 with bid=ask=0' is precisely
        # the closed-market stale state we must reject. A genuinely live option —
        # even a thin small-cap mid-session — carries bid>0 AND ask>0. If nothing
        # is two-sided, the market is closed/pre-open and any IV read is stale.
        has_live_quote = (bid > 0) & (ask > 0)

        # NEAR-THE-MONEY requirement: an ATM IV read needs live quotes actually near
        # spot. When the market's closed, the only lingering two-sided quotes are
        # often deep ITM/OTM (e.g. TSLA strikes 44% above spot with 450% "IV").
        # Require the trusted rows to sit within ±_ATM_BAND of spot.
        near_money = pd.Series(True, index=both.index)
        if price and "strike" in both.columns:
            strike = pd.to_numeric(both["strike"], errors="coerce")
            near_money = (strike.sub(price).abs() / price) <= self._ATM_BAND

        real_rows = int((plausible_iv & has_live_quote & near_money).sum())
        if real_rows < self._MIN_REAL_CONTRACTS:
            return False, (f"only {real_rows} near-the-money contracts with plausible IV + a live "
                           f"two-sided quote (need {self._MIN_REAL_CONTRACTS}); chain stale/closed — treat as N/A")
        return True, ""

    def _compute_atm_iv(self, calls: pd.DataFrame, puts: pd.DataFrame, price: float) -> Optional[float]:
        all_options = pd.concat([calls, puts], ignore_index=True)
        if "impliedVolatility" not in all_options.columns or "strike" not in all_options.columns:
            return None
        all_options = all_options.dropna(subset=["impliedVolatility", "strike"]).copy()
        # Trust the SAME rows the usability gate trusts: a plausible IV AND a live
        # two-sided quote. Filtering only 'IV>0' let yfinance placeholders (1e-5,
        # 0.03126, 0.125) dominate the ATM average and produce sub-1% "IV". Averaging
        # only live-quoted, plausible-IV strikes keeps the number honest.
        iv = pd.to_numeric(all_options["impliedVolatility"], errors="coerce")
        bid = pd.to_numeric(all_options["bid"], errors="coerce").fillna(0) if "bid" in all_options.columns else 0
        ask = pd.to_numeric(all_options["ask"], errors="coerce").fillna(0) if "ask" in all_options.columns else 0
        strike = pd.to_numeric(all_options["strike"], errors="coerce")
        near_money = (strike.sub(price).abs() / price) <= self._ATM_BAND
        trusted = all_options[iv.between(self._IV_FLOOR, self._IV_CEIL) & (bid > 0) & (ask > 0) & near_money]
        if trusted.empty:
            return None
        trusted = trusted.copy()
        trusted["dist"] = abs(trusted["strike"] - price)
        near = trusted.nsmallest(6, "dist")
        weights = 1 / (near["dist"] + 0.01)
        return round(float((near["impliedVolatility"] * weights).sum() / weights.sum()), 4)

    def _compute_max_pain(self, calls: pd.DataFrame, puts: pd.DataFrame) -> Optional[float]:
        """Max pain = strike where total dollar loss for option buyers is maximized."""
        try:
            strikes = sorted(set(calls["strike"].tolist() + puts["strike"].tolist()))
            if not strikes:
                return None
            pain = {}
            for s in strikes:
                call_pain = sum(
                    max(0, s - row["strike"]) * row.get("openInterest", 0)
                    for _, row in calls.iterrows()
                    if row.get("openInterest") and row["openInterest"] > 0
                )
                put_pain = sum(
                    max(0, row["strike"] - s) * row.get("openInterest", 0)
                    for _, row in puts.iterrows()
                    if row.get("openInterest") and row["openInterest"] > 0
                )
                pain[s] = call_pain + put_pain
            return min(pain, key=pain.get)
        except Exception:
            return None

    def _build_chain_summary(self, calls: pd.DataFrame, puts: pd.DataFrame, price: float) -> List[dict]:
        summary = []
        try:
            all_strikes = sorted(set(calls["strike"].tolist() + puts["strike"].tolist()))
            near = sorted(all_strikes, key=lambda s: abs(s - price))[:10]
            near_sorted = sorted(near)
            for strike in near_sorted:
                call_row = calls[calls["strike"] == strike]
                put_row = puts[puts["strike"] == strike]
                summary.append({
                    "strike": strike,
                    "call_iv": round(float(call_row["impliedVolatility"].iloc[0]), 4) if not call_row.empty and "impliedVolatility" in call_row else None,
                    "put_iv": round(float(put_row["impliedVolatility"].iloc[0]), 4) if not put_row.empty and "impliedVolatility" in put_row else None,
                    "call_oi": int(call_row["openInterest"].iloc[0]) if not call_row.empty and "openInterest" in call_row else 0,
                    "put_oi": int(put_row["openInterest"].iloc[0]) if not put_row.empty and "openInterest" in put_row else 0,
                    "call_vol": int(call_row["volume"].fillna(0).iloc[0]) if not call_row.empty and "volume" in call_row else 0,
                    "put_vol": int(put_row["volume"].fillna(0).iloc[0]) if not put_row.empty and "volume" in put_row else 0,
                    "itm": strike < price,
                })
        except Exception as e:
            logger.debug("Chain summary failed: %s", e)
        return summary

    # The "rich vs cheap" verdict is driven by IV *relative to realized vol*, NOT by
    # the absolute IV level or its term-structure rank. Selling premium only has an
    # edge when implied > realized (you're paid more than the stock actually moves).
    # A high absolute IV that still sits BELOW realized vol is not "sell premium".
    _RICH_THRESH = 0.03   # IV at least 3pp above RV → genuinely expensive
    _CHEAP_THRESH = -0.03  # IV at least 3pp below RV → genuinely cheap

    def _derive_signal(self, r: OptionsResult) -> str:
        # 1) Volatility verdict — prefer IV vs realized vol (iv_premium); the level/rank
        #    is only a fallback when we have no realized-vol to compare against.
        vol_label = None
        if r.iv_premium is not None:
            if r.iv_premium >= self._RICH_THRESH:
                vol_label = "Options Rich · Sell Premium"
            elif r.iv_premium <= self._CHEAP_THRESH:
                vol_label = "Options Cheap · Buy Options"
            else:
                vol_label = "Vol Fairly Priced"
        elif r.iv_rank is not None:
            # No RV available — fall back to where ATM IV sits across the near expiries,
            # labelled as a term-structure read, not a rich/cheap edge.
            if r.iv_rank > 70:
                vol_label = "IV High vs Term Structure"
            elif r.iv_rank < 30:
                vol_label = "IV Low vs Term Structure"

        # 2) Directional lean from Put/Call open interest (secondary tag).
        dir_label = None
        if r.put_call_oi_ratio:
            if r.put_call_oi_ratio > 1.3:
                dir_label = "Bearish (Heavy Put OI)"
            elif r.put_call_oi_ratio < 0.7:
                dir_label = "Bullish (Heavy Call OI)"

        if vol_label and dir_label:
            return f"{vol_label} · {dir_label}"
        return vol_label or dir_label or "Neutral"

    def _build_summary(self, r: OptionsResult) -> str:
        parts = []
        if r.avg_iv:
            parts.append(f"ATM IV: {r.avg_iv:.1%}")
        if r.realized_vol_30d:
            parts.append(f"30d RV: {r.realized_vol_30d:.1%}")
        if r.iv_premium is not None:
            sign = "rich" if r.iv_premium > 0 else "cheap"
            parts.append(f"IV {sign} by {abs(r.iv_premium):.1%}")
        if r.put_call_oi_ratio:
            parts.append(f"P/C OI: {r.put_call_oi_ratio:.2f}")
        if r.max_pain_price:
            parts.append(f"Max Pain: ${r.max_pain_price:.2f}")
        return " · ".join(parts)
