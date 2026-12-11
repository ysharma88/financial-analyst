"""Technical analysis — scores price action into [-1, +1] and derives levels.

Rebuilt 2026-09-14 to the interface app.py/mcp_server.py call:
    TechnicalAnalyzer().analyze(history: pd.DataFrame) -> TechnicalResult
    TechnicalAnalyzer().get_chart_data(history) -> pd.DataFrame (with indicator cols)
Result exposes:
    .overall_score        float -1..+1 (headline)
    .indicators           dict  {label: value}  (rendered generically by app.py)
    .support_resistance   list  of price levels (read by mcp_server + reasoning)

Design: deterministic TA on the OHLCV frame. Trend (SMA stack), momentum (RSI,
MACD), and location (vs 52w range, distance from 200DMA) blend into one score.
No LLM, no network. Best-effort: a short/empty frame degrades to a zero score
rather than raising.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


def _clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


@dataclass
class SRLevel:
    """A support/resistance level. Consumers (app.py chart + table, mcp_server)
    read .price/.kind/.strength; mcp_server serializes via dataclasses.asdict."""
    price: float
    kind: str = "support"       # "support" (below spot) | "resistance" (above spot)
    strength: str = "moderate"  # "strong" | "moderate" | "weak"
    method: str = ""            # short label: how the level was derived (shown in UI)


@dataclass
class TechnicalResult:
    overall_score: float = 0.0
    trend: str = "Neutral"
    indicators: dict = field(default_factory=dict)
    support_resistance: list = field(default_factory=list)
    components: dict = field(default_factory=dict)
    detail: str = ""

    @property
    def category_scores(self) -> dict:
        """Component scores under display names, read by the compare-tab radar in app.py."""
        names = {"trend": "Trend", "momentum": "Momentum", "location": "Price Location"}
        return {names.get(k, k): v for k, v in self.components.items() if v is not None}


class TechnicalAnalyzer:

    def _close(self, history) -> Optional[pd.Series]:
        if history is None or len(history) == 0:
            return None
        try:
            s = history["Close"].dropna()
        except Exception:
            return None
        return s if len(s) >= 2 else None

    # ---- indicator helpers ---------------------------------------------------
    @staticmethod
    def _rsi(close: pd.Series, period: int = 14) -> Optional[float]:
        if len(close) < period + 1:
            return None
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - 100 / (1 + rs)
        v = rsi.iloc[-1]
        return float(v) if pd.notna(v) else None

    @staticmethod
    def _macd_hist(close: pd.Series) -> Optional[float]:
        if len(close) < 35:
            return None
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()
        v = (macd - signal).iloc[-1]
        return float(v) if pd.notna(v) else None

    def analyze(self, history) -> TechnicalResult:
        close = self._close(history)
        if close is None:
            return TechnicalResult(detail="insufficient price history")

        price = float(close.iloc[-1])
        comp: dict = {}
        ind: dict = {}

        sma20 = float(close.rolling(20).mean().iloc[-1]) if len(close) >= 20 else None
        sma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else None
        sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None

        # ---- Trend: SMA stack ------------------------------------------------
        trend_score = 0.0
        n = 0
        if sma50:
            trend_score += 1 if price > sma50 else -1; n += 1
            ind["Price vs 50DMA"] = f"{(price/sma50-1)*100:+.1f}%"
        if sma200:
            trend_score += 1 if price > sma200 else -1; n += 1
            ind["Price vs 200DMA"] = f"{(price/sma200-1)*100:+.1f}%"
        if sma50 and sma200:
            trend_score += 1 if sma50 > sma200 else -1; n += 1   # golden/death cross
        comp["trend"] = _clamp(trend_score / n) if n else 0.0

        # ---- Momentum: RSI + MACD -------------------------------------------
        mom_parts = []
        rsi = self._rsi(close)
        if rsi is not None:
            ind["RSI(14)"] = f"{rsi:.0f}"
            # 50 neutral; >70 overbought (fade), <30 oversold (bounce)
            mom_parts.append(_clamp((rsi - 50) / 25))
        macd_h = self._macd_hist(close)
        if macd_h is not None:
            ind["MACD hist"] = f"{macd_h:+.2f}"
            mom_parts.append(_clamp(macd_h / (price * 0.01)))
        comp["momentum"] = sum(mom_parts) / len(mom_parts) if mom_parts else 0.0

        # ---- Location: 52w range + distance from 200DMA ----------------------
        loc_parts = []
        hi52 = float(close.max())
        lo52 = float(close.min())
        if hi52 > lo52:
            pos = (price - lo52) / (hi52 - lo52)      # 0..1 within range
            ind["52w range pos"] = f"{pos*100:.0f}%"
            # mid-range neutral; near-highs mildly positive (momentum), extreme highs fade
            loc_parts.append(_clamp((pos - 0.5) * 1.6))
        comp["location"] = sum(loc_parts) / len(loc_parts) if loc_parts else 0.0

        # ---- Volatility context (informational) ------------------------------
        rets = close.pct_change().dropna()
        if len(rets) >= 20:
            ann_vol = float(rets.tail(60).std() * np.sqrt(252))
            ind["Ann. vol (60d)"] = f"{ann_vol*100:.0f}%"

        # ---- blend -----------------------------------------------------------
        weights = {"trend": 0.45, "momentum": 0.30, "location": 0.25}
        num = sum(comp[k] * w for k, w in weights.items() if k in comp)
        wsum = sum(w for k, w in weights.items() if k in comp)
        overall = _clamp(num / wsum) if wsum else 0.0

        return TechnicalResult(
            overall_score=round(overall, 3),
            trend=_trend_label(comp.get("trend", 0.0)),
            indicators=ind,
            support_resistance=self._levels(close, price),
            components={k: round(v, 3) for k, v in comp.items()},
            detail=f"trend {comp.get('trend',0):+.2f}, momentum {comp.get('momentum',0):+.2f}",
        )

    def _levels(self, close: pd.Series, price: float) -> list:
        """Swing-based support/resistance as SRLevel objects.

        Kind is decided vs the current price (below → support, above → resistance);
        strength scales with how far the level sits from spot (nearer pivots bind
        harder). Degrades to an empty list on a short/empty frame."""
        levels: list = []
        try:
            window = min(len(close), 120)
            seg = close.tail(window)
            # keep the derivation label alongside each candidate price
            by_price = {
                round(float(seg.min()), 2): "120d low",
                round(float(seg.quantile(0.25)), 2): "lower quartile",
                round(float(seg.quantile(0.75)), 2): "upper quartile",
                round(float(seg.max()), 2): "120d high",
            }
            ref = float(price) if price else float(close.iloc[-1])
            for p in sorted(by_price):
                if ref <= 0:
                    continue
                kind = "support" if p < ref else "resistance"
                dist = abs(p - ref) / ref
                strength = "strong" if dist <= 0.03 else "moderate" if dist <= 0.10 else "weak"
                levels.append(SRLevel(price=p, kind=kind, strength=strength, method=by_price[p]))
        except Exception:
            pass
        return levels

    def get_chart_data(self, history) -> pd.DataFrame:
        """Return the OHLCV frame augmented with indicator columns for plotting."""
        if history is None or len(history) == 0:
            return pd.DataFrame()
        df = history.copy()
        try:
            c = df["Close"]
            df["SMA20"] = c.rolling(20).mean()
            df["SMA50"] = c.rolling(50).mean()
            df["SMA200"] = c.rolling(200).mean()
            delta = c.diff()
            gain = delta.clip(lower=0).rolling(14).mean()
            loss = (-delta.clip(upper=0)).rolling(14).mean()
            df["RSI"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
            ema12 = c.ewm(span=12, adjust=False).mean()
            ema26 = c.ewm(span=26, adjust=False).mean()
            df["MACD"] = ema12 - ema26
            # app's create_price_chart expects these exact column names:
            df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
            df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
            # Bollinger Bands (20, 2σ)
            mid = c.rolling(20).mean()
            std = c.rolling(20).std()
            df["BB_Upper"] = mid + 2 * std
            df["BB_Lower"] = mid - 2 * std
            # Volume moving average
            if "Volume" in df.columns:
                df["Volume_SMA_20"] = df["Volume"].rolling(20).mean()
        except Exception:
            pass
        return df


def _trend_label(s: float) -> str:
    if s > 0.5:
        return "Strong Uptrend"
    if s > 0.1:
        return "Uptrend"
    if s > -0.1:
        return "Neutral"
    if s > -0.5:
        return "Downtrend"
    return "Strong Downtrend"
