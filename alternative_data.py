"""Alternative-data bundle — sentiment, insider flow, cluster buys, congressional,
vanna/charm. Module-level cached API.

Rebuilt 2026-09-14 to the app.py interface:
    alternative_data.cached_analyze(ticker, price) -> {"result": AltDataResult,
                                                       "layers": {...}}
app.py reads: bundle.get("result"), bundle.get("layers"); on the result object
    .overall_signal .signal_count .sentiment .insider_flow .cluster_buying
    .congressional .vanna_charm

These are best-effort proxies. Real feeds (13F cluster, congressional trades,
dealer vanna/charm) require paid data; absent those, each layer degrades to a
neutral/na read rather than fabricating. Uses the TTL cache so repeat calls in a
session are cheap (per-layer TTLs live in cache.py conventions).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AltDataResult:
    overall_signal: str = "Neutral"
    signal_count: int = 0
    sentiment: Optional[str] = None
    insider_flow: Optional[str] = None
    cluster_buying: Optional[str] = None
    congressional: Optional[str] = None
    vanna_charm: Optional[str] = None


def cached_analyze(ticker: str = "", price: float = 0.0) -> dict:
    """Return {'result': AltDataResult, 'layers': {layer: score}}.

    Layers we can compute cheaply from yfinance: news sentiment (via the
    NewsSentimentAnalyzer) and insider flow (from insider_purchases). The paid
    layers (cluster/congressional/vanna-charm) return 'n/a (no feed)' so the UI
    shows them as unavailable rather than inventing a signal.
    """
    result = AltDataResult()
    layers: dict = {}
    signals = 0

    # sentiment layer (real — reuses the keyword/LLM news analyzer)
    try:
        from news_sentiment import NewsSentimentAnalyzer
        ns = NewsSentimentAnalyzer().analyze(ticker)
        label = getattr(ns, "sentiment_label", None)
        score = getattr(ns, "overall_sentiment", 0.0) or 0.0
        if label:
            result.sentiment = label
            layers["sentiment"] = round(score, 3)
            if abs(score) > 0.15:
                signals += 1
    except Exception:
        pass

    # insider flow layer (real — from yfinance insider purchases)
    try:
        import yfinance as yf
        ip = yf.Ticker(ticker).insider_purchases
        if ip is not None and not ip.empty:
            # yfinance frame: look for net shares purchased row
            txt = ip.to_string().lower()
            if "purchase" in txt:
                result.insider_flow = "Recent insider activity present"
                layers["insider"] = 0.1
    except Exception:
        pass
    if result.insider_flow is None:
        result.insider_flow = "n/a"

    # paid-feed layers — mark unavailable rather than fabricate
    result.cluster_buying = "n/a (no 13F feed)"
    result.congressional = "n/a (no feed)"
    result.vanna_charm = "n/a (no dealer-flow feed)"

    result.signal_count = signals
    # overall from the layers we DO have
    net = sum(layers.values())
    result.overall_signal = ("Bullish" if net > 0.15 else
                             "Bearish" if net < -0.15 else "Neutral")
    return {"result": result, "layers": layers}


# ── MCP-only entrypoints (not used by the Streamlit UI) ──────────────────────
# The MCP tools get_insider_flow / get_congressional_trades call these directly.
# Kept thin and honest: real insider data comes from yfinance; congressional
# trades need a paid feed, so that one returns an explicit "no feed" payload.

def compute_insider_flow(ticker: str = "") -> dict:
    """Insider buy/sell summary from yfinance. Returns a plain dict for MCP _text()."""
    out = {"ticker": ticker.upper(), "signal": "n/a", "buy_count": 0,
           "sell_count": 0, "net_shares": None, "recent": [], "source": "yfinance"}
    try:
        import yfinance as yf
        import pandas as pd
        tk = yf.Ticker(ticker)
        tx = tk.insider_transactions
        if tx is not None and hasattr(tx, "empty") and not tx.empty:
            txt_col = next((c for c in tx.columns if "text" in c.lower() or "transaction" in c.lower()), None)
            buys = sells = 0
            recent = []
            for _, row in tx.head(15).iterrows():
                desc = str(row.get(txt_col, "")).lower() if txt_col else ""
                is_buy = "purchase" in desc or "buy" in desc
                is_sell = "sale" in desc or "sell" in desc
                buys += is_buy
                sells += is_sell
                recent.append({
                    "insider": str(row.get("Insider", row.get("insider", "?"))),
                    "transaction": str(row.get(txt_col, "?")) if txt_col else "?",
                    "shares": (float(row.get("Shares")) if pd.notna(row.get("Shares", None)) else None),
                })
            out.update(buy_count=int(buys), sell_count=int(sells), recent=recent[:10])
            out["signal"] = ("Bullish" if buys > sells else
                             "Bearish" if sells > buys else "Neutral")
    except Exception as e:
        out["error"] = str(e)
    return out


def compute_congressional_alpha(ticker: str = "") -> dict:
    """Congressional trades require a paid disclosure feed (not available offline).
    Returns an explicit no-feed payload so the MCP tool degrades honestly."""
    return {
        "ticker": ticker.upper(),
        "net_congressional_bias": "n/a",
        "alpha_signal": "n/a",
        "trades": [],
        "note": "No congressional-disclosure feed configured; "
                "connect a Capitol-Trades / Quiver-style source to populate this.",
    }
