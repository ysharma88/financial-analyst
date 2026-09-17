"""Commodity signals — oil, gold, copper, nat-gas macro read.

Rebuilt 2026-09-14 to the mcp_server.py interface:
    commodities_signals.get_all_commodity_signals() -> dict

Lazy-imported inside the get_commodity_signals MCP tool (not on the holistic
hot path). Pulls futures proxies via yfinance and returns trend + level reads.
Deterministic — "math decides."
"""

from __future__ import annotations

_COMMODITIES = {
    "crude_oil_wti": "CL=F",
    "brent": "BZ=F",
    "natural_gas": "NG=F",
    "gold": "GC=F",
    "silver": "SI=F",
    "copper": "HG=F",
}


def _read(symbol: str) -> dict:
    import yfinance as yf
    try:
        h = yf.Ticker(symbol).history(period="3mo")["Close"].dropna()
        if len(h) < 20:
            return {"error": "insufficient data"}
        last = float(h.iloc[-1])
        chg_1m = float(h.iloc[-1] / h.iloc[-21] - 1) if len(h) > 21 else 0.0
        chg_3m = float(h.iloc[-1] / h.iloc[0] - 1)
        sma50 = float(h.rolling(50).mean().iloc[-1]) if len(h) >= 50 else last
        trend = "uptrend" if last > sma50 else "downtrend"
        return {
            "price": round(last, 2),
            "change_1m_pct": round(chg_1m * 100, 2),
            "change_3m_pct": round(chg_3m * 100, 2),
            "trend": trend,
        }
    except Exception as e:
        return {"error": str(e)}


def get_all_commodity_signals() -> dict:
    signals = {name: _read(sym) for name, sym in _COMMODITIES.items()}

    # macro interpretation — oil is the inflation/rate wildcard
    oil = signals.get("crude_oil_wti", {})
    notes = []
    if isinstance(oil.get("change_1m_pct"), (int, float)):
        if oil["change_1m_pct"] > 8:
            notes.append("Crude +8%/mo — upside inflation pressure, hawkish for the Fed.")
        elif oil["change_1m_pct"] < -8:
            notes.append("Crude -8%/mo — disinflationary tailwind, dovish-supportive.")
    gold = signals.get("gold", {})
    if isinstance(gold.get("trend"), str) and gold["trend"] == "uptrend":
        notes.append("Gold uptrend — real-rate / haven demand.")

    return {"commodities": signals, "macro_notes": notes}
