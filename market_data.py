"""Unified market-data service — the composable 'refdata' seam.

WHAT THIS IS
------------
Bloomberg's composability comes from *service abstraction*: you call
``//blp/refdata`` for a field and never care which backend served it. This
module is that seam for this app. A caller asks for a **canonical field** (e.g.
``net_income``, ``pe_trailing``, ``cpi``) and the service resolves it across
multiple providers in priority order, returning a normalized value plus
provenance — never raising.

THREE COMPOSABLE SERVICES (mirroring Bloomberg's model)
  * refdata  — snapshot + fundamentals (EDGAR primary, yfinance fallback)
  * history  — OHLCV price history (delegates to the existing providers chain)
  * macro    — economic series (FRED)

Sources are *swappable*: EDGAR (official/audited) is preferred for fundamentals;
yfinance fills fields EDGAR doesn't carry (market cap, forward multiples, betas).
Adding Finnhub/FMP later = one more branch in ``_resolve_field`` — every
downstream tool composes over it unchanged.

The canonical schema (``CANONICAL_FIELDS``) is this platform's ``apiflds`` — the
field registry that makes queries source-agnostic.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ── canonical field registry (the 'apiflds' equivalent) ────────────────────────
# field -> (human label, category, preferred source order)
CANONICAL_FIELDS: dict[str, dict[str, Any]] = {
    # income statement (EDGAR-first: audited)
    "revenue":            {"label": "Revenue (FY)",          "cat": "income",  "src": ["edgar", "yf"]},
    "gross_profit":       {"label": "Gross Profit (FY)",     "cat": "income",  "src": ["edgar"]},
    "operating_income":   {"label": "Operating Income (FY)", "cat": "income",  "src": ["edgar"]},
    "net_income":         {"label": "Net Income (FY)",       "cat": "income",  "src": ["edgar"]},
    "eps_diluted":        {"label": "Diluted EPS (FY)",      "cat": "income",  "src": ["edgar", "yf"]},
    "operating_cashflow": {"label": "Operating Cash Flow",   "cat": "cashflow","src": ["edgar", "yf"]},
    # balance sheet (EDGAR-first)
    "total_assets":       {"label": "Total Assets",          "cat": "balance", "src": ["edgar"]},
    "current_assets":     {"label": "Current Assets",        "cat": "balance", "src": ["edgar"]},
    "total_liabilities":  {"label": "Total Liabilities",     "cat": "balance", "src": ["edgar"]},
    "current_liabilities":{"label": "Current Liabilities",   "cat": "balance", "src": ["edgar"]},
    "stockholders_equity":{"label": "Shareholders Equity",   "cat": "balance", "src": ["edgar"]},
    "cash":               {"label": "Cash & Equivalents",    "cat": "balance", "src": ["edgar", "yf"]},
    "long_term_debt":     {"label": "Long-Term Debt",        "cat": "balance", "src": ["edgar", "yf"]},
    "retained_earnings":  {"label": "Retained Earnings",     "cat": "balance", "src": ["edgar"]},
    # market snapshot (yfinance-only: not in filings)
    "price":              {"label": "Last Price",            "cat": "market",  "src": ["yf"]},
    "market_cap":         {"label": "Market Cap",            "cat": "market",  "src": ["yf", "openbb"]},
    "pe_trailing":        {"label": "P/E (trailing)",        "cat": "market",  "src": ["yf", "openbb"]},
    "pe_forward":         {"label": "P/E (forward)",         "cat": "market",  "src": ["yf"]},
    "pb_ratio":           {"label": "Price/Book",            "cat": "market",  "src": ["yf", "openbb"]},
    "beta":               {"label": "Beta",                  "cat": "market",  "src": ["yf"]},
    "dividend_yield":     {"label": "Dividend Yield",        "cat": "market",  "src": ["yf", "openbb"]},
    "roe":                {"label": "Return on Equity",      "cat": "market",  "src": ["yf", "openbb"]},
    "debt_to_equity":     {"label": "Debt/Equity",           "cat": "market",  "src": ["yf", "openbb"]},
    "free_cashflow":      {"label": "Free Cash Flow",        "cat": "market",  "src": ["yf", "openbb"]},
}

# canonical field -> yfinance get_fundamental_data() key (for the yf branch)
_YF_KEYS = {
    "price": "price", "market_cap": "market_cap", "pe_trailing": "pe_trailing",
    "pe_forward": "pe_forward", "pb_ratio": "pb_ratio", "beta": "beta",
    "dividend_yield": "dividend_yield", "roe": "roe", "debt_to_equity": "debt_to_equity",
    "free_cashflow": "free_cashflow", "cash": "total_cash", "long_term_debt": "total_debt",
    "eps_diluted": "eps_trailing", "operating_cashflow": "operating_cashflow",
    "revenue": None,  # yf has no clean single-value revenue in info; leave to EDGAR
}

# macro series — FRED IDs (the 'ECO' equivalent)
MACRO_SERIES: dict[str, dict[str, str]] = {
    "cpi":            {"id": "CPIAUCSL", "label": "CPI (all urban, SA)"},
    "core_cpi":       {"id": "CPILFESL", "label": "Core CPI"},
    "fed_funds":      {"id": "FEDFUNDS", "label": "Fed Funds Rate"},
    "ust_10y":        {"id": "DGS10",    "label": "10Y Treasury Yield"},
    "ust_2y":         {"id": "DGS2",     "label": "2Y Treasury Yield"},
    "unemployment":   {"id": "UNRATE",   "label": "Unemployment Rate"},
    "payrolls":       {"id": "PAYEMS",   "label": "Nonfarm Payrolls"},
    "hy_oas":         {"id": "BAMLH0A0HYM2", "label": "High-Yield OAS (credit spread)"},
    "real_10y":       {"id": "DFII10",   "label": "10Y Real Yield (TIPS)"},
    "wti":            {"id": "DCOILWTICO","label": "WTI Crude"},
}


# ── internal source adapters ────────────────────────────────────────────────
def _edgar_fundamentals(ticker: str) -> dict[str, Any]:
    try:
        import edgar_provider
        return edgar_provider.get_fundamentals(ticker)
    except ModuleNotFoundError as exc:
        logger.warning("edgar_provider not built: SEC EDGAR fundamentals unavailable for %s (%s)",
                       ticker, exc)
        return {}
    except Exception as exc:
        logger.debug("EDGAR adapter failed for %s: %s", ticker, exc)
        return {}


def _yf_fundamentals(ticker: str) -> dict[str, Any]:
    try:
        import data_fetcher
        return data_fetcher.StockDataFetcher(ticker).get_fundamental_data()
    except Exception as exc:
        logger.debug("yfinance adapter failed for %s: %s", ticker, exc)
        return {}


def _openbb_fundamentals(ticker: str) -> dict[str, Any]:
    # Optional third source — only lights up if the openbb package is installed.
    # A gap-filler behind EDGAR (audited) and yfinance; returns {} when absent.
    try:
        import openbb_provider
        return openbb_provider.get_fundamentals(ticker)
    except Exception as exc:
        logger.debug("openbb adapter failed for %s: %s", ticker, exc)
        return {}


# ── the composable refdata service ───────────────────────────────────────────
class MarketData:
    """Per-ticker refdata handle. Lazily loads each source once, then resolves
    canonical fields across them in the registry's priority order."""

    def __init__(self, ticker: str):
        self.ticker = ticker.upper()
        self._edgar: Optional[dict] = None
        self._yf: Optional[dict] = None
        self._obb: Optional[dict] = None

    def _edgar_data(self) -> dict:
        if self._edgar is None:
            self._edgar = _edgar_fundamentals(self.ticker)
        return self._edgar

    def _yf_data(self) -> dict:
        if self._yf is None:
            self._yf = _yf_fundamentals(self.ticker)
        return self._yf

    def _obb_data(self) -> dict:
        if self._obb is None:
            self._obb = _openbb_fundamentals(self.ticker)
        return self._obb

    def _resolve_field(self, field: str) -> dict[str, Any]:
        """Return {value, source, field} for one canonical field."""
        spec = CANONICAL_FIELDS.get(field)
        if not spec:
            return {"field": field, "value": None, "source": None, "error": "unknown field"}
        for src in spec["src"]:
            if src == "edgar":
                v = self._edgar_data().get(field)
                if v is not None:
                    return {"field": field, "value": v, "source": "sec_edgar"}
            elif src == "yf":
                key = _YF_KEYS.get(field, field)
                if key is None:
                    continue
                v = self._yf_data().get(key)
                if v is not None:
                    return {"field": field, "value": v, "source": "yfinance"}
            elif src == "openbb":
                v = self._obb_data().get(field)
                if v is not None:
                    return {"field": field, "value": v, "source": "openbb"}
        return {"field": field, "value": None, "source": None}

    def get(self, fields: list[str]) -> dict[str, Any]:
        """Resolve a list of canonical fields. Returns {field: {value, source}}."""
        return {f: self._resolve_field(f) for f in fields}

    def snapshot(self) -> dict[str, Any]:
        """A ready-to-use blend: audited EDGAR fundamentals + yfinance market data,
        with per-field provenance. This is the primary refdata product."""
        fields = list(CANONICAL_FIELDS.keys())
        resolved = self.get(fields)
        values = {f: r["value"] for f, r in resolved.items() if r["value"] is not None}
        provenance = {f: r["source"] for f, r in resolved.items() if r["value"] is not None}
        edgar_meta = self._edgar_data().get("_meta", {})
        return {
            "ticker": self.ticker,
            "entity": edgar_meta.get("entity"),
            "fiscal_year": (edgar_meta.get("fields", {}).get("revenue", {}) or {}).get("fy"),
            "values": values,
            "provenance": provenance,
            "source_coverage": {
                "edgar_fields": sum(1 for s in provenance.values() if s == "sec_edgar"),
                "yfinance_fields": sum(1 for s in provenance.values() if s == "yfinance"),
                "openbb_fields": sum(1 for s in provenance.values() if s == "openbb"),
            },
            "note": "Fundamentals prefer audited SEC EDGAR filings; market data from yfinance.",
        }


# ── macro service (the 'ECO' seam) ───────────────────────────────────────────
def get_macro(series: Optional[list[str]] = None, lookback: int = 12) -> dict[str, Any]:
    """Latest values for macro series via FRED (reuses providers.fetch_fred_series).

    series: canonical macro keys (see MACRO_SERIES); default = all.
    lookback: number of most-recent observations to include per series.
    """
    try:
        import providers
    except Exception:
        return {"error": "providers module unavailable"}
    keys = series or list(MACRO_SERIES.keys())
    out = {}
    for k in keys:
        spec = MACRO_SERIES.get(k)
        if not spec:
            out[k] = {"error": "unknown series"}
            continue
        s = providers.fetch_fred_series(spec["id"])
        if s is None or len(s) == 0:
            out[k] = {"label": spec["label"], "id": spec["id"], "latest": None}
            continue
        tail = s.tail(lookback)
        out[k] = {
            "label": spec["label"], "id": spec["id"],
            "latest": round(float(s.iloc[-1]), 4),
            "as_of": str(s.index[-1])[:10],
            "prior": round(float(s.iloc[-2]), 4) if len(s) > 1 else None,
            "series": {str(idx)[:10]: round(float(v), 4) for idx, v in tail.items()},
        }
    return {"source": "fred", "macro": out}


def list_fields(category: Optional[str] = None) -> dict[str, Any]:
    """The field registry — this platform's 'apiflds'. Filter by category."""
    fields = {f: {"label": s["label"], "category": s["cat"], "sources": s["src"]}
              for f, s in CANONICAL_FIELDS.items()
              if category is None or s["cat"] == category}
    return {
        "fields": fields,
        "count": len(fields),
        "categories": sorted({s["cat"] for s in CANONICAL_FIELDS.values()}),
        "macro_series": {k: v["label"] for k, v in MACRO_SERIES.items()},
    }


if __name__ == "__main__":
    import json, sys
    try:  # standalone runs need the FRED key from .env just like the MCP server
        from dotenv import load_dotenv
        load_dotenv(override=True)
    except Exception:
        pass
    cmd = sys.argv[1] if len(sys.argv) > 1 else "snapshot"
    if cmd == "fields":
        print(json.dumps(list_fields(), indent=2))
    elif cmd == "macro":
        print(json.dumps(get_macro(["cpi", "fed_funds", "ust_10y", "hy_oas"]), indent=2))
    else:
        t = sys.argv[2] if len(sys.argv) > 2 else "AAPL"
        print(json.dumps(MarketData(t).snapshot(), indent=2, default=str))
