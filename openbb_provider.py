"""OpenBB provider adapter — an optional third source behind the refdata seam.

WHY THIS EXISTS
---------------
OpenBB (openbb.co) is an open-source financial-data platform that normalizes
dozens of providers (FMP, Polygon, Tiingo, Intrinio, yfinance, …) behind one
Python API. It is the same *seam* idea as this app's market_data.MarketData —
just broader and community-maintained. Rather than write a new connector for
each provider, we can adopt OpenBB *behind* our existing seam as one more
source branch: EDGAR stays first (audited), yfinance next, OpenBB fills gaps.

DESIGN
------
* **Optional.** OpenBB is a heavy dependency, so it is NOT a hard requirement.
  Everything here is lazy-imported; if `openbb` isn't installed, every function
  returns {} / None and the refdata seam simply skips this source. Install to
  enable:  ``pip install openbb``  (or the slim ``openbb-core`` + the specific
  provider extensions you want, e.g. ``openbb-yfinance``).
* **Config-driven provider.** Which upstream OpenBB uses is a config choice, not
  a code change: set OPENBB_PROVIDER (e.g. "fmp", "polygon", "yfinance",
  "intrinio"). Keys for those providers are OpenBB's own concern (set via its
  credential system or provider-specific env vars); we don't manage them here.
* **Canonical output.** Returns the same canonical field names market_data.py
  uses, so MarketData._resolve_field can consume it with zero downstream change.
* **Never raises.** A missing package, missing key, or API error yields {}.

API:
    available() -> bool                      # is openbb importable?
    get_fundamentals(ticker) -> dict         # canonical fields (+ _meta)
    describe() -> dict                       # diagnostics: installed? provider?
"""
from __future__ import annotations

import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)

# canonical field -> how to pull it from an OpenBB metrics/fundamentals row.
# OpenBB's `equity.fundamental.metrics` and `.ratios` expose a wide, fairly
# stable set of attributes; we map the ones that fill gaps EDGAR/yf leave.
# (Kept intentionally small — OpenBB is a *gap-filler* here, not the primary.)
_METRIC_MAP = {
    "market_cap": ("market_cap",),
    "pe_trailing": ("pe_ratio", "price_to_earnings"),
    "pb_ratio": ("pb_ratio", "price_to_book"),
    "ps_ratio": ("ps_ratio", "price_to_sales"),
    "dividend_yield": ("dividend_yield",),
    "roe": ("return_on_equity", "roe"),
    "debt_to_equity": ("debt_to_equity",),
    "free_cashflow": ("free_cash_flow", "fcf"),
}


def available() -> bool:
    """True if the openbb package is importable (installed)."""
    try:
        import openbb  # noqa: F401
        return True
    except Exception:
        return False


def _provider() -> Optional[str]:
    """Configured OpenBB upstream provider, or None to let OpenBB pick its default."""
    p = os.getenv("OPENBB_PROVIDER", "").strip().lower()
    return p or None


def _obb():
    """Return the initialized OpenBB app object, or None. Lazy + best-effort."""
    try:
        from openbb import obb
        return obb
    except Exception as exc:
        logger.debug("openbb import failed: %s", exc)
        return None


def _first_attr(row: Any, names: tuple[str, ...]) -> Optional[float]:
    """Pull the first present, numeric attribute from an OpenBB result row."""
    for n in names:
        v = getattr(row, n, None)
        if v is None and isinstance(row, dict):
            v = row.get(n)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    return None


def get_fundamentals(ticker: str) -> dict[str, Any]:
    """Canonical gap-filler fields for `ticker` via OpenBB. {} if unavailable.

    Returns only the fields OpenBB resolves; the caller (market_data) already
    prefers EDGAR/yfinance and will only consult these where higher-priority
    sources came up empty.
    """
    obb = _obb()
    if obb is None:
        return {}
    provider = _provider()
    try:
        kwargs = {"symbol": ticker.upper()}
        if provider:
            kwargs["provider"] = provider
        resp = obb.equity.fundamental.metrics(**kwargs)
    except Exception as exc:
        logger.debug("openbb metrics(%s) failed: %s", ticker, exc)
        return {}

    rows = getattr(resp, "results", None) or []
    if not rows:
        return {}
    row = rows[0]  # most-recent period

    out: dict[str, Any] = {}
    meta: dict[str, Any] = {}
    for field, attrs in _METRIC_MAP.items():
        v = _first_attr(row, attrs)
        if v is not None:
            out[field] = v
            meta[field] = {"attr": attrs[0]}
    if out:
        out["_meta"] = {"source": "openbb", "provider": provider or "openbb-default",
                        "fields": meta}
    return out


def describe() -> dict[str, Any]:
    """Diagnostics: is OpenBB installed, and which upstream provider is configured."""
    return {
        "installed": available(),
        "configured_provider": _provider(),
        "note": ("Optional gap-filler source. `pip install openbb` to enable; set "
                 "OPENBB_PROVIDER (fmp|polygon|tiingo|yfinance|intrinio|…) to choose "
                 "the upstream. Keys are managed by OpenBB's own credential system. "
                 "The refdata seam prefers audited EDGAR, then yfinance, then this."),
    }


if __name__ == "__main__":
    import json
    import sys
    try:
        from dotenv import load_dotenv
        load_dotenv(override=True)
    except Exception:
        pass
    print(json.dumps(describe(), indent=2))
    if available() and len(sys.argv) > 1:
        print(json.dumps(get_fundamentals(sys.argv[1]), indent=2, default=str))
