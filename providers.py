"""Alternative price-data providers used as fallbacks when yfinance fails.

WHY THIS EXISTS
---------------
The whole app funnels through a single unofficial source (yfinance / Yahoo).
When Yahoo rate-limits, changes a field, or has an outage, price history comes
back empty and every downstream score silently degrades. This module adds a
second, independent source so a single-provider failure is no longer fatal.

The first fallback is **Stooq** — free, no API key, daily OHLCV via a simple
CSV endpoint. The parsing logic is split from the network call so it can be
unit-tested offline. New providers (FMP, Polygon, Tiingo, …) can slot in behind
the same ``PriceProvider`` seam later.
"""

from __future__ import annotations

import io
import json
import logging
import os
from datetime import date, datetime, timedelta
from typing import Optional, Protocol
from urllib.parse import quote
from urllib.request import Request, urlopen

import pandas as pd

logger = logging.getLogger(__name__)

_OHLCV = ["Open", "High", "Low", "Close", "Volume"]

# yfinance period string -> approximate lookback in days. 'max' / unknown -> None.
_PERIOD_DAYS = {
    "1d": 1, "5d": 5, "1mo": 30, "3mo": 91, "6mo": 182,
    "1y": 365, "2y": 730, "5y": 1825, "10y": 3650,
}

# yfinance interval -> Stooq interval code. Intraday is unsupported by the
# daily CSV endpoint, so those map to None and the fallback is skipped.
_INTERVAL_MAP = {"1d": "d", "1wk": "w", "1mo": "m"}

# A handful of common index symbols that differ between Yahoo and Stooq.
_INDEX_SYMBOLS = {
    "^GSPC": "^spx",
    "^DJI": "^dji",
    "^IXIC": "^ndq",
    "^RUT": "^rut",
    "^VIX": "^vix",
}


class PriceProvider(Protocol):
    """Seam for a price-history source. Return an empty frame on failure."""

    def get_history(self, ticker: str, period: str, interval: str) -> pd.DataFrame: ...


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested offline)
# ---------------------------------------------------------------------------

def period_start(period: str, today: Optional[date] = None) -> Optional[date]:
    """Earliest date to keep for a yfinance-style period string.

    Returns None for 'max' or unrecognised periods (meaning: keep everything).
    """
    today = today or date.today()
    if not period:
        return None
    p = period.lower()
    if p == "ytd":
        return date(today.year, 1, 1)
    if p == "max":
        return None
    days = _PERIOD_DAYS.get(p)
    if days is None:
        return None
    return today - timedelta(days=days)


def stooq_symbol(ticker: str) -> str:
    """Map a Yahoo ticker to its Stooq equivalent.

    US equities take a ``.us`` suffix; a few indices are remapped explicitly.
    """
    t = ticker.strip()
    if t.upper() in _INDEX_SYMBOLS:
        return _INDEX_SYMBOLS[t.upper()]
    if t.startswith("^"):
        return t.lower()  # best effort for other indices
    if "." in t:
        return t.lower()  # already suffixed (e.g. foreign listings)
    return f"{t.lower()}.us"


def stooq_interval(interval: str) -> Optional[str]:
    return _INTERVAL_MAP.get((interval or "1d").lower())


def parse_stooq_csv(text: str, start: Optional[date] = None) -> pd.DataFrame:
    """Parse a Stooq CSV payload into a yfinance-shaped OHLCV frame.

    The returned frame has a tz-naive ``DatetimeIndex`` and
    Open/High/Low/Close/Volume columns, matching what downstream analyzers
    expect from ``yfinance.Ticker.history``. Returns an empty frame if the
    payload is not valid data (e.g. Stooq's "N/A" body for an unknown symbol).
    """
    if not text:
        return pd.DataFrame()
    first_line = text.splitlines()[0] if text.splitlines() else ""
    # Stooq now sometimes serves a JS bot-challenge HTML page instead of CSV
    # (IP-based). Detect it so the caller logs a clear reason rather than a
    # confusing parse failure.
    if first_line.lstrip().startswith("<") or "requires JavaScript" in text:
        logger.warning("Stooq returned a bot-challenge page, not CSV — "
                       "fallback unavailable from this network/IP.")
        return pd.DataFrame()
    if "Date" not in first_line:
        return pd.DataFrame()
    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception:
        return pd.DataFrame()
    if df.empty or "Date" not in df.columns or "Close" not in df.columns:
        return pd.DataFrame()

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()

    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[keep]
    # Coerce numerics; drop rows with no close.
    for c in keep:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Close"])

    return _finalize_frame(df, start)


def _finalize_frame(df: pd.DataFrame, start: Optional[date]) -> pd.DataFrame:
    """Coerce to numeric OHLCV, sort ascending, drop no-close rows, trim by start."""
    if df is None or df.empty:
        return pd.DataFrame()
    keep = [c for c in _OHLCV if c in df.columns]
    df = df[keep].copy()
    for c in keep:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Close"]).sort_index()
    if start is not None and not df.empty:
        df = df[df.index >= pd.Timestamp(start)]
    return df


def parse_alphavantage_csv(text: str, start: Optional[date] = None) -> pd.DataFrame:
    """Parse Alpha Vantage TIME_SERIES_DAILY CSV (datatype=csv) into OHLCV.

    Columns arrive as timestamp,open,high,low,close,volume (newest first).
    """
    if not text or "timestamp" not in text.splitlines()[0]:
        return pd.DataFrame()
    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception:
        return pd.DataFrame()
    if df.empty or "timestamp" not in df.columns:
        return pd.DataFrame()
    df = df.rename(columns={
        "timestamp": "Date", "open": "Open", "high": "High",
        "low": "Low", "close": "Close", "volume": "Volume",
    })
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date")
    return _finalize_frame(df, start)


def parse_fmp_json(payload, start: Optional[date] = None) -> pd.DataFrame:
    """Parse FMP historical-price-full JSON into OHLCV.

    Accepts the raw JSON string or an already-decoded dict/list. Expects a
    ``historical`` list of {date, open, high, low, close, volume} records.
    """
    if isinstance(payload, (str, bytes)):
        try:
            payload = json.loads(payload)
        except Exception:
            return pd.DataFrame()
    if isinstance(payload, dict):
        records = payload.get("historical", [])
    elif isinstance(payload, list):
        records = payload
    else:
        records = []
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    if "date" not in df.columns:
        return pd.DataFrame()
    df = df.rename(columns={
        "date": "Date", "open": "Open", "high": "High",
        "low": "Low", "close": "Close", "volume": "Volume",
    })
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date")
    return _finalize_frame(df, start)


# ---------------------------------------------------------------------------
# Stooq provider (network)
# ---------------------------------------------------------------------------

_STOOQ_URL = "https://stooq.com/q/d/l/?s={symbol}&i={interval}"


def fetch_stooq_history(
    ticker: str,
    period: str = "1y",
    interval: str = "1d",
    timeout: int = 10,
) -> pd.DataFrame:
    """Fetch daily/weekly/monthly OHLCV from Stooq. Empty frame on any failure."""
    ivl = stooq_interval(interval)
    if ivl is None:
        logger.debug("Stooq fallback skipped: unsupported interval %s", interval)
        return pd.DataFrame()

    symbol = stooq_symbol(ticker)
    url = _STOOQ_URL.format(symbol=symbol, interval=ivl)
    try:
        req = Request(url, headers={"User-Agent": "financial-analyst/1.0"})
        with urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https host
            text = resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        logger.warning("Stooq fetch failed (%s): %s", symbol, exc)
        return pd.DataFrame()

    df = parse_stooq_csv(text, start=period_start(period))
    if df.empty:
        logger.debug("Stooq returned no usable rows for %s", symbol)
    return df


class StooqProvider:
    """PriceProvider adapter around :func:`fetch_stooq_history`."""

    name = "stooq"

    def get_history(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        return fetch_stooq_history(ticker, period, interval)


# ---------------------------------------------------------------------------
# Alpha Vantage provider (network, keyed)
# ---------------------------------------------------------------------------

_AV_URL = ("https://www.alphavantage.co/query?function=TIME_SERIES_DAILY"
           "&symbol={symbol}&outputsize=full&datatype=csv&apikey={key}")


def _http_get(url: str, timeout: int = 15) -> Optional[str]:
    try:
        req = Request(url, headers={"User-Agent": "financial-analyst/1.0"})
        with urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https hosts
            return resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        logger.warning("HTTP GET failed: %s", exc)
        return None


def fetch_alphavantage_history(ticker: str, period: str = "1y",
                               interval: str = "1d", timeout: int = 15) -> pd.DataFrame:
    """Fetch daily OHLCV from Alpha Vantage. Requires ALPHAVANTAGE_API_KEY."""
    if stooq_interval(interval) != "d":  # only daily supported here
        return pd.DataFrame()
    key = os.environ.get("ALPHAVANTAGE_API_KEY")
    if not key:
        return pd.DataFrame()
    text = _http_get(_AV_URL.format(symbol=quote(ticker.upper()), key=key), timeout)
    if not text:
        return pd.DataFrame()
    if "Error Message" in text or "Note" in text.splitlines()[0:1]:
        logger.warning("Alpha Vantage: rate-limited or bad symbol for %s", ticker)
        return pd.DataFrame()
    return parse_alphavantage_csv(text, start=period_start(period))


class AlphaVantageProvider:
    name = "alphavantage"

    def get_history(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        return fetch_alphavantage_history(ticker, period, interval)


# ---------------------------------------------------------------------------
# Financial Modeling Prep provider (network, keyed)
# ---------------------------------------------------------------------------

_FMP_URL = ("https://financialmodelingprep.com/api/v3/historical-price-full/"
            "{symbol}?apikey={key}")


def fetch_fmp_history(ticker: str, period: str = "1y",
                      interval: str = "1d", timeout: int = 15) -> pd.DataFrame:
    """Fetch daily OHLCV from Financial Modeling Prep. Requires FMP_API_KEY."""
    if stooq_interval(interval) != "d":
        return pd.DataFrame()
    key = os.environ.get("FMP_API_KEY")
    if not key:
        return pd.DataFrame()
    text = _http_get(_FMP_URL.format(symbol=quote(ticker.upper()), key=key), timeout)
    if not text:
        return pd.DataFrame()
    return parse_fmp_json(text, start=period_start(period))


class FMPProvider:
    name = "fmp"

    def get_history(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        return fetch_fmp_history(ticker, period, interval)


# ---------------------------------------------------------------------------
# Fallback chain
# ---------------------------------------------------------------------------

def _default_providers() -> list[PriceProvider]:
    """Ordered list of fallback providers to try after yfinance.

    Keyed providers (more reliable, incl. on datacenter IPs) come first when
    their API keys are configured; Stooq (free, no key) is the last-resort
    fallback. Set ``ALPHAVANTAGE_API_KEY`` / ``FMP_API_KEY`` to enable the
    keyed sources — recommended for production deployments where yfinance and
    Stooq are frequently rate-limited or IP-blocked.
    """
    chain: list[PriceProvider] = []
    if os.environ.get("ALPHAVANTAGE_API_KEY"):
        chain.append(AlphaVantageProvider())
    if os.environ.get("FMP_API_KEY"):
        chain.append(FMPProvider())
    chain.append(StooqProvider())
    return chain


def fallback_history(
    ticker: str,
    period: str = "1y",
    interval: str = "1d",
    chain: Optional[list[PriceProvider]] = None,
) -> pd.DataFrame:
    """Try each fallback provider in order; return the first non-empty frame."""
    for provider in (chain if chain is not None else _default_providers()):
        try:
            df = provider.get_history(ticker, period, interval)
        except Exception as exc:
            logger.warning("Provider %s failed for %s: %s",
                           getattr(provider, "name", provider), ticker, exc)
            continue
        if df is not None and len(df) > 0:
            logger.info("Fallback provider %s served %d rows for %s",
                        getattr(provider, "name", provider), len(df), ticker)
            return df
    return pd.DataFrame()
