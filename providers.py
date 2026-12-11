"""Free public-data providers: FRED macro series and a Stooq price fallback.

- fetch_fred_series(series_id): FRED observations as a float Series indexed by
  date. Uses the official API when FRED_API_KEY is set, else FRED's public CSV.
- fallback_history(ticker, period, interval): Tiingo daily adjusted OHLCV, used
  by data_fetcher when yfinance returns nothing. Needs TIINGO_API_KEY; US tickers only.

Neither function raises. Failures return None (FRED) or an empty DataFrame
(Tiingo) and log at debug level, so callers can degrade without crashing.
"""
from __future__ import annotations

import io
import logging
import os
import re
from datetime import date, timedelta
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

_TIMEOUT = 15
_HEADERS = {"User-Agent": "financial-analyst/1.0 (research tool)"}
_PERIOD_DAYS = {"1mo": 31, "3mo": 92, "6mo": 183, "1y": 366, "2y": 731,
                "5y": 1827, "10y": 3653}
_US_TICKER = re.compile(r"^[a-z]{1,5}(-[a-z])?$")  # AAPL, BRK-B


def fetch_fred_series(series_id: str) -> Optional[pd.Series]:
    """Return FRED observations for series_id as a float Series, or None."""
    key = (os.getenv("FRED_API_KEY") or "").strip()
    try:
        if key:
            r = requests.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params={"series_id": series_id, "api_key": key, "file_type": "json"},
                headers=_HEADERS, timeout=_TIMEOUT,
            )
            r.raise_for_status()
            rows = [(o["date"], o["value"]) for o in r.json().get("observations", [])]
            df = pd.DataFrame(rows, columns=["date", "value"])
        else:
            r = requests.get(
                "https://fred.stlouisfed.org/graph/fredgraph.csv",
                params={"id": series_id}, headers=_HEADERS, timeout=_TIMEOUT,
            )
            r.raise_for_status()
            # CSV header is "observation_date,<ID>" (or "DATE,<ID>"); take the first two columns.
            df = pd.read_csv(io.StringIO(r.text)).iloc[:, :2]
            df.columns = ["date", "value"]

        # FRED marks missing observations with "." — coerce to NaN and drop them.
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna(subset=["value"]).copy()
        if df.empty:
            return None
        df.index = pd.to_datetime(df["date"])
        return df["value"].astype(float).rename(series_id)
    except Exception as exc:  # noqa: BLE001 — callers degrade on None
        logger.debug("FRED fetch failed for %s: %s", series_id, exc)
        return None


def _tiingo_symbol(ticker: str) -> Optional[str]:
    """Tiingo symbol for a US ticker (BRK-B -> brk-b). Non-US listings are unsupported."""
    t = (ticker or "").strip().lower()
    return t if _US_TICKER.match(t) else None


def _period_start(period: str) -> Optional[date]:
    """Start date for a yfinance-style period, or None for full history."""
    today = date.today()
    if period == "ytd":
        return date(today.year, 1, 1)
    days = _PERIOD_DAYS.get(period)
    return today - timedelta(days=days) if days else None


def fallback_history(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    """Daily adjusted OHLCV from Tiingo with yfinance-style columns, or an empty DataFrame.

    Needs TIINGO_API_KEY in the environment. Without it, or for unsupported
    tickers and intervals, returns an empty DataFrame and the caller degrades.
    """
    empty = pd.DataFrame()
    key = (os.getenv("TIINGO_API_KEY") or "").strip()
    sym = _tiingo_symbol(ticker)
    if not key or sym is None or interval != "1d":
        return empty
    try:
        params = {"token": key, "resampleFreq": "daily"}
        start = _period_start(period)
        if start:
            params["startDate"] = start.isoformat()
        r = requests.get(f"https://api.tiingo.com/tiingo/daily/{sym}/prices",
                         params=params, headers=_HEADERS, timeout=_TIMEOUT)
        r.raise_for_status()
        rows = r.json()
        if not rows:
            return empty
        raw = pd.DataFrame(rows)
        # Adjusted fields match yfinance's default (auto-adjusted) history.
        df = raw.rename(columns={"adjOpen": "Open", "adjHigh": "High", "adjLow": "Low",
                                 "adjClose": "Close", "adjVolume": "Volume"})
        df = df[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce")
        df.index = pd.to_datetime(raw["date"]).dt.tz_localize(None)
        df.index.name = "Date"
        return df.dropna(subset=["Close"]).sort_index()
    except Exception as exc:  # noqa: BLE001 — callers degrade on empty
        logger.debug("Tiingo fallback failed for %s: %s", ticker, exc)
        return empty
