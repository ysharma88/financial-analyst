"""SQLite-backed cache for yfinance and alternative data.

Two cache tiers:
  - Daily cache  (original): keyed by (ticker, data_type), invalidated on date change.
  - TTL cache    (new):       keyed by (ticker, data_type), invalidated after N seconds.
    Stores a Unix timestamp alongside the payload so each layer can have its own TTL.
    Also exposes get_age_seconds() so the UI can render staleness badges.

Payloads are stored as type-tagged JSON (see _enc / _dec), never as executable
object streams, so reading a cache file cannot run code. Only dataclasses defined
in this project's own modules are rebuilt, and only from modules that are already
loaded in the process: reading the cache never imports anything. Values that cannot
be encoded are skipped with a warning rather than cached. Rows written in the old
binary format fail to decode and read as a miss; they are replaced on the next write.
"""

from __future__ import annotations

import base64
import builtins
import dataclasses
import json
import logging
import math
import os
import sqlite3
import sys
import time
from datetime import date, datetime
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_ROOT = os.path.dirname(os.path.abspath(__file__))
_DB_PATH = os.path.join(os.path.dirname(__file__), "cache", "yfinance_cache.db")
_TAG = "__t"   # type-tag key on every encoded non-primitive value


# ---------------------------------------------------------------------------
# Type-tagged JSON codec
# ---------------------------------------------------------------------------

def _is_project_module(mod) -> bool:
    """True when a loaded module's source file lives in this project directory."""
    path = getattr(mod, "__file__", None) or ""
    return bool(path) and os.path.dirname(os.path.abspath(path)) == _ROOT


def _tz_name(tz) -> Optional[str]:
    return None if tz is None else str(tz)


def _enc_index(idx) -> dict:
    if isinstance(idx, pd.MultiIndex):
        raise TypeError("MultiIndex is not cacheable")
    if isinstance(idx, pd.DatetimeIndex):
        # Exact UTC nanoseconds plus the zone name: a tz-aware index spanning a DST
        # change cannot be rebuilt from per-element offsets.
        return {_TAG: "dtindex", "ns": [int(x) for x in idx.asi8],
                "tz": _tz_name(idx.tz), "unit": idx.unit, "name": _enc(idx.name)}
    if isinstance(idx, pd.Index):
        return {_TAG: "index", "v": [_enc(x) for x in idx], "name": _enc(idx.name)}
    raise TypeError(f"unsupported index {type(idx).__name__}")


def _enc_values(s: pd.Series) -> dict:
    """Column values with the numpy dtype kept for numeric columns (so int stays int)."""
    numeric = isinstance(s.dtype, np.dtype) and s.dtype.kind in "biuf"
    return {"v": _enc(s.tolist()), "dt": str(s.dtype) if numeric else None}


def _dec_values(meta: dict):
    vals = _dec(meta["v"])
    if meta["dt"]:
        return np.array(vals, dtype=meta["dt"])
    return pd.array(vals)


def _enc(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if obj is pd.NaT:
        return {_TAG: "nat"}
    if isinstance(obj, pd.Timestamp):
        return {_TAG: "ts", "ns": int(obj.value), "tz": _tz_name(obj.tz), "unit": obj.unit}
    if isinstance(obj, datetime):
        return {_TAG: "dt", "v": obj.isoformat()}
    if isinstance(obj, date):
        return {_TAG: "date", "v": obj.isoformat()}
    if isinstance(obj, np.generic):
        obj = obj.item()                      # numpy scalar -> python scalar
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        return {_TAG: "float", "v": repr(obj)}   # nan / inf / -inf
    if isinstance(obj, complex):
        return {_TAG: "complex", "v": [_enc(obj.real), _enc(obj.imag)]}
    if isinstance(obj, (bytes, bytearray)):
        return {_TAG: "bytes", "v": base64.b64encode(bytes(obj)).decode("ascii")}
    if isinstance(obj, list):
        return [_enc(x) for x in obj]
    if isinstance(obj, tuple):
        return {_TAG: "tuple", "v": [_enc(x) for x in obj]}
    if isinstance(obj, (builtins.set, frozenset)):
        tag = "frozenset" if isinstance(obj, frozenset) else "set"
        return {_TAG: tag, "v": [_enc(x) for x in obj]}
    if isinstance(obj, dict):
        return {_TAG: "dict", "v": [[_enc(k), _enc(v)] for k, v in obj.items()]}
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind not in "biuf":
            raise TypeError(f"unsupported ndarray dtype {obj.dtype}")
        return {_TAG: "ndarray", "dtype": str(obj.dtype), "shape": list(obj.shape),
                "v": _enc(obj.ravel().tolist())}
    if isinstance(obj, pd.Series):
        return {_TAG: "series", "name": _enc(obj.name), "index": _enc_index(obj.index),
                "col": _enc_values(obj)}
    if isinstance(obj, pd.DataFrame):
        return {_TAG: "frame", "columns": _enc_index(obj.columns),
                "index": _enc_index(obj.index),
                "cols": [_enc_values(obj.iloc[:, i]) for i in range(obj.shape[1])]}
    if isinstance(obj, pd.Index):
        return _enc_index(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        cls = type(obj)
        mod = sys.modules.get(cls.__module__)
        if mod is None or not _is_project_module(mod) or "." in cls.__qualname__:
            raise TypeError(f"{cls.__qualname__} is not a project dataclass")
        return {_TAG: "dc", "cls": f"{cls.__module__}:{cls.__qualname__}",
                "fields": {f.name: _enc(getattr(obj, f.name)) for f in dataclasses.fields(obj)}}
    raise TypeError(f"cannot cache {type(obj).__module__}.{type(obj).__qualname__}")


def _dec(obj: Any) -> Any:
    if isinstance(obj, list):
        return [_dec(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    tag = obj.get(_TAG)
    if tag == "nat":
        return pd.NaT
    if tag == "ts":
        if obj["tz"] is None:
            ts = pd.Timestamp(obj["ns"])
        else:
            ts = pd.Timestamp(obj["ns"], tz="UTC").tz_convert(obj["tz"])
        return ts.as_unit(obj.get("unit", "ns"))
    if tag == "dt":
        return datetime.fromisoformat(obj["v"])
    if tag == "date":
        return date.fromisoformat(obj["v"])
    if tag == "float":
        return float(obj["v"])
    if tag == "complex":
        re, im = _dec(obj["v"])
        return complex(re, im)
    if tag == "bytes":
        return base64.b64decode(obj["v"])
    if tag == "tuple":
        return tuple(_dec(x) for x in obj["v"])
    if tag == "set":
        return {_dec(x) for x in obj["v"]}
    if tag == "frozenset":
        return frozenset(_dec(x) for x in obj["v"])
    if tag == "dict":
        return {_dec(k): _dec(v) for k, v in obj["v"]}
    if tag == "ndarray":
        return np.array(_dec(obj["v"]), dtype=obj["dtype"]).reshape(obj["shape"])
    if tag == "index":
        return pd.Index(_dec(obj["v"]), name=_dec(obj["name"]))
    if tag == "dtindex":
        # asi8 is in the index's own resolution (obj["unit"]), not always nanoseconds.
        raw = np.array(obj["ns"], dtype="int64")
        unit = obj.get("unit", "ns")
        if obj["tz"] is None:
            idx = pd.DatetimeIndex(pd.to_datetime(raw, unit=unit))
        else:
            idx = pd.DatetimeIndex(pd.to_datetime(raw, unit=unit, utc=True)).tz_convert(obj["tz"])
        return idx.as_unit(unit).rename(_dec(obj["name"]))
    if tag == "series":
        return pd.Series(_dec_values(obj["col"]), index=_dec(obj["index"]), name=_dec(obj["name"]))
    if tag == "frame":
        index = _dec(obj["index"])
        out = pd.DataFrame({i: _dec_values(m) for i, m in enumerate(obj["cols"])}, index=index)
        out.columns = _dec(obj["columns"])
        return out
    if tag == "dc":
        mod_name, _, qual = str(obj["cls"]).partition(":")
        # Never import here: only a class from a module this process already loaded.
        mod = sys.modules.get(mod_name)
        if not qual or "." in qual or mod is None or not _is_project_module(mod):
            raise ValueError(f"refusing to rebuild {obj['cls']!r}")
        cls = getattr(mod, qual, None)
        if not (isinstance(cls, type) and dataclasses.is_dataclass(cls)):
            raise ValueError(f"{obj['cls']!r} is not a dataclass")
        known = {f.name for f in dataclasses.fields(cls)}
        if builtins.set(obj["fields"]) - known:
            raise ValueError(f"unknown fields for {obj['cls']!r}")
        inst = cls.__new__(cls)
        for name, val in obj["fields"].items():
            object.__setattr__(inst, name, _dec(val))
        return inst
    if tag is None and obj:
        raise ValueError("untagged object in cache payload")
    raise ValueError(f"unknown cache tag {tag!r}")


def _dumps(value: Any) -> bytes:
    return json.dumps(_enc(value), separators=(",", ":"), allow_nan=False).encode("utf-8")


def _loads(blob) -> Any:
    return _dec(json.loads(bytes(blob).decode("utf-8")))


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def _conn() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(_DB_PATH), exist_ok=True)
    con = sqlite3.connect(_DB_PATH, check_same_thread=False)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS cache (
            ticker    TEXT NOT NULL,
            data_type TEXT NOT NULL,
            date_str  TEXT NOT NULL,
            payload   BLOB NOT NULL,
            PRIMARY KEY (ticker, data_type)
        )
        """
    )
    # TTL table — stores Unix timestamp instead of calendar date
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS cache_ttl (
            ticker      TEXT NOT NULL,
            data_type   TEXT NOT NULL,
            fetched_at  REAL NOT NULL,
            payload     BLOB NOT NULL,
            PRIMARY KEY (ticker, data_type)
        )
        """
    )
    con.commit()
    return con


# ---------------------------------------------------------------------------
# Daily cache (original API — unchanged)
# ---------------------------------------------------------------------------

def get(ticker: str, data_type: str) -> Optional[Any]:
    """Return cached value for today, or None if stale/missing."""
    today = date.today().isoformat()
    try:
        con = _conn()
        row = con.execute(
            "SELECT date_str, payload FROM cache WHERE ticker=? AND data_type=?",
            (ticker.upper(), data_type),
        ).fetchone()
        con.close()
        if row and row[0] == today:
            return _loads(row[1])
    except Exception as exc:
        logger.warning("Cache read failed (%s/%s): %s", ticker, data_type, exc)
    return None


def set(ticker: str, data_type: str, value: Any) -> None:
    """Write value into cache with today's date."""
    today = date.today().isoformat()
    try:
        blob = _dumps(value)
        con = _conn()
        con.execute(
            """
            INSERT INTO cache (ticker, data_type, date_str, payload)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(ticker, data_type) DO UPDATE SET
                date_str=excluded.date_str,
                payload=excluded.payload
            """,
            (ticker.upper(), data_type, today, blob),
        )
        con.commit()
        con.close()
    except Exception as exc:
        logger.warning("Cache write failed (%s/%s): %s", ticker, data_type, exc)


def get_date(ticker: str, data_type: str) -> Optional[str]:
    """Return the ISO date a daily-cache entry was written, or None if missing.

    Used by the UI staleness badges to tell live-today data from a stale
    snapshot — does NOT check freshness itself (returns the stored date even if
    it's old), unlike get() which only returns today's payload.
    """
    try:
        con = _conn()
        row = con.execute(
            "SELECT date_str FROM cache WHERE ticker=? AND data_type=?",
            (ticker.upper(), data_type),
        ).fetchone()
        con.close()
        return row[0] if row else None
    except Exception as exc:
        logger.warning("Cache date lookup failed (%s/%s): %s", ticker, data_type, exc)
        return None


def invalidate(ticker: str, data_type: Optional[str] = None) -> None:
    """Remove one or all cache entries for a ticker (both tables)."""
    try:
        con = _conn()
        if data_type:
            con.execute("DELETE FROM cache WHERE ticker=? AND data_type=?", (ticker.upper(), data_type))
            con.execute("DELETE FROM cache_ttl WHERE ticker=? AND data_type=?", (ticker.upper(), data_type))
        else:
            con.execute("DELETE FROM cache WHERE ticker=?", (ticker.upper(),))
            con.execute("DELETE FROM cache_ttl WHERE ticker=?", (ticker.upper(),))
        con.commit()
        con.close()
    except Exception as exc:
        logger.warning("Cache invalidate failed (%s): %s", ticker, exc)


def purge_stale() -> int:
    """Delete daily entries older than today. Returns number of rows removed."""
    today = date.today().isoformat()
    try:
        con = _conn()
        cur = con.execute("DELETE FROM cache WHERE date_str < ?", (today,))
        count = cur.rowcount
        con.commit()
        con.close()
        return count
    except Exception as exc:
        logger.warning("Cache purge failed: %s", exc)
        return 0


# ---------------------------------------------------------------------------
# TTL cache (new — per-layer expiry)
# ---------------------------------------------------------------------------

def get_ttl(ticker: str, data_type: str, ttl_seconds: int) -> Optional[Any]:
    """Return cached value if fetched within ttl_seconds, else None."""
    try:
        con = _conn()
        row = con.execute(
            "SELECT fetched_at, payload FROM cache_ttl WHERE ticker=? AND data_type=?",
            (ticker.upper(), data_type),
        ).fetchone()
        con.close()
        if row:
            age = time.time() - row[0]
            if age <= ttl_seconds:
                return _loads(row[1])
    except Exception as exc:
        logger.warning("TTL cache read failed (%s/%s): %s", ticker, data_type, exc)
    return None


def set_ttl(ticker: str, data_type: str, value: Any) -> None:
    """Write value into TTL cache with current Unix timestamp."""
    try:
        blob = _dumps(value)
        con = _conn()
        con.execute(
            """
            INSERT INTO cache_ttl (ticker, data_type, fetched_at, payload)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(ticker, data_type) DO UPDATE SET
                fetched_at=excluded.fetched_at,
                payload=excluded.payload
            """,
            (ticker.upper(), data_type, time.time(), blob),
        )
        con.commit()
        con.close()
    except Exception as exc:
        logger.warning("TTL cache write failed (%s/%s): %s", ticker, data_type, exc)


def get_age_seconds(ticker: str, data_type: str) -> Optional[float]:
    """Return seconds since last TTL cache write, or None if no entry."""
    try:
        con = _conn()
        row = con.execute(
            "SELECT fetched_at FROM cache_ttl WHERE ticker=? AND data_type=?",
            (ticker.upper(), data_type),
        ).fetchone()
        con.close()
        if row:
            return time.time() - row[0]
    except Exception as exc:
        logger.warning("Cache age lookup failed (%s/%s): %s", ticker, data_type, exc)
    return None


def invalidate_ttl(ticker: str, data_type: Optional[str] = None) -> None:
    """Force-expire TTL cache entries so the next call re-fetches."""
    try:
        con = _conn()
        if data_type:
            con.execute("DELETE FROM cache_ttl WHERE ticker=? AND data_type=?", (ticker.upper(), data_type))
        else:
            con.execute("DELETE FROM cache_ttl WHERE ticker=?", (ticker.upper(),))
        con.commit()
        con.close()
    except Exception as exc:
        logger.warning("TTL invalidate failed (%s): %s", ticker, exc)
