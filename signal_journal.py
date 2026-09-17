"""Signal journal — lightweight log + stats of emitted signals.

Rebuilt 2026-09-14 to the mcp_server.py interface:
    signal_journal.get_signal_stats() -> dict

Lazy-imported inside the get_signal_stats MCP tool. Persists a simple append
log in a SQLite table under cache/ (matching the store convention) and
aggregates counts. Returns a benign empty-stats structure when nothing logged.
"""

from __future__ import annotations

import os
import sqlite3
from typing import Optional

_DEFAULT_DB = os.path.join(os.path.dirname(__file__), "cache", "positions.db")


def _db_path() -> str:
    return os.environ.get("POSITIONS_DB", _DEFAULT_DB)


def _connect():
    os.makedirs(os.path.dirname(_db_path()), exist_ok=True)
    con = sqlite3.connect(_db_path())
    con.row_factory = sqlite3.Row
    con.execute(
        """CREATE TABLE IF NOT EXISTS signal_journal (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT, ticker TEXT, signal TEXT, score REAL, note TEXT
        )"""
    )
    return con


def log_signal(ticker: str, signal: str, score: Optional[float] = None,
               note: str = "", ts: str = "") -> int:
    con = _connect()
    try:
        cur = con.execute(
            "INSERT INTO signal_journal (ts, ticker, signal, score, note) VALUES (?,?,?,?,?)",
            (ts, ticker.upper(), signal, score, note))
        con.commit()
        return int(cur.lastrowid)
    finally:
        con.close()


def get_signal_stats() -> dict:
    con = _connect()
    try:
        rows = con.execute("SELECT signal, COUNT(*) c FROM signal_journal GROUP BY signal").fetchall()
        by_signal = {r["signal"]: r["c"] for r in rows}
        total = sum(by_signal.values())
        recent = con.execute(
            "SELECT ts, ticker, signal, score FROM signal_journal ORDER BY id DESC LIMIT 20"
        ).fetchall()
        return {
            "total_signals": total,
            "by_signal": by_signal,
            "recent": [dict(r) for r in recent],
        }
    finally:
        con.close()
