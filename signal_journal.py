"""Signal journal — log emitted signals, then score them against what happened.

Rebuilt 2026-09-14 to the mcp_server.py interface; extended 2026-10-02 so the
journal can actually close the loop:

    log_signal(ticker, signal, score=None, note="", ts="", *, price_at_signal=None,
               source="manual", horizon_days=30, ...)        -> id
    snapshot_regime(regime_check_result, source="regime")   -> {logged, skipped}
    resolve_due(force=False)                                 -> {resolved, still_open, no_price}
    list_signals(status="all"|"open"|"resolved", limit=200)  -> [row]
    delete_signal(id)                                        -> bool
    get_signal_stats()                                       -> dict

Scoring is plain arithmetic, decided at resolve time — no model involved:
  * outcome_pct = price at resolve / price at signal - 1 (and the same for SPY,
    so excess_pct shows whether the call beat simply holding the index).
  * Bullish calls (add/buy) are correct if the name went UP over the horizon;
    bearish calls (exit/trim/sell/tighten) are correct if it went DOWN — i.e.
    acting on them avoided an adverse move. HOLD / watch calls are tracked but
    not scored (there's no falsifiable direction).
A signal with no price at log time can't be scored and stays unscored.

Backwards compatible: the original columns are kept; new columns are added in
place on first connect. stop_monitor's keyword style (signal_type=, severity=,
stop_price=, details=) is accepted. Not investment advice.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import sqlite3
from typing import Any, Optional

_DEFAULT_DB = os.path.join(os.path.dirname(__file__), "cache", "positions.db")
_BENCH = "SPY"
_DEFAULT_HORIZON = 30          # calendar days before a signal is scored

BULLISH = {"add", "buy", "strong buy", "accumulate"}
BEARISH = {"exit", "trim", "sell", "strong sell", "tighten", "stop"}

_NEW_COLS = {
    "source": "TEXT", "price_at_signal": "REAL", "bench_at_signal": "REAL",
    "horizon_days": "INTEGER", "detail": "TEXT",
    "resolved_ts": "TEXT", "price_at_resolve": "REAL", "bench_at_resolve": "REAL",
    "outcome_pct": "REAL", "excess_pct": "REAL", "correct": "INTEGER",
}


def _db_path() -> str:
    return os.environ.get("POSITIONS_DB", _DEFAULT_DB)


def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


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
    have = {r["name"] for r in con.execute("PRAGMA table_info(signal_journal)")}
    for col, typ in _NEW_COLS.items():
        if col not in have:
            con.execute(f"ALTER TABLE signal_journal ADD COLUMN {col} {typ}")
    con.commit()
    return con


def direction(signal: str) -> Optional[str]:
    s = (signal or "").strip().lower()
    return "bullish" if s in BULLISH else "bearish" if s in BEARISH else None


def _prices(tickers: list[str]) -> dict[str, Optional[float]]:
    """Latest prices via the regime module's batch fetch (same source as the cockpit)."""
    if not tickers:
        return {}
    try:
        import regime_module as _r
        return _r._live_prices(sorted(set(tickers)))
    except Exception:
        return {t: None for t in tickers}


# ── write ─────────────────────────────────────────────────────────────────────
def log_signal(ticker: str, signal: Optional[str] = None, score: Optional[float] = None,
               note: str = "", ts: str = "", *, price_at_signal: Optional[float] = None,
               bench_at_signal: Optional[float] = None, source: str = "manual",
               horizon_days: int = _DEFAULT_HORIZON, detail: str = "",
               fetch_price: bool = False,
               # stop_monitor compatibility
               signal_type: Optional[str] = None, severity: Any = None,
               stop_price: Optional[float] = None, details: Any = None) -> int:
    signal = (signal or signal_type or "unknown").strip().lower()
    if details and not detail:
        detail = json.dumps(details, default=str) if not isinstance(details, str) else details
    if severity is not None and not note:
        note = f"severity={severity}" + (f", stop={stop_price}" if stop_price else "")
    t = ticker.upper()
    if fetch_price and (price_at_signal is None or bench_at_signal is None):
        px = _prices([t, _BENCH])
        price_at_signal = price_at_signal if price_at_signal is not None else px.get(t)
        bench_at_signal = bench_at_signal if bench_at_signal is not None else px.get(_BENCH)
    con = _connect()
    try:
        cur = con.execute(
            """INSERT INTO signal_journal (ts, ticker, signal, score, note, source,
                   price_at_signal, bench_at_signal, horizon_days, detail)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (ts or _now(), t, signal, score, note, source, price_at_signal,
             bench_at_signal, int(horizon_days), detail))
        con.commit()
        return int(cur.lastrowid)
    finally:
        con.close()


def snapshot_regime(check: dict, source: str = "regime",
                    horizon_days: int = _DEFAULT_HORIZON,
                    include_hold: bool = False) -> dict[str, Any]:
    """Journal the actionable rows of a regime_module.regime_check() result.

    Skips a ticker that already has an OPEN entry with the same signal — a name
    sitting in its add zone for two weeks is one call, not ten.
    """
    rows = [r for r in (check or {}).get("positions", [])
            if r.get("price") is not None and (include_hold or r.get("signal") != "hold")]
    bench = _prices([_BENCH]).get(_BENCH)
    con = _connect()
    try:
        open_now = {(r["ticker"], r["signal"]) for r in con.execute(
            "SELECT ticker, signal FROM signal_journal WHERE resolved_ts IS NULL")}
    finally:
        con.close()
    logged, skipped = [], []
    for r in rows:
        key = (r["ticker"].upper(), r["signal"].lower())
        if key in open_now:
            skipped.append(r["ticker"])
            continue
        log_signal(r["ticker"], r["signal"], source=source, price_at_signal=r["price"],
                   bench_at_signal=bench, horizon_days=horizon_days,
                   note=r.get("status", ""), detail=r.get("detail", ""))
        logged.append(r["ticker"])
    return {"logged": logged, "skipped": skipped}


def resolve_due(force: bool = False, ids: Optional[list[int]] = None) -> dict[str, Any]:
    """Score open signals whose horizon has elapsed (or all open ones if force)."""
    con = _connect()
    try:
        q = "SELECT * FROM signal_journal WHERE resolved_ts IS NULL"
        rows = [dict(r) for r in con.execute(q)]
        if ids:
            want = set(ids)
            rows = [r for r in rows if r["id"] in want]
        now = _dt.datetime.now()
        due = []
        for r in rows:
            try:
                age = (now - _dt.datetime.fromisoformat(r["ts"])).days
            except Exception:
                age = 10 ** 6   # unparseable legacy ts: treat as mature
            if force or ids or age >= (r.get("horizon_days") or _DEFAULT_HORIZON):
                due.append(r)
        px = _prices([r["ticker"] for r in due] + [_BENCH]) if due else {}
        bench_now = px.get(_BENCH)
        resolved, no_price = [], []
        for r in due:
            p0, p1 = r.get("price_at_signal"), px.get(r["ticker"])
            if not p0 or not p1:
                no_price.append(r["ticker"])
                continue
            out = p1 / p0 - 1
            b0 = r.get("bench_at_signal")
            excess = out - (bench_now / b0 - 1) if b0 and bench_now else None
            d = direction(r["signal"])
            correct = None if d is None else int(out > 0) if d == "bullish" else int(out < 0)
            con.execute(
                """UPDATE signal_journal SET resolved_ts=?, price_at_resolve=?,
                       bench_at_resolve=?, outcome_pct=?, excess_pct=?, correct=? WHERE id=?""",
                (_now(), p1, bench_now, out * 100, excess * 100 if excess is not None else None,
                 correct, r["id"]))
            resolved.append(r["ticker"])
        con.commit()
        return {"resolved": resolved, "no_price": no_price,
                "still_open": len(rows) - len(resolved)}
    finally:
        con.close()


def delete_signal(signal_id: int) -> bool:
    con = _connect()
    try:
        n = con.execute("DELETE FROM signal_journal WHERE id=?", (int(signal_id),)).rowcount
        con.commit()
        return n > 0
    finally:
        con.close()


# ── read ──────────────────────────────────────────────────────────────────────
def list_signals(status: str = "all", limit: int = 200) -> list[dict[str, Any]]:
    where = {"open": "WHERE resolved_ts IS NULL",
             "resolved": "WHERE resolved_ts IS NOT NULL"}.get(status, "")
    con = _connect()
    try:
        rows = [dict(r) for r in con.execute(
            f"SELECT * FROM signal_journal {where} ORDER BY id DESC LIMIT ?", (int(limit),))]
    finally:
        con.close()
    now = _dt.datetime.now()
    for r in rows:
        try:
            r["age_days"] = (now - _dt.datetime.fromisoformat(r["ts"])).days
        except Exception:
            r["age_days"] = None
        r["direction"] = direction(r["signal"])
    return rows


def _acc(rows: list[dict]) -> Optional[float]:
    scored = [r["correct"] for r in rows if r.get("correct") is not None]
    return 100.0 * sum(scored) / len(scored) if scored else None


def get_signal_stats() -> dict:
    rows = list_signals("all", limit=100_000)
    by_signal: dict[str, int] = {}
    for r in rows:
        by_signal[r["signal"]] = by_signal.get(r["signal"], 0) + 1
    res = [r for r in rows if r.get("resolved_ts")]
    by_type: dict[str, dict] = {}
    for r in res:
        if r.get("outcome_pct") is None:
            continue
        b = by_type.setdefault(r["signal"], {"count": 0, "_sum": 0.0, "_rows": []})
        b["count"] += 1
        b["_sum"] += r["outcome_pct"]
        b["_rows"].append(r)
    for k, b in by_type.items():
        b["avg_outcome_pct"] = b.pop("_sum") / b["count"]
        b["accuracy"] = _acc(b.pop("_rows"))
    return {
        "total_signals": len(rows),
        "by_signal": by_signal,
        "recent": [{k: r[k] for k in ("ts", "ticker", "signal", "score")} for r in rows[:20]],
        "resolved": len(res),
        "unresolved": len(rows) - len(res),
        "sell_accuracy": _acc([r for r in res if r["direction"] == "bearish"]),
        "buy_accuracy": _acc([r for r in res if r["direction"] == "bullish"]),
        "by_type": by_type,
        "scoring": ("bullish calls correct if price rose over the horizon; bearish calls "
                    "correct if it fell (adverse move avoided). HOLD not scored."),
    }


if __name__ == "__main__":
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else "stats"
    if cmd == "snapshot":
        import regime_module as _r
        print(json.dumps(snapshot_regime(_r.regime_check()), indent=2))
    elif cmd == "resolve":
        print(json.dumps(resolve_due(force="--force" in sys.argv), indent=2))
    else:
        print(json.dumps(get_signal_stats(), indent=2, default=str))
