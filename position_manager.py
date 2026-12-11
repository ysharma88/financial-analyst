"""Position manager — tracks open positions and evaluates exit discipline.

Rebuilt 2026-09-14 to the mcp_server.py interface:
    PositionRecord(ticker, entry_price, entry_date, quantity, thesis,
                   entry_score)              — dataclass
    save_position(pos) -> position_id
    get_open_positions() -> list[dict]
    upsert_position / close_positions / set_stop  — broker sync (ibkr_sync.py)
    evaluate_exit(ticker, entry_price, entry_date, quantity, target_price,
                  max_hold_days, entry_score, current_stop, account_size) -> dict
    portfolio_scan(positions, account_size) -> list[dict]  (each has ["signal"])
    partial_exit(ticker, shares_sold, exit_price, reason) -> dict
    detect_and_apply_splits() -> list[dict]

State persists in a SQLite DB under cache/ (matching recommendations_store's
convention). Exit signals are deterministic trend/stop/target/time rules —
"math decides." Signals emitted: SELL_NOW / TIGHTEN_STOP / HOLD / ADD_ON_STRENGTH
(the exact set mcp_server sorts on).
"""

from __future__ import annotations

import json
import os
import sqlite3
from enum import Enum
from dataclasses import dataclass, field
from typing import Any, Optional

_DEFAULT_DB = os.path.join(os.path.dirname(__file__), "cache", "positions.db")


def _db_path() -> str:
    return os.environ.get("POSITIONS_DB", _DEFAULT_DB)


def _connect():
    os.makedirs(os.path.dirname(_db_path()), exist_ok=True)
    con = sqlite3.connect(_db_path())
    con.row_factory = sqlite3.Row
    con.execute(
        """CREATE TABLE IF NOT EXISTS positions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            entry_price REAL NOT NULL,
            entry_date TEXT NOT NULL,
            quantity REAL NOT NULL DEFAULT 1,
            thesis TEXT,
            entry_score REAL,
            status TEXT NOT NULL DEFAULT 'open',
            current_stop REAL
        )"""
    )
    return con


@dataclass
class PositionRecord:
    ticker: str
    entry_price: float
    entry_date: str
    quantity: float = 1.0
    thesis: dict = field(default_factory=dict)
    entry_score: Optional[float] = None


def save_position(pos: PositionRecord) -> int:
    con = _connect()
    try:
        cur = con.execute(
            "INSERT INTO positions (ticker, entry_price, entry_date, quantity, thesis, entry_score) "
            "VALUES (?,?,?,?,?,?)",
            (pos.ticker.upper(), float(pos.entry_price), pos.entry_date,
             float(pos.quantity), json.dumps(pos.thesis or {}), pos.entry_score),
        )
        con.commit()
        return int(cur.lastrowid)
    finally:
        con.close()


def get_open_positions() -> list[dict]:
    con = _connect()
    try:
        rows = con.execute("SELECT * FROM positions WHERE status='open'").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["thesis"] = json.loads(d.get("thesis") or "{}")
            except Exception:
                d["thesis"] = {}
            out.append(d)
        return out
    finally:
        con.close()


def upsert_position(ticker: str, quantity: float, entry_price: float, entry_date: str,
                    thesis: Optional[dict] = None) -> dict:
    """Broker sync: update the open row for `ticker` (quantity, average cost),
    or insert one. An existing row keeps its entry_date and thesis."""
    t = ticker.upper()
    con = _connect()
    try:
        row = con.execute("SELECT id, quantity, entry_price FROM positions "
                          "WHERE ticker=? AND status='open' ORDER BY id LIMIT 1", (t,)).fetchone()
        if row:
            changed = (abs(float(row["quantity"]) - float(quantity)) > 1e-9
                       or abs(float(row["entry_price"]) - float(entry_price)) > 1e-6)
            if changed:
                con.execute("UPDATE positions SET quantity=?, entry_price=? WHERE id=?",
                            (float(quantity), float(entry_price), row["id"]))
                con.commit()
            return {"ticker": t, "id": int(row["id"]), "action": "updated" if changed else "unchanged"}
        cur = con.execute(
            "INSERT INTO positions (ticker, entry_price, entry_date, quantity, thesis) VALUES (?,?,?,?,?)",
            (t, float(entry_price), entry_date, float(quantity), json.dumps(thesis or {})))
        con.commit()
        return {"ticker": t, "id": int(cur.lastrowid), "action": "inserted"}
    finally:
        con.close()


def close_positions(tickers: list[str]) -> list[str]:
    """Mark open rows closed (broker no longer holds them). Returns tickers closed."""
    con = _connect()
    try:
        done = []
        for t in tickers:
            n = con.execute("UPDATE positions SET status='closed' WHERE ticker=? AND status='open'",
                            (t.upper(),)).rowcount
            if n:
                done.append(t.upper())
        con.commit()
        return done
    finally:
        con.close()


def set_stop(ticker: str, stop: Optional[float]) -> bool:
    """Record the plan stop on the open position (stop_monitor checks it)."""
    con = _connect()
    try:
        n = con.execute("UPDATE positions SET current_stop=? WHERE ticker=? AND status='open'",
                        (float(stop) if stop is not None else None, ticker.upper())).rowcount
        con.commit()
        return bool(n)
    finally:
        con.close()


def _current_price(ticker: str) -> Optional[float]:
    try:
        import yfinance as yf
        h = yf.Ticker(ticker).history(period="5d")["Close"].dropna()
        return float(h.iloc[-1]) if len(h) else None
    except Exception:
        return None


def _days_between(entry_date: str) -> int:
    from datetime import date
    try:
        y, m, d = (int(x) for x in entry_date[:10].split("-"))
        return (date.today() - date(y, m, d)).days
    except Exception:
        return 0


def evaluate_exit(ticker: str, entry_price: float, entry_date: str,
                  quantity: float = 1, target_price: Optional[float] = None,
                  max_hold_days: int = 365, entry_score: Optional[float] = None,
                  current_stop: Optional[float] = None,
                  account_size: float = 100_000) -> dict:
    px = _current_price(ticker)
    held = _days_between(entry_date)
    result: dict = {
        "ticker": ticker.upper(),
        "current_price": px,
        "entry_price": entry_price,
        "days_held": held,
        "signal": "HOLD",
        "reasons": [],
    }
    if px is None:
        result["signal"] = "HOLD"
        result["reasons"].append("No live price; defaulting to HOLD.")
        return result

    gain = (px / entry_price - 1) if entry_price else 0.0
    result["unrealized_pct"] = round(gain * 100, 2)

    reasons = result["reasons"]
    signal = "HOLD"

    # stop breach
    if current_stop and px <= current_stop:
        signal = "SELL_NOW"
        reasons.append(f"Price {px:.2f} broke stop {current_stop:.2f}.")
    # target hit
    elif target_price and px >= target_price:
        signal = "SELL_NOW"
        reasons.append(f"Target {target_price:.2f} reached ({gain*100:+.1f}%).")
    # time stop
    elif held > max_hold_days:
        signal = "SELL_NOW"
        reasons.append(f"Held {held}d exceeds max {max_hold_days}d.")
    else:
        # trend degradation → tighten
        try:
            import yfinance as yf
            c = yf.Ticker(ticker).history(period="6mo")["Close"].dropna()
            if len(c) >= 50:
                sma50 = float(c.rolling(50).mean().iloc[-1])
                if px < sma50 and gain > 0:
                    signal = "TIGHTEN_STOP"
                    reasons.append(f"Below 50DMA ({sma50:.2f}) while in profit — protect gains.")
                elif px < sma50 and gain <= 0:
                    signal = "SELL_NOW"
                    reasons.append(f"Below 50DMA and underwater ({gain*100:+.1f}%).")
                elif gain > 0.25 and px > sma50 * 1.1:
                    signal = "ADD_ON_STRENGTH"
                    reasons.append(f"Strong uptrend, +{gain*100:.0f}% and extended above 50DMA.")
        except Exception:
            pass

    if not reasons:
        reasons.append(f"Within thesis; {gain*100:+.1f}% unrealized, {held}d held.")
    result["signal"] = signal
    return result


def portfolio_scan(positions: list[dict], account_size: float = 100_000) -> list[dict]:
    out = []
    for p in positions or []:
        out.append(evaluate_exit(
            ticker=p.get("ticker", ""),
            entry_price=float(p.get("entry_price", 0) or 0),
            entry_date=p.get("entry_date", "2025-01-01"),
            quantity=float(p.get("quantity", 1) or 1),
            target_price=(float(p["target_price"]) if p.get("target_price") else None),
            current_stop=(float(p["current_stop"]) if p.get("current_stop") else None),
            entry_score=(float(p["entry_score"]) if p.get("entry_score") else None),
            account_size=account_size,
        ))
    return out


def partial_exit(ticker: str, shares_sold: float, exit_price: float,
                 reason: str = "") -> dict:
    con = _connect()
    try:
        row = con.execute(
            "SELECT * FROM positions WHERE ticker=? AND status='open' ORDER BY id LIMIT 1",
            (ticker.upper(),)).fetchone()
        if not row:
            return {"status": "not_found", "ticker": ticker.upper()}
        remaining = float(row["quantity"]) - float(shares_sold)
        realized = round((exit_price - float(row["entry_price"])) * float(shares_sold), 2)
        if remaining <= 0:
            con.execute("UPDATE positions SET quantity=0, status='closed' WHERE id=?", (row["id"],))
            status = "closed"
        else:
            con.execute("UPDATE positions SET quantity=? WHERE id=?", (remaining, row["id"]))
            status = "trimmed"
        con.commit()
        return {"status": status, "ticker": ticker.upper(),
                "shares_sold": shares_sold, "remaining": max(0.0, remaining),
                "realized_pnl": realized, "reason": reason}
    finally:
        con.close()


def detect_and_apply_splits() -> list[dict]:
    """Best-effort split detection: compare stored entry_price scale to live price.
    Without a corporate-actions feed we can only flag suspicious 2x/3x/4x/10x gaps."""
    adjustments = []
    for p in get_open_positions():
        px = _current_price(p["ticker"])
        if not px or not p.get("entry_price"):
            continue
        ratio = p["entry_price"] / px if px else 1
        for factor in (2, 3, 4, 5, 10, 20):
            if abs(ratio - factor) / factor < 0.06:
                adjustments.append({
                    "ticker": p["ticker"], "suspected_split": f"{factor}:1",
                    "stored_entry": p["entry_price"], "live_price": px,
                    "note": "Flag only — verify against corporate actions before adjusting.",
                })
                break
    return adjustments


# ---------------------------------------------------------------------------
# Compatibility shim for stop_monitor (older-generation subsystem).
# stop_monitor imports a class-based interface + enums + log_event that the
# rebuilt function-based module dropped. The shim wraps the deterministic
# module-level evaluate_exit() — math still decides; fields the new engine
# no longer computes (ATR trailing stops) are reported honestly as None/[]
# rather than fabricated.
# ---------------------------------------------------------------------------

class ExitSignal(str, Enum):
    SELL_NOW = "SELL_NOW"
    TIGHTEN_STOP = "TIGHTEN_STOP"
    HOLD = "HOLD"
    ADD_ON_STRENGTH = "ADD_ON_STRENGTH"


class StopType(str, Enum):
    ATR_TRAILING = "atr_trailing"
    FIXED = "fixed"
    TIME = "time"


@dataclass
class ExitEvaluation:
    ticker: str
    signal: ExitSignal
    current_price: float = 0.0
    current_score: Optional[float] = None
    reasoning: list = field(default_factory=list)
    new_stop_price: Optional[float] = None
    degradation_flags: list = field(default_factory=list)
    stop_state: dict = field(default_factory=dict)


def log_event(kind: str, message: str = "", **fields):
    """Route stop_monitor's event log to signal_journal; best-effort."""
    try:
        from signal_journal import log_signal
        log_signal(fields.get("ticker", kind), str(kind), note=message)
    except Exception:
        pass


class PositionManager:
    """Class facade over the deterministic module-level evaluate_exit()."""

    def evaluate_exit(self, ticker, entry_price, entry_date, quantity=1,
                      target_price=None, entry_score=None, current_stop=None,
                      highest_override=None, **kwargs) -> ExitEvaluation:
        d = evaluate_exit(
            ticker, entry_price, entry_date, quantity=quantity,
            target_price=target_price, entry_score=entry_score,
            current_stop=current_stop,
        )
        try:
            sig = ExitSignal(d.get("signal", "HOLD"))
        except ValueError:
            sig = ExitSignal.HOLD
        return ExitEvaluation(
            ticker=d.get("ticker", ticker),
            signal=sig,
            current_price=d.get("current_price") or 0.0,
            current_score=entry_score,
            reasoning=d.get("reasons", []),
            new_stop_price=current_stop,      # ATR trailing not recomputed — honest passthrough
            degradation_flags=[],
            stop_state={"unrealized_pct": d.get("unrealized_pct"),
                        "days_held": d.get("days_held")},
        )
