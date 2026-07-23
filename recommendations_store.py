"""Persistence + outcome tracking for recommendations.

This closes a structural gap in the project: recommendations were computed and
displayed, then thrown away. Without a record of *what was recommended when*,
there is no way to measure whether the model has any predictive edge.

This module:
  1. Records every recommendation (ticker, as-of date, action, composite score,
     per-pillar scores, price at the time) into a SQLite table.
  2. Resolves *outcomes* by computing realised forward returns at several
     horizons (1w / 1m / 3m / 6m).
  3. Produces a performance report — hit-rate and Information Coefficient (IC)
     by action — so you can answer: "does a STRONG BUY actually outperform?"

The DB lives under ``cache/`` (gitignored) by default; override with the
``RECOMMENDATIONS_DB`` environment variable.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

_DEFAULT_DB = os.path.join(os.path.dirname(__file__), "cache", "recommendations.db")

# Directional expectation per action label. +1 = expect price up, -1 = down,
# 0 = neutral (excluded from hit-rate). Keys are upper-cased on lookup.
_ACTION_DIRECTION = {
    "STRONG BUY": 1,
    "BUY": 1,
    "HOLD": 0,
    "SELL": -1,
    "STRONG SELL": -1,
}

DEFAULT_HORIZONS_DAYS = (7, 30, 90, 180)


def _db_path() -> str:
    return os.environ.get("RECOMMENDATIONS_DB", _DEFAULT_DB)


def _database_url() -> Optional[str]:
    url = (os.environ.get("DATABASE_URL") or "").strip()
    return url or None


def is_postgres() -> bool:
    """True when DATABASE_URL points at Postgres (durable, cross-redeploy)."""
    url = _database_url()
    return bool(url and url.split("://", 1)[0].lower() in ("postgres", "postgresql"))


def _connect():
    """Open a connection. Returns (connection, placeholder, dialect).

    Default backend is local SQLite (ephemeral on some PaaS). Set
    ``DATABASE_URL=postgres://…`` for a durable store that survives redeploys;
    requires ``psycopg2`` (or ``psycopg``) to be installed.

    All callers use ``con.cursor()`` (not ``con.execute``) so the same code
    path works for both sqlite3 and psycopg.
    """
    if is_postgres():
        try:
            import psycopg2 as _pg  # type: ignore
        except Exception:
            try:
                import psycopg as _pg  # type: ignore  # psycopg v3
            except Exception as exc:  # pragma: no cover - depends on env
                raise RuntimeError(
                    "DATABASE_URL is Postgres but neither psycopg2 nor psycopg "
                    "is installed. Run: pip install psycopg2-binary"
                ) from exc
        con = _pg.connect(_database_url())
        _ensure_schema(con, "postgres")
        return con, "%s", "postgres"

    path = _db_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)
    _ensure_schema(con, "sqlite")
    return con, "?", "sqlite"


def _ensure_schema(con, dialect: str) -> None:
    id_type = "BIGSERIAL PRIMARY KEY" if dialect == "postgres" else "INTEGER PRIMARY KEY AUTOINCREMENT"
    num = "DOUBLE PRECISION" if dialect == "postgres" else "REAL"
    cur = con.cursor()
    cur.execute(
        f"""
        CREATE TABLE IF NOT EXISTS recommendations (
            id              {id_type},
            ticker          TEXT NOT NULL,
            as_of_date      TEXT NOT NULL,
            action          TEXT NOT NULL,
            composite_score {num},
            confidence      TEXT,
            price_at_reco   {num},
            pillar_scores   TEXT,
            source          TEXT NOT NULL DEFAULT 'app',
            created_at      TEXT NOT NULL,
            UNIQUE(ticker, as_of_date, source)
        )
        """
    )
    cur.execute(
        f"""
        CREATE TABLE IF NOT EXISTS outcomes (
            recommendation_id INTEGER NOT NULL,
            horizon_days      INTEGER NOT NULL,
            forward_return    {num},
            price_end         {num},
            resolved_at       TEXT NOT NULL,
            PRIMARY KEY (recommendation_id, horizon_days)
        )
        """
    )
    con.commit()


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

def record(
    ticker: str,
    action: str,
    composite_score: Optional[float] = None,
    confidence: Optional[str] = None,
    price_at_reco: Optional[float] = None,
    pillar_scores: Optional[dict[str, float]] = None,
    as_of_date: Optional[str] = None,
    source: str = "app",
) -> int:
    """Insert (or replace) a recommendation. Returns the row id.

    ``as_of_date`` defaults to today (ISO ``YYYY-MM-DD``). Re-recording the same
    (ticker, as_of_date, source) overwrites the previous row so re-runs are
    idempotent.
    """
    as_of_date = as_of_date or date.today().isoformat()
    con, ph, _ = _connect()
    try:
        cur = con.cursor()
        cur.execute(
            f"""
            INSERT INTO recommendations
                (ticker, as_of_date, action, composite_score, confidence,
                 price_at_reco, pillar_scores, source, created_at)
            VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
            ON CONFLICT(ticker, as_of_date, source) DO UPDATE SET
                action=excluded.action,
                composite_score=excluded.composite_score,
                confidence=excluded.confidence,
                price_at_reco=excluded.price_at_reco,
                pillar_scores=excluded.pillar_scores,
                created_at=excluded.created_at
            """,
            (
                ticker.upper(),
                as_of_date,
                action,
                composite_score,
                confidence,
                price_at_reco,
                json.dumps(pillar_scores) if pillar_scores else None,
                source,
                datetime.utcnow().isoformat(timespec="seconds"),
            ),
        )
        con.commit()
        cur.execute(
            f"SELECT id FROM recommendations WHERE ticker={ph} AND as_of_date={ph} AND source={ph}",
            (ticker.upper(), as_of_date, source),
        )
        row = cur.fetchone()
        return int(row[0]) if row else -1
    finally:
        con.close()


def record_verdict(ticker: str, verdict: Any, price: Optional[float] = None,
                   source: str = "app", as_of_date: Optional[str] = None) -> int:
    """Convenience wrapper for a ``reasoning_engine.InvestmentVerdict``.

    Extracts action / confidence / composite score and per-pillar scores from
    the reasoning chain. Tolerant of any duck-typed object exposing those
    attributes, so it does not hard-import the reasoning engine.
    """
    pillar_scores = None
    chain = getattr(verdict, "reasoning_chain", None)
    if chain:
        pillar_scores = {
            getattr(step, "pillar", f"step{i}"): getattr(step, "score", None)
            for i, step in enumerate(chain)
        }
    return record(
        ticker=ticker,
        action=getattr(verdict, "action", "HOLD"),
        composite_score=getattr(verdict, "composite_score", None),
        confidence=getattr(verdict, "confidence", None),
        price_at_reco=price,
        pillar_scores=pillar_scores,
        as_of_date=as_of_date,
        source=source,
    )


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def all_recommendations(source: Optional[str] = None) -> list[dict]:
    con, ph, _ = _connect()
    try:
        cur = con.cursor()
        if source:
            cur.execute(
                f"SELECT * FROM recommendations WHERE source={ph} ORDER BY as_of_date",
                (source,),
            )
        else:
            cur.execute("SELECT * FROM recommendations ORDER BY as_of_date")
        rows = cur.fetchall()
        cols = [c[0] for c in cur.description]
        out = []
        for r in rows:
            d = dict(zip(cols, r))
            if d.get("pillar_scores"):
                try:
                    d["pillar_scores"] = json.loads(d["pillar_scores"])
                except Exception:
                    pass
            out.append(d)
        return out
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Outcome resolution
# ---------------------------------------------------------------------------

def resolve_outcomes(
    price_lookup: Optional[Callable[[str, str], Optional[float]]] = None,
    horizons_days: tuple[int, ...] = DEFAULT_HORIZONS_DAYS,
    today: Optional[date] = None,
) -> int:
    """Compute realised forward returns for matured recommendations.

    ``price_lookup(ticker, iso_date) -> price`` returns the price on (or the
    next trading day after) ``iso_date``. Defaults to a yfinance-backed lookup.
    Only horizons that have fully elapsed are resolved. Returns the number of
    (recommendation, horizon) outcomes written.
    """
    price_lookup = price_lookup or _yf_price_lookup
    today = today or date.today()
    written = 0
    recos = all_recommendations()
    con, ph, _ = _connect()
    try:
        cur = con.cursor()
        for r in recos:
            base_price = r.get("price_at_reco")
            as_of = datetime.fromisoformat(r["as_of_date"]).date()
            if not base_price:
                base_price = price_lookup(r["ticker"], r["as_of_date"])
            if not base_price:
                continue
            for h in horizons_days:
                end_date = as_of + timedelta(days=h)
                if end_date > today:
                    continue  # not matured yet
                cur.execute(
                    f"SELECT 1 FROM outcomes WHERE recommendation_id={ph} AND horizon_days={ph}",
                    (r["id"], h),
                )
                if cur.fetchone():
                    continue
                end_price = price_lookup(r["ticker"], end_date.isoformat())
                if not end_price or base_price <= 0:
                    continue
                fwd = end_price / base_price - 1.0
                cur.execute(
                    f"""
                    INSERT INTO outcomes
                        (recommendation_id, horizon_days, forward_return, price_end, resolved_at)
                    VALUES ({ph}, {ph}, {ph}, {ph}, {ph})
                    """,
                    (r["id"], h, fwd, end_price,
                     datetime.utcnow().isoformat(timespec="seconds")),
                )
                written += 1
        con.commit()
    finally:
        con.close()
    return written


def _yf_price_lookup(ticker: str, iso_date: str) -> Optional[float]:
    """Closing price on ``iso_date`` or the next available trading day."""
    try:
        import yfinance as yf

        start = datetime.fromisoformat(iso_date).date()
        end = start + timedelta(days=7)
        hist = yf.Ticker(ticker).history(start=start.isoformat(), end=end.isoformat())
        if hist is not None and len(hist) > 0:
            return float(hist["Close"].iloc[0])
    except Exception as exc:  # pragma: no cover - network path
        logger.warning("Price lookup failed (%s @ %s): %s", ticker, iso_date, exc)
    return None


# ---------------------------------------------------------------------------
# Performance report
# ---------------------------------------------------------------------------

@dataclass
class ActionPerformance:
    action: str
    horizon_days: int
    n: int
    mean_return: float
    hit_rate: Optional[float]  # None for neutral (HOLD)
    information_coefficient: Optional[float]


def performance_report(
    horizons_days: tuple[int, ...] = DEFAULT_HORIZONS_DAYS,
) -> list[ActionPerformance]:
    """Aggregate resolved outcomes into hit-rate + IC, grouped by action/horizon.

    - **hit-rate**: fraction of directional calls whose realised return matched
      the expected direction (BUY→up, SELL→down). HOLD excluded.
    - **IC**: Spearman rank correlation between composite score and forward
      return across *all* recommendations at that horizon — the standard
      cross-sectional signal-quality measure.
    """
    con, _, _ = _connect()
    try:
        cur = con.cursor()
        cur.execute(
            """
            SELECT r.action, r.composite_score, o.horizon_days, o.forward_return
            FROM recommendations r
            JOIN outcomes o ON o.recommendation_id = r.id
            """
        )
        rows = cur.fetchall()
    finally:
        con.close()

    out: list[ActionPerformance] = []
    for h in horizons_days:
        h_rows = [(a, cs, fr) for (a, cs, hd, fr) in rows if hd == h and fr is not None]
        if not h_rows:
            continue

        # IC across the whole cross-section at this horizon
        scores = [cs for (_, cs, _) in h_rows if cs is not None]
        fwd_for_ic = [fr for (_, cs, fr) in h_rows if cs is not None]
        ic = _spearman(scores, fwd_for_ic) if len(scores) >= 3 else None

        # Per-action hit-rate & mean return
        by_action: dict[str, list[float]] = {}
        for a, _cs, fr in h_rows:
            by_action.setdefault(a, []).append(fr)

        for action, returns in sorted(by_action.items()):
            direction = _ACTION_DIRECTION.get(action.upper(), 0)
            if direction == 0:
                hit = None
            else:
                hits = sum(1 for r in returns if (r > 0) == (direction > 0))
                hit = hits / len(returns)
            out.append(ActionPerformance(
                action=action,
                horizon_days=h,
                n=len(returns),
                mean_return=sum(returns) / len(returns),
                hit_rate=hit,
                information_coefficient=ic,
            ))
    return out


def _spearman(x: list[float], y: list[float]) -> Optional[float]:
    """Spearman rank correlation without a scipy dependency.

    Computed as the Pearson correlation of the rank-transformed inputs, with
    average ranks for ties.
    """
    n = len(x)
    if n < 2 or len(y) != n:
        return None
    rx = _rank(x)
    ry = _rank(y)
    mx = sum(rx) / n
    my = sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx == 0 or vy == 0:
        return 0.0
    return cov / (vx ** 0.5 * vy ** 0.5)


def _rank(values: list[float]) -> list[float]:
    """Average (fractional) ranks, 1-indexed."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2 + 1  # 1-indexed average
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks
