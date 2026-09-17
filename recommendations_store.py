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


@dataclass
class LayerPerformance:
    """Predictive quality of ONE layer's stance score at one horizon.

    This is the measurement that closes the validation loop: it answers "does
    this layer's signed score actually rank-predict forward return?" per layer,
    not just for the blended composite. ``ic`` is the Spearman correlation
    between the layer's score and forward return; a positive IC means the layer
    is calibrated in the right direction, ~0 means no edge, NEGATIVE means the
    layer is anti-predictive (its sign is backwards) — worth investigating, not
    silently trusting.
    """
    layer: str
    horizon_days: int
    n: int
    ic: Optional[float]
    sign_consistency: Optional[float]  # fraction where sign(score)==sign(return)
    mean_return: float


def layer_performance_report(
    horizons_days: tuple[int, ...] = DEFAULT_HORIZONS_DAYS,
    source: Optional[str] = None,
    min_n: int = 1,
) -> list[LayerPerformance]:
    """Per-layer IC + sign-consistency from stored ``pillar_scores`` vs outcomes.

    Reads every resolved (recommendation, horizon) row, unpacks its per-layer
    ``pillar_scores`` JSON, and for each layer correlates its score against the
    realised forward return across the cross-section. ``source`` filters to one
    recording scheme (e.g. ``'thesis'`` for the contradiction stances) so scores
    from different engines aren't mixed. Layers with fewer than ``min_n``
    resolved observations at a horizon are omitted.
    """
    con, ph, _ = _connect()
    try:
        cur = con.cursor()
        if source:
            cur.execute(
                f"""
                SELECT r.pillar_scores, o.horizon_days, o.forward_return
                FROM recommendations r
                JOIN outcomes o ON o.recommendation_id = r.id
                WHERE r.source = {ph}
                """,
                (source,),
            )
        else:
            cur.execute(
                """
                SELECT r.pillar_scores, o.horizon_days, o.forward_return
                FROM recommendations r
                JOIN outcomes o ON o.recommendation_id = r.id
                """
            )
        rows = cur.fetchall()
    finally:
        con.close()

    # bucket: (horizon, layer) -> list[(score, forward_return)]
    buckets: dict[tuple[int, str], list[tuple[float, float]]] = {}
    for pillar_json, hd, fr in rows:
        if fr is None or not pillar_json:
            continue
        try:
            pillars = json.loads(pillar_json)
        except Exception:
            continue
        if not isinstance(pillars, dict):
            continue
        for layer, score in pillars.items():
            if score is None:
                continue
            try:
                buckets.setdefault((int(hd), layer), []).append((float(score), float(fr)))
            except (TypeError, ValueError):
                continue

    out: list[LayerPerformance] = []
    for h in horizons_days:
        for (hd, layer), pairs in sorted(buckets.items()):
            if hd != h or len(pairs) < min_n:
                continue
            scores = [s for s, _ in pairs]
            rets = [r for _, r in pairs]
            ic = _spearman(scores, rets) if len(pairs) >= 3 else None
            # sign-consistency: how often the score's sign matched the outcome's
            directional = [(s, r) for s, r in pairs if s != 0 and r != 0]
            sign_c = (sum(1 for s, r in directional if (s > 0) == (r > 0))
                      / len(directional)) if directional else None
            out.append(LayerPerformance(
                layer=layer, horizon_days=h, n=len(pairs), ic=ic,
                sign_consistency=sign_c, mean_return=sum(rets) / len(rets),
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


# ---------------------------------------------------------------------------
# Maintenance + CLI
# ---------------------------------------------------------------------------

def delete_source(source: str) -> int:
    """Delete all recommendations (and their outcomes) for a given source.

    Returns the number of recommendation rows removed. Used by the smoke test
    to clean up after itself; also handy for purging backtest-generated rows.
    """
    con, ph, _ = _connect()
    try:
        cur = con.cursor()
        cur.execute(f"SELECT id FROM recommendations WHERE source={ph}", (source,))
        ids = [r[0] for r in cur.fetchall()]
        for rid in ids:
            cur.execute(f"DELETE FROM outcomes WHERE recommendation_id={ph}", (rid,))
        cur.execute(f"DELETE FROM recommendations WHERE source={ph}", (source,))
        con.commit()
        return len(ids)
    finally:
        con.close()


def _describe_backend() -> str:
    if is_postgres():
        url = _database_url() or ""
        # redact credentials for display
        safe = url
        if "@" in url and "://" in url:
            scheme, rest = url.split("://", 1)
            safe = f"{scheme}://***@{rest.split('@', 1)[1]}"
        return f"postgres ({safe})"
    return f"sqlite ({_db_path()})"


def smoke_test() -> bool:
    """Self-check the active backend end-to-end: connect, record, read,
    resolve an outcome (offline fake price), report — then clean up.

    Returns True on success. Run after configuring DATABASE_URL to verify a
    new persistent store works: ``python recommendations_store.py --smoke``.
    """
    src = "__smoke__"
    print(f"Backend: {_describe_backend()}")
    try:
        # 1. record
        rid = record("__SMOKE__", "BUY", composite_score=0.42, price_at_reco=100.0,
                     as_of_date="2000-01-01", source=src)
        assert rid and rid != -1, "record() returned no id"
        print(f"  record()   -> id={rid} OK")

        # 2. read back
        rows = [r for r in all_recommendations(source=src) if r["ticker"] == "__SMOKE__"]
        assert rows, "recorded row not found on read-back"
        print(f"  read       -> {len(rows)} row(s) OK")

        # 3. resolve outcome with an offline fake price (+10% at 30d)
        def _fake_price(ticker, iso):
            return 110.0 if iso != "2000-01-01" else 100.0

        written = resolve_outcomes(price_lookup=_fake_price, horizons_days=(30,),
                                   today=date(2000, 3, 1))
        print(f"  resolve    -> {written} outcome(s) OK")

        # 4. report
        report = [p for p in performance_report(horizons_days=(30,)) if p.action == "BUY"]
        print(f"  report     -> {len(report)} action row(s) OK")

        print("SMOKE PASSED")
        return True
    except Exception as exc:
        print(f"SMOKE FAILED: {type(exc).__name__}: {exc}")
        return False
    finally:
        removed = delete_source(src)
        print(f"  cleanup    -> removed {removed} smoke row(s)")


def _main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Recommendation store maintenance / inspection")
    p.add_argument("--smoke", action="store_true", help="run an end-to-end backend self-check")
    p.add_argument("--resolve", action="store_true", help="resolve matured outcomes (needs network)")
    p.add_argument("--report", action="store_true", help="print the performance report")
    p.add_argument("--list", dest="list_src", nargs="?", const="__all__",
                   help="list recommendations (optionally filter by source)")
    p.add_argument("--purge-source", help="delete all rows for a given source")
    args = p.parse_args(argv)

    if args.smoke:
        return 0 if smoke_test() else 1
    if args.purge_source:
        print(f"Removed {delete_source(args.purge_source)} rows for source={args.purge_source}")
        return 0
    if args.resolve:
        print(f"Resolved {resolve_outcomes()} new outcome(s).")
    if args.list_src is not None:
        source = None if args.list_src == "__all__" else args.list_src
        rows = all_recommendations(source=source)
        print(f"{len(rows)} recommendation(s):")
        for r in rows:
            print(f"  {r['as_of_date']}  {r['ticker']:<8} {r['action']:<12} "
                  f"score={r['composite_score']}  src={r['source']}")
    if args.report or (not any([args.resolve, args.list_src is not None])):
        print(f"Backend: {_describe_backend()}")
        for perf in performance_report():
            hr = f"{perf.hit_rate:.1%}" if perf.hit_rate is not None else "n/a"
            ic = f"{perf.information_coefficient:+.3f}" if perf.information_coefficient is not None else "n/a"
            print(f"  {perf.horizon_days:>4}d  {perf.action:<12} n={perf.n:<4} "
                  f"mean={perf.mean_return:+.2%}  hit={hr}  IC={ic}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
