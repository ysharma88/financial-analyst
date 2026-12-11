"""Entry-candidate scans — 'where do I put money to work?'

Two independent, deterministic scans, both Streamlit-free so they can be shared
by the cockpit UI (app.py) and the MCP server:

  scan_add_to_book  — CHEAP. Ranks existing holdings by proximity to their
                      PRE-COMMITTED add-zone (from the regime book), using live
                      prices from regime_check(). Flags anything earnings-blocked.
                      No new heavy calls beyond the earnings gate. Names below
                      cost or the 50-day are listed as `blocked`, not candidates
                      (the book never averages down, p82-84).

  scan_new_names    — HEAVIER. Runs the sector screener across the sectors the
                      book is exposed to (or explicit sectors), strips out names
                      already held, and returns fresh candidates ranked by the
                      screener's 0-100 quality score.

Design: math decides, the caller explains. These return structured data only —
no prose, no buy instructions. A candidate is "where a pre-decided plan lines up
with today's price", never advice.
"""

from __future__ import annotations

import os
from typing import Optional


def _book_from_env() -> list[str]:
    return [t.strip().upper() for t in os.getenv("PORTFOLIO_TICKERS", "").split(",") if t.strip()]


def scan_add_to_book(
    book: Optional[list[str]] = None,
    check_earnings: bool = True,
    max_dist: float = 0.15,
) -> dict:
    """Rank held names by proximity to their pre-committed add-zone.

    book: tickers to scan; defaults to PORTFOLIO_TICKERS env.
    check_earnings: if True, tag candidates with an earnings-proximity gate
                    (network call per candidate; the engine rule is 'never
                    enter into an unknown print').
    max_dist: drop names whose price is more than this fraction above the top
              of the add-zone (default 15%).

    Returns {book_size, with_add_zone, candidates:[...], blocked:[...], reminder}. Each
    candidate: ticker, price, add_lo, add_hi, dist (frac above zone top), tier
    (IN_ZONE/AT_EDGE/APPROACHING), status, earnings_gate.
    """
    import regime_module as _rm

    book = [t.upper() for t in (book or _book_from_env())]
    if not book:
        return {"book_size": 0, "with_add_zone": 0, "candidates": [],
                "reminder": "No portfolio set (PORTFOLIO_TICKERS empty)."}

    rc = _rm.regime_check()
    pos = {p.get("ticker"): p for p in (rc.get("positions") or [])}
    try:
        triggers = (_rm.load_regime() or {}).get("triggers") or {}
    except Exception:
        triggers = {}

    with_zone = 0
    cands, blocked = [], []
    for tk in book:
        cfg = triggers.get(tk) or {}
        lo, hi = cfg.get("add_lo"), cfg.get("add_hi")
        if not (lo and hi):
            continue
        with_zone += 1
        p = pos.get(tk) or {}
        px = p.get("price")
        if px is None:
            continue
        status = (p.get("status") or "").upper()
        if status == "ADD_BLOCKED":
            blocked.append({"ticker": tk, "price": round(px, 2), "cost": p.get("cost"),
                            "sma50": p.get("sma50"), "reason": p.get("detail", "")})
            continue
        dist = (px - hi) / hi
        if status in ("IN_ADD_ZONE", "BELOW_ADD_ZONE"):
            rank, tier = 0, "IN_ZONE"
        elif dist <= 0.05:
            rank, tier = 1, "AT_EDGE"
        elif dist <= max_dist:
            rank, tier = 2, "APPROACHING"
        else:
            continue

        gate = None
        if check_earnings:
            from trade_plan import check_earnings_proximity
            try:
                gate = check_earnings_proximity(tk)
            except Exception as e:  # an unchecked print is still a print
                gate = {"gate": "CAUTION", "warning": f"earnings check failed ({type(e).__name__})"}

        cands.append({
            "ticker": tk,
            "price": round(px, 2),
            "add_lo": lo,
            "add_hi": hi,
            "dist": round(dist, 4),
            "rank": rank,
            "tier": tier,
            "status": p.get("status", ""),
            "earnings_gate": gate,
        })

    cands.sort(key=lambda c: (c["rank"], c["dist"]))
    return {
        "book_size": len(book),
        "with_add_zone": with_zone,
        "candidates": cands,
        "blocked": blocked,
        "reminder": ("Ranked by proximity to a PRE-DECIDED add-zone. A gate means "
                     "earnings <=7d — the rule is never enter into an unknown print. "
                     "`blocked` = below cost or the 50-day; the book doesn't add there. "
                     "This flags a plan lining up with price; it is not advice."),
    }


def scan_new_names(
    book: Optional[list[str]] = None,
    sectors: Optional[list[str]] = None,
    max_per_sector: int = 25,
    top_n: int = 15,
) -> dict:
    """Screen sector leaders and return fresh names NOT already in the book.

    book: holdings to exclude; defaults to PORTFOLIO_TICKERS env.
    sectors: GICS sectors to scan; if omitted, resolves the sectors the book is
             exposed to via yfinance.
    max_per_sector: candidates to evaluate per sector (screener depth).
    top_n: cap on returned names.

    Returns {sectors_scanned, held_excluded, candidates:[...]}. Each candidate:
    ticker, name, sector, score (0-100), price, pe_trailing, roe, analyst_rating.
    """
    from stock_screener import StockScreener

    book = [t.upper() for t in (book or _book_from_env())]
    held = set(book)

    if not sectors:
        sectors = _sectors_for_book(book)
    if not sectors:
        return {"sectors_scanned": [], "held_excluded": len(held), "candidates": [],
                "note": "Could not resolve any sectors to scan."}

    screener = StockScreener()
    found = []
    for sec in sectors:
        try:
            res = screener.screen_sector(sector=sec, max_stocks=int(max_per_sector))
            for s in (res.titans or []):
                if s.ticker.upper() in held:
                    continue
                found.append({
                    "ticker": s.ticker,
                    "name": s.name,
                    "sector": sec,
                    "score": getattr(s, "composite_score", 0.0),
                    "price": getattr(s, "price", None),
                    "pe_trailing": s.pe_trailing,
                    "roe": s.roe,
                    "analyst_rating": s.analyst_rating,
                })
        except Exception:
            continue

    found.sort(key=lambda c: c.get("score", 0), reverse=True)
    return {
        "sectors_scanned": sectors,
        "held_excluded": len(held),
        "candidates": found[:top_n],
        "note": ("Quality score only (fundamentals + analyst rating) — a screening "
                 "rank, NOT a timing call. Run the full per-stock stack + entry gate "
                 "before acting."),
    }


def _sectors_for_book(book: list[str]) -> list[str]:
    """Resolve the distinct GICS sectors a book is exposed to (yfinance)."""
    import yfinance as yf
    seen = []
    for tk in book:
        try:
            sec = (yf.Ticker(tk).info or {}).get("sector")
        except Exception:
            sec = None
        if sec and sec not in seen:
            seen.append(sec)
    return seen


if __name__ == "__main__":  # smoke test / CLI
    import json
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else "add"
    if cmd == "add":
        print(json.dumps(scan_add_to_book(), indent=2, default=str))
    elif cmd == "new":
        secs = sys.argv[2].split(",") if len(sys.argv) > 2 else None
        print(json.dumps(scan_new_names(sectors=secs), indent=2, default=str))
