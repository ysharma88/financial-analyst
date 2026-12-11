"""Pre-market brief — the market-open read layered on the regime scan.

Shared logic for app.py (Portfolio Cockpit expander) and mcp_server.py
(`premarket_brief` tool). Both call:

    run(book=None, with_sentiment=True, per_feed=4) -> dict

Return shape (what the consumers dereference):
    tape:      {stance: RISK_ON|RISK_OFF|FLAT|UNKNOWN,
                futures: [{label, symbol, last, change}], vix: {level, regime} | None}
    gaps:      [{ticker, last, prev_close, gap, trigger_flag}]   sorted by |gap|
    news:      {headlines: [{title, source, link, matches, reads_through_to}]}
    sentiment: {ticker: {score, label, n}}    on-subject movers/in-news names only
    notes:     [str]  honest-degradation notes (what was skipped and why)
    error:     str    only when nothing at all could be produced

Design: tape/gaps/relevance are deterministic math. The LLM (via the existing
NewsSentimentAnalyzer -> llm_provider seam) only scores fetched headlines; it
never sets levels or flags. Every leg degrades independently — a dead news feed
or offline LLM drops that leg with a note, never the whole brief.
Not investment advice.
"""
from __future__ import annotations

import datetime
import logging
import os
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

_FUTURES = [("S&P", "ES=F"), ("Nasdaq", "NQ=F"), ("Dow", "YM=F"), ("Russell", "RTY=F")]
_VIX = "^VIX"
_GAP_MOVER = 0.02          # |gap| >= 2% counts as a mover (matches the UI's "notable" cut)
_STANCE_BAND = 0.003       # avg ES/NQ move beyond ±0.3% sets RISK_ON / RISK_OFF
_MAX_SENTIMENT = 6         # cap LLM calls per brief


# ── prices ────────────────────────────────────────────────────────────────────
def _last_vs_prior_close(symbols: list[str]) -> dict[str, dict[str, Optional[float]]]:
    """Latest print (incl. pre/post-market) vs the prior session's close.

    Prior close = last daily close dated BEFORE the latest intraday bar's date,
    so it is correct both pre-open (latest bar = today's pre-market) and
    intraday (daily frame already holds a partial row for today).
    """
    out: dict[str, dict[str, Optional[float]]] = {s: {"last": None, "prev_close": None} for s in symbols}
    if not symbols:
        return out
    try:
        import yfinance as yf
        daily = yf.download(symbols, period="7d", interval="1d", progress=False,
                            auto_adjust=False, group_by="ticker", threads=True)
        intra = yf.download(symbols, period="2d", interval="5m", prepost=True, progress=False,
                            auto_adjust=False, group_by="ticker", threads=True)
    except Exception as exc:
        logger.warning("premarket price fetch failed: %s", exc)
        return out

    def _col(frame, sym):
        try:
            return frame[sym]["Close"].dropna() if len(symbols) > 1 else frame["Close"].dropna()
        except Exception:
            return None

    for s in symbols:
        ic, dc = _col(intra, s), _col(daily, s)
        if ic is None or dc is None or ic.empty or dc.empty:
            continue
        last_ts = ic.index[-1]
        last_day = last_ts.tz_convert("America/New_York").date() if last_ts.tzinfo else last_ts.date()
        prior = [v for ts, v in dc.items() if ts.date() < last_day]
        out[s] = {"last": float(ic.iloc[-1]), "prev_close": float(prior[-1]) if prior else None}
    return out


def _chg(px: dict) -> Optional[float]:
    last, prev = px.get("last"), px.get("prev_close")
    return (last / prev - 1) if last and prev else None


# ── tape ──────────────────────────────────────────────────────────────────────
def _vix_regime(level: float) -> str:
    return "calm" if level < 15 else "normal" if level < 20 else "elevated" if level < 30 else "stress"


def _tape(prices: dict) -> dict[str, Any]:
    futures = []
    for label, sym in _FUTURES:
        p = prices.get(sym, {})
        futures.append({"label": label, "symbol": sym, "last": p.get("last"), "change": _chg(p)})
    v = prices.get(_VIX, {}).get("last")
    vix = {"level": round(v, 2), "regime": _vix_regime(v)} if v else None

    core = [f["change"] for f in futures if f["symbol"] in ("ES=F", "NQ=F") and f["change"] is not None]
    if not core:
        stance = "UNKNOWN"
    else:
        avg = sum(core) / len(core)
        stance = "RISK_ON" if avg > _STANCE_BAND else "RISK_OFF" if avg < -_STANCE_BAND else "FLAT"
        if vix and vix["regime"] in ("elevated", "stress") and avg < 0:
            stance = "RISK_OFF"   # a red tape on an elevated VIX is risk-off even if small
    return {"stance": stance, "futures": futures, "vix": vix}


# ── gaps vs pre-committed triggers ──────────────────────────────────────────────
def _gaps(book: list[str], prices: dict) -> list[dict[str, Any]]:
    try:
        import regime_module as _r
        triggers = _r.load_regime().get("triggers", {})
        classify = _r._classify
    except Exception:
        triggers, classify = {}, None

    rows = []
    for t in book:
        p = prices.get(t, {})
        last, prev = p.get("last"), p.get("prev_close")
        gap = _chg(p)
        flag = None
        cfg = triggers.get(t)
        # Flag only when the gap pushes the name INTO a new trigger state — a name
        # already sitting in a zone at the prior close is the regime scan's job.
        if classify and cfg and last and prev:
            now, before = classify(last, cfg), classify(prev, cfg)
            if now["status"] not in ("HOLD", "NO_PRICE") and now["status"] != before["status"]:
                flag = f"→ {now['status'].replace('_', ' ')}: {now['detail']}"
        rows.append({"ticker": t, "last": last, "prev_close": prev,
                     "gap": round(gap, 4) if gap is not None else None, "trigger_flag": flag})
    rows.sort(key=lambda r: -abs(r["gap"]) if r["gap"] is not None else 1)
    return rows


# ── news + supply-chain read-through ────────────────────────────────────────────
def _alias_patterns(tickers: set[str]) -> dict[str, list[re.Pattern]]:
    """Whole-word patterns per ticker. Symbols match case-sensitively (so "TEAM"
    or "MU" in caps, not the words "team"/"mu"); names/aliases case-insensitively."""
    try:
        from reading_feeds import _TICKER_ALIASES as aliases
    except Exception:
        aliases = {}
    try:
        from supply_graph import _name
    except Exception:
        _name = lambda t: t   # noqa: E731
    pats: dict[str, list[re.Pattern]] = {}
    for t in tickers:
        ps = [re.compile(rf"\b{re.escape(t)}\b")]
        names = {a.strip() for a in aliases.get(t, [])}
        nm = (_name(t) or "").strip()
        if nm and nm.upper() != t:
            names.add(nm)
        for n in names:
            if len(n) >= 3:
                ps.append(re.compile(rf"\b{re.escape(n)}\b", re.IGNORECASE))
        pats[t] = ps
    return pats


def _news(book: list[str], per_feed: int) -> tuple[list[dict[str, Any]], Optional[str]]:
    try:
        import reading_feeds
        import supply_graph
    except Exception as exc:
        return [], f"news leg skipped: {exc}"

    # Read-through follows the supply chain only (suppliers/customers). Competitor
    # edges are excluded: in a mega-cap book nearly everyone competes with
    # everyone, so they'd tag every headline as reading through to the whole book.
    neigh: dict[str, set[str]] = {}
    for t in book:
        try:
            n = supply_graph.neighbors(t)
            neigh[t] = {x["ticker"] for k in ("suppliers", "customers") for x in n[k]}
        except Exception:
            neigh[t] = set()
    universe = set(book) | set().union(*neigh.values()) if neigh else set(book)

    try:
        dig = reading_feeds.get_market_reading(tickers=sorted(universe), per_feed=per_feed)
    except Exception as exc:
        return [], f"news feeds unavailable: {exc}"

    items = []
    for src in dig.get("by_source", []):
        items.extend(src.get("items", []))
    pats = _alias_patterns(universe)

    seen, heads = set(), []
    for it in items:
        title = it.get("title", "")
        key = title.lower().strip()
        if not title or key in seen:
            continue
        seen.add(key)
        blob = f"{title} {it.get('summary', '')}"
        hit = sorted(t for t, ps in pats.items() if any(p.search(blob) for p in ps))
        if not hit:
            continue   # macro-only or substring false positive — not about the book
        reads = sorted(h for h in book if h not in hit and neigh.get(h, set()) & set(hit))
        heads.append({"title": title, "source": it.get("source", ""), "link": it.get("link", ""),
                      "matches": hit, "reads_through_to": reads})
    # direct book hits first, then read-through-only stories
    heads.sort(key=lambda h: (-len(set(h["matches"]) & set(book)), -len(h["reads_through_to"])))
    skipped = dig.get("feeds_skipped") or []
    note = f"{len(skipped)} feed(s) unreachable: {', '.join(skipped)}" if skipped else None
    return heads, note


# ── sentiment on movers / in-news names ─────────────────────────────────────────
def _sentiment(names: list[str]) -> tuple[dict[str, dict], Optional[str]]:
    try:
        import llm_provider
        if not llm_provider.active_provider():
            return {}, "sentiment skipped: no LLM provider configured"
        from news_sentiment import NewsSentimentAnalyzer
    except Exception as exc:
        return {}, f"sentiment skipped: {exc}"
    out = {}
    an = NewsSentimentAnalyzer()
    for t in names[:_MAX_SENTIMENT]:
        try:
            r = an.analyze(t)
        except Exception:
            continue
        on_subj = r.bullish_count + r.bearish_count + r.neutral_count
        if on_subj >= 1:   # same on-subject guard as the reasoning engine
            out[t] = {"score": r.overall_sentiment, "label": r.sentiment_label, "n": on_subj}
    return out, None


# ── entry point ───────────────────────────────────────────────────────────────
def run(book: Optional[list[str]] = None, with_sentiment: bool = True,
        per_feed: int = 4) -> dict[str, Any]:
    if not book:
        book = [t.strip().upper() for t in os.getenv("PORTFOLIO_TICKERS", "").split(",") if t.strip()]
    book = [t.upper() for t in book]
    if not book:
        return {"error": "no holdings — pass tickers or set PORTFOLIO_TICKERS"}

    notes: list[str] = []
    prices = _last_vs_prior_close(book + [s for _, s in _FUTURES] + [_VIX])
    tape = _tape(prices)
    gaps = _gaps(book, prices)
    if all(g["gap"] is None for g in gaps) and tape["stance"] == "UNKNOWN":
        return {"error": "price feed unavailable — no quotes for the book or futures"}
    missing = [g["ticker"] for g in gaps if g["gap"] is None]
    if missing:
        notes.append(f"no quote for: {', '.join(missing)}")

    headlines, n_note = _news(book, per_feed)
    if n_note:
        notes.append(n_note)

    sentiment: dict[str, dict] = {}
    if with_sentiment:
        movers = [g["ticker"] for g in gaps if g["gap"] is not None and abs(g["gap"]) >= _GAP_MOVER]
        in_news = [t for h in headlines for t in h["matches"] if t in book]
        names = list(dict.fromkeys(movers + in_news))
        sentiment, s_note = _sentiment(names)
        if s_note:
            notes.append(s_note)

    return {
        "as_of": datetime.datetime.now().isoformat(timespec="seconds"),
        "book": book,
        "tape": tape,
        "gaps": gaps,
        "news": {"headlines": headlines},
        "sentiment": sentiment,
        "notes": notes,
        "disclaimer": "Decision-support only. Not investment advice.",
    }


if __name__ == "__main__":
    import json
    import sys
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    print(json.dumps(run(with_sentiment="--no-sent" not in sys.argv), indent=2, default=str))
