"""Thesis Ledger — memory of your OWN reasoning over time.

WHY THIS EXISTS (the personalization moat)
------------------------------------------
A Bloomberg terminal is stateless about YOU. It will never say "you were bearish
NVDA governance in January — here's what changed since." That memory of your own
evolving thesis is the one thing a terminal structurally cannot give you, and
it's a genuine edge: most bad decisions come from forgetting what you originally
believed and why.

This is deliberately DIFFERENT from the two existing stores:
  * recommendations_store.py tracks action -> forward RETURN (did the call pay?).
  * signal_journal.py tracks discrete ALERTS -> outcome (did SELL_NOW precede a drop?).
Neither captures the THESIS — the qualitative reasoning state at a moment: the
per-layer stances, the cross-signal contradictions, the bull/bear. This module
snapshots exactly that, and its high-value operation is the DIFF: compare two
snapshots and surface what actually changed in the reasoning — stance flips, new
or resolved tensions, alignment shifts, price move.

DESIGN
------
* One SQLite table `thesis_snapshots`, JSON payload per snapshot, keyed by
  (ticker, as_of_date). Re-snapshotting the same day is idempotent (upsert).
* Reuses the contradiction meta-layer for stances/tensions and intelligence_note
  for the bull/bear — no new analysis logic here; this is pure memory + diff.
* diff() is plain data reasoning (no LLM). narrate() optionally routes a prose
  summary through the engine-agnostic llm_provider seam.
* Never raises on the read/diff path; a bad payload is skipped.

API:
    snapshot(ticker, use_ai=False, as_of_date=None) -> dict     # capture + store
    history(ticker, limit=20) -> list[dict]                     # newest first
    diff(ticker, since=None) -> dict                            # latest vs prior/since
    narrate(diff_result, use_ai=True) -> str                    # prose "what changed"
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from datetime import date, datetime
from typing import Any, Optional

logger = logging.getLogger(__name__)

_DEFAULT_DB = os.path.join(os.path.dirname(__file__), "cache", "thesis_ledger.db")


def _db_path() -> str:
    # Reuse the same override knob as recommendations_store's neighbourhood, but a
    # distinct file so the thesis history is independent of the outcomes DB.
    return os.environ.get("THESIS_LEDGER_DB", _DEFAULT_DB)


def _connect():
    path = _db_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS thesis_snapshots (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker       TEXT NOT NULL,
            as_of_date   TEXT NOT NULL,
            price        REAL,
            verdict      TEXT,
            net_score    REAL,
            payload      TEXT NOT NULL,
            created_at   TEXT NOT NULL,
            UNIQUE(ticker, as_of_date)
        )
        """
    )
    con.commit()
    return con


# ── capture ──────────────────────────────────────────────────────────────────
def _build_payload(ticker: str) -> dict[str, Any]:
    """Assemble the thesis state: contradiction map (stances+tensions) + bull/bear.

    Runs the intelligence stack once, reuses the contradiction meta-layer, and
    lifts the bull/bear bullets straight from the deterministic template so the
    snapshot is a faithful record of what the engine believed that day.
    """
    import intelligence_note as inote
    import contradiction as contra

    bundle = inote._gather(ticker, 100_000.0)
    layers = bundle.get("layers") or {}
    c = contra.detect(layers)

    # Reduce stances to a compact {layer_key: {stance, strength, reason, score}}.
    # We keep the numeric ``score`` too: it's what the validation loop correlates
    # against forward returns (recommendations_store, source='thesis') to learn
    # each layer's empirical weight. 'diffing' only reads stance/strength; the
    # score is carried purely for that measurement.
    stances = {k: {"stance": v.get("stance"), "strength": v.get("strength"),
                   "reason": v.get("reason"), "layer": v.get("layer"),
                   "score": v.get("score")}
               for k, v in (c.get("stances") or {}).items()}
    tensions = [{"tension": t.get("tension"), "severity": t.get("severity")}
                for t in (c.get("contradictions") or [])]

    return {
        "ticker": ticker.upper(),
        "price": bundle.get("price"),
        "company": bundle.get("company"),
        "alignment": c.get("alignment") or {},
        "stances": stances,
        "tensions": tensions,
        "headline": c.get("headline"),
    }


def snapshot(ticker: str, use_ai: bool = False,
             as_of_date: Optional[str] = None) -> dict[str, Any]:
    """Capture the current thesis for a ticker and store it. Idempotent per day.

    ``use_ai`` is accepted for API symmetry; capture itself is deterministic —
    narration is a separate, explicit step (see narrate()).
    """
    as_of_date = as_of_date or date.today().isoformat()
    try:
        payload = _build_payload(ticker)
    except Exception as exc:
        logger.debug("thesis snapshot build failed for %s: %s", ticker, exc)
        return {"error": f"could not build thesis for {ticker}: {exc}"}

    al = payload.get("alignment") or {}
    con = _connect()
    try:
        con.execute(
            """
            INSERT INTO thesis_snapshots
                (ticker, as_of_date, price, verdict, net_score, payload, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticker, as_of_date) DO UPDATE SET
                price=excluded.price, verdict=excluded.verdict,
                net_score=excluded.net_score, payload=excluded.payload,
                created_at=excluded.created_at
            """,
            (ticker.upper(), as_of_date, payload.get("price"),
             al.get("verdict"), al.get("net_score"),
             json.dumps(payload), datetime.utcnow().isoformat(timespec="seconds")),
        )
        con.commit()
    finally:
        con.close()

    # Feed the validation loop: record this day's per-layer stance scores as a
    # 'thesis' recommendation so recommendations_store can later resolve forward
    # returns and measure each layer's IC (-> empirical weights). Best-effort and
    # fully decoupled — a store failure must never break the snapshot itself.
    _record_for_validation(ticker, as_of_date, payload, al)

    return {"ticker": ticker.upper(), "as_of_date": as_of_date,
            "stored": True, "headline": payload.get("headline"),
            "verdict": al.get("verdict"),
            "snapshot_count": len(history(ticker, limit=1000))}


def _record_for_validation(ticker: str, as_of_date: str, payload: dict, al: dict) -> None:
    """Mirror the per-layer stance scores into recommendations_store (source
    'thesis') so forward-return outcomes can later calibrate layer weights.

    The 'action' is derived from the net lean purely to reuse the store's
    hit-rate machinery; the load-bearing data is ``pillar_scores`` (per-layer
    signed scores) which layer_performance_report correlates against returns.
    """
    try:
        import recommendations_store as store
    except Exception as exc:
        logger.debug("validation record skipped (no store): %s", exc)
        return
    try:
        pillar_scores = {k: v.get("score") for k, v in (payload.get("stances") or {}).items()
                         if v.get("score") is not None}
        if not pillar_scores:
            return
        net = al.get("net_score") or 0.0
        action = "BUY" if net > 0.5 else "SELL" if net < -0.5 else "HOLD"
        store.record(
            ticker=ticker, action=action,
            composite_score=net, confidence=al.get("verdict"),
            price_at_reco=payload.get("price"),
            pillar_scores=pillar_scores,
            as_of_date=as_of_date, source="thesis",
        )
    except Exception as exc:  # never let validation bookkeeping break a snapshot
        logger.debug("validation record failed for %s: %s", ticker, exc)


# ── read ───────────────────────────────────────────────────────────────────────
def history(ticker: str, limit: int = 20) -> list[dict]:
    """Return snapshots for a ticker, newest first."""
    con = _connect()
    try:
        cur = con.cursor()
        cur.execute(
            "SELECT * FROM thesis_snapshots WHERE ticker=? ORDER BY as_of_date DESC LIMIT ?",
            (ticker.upper(), limit),
        )
        rows = cur.fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["payload"] = json.loads(d["payload"])
            except Exception:
                d["payload"] = {}
            out.append(d)
        return out
    finally:
        con.close()


def _pick_baseline(rows: list[dict], since: Optional[str]) -> Optional[dict]:
    """Choose the snapshot to compare the latest against.

    With ``since`` (ISO date), pick the newest snapshot on/before that date;
    otherwise pick the immediately-prior snapshot (index 1, since rows[0] is
    the latest).
    """
    if since:
        for r in rows[1:]:  # skip latest
            if r["as_of_date"] <= since:
                return r
        # nothing at/before `since`; fall back to the oldest available prior
        return rows[-1] if len(rows) > 1 else None
    return rows[1] if len(rows) > 1 else None


# ── the value: diff ──────────────────────────────────────────────────────────
def diff(ticker: str, since: Optional[str] = None) -> dict[str, Any]:
    """Diff the latest thesis against a prior one — 'what changed since'.

    Surfaces: stance FLIPS per layer, tensions that APPEARED or RESOLVED, the
    alignment verdict change, and the price move between the two snapshots.
    """
    rows = history(ticker, limit=1000)
    if not rows:
        return {"ticker": ticker.upper(), "error": "no snapshots yet — run snapshot() first"}
    latest = rows[0]
    baseline = _pick_baseline(rows, since)
    if not baseline:
        return {"ticker": ticker.upper(), "error": "only one snapshot — nothing to diff against",
                "as_of": latest["as_of_date"], "headline": (latest["payload"] or {}).get("headline")}

    lp = latest["payload"] or {}
    bp = baseline["payload"] or {}
    l_st = lp.get("stances") or {}
    b_st = bp.get("stances") or {}

    # 1. stance flips (and new / dropped layers)
    flips = []
    for key in sorted(set(l_st) | set(b_st)):
        old = (b_st.get(key) or {}).get("stance")
        new = (l_st.get(key) or {}).get("stance")
        label = (l_st.get(key) or b_st.get(key) or {}).get("layer", key)
        if old != new:
            flips.append({"layer": label, "from": old or "n/a", "to": new or "n/a",
                          "now_because": (l_st.get(key) or {}).get("reason")})

    # 2. tension appeared / resolved
    l_ten = {t["tension"]: t.get("severity") for t in (lp.get("tensions") or [])}
    b_ten = {t["tension"]: t.get("severity") for t in (bp.get("tensions") or [])}
    appeared = [{"tension": t, "severity": s} for t, s in l_ten.items() if t not in b_ten]
    resolved = [{"tension": t, "severity": s} for t, s in b_ten.items() if t not in l_ten]
    escalated = [{"tension": t, "from": b_ten[t], "to": l_ten[t]}
                 for t in l_ten if t in b_ten and b_ten[t] != l_ten[t]]

    # 3. verdict + price move
    l_al = lp.get("alignment") or {}
    b_al = bp.get("alignment") or {}
    verdict_change = None
    if l_al.get("verdict") != b_al.get("verdict"):
        verdict_change = {"from": b_al.get("verdict"), "to": l_al.get("verdict")}
    price_move = None
    if lp.get("price") and bp.get("price"):
        try:
            price_move = {"from": bp["price"], "to": lp["price"],
                          "pct": round((lp["price"] / bp["price"] - 1) * 100, 2)}
        except Exception:
            price_move = None

    material = bool(flips or appeared or resolved or escalated or verdict_change)
    return {
        "ticker": ticker.upper(),
        "from_date": baseline["as_of_date"], "to_date": latest["as_of_date"],
        "material_change": material,
        "verdict_change": verdict_change,
        "verdict_now": l_al.get("verdict"),
        "stance_flips": flips,
        "tensions_appeared": appeared,
        "tensions_resolved": resolved,
        "tensions_escalated": escalated,
        "price_move": price_move,
        "summary": _diff_summary(ticker, baseline["as_of_date"], flips, appeared,
                                 resolved, escalated, verdict_change, price_move),
    }


def _diff_summary(ticker, from_date, flips, appeared, resolved, escalated,
                  verdict_change, price_move) -> str:
    parts = [f"Since {from_date}:"]
    if verdict_change:
        parts.append(f"overall read moved from '{verdict_change['from']}' to "
                     f"'{verdict_change['to']}'.")
    for f in flips:
        parts.append(f"{f['layer']} flipped {f['from']}→{f['to']} ({f.get('now_because','')}).")
    for a in appeared:
        parts.append(f"NEW {a['severity']} tension: {a['tension']}.")
    for e in escalated:
        parts.append(f"{e['tension']} tension {e['from']}→{e['to']}.")
    for r in resolved:
        parts.append(f"RESOLVED: {r['tension']} tension cleared.")
    if price_move:
        parts.append(f"Price {price_move['pct']:+.1f}% "
                     f"(${price_move['from']:.2f}→${price_move['to']:.2f}).")
    if len(parts) == 1:
        parts.append("no material change in the thesis — signals stable.")
    return " ".join(parts)


# ── optional prose narration (engine-agnostic) ──────────────────────────────────
def narrate(diff_result: dict, use_ai: bool = True) -> str:
    """Turn a diff into a short 'what changed and what to do' note.

    Uses the configured LLM via the llm_provider seam when available; otherwise
    returns the deterministic diff summary.
    """
    if diff_result.get("error"):
        return diff_result["error"]
    base = diff_result.get("summary", "")
    if not use_ai:
        return base
    try:
        import llm_provider
    except Exception:
        return base
    if not llm_provider.active_provider():
        return base
    system = ("You are the analyst's own memory. Given how a thesis changed between two "
              "dates, tell them plainly what shifted and whether it strengthens or weakens "
              "the case. Be concise and decision-useful; do not invent data.")
    prompt = f"""The thesis for {diff_result['ticker']} changed between {diff_result.get('from_date')} \
and {diff_result.get('to_date')}. Here is the structured diff:

{json.dumps({k: diff_result.get(k) for k in
             ('verdict_change','stance_flips','tensions_appeared','tensions_resolved',
              'tensions_escalated','price_move')}, indent=2, default=str)[:2000]}

In under 150 words: what materially changed, and does it STRENGTHEN, WEAKEN, or leave
the thesis unchanged? End with one line: "Watch: <the single thing to monitor next>"."""
    text = llm_provider.complete(prompt, system=system, max_tokens=400, temperature=0.3)
    return text or base


def _state_summary(ticker: str, payload: dict) -> str:
    """Deterministic one-liner describing the CURRENT thesis state — the fallback
    when no LLM provider is active. Purely mechanical: verdict + stance tally +
    the single sharpest tension, if any."""
    al = payload.get("alignment") or {}
    stances = payload.get("stances") or {}
    tensions = payload.get("tensions") or []
    bull = sum(1 for v in stances.values() if v.get("stance") == "BULLISH")
    bear = sum(1 for v in stances.values() if v.get("stance") == "BEARISH")
    neut = sum(1 for v in stances.values() if v.get("stance") == "NEUTRAL")
    parts = [f"{ticker.upper()}: {al.get('verdict', 'no verdict')} "
             f"(net {al.get('net_score', 0.0):+.2f}) — "
             f"{bull} bullish / {bear} bearish / {neut} neutral across layers."]
    if tensions:
        sev_rank = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
        top = max(tensions, key=lambda t: sev_rank.get(t.get("severity"), 0))
        parts.append(f"Sharpest tension: {top.get('tension')} ({top.get('severity')}).")
    return " ".join(parts)


def narrate_state(payload: dict, ticker: str = "", use_ai: bool = True) -> str:
    """Turn the CURRENT thesis state into a short 'so what' — resolve, don't list.

    Unlike narrate() (which describes CHANGE and needs two snapshots), this reads
    a single payload and fires every time, including first view. The model's job
    is to WEIGH the signals into a net read and name the one load-bearing
    assumption — NOT to enumerate every layer (the tab already shows those).

    Same engine-agnostic seam and fallback contract as narrate(): returns the
    deterministic _state_summary() when use_ai is off, no provider is active, or
    the model returns nothing. The model only ever phrases facts it is handed.
    """
    if not payload:
        return ""
    tk = (ticker or payload.get("ticker") or "").upper()
    base = _state_summary(tk, payload)
    if not use_ai:
        return base
    try:
        import llm_provider
    except Exception:
        return base
    if not llm_provider.active_provider():
        return base

    al = payload.get("alignment") or {}
    # Hand the model only the compact deterministic facts — never raw data it
    # could over-read. Trim stance reasons so the prompt stays lean.
    compact = {
        "verdict": al.get("verdict"),
        "net_score": al.get("net_score"),
        "stances": [
            {"layer": v.get("layer") or k, "stance": v.get("stance"),
             "strength": v.get("strength"), "why": (v.get("reason") or "")[:120]}
            for k, v in (payload.get("stances") or {}).items()
        ],
        "tensions": payload.get("tensions") or [],
    }
    system = ("You are the analyst's own judgement. Given the current signed stances of "
              "~11 independent equity-analysis layers and the tensions between them, RESOLVE "
              "the picture into a net read — do NOT list or restate every layer (the analyst "
              "already sees the table). Weigh what matters, name the single load-bearing "
              "assumption the thesis rests on, and be decision-useful. Do not invent data.")
    prompt = f"""Current thesis state for {tk}:

{json.dumps(compact, indent=2, default=str)[:2500]}

In under 90 words: what does this ADD UP TO (bull case vs the drag), and what is the ONE
assumption or swing factor the read depends on? Lead with the net judgement, not a recap.
End with one line: "Watch: <the single thing that would change this read>"."""
    text = llm_provider.complete(prompt, system=system, max_tokens=300, temperature=0.3)
    return text or base


if __name__ == "__main__":
    import sys
    try:
        from dotenv import load_dotenv
        load_dotenv(override=True)
    except Exception:
        pass
    cmd = sys.argv[1] if len(sys.argv) > 1 else "snapshot"
    tk = sys.argv[2] if len(sys.argv) > 2 else "NVDA"
    if cmd == "snapshot":
        print(json.dumps(snapshot(tk), indent=2, default=str))
    elif cmd == "history":
        for h in history(tk):
            al = (h["payload"] or {}).get("alignment") or {}
            print(f"  {h['as_of_date']}  ${h['price']}  {al.get('verdict','')}")
    elif cmd == "diff":
        since = sys.argv[3] if len(sys.argv) > 3 else None
        print(json.dumps(diff(tk, since=since), indent=2, default=str))
    elif cmd == "narrate":
        print(narrate(diff(tk)))
    elif cmd == "state":
        rows = history(tk, limit=1)
        if rows:
            print(narrate_state(rows[0]["payload"], ticker=tk))
        else:
            print(f"no snapshot for {tk} yet — run snapshot first")
    else:
        print("usage: thesis_ledger.py [snapshot|history|diff|narrate|state] TICKER [since]")
