"""Disciplined Regime & Weekend-Prep Module.

Phase 2 of the financial-analyst module: converts assessments into pre-committed,
rules-based actions. Where the forensic engine answers "what is this worth?", this
module answers "given my rules, what do I DO — and am I allowed to?".

Design:
  * State (buckets, per-position triggers, discipline rules) persists to
    portfolio/regime_state.json — the single source of truth, seeded from the
    Sep-2026 assessment on first run.
  * Pure logic here; the MCP layer (mcp_server.py) wraps these as tools so it
    integrates natively with the existing ~40-tool financial-analyst server.
  * Live prices via yfinance (same dependency the rest of the module uses),
    isolated in _live_prices so it degrades gracefully when offline.

Exposed API (all return plain dicts → JSON-friendly for MCP):
    load_regime()                      -> full regime state
    regime_check(holdings=None)        -> live scan of every position vs its triggers
    evaluate_thesis_break(ticker, ...) -> is a HOLD now a SELL? (2-of-N rule)
    weekend_prep(now_iso)              -> the 4-pass checklist + confirmed calendar
    update_trigger(ticker, **levels)   -> weekend-only edit of a trigger line
    get_rules()                        -> the 7 discipline rules + bucket map
"""
from __future__ import annotations

import datetime
import json
import os
from typing import Any, Optional

# ── paths ─────────────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
PORTFOLIO_DIR = os.path.join(_HERE, "portfolio")
STATE_PATH = os.path.join(PORTFOLIO_DIR, "regime_state.json")

# ── seed state (from the Sep-5 2026 assessment; edited only via update_trigger) ─
_SEED: dict[str, Any] = {
    "version": 1,
    "seeded_from": "Sep-5 2026 forensic assessment",
    "buckets": {
        "core_compounder": {
            "tickers": ["TSM", "NVDA", "AAPL", "MSFT", "GOOGL"],
            "horizon": "3-5yr+",
            "behavior": "Hold through volatility. Add on macro dips. Exit only on thesis break.",
        },
        "high_conviction_cyclical": {
            "tickers": ["SKHY"],
            "horizon": "12-24mo",
            "behavior": "Add on dips into zone, trim into spikes. Manage 2.4-beta ride via sizing.",
        },
        "cyclical_turnaround": {
            "tickers": ["AMD", "INTC"],
            "horizon": "12-24mo",
            "behavior": "Prove-it names. Add only above key MAs. Tight thesis checkpoints.",
        },
        "watch_trim": {
            "tickers": ["BABA", "NKE", "TSLA"],
            "horizon": "n/a",
            "behavior": "Weakest scores. Funding sources for adds. Defined exit lines.",
        },
        "tracker": {
            "tickers": ["AMZN", "META", "IBKR", "TEAM", "NFLX", "UBER", "ONON"],
            "horizon": "n/a",
            "behavior": "Positions of observation, not conviction. No active management.",
        },
    },
    # per-ticker pre-committed levels. null = not applicable.
    "triggers": {
        "TSM":  {"hard_stop": 372.72, "add_lo": None,  "add_hi": 411.0, "trim": 554.0,
                 "checkpoint": "Piotroski 9/9. Exit only on margin/foundry-share break. Highest quality held."},
        "SKHY": {"hard_stop": 133.80, "add_lo": 156.0, "add_hi": 160.0, "trim": 247.0,
                 "checkpoint": "HBM4 competitiveness + DRAM pricing. FX (won) moves are NOT thesis moves."},
        "NVDA": {"hard_stop": None,   "add_lo": 209.0, "add_hi": 219.0, "trim": None,
                 "checkpoint": "AI-capex cycle. Watch hyperscaler capex guidance. Trailing 20% stop."},
        "AAPL": {"hard_stop": 290.0,  "add_lo": None,  "add_hi": None,  "trim": None,
                 "checkpoint": "Services growth primary; hardware cycle secondary."},
        "MSFT": {"hard_stop": None,   "add_lo": None,  "add_hi": None,  "trim": None,
                 "checkpoint": "Azure/AI-capex. Core hold."},
        "GOOGL":{"hard_stop": 308.0,  "add_lo": None,  "add_hi": None,  "trim": None,
                 "checkpoint": "Sector-rotation sensitive. Flipped to BUY Sep-5 after 4 HOLD runs."},
        "AMD":  {"hard_stop": 401.0,  "add_lo": 503.0, "add_hi": None,  "trim": 614.0,
                 "checkpoint": "Must reclaim 50-DMA (~$503) before aggressive adds."},
        "INTC": {"hard_stop": 77.0,   "add_lo": 82.41, "add_hi": 82.41, "trim": 115.0,
                 "checkpoint": "Foundry milestones. Weakest turnaround; first to cut for cash."},
        "BABA": {"hard_stop": 92.0,   "add_lo": None,  "add_hi": None,  "trim": 118.0,
                 "checkpoint": "Distress-zone Altman (1.59) + Piotroski 3/9. No adds. Trim into bounces."},
        "NKE":  {"hard_stop": 34.0,   "add_lo": None,  "add_hi": None,  "trim": None,
                 "checkpoint": "Oil-margin pressure + weakest score (Sep-5). Watch-only; trim candidate."},
        "TSLA": {"hard_stop": None,   "add_lo": None,  "add_hi": None,  "trim": None,
                 "checkpoint": "Watch bucket. High beta; no active thesis."},
    },
    "rules": [
        "No unplanned buys — a buy must map to a pre-decided add-zone level.",
        "No averaging down on a thesis break — add only on macro/price dips of a name whose fundamentals are intact.",
        "Trim to fund, don't add net exposure blindly — new semi adds funded by trimming the watch bucket.",
        "Size for the drawdown, not the target — SKHY (vol ~126%) sized so a -35% drawdown is survivable.",
        "Governance CRITICAL flags on mega-caps are ignored (ISS-model artifact).",
        "One decision-journal entry per action: date, name, action, rule invoked, reason.",
        "Weekend-only rule changes — levels/theses revised Sat/Sun, never intraday.",
    ],
    "thesis_break": {
        "rule": "A name exits the book (regardless of price) when 2+ conditions are met.",
        "conditions": [
            "Fundamental score negative for 2+ consecutive runs.",
            "Altman in distress zone AND Piotroski <= 3.",
            "Structural thesis catalyst invalidated (e.g. HBM demand collapse; foundry roadmap failure).",
            "Price closes below the hard-stop line.",
        ],
    },
    # confirmed forward calendar — verify live each week; dates drift.
    "calendar": {
        "fomc_2026": ["2026-09-15/16 (with SEP/dot-plot)", "2026-10-27/28", "2026-12-08/09 (with SEP)"],
        "notes": [
            "August CPI historically ~Sep 10-11 — CONFIRM live before trading around it.",
            "Oracle & Adobe earnings mid-Sep read through to AI-capex / semis.",
        ],
    },
    "history": [],  # audit trail of update_trigger edits
}


# ── persistence ─────────────────────────────────────────────────────────────
def load_regime() -> dict[str, Any]:
    """Load regime state, seeding the file on first run."""
    os.makedirs(PORTFOLIO_DIR, exist_ok=True)
    if not os.path.exists(STATE_PATH):
        _save(_SEED)
        return json.loads(json.dumps(_SEED))
    with open(STATE_PATH) as f:
        return json.load(f)


def _save(state: dict[str, Any]) -> None:
    os.makedirs(PORTFOLIO_DIR, exist_ok=True)
    with open(STATE_PATH, "w") as f:
        json.dump(state, f, indent=2)


def _bucket_of(state: dict, ticker: str) -> Optional[str]:
    for name, b in state["buckets"].items():
        if ticker in b["tickers"]:
            return name
    return None


# ── live prices (isolated; degrades gracefully) ───────────────────────────────
def _live_prices(tickers: list[str]) -> dict[str, Optional[float]]:
    try:
        import yfinance as yf
        df = yf.download(" ".join(tickers), period="1d", progress=False)
        close = df["Close"]
        out: dict[str, Optional[float]] = {}
        for t in tickers:
            try:
                out[t] = float(close[t].dropna().iloc[-1])
            except Exception:
                try:  # single-ticker frames aren't multi-indexed
                    out[t] = float(close.dropna().iloc[-1])
                except Exception:
                    out[t] = None
        return out
    except Exception:
        return {t: None for t in tickers}


# ── core: classify one position against its triggers ───────────────────────────
def _classify(px: Optional[float], cfg: dict) -> dict[str, Any]:
    if px is None:
        return {"status": "NO_PRICE", "signal": "hold", "detail": "price unavailable"}
    hs, lo, hi, tr = cfg.get("hard_stop"), cfg.get("add_lo"), cfg.get("add_hi"), cfg.get("trim")
    if hs and px <= hs:
        return {"status": "HARD_STOP_HIT", "signal": "exit",
                "detail": f"price ${px:.2f} <= hard stop ${hs:.2f} — EXIT TRIGGER"}
    if hs and px <= hs * 1.03:
        return {"status": "NEAR_STOP", "signal": "tighten",
                "detail": f"within 3% of hard stop ${hs:.2f} ({(px/hs-1)*100:+.1f}%)"}
    if tr and px >= tr:
        return {"status": "TRIM_TARGET", "signal": "trim",
                "detail": f"price ${px:.2f} >= trim target ${tr:.2f}"}
    if lo and hi and lo <= px <= hi * 1.01:
        return {"status": "IN_ADD_ZONE", "signal": "add",
                "detail": f"in add zone ${lo:.0f}-${hi:.0f}"}
    if lo and px < lo:
        return {"status": "BELOW_ADD_ZONE", "signal": "add",
                "detail": f"below add zone — accumulate toward ${lo:.0f}"}
    return {"status": "HOLD", "signal": "hold", "detail": "no trigger — hold"}


def regime_check(holdings: Optional[dict[str, float]] = None) -> dict[str, Any]:
    """Scan every position with a defined trigger against live prices.

    holdings: optional {ticker: quantity} to weight alerts; if None, scans all
    tickers that have a trigger defined.
    """
    state = load_regime()
    triggers = state["triggers"]
    tickers = list(triggers.keys())
    prices = _live_prices(tickers)

    rows, alerts = [], []
    for t in tickers:
        cfg = triggers[t]
        px = prices.get(t)
        cls = _classify(px, cfg)
        row = {
            "ticker": t,
            "bucket": _bucket_of(state, t),
            "price": px,
            "status": cls["status"],
            "signal": cls["signal"],
            "detail": cls["detail"],
            "checkpoint": cfg.get("checkpoint"),
        }
        if holdings and t in holdings:
            row["quantity"] = holdings[t]
        rows.append(row)
        if cls["signal"] in ("exit", "trim", "add", "tighten"):
            alerts.append({"ticker": t, "signal": cls["signal"], "detail": cls["detail"]})

    order = {"exit": 0, "tighten": 1, "trim": 2, "add": 3, "hold": 4}
    rows.sort(key=lambda r: order.get(r["signal"], 9))
    return {
        "as_of": _now_iso(),
        "alert_count": len(alerts),
        "alerts": alerts,
        "positions": rows,
        "reminder": "Signals are pre-committed rules. Act per the rule; don't re-debate intraday.",
    }


def evaluate_thesis_break(ticker: str, fundamental_negative_runs: int = 0,
                          altman_z: Optional[float] = None,
                          piotroski: Optional[int] = None,
                          catalyst_invalidated: bool = False,
                          price: Optional[float] = None) -> dict[str, Any]:
    """Apply the 2-of-N thesis-break test. Returns whether the name should exit."""
    state = load_regime()
    ticker = ticker.upper()
    cfg = state["triggers"].get(ticker, {})
    hs = cfg.get("hard_stop")

    conditions = []
    if fundamental_negative_runs >= 2:
        conditions.append(f"Fundamental score negative {fundamental_negative_runs} consecutive runs")
    if altman_z is not None and piotroski is not None and altman_z <= 1.81 and piotroski <= 3:
        conditions.append(f"Altman distress (Z={altman_z}) AND Piotroski <=3 ({piotroski})")
    if catalyst_invalidated:
        conditions.append("Structural thesis catalyst invalidated")
    if price is not None and hs and price <= hs:
        conditions.append(f"Price ${price:.2f} closed below hard stop ${hs:.2f}")

    broken = len(conditions) >= 2
    return {
        "ticker": ticker,
        "thesis_broken": broken,
        "verdict": "EXIT — thesis broken (2+ conditions)" if broken
                   else "HOLD/trim — thesis intact (< 2 conditions met)",
        "conditions_met": conditions,
        "conditions_count": len(conditions),
        "rule": state["thesis_break"]["rule"],
    }


def weekend_prep(now_iso: str) -> dict[str, Any]:
    """Return the 4-pass weekend routine, current regime alerts, calendar, and reading."""
    state = load_regime()
    scan = regime_check()
    # fold in the reading digest (best-effort; never fatal)
    tickers = list(state["triggers"].keys())
    try:
        import reading_feeds as _reading
        reading = _reading.get_market_reading(tickers=tickers, per_feed=3)
        reading_headlines = reading.get("top_relevant", [])
    except Exception:
        reading_headlines = []
    try:
        import inbox_finance as _inbox
        inbox = _inbox.scan_finance_inbox(days=7, max_results=30, tickers=tickers)
        inbox_relevant = inbox.get("holdings_relevant", []) if "error" not in inbox else []
    except Exception:
        inbox_relevant = []
    return {
        "generated": now_iso,
        "pass_1_review": [
            "Mark book to Friday close; compute weekly P&L PER position.",
            "For each mover ask the 'SKHY question': business, or FX/macro/thin-venue noise?",
            "Journal the week's decisions + whether the reason held up.",
        ],
        "pass_2_catalysts": {
            "macro_big_three": ["CPI/inflation", "Jobs", "Fed speak / FOMC"],
            "earnings_that_matter": ["Oracle & Adobe (AI-capex read-through)", "Broadcom aftermath", "Micron"],
            "confirmed_calendar": state["calendar"],
        },
        "pass_3_scenarios": [
            "Pre-write if->then for each catalyst BEFORE the event.",
            "Example: 'CPI hot -> yields spike -> semis dip -> ADD at level, not panic.'",
            "Walk into Monday with levels pre-set (see current_alerts below).",
        ],
        "pass_4_positioning": [
            "Check put/call ratio, VIX, AAII sentiment (extremes are contrarian).",
            "Review fund flows.",
            "Sunday 6pm ET: ES/NQ futures open — first tell of the week.",
        ],
        "current_alerts": scan["alerts"],
        "reading_min": ["The Economist", "Barron's", "SemiAnalysis", "Stratechery", "FT Unhedged"],
        "reading_headlines": reading_headlines,
    }


def update_trigger(ticker: str, hard_stop: Optional[float] = None,
                   add_lo: Optional[float] = None, add_hi: Optional[float] = None,
                   trim: Optional[float] = None, checkpoint: Optional[str] = None,
                   reason: str = "", now_iso: str = "") -> dict[str, Any]:
    """Weekend-only edit of a trigger line. Records an audit-trail entry."""
    state = load_regime()
    ticker = ticker.upper()
    cfg = state["triggers"].setdefault(ticker, {"hard_stop": None, "add_lo": None,
                                                 "add_hi": None, "trim": None, "checkpoint": ""})
    before = dict(cfg)
    for k, v in (("hard_stop", hard_stop), ("add_lo", add_lo), ("add_hi", add_hi),
                 ("trim", trim), ("checkpoint", checkpoint)):
        if v is not None:
            cfg[k] = v
    state.setdefault("history", []).append({
        "when": now_iso or _now_iso(), "ticker": ticker,
        "before": before, "after": dict(cfg), "reason": reason,
    })
    _save(state)
    return {"status": "updated", "ticker": ticker, "trigger": cfg,
            "note": "Rule change recorded. Convention: edit triggers on weekends only."}


def get_rules() -> dict[str, Any]:
    state = load_regime()
    return {
        "rules": state["rules"],
        "buckets": state["buckets"],
        "thesis_break": state["thesis_break"],
        "principle": "Decide the rule now, execute it later. The rules bind you — that's the point.",
    }


def _now_iso() -> str:
    # local time; callers may pass explicit now_iso where determinism matters
    return datetime.datetime.now().isoformat(timespec="seconds")


if __name__ == "__main__":  # smoke test / CLI
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check":
        print(json.dumps(regime_check(), indent=2))
    elif cmd == "rules":
        print(json.dumps(get_rules(), indent=2))
    elif cmd == "weekend":
        print(json.dumps(weekend_prep(_now_iso()), indent=2))
    elif cmd == "seed":
        print(json.dumps(load_regime(), indent=2))
