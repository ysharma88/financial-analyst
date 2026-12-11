"""Book risk rules — Minervini, *Think & Trade Like a Champion* (2017), adopted 2026-10-29.

Option A of reports/minervini-gap-analysis-20261028.md: the book's risk and
management rules bind EVERY holding; stock selection stays with the 7-pillar
engine. Page numbers are PDF pages of the 218-page edition.

Exposed API (all return plain dicts → JSON-friendly for MCP):
    book_stop(cost, atr, existing, price)      -> {stop, basis, wide_swing, atr2_pct}
    position_risk(qty, cost, stop, net_liq)    -> fraction of NetLiq lost if the stop fills
    max_shares_for_risk(net_liq, cost, stop)   -> shares that keep that loss <= MAX_RISK
    add_block_reason(price, cost, sma50)       -> why an add is not allowed, or None
    check_earnings_proximity(ticker)           -> entry gate {gate, warning, ...} or None
    reconcile_broker_stops(ticker, qty, plan_stop, orders) -> flags
    check_book(snapshot=None)                  -> every holding vs the rules, worst first
    propose_stops(result)                      -> trigger stop changes needed to comply
    apply_stops(changes, reason)               -> writes them via regime_module.update_trigger

Decision support only. Nothing here talks to the broker; the IBKR feed is
ibkr_sync's read-only snapshot.
"""
from __future__ import annotations

import datetime
import math
from typing import Any, Optional

# ── the book's numbers ────────────────────────────────────────────────────────
MAX_LOSS = 0.10          # p45/p144: cut every loss at 10% at most (average 5-6%)
MAX_RISK = 0.025         # p143: risk 1.25-2.5% of equity per position
EARNINGS_CUSHION = 0.10  # p96: ~10% profit justifies holding into most reports
BREAKEVEN_R = 3.0        # p60: up 3x the risk -> stop to at least breakeven
ATR_MULT = 2.0           # risk_management's stop convention, now capped by MAX_LOSS
# Not from the book — platform thresholds:
LARGE_POSITION = 0.05    # p96 says "large position" without a number; 5% of NetLiq
EARNINGS_WINDOW = 7      # calendar days; entry_scan's "never enter into an unknown print"
STOP_COVER_MIN = 0.90    # broker stops covering less of the holding than this are a plan gap

_LEVELS = {"act": 0, "plan": 1, "size": 2, "info": 3}


def _flag(rule: str, level: str, detail: str, ref: str = "") -> dict[str, str]:
    return {"rule": rule, "level": level, "detail": detail, "ref": ref}


# ── per-position arithmetic ───────────────────────────────────────────────────
def book_stop(cost: float, atr: Optional[float] = None, existing: Optional[float] = None,
              price: Optional[float] = None) -> dict[str, Any]:
    """Plan stop for a position held at `cost`.

    An existing stop no more than 10% below cost is kept — yours or one written earlier, and
    it sits inside the book's limit. Otherwise: cost - 2xATR, floored at cost x 0.90.
    The ATR sets the stop, the 10% limit caps it; the book never widens a stop for
    volatility (p54). Once price is up 3x the risk, the stop goes to at least
    breakeven (p60).
    """
    floor = cost * (1 - MAX_LOSS)
    if existing and existing >= floor:
        stop, basis = float(existing), "plan stop (inside the 10% limit)"
    else:
        atr_stop = cost - ATR_MULT * atr if atr else None
        if atr_stop is not None and atr_stop > floor:
            stop, basis = atr_stop, "2xATR below cost"
        else:
            stop, basis = floor, "10% below cost (book limit)"
    risk = (cost - stop) / cost if stop < cost else 0.0
    if price and risk > 0 and price / cost - 1 >= BREAKEVEN_R * risk:
        stop, basis = cost, f"breakeven — up {BREAKEVEN_R:.0f}x the risk (p60)"
    ref = price or cost
    atr2 = ATR_MULT * atr / ref if atr else None
    return {"stop": round(stop, 2), "basis": basis,
            "wide_swing": bool(atr2 and atr2 > MAX_LOSS),
            "atr2_pct": round(atr2, 4) if atr2 else None}


def position_risk(qty: float, cost: float, stop: Optional[float], net_liq: float) -> Optional[float]:
    """Loss from cost if the stop fills, as a fraction of NetLiq."""
    if not stop or not net_liq:
        return None
    return qty * max(cost - stop, 0.0) / net_liq


def max_shares_for_risk(net_liq: float, cost: float, stop: float,
                        cap: float = MAX_RISK) -> Optional[int]:
    if not net_liq or stop >= cost:
        return None
    return int(math.floor(cap * net_liq / (cost - stop)))


def add_block_reason(price: Optional[float], cost: Optional[float],
                     sma50: Optional[float]) -> Optional[str]:
    """Why an add is not allowed, or None. The book never averages down (p82-84)
    and only buys names above the 50-day (Trend Template, p105)."""
    if price is None:
        return None
    if cost and price < cost:
        return (f"below your cost ${cost:.2f} ({(price / cost - 1) * 100:+.1f}%) — "
                "the book never averages down (p82-84)")
    if sma50 and price < sma50:
        return f"below the 50-day ${sma50:.2f} — the book adds only in an uptrend (p105)"
    return None


# ── earnings dates (yfinance; cached per ticker per day) ──────────────────────
_EARN_CACHE: dict[tuple[str, str], Optional[dict]] = {}


def _et_today() -> datetime.date:
    import pandas as pd
    return pd.Timestamp.now(tz="America/New_York").date()


def _session(ts: datetime.datetime) -> Optional[str]:
    minutes = ts.hour * 60 + ts.minute
    if minutes < 9 * 60 + 30:
        return "before open"
    if minutes >= 16 * 60:
        return "after close"
    return None


def _from_calendar_events(earn: dict, today: datetime.date) -> Optional[dict[str, Any]]:
    """Yahoo calendarEvents.earnings epochs -> next report in US Eastern time.

    yfinance's .calendar turns these into dates in the machine's timezone, so in
    Sydney every after-close US report lands a day late. The report epoch can be
    a fixed 20:00 UTC placeholder (AMD: 15:00 EST), so the session comes from the
    call time when Yahoo has one.
    """
    from zoneinfo import ZoneInfo
    et = ZoneInfo("America/New_York")
    dates = []
    for s in earn.get("earningsDate") or []:
        if s % 86400 == 0:  # midnight UTC = date only
            dates.append(datetime.datetime.fromtimestamp(s, datetime.timezone.utc).date())
        else:
            dates.append(datetime.datetime.fromtimestamp(s, et).date())
    fut = sorted(d for d in dates if d >= today)
    if not fut:
        return None
    estimate = bool(earn.get("isEarningsDateEstimate")) or len(dates) > 1
    session = None
    calls = [datetime.datetime.fromtimestamp(s, et) for s in earn.get("earningsCallDate") or []]
    call = next((c for c in calls if c.date() == fut[0]), None)
    if call and not estimate:
        session = _session(call)
    out = {"date": fut[0].isoformat(), "session": session, "source": "yahoo calendarEvents (ET)"}
    if estimate:
        out["estimate"] = True
    if len(fut) > 1:  # a window: gate on its first day
        out["range"] = [fut[0].isoformat(), fut[-1].isoformat()]
    return out


def next_earnings(ticker: str) -> Optional[dict[str, Any]]:
    """Next report on or after today (US Eastern): {date, session, source}.

    Sources in order: Yahoo calendarEvents (exact epochs, private yfinance call),
    get_earnings_dates (needs lxml), .calendar (local-timezone date, marked approx).
    """
    ticker = ticker.upper()
    today = _et_today()
    key = (ticker, today.isoformat())
    if key in _EARN_CACHE:
        return _EARN_CACHE[key]
    out, answered = None, False
    try:
        import pandas as pd
        import yfinance as yf
        tk = yf.Ticker(ticker)
        try:
            res = tk._quote._fetch(["calendarEvents"])
            events = res["quoteSummary"]["result"][0].get("calendarEvents") or {}
            out, answered = _from_calendar_events(events.get("earnings") or {}, today), True
        except Exception:
            pass
        if not answered:
            try:
                ed = tk.get_earnings_dates(limit=8)
                answered = ed is not None
                if ed is not None and len(ed):
                    now = pd.Timestamp.now(tz="America/New_York").normalize()
                    fut = ed[ed.index >= now].sort_index()
                    if len(fut):
                        ts = fut.index[0].tz_convert("America/New_York")
                        out = {"date": ts.date().isoformat(), "session": _session(ts),
                               "source": "yfinance earnings_dates"}
            except Exception:
                pass
        if not answered:
            cal = tk.calendar
            answered = cal is not None
            d = next((x for x in (cal or {}).get("Earnings Date") or [] if x >= today), None)
            if d is not None:
                out = {"date": pd.Timestamp(d).date().isoformat(), "session": None,
                       "source": "yfinance calendar (local-timezone date)", "approx": True}
    except Exception:
        out = None
    if answered:  # a timeout isn't cached; "no date" is
        _EARN_CACHE[key] = out
    return out


def _days_away(e: dict, today: datetime.date) -> int:
    """Calendar days to the report. An approx (local-timezone) date can be a day
    late for after-close reports, so it counts a day sooner."""
    days = (datetime.date.fromisoformat(e["date"]) - today).days
    return max(days - 1, 0) if e.get("approx") else days


def _released(e: Optional[dict], now_et: Optional[datetime.datetime]) -> bool:
    """A report dated today that is already out — a Sydney morning is the US evening."""
    if not e or now_et is None or e["date"] != now_et.date().isoformat():
        return False
    minutes = now_et.hour * 60 + now_et.minute
    return ((e.get("session") == "after close" and minutes >= 16 * 60)
            or (e.get("session") == "before open" and minutes >= 9 * 60 + 30))


def check_earnings_proximity(ticker: str, window_days: int = EARNINGS_WINDOW,
                             today: Optional[datetime.date] = None,
                             earnings: Optional[dict] = "fetch") -> Optional[dict[str, Any]]:
    """Entry gate for entry_scan / the cockpit. None = clear.

    BLOCKED  — reports within `window_days` (never enter into a print).
    CAUTION  — no date in the feed (an unknown print is still a print).
    """
    e = next_earnings(ticker) if earnings == "fetch" else earnings
    if not e:
        return {"gate": "CAUTION", "date": None, "days_away": None,
                "warning": "earnings date unknown — verify before entering"}
    today = today or _et_today()
    days = _days_away(e, today)
    if days > window_days:
        return None
    when = f"{e['date']}" + (f" {e['session']}" if e.get("session") else "")
    if e.get("estimate") or e.get("approx"):
        when += " (estimated)" if e.get("estimate") else " (local-timezone date, may be a day late)"
    return {"gate": "BLOCKED", "date": e["date"], "session": e.get("session"),
            "days_away": days, "warning": f"earnings {when} ({days}d)"}


# ── broker stops vs the plan ──────────────────────────────────────────────────
def reconcile_broker_stops(ticker: str, qty: float, plan_stop: Optional[float],
                           orders: Optional[list[dict]]) -> list[dict[str, str]]:
    """Compare the broker's open SELL stops with the plan (p43: a real stop,
    one per position, sized to the holding)."""
    if orders is None:
        return [_flag("BROKER_ORDERS_UNKNOWN", "info",
                      "snapshot has no open-order data — run a live IBKR read")]
    stops = [o for o in orders if o.get("ticker") == ticker and o.get("action") == "SELL"
             and o.get("stop")]
    if not stops:
        return [_flag("NO_BROKER_STOP", "plan",
                      f"no stop order at the broker — the plan stop "
                      f"{'$%.2f ' % plan_stop if plan_stop else ''}is only a mental stop", "p43")]
    flags = []
    total = sum(float(o["qty"]) for o in stops)
    levels = ", ".join(f"{o['qty']:g} @ ${o['stop']:.2f}" for o in stops)
    if total > qty + 1e-6:
        flags.append(_flag("STOP_QTY_EXCEEDS_HOLDING", "act",
                           f"stop orders sell {total:g} shares ({levels}) vs {qty:g} held — "
                           f"if they all fill you're short {total - qty:g}", "p43"))
    elif total < qty - 1e-6:
        if total / qty < STOP_COVER_MIN:
            flags.append(_flag("STOP_PARTIAL", "plan",
                               f"stop orders cover {total:g} of {qty:g} shares ({levels}) — "
                               f"{qty - total:g} shares have no broker stop", "p43"))
        else:
            flags.append(_flag("STOP_PARTIAL", "info",
                               f"stop orders cover {total:g} of {qty:g} shares ({levels})"))
    lowest, highest = min(o["stop"] for o in stops), max(o["stop"] for o in stops)
    if plan_stop and lowest < plan_stop * 0.995:
        flags.append(_flag("BROKER_STOP_LOOSER", "plan",
                           f"broker stop ${lowest:.2f} is below the plan stop ${plan_stop:.2f} — "
                           "the loss can run past the plan", "p45"))
    elif plan_stop and highest > plan_stop * 1.005:
        flags.append(_flag("BROKER_STOP_TIGHTER", "info",
                           f"broker stop ${highest:.2f} is tighter than the plan's ${plan_stop:.2f} — "
                           "fine under the book; make it the plan stop if that's your intent"))
    return flags


# ── market data for the check ─────────────────────────────────────────────────
def book_quotes(tickers: list[str]) -> dict[str, dict[str, Optional[float]]]:
    """Last price, ATR(14) and 50-day average per ticker (unadjusted, to match
    broker cost). Missing data -> None fields; never raises."""
    out: dict[str, dict[str, Optional[float]]] = {t: {"price": None, "atr": None, "sma50": None}
                                                 for t in tickers}
    try:
        import pandas as pd
        import yfinance as yf
        df = yf.download(" ".join(tickers), period="6mo", auto_adjust=False,
                         progress=False, group_by="ticker")
    except Exception:
        return out
    for t in tickers:
        try:
            f = df[t] if len(tickers) > 1 else df
            f = f.dropna(subset=["Close"])
            c, h, lo = f["Close"], f["High"], f["Low"]
            tr = pd.concat([h - lo, (h - c.shift()).abs(), (lo - c.shift()).abs()],
                           axis=1).max(axis=1)
            out[t] = {"price": float(c.iloc[-1]),
                      "atr": float(tr.rolling(14).mean().iloc[-1]) if len(f) >= 15 else None,
                      "sma50": float(c.rolling(50).mean().iloc[-1]) if len(f) >= 50 else None}
        except Exception:
            continue
    return out


# ── the whole book ────────────────────────────────────────────────────────────
def check_book(snapshot: Optional[dict] = None, market: Optional[dict] = None,
               triggers: Optional[dict] = None,
               today: Optional[datetime.date] = None,
               earnings: Optional[dict[str, Optional[dict]]] = None,
               now: Optional[datetime.datetime] = None) -> dict[str, Any]:
    """Every holding against the book's rules, worst first.

    snapshot: ibkr_sync snapshot (default: the last saved read).
    market / triggers / earnings / today / now (US Eastern): injectable for
    offline runs and tests; an injected `today` without `now` means start of day.
    Each row carries `flags` with a level: act (the book says do something now),
    plan (the plan record is out of line), size (sizing caution), info.
    """
    if snapshot is None:
        import ibkr_sync
        snapshot = ibkr_sync.load_snapshot()
    if triggers is None:
        import regime_module
        triggers = regime_module.load_regime().get("triggers", {})
    net_liq = float(snapshot.get("net_liquidation") or 0)
    held = [p for p in snapshot.get("positions", [])
            if p.get("sec", "STK") == "STK" and p.get("qty")]
    tickers = sorted({p["ticker"] for p in held})
    market = market if market is not None else book_quotes(tickers)
    orders = snapshot.get("open_orders")
    if now is None and today is None:
        from zoneinfo import ZoneInfo
        now = datetime.datetime.now(ZoneInfo("America/New_York"))
    today = today or _et_today()

    rows = []
    for p in held:
        t, qty, cost = p["ticker"], float(p["qty"]), float(p["avg_cost"])
        m = market.get(t) or {}
        px, atr, sma50 = m.get("price"), m.get("atr"), m.get("sma50")
        cfg = triggers.get(t)
        trig_stop = (cfg or {}).get("hard_stop")
        flags: list[dict[str, str]] = []

        if qty < 0:
            flags.append(_flag("SHORT_POSITION", "act",
                               f"account is short {abs(qty):g} {t} — check the stop orders"))
        plan = book_stop(cost, atr, existing=trig_stop, price=px)
        stop = plan["stop"]
        weight = qty * px / net_liq if (px and net_liq) else None
        cushion = px / cost - 1 if px else None
        risk = position_risk(abs(qty), cost, stop, net_liq)
        open_risk = abs(qty) * max(px - stop, 0.0) / net_liq if (px and net_liq) else None

        if cfg is None:
            flags.append(_flag("NO_PLAN", "plan", "no trade plan in the regime book"))
        if trig_stop is None or trig_stop < cost * (1 - MAX_LOSS) - 0.005:
            have = (f"regime stop ${trig_stop:.2f} is {(1 - trig_stop / cost) * 100:.1f}% below cost"
                    if trig_stop else "no regime stop")
            flags.append(_flag("STOP_OUTSIDE_LIMIT", "plan",
                               f"{have}; plan stop ${stop:.2f} ({plan['basis']})", "p45"))
        if px is not None and px <= stop:
            flags.append(_flag("STOP_HIT", "act",
                               f"price ${px:.2f} is at or below the plan stop ${stop:.2f} "
                               f"({cushion * 100:+.1f}% vs cost) — the book's rule is to sell",
                               "p43, p45"))
        if risk is not None and risk > MAX_RISK:
            cap = max_shares_for_risk(net_liq, cost, stop)
            flags.append(_flag("RISK_CAP", "act",
                               f"loses {risk * 100:.1f}% of NetLiq at the stop; the cap is "
                               f"{MAX_RISK * 100:.1f}% — at most {cap} shares at this stop", "p143"))
        e = (earnings or {}).get(t, "fetch") if earnings is not None else "fetch"
        e = next_earnings(t) if e == "fetch" else e
        days = _days_away(e, today) if e else None
        if _released(e, now):
            flags.append(_flag("EARNINGS_OUT", "info",
                               f"reported {e['date']} {e['session']} — the price here is the "
                               "regular-session close; check the after-hours move against the stop"))
        elif (days is not None and 0 <= days <= EARNINGS_WINDOW and weight is not None
                and weight >= LARGE_POSITION and cushion is not None
                and cushion < EARNINGS_CUSHION):
            flags.append(_flag("EARNINGS_NO_CUSHION", "act",
                               f"reports {e['date']}{' ' + e['session'] if e.get('session') else ''} "
                               f"({days}d) at {weight * 100:.1f}% of NetLiq with a "
                               f"{cushion * 100:+.1f}% cushion — the book doesn't hold a large "
                               "position into a report without ~10% profit", "p96"))
        if plan["wide_swing"]:
            flags.append(_flag("WIDE_SWING", "size",
                               f"2xATR is {plan['atr2_pct'] * 100:.1f}% of price, wider than the "
                               "10% limit — size down or skip", "p45"))
        if cfg and (cfg.get("add_lo") or cfg.get("add_hi")):
            why = add_block_reason(px, cost, sma50)
            if why:
                flags.append(_flag("ADD_BLOCKED", "info", f"add zone suspended: {why}"))
        flags.extend(reconcile_broker_stops(t, abs(qty), stop, orders))

        worst = min((_LEVELS[f["level"]] for f in flags), default=9)
        rows.append({
            "ticker": t, "qty": qty, "cost": round(cost, 4),
            "price": round(px, 2) if px else None,
            "weight": round(weight, 4) if weight is not None else None,
            "cushion": round(cushion, 4) if cushion is not None else None,
            "sma50": round(sma50, 2) if sma50 else None,
            "trigger_stop": trig_stop, "plan_stop": stop, "stop_basis": plan["basis"],
            "atr2_pct": plan["atr2_pct"],
            "risk_at_stop": round(risk, 4) if risk is not None else None,
            "open_risk": round(open_risk, 4) if open_risk is not None else None,
            "earnings": e, "flags": flags, "_worst": worst,
        })
    rows.sort(key=lambda r: (r["_worst"], -(r["weight"] or 0)))
    for r in rows:
        r.pop("_worst")

    counts = {lvl: sum(1 for r in rows for f in r["flags"] if f["level"] == lvl) for lvl in _LEVELS}
    return {
        "as_of": datetime.datetime.now().isoformat(timespec="seconds"),
        "snapshot_as_of": snapshot.get("as_of"), "snapshot_source": snapshot.get("source"),
        "net_liquidation": net_liq,
        "positions": len(rows),
        "risk_at_stops": round(sum(r["risk_at_stop"] or 0 for r in rows), 4),
        "flag_counts": counts,
        "rows": rows,
        "rules": {"max_loss": MAX_LOSS, "max_risk": MAX_RISK, "earnings_cushion": EARNINGS_CUSHION,
                  "large_position": LARGE_POSITION, "earnings_window_days": EARNINGS_WINDOW},
        "reminder": ("The book's rules applied mechanically — decision support, not orders. "
                     "Minervini, Think & Trade Like a Champion; pages are PDF pages."),
    }


def propose_stops(result: dict) -> list[dict[str, Any]]:
    """Trigger stop changes that bring every plan inside the book's limits."""
    out = []
    for r in result.get("rows", []):
        cur, new = r.get("trigger_stop"), r.get("plan_stop")
        if new and (cur is None or abs(float(cur) - float(new)) > 0.005):
            out.append({"ticker": r["ticker"], "from": cur, "to": new, "basis": r["stop_basis"],
                        "cost": r["cost"], "price": r["price"],
                        "new_plan": any(f["rule"] == "NO_PLAN" for f in r["flags"])})
    return out


def apply_stops(changes: list[dict], reason: str, now_iso: str = "") -> list[dict]:
    """Write proposed stops into the regime book (audit-trailed by update_trigger)
    and onto the position record so stop_monitor checks the same number."""
    import position_manager
    import regime_module
    done = []
    day = (now_iso or datetime.date.today().isoformat())[:10]
    for c in changes:
        note = (f"Plan created {day} from the book's risk rules; add zone and trim not set yet."
                if c.get("new_plan") else None)
        res = regime_module.update_trigger(c["ticker"], hard_stop=float(c["to"]), checkpoint=note,
                                           reason=f"{reason} — {c['basis']}", now_iso=now_iso)
        regime_module.set_costs({c["ticker"]: c["cost"]})
        position_manager.set_stop(c["ticker"], float(c["to"]))
        done.append({"ticker": c["ticker"], "from": c["from"], "to": c["to"], "status": res["status"]})
    return done


def _print_check(res: dict) -> None:
    print(f"as of {res['as_of']}  snapshot {res['snapshot_as_of']} ({res['snapshot_source']})  "
          f"NetLiq ${res['net_liquidation']:,.0f}  risk at stops {res['risk_at_stops'] * 100:.1f}%")
    for r in res["rows"]:
        w = f"{r['weight'] * 100:5.1f}%" if r["weight"] is not None else "    —"
        cu = f"{r['cushion'] * 100:+6.1f}%" if r["cushion"] is not None else "     —"
        rk = f"{r['risk_at_stop'] * 100:4.1f}%" if r["risk_at_stop"] is not None else "   —"
        print(f"{r['ticker']:6} w {w} cush {cu} stop ${r['plan_stop']:<9} risk {rk} "
              f"[{r['stop_basis']}]")
        for f in r["flags"]:
            print(f"    {f['level']:4} {f['rule']}: {f['detail']}" + (f" ({f['ref']})" if f["ref"] else ""))


if __name__ == "__main__":  # CLI
    import json
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check":
        _print_check(check_book())
    elif cmd == "json":
        print(json.dumps(check_book(), indent=2, default=str))
    elif cmd == "propose":
        print(json.dumps(propose_stops(check_book()), indent=2, default=str))
    elif cmd == "apply":
        why = sys.argv[2] if len(sys.argv) > 2 else "Book risk rules (Option A)"
        print(json.dumps(apply_stops(propose_stops(check_book()), why), indent=2, default=str))
