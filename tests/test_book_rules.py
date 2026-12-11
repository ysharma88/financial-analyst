"""Book risk rules (Minervini, adopted 2026-10-29) — trade_plan, ibkr_sync and
the regime / risk / entry-scan wiring.

Every test is offline: frozen prices, injected earnings, temp DB and temp
regime state. Nothing talks to IBKR or yfinance.

All position sizes, cost bases, stops and account figures are synthetic; the
tickers are public symbols used as rule keys.

Run:  python tests/test_book_rules.py      (or python -m pytest tests/ -q)
"""
from __future__ import annotations

import ast
import copy
import datetime
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import trade_plan as tp  # noqa: E402


class _Sandbox:
    """Temp positions DB + regime state + snapshot path; restores on exit."""

    def __enter__(self):
        import ibkr_sync
        import regime_module
        self.dir = tempfile.mkdtemp(prefix="bookrules-")
        self._env = os.environ.get("POSITIONS_DB")
        os.environ["POSITIONS_DB"] = os.path.join(self.dir, "positions.db")
        self._rm = (regime_module.STATE_PATH, regime_module.PORTFOLIO_DIR)
        regime_module.STATE_PATH = os.path.join(self.dir, "regime_state.json")
        regime_module.PORTFOLIO_DIR = self.dir
        self._ib = (ibkr_sync.SNAPSHOT_PATH, ibkr_sync._LEGACY_GLOB)
        ibkr_sync.SNAPSHOT_PATH = os.path.join(self.dir, "ibkr_snapshot.json")
        ibkr_sync._LEGACY_GLOB = os.path.join(self.dir, "ibkr-positions-*.json")
        return self

    def __exit__(self, *exc):
        import ibkr_sync
        import regime_module
        if self._env is None:
            os.environ.pop("POSITIONS_DB", None)
        else:
            os.environ["POSITIONS_DB"] = self._env
        regime_module.STATE_PATH, regime_module.PORTFOLIO_DIR = self._rm
        ibkr_sync.SNAPSHOT_PATH, ibkr_sync._LEGACY_GLOB = self._ib


def _state(triggers: dict) -> dict:
    import regime_module
    s = copy.deepcopy(regime_module._SEED)
    s["triggers"] = triggers
    return s


def _write_state(state: dict) -> None:
    import regime_module
    regime_module._save(state)


# ---- stop arithmetic -----------------------------------------------------------

def test_book_stop_keeps_your_stop_inside_limit():
    r = tp.book_stop(100.0, atr=5.0, existing=91.0, price=108.0)
    assert r["stop"] == 91.0 and "plan stop" in r["basis"], r


def test_book_stop_replaces_stop_wider_than_10pct():
    r = tp.book_stop(100, atr=2, existing=70, price=101)
    assert r["stop"] == 96.0 and r["basis"].startswith("2xATR"), r


def test_book_stop_caps_atr_at_10pct():
    r = tp.book_stop(100, atr=8, existing=None, price=100)  # 2xATR = 16% > 10%
    assert r["stop"] == 90.0 and r["wide_swing"] is True, r


def test_book_stop_moves_to_breakeven_at_3r():
    r = tp.book_stop(100, atr=8, existing=None, price=131)  # risk 10%, up 31% >= 3R
    assert r["stop"] == 100.0 and "breakeven" in r["basis"], r
    r = tp.book_stop(100, atr=8, existing=None, price=129)
    assert r["stop"] == 90.0, r


def test_risk_and_max_shares():
    assert abs(tp.position_risk(100, 50, 45, 20_000) - 0.025) < 1e-12
    assert tp.max_shares_for_risk(20_000, 50, 45) == 100
    assert tp.position_risk(10, 50, None, 20_000) is None


def test_add_block_reason():
    assert "never averages down" in tp.add_block_reason(90, 100, 80)
    assert "50-day" in tp.add_block_reason(110, 100, 120)
    assert tp.add_block_reason(110, 100, 105) is None
    assert tp.add_block_reason(None, 100, 105) is None


# ---- regime module -------------------------------------------------------------

def test_classify_blocks_adds_below_cost_and_50day():
    import regime_module as rm
    cfg = {"hard_stop": 90.0, "add_lo": 110.0, "add_hi": 115.0, "trim": 150.0, "cost": 100.0}
    assert rm._classify(95.0, cfg)["status"] == "ADD_BLOCKED"           # premarket call, no sma50
    assert rm._classify(98.0, cfg, sma50=95)["signal"] == "hold"        # below cost
    cfg["cost"] = 105.0
    assert rm._classify(112.0, cfg, sma50=120)["status"] == "ADD_BLOCKED"  # below 50-day
    out = rm._classify(112.0, cfg, sma50=105)
    assert out["status"] == "IN_ADD_ZONE" and out["signal"] == "add", out


def test_hard_stop_exits_on_its_own():
    import regime_module as rm
    with _Sandbox():
        _write_state(_state({"NKE": {"hard_stop": 90.0, "add_lo": None, "add_hi": None,
                                      "trim": None, "checkpoint": ""}}))
        r = rm.evaluate_thesis_break("NKE", price=85.0)
        assert r["exit"] and r["stop_hit"] and not r["thesis_broken"], r
        r = rm.evaluate_thesis_break("NKE", price=95.0, fundamental_negative_runs=3)
        assert not r["exit"] and r["conditions_count"] == 1, r
        r = rm.evaluate_thesis_break("NKE", price=95.0, fundamental_negative_runs=3,
                                     catalyst_invalidated=True)
        assert r["exit"] and r["thesis_broken"], r


def test_adopt_book_rules_is_idempotent():
    import regime_module as rm
    with _Sandbox():
        old = _state({"NVDA": {"hard_stop": None, "add_lo": 209.0, "add_hi": 219.0, "trim": None,
                               "checkpoint": "AI-capex cycle. Trailing 20% stop."}})
        old["rules"] = ["Size for the drawdown, not the target — -35% survivable."]
        old["buckets"]["high_conviction_cyclical"]["tickers"] = ["SKHY"]
        old["buckets"]["core_compounder"]["behavior"] = "Hold through volatility."
        _write_state(old)
        r = rm.adopt_book_rules(reason="test", now_iso="2026-10-29T09:00:00")
        assert r["status"] == "adopted", r
        s = rm.load_regime()
        assert s["rules"] == rm._BOOK_RULES
        assert "Trailing 20%" not in s["triggers"]["NVDA"]["checkpoint"]
        assert "MU" in s["buckets"]["high_conviction_cyclical"]["tickers"] and "MU" in s["triggers"]
        assert len(s["history"]) == 1 and s["history"][0]["ticker"] == "ALL"
        assert rm.adopt_book_rules(reason="again")["status"] == "already_adopted"
        assert len(rm.load_regime()["history"]) == 1


def test_set_costs_writes_only_existing_triggers_without_history():
    import regime_module as rm
    with _Sandbox():
        _write_state(_state({"AMD": {"hard_stop": 90.0, "add_lo": 110.0, "add_hi": None,
                                      "trim": None, "checkpoint": ""}}))
        assert rm.set_costs({"AMD": 105.0, "ZZZ": 1.0}) == ["AMD"]
        s = rm.load_regime()
        assert s["triggers"]["AMD"]["cost"] == 105.0 and "ZZZ" not in s["triggers"]
        assert s["history"] == []
        assert rm.set_costs({"AMD": 105.0}) == []


# ---- risk_management -----------------------------------------------------------

def _frame(close: float, half_range: float, n: int = 40):
    import pandas as pd
    return pd.DataFrame({"Close": [close] * n, "High": [close + half_range] * n,
                         "Low": [close - half_range] * n})


def test_risk_manager_caps_stop_and_risk():
    from risk_management import RiskManager
    rp = RiskManager().analyze(_frame(100, 10), entry_price=100, account_size=100_000, risk_pct=5)
    assert rp.suggested_stop == 90.0 and rp.risk_per_share == 10.0, rp
    assert rp.wide_swing and rp.stop_basis == "10% cap"
    assert rp.position_shares == 250, rp.position_shares   # risk clamped 5% -> 2.5%
    rp = RiskManager().analyze(_frame(100, 1), entry_price=100, account_size=100_000, risk_pct=1)
    assert rp.suggested_stop == 96.0 and rp.stop_basis == "2xATR" and not rp.wide_swing, rp
    assert rp.position_shares == 250


def test_risk_manager_defaults_to_netliq():
    import ibkr_sync
    from risk_management import RiskManager
    with _Sandbox():
        ibkr_sync.save_snapshot({"as_of": "2026-10-29T00:33:24", "net_liquidation": 40_000.0,
                                 "positions": [], "open_orders": []})
        rp = RiskManager().analyze(_frame(100, 1), entry_price=100, risk_pct=1)
        assert rp.position_shares == 100, rp.position_shares  # 1% of 40k / $4


# ---- broker feed ---------------------------------------------------------------

def test_sync_positions_upserts_closes_and_sets_stops():
    import ibkr_sync
    import position_manager as pm
    import regime_module as rm
    with _Sandbox():
        _write_state(_state({"GOOGL": {"hard_stop": 280.0, "add_lo": None, "add_hi": None,
                                        "trim": None, "checkpoint": ""}}))
        snap = {"as_of": "2026-10-29T00:33:24", "net_liquidation": 100_000.0,
                "positions": [{"ticker": "GOOGL", "sec": "STK", "qty": 100, "avg_cost": 300.0},
                              {"ticker": "MU", "sec": "STK", "qty": 50, "avg_cost": 800.0},
                              {"ticker": "TESTFUT", "sec": "FUT", "qty": 1, "avg_cost": 1.0}],
                "open_orders": []}
        r = ibkr_sync.sync_positions(snap)
        assert sorted(r["inserted"]) == ["GOOGL", "MU"] and r["no_regime_stop"] == ["MU"], r
        rows = {p["ticker"]: p for p in pm.get_open_positions()}
        assert rows["GOOGL"]["current_stop"] == 280.0 and rows["GOOGL"]["entry_date"] == "2026-10-29"
        assert rm.load_regime()["triggers"]["GOOGL"]["cost"] == 300.0

        snap2 = dict(snap, as_of="2026-11-02T09:00:00",
                     positions=[{"ticker": "GOOGL", "sec": "STK", "qty": 90, "avg_cost": 300.0}])
        r = ibkr_sync.sync_positions(snap2)
        assert r["updated"] == ["GOOGL"] and r["closed"] == ["MU"], r
        rows = {p["ticker"]: p for p in pm.get_open_positions()}
        assert list(rows) == ["GOOGL"] and rows["GOOGL"]["quantity"] == 90
        assert rows["GOOGL"]["entry_date"] == "2026-10-29"  # first-seen date kept


def test_normalize_legacy_and_adhoc_snapshots():
    import ibkr_sync
    legacy = {"rows": [{"sym": "MU", "sec": "STK", "qty": 30.0, "avg": 800.0}],
              "summary": {"NetLiquidation": "100000.00", "TotalCashValue": "5000.00"}}
    n = ibkr_sync.normalize(legacy, source="legacy x")
    assert n["net_liquidation"] == 100000.0 and n["open_orders"] is None
    assert n["positions"] == [{"ticker": "MU", "sec": "STK", "qty": 30.0, "avg_cost": 800.0}]
    adhoc = {"as_of": "2026-10-29T00:33:24", "accounts": ["U1***00"],
             "summary": {"NetLiquidation": "120000.00"},
             "positions": [{"ticker": "MU", "sec": "STK", "qty": 30.0, "avg_cost": 800.0}],
             "open_orders": [{"ticker": "GOOGL", "action": "SELL", "qty": 60.0, "type": "STP LMT",
                              "aux": 310.0, "lmt": 312.0, "tif": "GTC", "status": "PreSubmitted"}]}
    n = ibkr_sync.normalize(adhoc)
    o = n["open_orders"][0]
    assert o["stop"] == 310.0 and o["limit"] == 312.0 and n["account"] == "U1***00", n


def test_legacy_snapshot_loads_with_time_from_filename():
    import ibkr_sync
    with _Sandbox() as sb:
        with open(os.path.join(sb.dir, "ibkr-positions-20261022-0919.json"), "w") as f:
            json.dump({"rows": [], "summary": {"NetLiquidation": "1.0"}}, f)
        snap = ibkr_sync.load_snapshot()
        assert snap["as_of"] == "2026-10-22T09:19:00" and snap["source"].startswith("legacy"), snap


def test_ibkr_sync_never_calls_order_methods():
    src = open(os.path.join(HERE, "ibkr_sync.py")).read()
    calls = {n.func.attr for n in ast.walk(ast.parse(src))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    banned = {"placeOrder", "cancelOrder", "reqGlobalCancel", "bracketOrder", "oneCancelsAll"}
    assert not (calls & banned), calls & banned
    assert "readonly=True" in src


def test_reconcile_broker_stops():
    orders = [{"ticker": "GOOGL", "action": "SELL", "qty": 75.0, "stop": 290.0},
              {"ticker": "GOOGL", "action": "SELL", "qty": 60.0, "stop": 296.5},
              {"ticker": "SKHY", "action": "SELL", "qty": 90.0, "stop": 70.0},
              {"ticker": "MU", "action": "SELL", "qty": 39.0, "stop": 105.0}]
    rules = lambda t, q, s: {f["rule"] for f in tp.reconcile_broker_stops(t, q, s, orders)}  # noqa: E731
    assert "STOP_QTY_EXCEEDS_HOLDING" in rules("GOOGL", 100, 280.0)
    assert rules("SKHY", 100, 80.0) == {"STOP_PARTIAL", "BROKER_STOP_LOOSER"}
    assert rules("MU", 40, 90.0) == {"STOP_PARTIAL", "BROKER_STOP_TIGHTER"}
    assert rules("INTC", 200, 85.0) == {"NO_BROKER_STOP"}
    tsm = tp.reconcile_broker_stops("TSM", 50, 90.0,
                                    [{"ticker": "TSM", "action": "SELL", "qty": 5.0, "stop": 95.0}])
    assert {(f["rule"], f["level"]) for f in tsm} >= {("STOP_PARTIAL", "plan")}, tsm
    mu = tp.reconcile_broker_stops("MU", 40, 90.0, orders)
    assert {(f["rule"], f["level"]) for f in mu} >= {("STOP_PARTIAL", "info")}, mu
    assert {f["rule"] for f in tp.reconcile_broker_stops("X", 1, 1, None)} == {"BROKER_ORDERS_UNKNOWN"}


# ---- earnings gate -------------------------------------------------------------

def test_earnings_gate_shape():
    today = datetime.date(2026, 10, 29)
    g = tp.check_earnings_proximity("INTC", today=today,
                                    earnings={"date": "2026-10-29", "session": "after close"})
    assert g["gate"] == "BLOCKED" and g["days_away"] == 0 and "after close" in g["warning"], g
    assert tp.check_earnings_proximity("MU", today=today, earnings={"date": "2026-12-23"}) is None
    g = tp.check_earnings_proximity("X", today=today, earnings=None)
    assert g["gate"] == "CAUTION" and g["warning"], g


def test_earnings_dates_are_us_eastern():
    # Yahoo calendarEvents epochs; the .calendar view showed different dates outside US time.
    today = datetime.date(2026, 10, 28)
    googl = tp._from_calendar_events({"earningsDate": [1793217600], "earningsCallDate": [1793219400],
                                      "isEarningsDateEstimate": False}, today)
    assert googl["date"] == "2026-10-28" and googl["session"] == "after close", googl
    intc = tp._from_calendar_events({"earningsDate": [1793304000], "earningsCallDate": [1793307600]}, today)
    assert intc["date"] == "2026-10-29" and intc["session"] == "after close", intc
    amd = tp._from_calendar_events({"earningsDate": [1793736000], "earningsCallDate": [1793743200]}, today)
    assert amd["date"] == "2026-11-03" and amd["session"] == "after close", amd  # report epoch 15:00 EST
    window = tp._from_calendar_events({"earningsDate": [1793736000, 1794340800]}, today)
    assert window["estimate"] and window["session"] is None and window["date"] == "2026-11-03", window
    assert tp._from_calendar_events({"earningsDate": [1793217600]}, datetime.date(2026, 10, 29)) is None
    assert tp._days_away({"date": "2026-10-30", "approx": True}, datetime.date(2026, 10, 29)) == 0
    assert tp._days_away({"date": "2026-10-30"}, datetime.date(2026, 10, 29)) == 1


def test_entry_scan_uses_a_real_earnings_gate():
    from trade_plan import check_earnings_proximity  # noqa: F401  (the import entry_scan relies on)
    src = open(os.path.join(HERE, "entry_scan.py")).read()
    assert "from recommendation_engine import check_earnings_proximity" not in src
    assert "from trade_plan import check_earnings_proximity" in src


# ---- the whole book ------------------------------------------------------------

def test_check_book_flags():
    snap = {"as_of": "2026-10-29T00:33:24", "source": "test", "net_liquidation": 100_000.0,
            "positions": [{"ticker": "AAA", "sec": "STK", "qty": 50, "avg_cost": 100.0},   # -12%
                          {"ticker": "BBB", "sec": "STK", "qty": 160, "avg_cost": 100.0},  # earnings
                          {"ticker": "CCC", "sec": "STK", "qty": 10, "avg_cost": 100.0}],  # fine
            "open_orders": [{"ticker": "CCC", "action": "SELL", "qty": 10, "stop": 93.0}]}
    market = {"AAA": {"price": 88.0, "atr": 2.0, "sma50": 95.0},
              "BBB": {"price": 96.0, "atr": 2.0, "sma50": 99.0},
              "CCC": {"price": 104.0, "atr": 2.0, "sma50": 99.0}}
    triggers = {"AAA": {"hard_stop": 60.0}, "CCC": {"hard_stop": 93.0}}
    earnings = {"AAA": None, "BBB": {"date": "2026-10-30", "session": "after close"},
                "CCC": {"date": "2026-12-01"}}
    res = tp.check_book(snap, market=market, triggers=triggers,
                        today=datetime.date(2026, 10, 29), earnings=earnings)
    by = {r["ticker"]: {f["rule"] for f in r["flags"]} for r in res["rows"]}
    assert {"STOP_HIT", "STOP_OUTSIDE_LIMIT", "NO_BROKER_STOP"} <= by["AAA"], by
    assert {"EARNINGS_NO_CUSHION", "NO_PLAN"} <= by["BBB"], by
    assert by["CCC"] == set(), by
    assert res["rows"][-1]["ticker"] == "CCC"
    bbb = next(r for r in res["rows"] if r["ticker"] == "BBB")
    assert bbb["plan_stop"] == 96.0 and abs(bbb["risk_at_stop"] - 0.0064) < 1e-9, bbb
    prop = {c["ticker"]: c for c in tp.propose_stops(res)}
    assert prop["AAA"]["to"] == 96.0 and prop["BBB"]["new_plan"] and "CCC" not in prop, prop


def test_check_book_report_already_out():
    from zoneinfo import ZoneInfo
    snap = {"net_liquidation": 10_000.0, "open_orders": [],
            "positions": [{"ticker": "EEE", "sec": "STK", "qty": 10, "avg_cost": 100.0}]}
    kw = dict(market={"EEE": {"price": 98.0, "atr": 1.0, "sma50": 99.0}},
              triggers={"EEE": {"hard_stop": 95.0}}, today=datetime.date(2026, 10, 28),
              earnings={"EEE": {"date": "2026-10-28", "session": "after close"}})
    rules = lambda res: {f["rule"] for f in res["rows"][0]["flags"]}  # noqa: E731
    assert "EARNINGS_NO_CUSHION" in rules(tp.check_book(snap, **kw))  # start of day
    later = datetime.datetime(2026, 10, 28, 18, 31, tzinfo=ZoneInfo("America/New_York"))
    r = rules(tp.check_book(snap, now=later, **kw))
    assert "EARNINGS_OUT" in r and "EARNINGS_NO_CUSHION" not in r, r


def test_check_book_risk_cap():
    snap = {"net_liquidation": 10_000.0, "open_orders": [],
            "positions": [{"ticker": "DDD", "sec": "STK", "qty": 40, "avg_cost": 100.0}]}
    res = tp.check_book(snap, market={"DDD": {"price": 101.0, "atr": 1.0, "sma50": 99.0}},
                        triggers={"DDD": {"hard_stop": 90.0}},
                        today=datetime.date(2026, 10, 29), earnings={"DDD": None})
    f = {x["rule"]: x for x in res["rows"][0]["flags"]}
    assert "RISK_CAP" in f and "at most 25 shares" in f["RISK_CAP"]["detail"], f   # 4% at risk


def test_apply_stops_writes_trigger_and_position():
    import ibkr_sync
    import position_manager as pm
    import regime_module as rm
    with _Sandbox():
        _write_state(_state({}))
        ibkr_sync.sync_positions({"as_of": "2026-10-29", "net_liquidation": 1.0, "open_orders": [],
                                  "positions": [{"ticker": "MU", "qty": 50, "avg_cost": 800.0}]})
        done = tp.apply_stops([{"ticker": "MU", "from": None, "to": 720.0, "cost": 800.0,
                                "basis": "10% below cost (book limit)", "new_plan": True}],
                              reason="test", now_iso="2026-10-29T09:00:00")
        assert done[0]["status"] == "updated"
        t = rm.load_regime()["triggers"]["MU"]
        assert t["hard_stop"] == 720.0 and t["cost"] == 800.0 and "2026-10-29" in t["checkpoint"]
        assert pm.get_open_positions()[0]["current_stop"] == 720.0


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"all {len(tests)} book-rules tests passed")
