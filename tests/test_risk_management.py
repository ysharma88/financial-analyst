"""Offline contract tests for risk_management.py (no network, no IBKR).

Checks the fields app.py (trade-plan tab and trade-setup gate) and
mcp_server read, the book-rule cap on every ATR-based stop, and that short,
empty or column-less frames return a safe profile instead of raising.
Run: .venv/bin/python tests/test_risk_management.py
"""
import dataclasses
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from risk_management import RiskManager, RiskRewardScenario  # noqa: E402


def _walk(n: int, seed: int, drift: float = 0.0004, vol: float = 0.02):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    high = close * (1 + rng.uniform(0, 0.02, n))
    low = close * (1 - rng.uniform(0, 0.02, n))
    return pd.DataFrame({"Close": close, "High": high, "Low": low})


def _frame(close: float, half_range: float, n: int = 40):
    return pd.DataFrame({"Close": [close] * n, "High": [close + half_range] * n,
                         "Low": [close - half_range] * n})


def test_trade_plan_fields_are_populated():
    # app.py gates READY on stop_losses / risk_reward and reads position_sizes[0]
    df = _walk(320, seed=7)
    entry = float(df["Close"].iloc[-1])
    rp = RiskManager().analyze(df, entry_price=entry, account_size=100_000,
                               risk_pct=1.0, target_prices=[entry * 1.2])
    assert rp.stop_losses and rp.risk_reward and rp.position_sizes, rp
    assert rp.position_sizes[0].method == "Fixed Risk (ATR Stop)"
    assert rp.position_sizes[0].shares > 0
    assert rp.sharpe_approx is not None and rp.max_drawdown is not None
    print("ok  test_trade_plan_fields_are_populated")


def test_every_atr_stop_respects_the_10pct_cap():
    df = _frame(100, 10)  # ATR 20 -> raw 2x stop 60, far beyond the cap
    rp = RiskManager().analyze(df, entry_price=100, account_size=100_000, risk_pct=1)
    atr_stops = [s for s in rp.stop_losses if s.method.startswith("ATR")]
    assert atr_stops, rp.stop_losses
    assert all(s.stop_price >= 90.0 - 1e-9 for s in atr_stops), atr_stops
    assert rp.wide_swing and rp.stop_basis == "10% cap"
    # the 3x level is identical to the cap here, so it is not listed separately
    assert [s.method for s in atr_stops] == ["ATR (2x)"], atr_stops
    print("ok  test_every_atr_stop_respects_the_10pct_cap")


def test_volatility_sizing_hidden_on_wide_swing():
    # wide swing (ATR 20 on a $100 stock): the uncapped-ATR row must not appear
    wide = RiskManager().analyze(_frame(100, 10), entry_price=100, account_size=100_000, risk_pct=1)
    assert wide.wide_swing
    assert "Volatility-Based (ATR)" not in [p.method for p in wide.position_sizes], wide.position_sizes
    assert wide.position_sizes[0].method == "Fixed Risk (ATR Stop)"
    # narrow swing keeps the row
    calm = _walk(320, 7)
    narrow = RiskManager().analyze(calm, entry_price=float(calm["Close"].iloc[-1]),
                                   account_size=100_000, risk_pct=1)
    assert not narrow.wide_swing
    assert "Volatility-Based (ATR)" in [p.method for p in narrow.position_sizes], narrow.position_sizes
    print("ok  test_volatility_sizing_hidden_on_wide_swing")


def test_risk_reward_targets_use_the_book_stop():
    rp = RiskManager().analyze(_frame(100, 1), entry_price=100, account_size=100_000,
                               risk_pct=1, target_prices=[120.0])
    primary = next(s for s in rp.stop_losses if s.method == "ATR (2x)")
    assert primary.stop_price == 96.0, primary
    scen = rp.risk_reward[0]
    assert scen.target_price == 120.0 and scen.risk_pct == round(primary.distance_pct, 2)
    assert scen.risk_reward_ratio == scen.ratio
    print("ok  test_risk_reward_targets_use_the_book_stop")


def test_risk_reward_alias_on_scenario():
    s = RiskRewardScenario(label="2.0R Target", target_price=110.0, reward_pct=10.0,
                           risk_pct=5.0, ratio=2.0)
    assert s.risk_reward_ratio == 2.0
    print("ok  test_risk_reward_alias_on_scenario")


def test_profile_serialises_for_mcp():
    df = _walk(320, seed=11)
    rp = RiskManager().analyze(df, entry_price=float(df["Close"].iloc[-1]),
                               account_size=100_000, risk_pct=1.0)
    json.dumps(dataclasses.asdict(rp))
    print("ok  test_profile_serialises_for_mcp")


def test_sparse_frames_return_unset_profile():
    cases = [
        ("empty", _walk(320, 3).iloc[:0]),
        ("none", None),
        ("short", _walk(320, 3).iloc[:3]),
    ]
    for name, frame in cases:
        rp = RiskManager().analyze(frame, entry_price=100.0, account_size=100_000)
        assert rp.max_drawdown is None and rp.sharpe_approx is None and rp.stop_losses == [], name
    # a Close-only frame still gets statistics, but no ATR stops
    rp = RiskManager().analyze(_walk(320, 3)[["Close"]], entry_price=100.0, account_size=100_000)
    assert rp.sharpe_approx is not None and rp.stop_losses == [] and rp.suggested_stop is None
    print("ok  test_sparse_frames_return_unset_profile")


if __name__ == "__main__":
    test_trade_plan_fields_are_populated()
    test_every_atr_stop_respects_the_10pct_cap()
    test_volatility_sizing_hidden_on_wide_swing()
    test_risk_reward_targets_use_the_book_stop()
    test_risk_reward_alias_on_scenario()
    test_profile_serialises_for_mcp()
    test_sparse_frames_return_unset_profile()
    print("all risk-management contract tests passed")
