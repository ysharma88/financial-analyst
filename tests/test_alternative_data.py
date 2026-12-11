"""Offline contract tests for alternative_data.py (no network).

yfinance is replaced with a fake Ticker and the House disclosure fetch is
blocked, so nothing touches the network or the TTL cache on disk. Checks the
nested result shape app.py reads (sentiment.direction, insider_flow.signal,
cluster_buying.consensus_signal, vanna_charm, congressional), the aggregate
signal, and that failing data degrades per layer without raising.
Run: .venv/bin/python tests/test_alternative_data.py
"""
import os
import sys
from datetime import date, timedelta
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402

import alternative_data as ad  # noqa: E402

OVERALL = {
    "Strong Alternative Buy Signal", "Moderate Buy Signal", "Mild Bullish Lean",
    "Mixed / Conflicting", "Mild Bearish Lean", "Strong Alternative Sell Signal",
    "Insufficient Data",
}


def _fake_ticker(recent_days=10):
    today = date.today()
    expiry = (today + timedelta(days=20)).isoformat()
    txn_date = pd.Timestamp(today - timedelta(days=recent_days))
    insiders = pd.DataFrame({
        "Start Date": [txn_date, txn_date, txn_date],
        "Transaction": ["Purchase at price", "Purchase at price", "Purchase at price"],
        "Shares": [1000, 2000, 500],
        "Value": [100000.0, 200000.0, 50000.0],
        "Insider": ["A", "B", "C"],
        "Position": ["CEO", "CFO", "Director"],
    })
    holders = pd.DataFrame({
        "Holder": ["F1", "F2", "F3"],
        "pctHeld": [0.05, 0.04, 0.03],
        "pctChange": [0.6, 0.7, 0.8],
    })
    calls = pd.DataFrame({"strike": [100.0], "impliedVolatility": [0.3],
                          "openInterest": [500]})
    puts = pd.DataFrame({"strike": [95.0], "impliedVolatility": [0.32],
                         "openInterest": [400]})
    chain = mock.Mock(calls=calls, puts=puts)

    tk = mock.Mock()
    tk.news = []
    tk.insider_transactions = insiders
    tk.institutional_holders = holders
    tk.options = (expiry,)
    tk.option_chain = mock.Mock(return_value=chain)
    return tk, expiry


def _offline(func):
    def wrapper(*a, **k):
        tk, _ = _fake_ticker()
        with mock.patch("yfinance.Ticker", return_value=tk), \
             mock.patch.object(ad.urllib.request, "urlopen", side_effect=OSError("offline")):
            return func(*a, **k)
    wrapper.__name__ = func.__name__
    return wrapper


@_offline
def test_analyze_nested_shape_and_layers():
    res = ad.analyze("AAPL", 150.0)
    assert isinstance(res, ad.AlternativeDataResult)
    assert res.overall_signal in OVERALL, res.overall_signal
    assert isinstance(res.signal_count, int)
    # Layer objects, not strings: app.py calls getattr on these.
    assert isinstance(res.sentiment, ad.SentimentResult)
    assert isinstance(res.insider_flow, ad.InsiderFlowResult)
    assert isinstance(res.cluster_buying, ad.ClusterBuyingResult)
    assert isinstance(res.vanna_charm, ad.VannaCharmResult)
    assert isinstance(res.congressional, ad.CongressionalResult)
    assert res.sentiment.direction in {"Bullish", "Bearish", "Neutral"}
    print("ok  test_analyze_nested_shape_and_layers")


@_offline
def test_insider_and_cluster_detect_buying():
    res = ad.analyze("AAPL", 150.0)
    assert res.insider_flow.error is None, res.insider_flow.error
    assert res.insider_flow.buy_count == 3, res.insider_flow.buy_count
    assert res.insider_flow.signal == "Accumulating", res.insider_flow.signal
    assert res.cluster_buying.error is None, res.cluster_buying.error
    assert res.cluster_buying.cluster_count == 3, res.cluster_buying.cluster_count
    assert "High Conviction" in res.cluster_buying.consensus_signal
    print("ok  test_insider_and_cluster_detect_buying")


@_offline
def test_vanna_uses_expiry_in_window():
    res = ad.analyze("AAPL", 150.0)
    assert res.vanna_charm.error is None, res.vanna_charm.error
    assert res.vanna_charm.expiry_used, "expiry_used empty"
    assert res.vanna_charm.vanna_signal and res.vanna_charm.charm_signal
    print("ok  test_vanna_uses_expiry_in_window")


@_offline
def test_congressional_offline_is_no_signal_not_fabricated():
    res = ad.analyze("AAPL", 150.0)
    assert res.congressional.trades == []
    assert res.congressional.alpha_signal == "No Signal"
    print("ok  test_congressional_offline_is_no_signal_not_fabricated")


@_offline
def test_cached_analyze_returns_result_and_staleness():
    # Bypass the on-disk cache so the test leaves no state behind.
    with mock.patch("cache.get_ttl", return_value=None), \
         mock.patch("cache.set_ttl", return_value=None), \
         mock.patch("cache.get_age_seconds", return_value=None):
        out = ad.cached_analyze(ticker="AAPL", price=150.0)
    assert set(out) >= {"result", "staleness", "cache_hit"}, out.keys()
    assert isinstance(out["result"], ad.AlternativeDataResult)
    assert set(out["staleness"]) == set(ad.TTL)
    print("ok  test_cached_analyze_returns_result_and_staleness")


def test_failing_yfinance_degrades_without_raising():
    with mock.patch("yfinance.Ticker", side_effect=RuntimeError("boom")), \
         mock.patch.object(ad.urllib.request, "urlopen", side_effect=OSError("offline")):
        res = ad.analyze("AAPL", 150.0)
    assert res.overall_signal in OVERALL
    assert res.insider_flow.signal == "No Activity"
    assert res.cluster_buying.consensus_signal == "Neutral"
    print("ok  test_failing_yfinance_degrades_without_raising")


if __name__ == "__main__":
    test_analyze_nested_shape_and_layers()
    test_insider_and_cluster_detect_buying()
    test_vanna_uses_expiry_in_window()
    test_congressional_offline_is_no_signal_not_fabricated()
    test_cached_analyze_returns_result_and_staleness()
    test_failing_yfinance_degrades_without_raising()
    print("all alternative-data contract tests passed")
