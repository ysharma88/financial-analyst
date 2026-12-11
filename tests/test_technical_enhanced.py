"""Offline contract tests for technical_enhanced.py (no network).

yfinance is patched so the SPY benchmark download and the options and
short-interest lookups never touch the network. Checks the sections app.py
reads (rs, momentum, structure), the signal vocabularies the app's colour and
timing gates depend on, and that empty, short, or failing data does not raise.
Run: .venv/bin/python tests/test_technical_enhanced.py
"""
import math
import os
import sys
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import technical_enhanced as te  # noqa: E402

MOMENTUM_LABELS = {"UNKNOWN", "STRONG_BULL", "BULL", "NEUTRAL", "BEAR", "STRONG_BEAR"}
STRUCTURE_LABELS = {"UNKNOWN", "BREAKOUT", "STRONG", "MIXED", "WEAK", "DISTRIBUTION"}


def _history(days=320, seed=7):
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0.0004, 0.012, days))
    idx = pd.bdate_range(end="2026-12-10", periods=days)
    return pd.DataFrame({
        "Open": close, "High": close * 1.01, "Low": close * 0.99,
        "Close": close, "Volume": np.full(days, 1e6),
    }, index=idx)


def _no_network(func):
    """Run func with yfinance calls patched to fail fast and offline."""
    def wrapper(*a, **k):
        with mock.patch.object(te.yf, "download", return_value=pd.DataFrame()), \
             mock.patch.object(te.yf, "Ticker", side_effect=RuntimeError("offline")):
            return func(*a, **k)
    wrapper.__name__ = func.__name__
    return wrapper


def _check_result(res):
    assert res is not None
    for f in ("rs", "momentum", "structure", "short_interest", "options"):
        assert hasattr(res, f), f"{f} missing (app.py reads it)"
    assert isinstance(res.quality_flags, list), res.quality_flags
    assert isinstance(res.overall_score, (int, float)), res.overall_score
    assert math.isfinite(float(res.overall_score)), res.overall_score
    assert -1.0 <= float(res.overall_score) <= 1.0, res.overall_score
    assert isinstance(res.signal, str) and res.signal, res.signal


@_no_network
def test_keyword_call_and_sections():
    res = te.TechnicalEnhancedAnalyzer().analyze(
        ticker="AAPL", history=_history(), info={"sector": "Technology"})
    _check_result(res)
    assert res.momentum.momentum_signal in MOMENTUM_LABELS, res.momentum.momentum_signal
    assert res.structure.structure_signal in STRUCTURE_LABELS, res.structure.structure_signal
    print("ok  test_keyword_call_and_sections")


@_no_network
def test_empty_and_short_history_do_not_raise():
    for hist in (None, pd.DataFrame(), _history(days=10)):
        res = te.TechnicalEnhancedAnalyzer().analyze(ticker="X", history=hist, info={})
        _check_result(res)
    print("ok  test_empty_and_short_history_do_not_raise")


@_no_network
def test_missing_info_does_not_raise():
    res = te.TechnicalEnhancedAnalyzer().analyze(ticker="X", history=_history(), info=None)
    _check_result(res)
    print("ok  test_missing_info_does_not_raise")


if __name__ == "__main__":
    test_keyword_call_and_sections()
    test_empty_and_short_history_do_not_raise()
    test_missing_info_does_not_raise()
    print("all technical-enhanced contract tests passed")
