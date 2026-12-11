"""Offline contract tests for sector_analysis.py (no network).

yfinance is replaced with synthetic price paths. Checks the momentum banding and
horizon weights, the cycle and rate-sensitivity adjustments, relative strength vs
the S&P 500, the favour/underweight narrative, the fallback path when the batch
download fails, and that score_stock_sector still returns a copy.
Run: .venv/bin/python tests/test_sector_analysis.py
"""
import os
import sys
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import sector_analysis as sa  # noqa: E402


def _path(total_ret, n=140):
    """Flat at 100, then a single final-day move to 100 * (1 + total_ret).
    Every horizon (1w..6m) therefore returns exactly total_ret."""
    s = np.full(n, 100.0)
    s[-1] = 100.0 * (1.0 + total_ret)
    return pd.Series(s)


def _batch(returns):
    """Build a yf.download-shaped frame: columns (symbol, 'Close')."""
    frames = {sym: pd.DataFrame({"Close": _path(r)}) for sym, r in returns.items()}
    return pd.concat(frames, axis=1)


def _returns(overrides=None):
    r = {etf: 0.0 for etf in sa.SECTOR_ETFS.values()}
    r["^GSPC"] = 0.0
    r.update(overrides or {})
    return r


def _analyze(returns, **kwargs):
    fake_download = mock.Mock(return_value=_batch(returns))
    with mock.patch("yfinance.download", fake_download), \
            mock.patch("yfinance.Ticker", side_effect=AssertionError("no fallback expected")):
        return sa.SectorAnalyzer().analyze(**kwargs)


def _row(res, sector):
    return next(r for r in res.sectors if r["sector"] == sector)


def test_horizon_returns_and_momentum_banding():
    perf = sa._horizon_returns(_path(0.15))
    assert set(perf) == {"1w", "1m", "3m", "6m"}
    assert all(abs(v - 0.15) < 0.01 for v in perf.values())
    assert abs(sa._momentum_score(perf) - 1.0) < 1e-9
    assert abs(sa._momentum_score(sa._horizon_returns(_path(-0.15))) + 1.0) < 1e-9
    assert abs(sa._momentum_score(sa._horizon_returns(_path(0.0)))) < 1e-9
    print("ok  test_horizon_returns_and_momentum_banding")


def test_momentum_uses_available_weight_when_history_is_short():
    # 10 days of history: only 1w is available, so the score is the 1w band alone.
    perf = sa._horizon_returns(_path(0.15, n=10))
    assert perf["1w"] is not None and perf["3m"] is None and perf["6m"] is None
    assert abs(sa._momentum_score(perf) - 1.0) < 1e-9
    assert sa._momentum_score({"1w": None, "1m": None, "3m": None, "6m": None}) is None
    print("ok  test_momentum_uses_available_weight_when_history_is_short")


def test_ranking_follows_momentum_and_cycle_fit():
    res = _analyze(_returns({"XLK": 0.20, "XLE": -0.20, "^GSPC": 0.05}),
                   cycle_phase="Mid-cycle", rates_rising=False)
    assert res.sectors[0]["sector"] == "Technology"
    assert res.sectors[-1]["sector"] == "Energy"
    tech = _row(res, "Technology")
    assert tech["momentum_score"] == 1.0
    assert abs(tech["score"] - (1.0 * 0.2 + 1.0 * 0.15)) < 1e-6
    assert res.cycle_phase == "Mid-cycle" and res.rates_rising is False
    print("ok  test_ranking_follows_momentum_and_cycle_fit")


def test_relative_strength_vs_sp500_is_reported():
    res = _analyze(_returns({"XLK": 0.20, "^GSPC": 0.05}))
    tech = _row(res, "Technology")
    # 20% - 5% = 15 percentage points; the row keeps the old momentum_3m key.
    assert abs(tech["relative_strength_3m"] - 15.0) < 0.1
    assert abs(tech["momentum_3m"] - 0.20) < 0.01
    assert res.sp500_3m is not None and abs(res.sp500_3m - 0.05) < 0.01
    print("ok  test_relative_strength_vs_sp500_is_reported")


def test_rate_sensitivity_when_rates_rising():
    res = _analyze(_returns(), cycle_phase="Mid-cycle", rates_rising=True)
    # Mid-cycle favours Technology (1.0) and not Financials (0.0).
    assert abs(_row(res, "Technology")["cycle_fit"] - 0.5) < 1e-9   # 1.0 - 0.5
    assert abs(_row(res, "Financials")["cycle_fit"] - 0.25) < 1e-9  # 0.0 + 0.25
    assert abs(_row(res, "Real Estate")["cycle_fit"] + 0.5) < 1e-9  # 0.0 - 0.5
    assert _row(res, "Financials")["rate_sensitivity"] == "positive"
    assert _row(res, "Utilities")["rate_sensitivity"] == "negative"
    assert _row(res, "Health Care")["rate_sensitivity"] == "neutral"
    print("ok  test_rate_sensitivity_when_rates_rising")


def test_rates_flat_leaves_cycle_fit_untouched():
    res = _analyze(_returns(), cycle_phase="Mid-cycle", rates_rising=False)
    assert _row(res, "Technology")["cycle_fit"] == 1.0
    assert _row(res, "Financials")["cycle_fit"] == 0.0
    assert _row(res, "Real Estate")["cycle_fit"] == 0.0
    print("ok  test_rates_flat_leaves_cycle_fit_untouched")


def test_rotation_narrative_and_summary():
    res = _analyze(_returns({"XLK": 0.20, "XLE": -0.20}), cycle_phase="Mid-cycle")
    assert "**Favor:**" in res.rotation_recommendation
    assert "**Underweight:**" in res.rotation_recommendation
    assert "Technology" in res.rotation_recommendation.split("**Underweight:**")[0]
    assert "Energy" in res.rotation_recommendation.split("**Underweight:**")[1]
    assert "Mid-cycle" in res.summary and "Technology" in res.summary
    print("ok  test_rotation_narrative_and_summary")


def test_batch_failure_falls_back_to_per_ticker_history():
    def fake_ticker(symbol):
        m = mock.Mock()
        m.history.return_value = pd.DataFrame({"Close": _path(0.20 if symbol == "XLK" else 0.0)})
        return m

    with mock.patch("yfinance.download", side_effect=RuntimeError("rate limited")), \
            mock.patch("yfinance.Ticker", side_effect=fake_ticker):
        res = sa.SectorAnalyzer().analyze(cycle_phase="Mid-cycle")
    assert len(res.sectors) == len(sa.SECTOR_ETFS)
    assert res.sectors[0]["sector"] == "Technology"
    print("ok  test_batch_failure_falls_back_to_per_ticker_history")


def test_all_fetches_failing_still_constructs():
    with mock.patch("yfinance.download", side_effect=RuntimeError("down")), \
            mock.patch("yfinance.Ticker", side_effect=RuntimeError("down")):
        res = sa.SectorAnalyzer().analyze(cycle_phase="Mid-cycle")
    assert len(res.sectors) == len(sa.SECTOR_ETFS)
    assert all(r["momentum_3m"] is None and r["momentum_score"] is None for r in res.sectors)
    print("ok  test_all_fetches_failing_still_constructs")


def test_score_stock_sector_returns_copy_with_alignment():
    res = _analyze(_returns({"XLK": 0.20}), cycle_phase="Mid-cycle")
    annotated = sa.SectorAnalyzer().score_stock_sector(res, "Technology")
    assert annotated is not res
    assert annotated.current_sector == "Technology"
    assert annotated.cycle_alignment.startswith("#1/11 in rotation ranking")
    assert "favored" in annotated.cycle_alignment
    assert res.current_sector is None and res.cycle_alignment is None  # original untouched
    # yfinance label alias resolves to the canonical sector
    fin = sa.SectorAnalyzer().score_stock_sector(res, "Financial Services")
    assert fin.current_sector == "Financials"
    print("ok  test_score_stock_sector_returns_copy_with_alignment")


if __name__ == "__main__":
    test_horizon_returns_and_momentum_banding()
    test_momentum_uses_available_weight_when_history_is_short()
    test_ranking_follows_momentum_and_cycle_fit()
    test_relative_strength_vs_sp500_is_reported()
    test_rate_sensitivity_when_rates_rising()
    test_rates_flat_leaves_cycle_fit_untouched()
    test_rotation_narrative_and_summary()
    test_batch_failure_falls_back_to_per_ticker_history()
    test_all_fetches_failing_still_constructs()
    test_score_stock_sector_returns_copy_with_alignment()
    print("all sector-analysis contract tests passed")
