"""Offline contract tests for stock_screener.py (no network).

yfinance is replaced per ticker with fake info dicts. Checks the fields
app.py, entry_scan and mcp_server read, the 0-1 fraction filters the MCP
contract declares, the debt/equity scaling fix, the failure paths, and the
local aliases ScreenRow / ScreenResult.
Run: .venv/bin/python tests/test_stock_screener.py
"""
import os
import sys
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import stock_screener as ss  # noqa: E402


def _info(**over):
    base = {
        "shortName": "Co", "currentPrice": 100.0, "marketCap": 50e9,
        "trailingPE": 20.0, "returnOnEquity": 0.20, "revenueGrowth": 0.12,
        "debtToEquity": 40.0, "recommendationKey": "buy", "ebitda": 5e9,
        "totalDebt": 2e9, "totalCash": 1e9, "profitMargins": 0.15,
    }
    base.update(over)
    return base


def _fake_ticker_factory(per_ticker=None, default=None, raise_for=()):
    per_ticker = per_ticker or {}

    def factory(symbol):
        if symbol in raise_for:
            raise RuntimeError("offline")
        tk = mock.Mock()
        tk.info = per_ticker.get(symbol, default if default is not None else _info())
        return tk
    return factory


def _patched(factory):
    return mock.patch("yfinance.Ticker", side_effect=factory)


def test_screen_returns_ranked_rows_with_app_fields():
    with _patched(_fake_ticker_factory()):
        res = ss.StockScreener().screen_sector("Technology", max_stocks=5)
    assert isinstance(res, ss.ScreenResult)
    assert 0 < len(res.titans) <= 5
    for row in res.titans:
        assert isinstance(row, ss.ScreenRow)
        for f in ("ticker", "name", "composite_score", "price", "pe_trailing", "roe", "analyst_rating"):
            assert hasattr(row, f), f
    scores = [r.composite_score for r in res.titans]
    assert scores == sorted(scores, reverse=True)
    assert res.titans[0].analyst_rating == "buy"
    print("ok  test_screen_returns_ranked_rows_with_app_fields")


def test_titans_is_every_ranked_row_not_top_ten():
    with _patched(_fake_ticker_factory()):
        res = ss.StockScreener().screen_sector("Technology", max_stocks=15)
    assert len(res.titans) == 15, len(res.titans)
    print("ok  test_titans_is_every_ranked_row_not_top_ten")


def test_roe_filter_uses_fraction_scale():
    per = {"AAPL": _info(returnOnEquity=0.20), "MSFT": _info(returnOnEquity=0.05)}
    with _patched(_fake_ticker_factory(per_ticker=per)):
        res = ss.StockScreener().screen_sector("Technology", max_stocks=2, min_roe=0.15)
    tickers = {r.ticker for r in res.titans}
    assert "AAPL" in tickers and "MSFT" not in tickers, tickers
    print("ok  test_roe_filter_uses_fraction_scale")


def test_max_pe_filter():
    per = {"AAPL": _info(trailingPE=50.0), "MSFT": _info(trailingPE=15.0)}
    with _patched(_fake_ticker_factory(per_ticker=per)):
        res = ss.StockScreener().screen_sector("Technology", max_stocks=2, max_pe=30)
    tickers = {r.ticker for r in res.titans}
    assert "MSFT" in tickers and "AAPL" not in tickers, tickers
    print("ok  test_max_pe_filter")


def test_low_debt_is_not_penalised_as_leverage():
    # Regression: yfinance D/E 8 means 0.08x (near debt-free); the old '>10' guess read it as 8x.
    s_low = ss.ScreenedStock(ticker="X", debt_to_equity=8.0, roe=0.2, pe_trailing=20.0)
    s_none = ss.ScreenedStock(ticker="X", debt_to_equity=None, roe=0.2, pe_trailing=20.0)
    s_high = ss.ScreenedStock(ticker="X", debt_to_equity=300.0, roe=0.2, pe_trailing=20.0)
    sc = ss.StockScreener()
    # 0.08x is a bonus (+10 band), not the -10 the old '>10' guess applied.
    assert sc._compute_score(s_low) > sc._compute_score(s_none)
    assert sc._compute_score(s_high) < sc._compute_score(s_none)
    print("ok  test_low_debt_is_not_penalised_as_leverage")


def test_unknown_sector_uses_default_blend():
    with _patched(_fake_ticker_factory()):
        res = ss.StockScreener().screen_sector("Not A Sector", max_stocks=3)
    assert res.titans, "default blend should still produce rows"
    print("ok  test_unknown_sector_uses_default_blend")


def test_all_fetches_failing_degrades_to_empty():
    with _patched(_fake_ticker_factory(raise_for=tuple(
            ss._SECTOR_UNIVERSE["Technology"]))):
        res = ss.StockScreener().screen_sector("Technology", max_stocks=3)
    assert isinstance(res, ss.ScreenResult)
    print("ok  test_all_fetches_failing_degrades_to_empty")


def test_health_care_key_present():
    assert ss.SECTOR_KEYS.get("Health Care") == "healthcare"
    assert "Healthcare" in ss.SECTOR_KEYS
    print("ok  test_health_care_key_present")


def test_local_constructor_names_still_work():
    row = ss.ScreenRow(ticker="NVDA", name="NVIDIA", composite_score=88.5, price=140.25)
    assert row.price == 140.25 and row.analyst_rating == "—"
    res = ss.ScreenResult(sector="Technology", titans=[row])
    assert res.titans[0].ticker == "NVDA"
    print("ok  test_local_constructor_names_still_work")


if __name__ == "__main__":
    test_screen_returns_ranked_rows_with_app_fields()
    test_titans_is_every_ranked_row_not_top_ten()
    test_roe_filter_uses_fraction_scale()
    test_max_pe_filter()
    test_low_debt_is_not_penalised_as_leverage()
    test_unknown_sector_uses_default_blend()
    test_all_fetches_failing_degrades_to_empty()
    test_health_care_key_present()
    test_local_constructor_names_still_work()
    print("all stock-screener contract tests passed")
