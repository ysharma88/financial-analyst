"""Offline contract tests for sector_metrics.py (no network).

Checks that every sector branch returns the result shape app.py and
mcp_server.py read, that scores stay in range, and that empty input does not
raise. Run: .venv/bin/python tests/test_sector_metrics.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402

from sector_metrics import SectorMetricsAnalyzer, SectorMetricsResult  # noqa: E402

UNIVERSAL_FIELDS = ("ev_revenue", "ev_ebit", "total_shareholder_yield",
                    "ev_revenue_signal", "ev_ebit_signal")

SECTOR_CASES = [
    ("TECH", {"sector": "Technology", "industry": "Software—Infrastructure",
              "enterpriseValue": 5e10, "totalRevenue": 1e10, "ebit": 2e9,
              "grossMargins": 0.72, "operatingMargins": 0.28}),
    ("BANK", {"sector": "Financial Services", "industry": "Banks—Regional",
              "enterpriseValue": 3e10, "totalRevenue": 8e9,
              "grossMargins": 0.5, "operatingMargins": 0.3}),
    ("REIT", {"sector": "Real Estate", "industry": "REIT—Retail",
              "enterpriseValue": 2e10, "totalRevenue": 2e9,
              "grossMargins": 0.6, "operatingMargins": 0.4}),
    ("RETAIL", {"sector": "Consumer Cyclical", "industry": "Restaurants",
                "enterpriseValue": 1e10, "totalRevenue": 5e9,
                "grossMargins": 0.3, "operatingMargins": 0.08}),
    ("ENERGY", {"sector": "Energy", "industry": "Oil & Gas E&P",
                "enterpriseValue": 4e10, "totalRevenue": 6e9,
                "grossMargins": 0.4, "operatingMargins": 0.2}),
    ("GENERIC", {"sector": "Industrials", "industry": "Aerospace & Defense",
                 "enterpriseValue": 2e10, "totalRevenue": 4e9,
                 "grossMargins": 0.25, "operatingMargins": 0.12}),
]


def _empty():
    return pd.DataFrame()


def _check_result(res, expected_sector=None):
    assert isinstance(res, SectorMetricsResult), type(res)
    assert isinstance(res.overall_score, (int, float)), res.overall_score
    assert -1.0 <= float(res.overall_score) <= 1.0, res.overall_score
    assert isinstance(res.signal, str) and res.signal, res.signal
    assert isinstance(res.quality_flags, list), res.quality_flags
    assert isinstance(res.applicable_module, str) and res.applicable_module
    if expected_sector is not None:
        assert res.sector == expected_sector, (res.sector, expected_sector)
    u = getattr(res, "universal", None)
    assert u is not None, "universal metrics missing (app.py reads it)"
    for f in UNIVERSAL_FIELDS:
        assert hasattr(u, f), f"universal.{f} missing"


def test_each_sector_branch_returns_contract():
    analyzer = SectorMetricsAnalyzer()
    for label, info in SECTOR_CASES:
        res = analyzer.analyze(ticker=label, info=info, income_stmt=_empty(),
                               balance_sheet=_empty(), cashflow=_empty())
        _check_result(res, expected_sector=info["sector"])
    print("ok  test_each_sector_branch_returns_contract")


def test_empty_input_does_not_raise():
    res = SectorMetricsAnalyzer().analyze(ticker="NONE", info={}, income_stmt=_empty(),
                                          balance_sheet=_empty(), cashflow=_empty())
    _check_result(res)
    print("ok  test_empty_input_does_not_raise")


def test_keyword_call_matches_app_and_mcp():
    # app.py and mcp_server.py call analyze() with these exact keyword names.
    res = SectorMetricsAnalyzer().analyze(
        ticker="AAPL", info=SECTOR_CASES[0][1], income_stmt=_empty(),
        balance_sheet=_empty(), cashflow=_empty(),
    )
    _check_result(res)
    print("ok  test_keyword_call_matches_app_and_mcp")


if __name__ == "__main__":
    test_each_sector_branch_returns_contract()
    test_empty_input_does_not_raise()
    test_keyword_call_matches_app_and_mcp()
    print("all sector-metrics contract tests passed")
