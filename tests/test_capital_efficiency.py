"""Offline contract tests for capital_efficiency.py (no network).

Checks that the analyzer returns the attributes app.py and mcp_server.py read
(overall_score, signal, quality_flags, working_capital, capex, capital_return),
that the keyword call used by both callers works, and that missing or empty
data does not raise.
Run: .venv/bin/python tests/test_capital_efficiency.py
"""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402

from capital_efficiency import CapitalEfficiencyAnalyzer  # noqa: E402

SECTION_FIELDS = ("working_capital", "capex", "capital_return")


def _empty():
    return pd.DataFrame()


def _check_result(res):
    assert res is not None
    assert isinstance(res.overall_score, (int, float)), res.overall_score
    assert math.isfinite(float(res.overall_score)), res.overall_score
    assert isinstance(res.signal, str) and res.signal, res.signal
    assert isinstance(res.quality_flags, list), res.quality_flags
    assert isinstance(res.summary, str), res.summary
    for f in SECTION_FIELDS:
        assert hasattr(res, f), f"{f} missing (app.py reads it)"


def test_keyword_call_matches_app_and_mcp():
    # app.py and mcp_server.py call analyze() with exactly these keyword names.
    res = CapitalEfficiencyAnalyzer().analyze(
        info={"grossMargins": 0.4, "operatingMargins": 0.2},
        income_stmt=_empty(), balance_sheet=_empty(), cashflow=_empty(),
    )
    _check_result(res)
    print("ok  test_keyword_call_matches_app_and_mcp")


def test_empty_input_does_not_raise():
    res = CapitalEfficiencyAnalyzer().analyze(
        info={}, income_stmt=_empty(), balance_sheet=_empty(), cashflow=_empty(),
    )
    _check_result(res)
    print("ok  test_empty_input_does_not_raise")


def test_populated_statements_do_not_raise():
    # Statements with the usual yfinance labels; values are illustrative only.
    income = pd.DataFrame(
        {"2025": [1e10, 2e9, 1.5e9]},
        index=["Total Revenue", "Operating Income", "Net Income"],
    )
    balance = pd.DataFrame(
        {"2025": [5e9, 3e9, 4e9, 1e9]},
        index=["Total Assets", "Current Assets", "Current Liabilities", "Total Debt"],
    )
    cash = pd.DataFrame(
        {"2025": [1.8e9, -4e8]},
        index=["Operating Cash Flow", "Capital Expenditure"],
    )
    res = CapitalEfficiencyAnalyzer().analyze(
        info={"sharesOutstanding": 1e9, "marketCap": 2e10},
        income_stmt=income, balance_sheet=balance, cashflow=cash,
    )
    _check_result(res)
    print("ok  test_populated_statements_do_not_raise")


if __name__ == "__main__":
    test_keyword_call_matches_app_and_mcp()
    test_empty_input_does_not_raise()
    test_populated_statements_do_not_raise()
    print("all capital-efficiency contract tests passed")
