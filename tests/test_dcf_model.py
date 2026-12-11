"""Offline contract tests for dcf_model.py (no network).

Covers the shared blended WACC (also used by data_fetcher), the beta cap, the
CAPM fallback when market cap is missing, and the margin-of-safety definition,
which must differ from upside rather than alias it.
Run: .venv/bin/python tests/test_dcf_model.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402

import dcf_model as dm  # noqa: E402


def _inc(interest=None, tax=None):
    rows, vals = [], []
    if interest is not None:
        rows.append("Interest Expense"); vals.append(interest)
    if tax is not None:
        rows.append("Tax Rate For Calcs"); vals.append(tax)
    return pd.DataFrame({"2025": vals}, index=rows)


def test_blended_wacc_weights_equity_and_debt():
    # E/V = 0.8, Re = 0.045 + 1.0*0.055 = 0.10, Rd = 10/250 = 0.04, t = 0.25
    info = {"beta": 1.0, "marketCap": 1000.0, "totalDebt": 250.0}
    wacc, defaulted = dm.blended_wacc(info, _inc(interest=-10.0, tax=0.25))
    expected = 0.8 * 0.10 + 0.2 * 0.04 * (1 - 0.25)
    assert abs(wacc - expected) < 1e-9, (wacc, expected)
    assert defaulted is False
    print("ok  test_blended_wacc_weights_equity_and_debt")


def test_blended_wacc_defaults_are_disclosed():
    info = {"marketCap": 1000.0, "totalDebt": 0.0}  # no beta, no statement inputs
    wacc, defaulted = dm.blended_wacc(info, None)
    assert defaulted is True
    assert abs(wacc - (dm.RF_DEFAULT + dm.BETA_DEFAULT * dm.ERP)) < 1e-9
    print("ok  test_blended_wacc_defaults_are_disclosed")


def test_extreme_beta_is_blended_toward_cap():
    info = {"beta": 2.4, "marketCap": 1000.0, "totalDebt": 0.0}
    wacc, _ = dm.blended_wacc(info, None)
    capped = (2.4 + dm.BETA_CAP) / 2
    assert abs(wacc - (dm.RF_DEFAULT + capped * dm.ERP)) < 1e-9
    print("ok  test_extreme_beta_is_blended_toward_cap")


def test_no_market_cap_returns_none_and_dcf_falls_back_to_capm():
    assert dm.blended_wacc({"beta": 1.0}, None) is None
    wacc, defaulted = dm.DCFValuator._wacc({"beta": 1.0}, None)
    assert abs(wacc - (dm.RF_DEFAULT + 1.0 * dm.ERP)) < 1e-9
    assert defaulted is False
    print("ok  test_no_market_cap_returns_none_and_dcf_falls_back_to_capm")


def test_margin_of_safety_is_not_upside():
    info = {
        "currentPrice": 100.0, "sharesOutstanding": 100.0, "freeCashflow": 500.0,
        "beta": 1.0, "marketCap": 10000.0, "totalDebt": 0.0,
        "totalCash": 0.0, "earningsGrowth": 0.08,
    }
    r = dm.DCFValuator().compute(info)
    assert r.error is None, r.error
    assert r.intrinsic_value and r.intrinsic_value > 0
    assert abs(r.upside_pct - (r.intrinsic_value / 100.0 - 1)) < 1e-3
    assert abs(r.margin_of_safety - (1 - 100.0 / r.intrinsic_value)) < 1e-3
    assert r.margin_of_safety != r.upside_pct
    # Margin of safety is a cushion below value, so it can never exceed 100%.
    assert r.margin_of_safety < 1.0
    print("ok  test_margin_of_safety_is_not_upside")


def test_dcf_wacc_matches_shared_formula():
    info = {
        "currentPrice": 100.0, "sharesOutstanding": 100.0, "freeCashflow": 500.0,
        "beta": 1.0, "marketCap": 10000.0, "totalDebt": 2500.0,
        "totalCash": 0.0, "earningsGrowth": 0.08,
    }
    inc = _inc(interest=-100.0, tax=0.2)
    r = dm.DCFValuator().compute(info, income_stmt=inc)
    shared, _ = dm.blended_wacc(info, inc)
    assert abs(r.wacc - round(shared, 4)) < 1e-6, (r.wacc, shared)
    print("ok  test_dcf_wacc_matches_shared_formula")


if __name__ == "__main__":
    test_blended_wacc_weights_equity_and_debt()
    test_blended_wacc_defaults_are_disclosed()
    test_extreme_beta_is_blended_toward_cap()
    test_no_market_cap_returns_none_and_dcf_falls_back_to_capm()
    test_margin_of_safety_is_not_upside()
    test_dcf_wacc_matches_shared_formula()
    print("all DCF contract tests passed")
