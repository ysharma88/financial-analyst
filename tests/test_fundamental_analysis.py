"""Offline contract tests for fundamental_analysis.py (no network).

Covers the category_scores property the compare-tab radar reads (it crashed
before), the ROIC-WACC spread in the returns pillar, the FCF-yield bands in
financial health with the sign fallback, and the empty-input path.
Run: .venv/bin/python tests/test_fundamental_analysis.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from fundamental_analysis import FundamentalAnalyzer  # noqa: E402

FA = FundamentalAnalyzer()


def test_category_scores_use_display_names_and_drop_missing():
    r = FA.analyze({"pe_trailing": 20.0, "roe": 0.2})
    cats = r.category_scores
    assert set(cats) <= {"Valuation", "Profitability", "Growth", "Financial Health", "Capital Returns"}, cats
    assert "Valuation" in cats and "Profitability" in cats, cats
    assert "Growth" not in cats, cats                      # no growth inputs -> no key
    assert all(isinstance(v, float) for v in cats.values()), cats
    print("ok  test_category_scores_use_display_names_and_drop_missing")


def test_wacc_spread_moves_the_returns_pillar_in_the_right_direction():
    good = FA.analyze({"roic": 0.20, "wacc": 0.07}).components["returns"]   # +13pp
    bad = FA.analyze({"roic": 0.20, "wacc": 0.25}).components["returns"]    # -5pp
    roic_only = FA.analyze({"roic": 0.20}).components["returns"]
    assert good > bad, (good, bad)
    assert bad < roic_only, (bad, roic_only)
    print("ok  test_wacc_spread_moves_the_returns_pillar_in_the_right_direction")


def test_fcf_yield_bands_in_financial_health():
    assert FA.analyze({"free_cashflow": 100.0, "market_cap": 1000.0}).components["health"] == 0.7   # 10%
    assert FA.analyze({"free_cashflow": 30.0, "market_cap": 1000.0}).components["health"] == 0.0   # 3%
    assert FA.analyze({"free_cashflow": -50.0, "market_cap": 1000.0}).components["health"] == -0.6  # negative
    print("ok  test_fcf_yield_bands_in_financial_health")


def test_fcf_falls_back_to_sign_without_market_cap():
    assert FA.analyze({"free_cashflow": 100.0}).components["health"] == 0.5
    assert FA.analyze({"free_cashflow": -1.0}).components["health"] == -0.7
    print("ok  test_fcf_falls_back_to_sign_without_market_cap")


def test_detail_strings_report_the_new_inputs():
    r = FA.analyze({"free_cashflow": 100.0, "market_cap": 1000.0, "roic": 0.2, "wacc": 0.08})
    assert "FCF yield 10.0%" in r.detail["health"], r.detail
    assert "ROIC-WACC +12.0pp" in r.detail["returns"], r.detail
    print("ok  test_detail_strings_report_the_new_inputs")


def test_empty_input_is_neutral_and_bounded():
    r = FA.analyze({})
    assert r.overall_score == 0.0 and r.rating == "Neutral", r
    r = FA.analyze({"pe_trailing": 5.0, "roe": 0.9, "roic": 0.9, "wacc": 0.01,
                    "free_cashflow": 1e9, "market_cap": 1e9})
    assert -1.0 <= r.overall_score <= 1.0, r.overall_score
    print("ok  test_empty_input_is_neutral_and_bounded")


if __name__ == "__main__":
    test_category_scores_use_display_names_and_drop_missing()
    test_wacc_spread_moves_the_returns_pillar_in_the_right_direction()
    test_fcf_yield_bands_in_financial_health()
    test_fcf_falls_back_to_sign_without_market_cap()
    test_detail_strings_report_the_new_inputs()
    test_empty_input_is_neutral_and_bounded()
    print("all fundamental-analysis contract tests passed")
