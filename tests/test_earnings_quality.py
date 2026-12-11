"""Offline contract tests for earnings_quality.py (no network).

Uses hand-built statement frames. Checks the fields app.py reads, the headline
label vocabulary, the DataFrame earnings_history path (the local stub raised
ValueError on `df or []`), list-style history, all-None inputs, and the
intelligence_note adapter that maps headline labels onto Bullish/Neutral/Bearish.
Run: .venv/bin/python tests/test_earnings_quality.py
"""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402

from earnings_quality import EarningsQualityAnalyzer  # noqa: E402
import intelligence_note as inote  # noqa: E402

HEADLINE = {"HIGH QUALITY", "ABOVE AVERAGE", "AVERAGE", "BELOW AVERAGE", "LOW QUALITY"}
TRIO = {"Bullish", "Neutral", "Bearish"}


def _statements():
    cols = ["2025", "2024"]
    inc = pd.DataFrame({"2025": [100.0, 1000.0], "2024": [90.0, 900.0]},
                       index=["Net Income", "Total Revenue"])
    cf = pd.DataFrame({"2025": [130.0, -20.0, 10.0], "2024": [100.0, -20.0, 10.0]},
                      index=["Operating Cash Flow", "Capital Expenditure",
                             "Stock Based Compensation"])
    bs = pd.DataFrame({"2025": [1000.0, 150.0, 100.0], "2024": [950.0, 120.0, 100.0]},
                      index=["Total Assets", "Accounts Receivable", "Ordinary Shares Number"])
    return inc, bs, cf


def _eh_df():
    return pd.DataFrame(
        {"epsActual": [1.0, 0.9, 0.8, 0.7], "epsEstimate": [1.1, 1.0, 0.9, 0.8]},
        index=pd.date_range("2025-03-31", periods=4, freq="QE"),
    )


def test_full_analysis_fields_and_vocab():
    inc, bs, cf = _statements()
    res = EarningsQualityAnalyzer().analyze(
        info={"sharesOutstanding": 100}, income_stmt=inc, balance_sheet=bs,
        cashflow=cf, earnings_history=_eh_df())
    assert res.signal in HEADLINE, res.signal
    assert -1.0 <= res.overall_score <= 1.0
    assert isinstance(res.quality_flags, list)
    assert res.avg_surprise_pct is not None
    assert res.surprise_trend != "N/A"
    assert res.sloan_accruals_ratio is not None
    assert res.summary, "summary should be populated"
    print("ok  test_full_analysis_fields_and_vocab")


def test_dataframe_history_does_not_raise():
    # Regression: the local stub used `history or []`, which raises on a DataFrame.
    res = EarningsQualityAnalyzer().analyze(
        info={}, income_stmt=None, balance_sheet=None, cashflow=None,
        earnings_history=_eh_df())
    assert res.avg_surprise_pct is not None
    assert math.isclose(res.avg_surprise_pct, round(
        sum((a - e) / abs(e) for a, e in zip([1.0, 0.9, 0.8, 0.7], [1.1, 1.0, 0.9, 0.8])) / 4 * 100,
        1), abs_tol=0.5)
    print("ok  test_dataframe_history_does_not_raise")


def test_list_history_works():
    hist = [{"epsActual": 1.0, "epsEstimate": 0.9}, {"epsActual": 0.5, "epsEstimate": 0.6}]
    res = EarningsQualityAnalyzer().analyze(earnings_history=hist)
    assert res.avg_surprise_pct is not None
    print("ok  test_list_history_works")


def test_all_none_inputs_degrade():
    res = EarningsQualityAnalyzer().analyze()
    assert res.signal in HEADLINE, res.signal
    assert res.sloan_accruals_ratio is None
    assert res.avg_surprise_pct is None
    print("ok  test_all_none_inputs_degrade")


def test_intelligence_adapter_maps_to_trio():
    inc, bs, cf = _statements()
    out = inote._earnings_quality(info={}, inc=inc, bs=bs, cf=cf, earnings_history=_eh_df())
    assert out["signal"] in TRIO, out["signal"]
    assert out["signal_label"] in HEADLINE, out["signal_label"]
    assert out["summary"]
    print("ok  test_intelligence_adapter_maps_to_trio")


if __name__ == "__main__":
    test_full_analysis_fields_and_vocab()
    test_dataframe_history_does_not_raise()
    test_list_history_works()
    test_all_none_inputs_degrade()
    test_intelligence_adapter_maps_to_trio()
    print("all earnings-quality contract tests passed")
