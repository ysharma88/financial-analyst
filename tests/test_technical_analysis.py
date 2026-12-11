"""Offline contract test for technical_analysis.TechnicalResult.category_scores.

The compare-tab radar in app.py reads category_scores from both the
fundamental and technical results; the technical one was missing.
Run: .venv/bin/python tests/test_technical_analysis.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from technical_analysis import TechnicalResult  # noqa: E402


def test_category_scores_use_display_names_and_drop_missing():
    r = TechnicalResult(overall_score=0.2, components={"trend": 0.5, "momentum": None, "location": -0.3})
    cats = r.category_scores
    assert cats == {"Trend": 0.5, "Price Location": -0.3}, cats
    print("ok  test_category_scores_use_display_names_and_drop_missing")


def test_empty_components_give_empty_radar_input():
    assert TechnicalResult().category_scores == {}
    print("ok  test_empty_components_give_empty_radar_input")


if __name__ == "__main__":
    test_category_scores_use_display_names_and_drop_missing()
    test_empty_components_give_empty_radar_input()
    print("all technical-analysis contract tests passed")
