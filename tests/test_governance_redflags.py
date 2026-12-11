"""Offline contract tests for governance_redflags.py (no network).

Covers the checks ported from July (VIE/ADR structure, executive pay vs net
income), the context-only insider ownership, the corrected Chinese ADR ticker
list (LULU is not an ADR), and the string-based red-flag contract the app,
intelligence_note and reasoning_engine rely on.
Run: .venv/bin/python tests/test_governance_redflags.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import governance_redflags as gr  # noqa: E402

GA = gr.GovernanceAnalyzer()


def _run(info=None, officers=None):
    return GA.analyze(info=info or {}, company_officers=officers or [])


def test_vie_adr_is_flagged_and_scored():
    g = _run({"symbol": "BABA", "country": "China"})
    assert any(f.startswith("VIE structure") for f in g.red_flags), g.red_flags
    assert g.risk_score == 12, g.risk_score
    print("ok  test_vie_adr_is_flagged_and_scored")


def test_hong_kong_listing_is_flagged():
    g = _run({"symbol": "0700.HK", "exchange": "HKG"})
    assert any(f.startswith("VIE structure") for f in g.red_flags), g.red_flags
    print("ok  test_hong_kong_listing_is_flagged")


def test_lululemon_is_not_a_chinese_adr():
    g = _run({"symbol": "LULU", "country": "United States", "exchange": "NMS"})
    assert not any("VIE" in f for f in g.red_flags), g.red_flags
    assert g.risk_score == 0, g.risk_score
    print("ok  test_lululemon_is_not_a_chinese_adr")


def test_xpeng_uses_its_real_ticker():
    assert gr._is_chinese_adr({"symbol": "XPEV"})
    assert not gr._is_chinese_adr({"symbol": "XPENG"})
    print("ok  test_xpeng_uses_its_real_ticker")


def test_executive_pay_scores_on_two_bands():
    info = {"netIncomeToCommon": 100e6, "symbol": "ACME", "country": "United States"}
    mid = _run(info, [{"name": "CEO", "totalPay": 15e6}])          # 15%
    high = _run(info, [{"name": "CEO", "totalPay": 25e6}])         # 25%
    low = _run(info, [{"name": "CEO", "totalPay": 5e6}])           # 5%
    assert mid.risk_score == 8 and any("above 11%" in f for f in mid.red_flags), mid
    assert high.risk_score == 12 and any("above 20%" in f for f in high.red_flags), high
    assert low.risk_score == 0 and low.red_flags == [], low
    assert mid.mgmt_pay_pct == 15.0, mid.mgmt_pay_pct
    print("ok  test_executive_pay_scores_on_two_bands")


def test_pay_is_skipped_without_positive_net_income():
    g = _run({"netIncomeToCommon": -5e6}, [{"name": "CEO", "totalPay": 10e6}])
    assert g.risk_score == 0 and g.mgmt_pay_pct is None, g
    print("ok  test_pay_is_skipped_without_positive_net_income")


def test_insider_ownership_is_context_not_scored():
    g = _run({"heldPercentInsiders": 0.62})
    assert g.risk_score == 0 and g.red_flags == [], g
    assert g.insider_ownership_pct == 62.0, g.insider_ownership_pct
    assert any("insider ownership 62.0%" in c and "not scored" in c for c in g.context), g.context
    print("ok  test_insider_ownership_is_context_not_scored")


def test_red_flags_stay_strings_for_consumers():
    g = _run({"symbol": "BABA"})
    assert all(isinstance(f, str) for f in g.red_flags), g.red_flags
    assert g.overall_risk_level in ("Low", "Moderate", "Elevated", "Severe"), g.overall_risk_level
    print("ok  test_red_flags_stay_strings_for_consumers")


if __name__ == "__main__":
    test_vie_adr_is_flagged_and_scored()
    test_hong_kong_listing_is_flagged()
    test_lululemon_is_not_a_chinese_adr()
    test_xpeng_uses_its_real_ticker()
    test_executive_pay_scores_on_two_bands()
    test_pay_is_skipped_without_positive_net_income()
    test_insider_ownership_is_context_not_scored()
    test_red_flags_stay_strings_for_consumers()
    print("all governance contract tests passed")
