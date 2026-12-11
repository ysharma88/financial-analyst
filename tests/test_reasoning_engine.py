"""Offline contract tests for reasoning_engine.py (no network, no LLM).

Covers the regression where the MCP tool passed options_result/inst_risk to
synthesize() and got a TypeError, the no-data Risk pillar (no diluting
Neutral step), the risk pillar's 3-year Sharpe and options/credit inputs,
the GEX nudge, and the action plan's use of the book stop.
Run: .venv/bin/python tests/test_reasoning_engine.py
"""
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import reasoning_engine as re_  # noqa: E402

ENGINE = re_.ReasoningEngine()


def _fund(score=0.0):
    return NS(overall_score=score, rating="Test", detail={})


def _tech(score=0.0):
    return NS(overall_score=score, trend="Test", detail="", support_resistance=[])


def _risk(**over):
    base = dict(max_drawdown=-0.12, sharpe_3yr=None, sharpe_approx=None, ann_volatility=None,
                suggested_stop=None, stop_basis="2xATR", stop_losses=[], position_sizes=[],
                detail="")
    base.update(over)
    return NS(**base)


def _step(verdict, pillar):
    return next((s for s in verdict.reasoning_chain if s.pillar == pillar), None)


def test_synthesize_accepts_mcp_options_and_inst_risk():
    # mcp_server's synthesize_investment_thesis passes these two; they used to raise TypeError.
    v = ENGINE.synthesize(company_info={"ticker": "", "price": 100.0},
                          fund_result=_fund(0.5), tech_result=_tech(0.5),
                          risk_profile=_risk(),
                          options_result=NS(error=None, iv_rank=50.0),
                          inst_risk=NS(gex=None, credit=None))
    assert v.action in {"STRONG BUY", "BUY", "HOLD", "SELL", "STRONG SELL"}, v.action
    print("ok  test_synthesize_accepts_mcp_options_and_inst_risk")


def test_no_risk_data_skips_the_risk_pillar():
    v = ENGINE.synthesize(company_info={"ticker": ""}, fund_result=_fund(0.5), tech_result=_tech(0.5))
    assert _step(v, "Risk") is None, [s.pillar for s in v.reasoning_chain]
    print("ok  test_no_risk_data_skips_the_risk_pillar")


def test_three_year_sharpe_is_primary_with_one_year_drag():
    v = ENGINE.synthesize(company_info={"ticker": ""}, fund_result=_fund(0.5), tech_result=_tech(0.5),
                          risk_profile=_risk(sharpe_3yr=1.4, sharpe_approx=-0.3))
    detail = _step(v, "Risk").detail
    assert "3yr Sharpe of 1.40" in detail, detail
    assert "1yr Sharpe negative" in detail, detail
    print("ok  test_three_year_sharpe_is_primary_with_one_year_drag")


def test_options_and_credit_lower_the_risk_score():
    quiet = ENGINE._risk_read(_risk(), {})[0]
    stressed = ENGINE._risk_read(
        _risk(), {},
        options_result=NS(error=None, iv_rank=85.0, put_call_oi_ratio=1.8),
        inst_risk=NS(gex=None, credit=NS(error=None, cds_proxy_bps=520.0,
                                         credit_rating_proxy="B", interest_coverage=1.5)),
    )[0]
    assert stressed < quiet - 0.4, (quiet, stressed)
    print("ok  test_options_and_credit_lower_the_risk_score")


def test_risk_detail_keeps_acronym_case():
    v = ENGINE.synthesize(company_info={"ticker": ""}, fund_result=_fund(0.5), tech_result=_tech(0.5),
                          risk_profile=_risk(),
                          options_result=NS(error=None, iv_rank=85.0))
    assert "IV term rank" in _step(v, "Risk").detail, _step(v, "Risk").detail
    print("ok  test_risk_detail_keeps_acronym_case")


def test_negative_gex_lowers_technical_with_a_clear_note():
    tech = NS(overall_score=0.5, trend="Test", detail="Above MAs", support_resistance=[])
    base = ENGINE.synthesize(company_info={"ticker": ""}, fund_result=_fund(), tech_result=tech)
    gex = ENGINE.synthesize(company_info={"ticker": ""}, fund_result=_fund(), tech_result=tech,
                            inst_risk=NS(gex=NS(above_flip=False, gamma_flip=95.0), credit=None))
    t0, t1 = _step(base, "Technical"), _step(gex, "Technical")
    assert abs((t0.score - t1.score) - 0.08) < 1e-9, (t0.score, t1.score)
    assert t1.detail.startswith("Above MAs. Dealers in negative GEX regime"), t1.detail
    print("ok  test_negative_gex_lowers_technical_with_a_clear_note")


def test_book_stop_is_used_in_the_action_plan():
    fund = _fund(0.9)
    tech = _tech(0.8)
    rp = _risk(suggested_stop=95.0, stop_basis="2xATR")
    v = ENGINE.synthesize(company_info={"ticker": "", "price": 100.0}, fund_result=fund,
                          tech_result=tech, risk_profile=rp)
    assert v.action in ("STRONG BUY", "BUY"), v.action
    assert "**Stop-loss**: Place at $95.00 (5.0% below entry, 2xATR)" in v.action_plan, v.action_plan
    print("ok  test_book_stop_is_used_in_the_action_plan")


def test_action_plan_handles_missing_price():
    v = ENGINE.synthesize(company_info={"ticker": ""}, fund_result=_fund(0.9), tech_result=_tech(0.8),
                          risk_profile=_risk(suggested_stop=95.0), sr_levels=[])
    assert isinstance(v.action_plan, str) and v.action_plan
    print("ok  test_action_plan_handles_missing_price")


def test_empty_news_still_drops_sentiment_pillar():
    news = NS(articles=[], bullish_count=0, bearish_count=0, neutral_count=0,
              overall_sentiment=0.0, sentiment_label="Neutral", regulatory_count=0)
    v = ENGINE.synthesize(company_info={"ticker": ""}, fund_result=_fund(0.5), tech_result=_tech(0.5),
                          news_result=news)
    assert _step(v, "Sentiment") is None
    print("ok  test_empty_news_still_drops_sentiment_pillar")


if __name__ == "__main__":
    test_synthesize_accepts_mcp_options_and_inst_risk()
    test_no_risk_data_skips_the_risk_pillar()
    test_three_year_sharpe_is_primary_with_one_year_drag()
    test_options_and_credit_lower_the_risk_score()
    test_risk_detail_keeps_acronym_case()
    test_negative_gex_lowers_technical_with_a_clear_note()
    test_book_stop_is_used_in_the_action_plan()
    test_action_plan_handles_missing_price()
    test_empty_news_still_drops_sentiment_pillar()
    print("all reasoning-engine contract tests passed")
