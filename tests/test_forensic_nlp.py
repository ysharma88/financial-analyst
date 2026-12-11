"""Offline contract tests for forensic_nlp.py (no network, no LLM calls).

EDGAR fetch and the llm_provider seam are mocked; cache writes are mocked so
nothing persists. Checks: LM scoring (including score_lm, which
transcript_nlp imports), the verdict/filing shape app.py reads, the local
constructor names kept as aliases, the no-filing degradation path, the LLM
narrative seam, error results not being cached, and the intelligence adapter.
Run: .venv/bin/python tests/test_forensic_nlp.py
"""
import os
import sys
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import forensic_nlp as fn  # noqa: E402

VERDICTS = {"Clean", "Watch", "Red Flag", "Critical", "Unknown"}


def _filing():
    return fn.EdgarSection(
        form_type="10-K", filed_date="2026-02-10", period="2025-12-31",
        mda_text="Revenue growth was strong and margins improved. Risks may adversely "
                 "affect results; we believe demand could weaken.",
        risk_text="Litigation could result in losses and damages.",
        accession="0000000001-26-000001", word_count=40,
    )


def test_score_lm_counts_and_empty():
    lm = fn.score_lm("growth strong growth record")
    assert lm.total_words == 4
    assert lm.positive_ratio > 0
    empty = fn.score_lm("")
    assert empty.total_words == 0 and empty.positive_ratio == 0.0
    assert empty.deception_phrases_found == []
    print("ok  test_score_lm_counts_and_empty")


def test_score_lm_detects_deception_phrase():
    phrase = fn.DECEPTION_PHRASES[0]
    lm = fn.score_lm(f"Management said {phrase} in the call.")
    assert lm.deception_phrase_count >= 1
    assert phrase in lm.deception_phrases_found
    print("ok  test_score_lm_detects_deception_phrase")


def test_analyze_returns_app_shape_without_llm():
    with mock.patch.object(fn, "fetch_edgar_filing", return_value=_filing()), \
         mock.patch("llm_provider.active_provider", return_value=None):
        res = fn.analyze("AAPL", {"beneish_m": -2.5})
    assert res.error is None
    assert res.verdict.verdict in VERDICTS, res.verdict.verdict
    assert 0.0 <= res.verdict.score <= 100.0
    assert isinstance(res.verdict.flags, list)
    assert res.lm is not None and res.lm.total_words > 0
    assert res.filing.form_type == "10-K"
    assert res.ai_analysis is None
    print("ok  test_analyze_returns_app_shape_without_llm")


def test_no_filing_degrades_to_unknown():
    with mock.patch.object(fn, "fetch_edgar_filing", return_value=None):
        res = fn.analyze("ZZZZ", None)
    assert res.error
    assert res.verdict.verdict == "Unknown"
    print("ok  test_no_filing_degrades_to_unknown")


def test_narrative_goes_through_llm_provider_seam():
    with mock.patch.object(fn, "fetch_edgar_filing", return_value=_filing()), \
         mock.patch("llm_provider.active_provider", return_value="anthropic"), \
         mock.patch("llm_provider.complete", return_value="  NARRATIVE  ") as cmp:
        res = fn.analyze("AAPL", None)
    assert res.ai_analysis == "NARRATIVE"
    assert cmp.called
    print("ok  test_narrative_goes_through_llm_provider_seam")


def test_error_results_are_not_cached():
    with mock.patch("cache.get_ttl", return_value=None), \
         mock.patch("cache.set_ttl") as set_ttl, \
         mock.patch.object(fn, "fetch_edgar_filing", return_value=None):
        res = fn.cached_analyze(ticker="ZZZZ")
    assert res.error
    assert not set_ttl.called, "error result was pinned in the cache"
    print("ok  test_error_results_are_not_cached")


def test_success_is_cached_once():
    with mock.patch("cache.get_ttl", return_value=None), \
         mock.patch("cache.set_ttl") as set_ttl, \
         mock.patch.object(fn, "fetch_edgar_filing", return_value=_filing()), \
         mock.patch("llm_provider.active_provider", return_value=None):
        res = fn.cached_analyze(ticker="AAPL", quality_scores={})
    assert res.error is None
    assert set_ttl.call_count == 1
    print("ok  test_success_is_cached_once")


def test_local_constructor_names_still_work():
    assert fn.ForensicResult is fn.ForensicNLPResult
    assert fn.ForensicResult(error="x").error == "x"
    lm = fn.LMScores(uncertainty_ratio=0.1, litigious_ratio=0.0, negative_ratio=0.0,
                     positive_ratio=0.0, hedging_ratio=0.0)
    assert lm.uncertainty_ratio == 0.1
    f = fn.Filing(form_type="10-Q", period="p", filed_date="d", word_count=3)
    assert f.form_type == "10-Q" and f.word_count == 3
    v = fn.ForensicVerdict(verdict="Watch", score=30.0, summary="s", flags=["f"])
    assert v.confidence == "Low"
    print("ok  test_local_constructor_names_still_work")


def test_intelligence_adapter_reads_result():
    import intelligence_note as inote
    with mock.patch.object(fn, "fetch_edgar_filing", return_value=_filing()), \
         mock.patch("llm_provider.active_provider", return_value=None), \
         mock.patch("cache.get_ttl", return_value=None), \
         mock.patch("cache.set_ttl"):
        out = inote._forensic("AAPL", {})
    assert out["error"] is None
    assert out["verdict"] in VERDICTS
    print("ok  test_intelligence_adapter_reads_result")


def test_edgar_user_agent_uses_configured_contact():
    import forensic_nlp as fn
    with mock.patch.dict(os.environ, {"SEC_CONTACT_EMAIL": "ops@example.org"}):
        ua = fn._edgar_headers()["User-Agent"]
    assert ua == "FinancialAnalystTool/1.0 (ops@example.org)", ua
    assert "contact@example.com" not in ua
    with mock.patch.dict(os.environ, {"SEC_CONTACT_EMAIL": ""}):
        assert fn._edgar_headers()["User-Agent"] == "FinancialAnalystTool/1.0"
    print("ok  test_edgar_user_agent_uses_configured_contact")


if __name__ == "__main__":
    test_edgar_user_agent_uses_configured_contact()
    test_score_lm_counts_and_empty()
    test_score_lm_detects_deception_phrase()
    test_analyze_returns_app_shape_without_llm()
    test_no_filing_degrades_to_unknown()
    test_narrative_goes_through_llm_provider_seam()
    test_error_results_are_not_cached()
    test_success_is_cached_once()
    test_local_constructor_names_still_work()
    test_intelligence_adapter_reads_result()
    print("all forensic-nlp contract tests passed")
