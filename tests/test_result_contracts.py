"""Contract regression net for the interface-mismatch bug class.

The recurring failure in this codebase: an analyzer module's result *shape*
drifts away from what app.py / mcp_server.py dereference via DIRECT dotted
access, and it crashes at runtime with AttributeError (getattr-guarded sites
degrade silently instead, hiding the drift until a direct-access site hits it).

This test freezes the contract. For each result type it asserts that every
attribute the UI reads via direct (unguarded) access exists on a default
instance, and that non-dataclass results still serialize cleanly for the MCP
server (which JSON-encodes via dataclasses.asdict / __dict__).

Run:  cd "<the dir holding the analyzer modules>" && python -m pytest tests/ -q
      (or plain: python tests/test_result_contracts.py)

If you add/remove an attribute the UI reads directly, update the CONTRACTS map
below in the same commit — that's the point: the contract is explicit.
"""
from __future__ import annotations
import dataclasses
import json
import os
import sys

# The analyzer modules live in this file's parent dir and import each other flat
# (`from technical_analysis import ...`), so put that dir on sys.path whether we're
# run via pytest or directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# result_class_import -> attributes app.py/mcp_server.py read via DIRECT access.
# (getattr(obj, "x", default) sites are intentionally NOT listed — they can't crash.)
def _contracts():
    from technical_analysis import SRLevel, TechnicalResult
    from institutional_risk import GexRead, InstRiskResult
    from options_analysis import OptionsResult
    from quality_scores import QualityResult
    from dcf_model import DCFResult
    from credit_conditions import CreditConditionsResult
    from stock_screener import ScreenRow
    from news_sentiment import NewsSentimentResult, NewsItem

    return {
        # S/R table (app.py ~3131) + chart (app.py ~894) read these directly.
        SRLevel: ["price", "kind", "strength", "method"],
        # institutional panel (app.py ~3593) reads gex.* directly after a None-check.
        GexRead: ["above_flip", "total_gex", "gamma_flip", "regime_label"],
        InstRiskResult: ["gex", "smart_money", "credit", "overall_signal"],
        # options panel — OI fields must exist (may be None) so "N/A vs 0" is honest.
        OptionsResult: ["avg_iv", "iv_rank", "max_pain_price", "signal",
                        "total_call_oi", "total_put_oi", "error"],
        # forensic cross-check reads beneish_m; note field must exist for disclosure.
        QualityResult: ["beneish_m", "beneish_flag", "beneish_note", "altman_z"],
        DCFResult: ["intrinsic_value", "valuation_label", "wacc",
                    "assumptions_note", "error"],
        CreditConditionsResult: ["credit_score", "financial_conditions_signal", "summary"],
        # entry_scan.scan_new_names reads ScreenRow.price directly.
        ScreenRow: ["ticker", "name", "composite_score", "price",
                    "pe_trailing", "roe", "analyst_rating"],
        # stop_monitor.monitor_news reads NewsSentimentResult.overall_sentiment & articles.
        NewsSentimentResult: ["overall_sentiment", "articles", "bearish_count", "bullish_count"],
        NewsItem: ["title", "sentiment_score", "sentiment_label"],
    }


def _instantiate(cls):
    """Build an instance supplying any required positional args as 0.0 — we only
    care that the attributes exist, not their values."""
    try:
        return cls()
    except TypeError:
        import inspect
        sig = inspect.signature(cls)
        kwargs = {
            name: 0.0
            for name, p in sig.parameters.items()
            if p.default is inspect.Parameter.empty
            and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        }
        return cls(**kwargs)


def test_result_shapes_have_ui_attributes():
    missing = []
    for cls, attrs in _contracts().items():
        inst = _instantiate(cls)
        for a in attrs:
            if not hasattr(inst, a):
                missing.append(f"{cls.__name__}.{a}")
    assert not missing, "UI reads attributes the result doesn't define: " + ", ".join(missing)


def test_holistic_recommendation_serializes_without_asdict():
    """C-1 guard: HolisticRecommendation is NOT a dataclass, so dataclasses.asdict()
    raises. It must expose to_dict() and that must be JSON-serializable — this is
    exactly what mcp_server.py:analyze_stock relies on."""
    from recommendation_engine import HolisticRecommendation

    class _Leg:
        overall_score = 0.2

    rec = HolisticRecommendation(_Leg(), _Leg())
    assert not dataclasses.is_dataclass(rec), \
        "if this becomes a dataclass, switch mcp_server back to asdict() and update this test"
    d = rec.to_dict()
    json.dumps(d)  # must not raise
    for k in ("overall_score", "recommendation", "confidence", "score_color"):
        assert k in d, f"to_dict() dropped {k}"


def test_all_asdict_targets_are_dataclasses():
    """Every result the MCP server passes to dataclasses.asdict() must actually be
    a dataclass. HolisticRecommendation is the deliberate exception (uses to_dict)."""
    for cls in _contracts():
        assert dataclasses.is_dataclass(cls), f"{cls.__name__} must be a @dataclass"


def test_intelligence_note_layers_and_contradiction():
    """INT-01 guard: all 5 previously broken intelligence_note layers resolve
    without AttributeError/ModuleNotFoundError and feed contradiction.detect()."""
    from unittest.mock import patch
    import numpy as np
    import pandas as pd
    import intelligence_note as inote
    import contradiction
    from forensic_nlp import ForensicResult, ForensicVerdict, Filing, LMScores

    # 1. _technical
    dates = pd.date_range("2025-01-01", periods=220, freq="B")
    close = pd.Series(np.linspace(100.0, 150.0, len(dates)) + np.sin(np.arange(len(dates))) * 2.0, index=dates)
    hist = pd.DataFrame({"Close": close, "High": close * 1.01, "Low": close * 0.99, "Volume": 1_000_000})
    tech = inote._technical(hist)
    assert tech["signal"] == "BUY"
    assert isinstance(tech["indicators"]["RSI"], float)
    assert isinstance(tech["indicators"]["MACD"], float)
    assert isinstance(tech["indicators"]["SMA_50"], float)
    assert isinstance(tech["indicators"]["SMA_200"], float)

    # 2. _governance
    insider_df = pd.DataFrame({
        "Insider Purchases Last 6m": ["Purchases", "Sales", "Net Shares Purchased (Sold)"],
        "Shares": [0, 50_000, -50_000],
        "Trans": [0, 4, 4],
    })
    eh_df = pd.DataFrame(
        {"epsActual": [1.0, 0.9, 0.8, 0.7], "epsEstimate": [1.1, 1.0, 0.9, 0.8]},
        index=pd.date_range("2025-03-31", periods=4, freq="QE"),
    )
    gov = inote._governance(
        info={"heldPercentInsiders": 0.045, "shortPercentOfFloat": 0.032, "debtToEquity": 350},
        officers=[],
        earnings_history=eh_df,
        gov_scores={"auditRisk": 9, "compensationRisk": 8},
        insider_purchases=insider_df,
    )
    assert gov["risk_level"] == "Severe"
    assert gov["insider_ownership_pct"] == 4.5
    assert gov["shares_short_pct"] == 3.2
    assert gov["red_flags"] and isinstance(gov["red_flags"][0], dict)

    # 3. _earnings_quality (including DataFrame earnings_history)
    inc = pd.DataFrame({"2025": [100.0]}, index=["Net Income"])
    cf = pd.DataFrame({"2025": [130.0, 10.0]}, index=["Operating Cash Flow", "Stock Based Compensation"])
    bs = pd.DataFrame({"2025": [1000.0]}, index=["Total Assets"])
    eq = inote._earnings_quality(
        info={"freeCashflow": 110.0}, inc=inc, bs=bs, cf=cf, earnings_history=eh_df,
    )
    assert eq["signal"] in ("Bullish", "Neutral", "Bearish")
    assert eq["avg_surprise_pct"] is not None
    assert eq["summary"]

    # 4. _forensic
    fake_forensic = ForensicResult(
        verdict=ForensicVerdict(
            verdict="Red Flag", score=55.0, summary="Elevated uncertainty",
            flags=["Elevated uncertainty language (4.20%)"],
            lm_scores=LMScores(uncertainty_ratio=0.042, litigious_ratio=0.02,
                               negative_ratio=0.03, positive_ratio=0.01, hedging_ratio=0.04),
        ),
        filing=Filing(form_type="10-K", period="2025-12-31", filed_date="2026-02-15", word_count=12000),
    )
    with patch("forensic_nlp.cached_analyze", return_value=fake_forensic):
        fn = inote._forensic("TEST", quality={})
    assert fn["verdict"] == "Red Flag"
    assert fn["score"] == 55.0
    assert fn["lm"]["sentiment_net"] == -0.02

    # 5. _ownership (fallback without ownership_flow module)
    inst_df = pd.DataFrame({"Holder": ["Vanguard", "BlackRock", "State Street"]})
    own = inote._ownership(
        "TEST",
        info={"heldPercentInstitutions": 0.72},
        insider_purchases=insider_df,
        institutional_holders=inst_df,
        price=150.0,
    )
    assert own["insider_signal"] == "Net Selling"
    assert own["open_market_buys"] == 0 and own["open_market_sells"] == 4
    assert own["insider_net_usd"] == -7_500_000.0
    assert own["institutional_ownership_pct"] == 72.0
    assert own["top_holders"] == ["Vanguard", "BlackRock", "State Street"]

    # 6. Downstream contradiction + template note work together
    layers = {"technical": tech, "governance": gov, "earnings_quality": eq,
              "forensic_nlp": fn, "ownership": own}
    c = contradiction.detect(layers, price=150.0)
    tension_names = {t["tension"] for t in c["contradictions"]}
    assert "Tape vs Governance" in tension_names, f"expected Tape vs Governance, got {tension_names}"
    assert "Tape vs Insiders" in tension_names, f"expected Tape vs Insiders, got {tension_names}"
    rendered = inote._template_note({
        "ticker": "TEST", "company": "Test Co", "sector": "Technology",
        "industry": "Semiconductors", "price": 150.0, "layers": layers, "contradiction": c,
    })
    assert "SIGNAL ALIGNMENT" in rendered["note"]
    assert "(None)" not in rendered["note"]


def test_stop_monitor_applescript_safe_and_phases_alive():
    """SEC-01 & INT-02 guard: osascript passes untrusted text via argv (never
    interpolated into -e), monitor_news reads overall_sentiment/articles, and
    monitor_commodity_macro reacts to commodities_signals schema."""
    from unittest.mock import patch, MagicMock
    import stop_monitor as sm
    from news_sentiment import NewsSentimentResult, NewsItem

    # 1. AppleScript injection guard
    evil = 'Bad headline " & do shell script "touch /tmp/pwned" & "'
    alert = sm.Alert(
        ticker="AAPL", level=sm.AlertLevel.HIGH, category="news_signal",
        title=evil, detail=evil, action="REVIEW",
    )
    with patch.object(sm, "_terminal_notifier_bin", return_value=None), \
         patch.object(sm.subprocess, "run") as mock_run:
        sm.send_macos_notification(alert)
    assert mock_run.called
    cmd = mock_run.call_args[0][0]
    assert cmd[0] == "osascript" and cmd[1] == "-e"
    assert "do shell script" not in cmd[2], "untrusted text was interpolated into AppleScript!"
    assert "on run argv" in cmd[2]
    assert cmd[3] == "--"
    assert evil in cmd[4]

    # 2. monitor_news reads overall_sentiment + articles
    fake_news = NewsSentimentResult(
        ticker="NVDA", company_name="NVIDIA",
        overall_sentiment=-0.45, sentiment_label="Bearish",
        bearish_count=5, bullish_count=1,
        articles=[
            NewsItem(title="Export curbs hit guidance", summary="", publisher="Wire",
                     published_at="", url="", sentiment_score=-0.7,
                     sentiment_label="Bearish", is_regulatory=True),
        ],
    )
    with patch.object(sm.NewsSentimentAnalyzer, "analyze", return_value=fake_news):
        news_alerts = sm.monitor_news([{"ticker": "NVDA"}])
    assert len(news_alerts) == 1
    assert news_alerts[0].level == sm.AlertLevel.HIGH
    assert "Export curbs hit guidance" in news_alerts[0].detail

    # 3. monitor_commodity_macro reacts to real commodities_signals schema
    oil_shock = {
        "commodities": {
            "crude_oil_wti": {"price": 92.0, "change_1m_pct": 11.4, "change_3m_pct": 18.0, "trend": "uptrend"},
            "copper": {"price": 4.2, "change_1m_pct": 1.0, "change_3m_pct": 2.0, "trend": "uptrend"},
            "gold": {"price": 2700.0, "change_1m_pct": 2.0, "change_3m_pct": 5.0, "trend": "uptrend"},
        },
        "macro_notes": ["Crude +8%/mo — upside inflation pressure, hawkish for the Fed."],
    }
    macro_alerts = sm.monitor_commodity_macro(oil_shock)
    assert len(macro_alerts) == 1
    assert macro_alerts[0].category == "macro_regime"
    assert macro_alerts[0].level == sm.AlertLevel.HIGH

    calm = {
        "commodities": {
            "crude_oil_wti": {"price": 70.0, "change_1m_pct": 1.2, "change_3m_pct": -2.0, "trend": "downtrend"},
            "copper": {"price": 4.2, "change_1m_pct": 1.0, "change_3m_pct": 2.0, "trend": "uptrend"},
            "gold": {"price": 2600.0, "change_1m_pct": 0.5, "change_3m_pct": 1.0, "trend": "downtrend"},
        },
        "macro_notes": [],
    }
    assert sm.monitor_commodity_macro(calm) == []


def test_entry_scan_new_names_returns_candidates():
    """INT-03 guard: scan_new_names() does not silently swallow AttributeError on ScreenRow.price."""
    from unittest.mock import patch
    import entry_scan
    from stock_screener import ScreenResult, ScreenRow, StockScreener

    fake_res = ScreenResult(
        sector="Technology",
        titans=[
            ScreenRow(ticker="NVDA", name="NVIDIA", composite_score=88.5, price=140.25,
                      pe_trailing=45.0, roe=0.9, analyst_rating="buy"),
            ScreenRow(ticker="AVGO", name="Broadcom", composite_score=82.0, price=185.50,
                      pe_trailing=35.0, roe=0.4, analyst_rating="buy"),
        ],
    )
    with patch.object(StockScreener, "screen_sector", return_value=fake_res):
        out = entry_scan.scan_new_names(book=["NVDA"], sectors=["Technology"])
    assert len(out["candidates"]) == 1
    assert out["candidates"][0]["ticker"] == "AVGO"
    assert out["candidates"][0]["price"] == 185.50


if __name__ == "__main__":
    test_result_shapes_have_ui_attributes()
    test_holistic_recommendation_serializes_without_asdict()
    test_all_asdict_targets_are_dataclasses()
    test_intelligence_note_layers_and_contradiction()
    test_stop_monitor_applescript_safe_and_phases_alive()
    test_entry_scan_new_names_returns_candidates()
    print("all result-contract tests passed")
