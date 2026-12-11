"""Regression net for scoring-input bugs: units, shared state, dead pillars.

These are the bugs the shape-only contract test can't see — the code runs, the
numbers are wrong. Every test is offline (frozen inputs, no yfinance calls).

Run:  python tests/test_scoring_units.py      (or python -m pytest tests/ -q)
"""
from __future__ import annotations
import ast
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)


# ---- Sector: shared result must not leak between tickers ---------------------

def _rotation():
    from sector_analysis import SectorResult
    return SectorResult(sectors=[
        {"sector": "Technology", "cycle_fit": 1.0},
        {"sector": "Financials", "cycle_fit": 1.0},
        {"sector": "Consumer Discretionary", "cycle_fit": 0.0},
        {"sector": "Communication Services", "cycle_fit": 0.0},
        {"sector": "Health Care", "cycle_fit": 0.0},
    ], cycle_phase="Mid-cycle (tightening)")


def test_sector_enrichment_does_not_mutate_shared_result():
    from sector_analysis import SectorAnalyzer
    base = _rotation()
    a = SectorAnalyzer()
    tech = a.score_stock_sector(base, "Technology")
    assert tech.current_sector == "Technology" and "favored" in tech.cycle_alignment
    assert base.current_sector is None and base.cycle_alignment is None, \
        "score_stock_sector must return a copy, not annotate the shared result"


def test_unmatched_sector_does_not_inherit_previous_ticker():
    from sector_analysis import SectorAnalyzer
    base = _rotation()
    a = SectorAnalyzer()
    a.score_stock_sector(base, "Technology")              # e.g. MSFT runs first
    odd = a.score_stock_sector(base, "Shell Companies")   # no canonical match
    assert odd.current_sector is None and odd.cycle_alignment is None
    empty = a.score_stock_sector(base, "")                # ETFs / missing label
    assert empty.current_sector is None, "empty label used to match the top-ranked sector"


def test_yfinance_sector_labels_map_to_gics():
    from sector_analysis import SectorAnalyzer
    base = _rotation()
    a = SectorAnalyzer()
    cases = {"Consumer Cyclical": ("Consumer Discretionary", "laggard"),
             "Financial Services": ("Financials", "favored"),
             "Healthcare": ("Health Care", "laggard"),
             "Communication Services": ("Communication Services", "laggard")}
    for yf_label, (canonical, fit) in cases.items():
        r = a.score_stock_sector(base, yf_label)
        assert r.current_sector == canonical, f"{yf_label} -> {r.current_sector}"
        assert fit in r.cycle_alignment, f"{yf_label}: {r.cycle_alignment}"


# ---- Fundamental: debt-to-equity is yfinance percent form ------------------------

def _health(de):
    from fundamental_analysis import FundamentalAnalyzer
    return FundamentalAnalyzer().analyze({"debt_to_equity": de}).components["health"]


def test_debt_to_equity_percent_form():
    assert _health(3.5) > 0.9, "D/E 3.5 (=0.035x, near debt-free) must score as low leverage"
    assert abs(_health(125.0)) < 0.05, "D/E 125 (=1.25x) is mid-scale"
    assert _health(250.0) <= -0.99, "D/E 250 (=2.5x) is the bottom of the scale"


# ---- Data fetcher: dividend units and ADR currency mix ---------------------------

def test_dividend_yield_is_a_fraction():
    from data_fetcher import _dividend_yield_fraction as dy
    assert abs(dy({"dividendYield": 0.31, "trailingAnnualDividendYield": 0.0030}) - 0.0031) < 1e-12
    assert dy({"dividendYield": 0.031, "trailingAnnualDividendYield": 0.030}) == 0.031  # old fraction form
    assert abs(dy({"dividendYield": 0.5}) - 0.005) < 1e-12
    assert dy({"trailingAnnualDividendYield": 0.012}) == 0.012
    assert dy({"dividendYield": 0}) == 0.0 and dy({}) is None
    # SK hynix ADR: trailing yield is a KRW rate over a USD price; the USD rate/price decides
    skhy = {"dividendYield": 0.08, "trailingAnnualDividendYield": 25.79802, "dividendRate": 0.11,
            "currentPrice": 164.7}
    assert abs(dy(skhy) - 0.0008) < 1e-12, dy(skhy)
    skhy.pop("dividendRate")
    assert abs(dy(skhy) - 0.0008) < 1e-12, "a >=100% trailing yield is a currency artefact, not a reference"
    assert dy({"trailingAnnualDividendYield": 25.8}) is None


def test_adr_ratios_restated_in_quote_currency():
    from data_fetcher import _normalise_currency
    info = {"currency": "USD", "financialCurrency": "TWD", "totalRevenue": 3.8e12, "ebitda": 2.4e12}
    raw = {"market_cap": 1.2e12, "total_debt": 9e11, "total_cash": 2.7e12, "free_cashflow": 1e12,
           "ps_ratio": 0.32, "ev_ebitda": 0.1, "pb_ratio": 0.2, "book_value": 50.0}
    d = _normalise_currency(dict(raw), info, 0.031)          # USD per TWD
    assert abs(d["ps_ratio"] - 1.2e12 / (3.8e12 * 0.031)) < 1e-9, d["ps_ratio"]
    ev = 1.2e12 + (9e11 - 2.7e12) * 0.031
    assert abs(d["ev_ebitda"] - ev / (2.4e12 * 0.031)) < 1e-9 and abs(d["free_cashflow"] - 3.1e10) < 1
    assert d["pb_ratio"] is None and d["book_value"] is None and d["fx_to_quote"] == 0.031
    blank = _normalise_currency(dict(raw), info, None)       # no FX rate -> honest N/A
    assert blank["ps_ratio"] is None and blank["total_debt"] is None
    same = _normalise_currency(dict(raw), {"currency": "USD", "financialCurrency": "USD"}, None)
    assert same["ps_ratio"] == 0.32 and same["fx_to_quote"] == 1.0
    pence = _normalise_currency(dict(raw), {"currency": "GBp", "financialCurrency": "GBP"}, None)
    assert pence["ps_ratio"] == 0.32, "LSE pence quotes are a sub-unit, not a mismatch"


# ---- Governance: the pillar must be able to fire -------------------------------

def test_governance_reads_fetcher_snake_case_scores():
    from governance_redflags import GovernanceAnalyzer
    g = GovernanceAnalyzer().analyze(governance_scores={
        "audit_risk": 9, "board_risk": 2, "compensation_risk": 10,
        "shareholder_rights_risk": 5, "overall_risk": 8})
    assert any("audit" in f for f in g.red_flags), g.red_flags
    assert any("compensation" in f for f in g.red_flags), g.red_flags
    assert g.risk_score == 24  # overall 8/10 is context under option (b), not +12
    assert [c.split()[0] for c in g.context] == ["board", "shareholder-rights", "overall"], g.context


def test_governance_option_b_does_not_score_structural_deciles():
    # dual-class / founder-controlled profile: worst board, rights and overall deciles,
    # clean audit and pay -> no red flags, so the governance pillar doesn't fire
    from governance_redflags import GovernanceAnalyzer
    g = GovernanceAnalyzer().analyze(governance_scores={
        "boardRisk": 10, "shareHolderRightsRisk": 10, "overallRisk": 10,
        "auditRisk": 2, "compensationRisk": 5})
    assert g.red_flags == [] and g.risk_score == 0, g
    assert g.positives == ["low audit risk (2/10)"], g.positives
    assert len(g.context) == 3 and all("not scored" in c for c in g.context), g.context


def test_governance_handles_yfinance_dataframes():
    import pandas as pd
    from governance_redflags import GovernanceAnalyzer
    eh = pd.DataFrame({"epsActual": [1.0, 0.5, 0.4, 0.3, 0.2],
                       "epsEstimate": [0.9, 0.6, 0.5, 0.4, 0.1]},
                      index=pd.to_datetime(["2025-06-30", "2025-09-30", "2025-12-31",
                                            "2026-03-31", "2026-06-30"]))
    ip = pd.DataFrame({"Insider Purchases Last 6m": ["Purchases", "Sales",
                                                     "Net Shares Purchased (Sold)"],
                       "Shares": [1000, 51000, -50000], "Trans": [1, 9, 10]})
    g = GovernanceAnalyzer().analyze(earnings_history=eh, insider_purchases=ip)
    # last 4 quarters (newest first): beat, miss, miss, miss -> 3 misses
    assert any("missed EPS 3 of last 4" in f for f in g.red_flags), g.red_flags
    assert "net insider selling" in g.red_flags, g.red_flags


# ---- MCP server: call sites must match the real signatures ------------------------

def _mcp_tree():
    with open(os.path.join(HERE, "mcp_server.py")) as fh:
        return ast.parse(fh.read())


def test_mcp_riskmanager_calls_use_real_parameters():
    import inspect
    from risk_management import RiskManager
    allowed = set(inspect.signature(RiskManager.analyze).parameters) - {"self"}
    bad = []
    for node in ast.walk(_mcp_tree()):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "analyze" and isinstance(node.func.value, ast.Call)
                and getattr(node.func.value.func, "id", None) == "RiskManager"):
            bad += [f"line {node.lineno}: {k.arg}" for k in node.keywords if k.arg not in allowed]
    assert not bad, "RiskManager().analyze given unknown kwargs: " + ", ".join(bad)


def test_mcp_does_not_read_nonexistent_macro_attribute():
    from macro_analysis import MacroResult
    import dataclasses
    fields = {f.name for f in dataclasses.fields(MacroResult)} if dataclasses.is_dataclass(MacroResult) \
        else set(vars(MacroResult))
    assert "rates_rising" not in fields, "MacroResult gained rates_rising — revisit _rates_rising()"
    hits = []
    for node in ast.walk(_mcp_tree()):
        if isinstance(node, ast.Attribute) and node.attr == "rates_rising":
            hits.append(node.lineno)
        if (isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("getattr", "hasattr")
                and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "rates_rising"):
            hits.append(node.lineno)
    assert not hits, f"mcp_server reads MacroResult.rates_rising at lines {hits}"


def test_mcp_scores_stock_sector_after_every_rotation_call():
    # A bare rotation result has current_sector=None, so reasoning_engine's
    # sector pillar silently scores 0 unless the stock is placed in it.
    rotations, placements = [], []
    for node in ast.walk(_mcp_tree()):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "analyze" and any(k.arg == "cycle_phase" for k in node.keywords):
                rotations.append(node.lineno)
            elif node.func.attr == "score_stock_sector":
                placements.append(node.lineno)
    assert rotations and len(placements) >= len(rotations), \
        f"sector rotation at {sorted(rotations)} but score_stock_sector only at {sorted(placements)}"


if __name__ == "__main__":
    test_sector_enrichment_does_not_mutate_shared_result()
    test_unmatched_sector_does_not_inherit_previous_ticker()
    test_yfinance_sector_labels_map_to_gics()
    test_debt_to_equity_percent_form()
    test_dividend_yield_is_a_fraction()
    test_adr_ratios_restated_in_quote_currency()
    test_governance_reads_fetcher_snake_case_scores()
    test_governance_option_b_does_not_score_structural_deciles()
    test_governance_handles_yfinance_dataframes()
    test_mcp_riskmanager_calls_use_real_parameters()
    test_mcp_does_not_read_nonexistent_macro_attribute()
    test_mcp_scores_stock_sector_after_every_rotation_call()
    print("all scoring-unit tests passed")
