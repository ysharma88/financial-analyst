"""End-to-end engine test across the portfolio.

Mirrors app.py's run_single_analysis pipeline (not a reimplementation — same
call signatures) for each ticker with LIVE yfinance data. Honest degradation:
any ticker/leg that can't fetch clean data is marked N/A with the reason and
the run continues. Prints a per-ticker verdict table + a pass/fail summary.

Run:  .venv/bin/python e2e_portfolio_test.py
"""
from __future__ import annotations
import sys, time, traceback
sys.path.insert(0, ".")

PORTFOLIO = "TSM NVDA AAPL MSFT GOOGL SKHY AMD INTC BABA NKE TSLA AMZN META IBKR TEAM NFLX UBER ONON".split()

from data_fetcher import StockDataFetcher
from fundamental_analysis import FundamentalAnalyzer
from technical_analysis import TechnicalAnalyzer
from recommendation_engine import HolisticRecommendation
from risk_management import RiskManager
from governance_redflags import GovernanceAnalyzer
from options_analysis import OptionsAnalyzer
from macro_analysis import MacroAnalyzer
from sector_analysis import SectorAnalyzer
from reasoning_engine import ReasoningEngine


def _safe(fn, default=None, label=""):
    try:
        return fn(), None
    except Exception as e:
        return default, f"{label}: {type(e).__name__}: {e}"


# ---- shared macro + sector (computed once, like app.py cache_resource) ----
print("=" * 78)
print("SHARED CONTEXT (macro + sector rotation)")
print("=" * 78)
macro_result, err = _safe(lambda: MacroAnalyzer().analyze(), None, "macro")
if err:
    print("  macro:", err)
else:
    yc = macro_result.yield_curve or {}
    print(f"  macro OK — cycle: {macro_result.cycle.phase} | "
          f"10Y-3M: {yc.get('spread_10y_3m')} ({yc.get('status')}) | "
          f"10y_change_3m: {yc.get('10y_change_3m')} | VIX: {macro_result.vix}")
rates_rising = ((macro_result.yield_curve or {}).get("10y_change_3m") or 0) > 0 if macro_result else False
sector_base, serr = _safe(
    lambda: SectorAnalyzer().analyze(cycle_phase=macro_result.cycle.phase, rates_rising=rates_rising),
    None, "sector")
if serr:
    print("  sector:", serr)
else:
    print(f"  sector OK — rates_rising={rates_rising}, "
          f"{len(sector_base.sectors) if sector_base and sector_base.sectors else 0} sectors ranked")
print()


def analyze_ticker(ticker):
    """Return (row_dict, errors[]) mirroring app.py's pipeline."""
    errs = []
    r = {"ticker": ticker}

    fetcher = StockDataFetcher(ticker)
    fund_data, e = _safe(lambda: fetcher.get_fundamental_data(), {}, "fund_data"); errs += [e] if e else []
    history, e = _safe(lambda: fetcher.get_history(period="1y"), None, "history"); errs += [e] if e else []
    price, e = _safe(lambda: fetcher.get_current_price(), None, "price"); errs += [e] if e else []

    # hard gate: no history == no analysis (honest N/A)
    if history is None or len(history) == 0:
        r["status"] = "N/A"
        r["reason"] = "no price history (delisted / feed blocked)"
        return r, errs

    sector = fetcher.get_sector() or ""
    fund_result, e = _safe(lambda: FundamentalAnalyzer().analyze(fund_data, sector), None, "fundamental"); errs += [e] if e else []
    tech_result, e = _safe(lambda: TechnicalAnalyzer().analyze(history), None, "technical"); errs += [e] if e else []

    rec, e = _safe(lambda: HolisticRecommendation(
        fundamental=fund_result, technical=tech_result,
        fundamental_weight=0.55, technical_weight=0.45), None, "recommendation")
    errs += [e] if e else []

    risk_profile, e = _safe(lambda: RiskManager().analyze(
        df=history, entry_price=price or 0, account_size=100_000,
        risk_pct=1.0, target_prices=None), None, "risk"); errs += [e] if e else []

    governance, e = _safe(lambda: GovernanceAnalyzer().analyze(
        info=fetcher.info,
        company_officers=fetcher.get_company_officers(),
        earnings_history=fetcher.get_earnings_history(),
        governance_scores=fetcher.get_governance_scores(),
        insider_purchases=fetcher.get_insider_purchases()), None, "governance")
    errs += [e] if e else []

    options_result, e = _safe(lambda: OptionsAnalyzer().analyze(ticker, history), None, "options"); errs += [e] if e else []

    company_info = {
        "name": fetcher.get_company_name(), "sector": sector,
        "price": price, "ticker": ticker,
    }

    # sector enrichment for THIS stock (score_stock_sector), like _enrich_sector_for_stock
    sect_for_stock = sector_base
    if sector_base and getattr(sector_base, "sectors", None):
        sect_for_stock, e = _safe(
            lambda: SectorAnalyzer().score_stock_sector(sector_base, sector),
            sector_base, "sector_enrich")
        errs += [e] if e else []

    # 7-pillar synthesis
    verdict, e = _safe(lambda: ReasoningEngine().synthesize(
        company_info=company_info, fund_data=fund_data,
        fund_result=fund_result, tech_result=tech_result,
        recommendation=rec, governance=governance,
        macro_result=macro_result, sector_result=sect_for_stock,
        news_result=None, risk_profile=risk_profile,
        sr_levels=getattr(tech_result, "support_resistance", [])), None, "synthesize")
    errs += [e] if e else []

    if verdict is None:
        r["status"] = "ERROR"; r["reason"] = "synthesize failed"
        return r, errs

    r["status"] = "OK"
    r["price"] = price
    r["action"] = getattr(verdict, "action", "?")
    r["score"] = getattr(verdict, "composite_score", None)
    r["confidence"] = getattr(verdict, "confidence", "?")
    # options honesty check — avg_iv is a decimal fraction; show as %
    iv = getattr(options_result, "avg_iv", None) if options_result else None
    r["opt_iv"] = (iv * 100) if isinstance(iv, (int, float)) else None
    r["opt_err"] = getattr(options_result, "error", None) if options_result else "no result"
    # pillar firing count — reasoning_chain holds the ReasoningStep list
    chain = getattr(verdict, "reasoning_chain", []) or []
    r["pillars"] = len(chain)
    r["pillar_names"] = ",".join(sorted({getattr(s, "pillar", "?") for s in chain}))
    return r, errs


# ---- run all 18 ----
rows, all_errs = [], {}
t0 = time.time()
for i, tk in enumerate(PORTFOLIO, 1):
    print(f"[{i:2d}/18] {tk:6s} ...", end="", flush=True)
    try:
        row, errs = analyze_ticker(tk)
    except Exception as e:
        row = {"ticker": tk, "status": "CRASH", "reason": f"{type(e).__name__}: {e}"}
        errs = [traceback.format_exc()]
    rows.append(row)
    if errs: all_errs[tk] = errs
    st = row.get("status")
    extra = f"{row.get('action','')} {row.get('score','')}" if st == "OK" else row.get("reason", "")
    print(f" {st:5s}  {extra}")

dt = time.time() - t0
print()
print("=" * 78)
print("PORTFOLIO E2E RESULT")
print("=" * 78)
print(f"{'Ticker':7s} {'Status':6s} {'Action':12s} {'Score':>8s} {'Conf':8s} {'Pillars':7s} {'OptIV':>7s}")
print("-" * 78)
ok = na = err = 0
for r in rows:
    s = r.get("status")
    ok += s == "OK"; na += s == "N/A"; err += s in ("ERROR", "CRASH")
    sc = r.get("score")
    scs = f"{sc:+.3f}" if isinstance(sc, (int, float)) else str(sc or "")
    iv = r.get("opt_iv")
    ivs = f"{iv:.1f}" if isinstance(iv, (int, float)) else (r.get("opt_err") or "")[:7]
    print(f"{r['ticker']:7s} {s:6s} {str(r.get('action',''))[:12]:12s} {scs:>8s} "
          f"{str(r.get('confidence',''))[:8]:8s} {str(r.get('pillars','')):7s} {ivs:>7s}")

print("-" * 78)
print(f"OK: {ok}   N/A (honest): {na}   ERROR: {err}   |   {dt:.0f}s")
print()
print("Pillars fired per ticker (should be 5-7):")
for r in rows:
    if r.get("status") == "OK":
        print(f"  {r['ticker']:6s} {r.get('pillars')}: {r.get('pillar_names','')}")
print()
if all_errs:
    print("=== Per-leg warnings (degraded legs, run continued) ===")
    for tk, es in all_errs.items():
        for e in es:
            print(f"  {tk}: {e[:160]}")
