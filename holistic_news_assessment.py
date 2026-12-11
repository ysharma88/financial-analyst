"""Full 7-pillar holistic assessment across the portfolio, WITH live news.

Mirrors app.py's run_single_analysis pipeline (same call signatures as
e2e_portfolio_test.py) but adds the live LLM-scored Sentiment pillar via
NewsSentimentAnalyzer -> llm_provider seam. Honest degradation throughout:
- any leg that can't fetch clean data is marked N/A and the run continues
- news is scored by the LLM gateway when live; falls back to keyword engine
  (reported per-ticker so "all angles" is auditable, not assumed)
- the HIGH-1 guard means empty-news tickers correctly DROP the Sentiment
  pillar rather than scoring a fabricated Neutral.

Run:  .venv/bin/python holistic_news_assessment.py
"""
from __future__ import annotations
import os, sys, time, traceback
sys.path.insert(0, ".")

# Load .env explicitly (llm_provider only reads os.getenv; it does not call
# load_dotenv itself — that is the app's job). Explicit path avoids the
# find_dotenv() stdin-frame AssertionError in a bare harness.
from dotenv import load_dotenv
load_dotenv(os.path.join(os.getcwd(), ".env"))

PORTFOLIO = "TSM NVDA AAPL MSFT GOOGL SKHY AMD INTC BABA NKE TSLA AMZN META IBKR TEAM NFLX UBER ONON".split()

from data_fetcher import StockDataFetcher
from fundamental_analysis import FundamentalAnalyzer
from technical_analysis import TechnicalAnalyzer
from recommendation_engine import HolisticRecommendation
from risk_management import RiskManager
from governance_redflags import GovernanceAnalyzer
from macro_analysis import MacroAnalyzer
from sector_analysis import SectorAnalyzer
from news_sentiment import NewsSentimentAnalyzer
from reasoning_engine import ReasoningEngine
import llm_provider


def _safe(fn, default=None, label=""):
    try:
        return fn(), None
    except Exception as e:
        return default, f"{label}: {type(e).__name__}: {e}"


print("=" * 84)
print("LLM PROVIDER (news scoring engine)")
print("=" * 84)
prov = llm_provider.active_provider()
print(f"  active provider : {prov}")
print(f"  describe        : {llm_provider.describe()}")
probe = ""
try:
    probe = llm_provider.complete("Reply with exactly: OK") or ""
except Exception as e:
    probe = f"ERROR {type(e).__name__}"
LLM_LIVE = probe.strip() == "OK"
print(f"  liveness probe  : {probe!r}  -> {'LIVE (news scored by LLM)' if LLM_LIVE else 'DOWN (keyword fallback)'}")
print()

print("=" * 84)
print("SHARED CONTEXT (macro + sector rotation)")
print("=" * 84)
macro_result, err = _safe(lambda: MacroAnalyzer().analyze(), None, "macro")
if err:
    print("  macro:", err)
else:
    yc = macro_result.yield_curve or {}
    print(f"  macro OK — cycle: {macro_result.cycle.phase} | 10Y-3M: {yc.get('spread_10y_3m')} "
          f"({yc.get('status')}) | VIX: {macro_result.vix}")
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
    errs = []
    r = {"ticker": ticker}

    fetcher = StockDataFetcher(ticker)
    fund_data, e = _safe(lambda: fetcher.get_fundamental_data(), {}, "fund_data"); errs += [e] if e else []
    history, e = _safe(lambda: fetcher.get_history(period="1y"), None, "history"); errs += [e] if e else []
    price, e = _safe(lambda: fetcher.get_current_price(), None, "price"); errs += [e] if e else []

    if history is None or len(history) == 0:
        r["status"] = "N/A"; r["reason"] = "no price history (delisted / feed blocked)"
        return r, errs

    sector = fetcher.get_sector() or ""
    name = fetcher.get_company_name()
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

    # ---- LIVE NEWS (the "all angles" pillar) ----
    news_result, e = _safe(lambda: NewsSentimentAnalyzer().analyze(ticker, name), None, "news")
    errs += [e] if e else []

    company_info = {"name": name, "sector": sector, "price": price, "ticker": ticker}

    sect_for_stock = sector_base
    if sector_base and getattr(sector_base, "sectors", None):
        sect_for_stock, e = _safe(
            lambda: SectorAnalyzer().score_stock_sector(sector_base, sector),
            sector_base, "sector_enrich")
        errs += [e] if e else []

    verdict, e = _safe(lambda: ReasoningEngine().synthesize(
        company_info=company_info, fund_data=fund_data,
        fund_result=fund_result, tech_result=tech_result,
        recommendation=rec, governance=governance,
        macro_result=macro_result, sector_result=sect_for_stock,
        news_result=news_result, risk_profile=risk_profile,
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

    # news honesty fields
    arts = getattr(news_result, "articles", []) or [] if news_result else []
    r["n_articles"] = len(arts)
    r["news_label"] = getattr(news_result, "sentiment_label", "—") if news_result else "—"
    r["news_score"] = getattr(news_result, "overall_sentiment", None) if news_result else None
    r["news_summary"] = getattr(news_result, "summary", "") if news_result else ""

    chain = getattr(verdict, "reasoning_chain", []) or []
    r["pillars"] = len(chain)
    r["pillar_names"] = ",".join(sorted({getattr(s, "pillar", "?") for s in chain}))
    r["sentiment_fired"] = "Sentiment" in r["pillar_names"]
    return r, errs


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
    if st == "OK":
        extra = (f"{row.get('action','')} {row.get('score','')}  "
                 f"news:{row.get('news_label','—')}({row.get('n_articles',0)} art)")
    else:
        extra = row.get("reason", "")
    print(f" {st:5s}  {extra}")

dt = time.time() - t0
print()
print("=" * 84)
print("HOLISTIC PORTFOLIO ASSESSMENT (7-pillar, live news)")
print("=" * 84)
print(f"{'Ticker':7s} {'Status':6s} {'Action':11s} {'Score':>7s} {'Conf':8s} "
      f"{'Pil':3s} {'News':16s} {'Art':>3s} {'Sent?':5s}")
print("-" * 84)
ok = na = err = 0
for r in rows:
    s = r.get("status")
    ok += s == "OK"; na += s == "N/A"; err += s in ("ERROR", "CRASH")
    sc = r.get("score")
    scs = f"{sc:+.3f}" if isinstance(sc, (int, float)) else str(sc or "")
    sent = "yes" if r.get("sentiment_fired") else ("no" if s == "OK" else "")
    print(f"{r['ticker']:7s} {s:6s} {str(r.get('action',''))[:11]:11s} {scs:>7s} "
          f"{str(r.get('confidence',''))[:8]:8s} {str(r.get('pillars','')):3s} "
          f"{str(r.get('news_label','—'))[:16]:16s} {str(r.get('n_articles','')):>3s} {sent:5s}")

print("-" * 84)
print(f"OK: {ok}   N/A (honest): {na}   ERROR: {err}   |   news engine: "
      f"{'LLM (live)' if LLM_LIVE else 'keyword fallback'}   |   {dt:.0f}s")
print()
print("Pillars fired per ticker (Sentiment only when real news exists — HIGH-1 guard):")
for r in rows:
    if r.get("status") == "OK":
        print(f"  {r['ticker']:6s} {r.get('pillars')}: {r.get('pillar_names','')}")
print()
print("News read per ticker (the 'all angles' evidence):")
for r in rows:
    if r.get("status") == "OK":
        ns = r.get("news_score")
        nss = f"{ns:+.2f}" if isinstance(ns, (int, float)) else "—"
        print(f"  {r['ticker']:6s} [{nss}] {r.get('news_label','—'):16s} — {(r.get('news_summary') or '')[:90]}")
print()
if all_errs:
    print("=== Per-leg warnings (degraded legs, run continued) ===")
    for tk, es in all_errs.items():
        for e in es:
            print(f"  {tk}: {e[:150]}")
