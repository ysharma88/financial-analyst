"""Deep per-pillar analysis across the whole portfolio, with live LLM-scored news.

Prints, per ticker: the 7-pillar contribution table, fundamentals, technicals,
S/R levels, risk, and the on-subject news headlines — then a ranked summary
that also flags whether the Sentiment pillar FIRED (on-subject guard).

Run:  .venv/bin/python deep_portfolio.py
"""
import os, sys, time; sys.path.insert(0, ".")
from dotenv import load_dotenv; load_dotenv(os.path.join(os.getcwd(), ".env"))
from data_fetcher import StockDataFetcher
from fundamental_analysis import FundamentalAnalyzer
from technical_analysis import TechnicalAnalyzer
from recommendation_engine import HolisticRecommendation
from risk_management import RiskManager
from governance_redflags import GovernanceAnalyzer
from macro_analysis import MacroAnalyzer
from sector_analysis import SectorAnalyzer
from news_sentiment import NewsSentimentAnalyzer
from reasoning_engine import ReasoningEngine, _PILLAR_WEIGHTS

PORT = "TSM NVDA AAPL MSFT GOOGL SKHY AMD INTC BABA NKE TSLA AMZN META IBKR TEAM NFLX UBER ONON".split()

macro = MacroAnalyzer().analyze()
yc = macro.yield_curve or {}
rr = (yc.get("10y_change_3m") or 0) > 0
sb = SectorAnalyzer().analyze(cycle_phase=macro.cycle.phase, rates_rising=rr)

print("=" * 80)
print(f"MACRO REGIME  |  {macro.cycle.phase}  |  10Y-3M {yc.get('spread_10y_3m')} ({yc.get('status')})  |  VIX {macro.vix}")
print((macro.summary or "")[:300])
print("=" * 80)

rows = []

def deep(tk):
    f = StockDataFetcher(tk)
    fd = f.get_fundamental_data(); hist = f.get_history(period="1y"); price = f.get_current_price()
    if hist is None or len(hist) == 0:
        print(f"\n{tk}: N/A (no history)"); return {"tk": tk, "action": "N/A", "score": None}
    sector = f.get_sector() or ""; name = f.get_company_name()
    fr = FundamentalAnalyzer().analyze(fd, sector); tr = TechnicalAnalyzer().analyze(hist)
    rec = HolisticRecommendation(fundamental=fr, technical=tr, fundamental_weight=0.55, technical_weight=0.45)
    rp = RiskManager().analyze(df=hist, entry_price=price or 0, account_size=100_000, risk_pct=1.0, target_prices=None)
    gov = GovernanceAnalyzer().analyze(info=f.info, company_officers=f.get_company_officers(),
        earnings_history=f.get_earnings_history(), governance_scores=f.get_governance_scores(),
        insider_purchases=f.get_insider_purchases())
    ss = SectorAnalyzer().score_stock_sector(sb, sector) if getattr(sb, "sectors", None) else sb
    news = NewsSentimentAnalyzer().analyze(tk, name)
    v = ReasoningEngine().synthesize(company_info={"name": name, "sector": sector, "price": price, "ticker": tk},
        fund_data=fd, fund_result=fr, tech_result=tr, recommendation=rec, governance=gov,
        macro_result=macro, sector_result=ss, news_result=news, risk_profile=rp,
        sr_levels=getattr(tr, "support_resistance", []))
    on_subj = news.bullish_count + news.bearish_count + news.neutral_count
    sent_fired = "Sentiment" in {s.pillar for s in v.reasoning_chain}
    print("\n" + "=" * 80)
    print(f"  {tk} — {name}   ${price:.2f}   [{sector}]")
    print(f"  VERDICT: {v.action}   composite={v.composite_score:+.3f}   confidence={v.confidence}")
    print("=" * 80)
    print(f"  {'Pillar':12s}{'raw':>8s}{'wt':>6s}{'contrib':>9s}   detail")
    print("  " + "-" * 76)
    for s in v.reasoning_chain:
        w = _PILLAR_WEIGHTS.get(s.pillar, 0.0); c = s.score * w
        det = str(getattr(s, 'rationale', '') or getattr(s, 'detail', '') or '')[:42]
        print(f"  {s.pillar:12s}{s.score:+8.3f}{w:6.2f}{c:+9.4f}   {det}")
    d = getattr(fr, 'detail', {}) or {}
    print(f"  FUND: {getattr(fr, 'rating', '')} ({getattr(fr, 'overall_score', getattr(fr, 'score', None))}) | "
          + " · ".join(f"{k}:{vv}" for k, vv in list(d.items())[:5]))
    print(f"  TECH: {getattr(tr, 'trend', '')} ({getattr(tr, 'overall_score', None)})")
    sr = getattr(tr, 'support_resistance', None) or []
    srtxt = []
    for lvl in sr:
        k = str(getattr(lvl, 'kind', ''))[:3]; px = getattr(lvl, 'price', None); stg = (getattr(lvl, 'strength', '') or '')[:4]
        if px: srtxt.append(f"{k} ${px:.2f}({(px/price-1)*100:+.0f}%,{stg})")
    print(f"  S/R : " + " | ".join(srtxt))
    print(f"  RISK: {getattr(rp, 'detail', '')[:60]}")
    print(f"  NEWS: {news.sentiment_label} ({news.overall_sentiment:+.2f}) — {news.summary[:70]}   [Sentiment pillar: {'FIRED' if sent_fired else 'DROPPED (on-subject guard)'}]")
    arts = sorted(news.articles, key=lambda a: -getattr(a, 'relevance', 0))
    for a in arts[:4]:
        if getattr(a, 'relevance', 0) >= 0.9:
            print(f"        [{a.sentiment_score:+.2f}] {a.title[:72]}")
    return {"tk": tk, "action": v.action, "score": v.composite_score, "conf": v.confidence,
            "news": news.sentiment_label, "on_subj": on_subj, "sent_fired": sent_fired,
            "trend": getattr(tr, 'trend', '')}

t0 = time.time()
for tk in PORT:
    try:
        rows.append(deep(tk))
    except Exception as e:
        import traceback; print(f"\n{tk}: ERROR {type(e).__name__}: {e}"); traceback.print_exc()
        rows.append({"tk": tk, "action": "ERR", "score": None})

print("\n\n" + "=" * 80); print("PORTFOLIO SUMMARY (ranked by composite)"); print("=" * 80)
print(f"  {'Tkr':6s}{'Verdict':12s}{'Score':>8s}  {'Conf':8s}{'News':18s}{'on-subj':>8s}  Sentiment")
ok = [r for r in rows if isinstance(r.get("score"), (int, float))]
for r in sorted(ok, key=lambda x: -x["score"]):
    sf = "FIRED" if r.get("sent_fired") else "DROPPED"
    print(f"  {r['tk']:6s}{r['action']:12s}{r['score']:+.3f}  {str(r.get('conf', '')):8s}"
          f"{str(r.get('news', '')):18s}{str(r.get('on_subj', '')):>8s}  {sf}")
dropped = [r['tk'] for r in ok if not r.get('sent_fired')]
print(f"\n  Sentiment DROPPED (0 on-subject articles): {', '.join(dropped) if dropped else 'none'}")
print(f"  {time.time()-t0:.0f}s | {len(ok)}/{len(rows)} analyzed")
