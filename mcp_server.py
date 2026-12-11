"""Financial Analyst MCP Server.

Exposes all analysis engines as MCP tools so any LLM agent framework
(Claude Desktop, LangChain, AutoGen, CrewAI, etc.) can invoke institutional-
grade equity research programmatically.

Usage:
    python mcp_server.py                         # stdio transport (default)
    python mcp_server.py --transport sse          # SSE transport on port 8000
    python mcp_server.py --transport sse --port 9000

Requirements:
    pip install mcp anthropic yfinance pandas numpy plotly ta reportlab

Environment variables (set in .env or shell):
    ANTHROPIC_API_KEY   — required for news_sentiment and reasoning tools
"""

from __future__ import annotations

import asyncio
import dataclasses
import hmac
import json
import logging
import math
import os
import sys
from typing import Any

# ── resolve project root so modules can be imported ──────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dotenv import load_dotenv
# override=True so .env is the authoritative source for keys even if the MCP
# launcher injects a placeholder env var (mcp_config.json ships a
# <your-key-here> stub). Your real key lives in .env and always wins.
load_dotenv(override=True)

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types

# ── project modules ──────────────────────────────────────────────────────────
from data_fetcher import StockDataFetcher
from fundamental_analysis import FundamentalAnalyzer
from technical_analysis import TechnicalAnalyzer
from recommendation_engine import HolisticRecommendation
from risk_management import RiskManager
from macro_analysis import MacroAnalyzer
from sector_analysis import SectorAnalyzer
from stock_screener import StockScreener
import entry_scan as _entry

def _optional_import(mod_name):
    """Import an optional analyzer; return None (not crash) if it isn't on disk.
    Some modules (premarket_brief, inbox_finance, ownership_flow) were never
    materialized in the consolidated tree — their tools degrade to a clear
    'module unavailable' error at call time instead of taking down the server."""
    import importlib
    try:
        return importlib.import_module(mod_name)
    except Exception as _e:  # noqa: BLE001 — missing module must not abort load
        logging.getLogger("mcp_financial_analyst").warning(
            "optional module %s unavailable: %s", mod_name, _e)
        return None

_premarket = _optional_import("premarket_brief")
from news_sentiment import NewsSentimentAnalyzer
from governance_redflags import GovernanceAnalyzer
from reasoning_engine import ReasoningEngine
from quality_scores import QualityScorer
from dcf_model import DCFValuator
from peer_comps import PeerComparator
from options_analysis import OptionsAnalyzer
import institutional_risk as _inst_risk
import alternative_data as _alt_data
from earnings_quality import EarningsQualityAnalyzer
from capital_efficiency import CapitalEfficiencyAnalyzer
from technical_enhanced import TechnicalEnhancedAnalyzer
from credit_conditions import CreditConditionsAnalyzer
from portfolio_risk import PortfolioRiskAnalyzer
from sector_metrics import SectorMetricsAnalyzer
import backtest as _backtest
import recommendations_store as _reco_store
import position_manager as _pos_mgr
import regime_module as _regime
import ibkr_sync as _ibkr
import trade_plan as _plan
_account_equity = _ibkr.account_equity  # NetLiq from the last IBKR read, else 100k
import reading_feeds as _reading
_inbox = _optional_import("inbox_finance")
import market_data as _mdata
import intelligence_note as _intel
import llm_provider as _llm
import supply_graph as _splc
import openbb_provider as _openbb
_ownflow = _optional_import("ownership_flow")
import transcript_nlp as _transcript
import contradiction as _contra
import thesis_ledger as _thesis

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("mcp_financial_analyst")

# ── helpers ───────────────────────────────────────────────────────────────────

def _to_json(obj: Any, indent: int = 2) -> str:
    """Serialize dataclasses / pandas objects to JSON string."""
    def _default(o: Any) -> Any:
        if dataclasses.is_dataclass(o) and not isinstance(o, type):
            return dataclasses.asdict(o)
        try:
            import pandas as pd
            if isinstance(o, pd.DataFrame):
                return o.to_dict(orient="records")
            if isinstance(o, pd.Series):
                return o.to_dict()
        except ImportError:
            pass
        if hasattr(o, "__dict__"):
            return o.__dict__
        if isinstance(o, (set, frozenset)):
            return list(o)
        try:
            import numpy as np
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
        except ImportError:
            pass
        return str(o)

    # json.dumps rejects non-primitive dict keys (e.g. tuple keys from a
    # MultiIndex Series.to_dict()); stringify them before and after _default.
    def _keys(o: Any) -> Any:
        if isinstance(o, dict):
            return {(k if isinstance(k, (str, int, float, bool)) or k is None else str(k)): _keys(v)
                    for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_keys(v) for v in o]
        return o

    return json.dumps(_keys(obj), default=lambda o: _keys(_default(o)), indent=indent)


def _text(data: Any) -> list[types.TextContent]:
    return [types.TextContent(type="text", text=_to_json(data))]


def _err(msg: str) -> list[types.TextContent]:
    return [types.TextContent(type="text", text=json.dumps({"error": msg}))]


def _rates_rising(macro_result) -> bool:
    """Same rule as app.py: 10y yield up over 3 months. MacroResult has no
    `rates_rising` attribute, so reading one always gave False here."""
    yc = getattr(macro_result, "yield_curve", None) or {}
    return (yc.get("10y_change_3m") or 0) > 0


def _freshness_meta(ticker: str) -> dict:
    """Cache-freshness metadata for a ticker — the MCP twin of app.py's _freshness.

    Lets an API/agent consumer tell live-today data from a stale snapshot, and
    know how old each long-TTL alt-data layer is. 'level' is derived the same way
    as the UI badge: live (all daily data dated today), mixed (some stale/missing),
    stale (nothing dated today).
    """
    import cache as _cache_mod
    from datetime import date as _date
    import time as _time

    ticker = ticker.upper().strip()
    today = _date.today().isoformat()
    daily = {
        dt: _cache_mod.get_date(ticker, dt)
        for dt in ("info", "income_stmt", "balance_sheet", "cashflow_stmt")
    }
    dated_today = [k for k, v in daily.items() if v == today]
    dated_old = [k for k, v in daily.items() if v and v != today]
    missing = [k for k, v in daily.items() if not v]
    if daily and not dated_old and not missing:
        level = "live"
    elif dated_today:
        level = "mixed"
    elif dated_old:
        level = "stale"
    else:
        level = "uncached"

    altdata_ages = {
        layer: _cache_mod.get_age_seconds(ticker, f"altdata_{layer}")
        for layer in ("sentiment", "insider", "cluster", "vanna_charm", "congressional")
    }
    return {
        "level": level,
        "checked_at": _time.time(),
        "daily_cache_dates": daily,
        "altdata_ages_seconds": altdata_ages,
    }


def _force_live_purge(ticker: str) -> None:
    """Discard both cache tiers for a ticker so the next fetch is live.

    The MCP twin of the UI's 'Force live' button. StockDataFetcher(force_live=True)
    only clears yfinance's in-process HTTP cache — it still reads our SQLite daily
    cache — so a true force-live must invalidate that tier first.
    """
    try:
        import cache as _cache_mod
        _cache_mod.invalidate(ticker.upper().strip())
        _cache_mod.invalidate_ttl(ticker.upper().strip())
    except Exception as exc:
        logger.warning("Force-live purge failed for %s: %s", ticker, exc)


# ── MCP server ────────────────────────────────────────────────────────────────
server = Server("financial-analyst")


# ─────────────────────────────────────────────────────────────────────────────
# TOOL DEFINITIONS  (list_tools)
# ─────────────────────────────────────────────────────────────────────────────

@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [

        # ── 1. FULL ANALYSIS ──────────────────────────────────────────────
        types.Tool(
            name="analyze_stock",
            description=(
                "Run a complete institutional-grade equity analysis on a single ticker. "
                "Chains all analysis engines: data fetch → fundamental → technical → "
                "recommendation → risk → macro → sector → news sentiment → governance → "
                "quality scores (Piotroski / Altman / Beneish) → DCF intrinsic value → "
                "peer comparisons → options market signals → institutional risk (GEX, 13F, "
                "CDS proxy) → alternative data (insider flow, cluster buying, political alpha, "
                "vanna/charm) → 7-pillar reasoning synthesis with bull/bear thesis.\n\n"
                "Returns a comprehensive JSON report. This is the primary tool for generating "
                "a full investment research report. Use individual tools for targeted sub-analysis."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol (e.g. 'AAPL', 'MSFT', 'NVDA'). Case-insensitive."
                    },
                    "account_size": {
                        "type": "number",
                        "description": "Portfolio / account size in USD for position sizing calculations. Default: NetLiq from the last IBKR read (ibkr_sync), else 100000.",
                    },
                    "risk_pct": {
                        "type": "number",
                        "description": "Max risk per trade as % of account (e.g. 1.0 = risk 1% of account). Default 1.0.",
                        "default": 1.0
                    },
                    "force_live": {
                        "type": "boolean",
                        "description": "Bypass all caches (SQLite daily + TTL + yfinance HTTP) and re-fetch live from source. Default false (uses today's cached data). Set true when you need up-to-the-minute data. The response includes a '_freshness' block reporting cache dates and alt-data ages.",
                        "default": False
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 2. FUNDAMENTAL ANALYSIS ───────────────────────────────────────
        types.Tool(
            name="get_fundamental_analysis",
            description=(
                "Score a stock on fundamental metrics using sector-aware thresholds. "
                "Evaluates: valuation (P/E, P/B, P/S, EV/EBITDA, EV/FCF, PEG), "
                "profitability (gross/operating/net margins, ROE, ROA, ROIC), "
                "capital efficiency (asset turnover, FCF yield, EBITDA margins), "
                "growth (revenue YoY/QoQ, EPS growth, FCF growth), "
                "financial health (current ratio, debt/equity, interest coverage, Altman Z), "
                "dividends (yield, payout ratio), and analyst sentiment (price target upside, "
                "buy/sell/hold consensus).\n\n"
                "Returns overall_score (-1 bearish to +1 bullish), signal (STRONG BUY / BUY / "
                "HOLD / SELL / STRONG SELL), and per-metric breakdowns with interpretations. "
                "Use when you need to evaluate the financial quality of a company."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol (e.g. 'AAPL')."
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 3. TECHNICAL ANALYSIS ─────────────────────────────────────────
        types.Tool(
            name="get_technical_analysis",
            description=(
                "Compute technical indicators and price action signals for a stock. "
                "Indicators computed: RSI (14), MACD (12/26/9), Bollinger Bands, "
                "ATR (14), Volume (OBV, MFI), Moving Averages (SMA 20/50/200, EMA 12/26), "
                "Stochastic, ADX/DMI, and trend regime.\n\n"
                "Also identifies support/resistance levels using 5 methods: swing highs/lows, "
                "Fibonacci retracement, volume clusters, psychological round numbers, and MA levels.\n\n"
                "Returns overall_score (-1 to +1), signal (BULLISH/BEARISH/NEUTRAL), "
                "per-indicator readings with interpretations, and a list of S/R levels with "
                "strength (strong/moderate/weak) and touch count. "
                "Use for entry/exit timing and price target setting."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol."
                    },
                    "period": {
                        "type": "string",
                        "description": "Historical data period for analysis. One of: '3mo', '6mo', '1y', '2y', '5y'. Default '1y'.",
                        "default": "1y"
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 4. RECOMMENDATION ENGINE ──────────────────────────────────────
        types.Tool(
            name="get_recommendation",
            description=(
                "Combine fundamental and technical scores into a single holistic recommendation. "
                "Weights: 50% fundamental + 50% technical by default.\n\n"
                "Returns: overall_score, recommendation (STRONG BUY / BUY / HOLD / SELL / "
                "STRONG SELL), confidence (HIGH / MEDIUM / LOW), positive/negative key factors, "
                "and a text summary. Confidence is HIGH when both pillars agree and score > 0.3.\n\n"
                "Use this as a quick combined signal when you need a single buy/sell/hold verdict."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol."
                    },
                    "fundamental_weight": {
                        "type": "number",
                        "description": "Weight for fundamental score (0.0–1.0). Default 0.5.",
                        "default": 0.5
                    },
                    "technical_weight": {
                        "type": "number",
                        "description": "Weight for technical score (0.0–1.0). Default 0.5. Must sum to 1.0 with fundamental_weight.",
                        "default": 0.5
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 5. RISK MANAGEMENT ────────────────────────────────────────────
        types.Tool(
            name="get_risk_profile",
            description=(
                "Compute a comprehensive risk profile for a potential trade.\n\n"
                "Outputs:\n"
                "- Stop-loss levels: ATR-based (1×/2×/3× ATR), swing low, percent-based (2%/5%/8%)\n"
                "- Trailing stops: ATR trailing, percent trailing\n"
                "- Position sizing: fixed dollar risk, Kelly Criterion, volatility-adjusted, "
                "  max position cap (10% of account)\n"
                "- Risk/reward scenarios: for each target price, shows R:R ratio and expected value\n"
                "- Performance metrics: Sharpe ratio, Sortino ratio, Calmar ratio, "
                "  max drawdown, VaR 95%, CVaR 95%\n"
                "- Volatility: ATR (14/21), daily vol, annualized vol, avg daily range\n\n"
                "Use to size positions correctly and identify stop placement before entering a trade."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol."
                    },
                    "entry_price": {
                        "type": "number",
                        "description": "Intended entry price. Use 0 or omit to use current market price."
                    },
                    "account_size": {
                        "type": "number",
                        "description": "Total account / portfolio size in USD. Default: NetLiq from the last IBKR read (ibkr_sync), else 100000.",
                    },
                    "risk_pct": {
                        "type": "number",
                        "description": "Maximum risk per trade as % of account (e.g. 1.0 = 1%). Default 1.0.",
                        "default": 1.0
                    },
                    "target_prices": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Optional list of price targets for risk/reward calculations (e.g. [155.0, 170.0, 190.0])."
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 6. MACRO ANALYSIS ─────────────────────────────────────────────
        types.Tool(
            name="get_macro_analysis",
            description=(
                "Analyze the current macroeconomic environment using market-traded proxies "
                "(no API keys needed — uses yfinance ETF/index data).\n\n"
                "Indicators analyzed: Treasury yield curve (2yr vs 10yr), VIX fear gauge, "
                "US Dollar Index (DXY proxy), gold (risk-off signal), crude oil (inflation/growth), "
                "S&P 500 trend (broad market), Russell 2000 (risk appetite).\n\n"
                "Returns: business cycle phase (Recovery / Expansion / Slowdown / Contraction), "
                "yield curve status (normal / flat / inverted), rate trend (rising/falling), "
                "per-indicator signals with values, and an overall macro score (-1 to +1).\n\n"
                "Use before stock analysis to understand if the macro backdrop is supportive."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
                "required": []
            }
        ),

        # ── 7. SECTOR ANALYSIS ────────────────────────────────────────────
        types.Tool(
            name="get_sector_analysis",
            description=(
                "Score all 11 GICS sectors relative to the current macro cycle and rank them. "
                "Maps each sector's historical performance pattern to the detected business cycle phase.\n\n"
                "Returns for each sector: ETF ticker, score (-1 to +1), cycle_alignment "
                "(how well the sector fits the current macro phase), 1-month performance, "
                "momentum signal, and a recommended action.\n\n"
                "Optionally scores a specific stock's sector against its peers so you can see "
                "if the stock is in a favoured or disfavoured sector.\n\n"
                "Use to identify rotation opportunities and sector tailwinds/headwinds."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "stock_sector": {
                        "type": "string",
                        "description": "Optional. Stock's GICS sector to rank relative to peers "
                                       "(e.g. 'Technology', 'Healthcare', 'Financials'). "
                                       "If omitted, returns sector ranking only."
                    }
                },
                "required": []
            }
        ),

        # ── 8. NEWS SENTIMENT ─────────────────────────────────────────────
        types.Tool(
            name="get_news_sentiment",
            description=(
                "Fetch and score recent news headlines for a ticker. Uses Claude AI for "
                "semantic sentiment scoring when ANTHROPIC_API_KEY is set; falls back to "
                "keyword-based VADER scoring otherwise.\n\n"
                "Returns: composite_score (-1 bearish to +1 bullish), bullish/neutral/bearish "
                "article counts, top headlines with individual scores and topics, recent catalysts "
                "(M&A, earnings beats, product launches, regulatory events), and an overall "
                "sentiment signal (BULLISH / NEUTRAL / BEARISH).\n\n"
                "Use to gauge market narrative and identify recent catalysts before taking a position."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol."
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 9. GOVERNANCE ANALYSIS ────────────────────────────────────────
        types.Tool(
            name="get_governance_analysis",
            description=(
                "Detect management quality red flags and governance risks for a stock.\n\n"
                "Checks: insider ownership concentration (too high = entrenchment risk, "
                "too low = misaligned incentives), excessive executive compensation relative "
                "to company size, earnings forecast reliability (accuracy vs analyst consensus), "
                "ISS governance risk scores (if available), short interest level, "
                "recent insider purchase/sale patterns, and fraud risk proxies "
                "(asset turnover decline + accruals spike).\n\n"
                "Returns: governance_score (-1 high risk to +1 low risk), list of red flags "
                "with severity (HIGH/MEDIUM/LOW), executive pay summary, and earnings accuracy "
                "over the last 4–8 quarters.\n\n"
                "Use as a governance gate — severe red flags can override bullish technicals/fundamentals."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol."
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 10. QUALITY SCORES ────────────────────────────────────────────
        types.Tool(
            name="get_quality_scores",
            description=(
                "Compute three classic accounting-quality and financial-health scores:\n\n"
                "1. Piotroski F-Score (0–9): Higher = stronger financial position. "
                "   ≥7 = strong, ≤2 = weak. Checks 9 binary signals across profitability, "
                "   leverage, and operating efficiency.\n\n"
                "2. Altman Z-Score: Bankruptcy prediction model. "
                "   >2.99 = safe zone, 1.81–2.99 = grey zone, <1.81 = distress zone. "
                "   Uses 5 financial ratios weighted by Altman's original coefficients.\n\n"
                "3. Beneish M-Score: Earnings manipulation detector. "
                "   >-1.78 = possible manipulation, <-2.22 = likely clean. "
                "   Uses 8 accrual and margin indices.\n\n"
                "Use to screen for accounting red flags and financial distress before investing."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol."
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 11. DCF VALUATION ─────────────────────────────────────────────
        types.Tool(
            name="get_dcf_valuation",
            description=(
                "Run a 3-stage Discounted Cash Flow (DCF) model to estimate intrinsic value.\n\n"
                "Model structure:\n"
                "- Stage 1 (years 1–5): explicit FCF forecast using current revenue growth\n"
                "- Stage 2 (years 6–10): fade period where growth gradually decays toward terminal rate\n"
                "- Stage 3: terminal value using Gordon Growth Model\n\n"
                "Calculates WACC from cost of equity (CAPM) and after-tax cost of debt.\n\n"
                "Returns: intrinsic_value_per_share, current_price, margin_of_safety (%), "
                "upside_downside (%), valuation_signal (UNDERVALUED/FAIR/OVERVALUED), "
                "and a sensitivity table showing intrinsic value across WACC ± 1%/2% and "
                "terminal growth rate ± 0.5%/1.0% combinations.\n\n"
                "Use to determine if a stock is cheap or expensive relative to its fundamental value."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol."
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 12. PEER COMPARISONS ──────────────────────────────────────────
        types.Tool(
            name="get_peer_comparisons",
            description=(
                "Compare a stock against sector peers on key valuation and quality multiples.\n\n"
                "Multiples compared: P/E ratio, EV/EBITDA, Price/Sales, Price/Book, "
                "ROE, ROIC, gross margin, operating margin, debt/equity, revenue growth.\n\n"
                "Returns: list of peers with their multiples, sector median for each multiple, "
                "subject stock's percentile rank (0 = cheapest/worst, 100 = most expensive/best "
                "— direction depends on metric), and a premium/discount vs. median for each ratio.\n\n"
                "Use to identify if a stock is cheap or expensive relative to its peer group, "
                "and to find the best-in-class name in a sector."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol."
                    },
                    "max_peers": {
                        "type": "integer",
                        "description": "Maximum number of peer stocks to include. Default 8.",
                        "default": 8
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 13. OPTIONS ANALYSIS ──────────────────────────────────────────
        types.Tool(
            name="get_options_analysis",
            description=(
                "Analyze options market structure and implied volatility for a stock.\n\n"
                "Computes:\n"
                "- Implied Volatility (IV): current 30-day IV from ATM options\n"
                "- Realized Volatility: 30-day historical vol from price returns\n"
                "- IV Rank: where current IV sits vs its 52-week range (0–100%)\n"
                "- IV Percentile: % of past year IV was below current level\n"
                "- Put/Call OI ratio and Put/Call volume ratio (>1 = bearish sentiment)\n"
                "- Max Pain: price where aggregate option holder loss is maximized\n"
                "  (market makers are motivated to pin price here near expiry)\n"
                "- Nearest expiry chain summary: strikes, OI, and volume\n\n"
                "Returns signal: HIGH_IV_SELL_PREMIUM / LOW_IV_BUY_OPTIONS / NEUTRAL.\n\n"
                "Use to time options strategies and gauge sentiment via put/call ratios."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol."
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 14. INSTITUTIONAL RISK ────────────────────────────────────────
        types.Tool(
            name="get_institutional_risk",
            description=(
                "Institutional-grade risk analytics across three dimensions:\n\n"
                "1. Gamma Exposure (GEX): Map dealer hedging obligations by strike. "
                "   Positive GEX = dealers long gamma → acts as support (price gravity). "
                "   Negative GEX = dealers short gamma → amplifies moves (trapdoor). "
                "   Identifies gamma flip level, key walls and trapdoors.\n\n"
                "2. Smart Money Flow (13F): Detect institutional conviction and momentum. "
                "   Counts high-conviction holders (>1% ownership), computes concentration "
                "   (HHI-equivalent), and flags if institutions are adding or reducing.\n\n"
                "3. Credit Proxy (synthetic CDS): Estimate credit risk without bond data. "
                "   Computes synthetic spread from interest coverage and debt/EBITDA, "
                "   CS01 (credit sensitivity per 1bp), DV01 (rate sensitivity per 1bp), "
                "   and implied credit rating bucket.\n\n"
                "Use to understand dealer positioning, institutional conviction, and credit risk."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol."
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 15. ALTERNATIVE DATA ──────────────────────────────────────────
        types.Tool(
            name="get_alternative_data",
            description=(
                "Five layers of alternative data signals (all from free public sources):\n\n"
                "Layer 1 — News Sentiment: VADER composite score from recent headlines. "
                "  Institutional trigger fires at ±0.225 (algo momentum threshold).\n\n"
                "Layer 2 — Insider Flow: Net Form 4 buying/selling pressure. "
                "  Detects cluster exits (multiple insiders selling simultaneously), "
                "  10b5-1 plan adoptions, and net insider conviction.\n\n"
                "Layer 3 — 13F Cluster Buying: Flags when 3+ top institutions initiated "
                "  new positions in the same quarter — a high-conviction consensus signal.\n\n"
                "Layer 4 — Vanna & Charm Flow: Second-order options Greeks. "
                "  Positive Vanna → vol-crush forces dealers to BUY mechanically. "
                "  Positive Charm → daily theta decay creates passive dealer buying support.\n\n"
                "Layer 5 — Congressional Trades (Political Alpha): House and Senate member "
                "  stock disclosures. Flags recent trades in the same ticker as an early "
                "  signal for regulatory events or sector tailwinds.\n\n"
                "Returns per-layer scores and signals plus an aggregate alt_data_score."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol."
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 16. SUPPORT & RESISTANCE LEVELS ──────────────────────────────
        types.Tool(
            name="get_support_resistance",
            description=(
                "Identify key support and resistance price levels for trade entry/exit planning.\n\n"
                "Detection methods used (5 independent approaches):\n"
                "1. Swing highs / swing lows (local price extremes with configurable lookback)\n"
                "2. Fibonacci retracement levels (23.6%, 38.2%, 50%, 61.8%, 78.6%) from recent swing\n"
                "3. Volume clusters (price levels with high historical traded volume)\n"
                "4. Psychological levels (round numbers: $X0, $X5, $X00)\n"
                "5. Moving average levels (20/50/200-day SMA acting as dynamic S/R)\n\n"
                "Each level is tagged with: price, kind (support/resistance), strength "
                "(strong/moderate/weak), method, and touch count.\n\n"
                "Use to identify buy zones (supports below price) and price targets (resistances above)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol."
                    },
                    "period": {
                        "type": "string",
                        "description": "Historical lookback period for level detection. Default '1y'. Options: '3mo', '6mo', '1y', '2y'.",
                        "default": "1y"
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 17. STOCK SCREENER ────────────────────────────────────────────
        types.Tool(
            name="screen_sector",
            description=(
                "Screen and rank the best stocks within a GICS sector using quantitative filters.\n\n"
                "Fetches top companies in the sector from yfinance, then filters and scores them "
                "using: composite score (fundamental + technical + momentum), market cap filter, "
                "valuation filter (max P/E), balance sheet filter (max debt/equity), "
                "profitability filter (min ROE), and growth filter (min revenue growth).\n\n"
                "Returns a ranked list of stocks with: ticker, company name, composite score, "
                "current price, market cap, P/E, ROE, revenue growth, and a brief thesis.\n\n"
                "Supported sectors: Technology, Healthcare, Financials, Consumer Cyclical, "
                "Consumer Defensive, Industrials, Energy, Utilities, Real Estate, "
                "Basic Materials, Communication Services.\n\n"
                "Use to find the best opportunity within a sector for rotation or new positions."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "sector": {
                        "type": "string",
                        "description": "GICS sector name (e.g. 'Technology', 'Healthcare', 'Financials')."
                    },
                    "max_stocks": {
                        "type": "integer",
                        "description": "Maximum number of candidate stocks to evaluate. Default 25.",
                        "default": 25
                    },
                    "min_market_cap": {
                        "type": "number",
                        "description": "Minimum market cap in USD (e.g. 1e9 = $1B). Default 0 (no filter).",
                        "default": 0
                    },
                    "max_pe": {
                        "type": "number",
                        "description": "Maximum P/E ratio filter. Omit for no filter."
                    },
                    "max_debt_equity": {
                        "type": "number",
                        "description": "Maximum debt/equity ratio filter. Omit for no filter."
                    },
                    "min_roe": {
                        "type": "number",
                        "description": "Minimum Return on Equity (0–1 scale, e.g. 0.15 = 15%). Omit for no filter."
                    },
                    "min_revenue_growth": {
                        "type": "number",
                        "description": "Minimum revenue growth rate (0–1 scale, e.g. 0.10 = 10% YoY). Omit for no filter."
                    }
                },
                "required": ["sector"]
            }
        ),

        # ── 18. REASONING / THESIS SYNTHESIS ─────────────────────────────
        types.Tool(
            name="synthesize_investment_thesis",
            description=(
                "Generate a 7-pillar institutional investment thesis with full reasoning chain.\n\n"
                "Decision tree:\n"
                "1. Governance Gate — severe flags veto the thesis regardless of other signals\n"
                "2. Macro — is the macro backdrop supportive (cycle phase, yield curve)?\n"
                "3. Sector — is the stock's sector favoured in the current cycle?\n"
                "4. Fundamental — what do the financial metrics say?\n"
                "5. Technical — what does price action say (trend, momentum, S/R)?\n"
                "6. Sentiment — what is the news/analyst narrative?\n"
                "7. Risk — does the risk/reward justify the trade?\n\n"
                "Returns: final_verdict (STRONG BUY / BUY / HOLD / SELL / STRONG SELL / VETO), "
                "confidence_score, narrative_thesis (2–3 paragraph research note), "
                "bull_case, bear_case, catalysts, risks, action_plan, and per-pillar step scores.\n\n"
                "This tool calls ALL sub-analyses internally — just pass the ticker. "
                "Use when you need a complete written investment memo."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol."
                    },
                    "account_size": {
                        "type": "number",
                        "description": "Account size in USD for position sizing in the action plan. Default: NetLiq from the last IBKR read (ibkr_sync), else 100000.",
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 19. STOCK DATA FETCH ──────────────────────────────────────────
        types.Tool(
            name="get_stock_data",
            description=(
                "Fetch raw financial data for a stock from Yahoo Finance (cached). "
                "Returns a structured dict with current price, market cap, P/E ratio, "
                "EPS, revenue, gross/operating/net margins, ROE, ROA, ROIC, debt/equity, "
                "current ratio, dividend yield, beta, 52-week high/low, analyst targets, "
                "and recommendation consensus.\n\n"
                "Use this when you need raw fundamental data without the scoring layer, "
                "or to inspect what data is available before running analysis."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol."
                    },
                    "force_live": {
                        "type": "boolean",
                        "description": "Bypass caches and re-fetch live from source. Default false. Response includes a '_freshness' block with cache dates and alt-data ages.",
                        "default": False
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 20. GEX (GAMMA EXPOSURE) ──────────────────────────────────────
        types.Tool(
            name="get_gamma_exposure",
            description=(
                "Compute Dealer Gamma Exposure (GEX) map from live options chains. "
                "Shows where dealers are long vs short gamma — key for understanding "
                "what price levels will attract buying (walls) or amplify selling (trapdoors).\n\n"
                "Positive GEX at a strike → dealers must BUY as price falls toward it (support wall). "
                "Negative GEX at a strike → dealers must SELL as price falls through it (trapdoor).\n\n"
                "Returns: gamma_flip_level (price where net GEX crosses zero), "
                "top walls (support levels with highest positive GEX), "
                "top trapdoors (resistance with highest negative GEX), "
                "net_gex (total dealer exposure), and GEX by strike.\n\n"
                "Use to identify institutional price magnets and avoid stop-hunt zones."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol."
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 21. CONGRESSIONAL TRADES ──────────────────────────────────────
        types.Tool(
            name="get_congressional_trades",
            description=(
                "Fetch recent Congressional stock disclosures (House and Senate) for a ticker "
                "via public APIs — no API key required.\n\n"
                "Returns: list of trades with member name, chamber, trade date, "
                "transaction type (Purchase/Sale), amount range, and filing date. "
                "Also returns a signal (BULLISH if net purchases > sales, BEARISH otherwise) "
                "and a political_alpha_score.\n\n"
                "Regulatory note: Congressional trades are disclosed with a 45-day lag. "
                "Recent purchases may signal upcoming regulatory favours or sector legislation. "
                "Use as an early indicator of political tailwinds or headwinds."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol."
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 22. INSIDER FLOW ──────────────────────────────────────────────
        types.Tool(
            name="get_insider_flow",
            description=(
                "Analyze insider buying and selling activity from SEC Form 4 filings (via yfinance).\n\n"
                "Detects:\n"
                "- Net insider buy/sell pressure (dollar-weighted)\n"
                "- Cluster exit signal: multiple insiders selling in the same 90-day window\n"
                "- 10b5-1 plan adoptions (pre-planned sales — less informative than discretionary)\n"
                "- Largest single transactions by dollar value\n\n"
                "Returns: net_flow (positive = net buying, negative = net selling), "
                "cluster_exit (bool), plan_adoption (bool), buy_count, sell_count, "
                "total_buy_value, total_sell_value, and signal (BULLISH / BEARISH / NEUTRAL).\n\n"
                "Insider buying is one of the strongest fundamental signals — executives "
                "buy with their own money only when they expect the stock to rise."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol."
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 23. EARNINGS QUALITY ──────────────────────────────────────────
        types.Tool(
            name="get_earnings_quality",
            description=(
                "Institutional earnings quality analysis — detects the gap between reported "
                "earnings and real economic cash generation across 6 signal layers:\n\n"
                "1. FCF Conversion Rate (FCF/Net Income): ≥90% = pristine, <50% = accrual-heavy. "
                "   Low conversion means earnings are paper profits, not cash.\n"
                "2. Sloan's Accruals Ratio: Predicts future earnings disappointments. "
                "   High accruals (>+15%) = earnings likely to reverse. "
                "   One of the most cited forensic accounting signals (Sloan 1996).\n"
                "3. AR Growth vs Revenue Growth divergence: AR growing faster than revenue "
                "   means customers are paying slower — classic revenue recognition red flag "
                "   used by every short-selling fund.\n"
                "4. EPS Surprise Magnitude & Trend: Consistent large beats predict continued "
                "   outperformance (Post-Earnings Announcement Drift). Scores both magnitude "
                "   and whether the trend is improving or deteriorating.\n"
                "5. SBC as % of FCF: Stock-based compensation is a real cost that non-GAAP "
                "   earnings hide. SBC/FCF >75% means the company isn't really generating "
                "   free cash for equity holders.\n"
                "6. Share Dilution Rate: Net equity issuance each year dilutes per-share value. "
                "   Negative (buybacks) = accretive, >3% issuance = meaningful headwind.\n\n"
                "Returns: overall_score (-1 to +1), signal (HIGH QUALITY → LOW QUALITY), "
                "per-layer scores, and actionable quality_flags. "
                "Use before any buy decision to verify reported earnings are real."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker symbol."}
                },
                "required": ["ticker"]
            }
        ),

        # ── 24. CAPITAL EFFICIENCY ────────────────────────────────────────
        types.Tool(
            name="get_capital_efficiency",
            description=(
                "Capital efficiency and allocation analysis across three dimensions:\n\n"
                "1. Working Capital (Cash Conversion Cycle):\n"
                "   DSO (Days Sales Outstanding) — how fast customers pay. Rising DSO = concern.\n"
                "   DIO (Days Inventory Outstanding) — inventory efficiency.\n"
                "   DPO (Days Payable Outstanding) — how long the company takes to pay suppliers.\n"
                "   CCC = DSO + DIO - DPO. Lower is better. YoY improvement is bullish.\n\n"
                "2. Capex Intensity:\n"
                "   Capex/Revenue: <3% = asset-light, 3-8% = moderate, >8% = capital-intensive.\n"
                "   Capex/D&A: <0.8 = harvesting assets (underinvesting), >1.2 = growth mode.\n"
                "   Estimates maintenance vs. growth capex split.\n\n"
                "3. Capital Return & Leverage:\n"
                "   Buyback Yield + Dividend Yield = Total Shareholder Yield.\n"
                "   Net Debt/EBITDA (surfaced as standalone metric).\n"
                "   Net Debt trajectory YoY — direction of leverage change.\n\n"
                "Returns: per-dimension metrics, quality_flags, overall_score (-1 to +1). "
                "Use to evaluate capital allocation quality and whether management "
                "is creating or destroying value through investment and financing decisions."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker symbol."}
                },
                "required": ["ticker"]
            }
        ),

        # ── 25. ENHANCED TECHNICAL ────────────────────────────────────────
        types.Tool(
            name="get_technical_enhanced",
            description=(
                "Institutional momentum and market-structure signals beyond standard indicators:\n\n"
                "1. Relative Strength vs SPY (O'Neil RS Rating): "
                "   Stock return / SPY return for 1m/3m/6m/12m. Top-quintile RS stocks "
                "   outperform by 2-5%/year (Jegadeesh & Titman). Composite weighted 10/20/30/40%.\n\n"
                "2. Multi-Period Price ROC (1m/3m/6m/12m): The classic momentum factor. "
                "   momentum_12_1 = 12m minus 1m return = canonical cross-sectional momentum "
                "   used by every quant fund (AQR, Dimensional, Man AHL).\n\n"
                "3. 52-Week High Proximity: Stocks within 3% of 52-week high have strong "
                "   breakout follow-through. Stocks at 52-week lows may indicate structural problems.\n\n"
                "4. VWAP (90-day + YTD): Institutional execution benchmark. "
                "   Price above VWAP = institutional positions in profit → holders less likely to sell. "
                "   Price below VWAP = institutional positions at a loss → overhead supply risk.\n\n"
                "5. Short Interest + Days to Cover: DTC >10 days with improving fundamentals "
                "   = potential short squeeze. Rising short interest with weak fundamentals = bearish.\n\n"
                "6. Options-Implied Expected Move: ATM straddle / price. "
                "   How much the market expects the stock to move — use to size positions around events.\n\n"
                "7. Volatility Skew (Put Skew): OTM put IV minus ATM IV. "
                "   Steep negative skew = institutional fear/hedging demand. More sensitive than VIX.\n\n"
                "Returns: per-signal metrics, overall_score, signal (BULLISH MOMENTUM → BEARISH MOMENTUM)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker symbol."},
                    "period": {
                        "type": "string",
                        "description": "Historical lookback period. Default '1y'.",
                        "default": "1y"
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 26. CREDIT CONDITIONS ─────────────────────────────────────────
        types.Tool(
            name="get_credit_conditions",
            description=(
                "Cross-asset credit market signals for equity risk assessment. "
                "Credit markets price in risk BEFORE equities — this is the leading indicator "
                "layer that macro hedge funds (Bridgewater, Tudor, Millennium) monitor daily.\n\n"
                "Signals derived from bond ETF market data (no API keys needed):\n\n"
                "1. HY Credit Spread (HYG vs IEF): High-yield spreads widening = credit stress "
                "   ahead. HY typically leads equity selloffs by 2-4 weeks. Z-score shows "
                "   how extreme current conditions are vs. the past 6 months.\n\n"
                "2. IG Credit Spread (LQD vs IEF): Investment-grade spreads widening = "
                "   systemic risk growing. Tighter = financial conditions easing.\n\n"
                "3. Real Interest Rates (TIP vs IEF): When real rates rise (IEF outperforms TIP), "
                "   equity multiples compress. This was the mechanism behind the 2022 tech selloff. "
                "   The system tracks nominal rates already — this adds the real rate dimension.\n\n"
                "4. HYG vs SPY divergence: When HYG underperforms SPY by >3% over 1 month, "
                "   equities historically catch down to credit within weeks.\n\n"
                "Returns: credit_score (-1 stress to +1 easing), financial_conditions_signal "
                "(EASING/NEUTRAL/TIGHTENING/STRESS), per-spread metrics with z-scores, "
                "and 2-4 actionable equity_implications. "
                "Run this before any large position — if credit says STRESS, reduce size."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
                "required": []
            }
        ),

        # ── 27. PORTFOLIO RISK ────────────────────────────────────────────
        types.Tool(
            name="get_portfolio_risk",
            description=(
                "Portfolio-level risk analytics — what individual stock analysis misses.\n\n"
                "1. Factor Exposures (Barra-lite): Score the stock on 5 institutional factors:\n"
                "   Value (0-100), Momentum (0-100), Quality (0-100), Low-Volatility (0-100), "
                "   Growth (0-100). Identifies which factor the stock is a bet on — critical "
                "   for avoiding unintended factor concentration.\n\n"
                "2. Rolling Alpha & Beta vs SPY (252-day):\n"
                "   Jensen's Alpha (annualized): excess return above what CAPM predicts.\n"
                "   Beta: market sensitivity.\n"
                "   Information Ratio = Alpha / Tracking Error — the standard measure of skill.\n\n"
                "3. Correlation to Portfolio Holdings: Checks correlation of this stock against "
                "   your existing positions. Flags if any correlation >0.75 — adding a highly "
                "   correlated position concentrates risk rather than diversifying it.\n\n"
                "4. Beta-Adjusted Position Sizing: Sizes the position so it contributes 1/10th "
                "   of target portfolio beta — the correct institutional approach vs. fixed-dollar sizing.\n\n"
                "Returns: factor scores, benchmark metrics, correlation warnings, "
                "beta-adjusted share count, and quality_flags. "
                "Use before adding any new position to an existing portfolio."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker symbol."},
                    "account_size": {
                        "type": "number",
                        "description": "Total portfolio size in USD. Default: NetLiq from the last IBKR read (ibkr_sync), else 100000.",
                    },
                    "target_beta": {
                        "type": "number",
                        "description": "Target portfolio beta (e.g. 1.0 = market-neutral). Default 1.0.",
                        "default": 1.0
                    }
                },
                "required": ["ticker"]
            }
        ),

        # ── 28. SECTOR-SPECIFIC METRICS ───────────────────────────────────
        types.Tool(
            name="get_sector_metrics",
            description=(
                "Sector-specific financial metrics that standard equity analysis misses. "
                "Standard P/E and EV/EBITDA are wrong or misleading for certain sectors — "
                "this module auto-detects the sector and applies the correct framework:\n\n"
                "REITs (Real Estate):\n"
                "  FFO (Funds From Operations) = Net Income + D&A - Property Gains\n"
                "  AFFO = FFO - Recurring Capex. P/FFO and P/AFFO are the required multiples.\n"
                "  P/E is meaningless for REITs due to non-cash depreciation charges.\n\n"
                "Banks / Financial Services:\n"
                "  Net Interest Margin (NIM proxy): NII / Avg Assets — the primary profitability driver.\n"
                "  Efficiency Ratio: OpEx / Revenue — <55% = well-run bank.\n\n"
                "SaaS / Software:\n"
                "  Rule of 40: Revenue Growth % + FCF Margin % ≥ 40 = healthy SaaS business.\n"
                "  SBC-adjusted FCF Margin: strips out non-GAAP flattery.\n"
                "  R&D Intensity: R&D / Revenue — is the company investing in moat or milking it?\n\n"
                "Consumer / Retail:\n"
                "  Gross Margin Trend: pricing power vs. cost pressure over time.\n"
                "  Revenue per Employee: operational productivity benchmark.\n\n"
                "All Sectors (Universal):\n"
                "  EV/Revenue: correctly scored (was fetched but never scored in base system).\n"
                "  EV/EBIT: more conservative than EV/EBITDA for asset-heavy businesses.\n"
                "  Total Shareholder Yield: dividend + buyback yield combined.\n\n"
                "Returns: applicable_module (which sector framework was used), "
                "universal metrics, sector-specific metrics, overall_score, and quality_flags."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker symbol."}
                },
                "required": ["ticker"]
            }
        ),

        # ── BACKTEST & TRACK RECORD ───────────────────────────────────────
        types.Tool(
            name="backtest_signal",
            description=(
                "Run a POINT-IN-TIME walk-forward backtest of the technical signal for "
                "a ticker and compare it to buy-and-hold. For each rebalance date the "
                "real TechnicalAnalyzer is fed only prior price data (no look-ahead), a "
                "position is taken, and the realised forward return is measured.\n\n"
                "Returns strategy vs benchmark total return, CAGR, annualised Sharpe, max "
                "drawdown, plus signal-quality metrics: hit-rate and Information Coefficient "
                "(Spearman of score vs forward return). Use this to answer 'does the signal "
                "actually predict returns?'. NOTE: only the technical pillar is backtested — "
                "yfinance has no point-in-time fundamentals."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker symbol."},
                    "start": {"type": "string", "description": "First decision date, ISO YYYY-MM-DD."},
                    "end": {"type": "string", "description": "Last decision date, ISO YYYY-MM-DD."},
                    "rebalance_days": {"type": "integer", "description": "Trading days between decisions. Default 21 (~monthly).", "default": 21},
                    "long_threshold": {"type": "number", "description": "Go long when score >= this. Default 0.2.", "default": 0.2},
                    "allow_short": {"type": "boolean", "description": "Allow short positions on bearish scores. Default false.", "default": False},
                    "scaled": {"type": "boolean", "description": "Scale position by score magnitude instead of binary. Default false.", "default": False},
                    "record": {"type": "boolean", "description": "Persist each period's signal to the recommendations store. Default false.", "default": False}
                },
                "required": ["ticker"]
            }
        ),

        types.Tool(
            name="get_recommendation_performance",
            description=(
                "Resolve matured recommendation outcomes (realised forward returns at "
                "1w/1m/3m/6m) and return an aggregated performance report: per-action "
                "hit-rate and mean return, plus the Information Coefficient at each horizon. "
                "This is the live track-record of recommendations recorded by the app / "
                "backtester — the evidence loop for whether the model has predictive edge."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "resolve": {"type": "boolean", "description": "Fetch prices and resolve any newly-matured outcomes first. Default true.", "default": True}
                },
                "required": []
            }
        ),

        types.Tool(
            name="list_recommendations",
            description=(
                "List stored recommendations (ticker, as-of date, action, composite score, "
                "price at recommendation). Optionally filter by source ('app' for live UI "
                "verdicts, 'backtest' for backtester-generated signals)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "Optional source filter: 'app' or 'backtest'."}
                },
                "required": []
            }
        ),

        # ── 26. EVALUATE EXIT ────────────────────────────────────────────
        types.Tool(
            name="evaluate_exit",
            description=(
                "Run a complete sell-discipline evaluation for a held position. "
                "Computes dynamic trailing stop, checks time stop, evaluates earnings "
                "proximity risk, runs 'Would I Buy Today?' re-scoring (technical + "
                "fundamental), detects thesis degradation, checks smart-money signals "
                "(insider sales, analyst downgrades), and synthesizes into a single "
                "actionable signal: SELL_NOW, TIGHTEN_STOP, HOLD, or ADD_ON_STRENGTH.\n\n"
                "Returns: signal, confidence, new stop price, degradation flags, "
                "strength flags, thesis status, and detailed reasoning. This is the "
                "primary tool for deciding whether to hold or exit a position."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker symbol (e.g. 'AAPL')"},
                    "entry_price": {"type": "number", "description": "Price at which the position was entered"},
                    "entry_date": {"type": "string", "description": "Date position was opened (ISO format YYYY-MM-DD)"},
                    "quantity": {"type": "number", "description": "Number of shares held. Default 1.", "default": 1},
                    "target_price": {"type": "number", "description": "Price target for the position (optional)"},
                    "max_hold_days": {"type": "integer", "description": "Maximum holding period in days before time-stop triggers. Default 365.", "default": 365},
                    "entry_score": {"type": "number", "description": "Composite score at time of entry (0-1). Used for 'Would I Buy Today?' comparison."},
                    "current_stop": {"type": "number", "description": "Current stop-loss price if already set (stop only ratchets up)."},
                    "account_size": {"type": "number", "description": "Portfolio size in USD. Default: NetLiq from the last IBKR read (ibkr_sync), else 100000."},
                },
                "required": ["ticker", "entry_price", "entry_date"]
            }
        ),

        # ── 27. PORTFOLIO EXIT SCAN ──────────────────────────────────────
        types.Tool(
            name="portfolio_exit_scan",
            description=(
                "Batch-evaluate all positions in a portfolio for exit signals. "
                "For each position, runs the full evaluate_exit analysis and returns "
                "a ranked list sorted by urgency (SELL_NOW first, then TIGHTEN_STOP, etc.).\n\n"
                "Input is a list of position objects, each with ticker, entry_price, "
                "entry_date, and optional target_price/max_hold_days/entry_score/current_stop.\n\n"
                "Use this for a daily portfolio health check — identifies which positions "
                "need immediate attention vs which are fine to hold."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "positions": {
                        "type": "array",
                        "description": "Array of position objects to evaluate",
                        "items": {
                            "type": "object",
                            "properties": {
                                "ticker": {"type": "string"},
                                "entry_price": {"type": "number"},
                                "entry_date": {"type": "string"},
                                "quantity": {"type": "number"},
                                "target_price": {"type": "number"},
                                "max_hold_days": {"type": "integer"},
                                "entry_score": {"type": "number"},
                                "current_stop": {"type": "number"},
                            },
                            "required": ["ticker", "entry_price", "entry_date"]
                        }
                    },
                    "account_size": {"type": "number", "description": "Portfolio size in USD. Default: NetLiq from the last IBKR read (ibkr_sync), else 100000."},
                },
                "required": ["positions"]
            }
        ),

        # ── 28. TRACK POSITION ───────────────────────────────────────────
        types.Tool(
            name="track_position",
            description=(
                "Register a new position for ongoing exit management tracking. "
                "Stores entry details, thesis, initial stop, and composite score "
                "so future evaluate_exit calls can detect degradation over time.\n\n"
                "Once tracked, use evaluate_exit or portfolio_exit_scan to get "
                "dynamic sell signals. Use get_tracked_positions to list all "
                "currently tracked positions."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker symbol"},
                    "entry_price": {"type": "number", "description": "Entry price"},
                    "entry_date": {"type": "string", "description": "Entry date (ISO YYYY-MM-DD)"},
                    "quantity": {"type": "number", "description": "Shares held", "default": 1},
                    "target_price": {"type": "number", "description": "Price target"},
                    "entry_score": {"type": "number", "description": "Composite score at entry (0-1)"},
                    "entry_reason": {"type": "string", "description": "Why you entered this position"},
                    "max_hold_days": {"type": "integer", "description": "Time stop in days", "default": 365},
                },
                "required": ["ticker", "entry_price", "entry_date"]
            }
        ),

        # ── 29. GET TRACKED POSITIONS ────────────────────────────────────
        types.Tool(
            name="get_tracked_positions",
            description=(
                "List all currently tracked open positions with their entry details, "
                "current stop levels, and last evaluation scores."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
                "required": []
            }
        ),

        # ── 30. POSITION MONITOR SCAN ───────────────────────────────────────
        types.Tool(
            name="run_position_monitor",
            description=(
                "Run a comprehensive position health scan covering 7 dimensions:\n"
                "1. Trailing stop breaches (dynamic ATR-based stops)\n"
                "2. Correlation contagion (tighten correlated positions)\n"
                "3. News-driven sell signals (bearish news surge detection)\n"
                "4. Earnings proximity alerts (7/2/1-day thresholds)\n"
                "5. Analyst downgrade / target-cut detection\n"
                "6. Volume anomalies (unusual selling pressure)\n"
                "7. Commodity macro overlay (copper/oil/DXY/gold regime)\n\n"
                "Returns prioritized alerts sorted by severity (CRITICAL → LOW).\n"
                "Use daily for portfolio health monitoring. CRITICAL alerts require "
                "immediate action; HIGH alerts should be reviewed same day."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "tickers": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional: specific tickers to scan. If omitted, scans all tracked positions.",
                    },
                },
                "required": []
            }
        ),

        # ── 31. COMMODITY MACRO SIGNALS ──────────────────────────────────────
        types.Tool(
            name="get_commodity_signals",
            description=(
                "Commodity-based leading macro indicators for equity positioning.\n\n"
                "Signals: Dr. Copper (industrial expansion/contraction), Crude Oil "
                "(regime: goldilocks/elevated/stress), USD Index (DXY — headwind/tailwind "
                "for multinationals), Gold (risk-off gauge).\n\n"
                "Returns composite score, regime classification, per-commodity metrics, "
                "and specific equity implications for the portfolio."
            ),
            inputSchema={"type": "object", "properties": {}, "required": []}
        ),

        # ── 32. SIGNAL TRACK RECORD ─────────────────────────────────────────
        types.Tool(
            name="get_signal_stats",
            description=(
                "Retrieve signal quality statistics — how accurate are the system's "
                "SELL_NOW, TIGHTEN_STOP, and other alerts historically?\n\n"
                "Returns: total signals fired, resolved outcomes, sell accuracy rate, "
                "average outcome by signal type. Use to calibrate trust in the system."
            ),
            inputSchema={"type": "object", "properties": {}, "required": []}
        ),

        # ── 33. PARTIAL EXIT ─────────────────────────────────────────────────
        types.Tool(
            name="partial_exit",
            description=(
                "Record a partial position trim. Reduces share count without closing "
                "the position. Logs the event with realized P&L for the sold portion."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker"},
                    "shares_sold": {"type": "number", "description": "Number of shares sold"},
                    "exit_price": {"type": "number", "description": "Price at which shares were sold"},
                    "reason": {"type": "string", "description": "Reason for trim (e.g. 'stop triggered', 'rebalance')"},
                },
                "required": ["ticker", "shares_sold", "exit_price"]
            }
        ),

        # ── 34. DETECT SPLITS ────────────────────────────────────────────────
        types.Tool(
            name="detect_splits",
            description=(
                "Check all open positions for recent stock splits and auto-adjust "
                "entry prices, quantities, and stop levels. Run periodically to keep "
                "position data accurate after corporate actions."
            ),
            inputSchema={"type": "object", "properties": {}, "required": []}
        ),

        # ── 35. SYNC IBKR POSITIONS ─────────────────────────────────────────
        types.Tool(
            name="sync_ibkr_positions",
            description=(
                "READ-ONLY connect to IBKR TWS/Gateway (readonly=True; never places, "
                "modifies or cancels orders). Reads positions, NetLiq and open orders, "
                "saves the snapshot (portfolio/ibkr_snapshot.json), upserts the local "
                "positions table (avg cost + quantity; closes what's gone) and writes "
                "broker cost onto the regime triggers. NetLiq becomes the default "
                "account_size for sizing. Requires TWS running with the API enabled "
                "(env IBKR_HOST / IBKR_PORT, default 127.0.0.1:7497)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "dry_run": {"type": "boolean", "description": "Show changes without writing. Default false.", "default": False},
                },
                "required": []
            }
        ),

        # ══ PHASE 2 — DISCIPLINED REGIME MODULE ══════════════════════════════
        # ── 36. REGIME CHECK ────────────────────────────────────────────────
        types.Tool(
            name="regime_check",
            description=(
                "Phase-2 disciplined-regime scan. Pulls LIVE prices for every held "
                "position and classifies each against its PRE-COMMITTED trigger levels "
                "(hard stop / add zone / trim target). Returns ranked alerts (exit > "
                "tighten > trim > add > hold) so you act on rules, not emotion.\n\n"
                "This is the daily glance tool — the automated version of walking the "
                "trigger table. Unlike evaluate_exit (which re-scores one position from "
                "scratch), this checks all positions against the levels you already "
                "decided on the weekend. Use it every market morning."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "holdings": {
                        "type": "object",
                        "description": "Optional {ticker: quantity} map to weight alerts. If omitted, scans all tickers with a defined trigger.",
                        "additionalProperties": {"type": "number"},
                    },
                },
                "required": []
            }
        ),

        # ── 37. EVALUATE THESIS BREAK ────────────────────────────────────────
        types.Tool(
            name="evaluate_thesis_break",
            description=(
                "Exit test. A price at or below the hard stop exits on its own (a stop "
                "is a stop — Minervini p43). Otherwise the 2-of-N thesis-break test on "
                "fundamentals: exit when 2+ of — fundamental score negative 2+ runs, "
                "Altman distress AND Piotroski<=3, catalyst invalidated. Converts a weak HOLD into a "
                "disciplined EXIT/HOLD verdict. Pair with get_quality_scores to source "
                "the Altman/Piotroski inputs (e.g. BABA: Altman 1.59, Piotroski 3)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Ticker symbol"},
                    "fundamental_negative_runs": {"type": "integer", "description": "Consecutive runs the fundamental score has been negative. Default 0.", "default": 0},
                    "altman_z": {"type": "number", "description": "Altman Z-Score (distress if <=1.81)"},
                    "piotroski": {"type": "integer", "description": "Piotroski F-Score 0-9 (weak if <=3)"},
                    "catalyst_invalidated": {"type": "boolean", "description": "Structural thesis catalyst invalidated? Default false.", "default": False},
                    "price": {"type": "number", "description": "Current price, to test against the hard stop"},
                },
                "required": ["ticker"]
            }
        ),

        # ── 38. WEEKEND PREP ─────────────────────────────────────────────────
        types.Tool(
            name="weekend_prep",
            description=(
                "Generate the 4-pass professional weekend routine (review the week, "
                "map catalysts, form if-then scenarios, check positioning) combined "
                "with the CURRENT live regime alerts and the confirmed macro/earnings "
                "calendar (FOMC dates, CPI, Oracle/Adobe). The Sat/Sun preparation "
                "ritual, wired to your actual book. Returns a structured checklist plus "
                "the reading stack."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "now_iso": {"type": "string", "description": "Current datetime ISO (optional; for deterministic output)"},
                },
                "required": []
            }
        ),

        # ── 39. UPDATE TRIGGER ───────────────────────────────────────────────
        types.Tool(
            name="update_trigger",
            description=(
                "Weekend-only edit of a pre-committed trigger line (hard stop / add "
                "zone / trim / checkpoint). Records a full audit-trail entry (before, "
                "after, reason) enforcing the 'change levels calm on the weekend, never "
                "intraday' discipline rule. Use after a fresh assessment shifts a thesis."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Ticker symbol"},
                    "hard_stop": {"type": "number", "description": "New hard-stop (exit) price"},
                    "add_lo": {"type": "number", "description": "New add-zone lower bound"},
                    "add_hi": {"type": "number", "description": "New add-zone upper bound"},
                    "trim": {"type": "number", "description": "New trim/take-profit target"},
                    "checkpoint": {"type": "string", "description": "New thesis checkpoint note"},
                    "reason": {"type": "string", "description": "Why the level changed (recorded in audit trail)"},
                    "now_iso": {"type": "string", "description": "Current datetime ISO (optional)"},
                },
                "required": ["ticker"]
            }
        ),

        # ── 40. GET REGIME RULES ─────────────────────────────────────────────
        types.Tool(
            name="get_regime_rules",
            description=(
                "Return the disciplined-regime constitution: the discipline rules "
                "(Minervini's risk rules since 2026-10-29), "
                "the position-bucket map (core compounder / high-conviction cyclical / "
                "turnaround / watch-trim / tracker), and the thesis-break definition. "
                "The rules that bind every action. Read this before acting on any signal."
            ),
            inputSchema={"type": "object", "properties": {}, "required": []}
        ),

        # ── 40a. BOOK RULES CHECK ────────────────────────────────────────────
        types.Tool(
            name="book_rules_check",
            description=(
                "Every IBKR holding against Minervini's risk rules (Think & Trade Like "
                "a Champion; adopted 2026-10-29). Per position: weight, cushion vs cost, "
                "plan stop (existing stop if <=10% below cost, else max(cost-2xATR, "
                "cost x 0.90); breakeven once up 3x the risk), loss at the stop as % of "
                "NetLiq (cap 2.5%), next earnings, broker stop orders vs the plan. Flags "
                "by level — act: STOP_HIT, RISK_CAP, EARNINGS_NO_CUSHION (5%+ position "
                "within 7d of a report with <10% cushion), STOP_QTY_EXCEEDS_HOLDING; "
                "plan: STOP_OUTSIDE_LIMIT, NO_PLAN, NO_BROKER_STOP, BROKER_STOP_LOOSER; "
                "size: WIDE_SWING; info. Worst first. Decision support only — reads the "
                "broker, never trades."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "refresh": {"type": "boolean", "description": "Take a fresh read-only IBKR snapshot first (needs TWS). Default false: use the last saved snapshot.", "default": False},
                },
                "required": []
            }
        ),

        # ── 40b. ENTRY SCAN — ADD TO BOOK ────────────────────────────────────
        types.Tool(
            name="scan_add_to_book",
            description=(
                "Portfolio-level ENTRY scan for names you ALREADY own. Pulls live "
                "prices (via regime_check) and ranks each holding by proximity to its "
                "PRE-COMMITTED add-zone (add_lo/add_hi from the regime book): IN_ZONE "
                "> AT_EDGE (<=5% above) > APPROACHING (<=max_dist above). Names further "
                "above their zone are dropped. Each candidate is tagged with an "
                "earnings-proximity gate (BLOCKED/CAUTION) so you never enter into an "
                "unknown print. CHEAP — no deep analysis. Answers 'add to what I hold?', "
                "not 'is the thesis intact' (use evaluate_thesis_break / analyze_stock "
                "for that). Only names with a defined add-zone appear."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "tickers": {
                        "type": "array", "items": {"type": "string"},
                        "description": "Holdings to scan. If omitted, uses PORTFOLIO_TICKERS env.",
                    },
                    "check_earnings": {
                        "type": "boolean", "default": True,
                        "description": "Tag candidates with the earnings-proximity gate (one network call per candidate). Default true.",
                    },
                    "max_dist": {
                        "type": "number", "default": 0.15,
                        "description": "Drop names whose price is more than this fraction above the add-zone top (0.15 = 15%). Default 0.15.",
                    },
                },
                "required": []
            }
        ),

        # ── 40c. ENTRY SCAN — NEW NAMES ──────────────────────────────────────
        types.Tool(
            name="scan_new_names",
            description=(
                "Portfolio-level DISCOVERY scan for FRESH names you do NOT own. Runs the "
                "sector screener across the sectors your book is exposed to (auto-resolved "
                "from holdings) or explicit sectors, strips out anything already held, and "
                "returns candidates ranked by the screener's 0-100 quality score (ROE, "
                "ROIC, P/E, PEG, debt, growth, margins + analyst rating). HEAVIER — fetches "
                "sector leaders + fundamentals live. Quality/valuation snapshot only, NOT a "
                "timing call: run analyze_stock (full stack + entry gate) before acting."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "tickers": {
                        "type": "array", "items": {"type": "string"},
                        "description": "Current holdings to exclude. If omitted, uses PORTFOLIO_TICKERS env.",
                    },
                    "sectors": {
                        "type": "array", "items": {"type": "string"},
                        "description": "GICS sectors to scan (e.g. ['Technology','Healthcare']). If omitted, auto-resolves the sectors the book is exposed to.",
                    },
                    "max_per_sector": {
                        "type": "integer", "default": 25,
                        "description": "Candidate depth evaluated per sector. Default 25.",
                    },
                    "top_n": {
                        "type": "integer", "default": 15,
                        "description": "Max fresh names to return. Default 15.",
                    },
                },
                "required": []
            }
        ),

        # ── 40d. PRE-MARKET BRIEF ────────────────────────────────────────────
        types.Tool(
            name="premarket_brief",
            description=(
                "The market-OPEN read the plain regime scan doesn't give you. Layers "
                "OVERNIGHT/early signals on the price scan: (1) TAPE — index futures "
                "(ES/NQ) + VIX, is the market set up up/down/calm; (2) GAPS — each "
                "holding's live/pre-market quote vs prior close, flagging gaps that push "
                "price INTO or THROUGH a pre-committed trigger (hard-stop/add-zone/trim); "
                "(3) NEWS — overnight headlines filtered to the book AND its supply-graph "
                "neighbours, so a supplier/customer story (e.g. TSMC) reads through to the "
                "holding it affects (NVDA/AAPL); (4) SENTIMENT — Claude-scored sentiment "
                "on names that are moving or in the news. Deterministic tape/gaps/relevance; "
                "the LLM only scores fetched headlines, never invents levels. Run it before "
                "the open. Not investment advice."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "tickers": {
                        "type": "array", "items": {"type": "string"},
                        "description": "Holdings to brief. If omitted, uses PORTFOLIO_TICKERS env.",
                    },
                    "with_sentiment": {
                        "type": "boolean", "default": True,
                        "description": "Run Claude sentiment on movers/in-news names (uses LLM). Default true.",
                    },
                    "per_feed": {
                        "type": "integer", "default": 4,
                        "description": "Headlines kept per news source. Default 4.",
                    },
                },
                "required": []
            }
        ),

        # ── 41. MARKET READING (article aggregator) ──────────────────────────
        types.Tool(
            name="get_market_reading",
            description=(
                "Aggregate the curated reading stack into one holdings-filtered news "
                "digest. Pulls FREE RSS (Reuters, Yahoo, MarketWatch, CNBC, FT "
                "Alphaville/Unhedged, SemiAnalysis, Stratechery free, Fed press, The "
                "Economist) plus any SANCTIONED subscription member-feeds configured in "
                ".env. Ranks headlines by relevance to your holdings + macro keywords "
                "(Fed/CPI/oil/HBM/chips). Paywalled full-text is never scraped.\n\n"
                "Use for a fast 'what's moving my names' scan; also folded into "
                "weekend_prep automatically."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "tickers": {"type": "array", "items": {"type": "string"},
                                "description": "Holdings to prioritize. Defaults to the regime universe."},
                    "per_feed": {"type": "integer", "description": "Max items kept per source. Default 4.", "default": 4},
                    "include": {"type": "array", "items": {"type": "string"},
                                "description": "Optional feed keys to restrict to (see list_reading_sources)."},
                },
                "required": []
            }
        ),

        # ── 42. LIST READING SOURCES ─────────────────────────────────────────
        types.Tool(
            name="list_reading_sources",
            description=(
                "List all configured reading feeds — the free RSS sources and the "
                "subscription slots (showing which are configured vs unset) with the "
                ".env variable and instructions to add a sanctioned member-feed URL. "
                "Use to see coverage and how to wire in a paid subscription you hold."
            ),
            inputSchema={"type": "object", "properties": {}, "required": []}
        ),

        # ── 43. SCAN FINANCE INBOX ───────────────────────────────────────────
        types.Tool(
            name="scan_finance_inbox",
            description=(
                "Scan the user's Gmail (READ-ONLY) for finance-related email — "
                "Bloomberg, The Economist, Interactive Brokers, Stratechery, broker "
                "alerts, earnings/market/Fed/CPI subjects — and rank by relevance to "
                "holdings. Returns top senders, holdings-relevant messages (with "
                "keyword matches), and recent items. Metadata + snippet only; never "
                "sends, deletes, or modifies mail. Complements get_market_reading "
                "(RSS) with what's already landing in the inbox."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "days": {"type": "integer", "description": "Look-back window in days. Default 14.", "default": 14},
                    "max_results": {"type": "integer", "description": "Max messages to scan. Default 40.", "default": 40},
                    "tickers": {"type": "array", "items": {"type": "string"},
                                "description": "Holdings to prioritize. Defaults to the regime universe."},
                },
                "required": []
            }
        ),

        # ── 44. REFDATA SNAPSHOT (composable market-data service) ────────────
        types.Tool(
            name="get_refdata_snapshot",
            description=(
                "Composable 'refdata' service: a single per-ticker snapshot that "
                "blends AUDITED SEC EDGAR fundamentals (revenue, net income, equity, "
                "assets — from the latest 10-K/20-F) with yfinance market data "
                "(price, market cap, multiples, beta). Every field is tagged with its "
                "source (sec_edgar vs yfinance) so you know which numbers are audited. "
                "This is the source-agnostic data floor the other tools compose over — "
                "prefer it when you want official filing numbers, not scraped estimates."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker, e.g. AAPL."},
                    "fields": {"type": "array", "items": {"type": "string"},
                               "description": "Optional subset of canonical fields to resolve. "
                                              "Omit for the full blended snapshot."},
                },
                "required": ["ticker"]
            }
        ),

        # ── 45. MACRO SERIES (FRED 'ECO' seam) ───────────────────────────────
        types.Tool(
            name="get_macro_data",
            description=(
                "Composable macro service: latest values + recent history for key "
                "economic series from FRED — CPI, core CPI, Fed Funds, 2Y/10Y "
                "Treasury yields, real yields, high-yield credit spread (OAS), "
                "unemployment, payrolls, WTI crude. The 'ECO' equivalent for the "
                "regime calendar. Uses the official FRED API when FRED_API_KEY is set "
                "(reliable), else best-effort CSV. Series keys: cpi, core_cpi, "
                "fed_funds, ust_2y, ust_10y, real_10y, hy_oas, unemployment, "
                "payrolls, wti."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "series": {"type": "array", "items": {"type": "string"},
                               "description": "Canonical macro keys. Omit for all."},
                    "lookback": {"type": "integer",
                                 "description": "Recent observations per series. Default 12.",
                                 "default": 12},
                },
                "required": []
            }
        ),

        # ── 46. FIELD REGISTRY (the 'apiflds' equivalent) ────────────────────
        types.Tool(
            name="list_data_fields",
            description=(
                "Discovery tool for the composable data layer — the 'apiflds' "
                "equivalent. Lists every canonical field the refdata service "
                "resolves (label, category, source priority) plus the macro series "
                "catalog. Use to see what data is queryable and which source backs "
                "each field before composing a snapshot or screen."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "category": {"type": "string",
                                 "description": "Filter: income, balance, cashflow, or market."},
                },
                "required": []
            }
        ),

        # ── 47. INTELLIGENCE NOTE (Bloomberg-Intelligence-style research) ─────
        types.Tool(
            name="generate_intelligence_note",
            description=(
                "Produce a Bloomberg-Intelligence-style research NOTE for a ticker "
                "— not a buy/sell verdict, but a written analyst note. Orchestrates "
                "audited SEC EDGAR refdata (Phase A), the Piotroski/Altman/Beneish "
                "quality scorecard, earnings-quality forensics (accruals, FCF "
                "conversion, SBC, dilution), MD&A deception NLP, peer percentile "
                "positioning, and news sentiment; then synthesizes Thesis, Bull/Bear, "
                "a Quality & Forensics read, the sector KPIs that move the name, "
                "Catalysts, and 'what would change my mind'. Uses Claude for the "
                "narrative when ANTHROPIC_API_KEY is set, else a deterministic "
                "template over the same signals. Complements synthesize_investment_"
                "thesis (which gives the 7-pillar verdict)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker, e.g. NVDA."},
                    "account_size": {"type": "number",
                                     "description": "Portfolio size for sizing context. Default: NetLiq from the last IBKR read (ibkr_sync), else 100000."},
                    "use_ai": {"type": "boolean",
                               "description": "Use the configured LLM for narrative (default "
                                              "true). False forces the deterministic template.",
                               "default": True},
                },
                "required": ["ticker"]
            }
        ),

        # ── 48. LLM PROVIDER STATUS (engine-agnostic diagnostics) ────────────
        types.Tool(
            name="get_llm_provider_status",
            description=(
                "Show which LLM engine the synthesis layer will use and how it was "
                "resolved — the research note is engine-agnostic (Anthropic, OpenAI, "
                "or any OpenAI-compatible local/third-party endpoint via OPENAI_BASE_URL). "
                "Reports the active provider/model, whether it came from LLM_PROVIDER or "
                "auto-detect, and which keys are present (never the key values). If none "
                "is configured, synthesis falls back to deterministic templates."
            ),
            inputSchema={"type": "object", "properties": {}, "required": []}
        ),

        # ── 49. SUPPLY-CHAIN READ-THROUGH (the 'SPLC' seam) ──────────────────
        types.Tool(
            name="supply_chain_read_through",
            description=(
                "Bloomberg-SPLC-style supply-chain read-through: given a signal on "
                "one company (direction + what's driving it), propagate it across "
                "its value chain — suppliers (upstream), customers (downstream), and "
                "competitors — and flag which touched names are in your book. "
                "Correctly disambiguates the driver: a DEMAND miss reads through "
                "negative to the whole chain, but a subject PRICE hike reads through "
                "NEGATIVE to customers (input-cost) while neutral upstream. Uses a "
                "curated seed graph focused on the AI-capex/semiconductor/mega-cap "
                "chain (transparent about coverage — absence of an edge means 'not "
                "modeled', not 'no relationship'). Narrative via the configured LLM "
                "when available, else a deterministic template."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Subject ticker the signal hit, e.g. NVDA."},
                    "direction": {"type": "string",
                                  "description": "Sign of the shock on the subject: positive|negative "
                                                 "(beat/bull or miss/bear). Default negative.",
                                  "default": "negative"},
                    "driver": {"type": "string",
                               "description": "What's driving it: demand|supply|pricing|idiosyncratic. "
                                              "Disambiguates read-through. Default demand.",
                               "default": "demand"},
                    "portfolio": {"type": "array", "items": {"type": "string"},
                                  "description": "Your holdings (tickers) to flag overlaps. Falls back "
                                                 "to PORTFOLIO_TICKERS env if omitted."},
                    "use_ai": {"type": "boolean",
                               "description": "Use the configured LLM for the narrative (default true).",
                               "default": True},
                },
                "required": ["ticker"]
            }
        ),

        # ── 50. OPENBB SOURCE STATUS (optional gap-filler diagnostics) ───────
        types.Tool(
            name="get_openbb_status",
            description=(
                "Report whether the optional OpenBB data source is installed and "
                "which upstream provider it's configured for. OpenBB is an optional "
                "gap-filler behind the refdata seam (EDGAR audited → yfinance → "
                "OpenBB); when absent the seam simply skips it. Install with "
                "`pip install openbb` and set OPENBB_PROVIDER (fmp|polygon|tiingo|"
                "yfinance|intrinio) to enable broader coverage."
            ),
            inputSchema={"type": "object", "properties": {}, "required": []}
        ),

        # ── 51. OWNERSHIP FLOW (insider Form 4 + institutional 13F) ──────────
        types.Tool(
            name="get_ownership_flow",
            description=(
                "Ownership-flow read from SEC EDGAR: insider open-market activity "
                "(Form 4) + institutional positioning (13F-derived). Parses each "
                "insider's transaction CODES so the signal is honest — only "
                "open-market buys/sells (P/S) drive it; grants, option exercises, "
                "gifts and tax-withholding are tallied separately as non-directional "
                "(a big grant is not a bearish sale). A CLUSTER of insider buys is one "
                "of the few academically robust bullish signals. Also returns 13F-"
                "derived institutional ownership % and top holders. Free (same EDGAR "
                "source as fundamentals); best-effort and cached."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Ticker, e.g. NVDA."},
                    "lookback_days": {"type": "integer",
                                      "description": "Insider lookback window in days (default 180).",
                                      "default": 180},
                },
                "required": ["ticker"]
            }
        ),

        # ── 52. EARNINGS-CALL TRANSCRIPT NLP (management tone) ───────────────
        types.Tool(
            name="analyze_earnings_call",
            description=(
                "Earnings-call transcript NLP — scores management TONE the numbers "
                "can't show. Applies the Loughran-McDonald forensic lexicon "
                "(uncertainty/hedging/sentiment) to the transcript, splits prepared "
                "remarks from Q&A, and measures the tone SHIFT between them (managers "
                "are often more evasive unscripted). With an LLM configured it adds a "
                "synthesis of guidance quality and Q&A red flags via the engine-"
                "agnostic seam. Requires a transcript source: set FMP_API_KEY (free "
                "tier) to enable, else it returns a clear 'not configured' note rather "
                "than failing."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Ticker, e.g. NVDA."},
                    "quarter": {"type": "integer",
                                "description": "Fiscal quarter 1-4 (optional; omit for latest)."},
                    "year": {"type": "integer",
                             "description": "Fiscal year (optional; omit for latest)."},
                    "use_ai": {"type": "boolean",
                               "description": "Use the configured LLM for the tone synthesis (default true).",
                               "default": True},
                },
                "required": ["ticker"]
            }
        ),

        # ── 53. CROSS-SIGNAL CONTRADICTION DETECTOR (the differentiator) ─────
        types.Tool(
            name="detect_signal_contradictions",
            description=(
                "The headline differentiator: runs the full 11-layer research stack "
                "and surfaces where the signals DISAGREE. Reduces each layer "
                "(quality, forensics, technicals, options, governance, insider flow, "
                "earnings-call tone…) to a directional stance, then fires curated, "
                "analyst-grade TENSIONS when strong signals point opposite ways — "
                "'the tape is bullish but governance is CRITICAL and insiders dumped "
                "$417M', 'the numbers are solid but management's call tone is evasive'. "
                "A Bloomberg terminal shows you 11 panels and makes you spot the "
                "conflict; this spots it for you and tells you what it means. Returns "
                "per-layer stances, severity-ranked contradictions, an alignment "
                "verdict, and a one-line headline. Best-effort; skips layers that "
                "don't resolve."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Ticker, e.g. NVDA."},
                },
                "required": ["ticker"]
            }
        ),

        # ── 54-56. THESIS LEDGER (personalization moat: memory of your reasoning) ──
        types.Tool(
            name="snapshot_thesis",
            description=(
                "Capture the CURRENT thesis for a ticker into your personal ledger — "
                "the per-layer stances, the cross-signal contradictions, and the "
                "alignment verdict, as of today. This is the memory a Bloomberg "
                "terminal can't give you: it records what you believed and why, so "
                "later you can see what changed. Idempotent per day (re-running "
                "overwrites today's snapshot). Run it whenever you review a name; "
                "the value compounds as snapshots accumulate."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Ticker, e.g. NVDA."},
                },
                "required": ["ticker"]
            }
        ),
        types.Tool(
            name="diff_thesis",
            description=(
                "The payoff of the thesis ledger: compare the latest thesis snapshot "
                "against a prior one and surface WHAT CHANGED — stance flips per layer "
                "('the tape flipped bearish→bullish'), tensions that appeared or "
                "resolved ('NEW governance-vs-tape tension'), the alignment-verdict "
                "shift, and the price move between snapshots. Answers 'you were bearish "
                "NVDA governance in January — what changed since?'. Needs at least two "
                "snapshots. Optionally pass 'since' (ISO date) to compare against the "
                "snapshot on/before that date instead of the immediately-prior one."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Ticker, e.g. NVDA."},
                    "since": {"type": "string",
                              "description": "Optional ISO date (YYYY-MM-DD). Compare against the "
                                             "snapshot on/before this date; default is the prior snapshot."},
                    "use_ai": {"type": "boolean",
                               "description": "Narrate the diff via the configured LLM (default true). "
                                              "Falls back to a deterministic summary if no engine.",
                               "default": True},
                },
                "required": ["ticker"]
            }
        ),
        types.Tool(
            name="get_thesis_history",
            description=(
                "List the stored thesis snapshots for a ticker (newest first): date, "
                "price, and alignment verdict at each point. Use it to see how the "
                "reasoning evolved over time, or to find a date to pass to diff_thesis."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Ticker, e.g. NVDA."},
                    "limit": {"type": "integer", "description": "Max snapshots (default 20).",
                              "default": 20},
                },
                "required": ["ticker"]
            }
        ),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# TOOL HANDLERS  (call_tool)
# ─────────────────────────────────────────────────────────────────────────────

@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    try:
        return await asyncio.get_running_loop().run_in_executor(
            None, _dispatch_sync, name, arguments
        )
    except Exception as exc:
        logger.exception("Tool %s raised %s", name, exc)
        return _err(f"{type(exc).__name__}: {exc}")


def _dispatch_sync(name: str, args: dict) -> list[types.TextContent]:
    """Run the tool synchronously (called in thread-pool executor)."""

    # ── helpers ──────────────────────────────────────────────────────────────
    def _fetcher(ticker: str, force_live: bool = False) -> StockDataFetcher:
        # force_live: purge our SQLite/TTL cache first (the fetcher's own
        # force_live only clears yfinance's HTTP cache), then fetch live.
        if force_live:
            _force_live_purge(ticker)
        return StockDataFetcher(ticker.upper().strip(), force_live=force_live)

    # ─────────────────────────────────────────────────────────────────────────

    if name == "get_stock_data":
        ticker = args["ticker"]
        force_live = bool(args.get("force_live", False))
        f = _fetcher(ticker, force_live=force_live)
        data = {
            "ticker": ticker.upper(),
            "company_name": f.get_company_name(),
            "sector": f.get_sector(),
            "industry": f.get_industry(),
            "current_price": f.get_current_price(),
            "market_cap": f.get_market_cap(),
            "fundamental_data": f.get_fundamental_data(),
            "analyst_price_targets": f.get_analyst_price_targets(),
            "recommendations_summary": f.get_recommendations_summary(),
            "upgrades_downgrades": f.get_upgrades_downgrades(10),
            "_freshness": _freshness_meta(ticker),
        }
        return _text(data)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_fundamental_analysis":
        ticker = args["ticker"]
        f = _fetcher(ticker)
        fund_data = f.get_fundamental_data()
        sector = f.get_sector() or ""
        result = FundamentalAnalyzer().analyze(fund_data, sector)
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_technical_analysis":
        ticker = args["ticker"]
        period = args.get("period", "1y")
        f = _fetcher(ticker)
        hist = f.get_history(period=period)
        if hist is None or len(hist) < 20:
            return _err(f"Insufficient price history for {ticker} (period={period}).")
        result = TechnicalAnalyzer().analyze(hist)
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_recommendation":
        ticker = args["ticker"]
        fw = float(args.get("fundamental_weight", 0.5))
        tw = float(args.get("technical_weight", 0.5))
        f = _fetcher(ticker)
        fund_data = f.get_fundamental_data()
        sector = f.get_sector() or ""
        hist = f.get_history(period="1y")
        if hist is None or len(hist) < 20:
            return _err(f"Insufficient history for {ticker}.")
        fund_result = FundamentalAnalyzer().analyze(fund_data, sector)
        tech_result = TechnicalAnalyzer().analyze(hist)
        rec = HolisticRecommendation(
            fundamental=fund_result,
            technical=tech_result,
            fundamental_weight=fw,
            technical_weight=tw,
        )
        return _text(rec)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_risk_profile":
        ticker = args["ticker"]
        f = _fetcher(ticker)
        hist = f.get_history(period="1y")
        if hist is None or len(hist) < 20:
            return _err(f"Insufficient history for {ticker}.")
        entry = float(args.get("entry_price") or f.get_current_price() or 0)
        if entry == 0:
            return _err("Could not determine entry price — pass entry_price explicitly.")
        targets = [float(x) for x in (args.get("target_prices") or [])]
        profile = RiskManager().analyze(
            df=hist,
            entry_price=entry,
            account_size=float(args.get("account_size") or _account_equity()),
            risk_pct=float(args.get("risk_pct", 1.0)),
            target_prices=targets or None,
        )
        return _text(profile)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_macro_analysis":
        result = MacroAnalyzer().analyze()
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_sector_analysis":
        macro = MacroAnalyzer().analyze()
        cycle_phase = macro.cycle.phase if macro.cycle else "Unknown"
        rates_rising = _rates_rising(macro)
        sa = SectorAnalyzer()
        sector_result = sa.analyze(cycle_phase=cycle_phase, rates_rising=rates_rising)
        out: dict[str, Any] = {"sector_scores": sector_result}
        stock_sector = args.get("stock_sector")
        if stock_sector:
            rank = sa.score_stock_sector(sector_result, stock_sector)
            out["stock_sector_rank"] = rank
        return _text(out)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_news_sentiment":
        ticker = args["ticker"]
        f = _fetcher(ticker)
        company = f.get_company_name() or ticker
        result = NewsSentimentAnalyzer().analyze(ticker=ticker, company_name=company)
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_governance_analysis":
        ticker = args["ticker"]
        f = _fetcher(ticker)
        info = f.info
        result = GovernanceAnalyzer().analyze(
            info=info,
            company_officers=f.get_company_officers(),
            earnings_history=f.get_earnings_history(),
            governance_scores=f.get_governance_scores(),
            insider_purchases=f.get_insider_purchases(),
        )
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_quality_scores":
        ticker = args["ticker"]
        f = _fetcher(ticker)
        scores = QualityScorer().compute(
            info=f.info,
            income_stmt=f.get_income_statement(),
            balance_sheet=f.get_balance_sheet(),
            cashflow=f.get_cashflow_statement(),
        )
        return _text(scores)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_dcf_valuation":
        ticker = args["ticker"]
        f = _fetcher(ticker)
        result = DCFValuator().compute(
            info=f.info,
            income_stmt=f.get_income_statement(),
            balance_sheet=f.get_balance_sheet(),
            cashflow=f.get_cashflow_statement(),
        )
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_peer_comparisons":
        ticker = args["ticker"]
        f = _fetcher(ticker)
        result = PeerComparator().compare(
            subject_ticker=ticker,
            subject_info=f.info,
            sector=f.get_dominant_sector() or "",
            max_peers=int(args.get("max_peers", 8)),
        )
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_options_analysis":
        ticker = args["ticker"]
        f = _fetcher(ticker)
        hist = f.get_history(period="1y")
        if hist is None or len(hist) < 20:
            return _err(f"Insufficient history for {ticker}.")
        result = OptionsAnalyzer().analyze(ticker=ticker, history=hist)
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_institutional_risk":
        ticker = args["ticker"]
        f = _fetcher(ticker)
        price = f.get_current_price() or 0.0
        result = _inst_risk.analyze(
            ticker=ticker,
            price=price,
            info=f.info,
            income_stmt=f.get_income_statement(),
        )
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_alternative_data":
        ticker = args["ticker"]
        f = _fetcher(ticker)
        price = f.get_current_price() or 0.0
        result = _alt_data.cached_analyze(ticker=ticker, price=price)
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_support_resistance":
        ticker = args["ticker"]
        period = args.get("period", "1y")
        f = _fetcher(ticker)
        hist = f.get_history(period=period)
        if hist is None or len(hist) < 20:
            return _err(f"Insufficient history for {ticker}.")
        tech = TechnicalAnalyzer().analyze(hist)
        levels = tech.support_resistance or []
        price = f.get_current_price() or 0.0
        supports = sorted(
            [l for l in levels if l.kind == "support" and l.price < price],
            key=lambda l: l.price, reverse=True
        )
        resistances = sorted(
            [l for l in levels if l.kind == "resistance" and l.price > price],
            key=lambda l: l.price
        )
        return _text({
            "ticker": ticker.upper(),
            "current_price": price,
            "supports": supports,
            "resistances": resistances,
            "all_levels": levels,
        })

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "screen_sector":
        result = StockScreener().screen_sector(
            sector=args["sector"],
            max_stocks=int(args.get("max_stocks", 25)),
            min_market_cap=float(args.get("min_market_cap", 0)),
            max_pe=args.get("max_pe"),
            max_debt_equity=args.get("max_debt_equity"),
            min_roe=args.get("min_roe"),
            min_revenue_growth=args.get("min_revenue_growth"),
        )
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_gamma_exposure":
        ticker = args["ticker"]
        f = _fetcher(ticker)
        price = f.get_current_price() or 0.0
        result = _inst_risk.compute_gex(ticker=ticker, current_price=price)
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_congressional_trades":
        ticker = args["ticker"]
        result = _alt_data.compute_congressional_alpha(ticker=ticker)
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_insider_flow":
        ticker = args["ticker"]
        result = _alt_data.compute_insider_flow(ticker=ticker)
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_earnings_quality":
        ticker = args["ticker"]
        f = _fetcher(ticker)
        result = EarningsQualityAnalyzer().analyze(
            info=f.info,
            income_stmt=f.get_income_statement(),
            balance_sheet=f.get_balance_sheet(),
            cashflow=f.get_cashflow_statement(),
            earnings_history=f.get_earnings_history(),
        )
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_capital_efficiency":
        ticker = args["ticker"]
        f = _fetcher(ticker)
        result = CapitalEfficiencyAnalyzer().analyze(
            info=f.info,
            income_stmt=f.get_income_statement(),
            balance_sheet=f.get_balance_sheet(),
            cashflow=f.get_cashflow_statement(),
        )
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_technical_enhanced":
        ticker = args["ticker"]
        period = args.get("period", "1y")
        f = _fetcher(ticker)
        hist = f.get_history(period=period)
        if hist is None or len(hist) < 20:
            return _err(f"Insufficient history for {ticker}.")
        result = TechnicalEnhancedAnalyzer().analyze(
            ticker=ticker, history=hist, info=f.info
        )
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_credit_conditions":
        result = CreditConditionsAnalyzer().analyze()
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_portfolio_risk":
        ticker = args["ticker"]
        f = _fetcher(ticker)
        hist = f.get_history(period="1y")
        if hist is None or len(hist) < 20:
            return _err(f"Insufficient history for {ticker}.")
        result = PortfolioRiskAnalyzer().analyze(
            ticker=ticker,
            history=hist,
            info=f.info,
            account_size=float(args.get("account_size") or _account_equity()),
            target_beta=float(args.get("target_beta", 1.0)),
        )
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_sector_metrics":
        ticker = args["ticker"]
        f = _fetcher(ticker)
        result = SectorMetricsAnalyzer().analyze(
            ticker=ticker,
            info=f.info,
            income_stmt=f.get_income_statement(),
            balance_sheet=f.get_balance_sheet(),
            cashflow=f.get_cashflow_statement(),
        )
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "synthesize_investment_thesis":
        ticker = args["ticker"]
        account_size = float(args.get("account_size") or _account_equity())
        f = _fetcher(ticker)

        # Gather all data
        fund_data = f.get_fundamental_data()
        sector = f.get_sector() or ""
        hist = f.get_history(period="1y")
        if hist is None or len(hist) < 20:
            return _err(f"Insufficient history for {ticker}.")
        price = f.get_current_price() or fund_data.get("price") or 0.0

        # Run all engines
        fund_result = FundamentalAnalyzer().analyze(fund_data, sector)
        tech_result = TechnicalAnalyzer().analyze(hist)
        recommendation = HolisticRecommendation(fundamental=fund_result, technical=tech_result)
        governance = GovernanceAnalyzer().analyze(
            info=f.info,
            company_officers=f.get_company_officers(),
            earnings_history=f.get_earnings_history(),
            governance_scores=f.get_governance_scores(),
            insider_purchases=f.get_insider_purchases(),
        )
        macro_result = MacroAnalyzer().analyze()
        cycle_phase = macro_result.cycle.phase if macro_result.cycle else "Unknown"
        rates_rising = _rates_rising(macro_result)
        sector_result = SectorAnalyzer().analyze(cycle_phase=cycle_phase, rates_rising=rates_rising)
        # per-stock enrichment, as app.py does — without it the Sector pillar never fired here
        sector_result = SectorAnalyzer().score_stock_sector(sector_result, sector)
        news_result = NewsSentimentAnalyzer().analyze(
            ticker=ticker, company_name=f.get_company_name() or ticker
        )
        # RiskManager.analyze has no df_3yr parameter — passing it raised TypeError
        risk_profile = RiskManager().analyze(df=hist, entry_price=price, account_size=account_size)
        sr_levels = tech_result.support_resistance or []
        options = OptionsAnalyzer().analyze(ticker=ticker, history=hist)
        inst_risk = _inst_risk.analyze(ticker=ticker, price=price, info=f.info, income_stmt=f.get_income_statement())

        verdict = ReasoningEngine().synthesize(
            company_info=f.info,
            fund_data=fund_data,
            fund_result=fund_result,
            tech_result=tech_result,
            recommendation=recommendation,
            governance=governance,
            macro_result=macro_result,
            sector_result=sector_result,
            news_result=news_result,
            risk_profile=risk_profile,
            sr_levels=sr_levels,
            options_result=options,
            inst_risk=inst_risk,
        )
        return _text(verdict)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "analyze_stock":
        ticker = args["ticker"]
        account_size = float(args.get("account_size") or _account_equity())
        risk_pct = float(args.get("risk_pct", 1.0))
        force_live = bool(args.get("force_live", False))
        f = _fetcher(ticker, force_live=force_live)

        fund_data = f.get_fundamental_data()
        sector = f.get_sector() or ""
        hist = f.get_history(period="1y")
        if hist is None or len(hist) < 20:
            return _err(f"Insufficient price history for {ticker}.")
        price = f.get_current_price() or fund_data.get("price") or 0.0

        fund_result = FundamentalAnalyzer().analyze(fund_data, sector)
        tech_result = TechnicalAnalyzer().analyze(hist)
        recommendation = HolisticRecommendation(fundamental=fund_result, technical=tech_result)

        governance = GovernanceAnalyzer().analyze(
            info=f.info,
            company_officers=f.get_company_officers(),
            earnings_history=f.get_earnings_history(),
            governance_scores=f.get_governance_scores(),
            insider_purchases=f.get_insider_purchases(),
        )
        macro_result = MacroAnalyzer().analyze()
        cycle_phase = macro_result.cycle.phase if macro_result.cycle else "Unknown"
        rates_rising = _rates_rising(macro_result)
        sector_result = SectorAnalyzer().analyze(cycle_phase=cycle_phase, rates_rising=rates_rising)
        sector_result = SectorAnalyzer().score_stock_sector(sector_result, sector)
        news_result = NewsSentimentAnalyzer().analyze(
            ticker=ticker, company_name=f.get_company_name() or ticker
        )
        risk_profile = RiskManager().analyze(
            df=hist, entry_price=price, account_size=account_size, risk_pct=risk_pct
        )
        quality = QualityScorer().compute(
            info=f.info,
            income_stmt=f.get_income_statement(),
            balance_sheet=f.get_balance_sheet(),
            cashflow=f.get_cashflow_statement(),
        )
        dcf = DCFValuator().compute(
            info=f.info,
            income_stmt=f.get_income_statement(),
            balance_sheet=f.get_balance_sheet(),
            cashflow=f.get_cashflow_statement(),
        )
        peers = PeerComparator().compare(
            subject_ticker=ticker, subject_info=f.info, sector=f.get_dominant_sector() or sector
        )
        options = OptionsAnalyzer().analyze(ticker=ticker, history=hist)
        inst_risk = _inst_risk.analyze(
            ticker=ticker, price=price, info=f.info, income_stmt=f.get_income_statement()
        )
        alt_data = _alt_data.cached_analyze(ticker=ticker, price=price)
        sr_levels = tech_result.support_resistance or []

        verdict = ReasoningEngine().synthesize(
            company_info=f.info,
            fund_data=fund_data,
            fund_result=fund_result,
            tech_result=tech_result,
            recommendation=recommendation,
            governance=governance,
            macro_result=macro_result,
            sector_result=sector_result,
            news_result=news_result,
            risk_profile=risk_profile,
            sr_levels=sr_levels,
        )

        report = {
            "ticker": ticker.upper(),
            "company": f.get_company_name(),
            "sector": sector,
            "current_price": price,
            "recommendation": recommendation.to_dict(),
            "verdict": dataclasses.asdict(verdict),
            "fundamental": dataclasses.asdict(fund_result),
            "technical": dataclasses.asdict(tech_result),
            "governance": dataclasses.asdict(governance),
            "macro": dataclasses.asdict(macro_result),
            "sector_analysis": dataclasses.asdict(sector_result),
            "news_sentiment": dataclasses.asdict(news_result),
            "risk_profile": dataclasses.asdict(risk_profile),
            "quality_scores": dataclasses.asdict(quality),
            "dcf_valuation": dataclasses.asdict(dcf),
            "peer_comparisons": dataclasses.asdict(peers),
            "options": dataclasses.asdict(options),
            "institutional_risk": dataclasses.asdict(inst_risk),
            "alternative_data": ({**alt_data, "result": dataclasses.asdict(alt_data["result"])}
                                 if isinstance(alt_data, dict) else dataclasses.asdict(alt_data)),
            "support_resistance": [dataclasses.asdict(l) for l in sr_levels],
            "_freshness": _freshness_meta(ticker),
        }
        return _text(report)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "backtest_signal":
        from datetime import date, timedelta

        ticker = args["ticker"]
        start = args.get("start") or (date.today() - timedelta(days=365 * 5)).isoformat()
        end = args.get("end") or date.today().isoformat()
        cfg = _backtest.BacktestConfig(
            ticker=ticker,
            start=start,
            end=end,
            rebalance_days=int(args.get("rebalance_days", 21)),
            long_threshold=float(args.get("long_threshold", 0.2)),
            allow_short=bool(args.get("allow_short", False)),
            scaled=bool(args.get("scaled", False)),
        )
        result = _backtest.run_backtest(cfg, record=bool(args.get("record", False)))
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_recommendation_performance":
        if bool(args.get("resolve", True)):
            try:
                _reco_store.resolve_outcomes()
            except Exception as exc:
                logger.warning("Outcome resolution failed: %s", exc)
        report = _reco_store.performance_report()
        return _text({"performance": report})

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "list_recommendations":
        rows = _reco_store.all_recommendations(source=args.get("source"))
        return _text({"count": len(rows), "recommendations": rows})

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "evaluate_exit":
        result = _pos_mgr.evaluate_exit(
            ticker=args["ticker"],
            entry_price=float(args["entry_price"]),
            entry_date=args["entry_date"],
            quantity=float(args.get("quantity", 1)),
            target_price=float(args["target_price"]) if args.get("target_price") else None,
            max_hold_days=int(args.get("max_hold_days", 365)),
            entry_score=float(args["entry_score"]) if args.get("entry_score") else None,
            current_stop=float(args["current_stop"]) if args.get("current_stop") else None,
            account_size=float(args.get("account_size") or _account_equity()),
        )
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "portfolio_exit_scan":
        positions = args["positions"]
        account_size = float(args.get("account_size") or _account_equity())
        results = _pos_mgr.portfolio_scan(positions, account_size=account_size)
        signal_order = {"SELL_NOW": 0, "TIGHTEN_STOP": 1, "HOLD": 2, "ADD_ON_STRENGTH": 3}
        results.sort(key=lambda r: signal_order.get(r.get("signal", "HOLD"), 9))
        return _text({"count": len(results), "evaluations": results})

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "track_position":
        pos = _pos_mgr.PositionRecord(
            ticker=args["ticker"].upper(),
            entry_price=float(args["entry_price"]),
            entry_date=args["entry_date"],
            quantity=float(args.get("quantity", 1)),
            thesis={"entry_reason": args.get("entry_reason", ""), "target_price": args.get("target_price")},
            entry_score=float(args["entry_score"]) if args.get("entry_score") else None,
        )
        pos_id = _pos_mgr.save_position(pos)
        return _text({"status": "tracked", "position_id": pos_id, "ticker": pos.ticker})

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_tracked_positions":
        positions = _pos_mgr.get_open_positions()
        return _text({"count": len(positions), "positions": positions})

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "run_position_monitor":
        import stop_monitor as _stop_mon
        tickers = args.get("tickers")
        if tickers:
            positions = [
                {"ticker": t.upper(), "entry_price": 0, "entry_date": "2025-01-01", "quantity": 1}
                for t in tickers
            ]
            # Merge with tracked positions if available
            tracked = {p["ticker"]: p for p in _pos_mgr.get_open_positions()}
            for i, pos in enumerate(positions):
                if pos["ticker"] in tracked:
                    positions[i] = tracked[pos["ticker"]]
        else:
            positions = None  # will auto-detect in run_full_scan

        alerts = _stop_mon.run_full_scan(positions)
        result = {
            "alert_count": len(alerts),
            "critical": sum(1 for a in alerts if a.level == _stop_mon.AlertLevel.CRITICAL),
            "high": sum(1 for a in alerts if a.level == _stop_mon.AlertLevel.HIGH),
            "medium": sum(1 for a in alerts if a.level == _stop_mon.AlertLevel.MEDIUM),
            "low": sum(1 for a in alerts if a.level == _stop_mon.AlertLevel.LOW),
            "alerts": [dataclasses.asdict(a) if hasattr(a, '__dataclass_fields__') else a.__dict__ for a in alerts],
        }
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_commodity_signals":
        from commodities_signals import get_all_commodity_signals
        result = get_all_commodity_signals()
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_signal_stats":
        from signal_journal import get_signal_stats as _get_stats
        result = _get_stats()
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "partial_exit":
        from position_manager import partial_exit as _partial_exit
        result = _partial_exit(
            ticker=args["ticker"],
            shares_sold=float(args["shares_sold"]),
            exit_price=float(args["exit_price"]),
            reason=args.get("reason", ""),
        )
        return _text(result)

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "detect_splits":
        from position_manager import detect_and_apply_splits
        adjustments = detect_and_apply_splits()
        return _text({"adjustments": adjustments, "count": len(adjustments)})

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "sync_ibkr_positions":
        try:
            return _text(_ibkr.sync_from_broker(dry_run=bool(args.get("dry_run", False))))
        except (ConnectionError, OSError, asyncio.TimeoutError) as e:
            return _text({"error": f"Cannot connect to TWS/Gateway ({type(e).__name__}). "
                                   "Ensure it's running with the API enabled."})

    elif name == "book_rules_check":
        refresh = None
        if args.get("refresh"):
            try:
                refresh = _ibkr.sync_from_broker()
            except (ConnectionError, OSError, asyncio.TimeoutError) as e:
                refresh = {"error": f"IBKR refresh failed ({type(e).__name__}); using the last snapshot"}
        res = _plan.check_book()
        if refresh is not None:
            res["refresh"] = refresh
        return _text(res)

    # ══ PHASE 2 — DISCIPLINED REGIME MODULE ══════════════════════════════════

    elif name == "regime_check":
        return _text(_regime.regime_check(holdings=args.get("holdings")))

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "evaluate_thesis_break":
        return _text(_regime.evaluate_thesis_break(
            ticker=args["ticker"],
            fundamental_negative_runs=int(args.get("fundamental_negative_runs", 0)),
            altman_z=float(args["altman_z"]) if args.get("altman_z") is not None else None,
            piotroski=int(args["piotroski"]) if args.get("piotroski") is not None else None,
            catalyst_invalidated=bool(args.get("catalyst_invalidated", False)),
            price=float(args["price"]) if args.get("price") is not None else None,
        ))

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "weekend_prep":
        return _text(_regime.weekend_prep(args.get("now_iso") or _regime._now_iso()))

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "update_trigger":
        return _text(_regime.update_trigger(
            ticker=args["ticker"],
            hard_stop=float(args["hard_stop"]) if args.get("hard_stop") is not None else None,
            add_lo=float(args["add_lo"]) if args.get("add_lo") is not None else None,
            add_hi=float(args["add_hi"]) if args.get("add_hi") is not None else None,
            trim=float(args["trim"]) if args.get("trim") is not None else None,
            checkpoint=args.get("checkpoint"),
            reason=args.get("reason", ""),
            now_iso=args.get("now_iso", ""),
        ))

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_regime_rules":
        return _text(_regime.get_rules())

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "scan_add_to_book":
        return _text(_entry.scan_add_to_book(
            book=args.get("tickers"),
            check_earnings=bool(args.get("check_earnings", True)),
            max_dist=float(args.get("max_dist", 0.15)),
        ))

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "scan_new_names":
        return _text(_entry.scan_new_names(
            book=args.get("tickers"),
            sectors=args.get("sectors"),
            max_per_sector=int(args.get("max_per_sector", 25)),
            top_n=int(args.get("top_n", 15)),
        ))

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "premarket_brief":
        if _premarket is None:
            return _text({"error": "premarket_brief module is not installed in this build"})
        return _text(_premarket.run(
            book=args.get("tickers"),
            with_sentiment=bool(args.get("with_sentiment", True)),
            per_feed=int(args.get("per_feed", 4)),
        ))

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_market_reading":
        return _text(_reading.get_market_reading(
            tickers=args.get("tickers"),
            per_feed=int(args.get("per_feed", 4)),
            include=args.get("include"),
        ))

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "list_reading_sources":
        return _text(_reading.list_sources())

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "scan_finance_inbox":
        if _inbox is None:
            return _text({"error": "inbox_finance module is not installed in this build"})
        return _text(_inbox.scan_finance_inbox(
            days=int(args.get("days", 14)),
            max_results=int(args.get("max_results", 40)),
            tickers=args.get("tickers"),
        ))

    # ─────────────────────────────────────────────────────────────────────────

    elif name == "get_refdata_snapshot":
        md = _mdata.MarketData(args["ticker"])
        fields = args.get("fields")
        if fields:
            return _text({"ticker": md.ticker, "fields": md.get(fields)})
        return _text(md.snapshot())

    elif name == "get_macro_data":
        return _text(_mdata.get_macro(
            series=args.get("series"),
            lookback=int(args.get("lookback", 12)),
        ))

    elif name == "list_data_fields":
        return _text(_mdata.list_fields(category=args.get("category")))

    elif name == "generate_intelligence_note":
        return _text(_intel.generate_note(
            ticker=args["ticker"],
            account_size=float(args.get("account_size") or _account_equity()),
            use_ai=bool(args.get("use_ai", True)),
        ))

    elif name == "get_llm_provider_status":
        return _text(_llm.status())

    elif name == "supply_chain_read_through":
        return _text(_splc.read_through(
            ticker=args["ticker"],
            direction=args.get("direction", "negative"),
            driver=args.get("driver", "demand"),
            portfolio=args.get("portfolio"),
            use_ai=bool(args.get("use_ai", True)),
        ))

    elif name == "get_openbb_status":
        return _text(_openbb.describe())

    elif name == "get_ownership_flow":
        if _ownflow is None:
            return _text({"error": "ownership_flow module is not installed in this build"})
        return _text(_ownflow.ownership_signal(
            args["ticker"], lookback_days=int(args.get("lookback_days", 180))))

    elif name == "analyze_earnings_call":
        return _text(_transcript.analyze(
            args["ticker"], quarter=args.get("quarter"), year=args.get("year"),
            use_ai=bool(args.get("use_ai", True))))

    elif name == "detect_signal_contradictions":
        _b = _intel._gather(args["ticker"], 100_000.0)
        return _text(_contra.detect(_b["layers"]))

    elif name == "snapshot_thesis":
        return _text(_thesis.snapshot(args["ticker"]))

    elif name == "diff_thesis":
        _d = _thesis.diff(args["ticker"], since=args.get("since"))
        if not _d.get("error"):
            _d["narrative"] = _thesis.narrate(_d, use_ai=bool(args.get("use_ai", True)))
        return _text(_d)

    elif name == "get_thesis_history":
        _rows = _thesis.history(args["ticker"], limit=int(args.get("limit", 20)))
        return _text([{"as_of_date": r["as_of_date"], "price": r["price"],
                       "verdict": r["verdict"], "net_score": r["net_score"],
                       "headline": (r["payload"] or {}).get("headline")} for r in _rows])

    # ─────────────────────────────────────────────────────────────────────────

    else:
        return _err(f"Unknown tool: {name}")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

async def _run_stdio():
    async with stdio_server() as (r, w):
        await server.run(r, w, server.create_initialization_options())


_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class _BearerAuth:
    """ASGI wrapper that rejects HTTP requests without the shared bearer token.

    Covers both /sse and /messages/ because it wraps the whole app. Non-HTTP
    scopes (lifespan) pass through untouched.
    """

    def __init__(self, app, token: str):
        self.app = app
        self._token = token.encode("utf-8")

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        auth = headers.get(b"authorization", b"").decode("latin-1").strip()
        scheme, _, supplied = auth.partition(" ")
        ok = (scheme.lower() == "bearer"
              and hmac.compare_digest(supplied.strip().encode("utf-8"), self._token))
        if not ok:
            body = b'{"error": "unauthorized"}'
            await send({"type": "http.response.start", "status": 401,
                        "headers": [(b"content-type", b"application/json"),
                                    (b"www-authenticate", b"Bearer"),
                                    (b"content-length", str(len(body)).encode())]})
            await send({"type": "http.response.body", "body": body})
            return
        await self.app(scope, receive, send)


async def _run_sse(port: int, host: str = "127.0.0.1"):
    from mcp.server.sse import SseServerTransport
    from starlette.applications import Starlette
    from starlette.routing import Mount, Route
    import uvicorn

    # Fail closed: a network-reachable SSE endpoint must require a bearer token.
    token = (os.getenv("MCP_SSE_TOKEN") or "").strip()
    if not token and host not in _LOOPBACK_HOSTS:
        raise SystemExit(
            f"Refusing to serve SSE on non-loopback host {host!r} without MCP_SSE_TOKEN set. "
            "Set MCP_SSE_TOKEN or bind to 127.0.0.1."
        )

    sse = SseServerTransport("/messages/")

    async def handle_sse(request):
        async with sse.connect_sse(request.scope, request.receive, request._send) as streams:
            await server.run(streams[0], streams[1], server.create_initialization_options())

    app = Starlette(routes=[
        Route("/sse", endpoint=handle_sse),
        Mount("/messages/", app=sse.handle_post_message),
    ])
    if token:
        app = _BearerAuth(app, token)

    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    s = uvicorn.Server(config)
    auth_note = "bearer auth on" if token else "no auth (loopback only)"
    print(f"Financial Analyst MCP server running on http://{host}:{port}/sse ({auth_note})")
    await s.serve()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Financial Analyst MCP Server")
    parser.add_argument("--transport", choices=["stdio", "sse"], default="stdio",
                        help="Transport protocol (default: stdio)")
    parser.add_argument("--port", type=int, default=8000,
                        help="Port for SSE transport (default: 8000)")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Host for SSE transport (default: 127.0.0.1, use 0.0.0.0 for network access)")
    a = parser.parse_args()

    if a.transport == "sse":
        asyncio.run(_run_sse(a.port, a.host))
    else:
        asyncio.run(_run_stdio())
