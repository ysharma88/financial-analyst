"""Earnings alert system for portfolio tickers.

Fetches next earnings dates for all portfolio stocks and generates rich
pre-earnings briefings at 7-day, 2-day, and 1-day thresholds.

Alert content:
  - Earnings date/time (BMO / AMC / unconfirmed)
  - Days until earnings
  - Analyst EPS & Revenue estimates (consensus range)
  - Options-implied expected move (ATM straddle on nearest post-earnings expiry)
  - Last 4 quarters: EPS beat/miss history
  - Key metrics: P/E, revenue growth, margins, guidance trend
  - AI-generated 3-point briefing (bull thesis, bear risk, what to watch)

Portfolio source: TWS positions (live) with yfinance ticker fallback.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Optional

import yfinance as yf

logger = logging.getLogger("earnings_alerts")

# Alert thresholds in calendar days before earnings
ALERT_DAYS = {7, 2, 1}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class EarningsEstimates:
    eps_avg: Optional[float] = None
    eps_high: Optional[float] = None
    eps_low: Optional[float] = None
    rev_avg: Optional[float] = None
    rev_high: Optional[float] = None
    rev_low: Optional[float] = None


@dataclass
class EarningsHistoryRow:
    period: str
    eps_actual: Optional[float]
    eps_estimate: Optional[float]
    surprise_pct: Optional[float]


@dataclass
class EarningsAlert:
    ticker: str
    company_name: str
    earnings_date: date
    days_until: int
    timing: str                         # "BMO", "AMC", "unconfirmed"
    estimates: EarningsEstimates
    expected_move_pct: Optional[float]  # options-implied ±% move
    history: list[EarningsHistoryRow]   # last 4 quarters
    sector: str
    price: float
    market_cap: Optional[float]
    pe_trailing: Optional[float]
    revenue_growth: Optional[float]
    net_margin: Optional[float]
    ai_briefing: Optional[str] = None


# ---------------------------------------------------------------------------
# Portfolio ticker resolution
# ---------------------------------------------------------------------------

def get_portfolio_tickers() -> list[str]:
    """Return equity tickers from TWS portfolio; falls back to env var list."""
    tickers: list[str] = []

    # 1. Try TWS live positions
    try:
        from tws_portfolio import fetch_portfolio_summary
        summary = fetch_portfolio_summary()
        if not summary.error and summary.positions:
            tickers = [
                p.symbol for p in summary.positions
                if p.sec_type in ("STK", "") and p.quantity != 0
            ]
            if tickers:
                logger.info("Portfolio tickers from TWS: %s", tickers)
                return tickers
    except Exception as e:
        logger.debug("TWS unavailable for portfolio tickers: %s", e)

    # 2. Env-var fallback: PORTFOLIO_TICKERS="AAPL,NVDA,TSLA"
    env = os.getenv("PORTFOLIO_TICKERS", "").strip()
    if env:
        tickers = [t.strip().upper() for t in env.split(",") if t.strip()]
        logger.info("Portfolio tickers from PORTFOLIO_TICKERS env: %s", tickers)
        return tickers

    logger.warning("No portfolio source available — no earnings alerts will be generated")
    return []


# ---------------------------------------------------------------------------
# Earnings date fetching
# ---------------------------------------------------------------------------

def _get_earnings_date(ticker: str) -> tuple[Optional[date], str]:
    """Return (next_earnings_date, timing_hint).

    timing: "BMO" (before market open), "AMC" (after market close), "unconfirmed"
    Uses calendar.Earnings Date list; picks the first future date.
    earningsTimestampStart/End hint at BMO vs AMC:
      - If timestamp hour < 12 UTC → BMO
      - If timestamp hour >= 16 UTC → AMC
    """
    try:
        tk = yf.Ticker(ticker)
        cal = tk.calendar or {}
        dates = cal.get("Earnings Date", [])
        today = date.today()
        future = [d for d in dates if (d if isinstance(d, date) else d.date()) >= today]
        if not future:
            return None, "unconfirmed"
        ed = future[0]
        if not isinstance(ed, date):
            ed = ed.date()

        # Timing hint from earningsTimestamp
        timing = "unconfirmed"
        try:
            info = tk.info
            ts = info.get("earningsTimestampStart") or info.get("earningsTimestamp")
            if ts:
                dt = datetime.utcfromtimestamp(ts)
                timing = "BMO" if dt.hour < 12 else "AMC"
        except Exception:
            pass

        return ed, timing
    except Exception as e:
        logger.debug("Earnings date fetch failed for %s: %s", ticker, e)
        return None, "unconfirmed"


# ---------------------------------------------------------------------------
# Options-implied expected move
# ---------------------------------------------------------------------------

def _implied_move_pct(ticker: str, earnings_date: date) -> Optional[float]:
    """ATM straddle price on the first options expiry at or after earnings date,
    divided by current price. Returns percentage (e.g. 8.3 means ±8.3%)."""
    try:
        tk = yf.Ticker(ticker)
        price = tk.fast_info.last_price
        if not price or price <= 0:
            return None

        exps = tk.options
        if not exps:
            return None

        # First expiry on or after earnings date
        target = str(earnings_date)
        exp = next((e for e in exps if e >= target), None)
        if not exp:
            return None

        chain = tk.option_chain(exp)
        calls = chain.calls
        puts = chain.puts
        if calls.empty or puts.empty:
            return None

        atm_idx = (calls["strike"] - price).abs().idxmin()
        atm_strike = calls.loc[atm_idx, "strike"]

        # Prefer mid-price if bid/ask available, else lastPrice
        def _mid_or_last(df, strike):
            row = df[df["strike"] == strike]
            if row.empty:
                return 0.0
            r = row.iloc[0]
            bid = r.get("bid", 0) or 0
            ask = r.get("ask", 0) or 0
            if bid > 0 and ask > 0:
                return (bid + ask) / 2
            return float(r.get("lastPrice", 0) or 0)

        call_price = _mid_or_last(calls, atm_strike)
        put_price = _mid_or_last(puts, atm_strike)
        straddle = call_price + put_price
        if straddle <= 0:
            return None
        return round(straddle / price * 100, 1)
    except Exception as e:
        logger.debug("Implied move calc failed for %s: %s", ticker, e)
        return None


# ---------------------------------------------------------------------------
# EPS beat/miss history
# ---------------------------------------------------------------------------

def _earnings_history(ticker: str) -> list[EarningsHistoryRow]:
    """Last 4 quarters of EPS actual vs estimate."""
    rows = []
    try:
        tk = yf.Ticker(ticker)
        hist = tk.earnings_history
        if hist is None or hist.empty:
            return []
        # Columns vary by version; normalize
        col_map = {c.lower(): c for c in hist.columns}
        act_col = col_map.get("epsactual") or col_map.get("eps actual")
        est_col = col_map.get("epsestimate") or col_map.get("eps estimate")
        sur_col = col_map.get("epssurprisepct") or col_map.get("surprise(%)") or col_map.get("epssurprise")
        period_col = col_map.get("period") or (hist.index.name if hist.index.name else None)

        for i, (idx, row) in enumerate(hist.iterrows()):
            if i >= 4:
                break
            period = str(idx)[:10] if period_col is None else str(row.get(period_col, idx))[:10]
            actual = float(row[act_col]) if act_col and act_col in row else None
            estimate = float(row[est_col]) if est_col and est_col in row else None
            surprise = float(row[sur_col]) if sur_col and sur_col in row else None
            if actual is None and estimate is None:
                continue
            # Compute surprise if not provided
            if surprise is None and actual is not None and estimate and estimate != 0:
                surprise = round((actual - estimate) / abs(estimate) * 100, 1)
            rows.append(EarningsHistoryRow(
                period=period,
                eps_actual=round(actual, 2) if actual is not None else None,
                eps_estimate=round(estimate, 2) if estimate is not None else None,
                surprise_pct=round(surprise, 1) if surprise is not None else None,
            ))
    except Exception as e:
        logger.debug("Earnings history failed for %s: %s", ticker, e)
    return rows


# ---------------------------------------------------------------------------
# AI briefing
# ---------------------------------------------------------------------------

def _ai_briefing(alert: EarningsAlert) -> Optional[str]:
    """3-point AI briefing: bull case, bear risk, key thing to watch on the call."""
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)

        est = alert.estimates
        hist_lines = []
        for h in alert.history:
            beat = ""
            if h.surprise_pct is not None:
                beat = f"{'BEAT' if h.surprise_pct >= 0 else 'MISS'} {h.surprise_pct:+.1f}%"
            hist_lines.append(f"  {h.period}: actual={h.eps_actual} est={h.eps_estimate} {beat}")

        prompt = f"""{alert.ticker} ({alert.company_name}) earnings in {alert.days_until} day{'s' if alert.days_until != 1 else ''} ({alert.earnings_date}, {alert.timing}).

Key data:
- Price: ${alert.price:.2f}  |  Sector: {alert.sector}  |  Market Cap: {_fmt_large(alert.market_cap)}
- EPS estimate: ${est.eps_avg:.2f} (range ${est.eps_low:.2f}–${est.eps_high:.2f}) {"" if est.eps_avg is None else ""}
- Revenue estimate: {_fmt_large(est.rev_avg)}
- Options-implied expected move: {f"±{alert.expected_move_pct:.1f}%" if alert.expected_move_pct else "N/A"}
- Trailing P/E: {alert.pe_trailing:.1f if alert.pe_trailing else "N/A"}
- Revenue growth (YoY): {f"{alert.revenue_growth*100:.1f}%" if alert.revenue_growth else "N/A"}
- Net margin: {f"{alert.net_margin*100:.1f}%" if alert.net_margin else "N/A"}

EPS history (last 4Q):
{chr(10).join(hist_lines) if hist_lines else "  N/A"}

Write a tight pre-earnings briefing with exactly 3 bullet points:
🟢 Bull case: the single strongest argument for an upside surprise
🔴 Bear risk: the single biggest downside risk heading into the print
👁️ Watch: the one metric/guidance item most likely to move the stock

Be specific to this company and quarter. No generic advice. Under 120 words total."""

        resp = client.messages.create(
            model="claude-opus-4-7",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text.strip()
    except Exception as e:
        logger.debug("AI briefing failed for %s: %s", alert.ticker, e)
        return None


def _fmt_large(v) -> str:
    if v is None:
        return "N/A"
    try:
        v = float(v)
        if v >= 1e12:
            return f"${v/1e12:.2f}T"
        if v >= 1e9:
            return f"${v/1e9:.2f}B"
        if v >= 1e6:
            return f"${v/1e6:.2f}M"
        return f"${v:,.0f}"
    except Exception:
        return str(v)


# ---------------------------------------------------------------------------
# Build a single alert
# ---------------------------------------------------------------------------

def build_alert(ticker: str, earnings_date: date, timing: str) -> EarningsAlert:
    """Assemble a full EarningsAlert for one ticker."""
    today = date.today()
    days_until = (earnings_date - today).days

    tk = yf.Ticker(ticker)
    info = tk.info or {}
    cal = tk.calendar or {}

    name = info.get("longName", ticker)
    sector = info.get("sector", "N/A")
    price = info.get("currentPrice") or info.get("regularMarketPrice") or 0.0
    market_cap = info.get("marketCap")
    pe_trailing = info.get("trailingPE")
    revenue_growth = info.get("revenueGrowth")
    net_margin = info.get("profitMargins")

    estimates = EarningsEstimates(
        eps_avg=cal.get("Earnings Average"),
        eps_high=cal.get("Earnings High"),
        eps_low=cal.get("Earnings Low"),
        rev_avg=cal.get("Revenue Average"),
        rev_high=cal.get("Revenue High"),
        rev_low=cal.get("Revenue Low"),
    )

    expected_move = _implied_move_pct(ticker, earnings_date)
    history = _earnings_history(ticker)

    alert = EarningsAlert(
        ticker=ticker,
        company_name=name,
        earnings_date=earnings_date,
        days_until=days_until,
        timing=timing,
        estimates=estimates,
        expected_move_pct=expected_move,
        history=history,
        sector=sector,
        price=price,
        market_cap=market_cap,
        pe_trailing=pe_trailing,
        revenue_growth=revenue_growth,
        net_margin=net_margin,
    )

    # Add AI briefing (non-fatal if it fails)
    alert.ai_briefing = _ai_briefing(alert)
    return alert


# ---------------------------------------------------------------------------
# Format for Discord
# ---------------------------------------------------------------------------

def format_alert(alert: EarningsAlert) -> str:
    """Render one EarningsAlert as a Discord message (≤1900 chars per chunk)."""
    est = alert.estimates
    timing_emoji = {"BMO": "🌅", "AMC": "🌙", "unconfirmed": "🕐"}.get(alert.timing, "🕐")
    urgency = {7: "📅", 2: "⚠️", 1: "🚨"}.get(alert.days_until, "📅")

    # Header
    lines = [
        f"{urgency} **{alert.ticker} — Earnings in {alert.days_until} Day{'s' if alert.days_until != 1 else ''}** {urgency}",
        f"{timing_emoji} **{alert.earnings_date.strftime('%A, %b %d %Y')}** • {alert.timing}",
        f"_{alert.company_name}  |  {alert.sector}_",
        "",
    ]

    # Price & expected move
    move_str = f"±{alert.expected_move_pct:.1f}% implied move" if alert.expected_move_pct else "implied move: N/A"
    lines.append(f"💲 **${alert.price:.2f}**  |  Mkt Cap: {_fmt_large(alert.market_cap)}  |  📊 {move_str}")

    # Estimates
    if est.eps_avg is not None:
        eps_range = f"${est.eps_low:.2f}–${est.eps_high:.2f}" if est.eps_low and est.eps_high else ""
        lines.append(f"📌 EPS est: **${est.eps_avg:.2f}** {eps_range}")
    if est.rev_avg is not None:
        rev_range = f"({_fmt_large(est.rev_low)}–{_fmt_large(est.rev_high)})" if est.rev_low and est.rev_high else ""
        lines.append(f"📌 Rev est: **{_fmt_large(est.rev_avg)}** {rev_range}")

    # Key metrics
    metrics = []
    if alert.pe_trailing:
        metrics.append(f"P/E {alert.pe_trailing:.1f}x")
    if alert.revenue_growth:
        metrics.append(f"Rev growth {alert.revenue_growth*100:+.1f}%")
    if alert.net_margin:
        metrics.append(f"Net margin {alert.net_margin*100:.1f}%")
    if metrics:
        lines.append(f"📈 {' | '.join(metrics)}")

    # EPS history
    if alert.history:
        lines.append("\n**EPS Beat/Miss History (last 4Q)**")
        for h in alert.history:
            if h.surprise_pct is not None:
                emoji = "✅" if h.surprise_pct >= 0 else "❌"
                lines.append(f"  {emoji} {h.period}: actual {h.eps_actual} vs est {h.eps_estimate} ({h.surprise_pct:+.1f}%)")
            else:
                lines.append(f"  — {h.period}: actual {h.eps_actual} vs est {h.eps_estimate}")

    # AI briefing
    if alert.ai_briefing:
        lines.append(f"\n{alert.ai_briefing}")

    lines.append("\n_Not financial advice. Earnings dates may shift._")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main: scan portfolio and return alerts due today
# ---------------------------------------------------------------------------

def check_due_alerts() -> list[EarningsAlert]:
    """Return list of EarningsAlert objects that are due today (7/2/1 day thresholds)."""
    tickers = get_portfolio_tickers()
    if not tickers:
        return []

    due: list[EarningsAlert] = []
    today = date.today()

    for ticker in tickers:
        try:
            ed, timing = _get_earnings_date(ticker)
            if ed is None:
                continue
            days = (ed - today).days
            if days in ALERT_DAYS:
                logger.info("Building earnings alert: %s in %d days (%s)", ticker, days, ed)
                alert = build_alert(ticker, ed, timing)
                due.append(alert)
        except Exception as e:
            logger.warning("Alert check failed for %s: %s", ticker, e)

    return due


def get_upcoming_calendar() -> list[tuple[str, date, str, int]]:
    """Return (ticker, earnings_date, timing, days_until) for all portfolio tickers
    with earnings in the next 30 days, sorted by date."""
    tickers = get_portfolio_tickers()
    today = date.today()
    entries = []
    for ticker in tickers:
        try:
            ed, timing = _get_earnings_date(ticker)
            if ed is None:
                continue
            days = (ed - today).days
            if 0 <= days <= 30:
                entries.append((ticker, ed, timing, days))
        except Exception:
            pass
    entries.sort(key=lambda x: x[1])
    return entries
