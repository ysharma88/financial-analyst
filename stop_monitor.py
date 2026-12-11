#!/usr/bin/env python3
"""Position Stop Monitor & Alert Daemon.

Continuously monitors all tracked positions for:
  1. Trailing stop breaches (price vs dynamic stop)
  2. News-driven sell signals (negative news surge)
  3. Earnings proximity alerts (7/2/1-day thresholds)
  4. Analyst downgrade / target-cut detection
  5. Volume anomalies (unusual selling pressure)

Alerts via:
  - macOS notifications (immediate)
  - Discord webhook (persistent)
  - Log file (audit trail)

Usage:
    python stop_monitor.py                    # Run once (cron-friendly)
    python stop_monitor.py --daemon           # Run continuously (every 5 min during market hours)
    python stop_monitor.py --daemon --interval 300  # Custom interval in seconds

Environment:
    DISCORD_WEBHOOK_URL   — Discord webhook for alerts (optional)
    ANTHROPIC_API_KEY     — For AI news analysis (optional, falls back to keyword)
    TWS_HOST / TWS_PORT   — IBKR connection (optional, uses yfinance if unavailable)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import date, datetime, timedelta, timezone
from enum import Enum
from typing import Optional

# Resolve project root
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT, ".env"))

import numpy as np
import pandas as pd
import yfinance as yf

from position_manager import (
    PositionManager, ExitSignal, StopType,
    get_open_positions, set_stop, log_event,
)
from news_sentiment import NewsSentimentAnalyzer
try:
    from earnings_alerts import get_upcoming_calendar
except Exception as exc:
    import logging
    logging.getLogger("stop_monitor").warning(
        "earnings_alerts not built: earnings calendar disabled (%s)", exc)
    get_upcoming_calendar = None
try:
    from signal_journal import log_signal
except Exception:
    def log_signal(*a, **k):
        return None
try:
    from signal_journal import log_system_health, check_watchdog
except Exception:
    def log_system_health(*a, **k):
        return None
    def check_watchdog(*a, **k):
        return None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(ROOT, "cache", "stop_monitor.log")),
    ],
)
logger = logging.getLogger("stop_monitor")


# ---------------------------------------------------------------------------
# Alert Severity
# ---------------------------------------------------------------------------

class AlertLevel(str, Enum):
    CRITICAL = "CRITICAL"   # Stop triggered, exit NOW
    HIGH = "HIGH"           # Earnings tomorrow, major downgrade
    MEDIUM = "MEDIUM"       # Stop approaching, news negative
    LOW = "LOW"             # FYI: earnings in 7 days, minor concern


@dataclass
class Alert:
    ticker: str
    level: AlertLevel
    category: str       # stop_breach, news_signal, earnings, downgrade, volume
    title: str
    detail: str
    price: float = 0.0
    stop_price: float = 0.0
    action: str = ""    # SELL_NOW, TIGHTEN_STOP, REVIEW, HOLD
    timestamp: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# Alert Delivery
# ---------------------------------------------------------------------------

def _terminal_notifier_bin() -> "str | None":
    found = shutil.which("terminal-notifier")
    if found:
        return found
    for cand in ("/opt/homebrew/bin/terminal-notifier", "/usr/local/bin/terminal-notifier"):
        if os.path.exists(cand):
            return cand
    return None


_OSASCRIPT_NOTIFY = (
    'on run argv\n'
    '    display notification (item 1 of argv) with title (item 2 of argv) sound name "Glass"\n'
    'end run'
)


def send_macos_notification(alert: Alert) -> None:
    """Send a clickable macOS notification.

    Uses terminal-notifier when available so the banner opens a Yahoo Finance
    quote for the ticker on click; plain osascript banners have no click action.
    Arguments are passed via argv (never string-interpolated into AppleScript).
    """
    from urllib.parse import quote

    title = f"[{alert.level.value}] {alert.ticker}: {alert.category}"
    body = f"{alert.title}\n{alert.detail[:200]}"
    tn = _terminal_notifier_bin()
    try:
        if tn:
            subprocess.run(
                [tn, "-title", title, "-message", body[:400],
                 "-open", f"https://finance.yahoo.com/quote/{quote(str(alert.ticker), safe='')}",
                 "-sound", "Glass", "-group", f"stopmon-{alert.ticker}"],
                capture_output=True, timeout=5,
            )
        else:
            subprocess.run(
                ["osascript", "-e", _OSASCRIPT_NOTIFY, "--", body[:400], title],
                capture_output=True, timeout=5,
            )
    except Exception as e:
        logger.warning("macOS notification failed: %s", e)


def send_discord_alert(alert: Alert) -> None:
    """Send alert to Discord via webhook."""
    webhook_url = os.getenv("DISCORD_WEBHOOK_URL", "")
    if not webhook_url:
        return

    emoji_map = {
        AlertLevel.CRITICAL: "🚨",
        AlertLevel.HIGH: "⚠️",
        AlertLevel.MEDIUM: "📊",
        AlertLevel.LOW: "ℹ️",
    }
    emoji = emoji_map.get(alert.level, "📌")

    content = (
        f"{emoji} **{alert.level.value} — {alert.ticker}** ({alert.category})\n"
        f"**{alert.title}**\n"
        f"{alert.detail}\n"
        f"Price: ${alert.price:.2f} | Stop: ${alert.stop_price:.2f}\n"
        f"Action: **{alert.action}**\n"
        f"_{alert.timestamp}_"
    )

    try:
        import requests
        requests.post(webhook_url, json={"content": content}, timeout=10)
    except Exception as e:
        logger.warning("Discord webhook failed: %s", e)


def deliver_alert(alert: Alert) -> None:
    """Deliver alert through all configured channels and log to signal journal."""
    logger.warning("ALERT [%s] %s: %s — %s", alert.level.value, alert.ticker, alert.title, alert.action)
    send_macos_notification(alert)
    send_discord_alert(alert)
    # Persist to signal journal for track-record analysis
    try:
        log_signal(
            ticker=alert.ticker,
            signal_type=alert.action or alert.category,
            severity=alert.level.value,
            price_at_signal=alert.price,
            stop_price=alert.stop_price,
            details={"category": alert.category, "title": alert.title, "detail": alert.detail},
        )
    except Exception as e:
        logger.debug("Signal journal write failed: %s", e)


# ---------------------------------------------------------------------------
# Core Monitors
# ---------------------------------------------------------------------------

def monitor_stops(positions: list[dict]) -> list[Alert]:
    """Check all positions against their trailing stops."""
    alerts = []
    pm = PositionManager()

    for pos in positions:
        ticker = pos["ticker"]
        entry_price = pos["entry_price"]
        entry_date = pos["entry_date"]
        quantity = pos.get("quantity", 1)
        target_price = None
        entry_score = pos.get("entry_score")
        current_stop = pos.get("current_stop")  # plan stop, written by ibkr_sync / trade_plan

        if pos.get("thesis"):
            thesis = pos["thesis"] if isinstance(pos["thesis"], dict) else {}
            target_price = thesis.get("target_price")

        highest_override = None
        if pos.get("stop_state"):
            ss = pos["stop_state"] if isinstance(pos["stop_state"], dict) else {}
            current_stop = ss.get("current_trailing_stop") or current_stop
            highest_override = ss.get("highest_price_since_entry")

        try:
            evaluation = pm.evaluate_exit(
                ticker=ticker,
                entry_price=entry_price,
                entry_date=entry_date,
                quantity=quantity,
                target_price=target_price,
                entry_score=entry_score,
                current_stop=current_stop,
                highest_override=highest_override,
            )

            if evaluation.signal == ExitSignal.SELL_NOW:
                alerts.append(Alert(
                    ticker=ticker,
                    level=AlertLevel.CRITICAL,
                    category="stop_breach",
                    title=f"STOP TRIGGERED — Exit {ticker}",
                    detail="; ".join(evaluation.reasoning[:3]),
                    price=evaluation.current_price,
                    stop_price=evaluation.new_stop_price or 0,
                    action="SELL_NOW",
                ))
            elif evaluation.signal == ExitSignal.TIGHTEN_STOP:
                alerts.append(Alert(
                    ticker=ticker,
                    level=AlertLevel.MEDIUM,
                    category="stop_tighten",
                    title=f"Tighten stop on {ticker}",
                    detail="; ".join(evaluation.degradation_flags[:3]),
                    price=evaluation.current_price,
                    stop_price=evaluation.new_stop_price or 0,
                    action="TIGHTEN_STOP",
                ))

            # Persist a raised stop on the position; stops only move up (p60)
            if evaluation.new_stop_price and evaluation.new_stop_price > (current_stop or 0):
                set_stop(ticker, evaluation.new_stop_price)

        except Exception as e:
            logger.error("Stop evaluation failed for %s: %s", ticker, e)

    return alerts


def monitor_news(positions: list[dict]) -> list[Alert]:
    """Scan news for negative signals on held positions."""
    alerts = []
    analyzer = NewsSentimentAnalyzer()

    for pos in positions:
        ticker = pos["ticker"]
        try:
            result = analyzer.analyze(ticker)
            if not result:
                continue

            bearish_count = getattr(result, "bearish_count", 0)
            bullish_count = getattr(result, "bullish_count", 0)
            net_score = getattr(result, "overall_sentiment", None)
            if net_score is None:
                net_score = getattr(result, "overall_score", 0.0) or 0.0

            # Alert on strong bearish news flow
            if bearish_count >= 4 and net_score < -0.3:
                articles = getattr(result, "articles", None) or getattr(result, "headlines", [])
                top_bearish = [
                    a for a in articles
                    if "bearish" in str(getattr(a, "sentiment_label", getattr(a, "sentiment", ""))).lower()
                    or (getattr(a, "sentiment_score", 0) or 0) < -0.1
                ][:3]
                detail_lines = [getattr(a, "title", str(a))[:100] for a in top_bearish]

                alerts.append(Alert(
                    ticker=ticker,
                    level=AlertLevel.HIGH,
                    category="news_signal",
                    title=f"Bearish news surge on {ticker} ({bearish_count} negative vs {bullish_count} positive)",
                    detail="\n".join(detail_lines) if detail_lines else f"Net sentiment score: {net_score:.2f}",
                    price=0,
                    action="REVIEW",
                ))
            elif bearish_count >= 3 and net_score < -0.15:
                alerts.append(Alert(
                    ticker=ticker,
                    level=AlertLevel.MEDIUM,
                    category="news_signal",
                    title=f"Negative news trend on {ticker} ({bearish_count} bearish headlines)",
                    detail=f"Net sentiment: {net_score:.2f}. Monitor for continuation.",
                    price=0,
                    action="REVIEW",
                ))

        except Exception as e:
            logger.debug("News scan failed for %s: %s", ticker, e)

    return alerts


def monitor_earnings(positions: list[dict]) -> list[Alert]:
    """Check earnings proximity for all positions."""
    alerts = []

    for pos in positions:
        ticker = pos["ticker"]
        try:
            t = yf.Ticker(ticker)
            cal = t.get_calendar()
            if not cal or "Earnings Date" not in cal:
                continue

            earnings_dates = cal.get("Earnings Date", [])
            if not earnings_dates:
                continue

            next_date = earnings_dates[0]
            if hasattr(next_date, "date"):
                next_date = next_date.date() if hasattr(next_date, "date") else next_date
            else:
                next_date = datetime.fromisoformat(str(next_date)).date()

            days_away = (next_date - date.today()).days
            if days_away < 0:
                continue

            if days_away <= 1:
                alerts.append(Alert(
                    ticker=ticker,
                    level=AlertLevel.HIGH,
                    category="earnings",
                    title=f"{ticker} earnings TOMORROW — decide: hold through or trim",
                    detail=f"Earnings on {next_date.isoformat()}. Consider tightening stop or taking partial profits.",
                    price=0,
                    action="TIGHTEN_STOP",
                ))
            elif days_away <= 2:
                alerts.append(Alert(
                    ticker=ticker,
                    level=AlertLevel.HIGH,
                    category="earnings",
                    title=f"{ticker} earnings in {days_away} days",
                    detail=f"Earnings on {next_date.isoformat()}. Position for the print or hedge with puts.",
                    price=0,
                    action="REVIEW",
                ))
            elif days_away <= 7:
                alerts.append(Alert(
                    ticker=ticker,
                    level=AlertLevel.LOW,
                    category="earnings",
                    title=f"{ticker} earnings in {days_away} days ({next_date.isoformat()})",
                    detail="Pre-earnings alert. Review position size and stop placement.",
                    price=0,
                    action="REVIEW",
                ))

        except Exception as e:
            logger.debug("Earnings check failed for %s: %s", ticker, e)

    return alerts


def monitor_analyst_revisions(positions: list[dict]) -> list[Alert]:
    """Detect analyst downgrades and target cuts."""
    alerts = []

    for pos in positions:
        ticker = pos["ticker"]
        try:
            t = yf.Ticker(ticker)
            info = t.info or {}

            # Check if target is below current price (downside from analysts)
            target = info.get("targetMeanPrice")
            current = info.get("currentPrice") or info.get("regularMarketPrice")
            rec = info.get("recommendationKey", "")

            if target and current and target < current:
                downside_pct = (target - current) / current * 100
                if downside_pct < -10:
                    alerts.append(Alert(
                        ticker=ticker,
                        level=AlertLevel.MEDIUM,
                        category="downgrade",
                        title=f"Analyst target BELOW price for {ticker}",
                        detail=f"Target ${target:.2f} vs current ${current:.2f} ({downside_pct:.1f}%). Rec: {rec}",
                        price=current,
                        action="REVIEW",
                    ))

            # Check for sell/underperform rating
            if rec in ("sell", "underperform", "strong_sell"):
                alerts.append(Alert(
                    ticker=ticker,
                    level=AlertLevel.HIGH,
                    category="downgrade",
                    title=f"Analyst consensus is {rec.upper()} on {ticker}",
                    detail=f"Consensus rating: {rec}. Target: ${target:.2f}" if target else f"Consensus: {rec}",
                    price=current or 0,
                    action="REVIEW",
                ))

        except Exception as e:
            logger.debug("Analyst check failed for %s: %s", ticker, e)

    return alerts


def monitor_volume_anomalies(positions: list[dict]) -> list[Alert]:
    """Detect unusual selling volume that may precede drops."""
    alerts = []

    for pos in positions:
        ticker = pos["ticker"]
        try:
            t = yf.Ticker(ticker)
            hist = t.history(period="1mo")
            if hist is None or len(hist) < 10:
                continue

            # Check if today's volume is 2x+ the 20-day average AND price is down
            avg_vol = float(hist["Volume"].tail(20).mean())
            today_vol = float(hist["Volume"].iloc[-1])
            today_change = (float(hist["Close"].iloc[-1]) - float(hist["Close"].iloc[-2])) / float(hist["Close"].iloc[-2])

            if today_vol > avg_vol * 2.5 and today_change < -0.02:
                alerts.append(Alert(
                    ticker=ticker,
                    level=AlertLevel.MEDIUM,
                    category="volume",
                    title=f"Unusual selling volume on {ticker}",
                    detail=(
                        f"Volume {today_vol/1e6:.1f}M vs avg {avg_vol/1e6:.1f}M "
                        f"({today_vol/avg_vol:.1f}x). Price {today_change*100:.1f}% today."
                    ),
                    price=float(hist["Close"].iloc[-1]),
                    action="REVIEW",
                ))

        except Exception as e:
            logger.debug("Volume check failed for %s: %s", ticker, e)

    return alerts


def monitor_correlation_contagion(positions: list[dict], triggered_tickers: list[str]) -> list[Alert]:
    """If a position stops out, check which other positions are highly correlated.

    Correlated positions (>0.75) should tighten stops when a peer triggers.
    This prevents cascade losses in concentrated sector bets.
    """
    alerts = []
    if not triggered_tickers:
        return alerts

    # Get 60-day returns for correlation
    tickers = [p["ticker"] for p in positions if p["ticker"] not in triggered_tickers]
    if not tickers:
        return alerts

    all_tickers = triggered_tickers + tickers
    try:
        import yfinance as yf
        data = yf.download(all_tickers, period="60d", progress=False)
        if data is None or data.empty:
            return alerts

        closes = data["Close"] if "Close" in data.columns else data
        returns = closes.pct_change().dropna()
        if len(returns) < 20:
            return alerts

        corr_matrix = returns.corr()

        for triggered in triggered_tickers:
            if triggered not in corr_matrix.columns:
                continue
            for other in tickers:
                if other not in corr_matrix.columns:
                    continue
                correlation = corr_matrix.loc[triggered, other]
                if correlation > 0.75:
                    alerts.append(Alert(
                        ticker=other,
                        level=AlertLevel.MEDIUM,
                        category="correlation_contagion",
                        title=f"Correlated with stopped-out {triggered} (r={correlation:.2f})",
                        detail=f"{other} has {correlation:.0%} correlation with {triggered} which just triggered a stop. Consider tightening.",
                        price=float(closes[other].iloc[-1]) if other in closes.columns else 0,
                        action="TIGHTEN_STOP",
                    ))
    except Exception as e:
        logger.debug("Correlation contagion check failed: %s", e)

    return alerts


def monitor_commodity_macro(macro: Optional[dict] = None) -> list[Alert]:
    """Evaluate commodity macro signals for portfolio-level headwinds.

    Reads the schema returned by commodities_signals.get_all_commodity_signals():
        {"commodities": {"crude_oil_wti": {"price", "change_1m_pct", "change_3m_pct", "trend"}, ...},
         "macro_notes": [...]}
    Also remains compatible with a legacy {"regime": "MACRO_HEADWIND", ...} dict.
    """
    if macro is None:
        from commodities_signals import get_all_commodity_signals
        macro = get_all_commodity_signals()
    if not isinstance(macro, dict):
        return []

    if macro.get("regime") == "MACRO_HEADWIND":
        score = macro.get("composite_score", 0.0)
        return [Alert(
            ticker="PORTFOLIO",
            level=AlertLevel.HIGH,
            category="macro_regime",
            title=f"Macro headwind detected (score: {score:.2f})",
            detail="; ".join(macro.get("equity_implications", [])[:3]),
            action="TIGHTEN_STOPS",
        )]

    commodities = macro.get("commodities") or {}
    notes = list(macro.get("macro_notes") or [])

    oil = commodities.get("crude_oil_wti") or {}
    brent = commodities.get("brent") or {}
    copper = commodities.get("copper") or {}
    gold = commodities.get("gold") or {}

    oil_1m = oil.get("change_1m_pct")
    brent_1m = brent.get("change_1m_pct")
    copper_1m = copper.get("change_1m_pct")
    gold_trend = gold.get("trend")

    triggers: list[str] = []
    if isinstance(oil_1m, (int, float)) and oil_1m > 8.0:
        triggers.append(f"WTI crude {oil_1m:+.1f}%/1m")
    elif isinstance(brent_1m, (int, float)) and brent_1m > 8.0:
        triggers.append(f"Brent crude {brent_1m:+.1f}%/1m")

    if isinstance(copper_1m, (int, float)) and copper_1m < -8.0 and gold_trend == "uptrend":
        triggers.append(f"Copper {copper_1m:+.1f}%/1m with Gold in uptrend (growth/haven headwind)")

    if not triggers:
        return []

    detail_parts = triggers + [n for n in notes if n not in triggers]
    return [Alert(
        ticker="PORTFOLIO",
        level=AlertLevel.HIGH,
        category="macro_regime",
        title=f"Commodity macro headwind: {', '.join(triggers)}",
        detail="; ".join(detail_parts[:3]),
        action="TIGHTEN_STOPS",
    )]


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_full_scan(positions: list[dict] = None) -> list[Alert]:
    """Run all monitors and return consolidated alerts sorted by severity."""
    if positions is None:
        positions = get_open_positions()

    if not positions:
        # Fallback: use the hardcoded portfolio from forensic_batch.py
        try:
            from forensic_batch import TICKERS, HOLDINGS
        except Exception as exc:
            logger.warning("forensic_batch not built: no holdings fallback, nothing to scan (%s)", exc)
            TICKERS, HOLDINGS = [], {}
        positions = []
        for t in HOLDINGS:
            try:
                ticker_obj = yf.Ticker(t)
                hist = ticker_obj.history(period="1y")
                if hist is not None and len(hist) > 0:
                    # Use 52-week low as proxy entry (conservative — avoids false SELL_NOW)
                    entry_proxy = float(hist["Low"].min())
                    positions.append({
                        "ticker": t, "entry_price": entry_proxy,
                        "entry_date": "2025-01-01", "quantity": 1,
                    })
            except Exception:
                positions.append({"ticker": t, "entry_price": 1, "entry_date": "2025-01-01", "quantity": 1})
        logger.info("No tracked positions in DB — using HOLDINGS from forensic_batch (%d tickers)", len(positions))

    logger.info("Scanning %d positions...", len(positions))

    all_alerts: list[Alert] = []

    # Phase 1: Stop monitoring (most critical)
    logger.info("Phase 1: Checking trailing stops...")
    stop_alerts = monitor_stops(positions)
    all_alerts.extend(stop_alerts)

    # Phase 1b: Correlation contagion (if any stops triggered)
    triggered = [a.ticker for a in stop_alerts if a.action == "SELL_NOW"]
    if triggered:
        logger.info("Phase 1b: Checking correlation contagion for %s...", triggered)
        all_alerts.extend(monitor_correlation_contagion(positions, triggered))

    # Phase 2: News signals
    logger.info("Phase 2: Scanning news sentiment...")
    all_alerts.extend(monitor_news(positions))

    # Phase 3: Earnings proximity
    logger.info("Phase 3: Checking earnings calendar...")
    all_alerts.extend(monitor_earnings(positions))

    # Phase 4: Analyst revisions
    logger.info("Phase 4: Checking analyst consensus...")
    all_alerts.extend(monitor_analyst_revisions(positions))

    # Phase 5: Volume anomalies
    logger.info("Phase 5: Checking volume anomalies...")
    all_alerts.extend(monitor_volume_anomalies(positions))

    # Phase 6: Commodity macro overlay
    logger.info("Phase 6: Checking commodity signals...")
    try:
        all_alerts.extend(monitor_commodity_macro())
    except Exception as e:
        logger.debug("Commodity signals failed: %s", e)

    # Sort by severity (CRITICAL first)
    severity_order = {AlertLevel.CRITICAL: 0, AlertLevel.HIGH: 1, AlertLevel.MEDIUM: 2, AlertLevel.LOW: 3}
    all_alerts.sort(key=lambda a: severity_order.get(a.level, 99))

    # Log system health
    try:
        log_system_health("scan_complete", f"{len(all_alerts)} alerts from {len(positions)} positions")
    except Exception:
        pass

    return all_alerts


def is_market_hours() -> bool:
    """Check if within monitoring window (Mon-Fri, 7:30-16:00 ET).

    Starts 2 hours before market open to catch pre-market moves,
    overnight news, and earnings releases before the bell.
    """
    from zoneinfo import ZoneInfo
    now = datetime.now(ZoneInfo("America/New_York"))
    if now.weekday() >= 5:
        return False
    scan_start = now.replace(hour=7, minute=30, second=0, microsecond=0)
    market_close = now.replace(hour=16, minute=0, second=0, microsecond=0)
    return scan_start <= now <= market_close


def daemon_loop(interval: int = 300) -> None:
    """Run scan continuously during market hours."""
    logger.info("Stop Monitor daemon started. Interval: %ds", interval)
    logger.info("Will scan during US market hours (Mon-Fri 9:30-16:00 ET)")

    while True:
        if is_market_hours():
            try:
                alerts = run_full_scan()
                if alerts:
                    logger.info("Found %d alerts", len(alerts))
                    for alert in alerts:
                        deliver_alert(alert)
                else:
                    logger.info("All clear — no alerts triggered")
            except Exception as e:
                logger.error("Scan failed: %s", e, exc_info=True)
        else:
            logger.debug("Market closed — sleeping")

        time.sleep(interval)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_report(alerts: list[Alert]) -> None:
    """Print a formatted alert report to stdout."""
    if not alerts:
        print("\n✓ All positions clear — no alerts triggered.\n")
        return

    print(f"\n{'='*80}")
    print(f"  POSITION MONITOR REPORT — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  {len(alerts)} alert(s) detected")
    print(f"{'='*80}\n")

    for alert in alerts:
        emoji = {"CRITICAL": "🚨", "HIGH": "⚠️", "MEDIUM": "📊", "LOW": "ℹ️"}.get(alert.level.value, "•")
        print(f"  {emoji} [{alert.level.value}] {alert.ticker} — {alert.category}")
        print(f"     {alert.title}")
        if alert.detail:
            for line in alert.detail.split("\n")[:3]:
                print(f"     {line}")
        if alert.price:
            print(f"     Price: ${alert.price:.2f}" + (f" | Stop: ${alert.stop_price:.2f}" if alert.stop_price else ""))
        print(f"     → Action: {alert.action}")
        print()

    # Summary
    critical = sum(1 for a in alerts if a.level == AlertLevel.CRITICAL)
    high = sum(1 for a in alerts if a.level == AlertLevel.HIGH)
    if critical:
        print(f"  ⛔ {critical} CRITICAL alert(s) — IMMEDIATE ACTION REQUIRED")
    if high:
        print(f"  ⚠️  {high} HIGH priority alert(s) — review today")
    print(f"\n{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(description="Position Stop Monitor & Alert Daemon")
    parser.add_argument("--daemon", action="store_true", help="Run continuously during market hours")
    parser.add_argument("--interval", type=int, default=300, help="Scan interval in seconds (default: 300)")
    parser.add_argument("--force", action="store_true", help="Run even outside market hours")
    args = parser.parse_args()

    os.makedirs(os.path.join(ROOT, "cache"), exist_ok=True)

    if args.daemon:
        daemon_loop(interval=args.interval)
    else:
        alerts = run_full_scan()
        print_report(alerts)
        for alert in alerts:
            if alert.level in (AlertLevel.CRITICAL, AlertLevel.HIGH):
                deliver_alert(alert)


if __name__ == "__main__":
    main()
