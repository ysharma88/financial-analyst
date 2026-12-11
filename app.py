"""Streamlit dashboard for the Financial Analyst stock analysis tool."""

import streamlit as st
import plotly.graph_objects as go

# ── Auto-keyed plotly_chart wrapper ──────────────────────────────────────────
# Streamlit requires unique keys when the same chart appears multiple times.
# This wrapper auto-generates a key from a running counter so callers never
# need to think about it. Replace st.plotly_chart → _plotly_chart everywhere.
_plotly_chart_counter = [0]

def _plotly_chart(fig, **kwargs):
    _plotly_chart_counter[0] += 1
    kwargs.setdefault("width", "stretch")
    kwargs.setdefault("key", f"_pc_{_plotly_chart_counter[0]}")
    st.plotly_chart(fig, **kwargs)
# ─────────────────────────────────────────────────────────────────────────────
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import hmac
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import date

from dotenv import load_dotenv
load_dotenv()

# On Streamlit Cloud, secrets live in st.secrets — push them into os.environ
# so all downstream modules that call os.getenv() pick them up automatically.
try:
    for _k in ("ANTHROPIC_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID",
               "DISCORD_BOT_TOKEN", "DISCORD_CHANNEL_ID"):
        if _k in st.secrets and not os.environ.get(_k):
            os.environ[_k] = st.secrets[_k]
except Exception:
    pass

from data_fetcher import StockDataFetcher
from fundamental_analysis import FundamentalAnalyzer
from technical_analysis import TechnicalAnalyzer
from recommendation_engine import HolisticRecommendation
from risk_management import RiskManager
from macro_analysis import MacroAnalyzer
from sector_analysis import SectorAnalyzer, SECTOR_ETFS
from stock_screener import StockScreener
from news_sentiment import NewsSentimentAnalyzer
from governance_redflags import GovernanceAnalyzer
from reasoning_engine import ReasoningEngine
from quality_scores import QualityScorer
from dcf_model import DCFValuator
from peer_comps import PeerComparator
from options_analysis import OptionsAnalyzer
import institutional_risk as _inst_risk
import alternative_data as _alt_data
import forensic_nlp as _forensic

from earnings_quality import EarningsQualityAnalyzer
from capital_efficiency import CapitalEfficiencyAnalyzer
from technical_enhanced import TechnicalEnhancedAnalyzer
from credit_conditions import CreditConditionsAnalyzer
from portfolio_risk import PortfolioRiskAnalyzer
from sector_metrics import SectorMetricsAnalyzer


import re as _re


def _md_to_html(text: str) -> str:
    """Convert the light markdown our analyzers emit into HTML, so it renders
    correctly when injected into an unsafe_allow_html <div> (Streamlit does NOT
    parse markdown inside raw HTML). Handles **bold**, *italic*, and newlines.

    This is the project-wide fix for the 'literal asterisks' bug: analyzer text
    (bull/bear cases, summaries, action plans) carries **Pillar**: markers that
    were showing raw because they were dropped into HTML rather than st.markdown.
    """
    if text is None:
        return ""
    s = str(text)
    # **bold** -> <b>bold</b>  (non-greedy, must run before single-* italic)
    s = _re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    # *italic* -> <i>italic</i>
    s = _re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", s)
    s = s.replace("\n", "<br>")
    return s


def _split_labeled_points(text: str) -> list[str]:
    """Break a run-on '**A**: x. **B**: y.' string into individual labeled
    points so the UI can render them as a readable list instead of one dense
    sentence. Falls back to a single-item list when there are no ** labels."""
    if not text:
        return []
    s = str(text)
    # Strip a leading lead-in like 'If the bull case plays out: ' / 'Key downside risks: '
    lead = _re.match(r"^(.*?:\s*)(?=\*\*)", s)
    if lead:
        s = s[lead.end():]
    # Split before each '**Label**' marker
    chunks = _re.split(r"(?=\*\*[^*]+\*\*\s*:)", s)
    points = [c.strip().rstrip(".").strip() for c in chunks if c.strip()]
    return points or [s.strip()]


def _flag_text(flag) -> str:
    """Human-readable text for a red-flag / quality-flag object OR plain string.
    Fixes the 'RedFlag(category=..., title=...)' dataclass-repr leak: prefers a
    'Title: detail' shape, then any title/detail/message attr, else str()."""
    if isinstance(flag, str):
        return flag
    title = getattr(flag, "title", None)
    detail = getattr(flag, "detail", None) or getattr(flag, "message", None) \
        or getattr(flag, "description", None)
    if title and detail:
        return f"{title}: {detail}"
    return str(title or detail or flag)


def send_telegram_test_message(bot_token: str, chat_id: str, message: str) -> tuple[bool, str]:
    try:
        payload = urllib.parse.urlencode({
            "chat_id": chat_id,
            "text": message,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{bot_token}/sendMessage",
            data=payload,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status == 200:
                return True, "Test message sent successfully."
            return False, f"Telegram API returned status {resp.status}"
    except Exception as exc:
        return False, f"Failed to send message: {exc}"


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Financial Analyst",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* ── Research Report Typography ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    /* NOTE: base theme colors (dark navy bg, indigo accent, text) now live in
       .streamlit/config.toml. The Inter @import/font-family above stays here
       because config.toml cannot load a webfont. */

    /* Sidebar: border + compact type (background comes from config.toml) */
    section[data-testid="stSidebar"] { border-right: 1px solid rgba(255,255,255,0.06); }
    section[data-testid="stSidebar"] * { font-size: 0.85rem; }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: rgba(15, 17, 30, 0.8);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 8px;
        padding: 10px 14px;
    }
    div[data-testid="stMetric"] label { font-size: 0.72rem !important; color: #a6acb2 !important; text-transform: uppercase; letter-spacing: 0.06em; }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] { font-size: 1.15rem !important; font-weight: 600; }

    /* Report section headers */
    .rpt-section {
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #9aa0a6;
        border-bottom: 1px solid rgba(255,255,255,0.06);
        padding-bottom: 0.3rem;
        margin: 1.4rem 0 0.8rem 0;
    }

    /* Verdict banner */
    .verdict-banner {
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
    }

    /* Ticker header */
    .ticker-name { font-size: 1.6rem; font-weight: 700; color: #fff; line-height: 1.2; }
    .ticker-sub  { font-size: 0.82rem; color: #9aa0a6; margin-top: 0.1rem; letter-spacing: 0.02em; }
    .ticker-price { font-size: 2rem; font-weight: 700; }

    /* Divider */
    hr { border-color: rgba(255,255,255,0.06) !important; }

    /* Tab strip */
    button[data-baseweb="tab"] { font-size: 0.8rem !important; padding: 0.4rem 0.9rem !important; }

    /* Progress bar */
    div[data-testid="stProgress"] > div { background: rgba(102,126,234,0.3); }

    /* Watchlist chip */
    .wl-chip {
        display:inline-block; padding:0.25rem 0.65rem;
        background:rgba(102,126,234,0.12); border:1px solid rgba(102,126,234,0.25);
        border-radius:20px; color:#9fa8da; font-size:0.78rem;
        margin:0.15rem; cursor:pointer;
    }

    /* Score bar */
    .score-row { display:flex; align-items:center; gap:0.5rem; margin-bottom:0.2rem; font-size:0.82rem; }
    .score-label { color:#aaa; width:100px; flex-shrink:0; }
    .score-track { flex:1; height:5px; background:rgba(255,255,255,0.07); border-radius:3px; }
    .score-fill  { height:5px; border-radius:3px; }
    .score-val   { color:#ccc; width:44px; text-align:right; flex-shrink:0; }

    /* Rank card */
    .rank-card {
        background: rgba(15,17,30,0.7);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.5rem;
        transition: border-color 0.15s;
    }
    .rank-card:hover { border-color: rgba(102,126,234,0.35); }

    /* SR level pill */
    .sr-pill {
        display:inline-flex; align-items:center; gap:0.4rem;
        padding:0.25rem 0.65rem; border-radius:6px;
        font-size:0.8rem; font-weight:600; margin:0.15rem;
    }

    /* Info badge */
    .badge {
        display:inline-block; padding:0.15rem 0.5rem; border-radius:4px;
        font-size:0.72rem; font-weight:600; letter-spacing:0.04em;
    }

    /* Hide Streamlit footer only — keep header for sidebar toggle */
    #MainMenu {visibility:hidden;}
    footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Authentication gate
# ---------------------------------------------------------------------------
_DEFAULT_AUTHORIZED_EMAIL = "yogesh.gwalior@gmail.com"


def _authorised_email() -> str:
    """Owner email: env AUTHORIZED_EMAIL, else secrets, else the default."""
    email = (os.getenv("AUTHORIZED_EMAIL", "") or "").strip()
    if not email:
        try:
            email = str(st.secrets.get("AUTHORIZED_EMAIL", "")).strip()
        except Exception:
            email = ""
    return email or _DEFAULT_AUTHORIZED_EMAIL


def _password_gate() -> bool:
    """Lightweight password gate for when Google OIDC isn't configured.

    Returns True if access is granted (correct password already entered this
    session, or no password configured => open dev mode), False if the caller
    should st.stop(). The authorised email is shown for context but the actual
    check is the shared password — this gates ACCESS, it does not verify
    identity (that's what the Google OIDC path upgrades to).

    Config (first found wins): env APP_PASSWORD, else st.secrets["APP_PASSWORD"].
    Authorised email: env AUTHORIZED_EMAIL, else secrets, else a sensible default.
    """
    password = (os.getenv("APP_PASSWORD", "") or "").strip()
    if not password:
        try:
            password = str(st.secrets.get("APP_PASSWORD", "")).strip()
        except Exception:
            password = ""
    if not password:
        return True  # no password set anywhere -> open, no password enforced

    authorised_email = _authorised_email()

    if st.session_state.get("_pw_ok"):
        return True

    st.markdown(
        "<div style='display:flex;flex-direction:column;align-items:center;"
        "justify-content:center;height:60vh;gap:1rem'>"
        "<span style='font-size:2.8rem'>📊</span>"
        "<h1 style='font-size:1.6rem;margin:0'>Financial Analyst</h1>"
        f"<p style='color:#b2b8be;margin:0'>Restricted access — authorised for "
        f"<b>{authorised_email}</b></p></div>",
        unsafe_allow_html=True,
    )
    col_l, col_mid, col_r = st.columns([2, 3, 2])
    with col_mid:
        entered = st.text_input("Password", type="password", key="_pw_input",
                                label_visibility="collapsed", placeholder="Enter password")
        if st.button("Unlock", width="stretch", type="primary"):
            if hmac.compare_digest(entered.encode("utf-8"), password.encode("utf-8")):
                st.session_state["_pw_ok"] = True
                st.rerun()
            else:
                st.error("Incorrect password.")
    return bool(st.session_state.get("_pw_ok"))


def _auth_is_configured() -> bool:
    """True only if a Google OIDC [auth] block exists in secrets.toml.

    st.secrets raises StreamlitSecretNotFoundError when NO secrets.toml exists
    anywhere (not just when the [auth] key is absent). Any failure to read
    secrets means "auth not configured" — local dev then runs without OAuth.
    """
    try:
        return "auth" in st.secrets
    except Exception:
        return False


def _auth_gate():
    """Block unauthenticated / unauthorised users before rendering anything.

    Two modes:
      1. Production (Streamlit Cloud with [auth] in secrets.toml):
         - Requires Google OIDC login.
         - Approved email list is read from st.secrets["APPROVED_EMAILS"]
           (comma-separated string or TOML array).
      2. Development (no [auth] block in secrets.toml):
         - st.user.is_logged_in is always False; auth is skipped so local
           dev works without OAuth credentials.
    """
    auth_configured = _auth_is_configured()

    if not auth_configured:
        # No Google OIDC configured. Fall back to a simple password gate if one
        # is set (APP_PASSWORD in .env or secrets), so the app can be locked on
        # localhost without full OAuth. If no password is set either, this is
        # open local-dev mode.
        if not _password_gate():
            st.stop()
        return

    if not st.user.is_logged_in:
        st.markdown(
            "<div style='display:flex;flex-direction:column;align-items:center;"
            "justify-content:center;height:80vh;gap:1.2rem'>"
            "<span style='font-size:2.8rem'>📊</span>"
            "<h1 style='font-size:1.6rem;margin:0'>Financial Analyst</h1>"
            "<p style='color:#b2b8be;margin:0'>Restricted access — sign in to continue</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        col_l, col_btn, col_r = st.columns([3, 2, 3])
        with col_btn:
            st.button(
                "Sign in with Google",
                on_click=st.login,
                kwargs={"provider": "google"},
                width="stretch",
                type="primary",
            )
        st.stop()

    # ── Authorisation: check email against approved list ────────────────────
    user_email = (st.user.get("email") or "").strip().lower()

    raw_approved = st.secrets.get("APPROVED_EMAILS", "")
    if isinstance(raw_approved, str):
        approved = {e.strip().lower() for e in raw_approved.split(",") if e.strip()}
    else:
        # TOML array: ["a@b.com", "c@d.com"]
        approved = {e.strip().lower() for e in raw_approved if e.strip()}

    # Fail closed: an empty approved list falls back to the owner email, and an
    # unknown or empty user email is always denied.
    if not approved:
        approved = {_authorised_email().lower()}
    if user_email not in approved:
        st.error(
            f"Access denied. **{user_email or 'Unknown user'}** is not on the approved list.\n\n"
            "Contact the administrator to request access."
        )
        st.button("Sign out", on_click=st.logout, type="secondary")
        st.stop()


_auth_gate()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    # ── Logo ──
    st.markdown(
        "<div style='padding:0.8rem 0 0.4rem 0'>"
        "<span style='font-size:1.3rem;font-weight:700;color:#fff'>📊 Financial Analyst</span><br>"
        "<span style='font-size:0.72rem;color:#9aa0a6;letter-spacing:0.06em;text-transform:uppercase'>"
        "Equity Research Platform</span></div>",
        unsafe_allow_html=True,
    )

    # ── User info + logout (only shown when auth is active) ──────────────────
    if _auth_is_configured() and st.user.is_logged_in:
        _uname = st.user.get("name") or st.user.get("email") or "User"
        _uemail = st.user.get("email") or ""
        st.markdown(
            f"<div style='padding:0.3rem 0 0.6rem;font-size:0.78rem;color:#aaa'>"
            f"Signed in as <b style='color:#fff'>{_uname}</b>"
            + (f"<br><span style='color:#9aa0a6'>{_uemail}</span>" if _uemail else "")
            + "</div>",
            unsafe_allow_html=True,
        )
        st.button("Sign out", on_click=st.logout, width="stretch", key="_sidebar_logout")

    st.divider()

    # ── Config paths ──
    config_dir = os.path.join(os.path.dirname(__file__), "config")
    tracker_file_path    = os.path.join(config_dir, "ui_tracked_stocks.json")
    alert_config_path    = os.path.join(config_dir, "alert_settings.json")
    telegram_config_path = os.path.join(config_dir, "telegram_credentials.json")

    # ── Watchlists ──
    WATCHLISTS = {
        "Mag 7":      "AAPL, MSFT, GOOGL, AMZN, NVDA, META, TSLA",
        "FAANG":      "META, AAPL, AMZN, NFLX, GOOGL",
        "Index ETFs": "SPY, QQQ, IWM, DIA, GLD",
        "China Tech": "BABA, JD, BIDU, PDD, NTES",
        "Financials": "JPM, BAC, GS, MS, BRK-B",
    }
    with st.expander("⚡ Quick Watchlists"):
        for wl_name, wl_tickers in WATCHLISTS.items():
            if st.button(wl_name, width="stretch"):
                st.session_state["_ticker_prefill"] = wl_tickers

    # ── Ticker input ──
    st.markdown("<div class='rpt-section'>SECURITIES</div>", unsafe_allow_html=True)

    if "ui_tracked_symbols" not in st.session_state:
        loaded_symbols = []
        if os.path.exists(tracker_file_path):
            try:
                with open(tracker_file_path, "r", encoding="utf-8") as fh:
                    payload = json.load(fh)
                raw = payload.get("symbols", []) if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
                loaded_symbols = [str(s).upper() for s in raw if str(s).strip()]
            except Exception:
                loaded_symbols = []
        st.session_state["ui_tracked_symbols"] = loaded_symbols

    _prefill = st.session_state.pop("_ticker_prefill", None)
    if _prefill:
        st.session_state["ticker_input"] = _prefill
    elif "ticker_input" not in st.session_state:
        st.session_state["ticker_input"] = (
            ",".join(st.session_state["ui_tracked_symbols"])
            if st.session_state["ui_tracked_symbols"] else "AAPL"
        )

    ticker_input = st.text_area(
        "Tickers",
        height=68,
        placeholder="AAPL, MSFT, GOOGL ...",
        help="Comma-separated. Max 5 at a time to avoid rate limits.",
        label_visibility="collapsed",
    )

    # Watchlist tracker (compact)
    with st.expander("📌 Saved Watchlist"):
        tracker_symbol = st.text_input("Add ticker", value="", placeholder="TSLA", label_visibility="collapsed")
        tc1, tc2, tc3 = st.columns(3)
        with tc1:
            if st.button("Add", width="stretch"):
                sym = tracker_symbol.strip().upper()
                if sym and sym not in st.session_state["ui_tracked_symbols"]:
                    st.session_state["ui_tracked_symbols"].append(sym)
        with tc2:
            if st.button("Load", width="stretch"):
                st.session_state["_ticker_prefill"] = ",".join(st.session_state["ui_tracked_symbols"])
                st.rerun()
        with tc3:
            if st.button("Clear", width="stretch"):
                st.session_state["ui_tracked_symbols"] = []
        if st.session_state["ui_tracked_symbols"]:
            st.caption(", ".join(st.session_state["ui_tracked_symbols"]))
            if st.button("💾 Save", width="stretch"):
                os.makedirs(os.path.dirname(tracker_file_path), exist_ok=True)
                with open(tracker_file_path, "w", encoding="utf-8") as fh:
                    json.dump({"symbols": st.session_state["ui_tracked_symbols"]}, fh, indent=2)
                st.success("Saved.")

    # ── Analysis parameters ──
    st.markdown("<div class='rpt-section'>PARAMETERS</div>", unsafe_allow_html=True)

    period = st.selectbox(
        "Period",
        ["6mo", "1y", "2y", "5y"],
        index=1,
        help="Historical period for technical analysis",
    )
    fundamental_weight = st.slider(
        "Fundamental Weight %",
        min_value=0, max_value=100, value=50, step=5,
        help="Balance between fundamental and technical scoring",
    )
    technical_weight = 100 - fundamental_weight
    st.caption(f"Technical: {technical_weight}%  |  Fundamental: {fundamental_weight}%")

    # Execution strategy
    strategy_options = ["VWAP", "TWAP", "POV", "IS"]
    selected_strategy = st.selectbox(
        "Execution",
        strategy_options,
        index=0,
        help="Order execution algorithm",
    )
    strategy_blurb = {
        "VWAP": "Volume-weighted — best for liquid names",
        "TWAP": "Time-sliced — stealth in illiquid names",
        "POV":  "Participate-at-volume — adapts to flow",
        "IS":   "Implementation Shortfall — minimise slippage",
    }
    st.caption(strategy_blurb[selected_strategy])

    # ── Analyze button ──
    st.markdown("<br>", unsafe_allow_html=True)
    analyze_btn = st.button("🔍 Analyze", type="primary", width="stretch")

    # ── Cache status ──
    try:
        import cache as _cache_mod
        _cache_db = os.path.join(os.path.dirname(__file__), "cache", "yfinance_cache.db")
        if os.path.exists(_cache_db):
            _mtime = os.path.getmtime(_cache_db)
            from datetime import datetime as _dt
            _last = _dt.fromtimestamp(_mtime).strftime("%H:%M")
            st.caption(f"Cache last updated: {_last}")
        else:
            st.caption("Cache: empty")
    except Exception:
        pass

    # ── Integrations (collapsed) ──
    st.markdown("<div class='rpt-section'>INTEGRATIONS</div>", unsafe_allow_html=True)

    with st.expander("🔔 Alert Settings"):
        if "alert_settings" not in st.session_state:
            default_alerts = {
                "poll_seconds": 300,
                "price_jump_threshold_pct": 1.2,
                "atr_spike_threshold_pct": 20.0,
                "momentum_spike_abs_pct": 2.5,
                "fundamental": {
                    "debt_to_equity_gte": 2.0, "roe_lt": 0.15,
                    "dividend_payout_gt": 0.75, "peg_lt": 1.0,
                    "price_to_sales_gt": 50.0, "wacc_assumed": 0.10,
                },
                "technical": {"rsi_overbought": 70.0, "rsi_oversold": 30.0, "atr_spike_vs_median_pct": 25.0},
                "macro": {"vix_crisis_gt": 30.0, "vix_calm_lt": 20.0, "buffett_indicator_gt": 120.0, "inflation_surprise_abs_gt": 0.2},
                "institutional": {"ownership_change_gt_pct": 5.0, "sentiment_abs_gt": 0.225, "earnings_revision_bottom_pct": 40.0},
                "macro_inputs": {"buffett_indicator_pct": None, "us10y": None, "us2y": None, "inflation_surprise_pct": None},
                "institutional_inputs": {"ownership_change_pct": None, "sentiment_score": None, "earnings_revision_percentile": None},
            }
            if os.path.exists(alert_config_path):
                try:
                    with open(alert_config_path, "r", encoding="utf-8") as fh:
                        payload = json.load(fh)
                    if isinstance(payload, dict):
                        default_alerts.update(payload)
                except Exception:
                    pass
            st.session_state["alert_settings"] = default_alerts

        a1, a2 = st.columns(2)
        poll_seconds_ui = a1.number_input("Poll (s)", min_value=10, max_value=3600,
            value=int(st.session_state["alert_settings"].get("poll_seconds", 300)), step=10)
        price_jump_ui = a2.number_input("Price jump %", min_value=0.1, max_value=20.0,
            value=float(st.session_state["alert_settings"].get("price_jump_threshold_pct", 1.2)), step=0.1)
        a3, a4 = st.columns(2)
        atr_spike_ui = a3.number_input("ATR spike %", min_value=1.0, max_value=200.0,
            value=float(st.session_state["alert_settings"].get("atr_spike_threshold_pct", 20.0)), step=1.0)
        momentum_shift_ui = a4.number_input("Momentum pts", min_value=0.1, max_value=50.0,
            value=float(st.session_state["alert_settings"].get("momentum_spike_abs_pct", 2.5)), step=0.1)

        with st.expander("Advanced Fundamental Thresholds"):
            f1, f2 = st.columns(2)
            de_ui = f1.number_input("D/E >=", min_value=0.0, max_value=20.0, value=float(st.session_state["alert_settings"].get("fundamental", {}).get("debt_to_equity_gte", 2.0)), step=0.1)
            roe_ui = f2.number_input("ROE <", min_value=0.0, max_value=1.0, value=float(st.session_state["alert_settings"].get("fundamental", {}).get("roe_lt", 0.15)), step=0.01)
            f3, f4 = st.columns(2)
            payout_ui = f3.number_input("Payout >", min_value=0.0, max_value=2.0, value=float(st.session_state["alert_settings"].get("fundamental", {}).get("dividend_payout_gt", 0.75)), step=0.01)
            peg_ui = f4.number_input("PEG <", min_value=0.0, max_value=10.0, value=float(st.session_state["alert_settings"].get("fundamental", {}).get("peg_lt", 1.0)), step=0.1)
            f5, f6 = st.columns(2)
            ps_ui = f5.number_input("P/S >", min_value=0.0, max_value=500.0, value=float(st.session_state["alert_settings"].get("fundamental", {}).get("price_to_sales_gt", 50.0)), step=1.0)
            wacc_ui = f6.number_input("WACC", min_value=0.0, max_value=1.0, value=float(st.session_state["alert_settings"].get("fundamental", {}).get("wacc_assumed", 0.10)), step=0.01)

        with st.expander("Advanced Technical Thresholds"):
            t1, t2 = st.columns(2)
            rsi_over_ui = t1.number_input("RSI overbought", min_value=50.0, max_value=100.0, value=float(st.session_state["alert_settings"].get("technical", {}).get("rsi_overbought", 70.0)), step=1.0)
            rsi_under_ui = t2.number_input("RSI oversold", min_value=0.0, max_value=50.0, value=float(st.session_state["alert_settings"].get("technical", {}).get("rsi_oversold", 30.0)), step=1.0)
            atr_median_ui = st.number_input("ATR vs median %", min_value=1.0, max_value=200.0, value=float(st.session_state["alert_settings"].get("technical", {}).get("atr_spike_vs_median_pct", 25.0)), step=1.0)

        with st.expander("Macro Thresholds + Inputs"):
            m1, m2 = st.columns(2)
            vix_crisis_ui = m1.number_input("VIX crisis >", min_value=5.0, max_value=100.0, value=float(st.session_state["alert_settings"].get("macro", {}).get("vix_crisis_gt", 30.0)), step=1.0)
            vix_calm_ui = m2.number_input("VIX calm <", min_value=5.0, max_value=50.0, value=float(st.session_state["alert_settings"].get("macro", {}).get("vix_calm_lt", 20.0)), step=1.0)
            buffett_th_ui = st.number_input("Buffett ind. %", min_value=50.0, max_value=500.0, value=float(st.session_state["alert_settings"].get("macro", {}).get("buffett_indicator_gt", 120.0)), step=5.0)
            inflation_abs_ui = st.number_input("Inflation surprise", min_value=0.0, max_value=5.0, value=float(st.session_state["alert_settings"].get("macro", {}).get("inflation_surprise_abs_gt", 0.2)), step=0.1)
            macro_input_default = st.session_state["alert_settings"].get("macro_inputs", {})
            buffett_input_ui = st.text_input("Buffett current", value="" if macro_input_default.get("buffett_indicator_pct") is None else str(macro_input_default.get("buffett_indicator_pct")))
            us10_input_ui  = st.text_input("US 10Y yield", value="" if macro_input_default.get("us10y") is None else str(macro_input_default.get("us10y")))
            us2_input_ui   = st.text_input("US 2Y yield", value="" if macro_input_default.get("us2y") is None else str(macro_input_default.get("us2y")))
            inflation_input_ui = st.text_input("Inflation surprise", value="" if macro_input_default.get("inflation_surprise_pct") is None else str(macro_input_default.get("inflation_surprise_pct")))

        with st.expander("Institutional Thresholds + Inputs"):
            i1, i2 = st.columns(2)
            own_th_ui = i1.number_input("Ownership chg %", min_value=0.0, max_value=100.0, value=float(st.session_state["alert_settings"].get("institutional", {}).get("ownership_change_gt_pct", 5.0)), step=0.5)
            sent_th_ui = i2.number_input("Sentiment abs", min_value=0.0, max_value=1.0, value=float(st.session_state["alert_settings"].get("institutional", {}).get("sentiment_abs_gt", 0.225)), step=0.01)
            rev_th_ui = st.number_input("Earnings rev. %ile", min_value=1.0, max_value=100.0, value=float(st.session_state["alert_settings"].get("institutional", {}).get("earnings_revision_bottom_pct", 40.0)), step=1.0)
            inst_input_default = st.session_state["alert_settings"].get("institutional_inputs", {})
            own_input_ui  = st.text_input("Ownership chg now", value="" if inst_input_default.get("ownership_change_pct") is None else str(inst_input_default.get("ownership_change_pct")))
            sent_input_ui = st.text_input("Sentiment now", value="" if inst_input_default.get("sentiment_score") is None else str(inst_input_default.get("sentiment_score")))
            rev_input_ui  = st.text_input("Earnings rev. now", value="" if inst_input_default.get("earnings_revision_percentile") is None else str(inst_input_default.get("earnings_revision_percentile")))

        if st.button("Save Alert Settings", width="stretch"):
            def _to_float_or_none(v):
                try:
                    s = str(v).strip()
                    return None if s == "" else float(s)
                except Exception:
                    return None
            st.session_state["alert_settings"] = {
                "poll_seconds": int(poll_seconds_ui),
                "price_jump_threshold_pct": float(price_jump_ui),
                "atr_spike_threshold_pct": float(atr_spike_ui),
                "momentum_spike_abs_pct": float(momentum_shift_ui),
                "fundamental": {"debt_to_equity_gte": float(de_ui), "roe_lt": float(roe_ui), "dividend_payout_gt": float(payout_ui), "peg_lt": float(peg_ui), "price_to_sales_gt": float(ps_ui), "wacc_assumed": float(wacc_ui)},
                "technical": {"rsi_overbought": float(rsi_over_ui), "rsi_oversold": float(rsi_under_ui), "atr_spike_vs_median_pct": float(atr_median_ui)},
                "macro": {"vix_crisis_gt": float(vix_crisis_ui), "vix_calm_lt": float(vix_calm_ui), "buffett_indicator_gt": float(buffett_th_ui), "inflation_surprise_abs_gt": float(inflation_abs_ui)},
                "institutional": {"ownership_change_gt_pct": float(own_th_ui), "sentiment_abs_gt": float(sent_th_ui), "earnings_revision_bottom_pct": float(rev_th_ui)},
                "macro_inputs": {"buffett_indicator_pct": _to_float_or_none(buffett_input_ui), "us10y": _to_float_or_none(us10_input_ui), "us2y": _to_float_or_none(us2_input_ui), "inflation_surprise_pct": _to_float_or_none(inflation_input_ui)},
                "institutional_inputs": {"ownership_change_pct": _to_float_or_none(own_input_ui), "sentiment_score": _to_float_or_none(sent_input_ui), "earnings_revision_percentile": _to_float_or_none(rev_input_ui)},
            }
            os.makedirs(config_dir, exist_ok=True)
            with open(alert_config_path, "w", encoding="utf-8") as fh:
                json.dump(st.session_state["alert_settings"], fh, indent=2)
            st.success("Saved.")

    with st.expander("✈️ Telegram Alerts"):
        if "telegram_credentials" not in st.session_state:
            creds = {"bot_token": os.getenv("TELEGRAM_BOT_TOKEN", ""), "chat_id": os.getenv("TELEGRAM_CHAT_ID", "")}
            if not creds["bot_token"] and os.path.exists(telegram_config_path):
                try:
                    with open(telegram_config_path, "r", encoding="utf-8") as fh:
                        payload = json.load(fh)
                    if isinstance(payload, dict):
                        creds["bot_token"] = str(payload.get("bot_token", "")).strip()
                        creds["chat_id"] = str(payload.get("chat_id", "")).strip()
                except Exception:
                    pass
            st.session_state["telegram_credentials"] = creds

        bot_token_ui = st.text_input("Bot Token", value=st.session_state["telegram_credentials"].get("bot_token", ""),
            type="password", help="Token from @BotFather")
        chat_id_ui = st.text_input("Chat ID", value=st.session_state["telegram_credentials"].get("chat_id", ""))
        if st.button("Save Telegram", width="stretch"):
            os.makedirs(config_dir, exist_ok=True)
            creds = {"bot_token": bot_token_ui.strip(), "chat_id": chat_id_ui.strip()}
            with open(telegram_config_path, "w", encoding="utf-8") as fh:
                json.dump(creds, fh, indent=2)
            try: os.chmod(telegram_config_path, 0o600)
            except Exception: pass
            st.session_state["telegram_credentials"] = creds
            st.success("Saved.")
        test_message_ui = st.text_input("Test message", value="Test alert")
        if st.button("Send Test", width="stretch"):
            token_for_test = bot_token_ui.strip() or st.session_state["telegram_credentials"].get("bot_token", "")
            chat_for_test  = chat_id_ui.strip()   or st.session_state["telegram_credentials"].get("chat_id", "")
            if not token_for_test or not chat_for_test:
                st.error("Set Bot Token and Chat ID first.")
            else:
                ok, msg = send_telegram_test_message(token_for_test, chat_for_test, test_message_ui.strip() or "Test alert")
                st.success(msg) if ok else st.error(msg)

    with st.expander("💬 Discord Bot"):
        import subprocess
        discord_config_path = os.path.join(config_dir, "discord_credentials.json")
        if "discord_credentials" not in st.session_state:
            dc = {"bot_token": os.getenv("DISCORD_BOT_TOKEN", ""), "channel_id": os.getenv("DISCORD_CHANNEL_ID", "")}
            if not dc["bot_token"] and os.path.exists(discord_config_path):
                try:
                    with open(discord_config_path, "r", encoding="utf-8") as _fh:
                        _payload = json.load(_fh)
                    dc["bot_token"] = str(_payload.get("bot_token", "")).strip()
                    dc["channel_id"] = str(_payload.get("channel_id", "")).strip()
                except Exception:
                    pass
            st.session_state["discord_credentials"] = dc
        if "discord_proc" not in st.session_state:
            st.session_state["discord_proc"] = None

        discord_token_ui = st.text_input("Bot Token", value=st.session_state["discord_credentials"].get("bot_token", ""),
            type="password")
        discord_channel_ui = st.text_input("Channel ID (optional)", value=st.session_state["discord_credentials"].get("channel_id", ""))
        if st.button("Save Discord", width="stretch"):
            os.makedirs(config_dir, exist_ok=True)
            _dc = {"bot_token": discord_token_ui.strip(), "channel_id": discord_channel_ui.strip()}
            with open(discord_config_path, "w", encoding="utf-8") as _fh:
                json.dump(_dc, _fh, indent=2)
            try: os.chmod(discord_config_path, 0o600)
            except Exception: pass
            st.session_state["discord_credentials"] = _dc
            st.success("Saved.")

        _proc = st.session_state["discord_proc"]
        _bot_running = _proc is not None and _proc.poll() is None
        if _bot_running:
            st.success("🟢 Bot running")
            if st.button("🛑 Stop", width="stretch"):
                try: _proc.terminate(); _proc.wait(timeout=5)
                except Exception: pass
                st.session_state["discord_proc"] = None
                st.rerun()
        else:
            if _proc is not None:
                st.warning("⚠️ Bot stopped unexpectedly.")
                st.session_state["discord_proc"] = None
            if st.button("▶️ Start Bot", width="stretch"):
                _token = discord_token_ui.strip() or st.session_state["discord_credentials"].get("bot_token", "")
                _ch_id = discord_channel_ui.strip() or st.session_state["discord_credentials"].get("channel_id", "")
                if not _token:
                    st.error("Set Discord Bot Token first.")
                else:
                    _env = os.environ.copy()
                    _env["DISCORD_BOT_TOKEN"] = _token
                    if _ch_id: _env["DISCORD_CHANNEL_ID"] = _ch_id
                    _bot_script = os.path.join(os.path.dirname(__file__), "discord_bot.py")
                    _proc = subprocess.Popen([sys.executable, _bot_script], env=_env,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                    st.session_state["discord_proc"] = _proc
                    st.success("Bot started!")
                    st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("Data: Yahoo Finance · Not financial advice")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def parse_tickers(raw: str) -> list:
    """Parse comma/space/newline separated tickers into a clean list."""
    import re
    tokens = re.split(r"[,\s\n]+", raw.strip())
    seen = set()
    tickers = []
    for t in tokens:
        t = t.strip().upper()
        if t and t not in seen:
            seen.add(t)
            tickers.append(t)
    return tickers


def format_large_number(n) -> str:
    if n is None:
        return "N/A"
    if abs(n) >= 1e12:
        return f"${n / 1e12:.2f}T"
    if abs(n) >= 1e9:
        return f"${n / 1e9:.2f}B"
    if abs(n) >= 1e6:
        return f"${n / 1e6:.1f}M"
    return f"${n:,.0f}"


def format_pct(v, mult100=False) -> str:
    if v is None:
        return "N/A"
    val = v * 100 if mult100 else v
    return f"{val:.2f}%"


def score_to_color(score: float) -> str:
    if score >= 0.3:
        return "#00C853"
    if score >= 0.1:
        return "#69F0AE"
    if score >= -0.1:
        return "#FFD54F"
    if score >= -0.3:
        return "#FF8A65"
    return "#FF1744"


def score_to_label(score: float) -> str:
    if score >= 0.5:
        return "STRONG BUY"
    if score >= 0.2:
        return "BUY"
    if score >= -0.2:
        return "HOLD"
    if score >= -0.5:
        return "SELL"
    return "STRONG SELL"


def score_bar_html(score: float, label: str = "") -> str:
    pct = (score + 1) / 2 * 100
    color = score_to_color(score)
    return f"""
    <div style="margin-bottom:4px">
        <span style="font-size:0.8rem;color:#aaa">{label}</span>
        <span style="float:right;font-size:0.8rem;color:{color};font-weight:600">{score:+.2f}</span>
    </div>
    <div style="background:#333;border-radius:6px;height:8px;margin-bottom:10px">
        <div style="background:{color};width:{pct:.0f}%;height:8px;border-radius:6px"></div>
    </div>
    """


TICKER_COLORS = [
    "#667eea", "#42A5F5", "#26a69a", "#FFA726", "#AB47BC",
    "#ef5350", "#66BB6A", "#FF7043", "#5C6BC0", "#26C6DA",
    "#FFCA28", "#8D6E63", "#78909C", "#EC407A", "#9CCC65",
]


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def create_price_chart(df: pd.DataFrame, ticker: str, sr_levels=None) -> go.Figure:
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=("Price & Moving Averages", "RSI (14)", "MACD"),
    )

    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price",
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
    ), row=1, col=1)

    for col, color, name in [
        ("SMA_20", "#42A5F5", "SMA 20"),
        ("SMA_50", "#FFA726", "SMA 50"),
        ("SMA_200", "#AB47BC", "SMA 200"),
    ]:
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[col], name=name,
                line=dict(color=color, width=1.2),
            ), row=1, col=1)

    if "BB_Upper" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_Upper"], name="BB Upper",
            line=dict(color="rgba(128,128,128,0.3)", width=1, dash="dot"),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_Lower"], name="BB Lower",
            line=dict(color="rgba(128,128,128,0.3)", width=1, dash="dot"),
            fill="tonexty", fillcolor="rgba(128,128,128,0.05)",
        ), row=1, col=1)

    if "RSI" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["RSI"], name="RSI",
            line=dict(color="#42A5F5", width=1.5),
        ), row=2, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="rgba(255,82,82,0.5)", row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="rgba(76,175,80,0.5)", row=2, col=1)
        fig.add_hrect(y0=30, y1=70, fillcolor="rgba(128,128,128,0.05)", line_width=0, row=2, col=1)

    if "MACD" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["MACD"], name="MACD",
            line=dict(color="#42A5F5", width=1.5),
        ), row=3, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["MACD_Signal"], name="Signal",
            line=dict(color="#FFA726", width=1.2),
        ), row=3, col=1)
        colors = ["#26a69a" if v >= 0 else "#ef5350" for v in df["MACD_Hist"].fillna(0)]
        fig.add_trace(go.Bar(
            x=df.index, y=df["MACD_Hist"], name="Histogram",
            marker_color=colors, opacity=0.6,
        ), row=3, col=1)

    # Support & Resistance levels
    if sr_levels:
        for level in sr_levels:
            is_support = level.kind == "support"
            color = "rgba(76,175,80,0.6)" if is_support else "rgba(255,82,82,0.6)"
            dash = "dash" if level.strength == "strong" else "dot"
            width = 1.8 if level.strength == "strong" else 1.2 if level.strength == "moderate" else 0.8
            fig.add_hline(
                y=level.price, line_dash=dash, line_color=color, line_width=width,
                annotation_text=f"{'S' if is_support else 'R'} ${level.price:.2f} ({level.strength})",
                annotation_position="right",
                annotation_font_size=9,
                annotation_font_color=color,
                row=1, col=1,
            )

    fig.update_layout(
        template="plotly_dark",
        height=700,
        margin=dict(l=10, r=10, t=40, b=10),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_rangeslider_visible=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_volume_chart(df: pd.DataFrame) -> go.Figure:
    colors = []
    for i in range(len(df)):
        if i == 0:
            colors.append("#42A5F5")
        elif df["Close"].iloc[i] >= df["Close"].iloc[i - 1]:
            colors.append("#26a69a")
        else:
            colors.append("#ef5350")

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"], name="Volume",
        marker_color=colors, opacity=0.7,
    ))
    if "Volume_SMA_20" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["Volume_SMA_20"], name="Vol SMA 20",
            line=dict(color="#FFA726", width=1.5),
        ))

    fig.update_layout(
        template="plotly_dark",
        height=250,
        margin=dict(l=10, r=10, t=30, b=10),
        title="Volume Analysis",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_gauge(score: float, title: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number=dict(suffix="", font=dict(size=28)),
        gauge=dict(
            axis=dict(range=[-1, 1], tickvals=[-1, -0.5, 0, 0.5, 1],
                      ticktext=["Strong Sell", "Sell", "Hold", "Buy", "Strong Buy"]),
            bar=dict(color=score_to_color(score), thickness=0.3),
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            steps=[
                dict(range=[-1, -0.5], color="rgba(255,23,68,0.15)"),
                dict(range=[-0.5, -0.2], color="rgba(255,138,101,0.15)"),
                dict(range=[-0.2, 0.2], color="rgba(255,213,79,0.15)"),
                dict(range=[0.2, 0.5], color="rgba(105,240,174,0.15)"),
                dict(range=[0.5, 1], color="rgba(0,200,83,0.15)"),
            ],
            threshold=dict(line=dict(color="white", width=2), thickness=0.75, value=score),
        ),
        title=dict(text=title, font=dict(size=14)),
    ))
    fig.update_layout(
        height=220,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
    )
    return fig


def create_category_radar(fundamental_cats: dict, technical_cats: dict) -> go.Figure:
    all_cats = {}
    for k, v in fundamental_cats.items():
        all_cats[f"F: {k}"] = v
    for k, v in technical_cats.items():
        all_cats[f"T: {k}"] = v

    categories = list(all_cats.keys())
    values = [(v + 1) / 2 * 100 for v in all_cats.values()]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill="toself",
        fillcolor="rgba(102,126,234,0.2)",
        line=dict(color="#667eea", width=2),
        name="Score",
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], showticklabels=False, gridcolor="rgba(255,255,255,0.1)"),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
            bgcolor="rgba(0,0,0,0)",
        ),
        showlegend=False,
        height=350,
        margin=dict(l=60, r=60, t=30, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white", size=11),
    )
    return fig


# ---------------------------------------------------------------------------
# Multi-stock comparison charts
# ---------------------------------------------------------------------------
def create_comparison_bar(stock_results: dict) -> go.Figure:
    """Horizontal bar chart comparing Overall / Fundamental / Technical scores."""
    tickers = list(stock_results.keys())
    overall = [stock_results[t]["recommendation"].overall_score for t in tickers]
    fund = [stock_results[t]["fund_result"].overall_score for t in tickers]
    tech = [stock_results[t]["tech_result"].overall_score for t in tickers]

    sorted_pairs = sorted(zip(tickers, overall, fund, tech), key=lambda x: x[1], reverse=True)
    tickers = [p[0] for p in sorted_pairs]
    overall = [p[1] for p in sorted_pairs]
    fund = [p[2] for p in sorted_pairs]
    tech = [p[3] for p in sorted_pairs]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=tickers, x=overall, name="Overall",
        orientation="h",
        marker_color=[score_to_color(s) for s in overall],
        text=[f"{s:+.2f}" for s in overall],
        textposition="auto",
    ))
    fig.add_trace(go.Bar(
        y=tickers, x=fund, name="Fundamental",
        orientation="h",
        marker_color="rgba(102,126,234,0.7)",
        text=[f"{s:+.2f}" for s in fund],
        textposition="auto",
    ))
    fig.add_trace(go.Bar(
        y=tickers, x=tech, name="Technical",
        orientation="h",
        marker_color="rgba(171,71,188,0.7)",
        text=[f"{s:+.2f}" for s in tech],
        textposition="auto",
    ))

    fig.update_layout(
        template="plotly_dark",
        barmode="group",
        height=max(250, len(tickers) * 70 + 80),
        margin=dict(l=10, r=10, t=40, b=10),
        title="Score Comparison",
        xaxis=dict(range=[-1, 1], title="Score"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.add_vline(x=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")
    return fig


def create_normalized_price_chart(stock_results: dict, period: str) -> go.Figure:
    """Overlay normalized (% change from start) price for all stocks."""
    fig = go.Figure()
    for i, (ticker, data) in enumerate(stock_results.items()):
        df = data["chart_df"]
        if df is None or len(df) == 0:
            continue
        base = df["Close"].iloc[0]
        if base == 0:
            continue
        normalized = (df["Close"] / base - 1) * 100
        color = TICKER_COLORS[i % len(TICKER_COLORS)]
        fig.add_trace(go.Scatter(
            x=df.index, y=normalized, name=ticker,
            line=dict(color=color, width=2),
        ))

    fig.update_layout(
        template="plotly_dark",
        height=400,
        margin=dict(l=10, r=10, t=40, b=10),
        title=f"Price Performance Comparison ({period})",
        yaxis=dict(title="% Change", ticksuffix="%"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    fig.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.2)")
    return fig


def create_multi_radar(stock_results: dict) -> go.Figure:
    """Overlay radar charts for all stocks."""
    fig = go.Figure()

    all_categories = None
    for i, (ticker, data) in enumerate(stock_results.items()):
        f_cats = data["fund_result"].category_scores
        t_cats = data["tech_result"].category_scores
        combined = {}
        for k, v in f_cats.items():
            combined[f"F: {k}"] = v
        for k, v in t_cats.items():
            combined[f"T: {k}"] = v

        if all_categories is None:
            all_categories = list(combined.keys())

        values = [(combined.get(c, 0) + 1) / 2 * 100 for c in all_categories]
        color = TICKER_COLORS[i % len(TICKER_COLORS)]

        # Convert hex color to rgba for the fill
        def hex_to_rgba(hex_color, alpha=0.08):
            h = hex_color.lstrip("#")
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            return f"rgba({r},{g},{b},{alpha})"

        fill = hex_to_rgba(color) if color.startswith("#") else color.replace(")", f",0.08)").replace("rgb(", "rgba(")

        fig.add_trace(go.Scatterpolar(
            r=values + [values[0]],
            theta=all_categories + [all_categories[0]],
            fill="toself",
            fillcolor=fill,
            line=dict(color=color, width=2),
            name=ticker,
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], showticklabels=False, gridcolor="rgba(255,255,255,0.1)"),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
            bgcolor="rgba(0,0,0,0)",
        ),
        height=450,
        margin=dict(l=80, r=80, t=40, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white", size=11),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5),
    )
    return fig


def create_metric_comparison_chart(stock_results: dict, metric_name: str, metric_key: str, fmt: str = ".2f") -> go.Figure:
    """Bar chart comparing a single fundamental metric across stocks."""
    tickers = []
    values = []
    for ticker, data in stock_results.items():
        v = data["fund_data"].get(metric_key)
        if v is not None:
            tickers.append(ticker)
            values.append(v)

    if not tickers:
        return None

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=tickers, y=values,
        marker_color=[TICKER_COLORS[i % len(TICKER_COLORS)] for i in range(len(tickers))],
        text=[f"{v:{fmt}}" for v in values],
        textposition="auto",
    ))
    fig.update_layout(
        template="plotly_dark",
        height=300,
        margin=dict(l=10, r=10, t=40, b=10),
        title=metric_name,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ---------------------------------------------------------------------------
# Main analysis (cached per ticker)
# ---------------------------------------------------------------------------
@st.cache_resource(ttl=900, show_spinner=False)
def run_single_analysis(ticker: str, period: str, f_weight: int):
    fetcher = StockDataFetcher(ticker)
    if not fetcher.validate():
        return None

    import time
    time.sleep(1)

    fund_data = fetcher.get_fundamental_data()
    history = fetcher.get_history(period=period)

    fund_analyzer = FundamentalAnalyzer()
    tech_analyzer = TechnicalAnalyzer()

    fund_result = fund_analyzer.analyze(fund_data, fetcher.get_sector())
    tech_result = tech_analyzer.analyze(history)

    chart_df = tech_analyzer.get_chart_data(history)

    recommendation = HolisticRecommendation(
        fundamental=fund_result,
        technical=tech_result,
        fundamental_weight=f_weight / 100,
        technical_weight=(100 - f_weight) / 100,
    )

    company_info = {
        "name": fetcher.get_company_name(),
        "sector": fetcher.get_sector(),
        "industry": fetcher.get_industry(),
        "sector_label": fetcher.get_sector_label(),   # honest 'primary · secondary' for conglomerates
        "sector_blend": fetcher.get_sector_blend(),    # [(segment, weight)] or None
        "dominant_sector": fetcher.get_dominant_sector(),
        "price": fetcher.get_current_price(),
        "market_cap": fetcher.get_market_cap(),
        "52w_high": fund_data.get("fifty_two_week_high"),
        "52w_low": fund_data.get("fifty_two_week_low"),
        "beta": fund_data.get("beta"),
        "avg_volume": fund_data.get("avg_volume"),
    }

    # Analyst & Investor data
    analyst_targets = fetcher.get_analyst_price_targets()
    upgrades_downgrades = fetcher.get_upgrades_downgrades(limit=20)
    recommendations_summary = fetcher.get_recommendations_summary()
    institutional_holders = fetcher.get_institutional_holders()
    mutualfund_holders = fetcher.get_mutualfund_holders()
    major_holders = fetcher.get_major_holders()

    # Risk management
    risk_mgr = RiskManager()
    target_list = []
    mean_target = analyst_targets.get("mean")
    if mean_target and mean_target > 0:
        target_list.append(mean_target)
    high_target = analyst_targets.get("high")
    if high_target and high_target > 0 and high_target != mean_target:
        target_list.append(high_target)

    risk_profile = risk_mgr.analyze(
        df=history,
        entry_price=company_info["price"] or 0,
        account_size=None,  # last IBKR NetLiq (ibkr_sync.account_equity); $100k only if never read
        risk_pct=1.0,
        target_prices=target_list or None,
    )

    # Governance & red flags
    gov_analyzer = GovernanceAnalyzer()
    earnings_history = fetcher.get_earnings_history()
    insider_purchases = fetcher.get_insider_purchases()
    governance_scores = fetcher.get_governance_scores()
    company_officers = fetcher.get_company_officers()

    governance_result = gov_analyzer.analyze(
        info=fetcher.info,
        company_officers=company_officers,
        earnings_history=earnings_history,
        governance_scores=governance_scores,
        insider_purchases=insider_purchases,
    )

    # Quality scores (Piotroski, Altman, Beneish)
    quality_scorer = QualityScorer()
    income_stmt_full = fetcher.get_income_statement()
    balance_sheet_full = fetcher.get_balance_sheet()
    cashflow_stmt = fetcher.get_cashflow_statement()
    quality_scores = quality_scorer.compute(
        info=fetcher.info,
        income_stmt=income_stmt_full,
        balance_sheet=balance_sheet_full,
        cashflow=cashflow_stmt,
    )

    # DCF intrinsic value
    dcf_valuator = DCFValuator()
    dcf_result = dcf_valuator.compute(
        info=fetcher.info,
        income_stmt=income_stmt_full,
        balance_sheet=balance_sheet_full,
        cashflow=cashflow_stmt,
    )

    # Financial trends
    financial_trends = fetcher.get_financial_trends()

    # Event calendar
    event_calendar = fetcher.get_calendar()

    # Peer comparable analysis
    peer_comparator = PeerComparator()
    peer_comps_result = peer_comparator.compare(
        subject_ticker=ticker,
        subject_info=fetcher.info,
        sector=fetcher.get_dominant_sector(),  # corrects lossy/wrong GICS label for conglomerates & ADRs
        max_peers=8,
    )

    # Options market signals
    options_analyzer = OptionsAnalyzer()
    options_result = options_analyzer.analyze(ticker, history)

    # Institutional risk (GEX, smart money, credit proxy)
    inst_risk_result = _inst_risk.analyze(
        ticker=ticker,
        price=company_info.get("price", 0),
        info=fetcher.info,
        income_stmt=fetcher.get_income_statement(),
    )

    _alt_bundle = _alt_data.cached_analyze(
        ticker=ticker,
        price=company_info.get("price", 0),
    )
    alt_data_bundle = _alt_bundle.get("result") if isinstance(_alt_bundle, dict) else _alt_bundle

    # Forensic NLP — EDGAR MD&A + Loughran-McDonald + Claude deception analysis
    _qs_dict = {}
    if quality_scores:
        _qs_dict = {
            "beneish_m": getattr(quality_scores, "beneish_m", None),
            "piotroski_f": getattr(quality_scores, "piotroski_f", None),
            "altman_z": getattr(quality_scores, "altman_z", None),
            "tata": getattr(quality_scores, "tata", None),
        }
    forensic_result = _forensic.cached_analyze(ticker=ticker, quality_scores=_qs_dict)

    # New institutional-grade modules
    import traceback as _tb

    eq_analyzer = EarningsQualityAnalyzer()
    earnings_quality_result = None
    _eq_error = None
    try:
        earnings_quality_result = eq_analyzer.analyze(
            info=fetcher.info,
            income_stmt=income_stmt_full,
            balance_sheet=balance_sheet_full,
            cashflow=cashflow_stmt,
            earnings_history=earnings_history,
        )
    except Exception as e:
        _eq_error = f"EarningsQuality error: {e}\n{_tb.format_exc()}"

    ce_analyzer = CapitalEfficiencyAnalyzer()
    capital_efficiency_result = None
    _ce_error = None
    try:
        capital_efficiency_result = ce_analyzer.analyze(
            info=fetcher.info,
            income_stmt=income_stmt_full,
            balance_sheet=balance_sheet_full,
            cashflow=cashflow_stmt,
        )
    except Exception as e:
        _ce_error = f"CapitalEfficiency error: {e}\n{_tb.format_exc()}"

    te_analyzer = TechnicalEnhancedAnalyzer()
    tech_enhanced_result = None
    _te_error = None
    try:
        tech_enhanced_result = te_analyzer.analyze(
            ticker=ticker,
            history=history,
            info=fetcher.info,
        )
    except Exception as e:
        _te_error = f"TechnicalEnhanced error: {e}\n{_tb.format_exc()}"

    cc_analyzer = CreditConditionsAnalyzer()
    credit_conditions_result = None
    _cc_error = None
    try:
        credit_conditions_result = cc_analyzer.analyze()
    except Exception as e:
        _cc_error = f"CreditConditions error: {e}\n{_tb.format_exc()}"

    sm_analyzer = SectorMetricsAnalyzer()
    sector_metrics_result = None
    _sm_error = None
    try:
        sector_metrics_result = sm_analyzer.analyze(
            ticker=ticker,
            info=fetcher.info,
            income_stmt=income_stmt_full,
            balance_sheet=balance_sheet_full,
            cashflow=cashflow_stmt,
        )
    except Exception as e:
        _sm_error = f"SectorMetrics error: {e}\n{_tb.format_exc()}"

    _module_errors = {k: v for k, v in {
        "earnings_quality": _eq_error,
        "capital_efficiency": _ce_error,
        "tech_enhanced": _te_error,
        "credit_conditions": _cc_error,
        "sector_metrics": _sm_error,
    }.items() if v}

    # Freshness metadata — lets the UI show per-panel staleness badges. We record
    # (a) when THIS analysis object was computed (drives the Streamlit 15-min memo
    # age) and (b) the underlying SQLite/TTL cache ages for the heavy data types,
    # so the user can tell live-today data from a stale snapshot at a glance.
    import time as _time
    import cache as _cache_mod
    _freshness = {
        "computed_at": _time.time(),
        "daily_cache_dates": {
            dt: _cache_mod.get_date(ticker, dt)
            for dt in ("info", "income_stmt", "balance_sheet", "cashflow_stmt")
        },
        "altdata_ages": {
            layer: _cache_mod.get_age_seconds(ticker, f"altdata_{layer}")
            for layer in ("sentiment", "insider", "cluster", "vanna_charm", "congressional")
        },
    }

    return {
        "company_info": company_info,
        "_freshness": _freshness,
        "fund_data": fund_data,
        "fund_result": fund_result,
        "tech_result": tech_result,
        "chart_df": chart_df,
        "recommendation": recommendation,
        "analyst_targets": analyst_targets,
        "upgrades_downgrades": upgrades_downgrades,
        "recommendations_summary": recommendations_summary,
        "institutional_holders": institutional_holders,
        "mutualfund_holders": mutualfund_holders,
        "major_holders": major_holders,
        "risk_profile": risk_profile,
        "governance": governance_result,
        "quality_scores": quality_scores,
        "dcf_result": dcf_result,
        "financial_trends": financial_trends,
        "event_calendar": event_calendar,
        "peer_comps_result": peer_comps_result,
        "options_result": options_result,
        "inst_risk": inst_risk_result,
        "alt_data": alt_data_bundle,
        "forensic": forensic_result,
        "earnings_quality": earnings_quality_result,
        "capital_efficiency": capital_efficiency_result,
        "tech_enhanced": tech_enhanced_result,
        "credit_conditions": credit_conditions_result,
        "sector_metrics": sector_metrics_result,
        "_module_errors": _module_errors,
    }


# ---------------------------------------------------------------------------
# Analyst & Investor charts
# ---------------------------------------------------------------------------
def create_price_target_chart(current_price: float, targets: dict) -> go.Figure:
    """Bullet-style chart showing current price vs analyst target range."""
    low = targets.get("low", 0)
    mean = targets.get("mean", 0)
    median = targets.get("median", 0)
    high = targets.get("high", 0)

    if not any([low, mean, high]):
        return None

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=[high - low], y=["Target"], base=[low],
        orientation="h", name="Target Range",
        marker_color="rgba(102,126,234,0.15)",
        hoverinfo="skip", showlegend=False,
        width=0.5,
    ))

    fig.add_trace(go.Scatter(
        x=[low], y=["Target"], mode="markers+text",
        marker=dict(color="#FF8A65", size=14, symbol="triangle-left"),
        text=[f"Low ${low:.0f}"], textposition="bottom center",
        name="Low", showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=[high], y=["Target"], mode="markers+text",
        marker=dict(color="#69F0AE", size=14, symbol="triangle-right"),
        text=[f"High ${high:.0f}"], textposition="bottom center",
        name="High", showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=[mean], y=["Target"], mode="markers+text",
        marker=dict(color="#42A5F5", size=16, symbol="diamond"),
        text=[f"Mean ${mean:.2f}"], textposition="top center",
        name="Mean Target",
    ))
    if median and median != mean:
        fig.add_trace(go.Scatter(
            x=[median], y=["Target"], mode="markers+text",
            marker=dict(color="#AB47BC", size=14, symbol="square"),
            text=[f"Median ${median:.0f}"], textposition="top center",
            name="Median Target",
        ))
    fig.add_trace(go.Scatter(
        x=[current_price], y=["Target"], mode="markers+text",
        marker=dict(color="#FFCA28", size=18, symbol="star"),
        text=[f"Current ${current_price:.2f}"], textposition="bottom center",
        name="Current Price",
    ))

    fig.update_layout(
        template="plotly_dark",
        height=180,
        margin=dict(l=10, r=10, t=30, b=40),
        title="Analyst Price Target Range",
        xaxis=dict(title="Price ($)"),
        yaxis=dict(visible=False),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.1, xanchor="center", x=0.5),
    )
    return fig


def create_recommendations_chart(rec_df: pd.DataFrame) -> go.Figure:
    """Stacked bar chart of analyst recommendation counts over time."""
    if rec_df is None or len(rec_df) == 0:
        return None

    labels = rec_df.get("period", rec_df.index)
    categories = [
        ("strongBuy", "Strong Buy", "#00C853"),
        ("buy", "Buy", "#69F0AE"),
        ("hold", "Hold", "#FFD54F"),
        ("sell", "Sell", "#FF8A65"),
        ("strongSell", "Strong Sell", "#FF1744"),
    ]

    fig = go.Figure()
    for col, name, color in categories:
        if col in rec_df.columns:
            fig.add_trace(go.Bar(
                x=labels, y=rec_df[col], name=name,
                marker_color=color, opacity=0.85,
            ))

    fig.update_layout(
        template="plotly_dark",
        barmode="stack",
        height=300,
        margin=dict(l=10, r=10, t=40, b=10),
        title="Analyst Recommendations Over Time",
        xaxis=dict(title="Period"),
        yaxis=dict(title="# of Analysts"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )
    return fig


def create_upgrades_downgrades_chart(ud_df: pd.DataFrame) -> go.Figure:
    """Scatter chart of analyst price targets by firm."""
    if ud_df is None or len(ud_df) == 0 or "currentPriceTarget" not in ud_df.columns:
        return None

    valid = ud_df[ud_df["currentPriceTarget"] > 0].copy()
    if len(valid) == 0:
        return None

    action_colors = {
        "up": "#00C853",
        "main": "#42A5F5",
        "reit": "#AB47BC",
        "down": "#FF1744",
        "init": "#FFA726",
    }

    colors = [action_colors.get(str(a).lower(), "#888") for a in valid.get("Action", ["main"] * len(valid))]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=valid.index if valid.index.name == "GradeDate" else list(range(len(valid))),
        y=valid["currentPriceTarget"],
        mode="markers+text",
        marker=dict(color=colors, size=12, line=dict(width=1, color="rgba(255,255,255,0.3)")),
        text=valid["Firm"],
        textposition="top center",
        textfont=dict(size=9, color="#ccc"),
        hovertemplate=(
            "<b>%{text}</b><br>"
            "Target: $%{y:.2f}<br>"
            "Date: %{x}<br>"
            "<extra></extra>"
        ),
    ))

    if "priorPriceTarget" in valid.columns:
        prior_valid = valid[valid["priorPriceTarget"] > 0]
        if len(prior_valid) > 0:
            fig.add_trace(go.Scatter(
                x=prior_valid.index if prior_valid.index.name == "GradeDate" else list(range(len(prior_valid))),
                y=prior_valid["priorPriceTarget"],
                mode="markers",
                marker=dict(color="rgba(255,255,255,0.3)", size=8, symbol="x"),
                name="Prior Target",
            ))

    fig.update_layout(
        template="plotly_dark",
        height=350,
        margin=dict(l=10, r=10, t=40, b=10),
        title="Recent Analyst Price Targets by Firm",
        yaxis=dict(title="Price Target ($)"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def create_holders_pie(major_df: pd.DataFrame) -> go.Figure:
    """Pie chart of ownership breakdown."""
    if major_df is None or len(major_df) == 0:
        return None

    labels_map = {
        "insidersPercentHeld": "Insiders",
        "institutionsPercentHeld": "Institutions",
    }
    labels = []
    values = []

    try:
        if "Breakdown" in major_df.columns and "Value" in major_df.columns:
            for _, row in major_df.iterrows():
                key = row["Breakdown"]
                if key in labels_map:
                    labels.append(labels_map[key])
                    values.append(float(row["Value"]) * 100)
        else:
            for key, label in labels_map.items():
                if key in major_df.index:
                    val = major_df.loc[key]
                    if hasattr(val, "iloc"):
                        val = val.iloc[0]
                    labels.append(label)
                    values.append(float(val) * 100)
    except Exception:
        return None

    if not values:
        return None

    retail = 100 - sum(values)
    if retail > 0:
        labels.append("Retail / Other")
        values.append(retail)

    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        marker=dict(colors=["#667eea", "#AB47BC", "#42A5F5", "#FFA726"]),
        textinfo="label+percent",
        hole=0.45,
    ))
    fig.update_layout(
        template="plotly_dark",
        height=300,
        margin=dict(l=10, r=10, t=40, b=10),
        title="Ownership Breakdown",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def create_institutional_bar(inst_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of top institutional holders."""
    if inst_df is None or len(inst_df) == 0:
        return None

    df = inst_df.head(10).copy()
    holders = df["Holder"].tolist()[::-1]
    pcts = (df["pctHeld"].fillna(0) * 100).tolist()[::-1]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=holders, x=pcts,
        orientation="h",
        marker_color=[TICKER_COLORS[i % len(TICKER_COLORS)] for i in range(len(holders))],
        text=[f"{p:.2f}%" for p in pcts],
        textposition="auto",
    ))
    fig.update_layout(
        template="plotly_dark",
        height=max(280, len(holders) * 35 + 60),
        margin=dict(l=10, r=10, t=40, b=10),
        title="Top Institutional Holders (% of Shares)",
        xaxis=dict(title="% Held", ticksuffix="%"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ---------------------------------------------------------------------------
# Macro & Sector cached analysis
# ---------------------------------------------------------------------------
@st.cache_resource(ttl=1800, show_spinner=False)
def run_macro_analysis():
    analyzer = MacroAnalyzer()
    return analyzer.analyze()


@st.cache_resource(ttl=1800, show_spinner=False)
def run_sector_analysis(cycle_phase: str, rates_rising: bool):
    analyzer = SectorAnalyzer()
    return analyzer.analyze(cycle_phase=cycle_phase, rates_rising=rates_rising)


@st.cache_resource(ttl=1800, show_spinner=False)
def run_stock_screener(sector: str, max_stocks: int, min_mc: float, max_pe, max_de, min_roe, min_rg):
    screener = StockScreener()
    return screener.screen_sector(
        sector=sector, max_stocks=max_stocks,
        min_market_cap=min_mc, max_pe=max_pe,
        max_debt_equity=max_de, min_roe=min_roe,
        min_revenue_growth=min_rg,
    )


@st.cache_resource(ttl=900, show_spinner=False)
def run_news_analysis(ticker: str, company_name: str):
    analyzer = NewsSentimentAnalyzer()
    return analyzer.analyze(ticker, company_name)


# ---------------------------------------------------------------------------
# Macro & Sector charts
# ---------------------------------------------------------------------------
def create_yield_curve_chart(yield_curve: dict) -> go.Figure:
    points = yield_curve.get("points", {})
    if not points:
        return None
    labels = list(points.keys())
    values = list(points.values())

    status = yield_curve.get("status", "normal")
    color = "#FF1744" if status == "inverted" else "#FFD54F" if status == "flat" else "#00C853"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=labels, y=values, mode="lines+markers+text",
        line=dict(color=color, width=3),
        marker=dict(size=12, color=color),
        text=[f"{v:.2f}%" for v in values],
        textposition="top center",
        textfont=dict(color="white"),
    ))
    fig.update_layout(
        template="plotly_dark", height=300,
        margin=dict(l=10, r=10, t=40, b=10),
        title=f"US Treasury Yield Curve ({status.upper()})",
        yaxis=dict(title="Yield %", ticksuffix="%"),
        xaxis=dict(title="Maturity"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_macro_dashboard(indicators) -> go.Figure:
    categories = {}
    for ind in indicators:
        categories.setdefault(ind.category, []).append(ind)

    signal_colors = {"bullish": "#00C853", "neutral": "#FFD54F", "bearish": "#FF1744"}

    fig = go.Figure()
    y_labels = []
    x_vals = []
    colors = []

    for ind in indicators:
        y_labels.append(f"{ind.name}")
        score = {"bullish": 1, "neutral": 0, "bearish": -1}[ind.signal]
        x_vals.append(score)
        colors.append(signal_colors[ind.signal])

    fig.add_trace(go.Bar(
        y=y_labels[::-1], x=x_vals[::-1], orientation="h",
        marker_color=colors[::-1],
        text=[{1: "Bullish", 0: "Neutral", -1: "Bearish"}[v] for v in x_vals[::-1]],
        textposition="auto",
    ))

    fig.update_layout(
        template="plotly_dark",
        height=max(300, len(y_labels) * 40 + 60),
        margin=dict(l=10, r=10, t=40, b=10),
        title="Macro Indicator Signals",
        xaxis=dict(range=[-1.2, 1.2], tickvals=[-1, 0, 1], ticktext=["Bearish", "Neutral", "Bullish"]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def create_sector_heatmap(sectors) -> go.Figure:
    if not sectors:
        return None

    names = [s.name for s in sectors]
    periods = ["1W", "1M", "3M", "6M"]
    data = []
    for s in sectors:
        row = [
            (s.change_1w or 0) * 100,
            (s.change_1m or 0) * 100,
            (s.change_3m or 0) * 100,
            (s.change_6m or 0) * 100,
        ]
        data.append(row)

    z = np.array(data)

    fig = go.Figure(go.Heatmap(
        z=z, x=periods, y=names,
        colorscale=[[0, "#FF1744"], [0.5, "#333"], [1, "#00C853"]],
        zmid=0,
        text=[[f"{v:.1f}%" for v in row] for row in z],
        texttemplate="%{text}",
        textfont=dict(size=11),
        colorbar=dict(title="% Change"),
    ))
    fig.update_layout(
        template="plotly_dark", height=max(350, len(names) * 35 + 80),
        margin=dict(l=10, r=10, t=40, b=10),
        title="Sector Performance Heatmap",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_sector_rotation_chart(sectors, cycle_phase: str) -> go.Figure:
    if not sectors:
        return None

    names = [s.name for s in sectors]
    momentum = [s.momentum_score for s in sectors]
    alignment = [s.cycle_alignment for s in sectors]
    rel_strength = [s.relative_strength for s in sectors]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=alignment, y=momentum,
        mode="markers+text",
        text=names,
        textposition="top center",
        textfont=dict(size=10, color="#ccc"),
        marker=dict(
            size=[max(8, abs(r) * 2 + 10) for r in rel_strength],
            color=momentum,
            colorscale=[[0, "#FF1744"], [0.5, "#FFD54F"], [1, "#00C853"]],
            showscale=True,
            colorbar=dict(title="Momentum"),
            line=dict(width=1, color="rgba(255,255,255,0.3)"),
        ),
        hovertemplate="<b>%{text}</b><br>Cycle Alignment: %{x:.2f}<br>Momentum: %{y:.3f}<extra></extra>",
    ))

    fig.add_vline(x=1.0, line_dash="dash", line_color="rgba(255,255,255,0.2)")
    fig.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.2)")

    fig.update_layout(
        template="plotly_dark", height=450,
        margin=dict(l=10, r=10, t=40, b=10),
        title=f"Sector Rotation Map — {cycle_phase} Phase",
        xaxis=dict(title="Cycle Alignment (higher = more favored)"),
        yaxis=dict(title="Momentum Score"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )

    fig.add_annotation(x=1.3, y=0.3, text="FAVORED", showarrow=False,
                       font=dict(color="rgba(0,200,83,0.3)", size=20))
    fig.add_annotation(x=0.7, y=-0.3, text="AVOID", showarrow=False,
                       font=dict(color="rgba(255,23,68,0.3)", size=20))
    return fig


def create_cycle_diagram(phase: str) -> str:
    """Return HTML for a business cycle visualization."""
    phases = ["Recovery", "Expansion", "Peak", "Contraction"]
    colors = {"Recovery": "#42A5F5", "Expansion": "#00C853", "Peak": "#FFA726", "Contraction": "#FF1744"}
    active_color = colors.get(phase, "#888")

    html = '<div style="display:flex;justify-content:center;gap:0;margin:1rem 0">'
    for p in phases:
        is_active = p == phase
        bg = colors[p] if is_active else "rgba(255,255,255,0.05)"
        border = f"2px solid {colors[p]}" if is_active else "1px solid rgba(255,255,255,0.1)"
        text_color = "white" if is_active else "#888"
        font_weight = "700" if is_active else "400"
        scale = "1.08" if is_active else "1"
        html += (
            f'<div style="flex:1;text-align:center;padding:1rem 0.5rem;background:{bg}33;'
            f'border:{border};font-weight:{font_weight};color:{text_color};'
            f'transform:scale({scale});transition:all 0.3s;'
            f'{"border-radius:12px 0 0 12px" if p == phases[0] else "border-radius:0 12px 12px 0" if p == phases[-1] else ""}">'
            f'<div style="font-size:1.1rem">{p}</div>'
            f'{"<div style=font-size:0.7rem;margin-top:4px>◆ WE ARE HERE</div>" if is_active else ""}'
            f'</div>'
        )
    html += '</div>'
    return html


# ---------------------------------------------------------------------------
# Risk management charts
# ---------------------------------------------------------------------------
def create_stop_loss_chart(entry_price: float, stop_losses, current_price: float = None) -> go.Figure:
    """Horizontal bullet chart of stop loss levels relative to entry."""
    if not stop_losses:
        return None

    methods = [s.method for s in stop_losses]
    prices = [s.stop_price for s in stop_losses]
    distances = [s.distance_pct for s in stop_losses]

    colors = [score_to_color(-d / 10) for d in distances]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=methods, x=prices, orientation="h",
        marker_color=colors, opacity=0.85,
        text=[f"${p:.2f} ({d:.1f}%)" for p, d in zip(prices, distances)],
        textposition="auto",
        name="Stop Level",
    ))

    fig.add_vline(x=entry_price, line_dash="solid", line_color="#FFCA28", line_width=2,
                  annotation_text=f"Entry ${entry_price:.2f}", annotation_position="top")

    x_min = min(prices) * 0.97
    x_max = entry_price * 1.03

    fig.update_layout(
        template="plotly_dark",
        height=max(250, len(methods) * 35 + 80),
        margin=dict(l=10, r=10, t=40, b=10),
        title="Stop Loss Levels",
        xaxis=dict(title="Price ($)", range=[x_min, x_max]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def create_risk_reward_chart(entry_price: float, scenarios, primary_stop_price: float) -> go.Figure:
    """Visual risk/reward diagram."""
    if not scenarios:
        return None

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=[s.label for s in scenarios],
        y=[s.ratio for s in scenarios],
        marker_color=[
            "#00C853" if s.ratio >= 3 else "#69F0AE" if s.ratio >= 2 else "#FFD54F" if s.ratio >= 1 else "#FF8A65"
            for s in scenarios
        ],
        text=[f"{s.ratio:.1f}:1" for s in scenarios],
        textposition="auto",
        name="R:R Ratio",
    ))

    fig.add_hline(y=2, line_dash="dash", line_color="rgba(105,240,174,0.5)",
                  annotation_text="2:1 (Good)", annotation_position="right")
    fig.add_hline(y=3, line_dash="dash", line_color="rgba(0,200,83,0.5)",
                  annotation_text="3:1 (Excellent)", annotation_position="right")

    fig.update_layout(
        template="plotly_dark",
        height=320,
        margin=dict(l=10, r=10, t=40, b=10),
        title="Risk/Reward Ratios",
        yaxis=dict(title="Reward : Risk"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_position_size_chart(sizes) -> go.Figure:
    """Bar chart comparing position sizing methods."""
    if not sizes:
        return None

    methods = [s.method for s in sizes]
    shares = [s.shares for s in sizes]
    pcts = [s.pct_of_portfolio for s in sizes]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=methods, y=shares, name="Shares",
        marker_color=[TICKER_COLORS[i % len(TICKER_COLORS)] for i in range(len(methods))],
        text=[f"{s:,}" for s in shares],
        textposition="auto",
        opacity=0.85,
    ), secondary_y=False)

    fig.add_trace(go.Scatter(
        x=methods, y=pcts, name="% of Portfolio",
        mode="markers+lines+text",
        marker=dict(color="#FFCA28", size=10),
        line=dict(color="#FFCA28", width=2, dash="dot"),
        text=[f"{p:.1f}%" for p in pcts],
        textposition="top center",
        textfont=dict(color="#FFCA28"),
    ), secondary_y=True)

    fig.update_layout(
        template="plotly_dark",
        height=350,
        margin=dict(l=10, r=10, t=40, b=10),
        title="Position Sizing Comparison",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )
    fig.update_yaxes(title_text="Number of Shares", secondary_y=False)
    fig.update_yaxes(title_text="% of Portfolio", secondary_y=True)
    return fig


def create_stop_on_price_chart(df: pd.DataFrame, entry: float, stop_losses, trailing_stops: dict) -> go.Figure:
    """Price chart with stop loss levels drawn as horizontal lines."""
    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="Price", increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
    ))

    fig.add_hline(y=entry, line_dash="solid", line_color="#FFCA28", line_width=2,
                  annotation_text=f"Entry ${entry:.2f}", annotation_position="right",
                  annotation_font_color="#FFCA28")

    stop_colors = ["#FF1744", "#FF5252", "#FF8A65", "#FFA726", "#FFD54F", "#AB47BC", "#42A5F5", "#26C6DA"]
    for i, sl in enumerate(stop_losses[:6]):
        color = stop_colors[i % len(stop_colors)]
        fig.add_hline(y=sl.stop_price, line_dash="dash", line_color=color, line_width=1,
                      annotation_text=f"{sl.method}: ${sl.stop_price:.2f}",
                      annotation_position="left",
                      annotation_font_color=color,
                      annotation_font_size=10)

    chandelier = trailing_stops.get("chandelier")
    if chandelier:
        fig.add_hline(y=chandelier["stop_price"], line_dash="dot", line_color="#66BB6A", line_width=1.5,
                      annotation_text=f"Chandelier: ${chandelier['stop_price']:.2f}",
                      annotation_position="right",
                      annotation_font_color="#66BB6A",
                      annotation_font_size=10)

    fig.update_layout(
        template="plotly_dark",
        height=450,
        margin=dict(l=10, r=10, t=40, b=10),
        title="Price Chart with Stop Loss Levels",
        xaxis_rangeslider_visible=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
def _enrich_sector_for_stock(sector_result, company_info):
    """Score the stock's sector in the rotation ranking."""
    if sector_result and sector_result.sectors:
        stock_sector = company_info.get("sector", "")
        return SectorAnalyzer().score_stock_sector(sector_result, stock_sector)
    return sector_result


# Freshness helpers — turn the _freshness metadata from run_single_analysis into
# human-readable "how live is this?" badges, and a force-live refresh action.
# ---------------------------------------------------------------------------
def _humanize_age(seconds) -> str:
    """Compact age label: '2m', '3h', '5d'. None -> 'never'."""
    if seconds is None:
        return "never"
    s = float(seconds)
    if s < 90:
        return f"{int(s)}s"
    if s < 5400:
        return f"{int(s // 60)}m"
    if s < 172800:
        return f"{int(s // 3600)}h"
    return f"{int(s // 86400)}d"


def _freshness_summary(freshness: dict) -> dict:
    """Collapse the raw _freshness dict into {level, label, detail} for the UI.

    level: 'live' (all daily data is today), 'mixed' (some stale), 'stale'
    (nothing dated today). Alt-data ages are advisory only — they have their own
    long TTLs (13F=90d) so a 30-day cluster read is EXPECTED, not stale.
    """
    import datetime as _dt
    today = _dt.date.today().isoformat()
    daily = freshness.get("daily_cache_dates", {}) or {}
    dated_today = [k for k, v in daily.items() if v == today]
    dated_old = [(k, v) for k, v in daily.items() if v and v != today]
    missing = [k for k, v in daily.items() if not v]

    computed_age = None
    if freshness.get("computed_at"):
        import time as _t
        computed_age = _t.time() - freshness["computed_at"]

    if daily and not dated_old and not missing:
        level, label = "live", "LIVE"
    elif dated_today and (dated_old or missing):
        level, label = "mixed", "PARTLY STALE"
    elif dated_old and not dated_today:
        level, label = "stale", "STALE"
    else:
        level, label = "mixed", "PARTIAL"

    parts = []
    if dated_today:
        parts.append(f"{len(dated_today)} live today")
    if dated_old:
        oldest = min(v for _, v in dated_old)
        parts.append(f"{len(dated_old)} from {oldest}")
    if missing:
        parts.append(f"{len(missing)} uncached")
    if computed_age is not None:
        parts.append(f"computed {_humanize_age(computed_age)} ago")

    return {"level": level, "label": label, "detail": " · ".join(parts),
            "altdata_ages": freshness.get("altdata_ages", {}) or {}}


def _render_freshness_bar(ticker: str, freshness: dict, period: str, f_weight: int):
    """Staleness badge + force-live refresh button, rendered in the header."""
    if not freshness:
        return
    fs = _freshness_summary(freshness)
    _colors = {"live": "#00C853", "mixed": "#FFA726", "stale": "#FF1744",
               "partial": "#90A4AE"}
    color = _colors.get(fs["level"], "#90A4AE")

    bar, btn = st.columns([5, 1])
    with bar:
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:8px;'>"
            f"<span style='background:{color};color:#000;font-weight:700;"
            f"font-size:0.7rem;padding:2px 8px;border-radius:4px;'>{fs['label']}</span>"
            f"<span style='color:#9e9e9e;font-size:0.8rem;'>{fs['detail']}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        _alt = fs["altdata_ages"]
        if _alt:
            _alt_labels = {"sentiment": "News", "insider": "Insider",
                           "cluster": "13F", "vanna_charm": "Options",
                           "congressional": "Congress"}
            chips = " · ".join(
                f"{_alt_labels.get(k, k)} {_humanize_age(v)}"
                for k, v in _alt.items() if v is not None
            )
            if chips:
                st.caption(f"Alt-data cache age — {chips}")
    with btn:
        if st.button("↻ Force live", key=f"forcelive_{ticker}",
                     help="Discard all cached data for this ticker and re-fetch live from source."):
            try:
                import cache as _cache_mod
                _cache_mod.invalidate(ticker)       # daily SQLite tier
                _cache_mod.invalidate_ttl(ticker)   # per-layer TTL tier
            except Exception as _e:
                st.warning(f"Cache clear issue: {_e}")
            # Drop the Streamlit 15-min memo so the next run recomputes.
            try:
                run_single_analysis.clear()
            except Exception:
                pass
            st.session_state[f"_forced_{ticker}"] = True
            st.rerun()


# Render single-stock deep dive
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def _cycle_read_cached(ticker: str):
    import cycle_check
    return cycle_check.assess(ticker)


@st.cache_data(ttl=900, show_spinner=False)
def _adr_premium_cached(ticker: str):
    import adr_premium
    return adr_premium.premium(ticker)


def _render_cycle_and_adr(ticker: str):
    """Cycle-position (P/E-trap) card + ADR premium tracker. Both degrade to
    nothing when the name isn't cyclical / isn't an ADR, or data is missing."""
    try:
        cread = _cycle_read_cached(ticker)
    except Exception:
        cread = None
    if cread is not None:
        st.markdown("##### 🔄 Cycle Position — is the P/E flattering?")
        colour = {"Peak-margin": "#FF1744", "Trough-margin": "#00C853"}.get(cread.phase, "#FFA726")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Operating margin now", f"{cread.current_margin:.0%}",
                  help="Trailing 4 quarters (or latest fiscal year).")
        c2.metric(f"{cread.window_years}-yr average", f"{cread.avg_margin:.0%}")
        c3.metric("vs normal", f"{cread.margin_ratio:.1f}×" if cread.margin_ratio else "n/a",
                  help="Current margin ÷ multi-year average. Far above 1× = 'summer' earnings.")
        c4.metric("Normalised P/E", f"{cread.normalized_pe:.1f}×" if cread.normalized_pe else "n/a",
                  help="Trailing P/E restated at average margins — what the P/E would be on normal earnings.")
        st.markdown(f"<span style='color:{colour};font-weight:600'>{cread.phase}</span> · "
                    f"tier: {cread.tier} · Fundamental-score damping: {cread.damping:.0%}",
                    unsafe_allow_html=True)
        st.caption(cread.note)
        if cread.annual_margins:
            st.caption("Annual operating margins: " + " · ".join(
                f"{y}: {m:.0%}" for y, m in cread.annual_margins.items()))

    try:
        import adr_premium
        is_adr = adr_premium.supported(ticker)
    except Exception:
        is_adr = False
    if not is_adr:
        return
    pr = _adr_premium_cached(ticker)
    st.markdown(f"##### 🌏 ADR Premium vs {adr_premium.ADR_MAP[ticker.upper()]['local_name']}")
    if pr is None:
        st.info("ADR premium unavailable (home-market or FX feed missing).")
        return
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Premium (last US close)", f"{pr.premium:+.1%}",
              f"{(pr.premium - pr.premium_20d) * 100:+.1f} pts vs 20-day avg" if pr.premium_20d is not None else None,
              delta_color="off")
    a2.metric("Fair value per ADR", f"${pr.fair_adr:.2f}",
              help=f"Latest {pr.local} {pr.local_price:,.0f} {pr.cfg['ccy']} ÷ FX {pr.fx:,.1f} × "
                   f"{pr.cfg['ords_per_adr']} shares per ADR.")
    a3.metric("Implied ADR now", f"${pr.adr_at(pr.premium):.2f}",
              help="Today's home price at the last observed premium — useful before the US open.")
    a4.metric("Premium range", f"{pr.premium_min:.0%} – {pr.premium_max:.0%}")

    fig = go.Figure(go.Scatter(x=pr.history.index, y=pr.history["premium"] * 100,
                               mode="lines", line=dict(color="#4FC3F7", width=2), name="Premium %"))
    fig.add_hline(y=0, line=dict(color="#888", dash="dot"))
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10),
                      yaxis_title="Premium %", template="plotly_dark", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    rows = []
    for p in (pr.premium, 0.20, 0.10, 0.0):
        rows.append({"If premium is": f"{p:.0%}" + (" (now)" if p == pr.premium else ""),
                     "ADR price at today's home price": f"${pr.adr_at(p):.2f}",
                     "Change vs last close": f"{pr.adr_at(p) / pr.adr_price - 1:+.1%}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    lvl = st.number_input("Translate an ADR level (e.g. your stop) into the home-market price",
                          min_value=0.0, value=float(round(pr.adr_price * 0.8, 2)), step=1.0,
                          key=f"adr_lvl_{ticker}")
    if lvl:
        st.caption(" · ".join(
            f"at {p:.0%} premium → {pr.cfg['ccy']} {pr.local_trigger(lvl, p):,.0f}"
            for p in (pr.premium, 0.20, 0.0)))
    st.caption("Sessions don't overlap, so one day's premium is noisy — watch the trend. "
               + pr.cfg.get("session_note", ""))


def render_stock_detail(ticker: str, data: dict):
    company_info = data["company_info"]
    fund_data = data["fund_data"]
    fund_result = data["fund_result"]
    tech_result = data["tech_result"]
    chart_df = data["chart_df"]
    recommendation = data["recommendation"]
    governance = data.get("governance")

    # Prefetch macro / sector / news (cached)
    macro_result = None
    sector_result = None
    news_result = None
    try:
        macro_result = run_macro_analysis()
    except Exception:
        pass
    try:
        if macro_result and macro_result.cycle:
            yc = macro_result.yield_curve
            rates_rising = (yc.get("10y_change_3m") or 0) > 0
            sector_result = run_sector_analysis(macro_result.cycle.phase, rates_rising)
            sector_result = _enrich_sector_for_stock(sector_result, company_info)
    except Exception:
        pass
    try:
        news_result = run_news_analysis(ticker, company_info.get("name", ticker))
    except Exception:
        pass

    # Reasoning engine
    engine = ReasoningEngine()
    ci_for_engine = {**company_info, "ticker": ticker}
    verdict = engine.synthesize(
        company_info=ci_for_engine,
        fund_data=fund_data,
        fund_result=fund_result,
        tech_result=tech_result,
        recommendation=recommendation,
        governance=governance,
        macro_result=macro_result,
        sector_result=sector_result,
        news_result=news_result,
        risk_profile=data.get("risk_profile"),
        sr_levels=getattr(tech_result, 'support_resistance', []),
    )

    # Persist the verdict so we can later measure predictive accuracy
    # (hit-rate / IC via recommendations_store.performance_report()).
    # Best-effort: never let tracking break the UI.
    try:
        import recommendations_store as _reco_store

        _reco_store.record_verdict(
            ticker=ticker,
            verdict=verdict,
            price=company_info.get("price"),
            source="app",
        )
    except Exception:
        pass  # tracking is best-effort; never break the UI

    # Header metrics row
    col1, col2, col3, col4, col5 = st.columns(5)
    price = company_info.get("price")
    col1.metric("Price", f"${price:.2f}" if price else "N/A")
    col2.metric("Market Cap", format_large_number(company_info.get("market_cap")))
    w52h = company_info.get("52w_high")
    w52l = company_info.get("52w_low")
    col3.metric("52W Range", f"${w52l:.0f}–${w52h:.0f}" if w52l and w52h else "N/A")
    col4.metric("Beta", f"{company_info['beta']:.2f}" if company_info.get("beta") else "N/A")
    col5.metric("Avg Volume", f"{company_info['avg_volume']:,.0f}" if company_info.get("avg_volume") else "N/A")

    # Data freshness — how live is what you're looking at, + force-refresh
    try:
        _render_freshness_bar(
            ticker, data.get("_freshness"),
            st.session_state.get("_period", "1y"),
            st.session_state.get("_fund_weight", 60),
        )
    except Exception:
        pass
    st.divider()

    # ── 4-Gate badges ──
    qs = data.get("quality_scores")
    dcf = data.get("dcf_result")
    te = data.get("tech_enhanced")

    # Gate 1: Business Quality
    pf = getattr(qs, "piotroski_f", None) if qs else None
    gov_risk = getattr(governance, "overall_risk_level", None) if governance else None
    # Track WHICH sub-checks fail so the card can explain the verdict instead of
    # just showing a bare PASS/FAIL. Each condition maps to a human-readable cause.
    _biz_fail_reasons = []
    if pf is not None and pf < 5:
        _biz_fail_reasons.append(f"Piotroski F {pf}/9 (weak)")
    if fund_result.overall_score < 0:
        _biz_fail_reasons.append(f"fundamentals net-negative ({fund_result.overall_score:+.2f})")
    if gov_risk == "CRITICAL":
        _biz_fail_reasons.append("governance risk CRITICAL")
    biz_pass = not _biz_fail_reasons
    biz_label = "PASS" if biz_pass else "FAIL"
    biz_color = "#00C853" if biz_pass else "#FF1744"
    biz_reason = "" if biz_pass else " · ".join(_biz_fail_reasons)

    # Gate 2: Price (DCF)
    mos = getattr(dcf, "margin_of_safety", None) if dcf and not getattr(dcf, "error", None) else None
    if mos is not None and mos > 0.20:
        price_label, price_color = "ATTRACTIVE", "#00C853"
    elif mos is not None and mos > -0.10:
        price_label, price_color = "FAIR", "#FFD54F"
    else:
        price_label, price_color = "STRETCHED", "#FF1744"

    # Gate 3: Timing (technical)
    mom_signal = None
    if te:
        try:
            mom_signal = te.momentum.momentum_signal
        except Exception:
            pass
    timing_ok = (
        tech_result.overall_score >= 0.05 and
        mom_signal in (None, "UNKNOWN", "BULLISH", "BULL", "STRONG_BULL", "NEUTRAL")
    )
    timing_label = "FAVORABLE" if timing_ok else "WAIT"
    timing_color = "#00C853" if timing_ok else "#FFA726"

    # Gate 4: Trade setup (risk profile has stop and target)
    rp = data.get("risk_profile")
    has_stop = rp and bool(getattr(rp, "stop_losses", []))
    has_target = rp and bool(getattr(rp, "risk_reward", []))
    trade_label = "READY" if (has_stop or has_target) else "SETUP NEEDED"
    trade_color = "#00C853" if (has_stop or has_target) else "#FFA726"

    # Per-gate reason line — always tell the user WHY a gate reads the way it
    # does, so a FAIL/WAIT is never a bare verdict with no cause.
    _biz_ok_reason = f"Piotroski {pf}/9 · gov {gov_risk or 'n/a'}" if pf is not None else "quality checks clear"
    _price_reason = (f"margin of safety {mos:+.0%}" if mos is not None else "no DCF")
    _timing_reason = f"tech {tech_result.overall_score:+.2f}" + (f" · {mom_signal}" if mom_signal else "")
    _trade_reason = ("stop & target set" if (has_stop and has_target)
                     else "stop set" if has_stop else "target set" if has_target
                     else "no stop/target yet")

    gate_cols = st.columns(4)
    for col, gate_name, label, color, icon, reason in [
        (gate_cols[0], "BUSINESS & GOVERNANCE", biz_label, biz_color, "🏢",
         biz_reason if not biz_pass else _biz_ok_reason),
        (gate_cols[1], "FAIR PRICE", price_label, price_color, "💰", _price_reason),
        (gate_cols[2], "GOOD TIMING", timing_label, timing_color, "⏱️", _timing_reason),
        (gate_cols[3], "TRADE SETUP", trade_label, trade_color, "🛡️", _trade_reason),
    ]:
        col.markdown(
            f"<div style='text-align:center;padding:0.7rem;background:{color}11;"
            f"border:1px solid {color}44;border-radius:10px'>"
            f"<div style='font-size:1.2rem'>{icon}</div>"
            f"<div style='color:#b2b8be;font-size:0.65rem;text-transform:uppercase;letter-spacing:0.08em'>{gate_name}</div>"
            f"<div style='color:{color};font-size:0.95rem;font-weight:700;margin-top:0.2rem'>{label}</div>"
            f"<div style='color:#c0c6cc;font-size:0.66rem;margin-top:0.25rem;line-height:1.25'>{reason}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    st.markdown("<br>", unsafe_allow_html=True)

    # 5 Tabs
    (tab_verdict, tab_business, tab_valuation, tab_timing, tab_trade,
     tab_intel, tab_advanced) = st.tabs([
        "🎯 Verdict", "🏢 Business Quality", "💰 Valuation", "⏱️ Timing", "🛡️ Trade Plan",
        "🧠 Intelligence", "🔬 Advanced Signals"
    ])

    # ── TAB 1: VERDICT ──
    with tab_verdict:
        vc = verdict.score_color
        action_emoji = {"STRONG BUY": "🟢", "BUY": "🟩", "HOLD": "🟡", "SELL": "🟧", "STRONG SELL": "🔴"}.get(verdict.action, "⚪")
        st.markdown(
            f"<div style='background:linear-gradient(135deg,{vc}22,{vc}08);"
            f"border:2px solid {vc};border-radius:14px;padding:1.5rem 1.8rem;margin-bottom:1rem'>"
            f"<div style='display:flex;align-items:center;gap:1.2rem;flex-wrap:wrap'>"
            f"<div style='font-size:3rem'>{action_emoji}</div>"
            f"<div style='flex:1;min-width:200px'>"
            f"<div style='color:{vc};font-size:2rem;font-weight:800;letter-spacing:1px'>{verdict.action}</div>"
            f"<div style='color:#aaa;font-size:0.9rem;margin-top:0.2rem'>Confidence: <b>{verdict.confidence}</b> · "
            f"Composite Score: <b>{verdict.composite_score:+.3f}</b></div>"
            f"</div>"
            f"<div style='text-align:right;min-width:120px'>"
            f"<div style='color:{vc};font-size:2.4rem;font-weight:700'>{verdict.composite_score:+.2f}</div>"
            f"<div style='color:#a6acb2;font-size:0.75rem'>MULTI-FACTOR SCORE</div>"
            f"</div></div>"
            f"<div style='color:#ccc;font-size:0.92rem;margin-top:1rem;line-height:1.6'>{verdict.thesis}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # ── Reconciled read ──────────────────────────────────────────────────
        # The app runs TWO independent models: the 7-pillar ReasoningEngine
        # (this tab's action/score) and the contradiction meta-layer's net lean
        # (Intelligence tab). They weight signals differently and can DIVERGE.
        # Rather than let the user discover that by flipping tabs and getting
        # whiplash, surface it here: one plain-English read that names the
        # disagreement and the swing factor. narrate_state() resolves it via the
        # LLM seam (deterministic fallback if no provider).
        try:
            import contradiction as _contra
            import intelligence_note as _intel
            import thesis_ledger as _tl
            _bundle = _intel._gather(ticker, 100_000.0)
            _con = _contra.detect(_bundle.get("layers") or {})
            _al = _con.get("alignment") or {}
            _net = _al.get("net_score", 0.0)
            _eng = verdict.composite_score
            # Do the two models agree on direction? (both +, both -, or both flat)
            def _sgn(x):
                return 1 if x > 0.15 else -1 if x < -0.15 else 0
            _diverge = _sgn(_net) != _sgn(_eng)
            _band = "#FFA726" if _diverge else "#42A5F5"
            _hdr = ("⚖️ Models diverge — read with care" if _diverge
                    else "✅ Models agree")
            # Build the plain-English reconciliation from the same payload the
            # Intelligence tab uses, so the two tabs tell ONE story.
            _payload = {
                "ticker": ticker, "alignment": _al,
                "stances": {k: {"stance": v.get("stance"), "strength": v.get("strength"),
                                "reason": v.get("reason"), "layer": v.get("layer"),
                                "score": v.get("score")}
                            for k, v in (_con.get("stances") or {}).items()},
                "tensions": [{"tension": t.get("tension"), "severity": t.get("severity")}
                             for t in (_con.get("contradictions") or [])],
            }
            _read = _tl.narrate_state(_payload, ticker=ticker, use_ai=True)
            st.markdown(
                f"<div style='background:{_band}0f;border:1px solid {_band}55;"
                f"border-left:4px solid {_band};border-radius:0 10px 10px 0;"
                f"padding:0.8rem 1.1rem;margin-bottom:1rem'>"
                f"<div style='color:{_band};font-weight:700;font-size:0.9rem;margin-bottom:0.35rem'>{_hdr}</div>"
                f"<div style='color:#bbb;font-size:0.82rem;margin-bottom:0.5rem'>"
                f"7-pillar verdict <b style='color:#ddd'>{verdict.action}</b> "
                f"(score {_eng:+.2f}, {verdict.confidence} confidence) · "
                f"signal net lean <b style='color:#ddd'>{_net:+.2f}</b> "
                f"({_al.get('bullish',0)}↑ / {_al.get('bearish',0)}↓ / {_al.get('neutral',0)}→)"
                f"</div>"
                f"<div style='color:#e0e0e0;font-size:0.88rem;line-height:1.55'>{_read}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        except Exception:
            pass  # reconciliation is additive; never block the verdict card

        st.markdown("##### Reasoning Chain — 7-Pillar Analysis")
        signal_colors = {"BULLISH": "#00C853", "NEUTRAL": "#FFD54F", "CAUTION": "#FFA726", "BEARISH": "#FF1744"}
        signal_icons = {"BULLISH": "🟢", "NEUTRAL": "🟡", "CAUTION": "🟠", "BEARISH": "🔴"}
        pillar_icons = {"Governance": "🏛️", "Macro": "🌍", "Sector": "📊", "Fundamental": "💰", "Technical": "📈", "Sentiment": "📰", "Risk": "🛡️"}
        pillar_accent = {"Governance": "#AB47BC", "Macro": "#26A69A", "Sector": "#42A5F5", "Fundamental": "#FFA726", "Technical": "#667eea", "Sentiment": "#EF5350", "Risk": "#FFCA28"}
        pillar_bg = {
            "Governance": "linear-gradient(135deg, rgba(171,71,188,0.10), rgba(171,71,188,0.03))",
            "Macro": "linear-gradient(135deg, rgba(38,166,154,0.10), rgba(38,166,154,0.03))",
            "Sector": "linear-gradient(135deg, rgba(66,165,245,0.10), rgba(66,165,245,0.03))",
            "Fundamental": "linear-gradient(135deg, rgba(255,167,38,0.10), rgba(255,167,38,0.03))",
            "Technical": "linear-gradient(135deg, rgba(102,126,234,0.10), rgba(102,126,234,0.03))",
            "Sentiment": "linear-gradient(135deg, rgba(239,83,80,0.10), rgba(239,83,80,0.03))",
            "Risk": "linear-gradient(135deg, rgba(255,202,40,0.10), rgba(255,202,40,0.03))",
        }
        for step in verdict.reasoning_chain:
            sc = signal_colors.get(step.signal, "#888")
            si = signal_icons.get(step.signal, "⚪")
            pi = pillar_icons.get(step.pillar, "•")
            bg = pillar_bg.get(step.pillar, "rgba(28,31,48,0.5)")
            accent = pillar_accent.get(step.pillar, "#888")
            bar_pct = (step.score + 1) / 2 * 100
            bar_color = "#00C853" if step.score > 0.15 else "#FF1744" if step.score < -0.15 else "#FFD54F"
            st.markdown(
                f"<div style='padding:0.7rem 0.9rem;background:{bg};"
                f"border-left:4px solid {accent};border-radius:0 12px 12px 0;margin-bottom:0.45rem;"
                f"border:1px solid {accent}18;border-left:4px solid {accent}'>"
                f"<div style='display:flex;align-items:center;gap:0.6rem'>"
                f"<span style='font-size:1.15rem'>{pi}</span>"
                f"<span style='color:{accent};font-weight:700;flex:1;font-size:0.95rem'>{step.pillar}</span>"
                f"<span style='font-size:0.85rem'>{si} <span style='color:{sc};font-weight:600'>{step.signal}</span></span>"
                f"<span style='color:{sc};font-weight:700;width:50px;text-align:right'>{step.score:+.2f}</span>"
                f"</div>"
                f"<div style='color:#e0e0e0;font-size:0.85rem;margin:0.35rem 0 0.3rem 1.8rem;font-weight:600'>{_md_to_html(step.headline)}</div>"
                f"<div style='color:#aaa;font-size:0.8rem;margin:0 0 0.4rem 1.8rem;line-height:1.5'>{_md_to_html(step.detail)}</div>"
                f"<div style='background:rgba(255,255,255,0.06);height:5px;border-radius:3px;margin:0 0 0 1.8rem'>"
                f"<div style='background:{bar_color};height:5px;border-radius:3px;width:{bar_pct:.0f}%;transition:width 0.3s'></div></div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        bb_col, ca_col = st.columns(2)
        with bb_col:
            def _case_html(text, accent_bg, border, color):
                pts = _split_labeled_points(text)
                items = "".join(
                    f"<li style='margin-bottom:0.35rem'>{_md_to_html(p)}</li>" for p in pts
                )
                return (f"<div style='padding:0.7rem 0.9rem;background:{accent_bg};"
                        f"border:1px solid {border};border-radius:10px;color:{color};"
                        f"font-size:0.88rem;line-height:1.6'>"
                        f"<ul style='margin:0;padding-left:1.1rem'>{items}</ul></div>")
            st.markdown("##### Bull Case")
            st.markdown(_case_html(verdict.bull_case, "rgba(0,200,83,0.06)",
                                   "rgba(0,200,83,0.2)", "#a5d6a7"), unsafe_allow_html=True)
            st.markdown("##### Bear Case")
            st.markdown(_case_html(verdict.bear_case, "rgba(255,23,68,0.06)",
                                   "rgba(255,23,68,0.2)", "#ef9a9a"), unsafe_allow_html=True)
        with ca_col:
            if verdict.catalysts:
                st.markdown("##### Catalysts to Watch")
                for cat in verdict.catalysts:
                    st.markdown(f"<div style='padding:0.35rem 0.6rem;background:rgba(102,126,234,0.08);border-left:3px solid #667eea;border-radius:0 6px 6px 0;margin-bottom:0.3rem;color:#b0bec5;font-size:0.85rem'>⚡ {_md_to_html(_flag_text(cat))}</div>", unsafe_allow_html=True)
            if verdict.key_risks:
                st.markdown("##### Key Risks")
                for risk in verdict.key_risks:
                    st.markdown(f"<div style='padding:0.35rem 0.6rem;background:rgba(255,87,34,0.08);border-left:3px solid #FF5722;border-radius:0 6px 6px 0;margin-bottom:0.3rem;color:#ffab91;font-size:0.85rem'>⚠️ {_md_to_html(_flag_text(risk))}</div>", unsafe_allow_html=True)
        if verdict.action_plan:
            st.markdown("##### Action Plan")
            st.markdown(f"<div style='padding:0.8rem 1rem;background:linear-gradient(135deg,rgba(102,126,234,0.08),rgba(118,75,162,0.08));border:1px solid rgba(102,126,234,0.25);border-radius:10px;color:#ccc;font-size:0.88rem;line-height:1.7'>{_md_to_html(verdict.action_plan)}</div>", unsafe_allow_html=True)

        st.divider()
        g1, g2, g3 = st.columns(3)
        with g1:
            _plotly_chart(create_gauge(fund_result.overall_score, "Fundamental"), width="stretch")
        with g2:
            _plotly_chart(create_gauge(tech_result.overall_score, "Technical"), width="stretch")
        with g3:
            _plotly_chart(create_gauge(verdict.composite_score, "Multi-Factor"), width="stretch")

        # Show any module errors so they're not silently hidden
        module_errors = data.get("_module_errors", {})
        if module_errors:
            with st.expander(f"⚠️ {len(module_errors)} module error(s) — click to expand", expanded=False):
                for mod, err in module_errors.items():
                    st.error(f"**{mod}**")
                    st.code(err, language="text")

    # ── TAB 2: BUSINESS QUALITY ──
    with tab_business:
        st.markdown("##### Valuation Metrics")
        vc4 = st.columns(4)
        vc4[0].metric("P/E (TTM)", f"{fund_data['pe_trailing']:.1f}" if fund_data.get('pe_trailing') else "N/A",
                      help="Price-to-Earnings (trailing 12 months). Lower = cheaper relative to current earnings. S&P 500 average ~20-25x.")
        vc4[1].metric("Forward P/E", f"{fund_data['pe_forward']:.1f}" if fund_data.get('pe_forward') else "N/A",
                      help="Price relative to next year's estimated earnings. Forward P/E < TTM P/E suggests earnings growth expected.")
        vc4[2].metric("PEG Ratio", f"{fund_data['peg_ratio']:.2f}" if fund_data.get('peg_ratio') else "N/A",
                      help="P/E divided by growth rate. <1 = potentially undervalued relative to growth. >2 = expensive growth.")
        vc4[3].metric("EV/EBITDA", f"{fund_data['ev_ebitda']:.1f}" if fund_data.get('ev_ebitda') else "N/A",
                      help="Enterprise Value / EBITDA. The most reliable acquisition metric. <10x = cheap, >20x = expensive.")

        vc4b = st.columns(4)
        vc4b[0].metric("P/B Ratio", f"{fund_data['pb_ratio']:.2f}" if fund_data.get('pb_ratio') else "N/A",
                       help="Price-to-Book. <1 = trading below asset value. Useful for banks/industrials, less so for asset-light tech.")
        vc4b[1].metric("P/S Ratio", f"{fund_data['ps_ratio']:.2f}" if fund_data.get('ps_ratio') else "N/A",
                       help="Price-to-Sales. Pre-profit companies often valued on revenue. <2x = cheap for tech, varies by sector.")
        vc4b[2].metric("EPS (TTM)", f"${fund_data['eps_trailing']:.2f}" if fund_data.get('eps_trailing') else "N/A")
        vc4b[3].metric("Book Value", f"${fund_data['book_value']:.2f}" if fund_data.get('book_value') else "N/A")

        st.divider()
        st.markdown("##### Profitability")
        pc5 = st.columns(5)
        pc5[0].metric("ROE", format_pct(fund_data.get('roe'), mult100=True),
                      help="Return on Equity. How much profit per dollar of shareholder equity. >15% = strong. Buffett target: >20%.")
        pc5[1].metric("ROA", format_pct(fund_data.get('roa'), mult100=True),
                      help="Return on Assets. Profit relative to total assets. >5% is good. Reflects asset efficiency.")
        pc5[2].metric("Gross Margin", format_pct(fund_data.get('gross_margin'), mult100=True),
                      help="Revenue minus cost of goods sold. Higher = more pricing power. Software: 60-80%, retail: 20-30%.")
        pc5[3].metric("Op. Margin", format_pct(fund_data.get('operating_margin'), mult100=True),
                      help="Operating income / revenue. Shows profitability before interest and taxes. Higher = more efficient.")
        pc5[4].metric("Net Margin", format_pct(fund_data.get('net_margin'), mult100=True),
                      help="Bottom-line profit as % of revenue. Wide margins = durable competitive advantage.")

        st.divider()
        st.markdown("##### Growth & Financial Health")
        gh = st.columns(4)
        gh[0].metric("Revenue Growth", format_pct(fund_data.get('revenue_growth'), mult100=True),
                     help="YoY revenue increase. >20% = high growth, 10-20% = healthy, <5% = mature/slow.")
        gh[1].metric("Earnings Growth", format_pct(fund_data.get('earnings_growth'), mult100=True))
        de = fund_data.get('debt_to_equity')
        gh[2].metric("Debt/Equity", f"{de:.1f}" if de else "N/A",
                     help="Total debt / shareholder equity. <1 = conservative, >2 = leveraged. Context matters (utilities can be higher).")
        gh[3].metric("Free Cash Flow", format_large_number(fund_data.get('free_cashflow')),
                     help="Free Cash Flow = Operating cash minus capex. The 'real' earnings — harder to manipulate than net income.")

        trends = data.get("financial_trends", {})
        if trends:
            st.divider()
            st.markdown("##### Financial Trends (YoY)")
            tc4 = st.columns(4)
            def trend_metric(col, label, val):
                if val is not None:
                    delta_str = f"{val:+.1%}"
                    col.metric(label, delta_str, delta=delta_str)
                else:
                    col.metric(label, "N/A")
            trend_metric(tc4[0], "Revenue YoY", trends.get("revenue_yoy"))
            trend_metric(tc4[1], "Net Income YoY", trends.get("net_income_yoy"))
            trend_metric(tc4[2], "FCF YoY", trends.get("fcf_yoy"))
            trend_metric(tc4[3], "Op. Income YoY", trends.get("operating_income_yoy"))

            rev_series = trends.get("revenue_series", {})
            ni_series = trends.get("net_income_series", {})
            if rev_series:
                dates = sorted(rev_series.keys())
                trend_fig = go.Figure()
                trend_fig.add_trace(go.Bar(x=dates, y=[rev_series[d]/1e9 for d in dates], name="Revenue ($B)", marker_color="#42A5F5"))
                if ni_series:
                    ni_dates = sorted(ni_series.keys())
                    trend_fig.add_trace(go.Bar(x=ni_dates, y=[ni_series[d]/1e9 for d in ni_dates], name="Net Income ($B)", marker_color="#66BB6A"))
                trend_fig.update_layout(template="plotly_dark", height=280, barmode="group", margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis_title="$B")
                _plotly_chart(trend_fig, width="stretch")

        st.divider()
        st.markdown("##### Governance & Red Flags")
        if governance:
            gov_risk_level = getattr(governance, "overall_risk_level", None)
            gov_score = getattr(governance, "risk_score", None)
            gov_color = "#FF1744" if gov_risk_level == "CRITICAL" else "#FFA726" if gov_risk_level == "HIGH" else "#FFD54F" if gov_risk_level == "MEDIUM" else "#00C853"
            g_c1, g_c2 = st.columns(2)
            g_c1.markdown(f"<div style='text-align:center;padding:1rem;background:{gov_color}18;border:1px solid {gov_color}66;border-radius:10px'>"
                          f"<div style='color:{gov_color};font-size:1.8rem;font-weight:800'>{gov_risk_level or 'N/A'}</div>"
                          f"<div style='color:#ccc;font-weight:600'>Governance Risk</div>"
                          f"<div style='color:#b2b8be;font-size:0.78rem'>Score: {gov_score or 'N/A'}</div>"
                          f"</div>", unsafe_allow_html=True)
            red_flags = getattr(governance, "red_flags", []) or []
            with g_c2:
                if red_flags:
                    st.markdown("**Red Flags**")
                    _sev_color = {"CRITICAL": "#FF1744", "HIGH": "#FF6E40",
                                  "MEDIUM": "#FFA726", "LOW": "#FFD54F", "OK": "#00C853"}
                    # ISS-derived flags use a counter-intuitive 1-10 scale where HIGHER = WORSE.
                    # Spell out what each metric means so a "10/10" doesn't read like an A-grade.
                    _iss_reason = {
                        "Audit Risk": "measures accounting & audit-oversight risk — a high score flags aggressive accounting, weak controls, or auditor concerns.",
                        "Board Risk": "measures board independence & effectiveness — a high score flags insider-dominated or entrenched boards.",
                        "Compensation Risk": "measures whether executive pay is aligned with shareholder returns — a high score flags pay that rewards management regardless of performance.",
                        "Shareholder Rights": "measures protection of minority shareholders — a high score flags anti-takeover devices, dual-class shares, or limited voting rights.",
                        "Overall Governance": "composite of the four ISS pillars — a high score flags broad governance weakness.",
                    }
                    _iss_shown = False
                    for flag in red_flags[:6]:
                        _sev = getattr(flag, "severity", "") or ""
                        _title = getattr(flag, "title", None)
                        _detail = getattr(flag, "detail", None) or ""
                        _is_iss = getattr(flag, "is_iss_derived", False)
                        _bc = _sev_color.get(_sev, "#FF1744")
                        if _is_iss and not _iss_shown:
                            st.caption("ⓘ ISS governance scores run **1 (low risk) → 10 (high risk)** — higher is worse.")
                            _iss_shown = True
                        if _title:
                            _reason = _iss_reason.get(_title) if _is_iss else None
                            _detail_color = "#ffab91" if _sev != "OK" else "#a5d6a7"
                            _body = (f"<b style='color:#fff'>{_title}</b>"
                                     + (f" <span style='color:{_bc};font-size:0.72rem;font-weight:700'>{_sev}</span>" if _sev else "")
                                     + (f"<br><span style='color:{_detail_color}'>{_md_to_html(_detail)}</span>" if _detail else "")
                                     + (f"<br><span style='color:#90a4ae;font-size:0.74rem'>{_reason}</span>" if _reason else ""))
                        else:
                            _body = _md_to_html(_flag_text(flag))
                        _icon = "🚩" if _sev != "OK" else "✅"
                        st.markdown(f"<div style='padding:0.4rem 0.6rem;background:{_bc}14;border-left:3px solid {_bc};border-radius:0 6px 6px 0;margin-bottom:0.3rem;font-size:0.83rem;line-height:1.45'>{_icon} {_body}</div>", unsafe_allow_html=True)
                else:
                    st.success("No major governance red flags detected.")
        else:
            st.info("Governance data unavailable.")

        st.divider()
        st.markdown("##### Earnings Quality")
        eq = data.get("earnings_quality")
        if eq:
            eq_color = "#00C853" if eq.overall_score > 0.1 else "#FFA726" if eq.overall_score > -0.1 else "#FF1744"

            # Verdict band — headline only
            st.markdown(
                f"<div style='padding:0.5rem 1rem;background:{eq_color}18;border:1px solid {eq_color}55;"
                f"border-radius:8px;margin:0.2rem 0 0.7rem'>"
                f"<span style='color:{eq_color};font-weight:800;font-size:1.02rem'>{eq.signal}</span>"
                f"<span style='color:#b2b8be;font-size:0.82rem'> · earnings-quality score {eq.overall_score:+.2f} "
                f"(cash-backing of reported profit)</span></div>",
                unsafe_allow_html=True)

            eq_cols = st.columns(4)
            eq_cols[0].metric("FCF Conversion", f"{eq.fcf_conversion_rate:.0%}" if eq.fcf_conversion_rate is not None else "N/A",
                              help="Free cash flow ÷ net income. Above ~80% = profits are backed by real cash.")
            eq_cols[1].metric("Sloan Accruals", f"{eq.sloan_accruals_ratio:.1%}" if eq.sloan_accruals_ratio is not None else "N/A",
                              help="Share of earnings from accruals vs cash. Lower is better; high accruals can flag aggressive accounting.")
            eq_cols[2].metric("Avg EPS Surprise", f"{eq.avg_surprise_pct:+.1f}%" if eq.avg_surprise_pct is not None else "N/A",
                              help="Average beat/miss vs consensus over recent quarters.")
            eq_cols[3].metric("SBC % FCF", f"{eq.sbc_pct_fcf:.1%}" if eq.sbc_pct_fcf is not None else "N/A",
                              help="Stock-based comp as a share of free cash flow. High = FCF flattered by non-cash pay.")

            # Per-signal reads pulled from the dataclass (not the run-on summary)
            _eq_rows = [
                ("FCF Conversion", eq.fcf_conversion_signal),
                ("Sloan Accruals", eq.sloan_signal),
                ("AR vs Revenue", eq.ar_divergence_signal),
                ("EPS Surprise Trend", eq.surprise_trend),
                ("Stock-Based Comp", eq.sbc_signal),
                ("Dilution", eq.dilution_signal),
            ]
            for _lbl, _sig in _eq_rows:
                if not _sig or _sig == "N/A":
                    continue
                _su = _sig.upper()
                _sc = "#00C853" if any(w in _su for w in ("STRONG", "CLEAN", "IMPROVING", "GOOD", "LOW")) else \
                      "#FF1744" if any(w in _su for w in ("WEAK", "AGGRESSIVE", "DETERIORAT", "HIGH", "POOR", "CONCERN")) else "#FFA726"
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;padding:0.22rem 0.6rem;"
                    f"border-bottom:1px solid rgba(255,255,255,0.04);font-size:0.82rem'>"
                    f"<span style='color:#aab'>{_lbl}</span>"
                    f"<span style='color:{_sc};font-weight:600'>{_sig}</span></div>",
                    unsafe_allow_html=True)

            if eq.quality_flags:
                for flag in eq.quality_flags:
                    st.caption(f"⚠️ {_md_to_html(_flag_text(flag))}")
        else:
            st.info("Earnings quality data unavailable.")

        st.divider()
        st.markdown("##### Capital Efficiency")
        ce = data.get("capital_efficiency")
        if ce:
            ce_color = "#00C853" if ce.overall_score > 0.1 else "#FFA726" if ce.overall_score > -0.1 else "#FF1744"
            wc = getattr(ce, "working_capital", None)
            cp = getattr(ce, "capex", None)
            cr = getattr(ce, "capital_return", None)  # dataclass field is singular

            # Verdict band — headline only
            st.markdown(
                f"<div style='padding:0.5rem 1rem;background:{ce_color}18;border:1px solid {ce_color}55;"
                f"border-radius:8px;margin:0.2rem 0 0.7rem'>"
                f"<span style='color:{ce_color};font-weight:800;font-size:1.02rem'>{ce.signal}</span>"
                f"<span style='color:#b2b8be;font-size:0.82rem'> · capital-efficiency score {ce.overall_score:+.2f} "
                f"(how well the business converts capital into shareholder value)</span></div>",
                unsafe_allow_html=True)

            ce_cols = st.columns(4)
            if wc:
                ce_cols[0].metric("Cash Conv. Cycle", f"{wc.ccc:.0f}d" if wc.ccc is not None else "N/A",
                                  help="Days to turn spending on inventory back into cash. Lower = more efficient.")
                ce_cols[1].metric("DSO", f"{wc.dso:.0f}d" if wc.dso is not None else "N/A",
                                  help="Days sales outstanding — how long customers take to pay.")
            if cp:
                ce_cols[2].metric("Capex/Revenue", f"{cp.capex_to_revenue:.1%}" if cp.capex_to_revenue is not None else "N/A",
                                  help="Capital spending as a share of revenue. High = heavy reinvestment/expansion.")
            if cr:
                _tsy = getattr(cr, "total_shareholder_yield", None)
                ce_cols[3].metric("Total Sh. Yield", f"{_tsy:.1%}" if _tsy is not None else "N/A",
                                  help="Dividend yield + net buyback yield returned to shareholders.")

            # Per-signal reads from the sub-metric dataclasses
            _ce_rows = []
            if wc and getattr(wc, "working_capital_signal", None):
                _ce_rows.append(("Working Capital", wc.working_capital_signal))
            if cp and getattr(cp, "capex_signal", None):
                _ce_rows.append(("Capex Discipline", cp.capex_signal))
            if cr and getattr(cr, "leverage_signal", None):
                _ce_rows.append(("Leverage / Returns", cr.leverage_signal))
            for _lbl, _sig in _ce_rows:
                if not _sig or _sig == "N/A":
                    continue
                _su = _sig.upper()
                _sc = "#00C853" if any(w in _su for w in ("EFFICIENT", "STRONG", "IMPROVING", "DISCIPLINED", "LOW", "HEALTHY")) else \
                      "#FF1744" if any(w in _su for w in ("WEAK", "DETERIORAT", "HIGH LEVERAGE", "POOR", "STRETCHED", "CONCERN")) else "#FFA726"
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;padding:0.22rem 0.6rem;"
                    f"border-bottom:1px solid rgba(255,255,255,0.04);font-size:0.82rem'>"
                    f"<span style='color:#aab'>{_lbl}</span>"
                    f"<span style='color:{_sc};font-weight:600'>{_sig}</span></div>",
                    unsafe_allow_html=True)

            if getattr(ce, "quality_flags", None):
                for flag in ce.quality_flags:
                    st.caption(f"⚠️ {_md_to_html(_flag_text(flag))}")
        else:
            st.info("Capital efficiency data unavailable.")

    # ── TAB 3: VALUATION ──
    with tab_valuation:
        dcf = data.get("dcf_result")
        qs = data.get("quality_scores")

        _render_cycle_and_adr(ticker)

        st.markdown("##### DCF Intrinsic Value (3-Stage Model)")
        if dcf and dcf.intrinsic_value and not getattr(dcf, "error", None):
            price_now = dcf.current_price or company_info.get("price", 0)
            upside = dcf.upside_pct or 0
            mos_val = dcf.margin_of_safety or 0
            iv_color = "#00C853" if mos_val > 0.10 else "#FFA726" if mos_val > -0.10 else "#FF1744"
            label_color = "#00C853" if "Under" in str(dcf.valuation_label) else "#FF1744" if "Over" in str(dcf.valuation_label) else "#FFA726"
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Intrinsic Value", f"${dcf.intrinsic_value:.2f}",
                      help="DCF estimate of fair value per share based on projected free cash flows discounted at WACC.")
            d2.metric("Current Price", f"${price_now:.2f}" if price_now else "N/A")
            d3.metric("Upside / Downside", f"{upside:+.1%}" if dcf.upside_pct is not None else "N/A",
                      delta=f"{upside:+.1%}" if dcf.upside_pct is not None else None,
                      help="(Intrinsic Value - Current Price) / Current Price. Positive = potentially undervalued.")
            d4.metric("Margin of Safety", f"{mos_val:.1%}" if dcf.margin_of_safety is not None else "N/A",
                      help="Buffer between price and intrinsic value. Buffett's rule: buy only at >30% margin of safety.")
            st.markdown(
                f"<div style='padding:0.6rem 1rem;background:{iv_color}18;border:1px solid {iv_color}66;border-radius:8px;margin:0.5rem 0'>"
                f"<span style='color:{label_color};font-weight:700'>{dcf.valuation_label}</span>"
                f"  —  FCF Base: {format_large_number(dcf.fcf_base)}  ·  WACC: {dcf.wacc*100:.1f}%  ·  "
                f"Stage 1 Growth: {dcf.growth_stage1*100:.1f}%  ·  Stage 2 Growth: {dcf.growth_stage2*100:.1f}%  ·  "
                f"Terminal Growth: {dcf.terminal_growth*100:.1f}%</div>",
                unsafe_allow_html=True,
            )
            if dcf.sensitivity:
                st.markdown("**Sensitivity Analysis** — Intrinsic Value by WACC and Growth Rate")
                wacc_ds = sorted(set(k[0] for k in dcf.sensitivity))
                grow_ds = sorted(set(k[1] for k in dcf.sensitivity))
                z_vals = [[dcf.sensitivity.get((wd, gd)) for gd in grow_ds] for wd in wacc_ds]
                z_clean = [[v if v is not None else 0 for v in row] for row in z_vals]
                sen_fig = go.Figure(go.Heatmap(z=z_clean, x=[f"Growth {g:+.1f}%" for g in grow_ds], y=[f"WACC {w:+.1f}%" for w in wacc_ds], colorscale="RdYlGn", text=[[f"${v:.0f}" if v else "N/A" for v in row] for row in z_clean], texttemplate="%{text}", showscale=True))
                sen_fig.update_layout(template="plotly_dark", height=280, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)", title=f"Current Price: ${price_now:.2f}" if price_now else "")
                _plotly_chart(sen_fig, width="stretch")
        elif dcf and getattr(dcf, "error", None):
            st.info(f"DCF not computed: {dcf.error}")
        else:
            st.info("DCF valuation data unavailable.")

        st.divider()
        st.markdown("##### Quality & Distress Scores")
        if qs:
            q1, q2, q3 = st.columns(3)
            pf = qs.piotroski_f
            pf_color = "#00C853" if pf is not None and pf >= 7 else "#FFA726" if pf is not None and pf >= 4 else "#FF1744"
            q1.markdown(f"<div style='text-align:center;padding:1rem;background:{pf_color}18;border:1px solid {pf_color}66;border-radius:10px'>"
                        f"<div style='color:{pf_color};font-size:2.5rem;font-weight:800'>{pf if pf is not None else 'N/A'}<span style='font-size:1rem'>/9</span></div>"
                        f"<div style='color:#ccc;font-weight:600'>Piotroski F-Score</div>"
                        f"<div style='color:#b2b8be;font-size:0.78rem'>{qs.piotroski_label}</div></div>", unsafe_allow_html=True)
            az = qs.altman_z
            az_color = "#00C853" if az is not None and az > 2.99 else "#FFA726" if az is not None and az > 1.81 else "#FF1744"
            q2.markdown(f"<div style='text-align:center;padding:1rem;background:{az_color}18;border:1px solid {az_color}66;border-radius:10px'>"
                        f"<div style='color:{az_color};font-size:2.5rem;font-weight:800'>{f'{az:.2f}' if az is not None else 'N/A'}</div>"
                        f"<div style='color:#ccc;font-weight:600'>Altman Z-Score</div>"
                        f"<div style='color:#b2b8be;font-size:0.78rem'>{qs.altman_zone or 'N/A'}</div></div>", unsafe_allow_html=True)
            bm = qs.beneish_m
            bm_color = "#FF1744" if qs.beneish_flag else "#00C853"
            bm_label = "⚠️ Manipulation Risk" if qs.beneish_flag else "✅ Low Manipulation Risk"
            q3.markdown(f"<div style='text-align:center;padding:1rem;background:{bm_color}18;border:1px solid {bm_color}66;border-radius:10px'>"
                        f"<div style='color:{bm_color};font-size:2.5rem;font-weight:800'>{f'{bm:.2f}' if bm is not None else 'N/A'}</div>"
                        f"<div style='color:#ccc;font-weight:600'>Beneish M-Score</div>"
                        f"<div style='color:#b2b8be;font-size:0.78rem'>{bm_label}</div></div>", unsafe_allow_html=True)

        st.divider()
        st.markdown("##### Sector-Specific Multiples")
        sm = data.get("sector_metrics")
        if sm:
            sm_color = "#00C853" if sm.overall_score > 0.1 else "#FFA726" if sm.overall_score > -0.1 else "#FF1744"

            # Verdict band — headline only (no run-on summary dump)
            st.markdown(
                f"<div style='padding:0.6rem 1rem;background:{sm_color}18;border:1px solid {sm_color}55;"
                f"border-radius:8px;margin:0.3rem 0 0.7rem'>"
                f"<span style='color:{sm_color};font-weight:800;font-size:1.05rem'>{sm.signal}</span>"
                f"<span style='color:#b2b8be;font-size:0.8rem'> · score {sm.overall_score:+.2f} · "
                f"{sm.sector or 'N/A'} → {sm.applicable_module} module</span></div>",
                unsafe_allow_html=True)

            # Universal valuation — metric cards + a one-line read under each
            u = getattr(sm, "universal", None)
            if u:
                st.markdown("<span style='color:#aaa;font-size:0.8rem;font-weight:700'>VALUATION</span>",
                            unsafe_allow_html=True)
                sm_cols = st.columns(3)
                def _sig_color(sig):
                    s = (sig or "").upper()
                    if any(w in s for w in ("CHEAP", "ATTRACTIVE", "DEEP VALUE")): return "#00C853"
                    if any(w in s for w in ("EXPENSIVE", "STRETCHED", "EXTREME")): return "#FF1744"
                    if any(w in s for w in ("ELEVATED", "MODERATE")): return "#FFA726"
                    return "#888"
                with sm_cols[0]:
                    st.metric("EV/Revenue", f"{u.ev_revenue:.1f}x" if u.ev_revenue is not None else "N/A")
                    if u.ev_revenue is not None:
                        st.markdown(f"<span style='color:{_sig_color(u.ev_revenue_signal)};font-size:0.72rem'>"
                                    f"{u.ev_revenue_signal}</span>", unsafe_allow_html=True)
                with sm_cols[1]:
                    st.metric("EV/EBIT", f"{u.ev_ebit:.1f}x" if u.ev_ebit is not None else "N/A")
                    if u.ev_ebit is not None:
                        st.markdown(f"<span style='color:{_sig_color(u.ev_ebit_signal)};font-size:0.72rem'>"
                                    f"{u.ev_ebit_signal}</span>", unsafe_allow_html=True)
                with sm_cols[2]:
                    st.metric("Total Sh. Yield", f"{u.total_shareholder_yield:.1f}%" if u.total_shareholder_yield is not None else "N/A")
                    st.markdown("<span style='color:#a6acb2;font-size:0.72rem'>dividends + net buybacks</span>",
                                unsafe_allow_html=True)

            # Sector-specific module — broken out with its own metric row + read
            _mods = [
                ("saas", "SaaS", [("Rule of 40", "rule_of_40", "{:.1f}"),
                                  ("SBC-adj FCF Margin", "sbc_adjusted_fcf_margin", "{:.1f}%"),
                                  ("R&D Intensity", "rd_intensity", "{:.1f}%")]),
                ("reit", "REIT", [("P/FFO", "p_ffo", "{:.1f}x"),
                                  ("P/AFFO", "p_affo", "{:.1f}x"),
                                  ("FFO Yield", "ffo_yield", "{:.1f}%")]),
                ("bank", "Bank", [("Net Interest Margin", "nim_proxy", "{:.2f}%"),
                                  ("Efficiency Ratio", "efficiency_ratio", "{:.1f}%")]),
                ("retail", "Retail", [("GM Trend YoY", "gross_margin_trend", "{:+.1f}pp"),
                                      ("Rev / Employee", "revenue_per_employee", "${:,.0f}")]),
            ]
            for attr, label, fields in _mods:
                mod = getattr(sm, attr, None)
                if not mod:
                    continue
                st.markdown(f"<span style='color:#aaa;font-size:0.8rem;font-weight:700'>"
                            f"{label.upper()} METRICS</span>", unsafe_allow_html=True)
                mcols = st.columns(len(fields))
                for i, (flabel, fattr, fmt) in enumerate(fields):
                    v = getattr(mod, fattr, None)
                    mcols[i].metric(flabel, fmt.format(v) if v is not None else "N/A")
                if getattr(mod, "signal", None):
                    _mc = _sig_color(mod.signal) if any(w in mod.signal.upper() for w in
                          ("ELITE", "STRONG", "CHEAP", "WEAK", "EXPENSIVE")) else "#bbb"
                    st.markdown(f"<div style='color:{_mc};font-size:0.82rem;margin:0.2rem 0 0.5rem'>"
                                f"{_md_to_html(mod.signal)}</div>", unsafe_allow_html=True)

            # Quality flags — each as its own callout
            if sm.quality_flags:
                st.markdown("<span style='color:#aaa;font-size:0.8rem;font-weight:700'>FLAGS</span>",
                            unsafe_allow_html=True)
                for flag in sm.quality_flags:
                    st.caption(f"⚠️ {_md_to_html(_flag_text(flag))}")
        else:
            st.info("Sector multiples data unavailable.")

        st.divider()
        peer_comps_result = data.get("peer_comps_result")
        st.markdown("##### Peer Comparable Analysis")
        # Surface when a curated peer set / dominant-sector correction is in play,
        # so the comps aren't silently assumed to be the raw GICS sector group.
        try:
            from sector_taxonomy import get_peer_override
            _co = company_info
            _blend = _co.get("sector_blend")
            if get_peer_override(ticker):
                _dom = _co.get("dominant_sector") or ""
                _filed = _co.get("sector") or ""
                if _blend:
                    _seg = ", ".join(f"{s} {int(w*100)}%" for s, w in _blend)
                    st.caption(f"🎯 Curated peer set — {ticker} is a blend ({_seg}); "
                               f"comped against economic peers, not its lone GICS bucket «{_filed}».")
                else:
                    st.caption(f"🎯 Curated peer set — GICS files {ticker} under «{_filed}»; "
                               f"comped against its true economic peers instead.")
            elif _blend:
                _seg = ", ".join(f"{s} {int(w*100)}%" for s, w in _blend)
                st.caption(f"ℹ️ {ticker} revenue blend: {_seg}. Sector-relative metrics use "
                           f"«{_co.get('dominant_sector')}» (dominant), not the filed «{_co.get('sector')}».")
        except Exception:
            pass
        if peer_comps_result and peer_comps_result.peers:
            peer_rows = []
            for p in peer_comps_result.peers:
                peer_rows.append({
                    "Ticker": p.ticker,
                    "Company": p.name,
                    "Price": f"${p.price:.2f}" if p.price else "N/A",
                    "P/E": f"{p.pe_trailing:.1f}" if p.pe_trailing else "N/A",
                    "P/S": f"{p.ps_ratio:.2f}" if p.ps_ratio else "N/A",
                    "P/B": f"{p.pb_ratio:.2f}" if p.pb_ratio else "N/A",
                    "EV/EBITDA": f"{p.ev_ebitda:.1f}" if p.ev_ebitda else "N/A",
                    "Rev. Growth": f"{p.revenue_growth*100:.1f}%" if p.revenue_growth else "N/A",
                    "Net Margin": f"{p.net_margin*100:.1f}%" if p.net_margin else "N/A",
                    "Market Cap": format_large_number(p.market_cap),
                })
            peer_df = pd.DataFrame(peer_rows)
            st.dataframe(peer_df, width="stretch", hide_index=True)
            if peer_comps_result.error:
                st.caption(f"⚠️ {peer_comps_result.error}")

            with st.expander("🔬 Full Peer Analysis — Percentile Ranks, Medians & Chart", expanded=False):
                # Metric-key → display-label map, used by BOTH the percentile-rank
                # cards and the medians section below. Defined unconditionally: a
                # stock can clear the medians threshold (3 peers) without clearing
                # the rank threshold (5), so this must exist even when ranks are
                # suppressed — otherwise the medians loop hits UnboundLocalError.
                from peer_comps import MULTIPLES as _MULTIPLES
                rank_label_map = {k: lbl for k, lbl in _MULTIPLES}

                # Percentile rank cards
                if peer_comps_result.percentile_ranks:
                    st.markdown("**Percentile Ranks vs Peers** — *higher is better (valuation multiples adjusted: lower P/E = better rank)*")
                    rank_cols = st.columns(min(len(peer_comps_result.percentile_ranks), 5))
                    for ci2, (field_k, pct_val) in enumerate(peer_comps_result.percentile_ranks.items()):
                        card_color = "#00C853" if pct_val >= 60 else "#FFA726" if pct_val >= 40 else "#FF1744"
                        rank_cols[ci2 % len(rank_cols)].markdown(
                            f"<div style='text-align:center;padding:0.7rem 0.4rem;background:{card_color}18;"
                            f"border:1px solid {card_color}55;border-radius:8px;margin-bottom:0.3rem'>"
                            f"<div style='color:{card_color};font-size:1.5rem;font-weight:800'>{pct_val:.0f}</div>"
                            f"<div style='color:#b2b8be;font-size:0.7rem;text-transform:uppercase'>{rank_label_map.get(field_k, field_k)}</div>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                # Full multiples table with subject row highlighted
                st.markdown("**Full Multiples Table**")
                def _fmt_opt(v, fmt, mult=1, prefix="", suffix=""):
                    if v is None:
                        return "N/A"
                    try:
                        return f"{prefix}{v*mult:{fmt}}{suffix}"
                    except Exception:
                        return "N/A"

                full_rows = []
                for p in peer_comps_result.peers:
                    full_rows.append({
                        "Ticker": ("★ " if p.is_subject else "") + p.ticker,
                        "Company": p.name,
                        "Price": _fmt_opt(p.price, ".2f", prefix="$"),
                        "P/E": _fmt_opt(p.pe_trailing, ".1f"),
                        "Fwd P/E": _fmt_opt(p.pe_forward, ".1f"),
                        "EV/EBITDA": _fmt_opt(p.ev_ebitda, ".1f"),
                        "P/S": _fmt_opt(p.ps_ratio, ".2f"),
                        "P/B": _fmt_opt(p.pb_ratio, ".2f"),
                        "PEG": _fmt_opt(p.peg_ratio, ".2f"),
                        "ROE": _fmt_opt(p.roe, ".1f", mult=100, suffix="%"),
                        "Net Margin": _fmt_opt(p.net_margin, ".1f", mult=100, suffix="%"),
                        "Rev Growth": _fmt_opt(p.revenue_growth, ".1f", mult=100, suffix="%"),
                        "D/E": _fmt_opt(p.debt_to_equity, ".1f"),
                        "_is_subject": p.is_subject,
                    })
                full_df = pd.DataFrame(full_rows)

                def _highlight_subject(row):
                    if row.get("_is_subject", False):
                        return ["background-color: rgba(66,165,245,0.15); color: #90CAF9; font-weight:600"] * (len(row) - 1) + [""]
                    return [""] * len(row)

                display_full = full_df.drop(columns=["_is_subject"])
                st.dataframe(
                    display_full.style.apply(_highlight_subject, axis=1, subset=display_full.columns),
                    width="stretch",
                    hide_index=True,
                )

                # Sector medians vs subject
                if peer_comps_result.medians:
                    st.markdown("**Sector Medians vs Subject**")
                    subj_peer = next((p for p in peer_comps_result.peers if p.is_subject), None)
                    med_cols = st.columns(min(len(peer_comps_result.medians), 5))
                    for mi, (fk, med_val) in enumerate(peer_comps_result.medians.items()):
                        lbl = rank_label_map.get(fk, fk)
                        subj_v = getattr(subj_peer, fk, None) if subj_peer else None
                        delta_str = None
                        if subj_v is not None:
                            # percentage-based fields
                            if fk in ("roe", "net_margin", "gross_margin", "revenue_growth"):
                                delta_str = f"{(subj_v - med_val)*100:+.1f}pp vs median"
                            else:
                                delta_str = f"{subj_v - med_val:+.2f} vs median"
                        med_cols[mi % len(med_cols)].metric(
                            f"Median {lbl}",
                            _fmt_opt(med_val, ".2f"),
                            delta=delta_str,
                        )

                # Interactive bar chart
                from peer_comps import MULTIPLES as _PEER_MULTIPLES
                st.markdown("**Interactive Multiple Bar Chart**")
                multiples_choices = [(k, lbl) for k, lbl in _PEER_MULTIPLES]
                sel_multiple_lbl = st.selectbox(
                    "Visualize multiple",
                    [lbl for _, lbl in multiples_choices],
                )
                sel_multiple_key = next((k for k, lbl in multiples_choices if lbl == sel_multiple_lbl), None)
                if sel_multiple_key:
                    bar_tickers = []
                    bar_vals = []
                    bar_colors = []
                    subject_val = None
                    for p in peer_comps_result.peers:
                        v = getattr(p, sel_multiple_key, None)
                        if v is not None:
                            bar_tickers.append(p.ticker)
                            bar_vals.append(v)
                            bar_colors.append("#42A5F5" if p.is_subject else "#667eea")
                            if p.is_subject:
                                subject_val = v
                    if bar_vals:
                        bar_fig = go.Figure()
                        bar_fig.add_trace(go.Bar(
                            x=bar_tickers, y=bar_vals,
                            marker_color=bar_colors,
                            text=[f"{v:.2f}" for v in bar_vals],
                            textposition="auto",
                        ))
                        med_val_bar = peer_comps_result.medians.get(sel_multiple_key)
                        if med_val_bar is not None:
                            bar_fig.add_hline(
                                y=med_val_bar, line_dash="dash", line_color="#FFA726",
                                annotation_text=f"Sector Median: {med_val_bar:.2f}",
                                annotation_position="top right",
                            )
                        bar_fig.update_layout(
                            template="plotly_dark", height=320,
                            margin=dict(l=10, r=10, t=40, b=10),
                            title=f"{sel_multiple_lbl} vs Peers",
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            showlegend=False,
                        )
                        _plotly_chart(bar_fig, width="stretch")
        else:
            st.info("Peer comparison data unavailable.")

        analyst_targets = data.get("analyst_targets", {})
        current_price = company_info.get("price")
        if analyst_targets and current_price:
            st.divider()
            fig_pt = create_price_target_chart(current_price, analyst_targets)
            if fig_pt:
                _plotly_chart(fig_pt, width="stretch")
            at_cols = st.columns(4)
            at_cols[0].metric("Analyst Low", f"${analyst_targets.get('low',0):.2f}" if analyst_targets.get('low') else "N/A")
            at_cols[1].metric("Analyst Mean", f"${analyst_targets.get('mean',0):.2f}" if analyst_targets.get('mean') else "N/A")
            at_cols[2].metric("Analyst Median", f"${analyst_targets.get('median',0):.2f}" if analyst_targets.get('median') else "N/A")
            at_cols[3].metric("Analyst High", f"${analyst_targets.get('high',0):.2f}" if analyst_targets.get('high') else "N/A")

    # ── TAB 4: TIMING ──
    with tab_timing:
        sr_levels = getattr(tech_result, 'support_resistance', [])
        _plotly_chart(create_price_chart(chart_df, ticker, sr_levels=sr_levels), width="stretch")
        _plotly_chart(create_volume_chart(chart_df), width="stretch")

        if sr_levels:
            st.markdown("##### Support & Resistance Levels")
            current_price = company_info.get("price", 0)
            supports = [l for l in sr_levels if l.kind == "support"]
            resistances = [l for l in sr_levels if l.kind == "resistance"]

            sr_c1, sr_c2 = st.columns(2)
            with sr_c1:
                st.markdown("**Support Levels**")
                for lvl in sorted(supports, key=lambda l: l.price, reverse=True):
                    dist_pct = (current_price - lvl.price) / current_price * 100 if current_price else 0
                    sc_color = "#00C853" if lvl.strength == "strong" else "#69F0AE" if lvl.strength == "moderate" else "#A5D6A7"
                    st.markdown(f"<div style='padding:0.4rem 0.6rem;background:rgba(76,175,80,0.06);border-left:3px solid {sc_color};border-radius:0 8px 8px 0;margin-bottom:0.3rem'>"
                                f"<div style='display:flex;justify-content:space-between;align-items:center'>"
                                f"<span style='color:white;font-weight:600'>${lvl.price:.2f}</span>"
                                f"<span style='color:{sc_color};font-size:0.8rem;font-weight:600'>{lvl.strength.upper()}</span></div>"
                                f"<div style='color:#b2b8be;font-size:0.78rem'>{dist_pct:.1f}% below · {lvl.method}</div></div>", unsafe_allow_html=True)

            with sr_c2:
                st.markdown("**Resistance Levels**")
                for lvl in sorted(resistances, key=lambda l: l.price):
                    dist_pct = (lvl.price - current_price) / current_price * 100 if current_price else 0
                    rc_color = "#FF1744" if lvl.strength == "strong" else "#FF8A65" if lvl.strength == "moderate" else "#FFAB91"
                    st.markdown(f"<div style='padding:0.4rem 0.6rem;background:rgba(255,23,68,0.06);border-left:3px solid {rc_color};border-radius:0 8px 8px 0;margin-bottom:0.3rem'>"
                                f"<div style='display:flex;justify-content:space-between;align-items:center'>"
                                f"<span style='color:white;font-weight:600'>${lvl.price:.2f}</span>"
                                f"<span style='color:{rc_color};font-size:0.8rem;font-weight:600'>{lvl.strength.upper()}</span></div>"
                                f"<div style='color:#b2b8be;font-size:0.78rem'>{dist_pct:.1f}% above · {lvl.method}</div></div>", unsafe_allow_html=True)

        st.divider()
        st.markdown("##### Technical Indicators")
        ind = tech_result.indicators
        if ind:
            ind_cols = st.columns(4)
            for i, (k, v) in enumerate(ind.items()):
                ind_cols[i % 4].metric(k.replace("_", " "), f"{v:,.2f}" if isinstance(v, float) else str(v))

        _tech_signals = getattr(tech_result, "signals", None)
        if _tech_signals:
            with st.expander("📊 Full Technical Signal Breakdown", expanded=False):
                for sig in _tech_signals:
                    sig_name = getattr(sig, "name", str(sig))
                    sig_cat = getattr(sig, "category", "")
                    sig_val = getattr(sig, "value", None)
                    sig_interp = getattr(sig, "interpretation", "")
                    sig_score = getattr(sig, "score", 0) or 0
                    sc = "#00C853" if sig_score > 0.1 else "#FF1744" if sig_score < -0.1 else "#FFD54F"
                    bar_pct = (sig_score + 1) / 2 * 100
                    val_str = f"{sig_val:.4f}" if isinstance(sig_val, float) else str(sig_val) if sig_val is not None else "N/A"
                    st.markdown(
                        f"<div style='padding:0.5rem 0.8rem;background:rgba(15,17,30,0.6);"
                        f"border-left:3px solid {sc};border-radius:0 8px 8px 0;margin-bottom:0.35rem'>"
                        f"<div style='display:flex;align-items:center;gap:0.5rem'>"
                        f"<span style='color:{sc};font-weight:700;flex:1'>{sig_name}</span>"
                        f"<span style='color:#a6acb2;font-size:0.72rem;text-transform:uppercase'>{sig_cat}</span>"
                        f"<span style='color:#aaa;font-size:0.82rem;margin-left:0.5rem'>{val_str}</span>"
                        f"<span style='color:{sc};font-weight:600;width:48px;text-align:right'>{sig_score:+.2f}</span>"
                        f"</div>"
                        f"<div style='color:#b2b8be;font-size:0.78rem;margin:0.2rem 0 0.3rem 0'>{sig_interp}</div>"
                        f"<div style='background:rgba(255,255,255,0.06);height:4px;border-radius:2px'>"
                        f"<div style='background:{sc};height:4px;border-radius:2px;width:{bar_pct:.0f}%'></div></div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

        st.divider()
        st.markdown("##### Enhanced Technical Analysis")
        te = data.get("tech_enhanced")

        def _fmt(val, fmt="+.1f", suffix="%", fallback="N/A"):
            if val is None:
                return fallback
            return f"{val:{fmt}}{suffix}"

        if te:
            te_c1, te_c2, te_c3 = st.columns(3)
            rs = getattr(te, "rs", None)
            if rs:
                rs_composite = getattr(rs, "rs_composite", None)
                rs_color = "#00C853" if rs_composite and rs_composite > 0 else "#FF1744"
                te_c1.markdown(
                    f"<div style='padding:0.8rem;background:{rs_color}11;border:1px solid {rs_color}44;border-radius:8px'>"
                    f"<div style='color:#b2b8be;font-size:0.7rem;text-transform:uppercase'>Relative Strength</div>"
                    f"<div style='color:{rs_color};font-size:1.4rem;font-weight:700'>{getattr(rs, 'rs_signal', None) or 'N/A'}</div>"
                    f"<div style='color:#aaa;font-size:0.82rem'>RS Composite: {_fmt(rs_composite)}</div>"
                    f"<div style='color:#a6acb2;font-size:0.75rem'>1M: {_fmt(getattr(rs, 'rs_1m', None))}  3M: {_fmt(getattr(rs, 'rs_3m', None))}</div>"
                    f"</div>", unsafe_allow_html=True)
            mom = getattr(te, "momentum", None)
            if mom:
                mom_signal = getattr(mom, "momentum_signal", "") or ""
                mom_color = ("#00C853" if mom_signal in ("BULLISH", "BULL", "STRONG_BULL")
                             else "#FF1744" if mom_signal in ("BEARISH", "BEAR", "STRONG_BEAR")
                             else "#FFD54F")
                te_c2.markdown(
                    f"<div style='padding:0.8rem;background:{mom_color}11;border:1px solid {mom_color}44;border-radius:8px'>"
                    f"<div style='color:#b2b8be;font-size:0.7rem;text-transform:uppercase'>Momentum (ROC)</div>"
                    f"<div style='color:{mom_color};font-size:1.4rem;font-weight:700'>{mom_signal or 'N/A'}</div>"
                    f"<div style='color:#aaa;font-size:0.82rem'>12-1: {_fmt(getattr(mom, 'momentum_12_1', None))}</div>"
                    f"<div style='color:#a6acb2;font-size:0.75rem'>1M: {_fmt(getattr(mom, 'roc_1m', None))}  3M: {_fmt(getattr(mom, 'roc_3m', None))}</div>"
                    f"</div>", unsafe_allow_html=True)
            struct = getattr(te, "structure", None)
            if struct:
                struct_signal = getattr(struct, "structure_signal", "") or ""
                struct_color = ("#00C853" if struct_signal in ("BULLISH", "BREAKOUT", "STRONG", "NEAR_HIGH")
                                else "#FFA726")
                pct_from_high = getattr(struct, "pct_from_52w_high", None)
                vs_vwap = getattr(struct, "price_vs_vwap_90d", None)
                te_c3.markdown(
                    f"<div style='padding:0.8rem;background:{struct_color}11;border:1px solid {struct_color}44;border-radius:8px'>"
                    f"<div style='color:#b2b8be;font-size:0.7rem;text-transform:uppercase'>Price Structure</div>"
                    f"<div style='color:{struct_color};font-size:1.4rem;font-weight:700'>{struct_signal or 'N/A'}</div>"
                    f"<div style='color:#aaa;font-size:0.82rem'>From 52W High: {_fmt(pct_from_high)}</div>"
                    f"<div style='color:#a6acb2;font-size:0.75rem'>vs VWAP90: {_fmt(vs_vwap)}</div>"
                    f"</div>", unsafe_allow_html=True)
        else:
            st.info("Enhanced technical data unavailable.")

        st.divider()
        st.markdown("##### Macro Environment & Sector")
        if macro_result:
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Macro Phase", getattr(getattr(macro_result, "cycle", None), "phase", "N/A"))
            mc2.metric("VIX", f"{getattr(macro_result, 'vix', 'N/A')}")
            yc_data = getattr(macro_result, "yield_curve", {}) or {}
            mc3.metric("10Y Yield", f"{yc_data.get('10y', 'N/A')}")
            mc4.metric("2Y Yield", f"{yc_data.get('2y', 'N/A')}")
            if getattr(macro_result, "summary", None):
                st.markdown(f"<div style='padding:0.6rem 1rem;background:rgba(38,166,154,0.08);border-left:3px solid #26A69A;border-radius:0 8px 8px 0;color:#b2dfdb;font-size:0.85rem'>{_md_to_html(macro_result.summary)}</div>", unsafe_allow_html=True)
        else:
            st.info("Macro data unavailable.")

        if sector_result:
            st.divider()
            st.markdown("##### Sector Analysis")
            s1, s2 = st.columns(2)
            s1.metric("Current Sector", getattr(sector_result, "current_sector", company_info.get("sector", "N/A")))
            s2.metric("Cycle Alignment", getattr(sector_result, "cycle_alignment", "N/A"))
            if getattr(sector_result, "summary", None):
                st.caption(sector_result.summary)

        st.divider()
        st.markdown("##### News & Sentiment")
        if news_result:
            articles = getattr(news_result, "articles", []) or []
            overall = getattr(news_result, "overall_sentiment", 0.0) or 0.0
            label = getattr(news_result, "sentiment_label", "N/A")
            lbl_color = "#00C853" if overall > 0.05 else "#FF1744" if overall < -0.05 else "#FFA726"

            _bull = getattr(news_result, "bullish_count", 0)
            _bear = getattr(news_result, "bearish_count", 0)
            _neut = getattr(news_result, "neutral_count", 0)
            _on_subject = _bull + _bear + _neut
            ns_cols = st.columns(4)
            ns_cols[0].metric("Sentiment Score", f"{overall:+.2f}",
                              help="Weighted by recency AND how much each article is actually about this stock. "
                                   "Sector-roundup headlines that only mention it in passing are down-weighted.")
            ns_cols[1].metric("Signal", label)
            ns_cols[2].metric("On-Subject", f"{_on_subject} / {len(articles)}",
                              help="Articles genuinely about this stock vs total fetched. The gap is sector/basket "
                                   "headlines that merely name it — excluded from the bull/bear tally.")
            ns_cols[3].metric("Bull / Bear", f"{_bull} / {_bear}")

            if getattr(news_result, "summary", None):
                st.markdown(
                    f"<div style='padding:0.5rem 0.9rem;background:{lbl_color}14;border:1px solid {lbl_color}44;"
                    f"border-radius:8px;margin:0.4rem 0 0.7rem;color:#cfd8dc;font-size:0.85rem'>"
                    f"{_md_to_html(news_result.summary)}</div>", unsafe_allow_html=True)

            # Show the most on-subject articles first (stable within relevance),
            # so real single-name news isn't pushed below sector-basket mentions.
            _sorted_articles = sorted(
                articles, key=lambda a: getattr(a, "relevance", 1.0) or 1.0, reverse=True
            )
            for art in _sorted_articles[:6]:
                score = getattr(art, "sentiment_score", 0) or 0
                art_color = "#00C853" if score > 0.1 else "#FF1744" if score < -0.1 else "#888"
                a_label = getattr(art, "sentiment_label", "") or ""
                title = getattr(art, "title", None) or str(art)
                publisher = getattr(art, "publisher", "") or ""
                published = getattr(art, "published_at", "") or ""
                url = getattr(art, "url", "") or ""
                topics = getattr(art, "key_topics", []) or []
                is_reg = getattr(art, "is_regulatory", False)
                rel = getattr(art, "relevance", 1.0)
                if rel is None:
                    rel = 1.0
                # Down-weighted sector mentions render dimmed so it's visible at a
                # glance which headlines did NOT drive the aggregate score.
                low_rel = rel < 0.5
                card_bg = "rgba(120,120,120,0.04)" if low_rel else "rgba(66,165,245,0.05)"
                title_col = "#8a949c" if low_rel else "#e0e0e0"
                edge_col = "#4a4a4a" if low_rel else art_color
                title_html = f"<a href='{url}' target='_blank' style='color:{title_col};text-decoration:none'>{title}</a>" if url else title
                chips = ""
                if low_rel:
                    chips += ("<span style='background:rgba(255,255,255,0.06);color:#9aa;border-radius:4px;"
                              f"padding:0 6px;font-size:0.68rem;margin-left:4px' title='Sector/basket mention — down-weighted in the score'>SECTOR MENTION · rel {rel:.2f}</span>")
                if is_reg:
                    chips += "<span style='background:#FF174422;color:#FF6E8A;border-radius:4px;padding:0 6px;font-size:0.68rem;margin-left:4px'>REGULATORY</span>"
                for tp in topics[:3]:
                    chips += f"<span style='background:rgba(66,165,245,0.12);color:#90caf9;border-radius:4px;padding:0 6px;font-size:0.68rem;margin-left:4px'>{tp}</span>"
                meta = "  ·  ".join(x for x in (publisher, published) if x)
                score_col = "#666" if low_rel else art_color
                st.markdown(
                    f"<div style='padding:0.5rem 0.7rem;background:{card_bg};"
                    f"border-left:3px solid {edge_col};border-radius:0 6px 6px 0;margin-bottom:0.4rem;"
                    f"{'opacity:0.7' if low_rel else ''}'>"
                    f"<div style='color:{title_col};font-size:0.86rem;font-weight:600;line-height:1.3'>{title_html}</div>"
                    f"<div style='color:#7a8a99;font-size:0.72rem;margin-top:0.2rem'>"
                    f"<span style='color:{score_col};font-weight:700'>{a_label} ({score:+.2f})</span>"
                    f"{'  ·  ' + meta if meta else ''}{chips}</div></div>",
                    unsafe_allow_html=True)
        else:
            st.info("News sentiment data unavailable.")

    # ── TAB 5: TRADE PLAN ──
    with tab_trade:
        rp = data.get("risk_profile")
        st.markdown("##### Risk & Position Sizing")
        if rp:
            rm1, rm2, rm3, rm4 = st.columns(4)
            pos_sizes = getattr(rp, "position_sizes", []) or []
            first_pos = pos_sizes[0] if pos_sizes else None
            rm1.metric("Suggested Shares", str(first_pos.shares) if first_pos else "N/A",
                       help="Position size based on risking 1% of $100,000 account using the ATR stop-loss level.")
            rm2.metric("Risk Amount", format_large_number(first_pos.risk_amount if first_pos else None),
                       help="Dollar amount at risk if stop-loss is hit. Should not exceed 1-2% of total portfolio.")
            sharpe = getattr(rp, "sharpe_approx", None)
            rm3.metric("Sharpe Ratio", f"{sharpe:.2f}" if sharpe is not None else "N/A",
                       help="Return per unit of risk. >1 = good, >2 = very good, <0 = underperforming risk-free rate.")
            max_dd = getattr(rp, "max_drawdown", None)
            rm4.metric("Max Drawdown", f"{max_dd:.1%}" if max_dd is not None else "N/A",
                       help="Largest peak-to-trough decline. Measures downside risk and psychological pain of holding.")

            stop_levels = getattr(rp, "stop_losses", []) or []
            rr_scenarios = getattr(rp, "risk_reward", []) or []
            sl_col, tp_col = st.columns(2)
            with sl_col:
                st.markdown("**Stop-Loss Levels**")
                for sl in stop_levels[:4]:
                    stop_price = sl.stop_price
                    sl_type = sl.method
                    st.markdown(
                        f"<div style='padding:0.4rem 0.6rem;background:rgba(255,23,68,0.06);"
                        f"border-left:3px solid #FF1744;border-radius:0 8px 8px 0;margin-bottom:0.25rem;font-size:0.85rem'>"
                        f"<span style='color:white;font-weight:600'>${stop_price:.2f}</span>"
                        f"  <span style='color:#b2b8be'>{sl_type}</span></div>",
                        unsafe_allow_html=True,
                    )
            with tp_col:
                st.markdown("**Risk / Reward Targets**")
                for scenario in rr_scenarios[:4]:
                    tp_val = scenario.target_price
                    rr_ratio = getattr(scenario, "risk_reward_ratio", None)
                    label = getattr(scenario, "label", "Target")
                    rr_str = f"  R:R {rr_ratio:.1f}:1" if rr_ratio else ""
                    st.markdown(
                        f"<div style='padding:0.4rem 0.6rem;background:rgba(0,200,83,0.06);"
                        f"border-left:3px solid #00C853;border-radius:0 8px 8px 0;margin-bottom:0.25rem;font-size:0.85rem'>"
                        f"<span style='color:white;font-weight:600'>${tp_val:.2f}</span>"
                        f"  <span style='color:#b2b8be'>{label}{rr_str}</span></div>",
                        unsafe_allow_html=True,
                    )
        else:
            st.info("Risk profile unavailable.")

        st.divider()
        st.markdown("##### Credit & Macro Conditions")
        cc = data.get("credit_conditions")
        if cc:
            _cscore = cc.credit_score
            if _cscore is None:
                cc_color = "#888"
            else:
                cc_color = "#00C853" if _cscore > 0.1 else "#FFA726" if _cscore > -0.1 else "#FF1744"
            hy = getattr(cc, "hy_spread", None)
            ig = getattr(cc, "ig_spread", None)
            rr_cc = getattr(cc, "real_rates", None)
            cc_cols = st.columns(4)
            if hy:
                hy_perf = getattr(hy, "relative_performance_1m", None)
                cc_cols[0].metric("HY vs Duration (1M)", f"{hy_perf:+.1%}" if hy_perf is not None else "N/A")
                cc_cols[1].metric("HY Signal", hy.signal or "N/A")
            if ig:
                ig_perf = getattr(ig, "relative_performance_1m", None)
                cc_cols[2].metric("IG vs Duration (1M)", f"{ig_perf:+.1%}" if ig_perf is not None else "N/A")
            if rr_cc:
                cc_cols[3].metric("Real Rates", rr_cc.signal or "N/A")
            st.markdown(
                f"<div style='padding:0.6rem 1rem;background:{cc_color}18;border:1px solid {cc_color}55;border-radius:8px;margin:0.5rem 0'>"
                f"<span style='color:{cc_color};font-weight:700'>{cc.financial_conditions_signal or 'N/A'}</span>"
                f"  ·  Score: {f'{_cscore:+.3f}' if _cscore is not None else 'N/A'}  ·  {cc.summary}</div>",
                unsafe_allow_html=True,
            )
            _eq_impl = getattr(cc, "equity_implications", None)
            if _eq_impl:
                st.markdown("<span style='color:#aaa;font-size:0.8rem;font-weight:700'>EQUITY IMPLICATIONS</span>",
                            unsafe_allow_html=True)
                # equity_implications is a list[str]; render each as its own line, not a raw list dump
                _impl_items = _eq_impl if isinstance(_eq_impl, (list, tuple)) else [_eq_impl]
                for _imp in _impl_items:
                    _imp_s = str(_imp).strip()
                    if not _imp_s:
                        continue
                    _ic = "#00C853" if _imp_s.startswith("✅") else "#FF1744" if _imp_s.startswith(("⚠️", "❌", "🔴")) else "#90caf9"
                    _imp_clean = _imp_s.lstrip("✅⚠️❌🔴 ").strip()
                    st.markdown(
                        f"<div style='padding:0.3rem 0.7rem;background:{_ic}12;border-left:3px solid {_ic};"
                        f"border-radius:0 6px 6px 0;margin-bottom:0.25rem;color:#cfd8dc;font-size:0.82rem'>"
                        f"{_md_to_html(_imp_clean)}</div>", unsafe_allow_html=True)
        else:
            st.info("Credit conditions data unavailable.")

        st.divider()
        options_result = data.get("options_result")
        opt = options_result
        st.markdown("##### Options Market Signals")
        if opt and not getattr(opt, "error", None):
            # Signal banner
            _opt_signal = getattr(opt, "signal", "Neutral")
            _opt_expiry = getattr(opt, "nearest_expiry", "")
            _opt_summary = getattr(opt, "summary", "")
            # Colour by the volatility verdict first (rich=amber caution, cheap=green
            # opportunity), else by directional lean, else neutral blue.
            if "Rich" in _opt_signal:
                _opt_sig_color = "#FFA726"
            elif "Cheap" in _opt_signal:
                _opt_sig_color = "#00C853"
            elif "Bullish" in _opt_signal:
                _opt_sig_color = "#00C853"
            elif "Bearish" in _opt_signal:
                _opt_sig_color = "#FF1744"
            else:
                _opt_sig_color = "#42A5F5"
            st.markdown(
                f"<div style='padding:0.7rem 1rem;background:{_opt_sig_color}18;border:1px solid {_opt_sig_color}55;"
                f"border-radius:8px;margin-bottom:0.6rem'>"
                f"<span style='color:{_opt_sig_color};font-weight:700;font-size:1rem'>{_opt_signal}</span>"
                f"{'  ·  Expiry: ' + _opt_expiry if _opt_expiry else ''}"
                f"{'  ·  ' + _opt_summary if _opt_summary else ''}"
                f"</div>",
                unsafe_allow_html=True,
            )
            # Row 1: IV metrics
            _avg_iv = getattr(opt, "avg_iv", None)
            _rv30 = getattr(opt, "realized_vol_30d", None)
            _iv_prem = getattr(opt, "iv_premium", None)
            _iv_rank = getattr(opt, "iv_rank", None)
            _max_pain = getattr(opt, "max_pain_price", None)
            op_r1 = st.columns(5)
            op_r1[0].metric("ATM IV", f"{_avg_iv*100:.1f}%" if _avg_iv is not None else "N/A",
                            help="Implied volatility of near-the-money options. Reflects market's expected price move. Compare to Realized Vol.")
            op_r1[1].metric("30d Realized Vol", f"{_rv30*100:.1f}%" if _rv30 is not None else "N/A")
            op_r1[2].metric("IV Premium", f"{_iv_prem*100:+.1f}pp" if _iv_prem is not None else "N/A",
                            help="IV minus realized vol. Positive = options are expensive relative to actual moves — consider selling premium.")
            op_r1[3].metric("IV Term Rank", f"{_iv_rank:.0f}" if _iv_rank is not None else "N/A")
            op_r1[4].metric("Max Pain", f"${_max_pain:.2f}" if _max_pain else "N/A",
                            help="Strike price where the most options contracts expire worthless. Price often gravitates here near expiry.")
            # Row 2: Volume/OI metrics
            _pc_oi = getattr(opt, "put_call_oi_ratio", None)
            _pc_vol = getattr(opt, "put_call_vol_ratio", None)
            _call_oi = getattr(opt, "total_call_oi", None)
            _put_oi = getattr(opt, "total_put_oi", None)
            op_r2 = st.columns(4)
            op_r2[0].metric("Put/Call OI Ratio", f"{_pc_oi:.2f}" if _pc_oi is not None else "N/A",
                            help=">1 = more put open interest (bearish hedge or speculation). <0.7 = call-heavy, bullish sentiment.")
            op_r2[1].metric("Put/Call Vol Ratio", f"{_pc_vol:.2f}" if _pc_vol is not None else "N/A")
            op_r2[2].metric("Total Call OI", f"{_call_oi:,}" if _call_oi else "N/A")
            op_r2[3].metric("Total Put OI", f"{_put_oi:,}" if _put_oi else "N/A")
            # P/C contextual message
            if _pc_oi is not None:
                if _pc_oi > 1.3:
                    st.warning(f"Put/Call OI Ratio {_pc_oi:.2f} — elevated put activity suggests bearish hedging or speculation.")
                elif _pc_oi < 0.7:
                    st.success(f"Put/Call OI Ratio {_pc_oi:.2f} — call-heavy positioning suggests bullish sentiment.")
                else:
                    st.info(f"Put/Call OI Ratio {_pc_oi:.2f} — balanced positioning, no strong directional bias.")

            with st.expander("Options Chain & IV Skew", expanded=False):
                chain_summary = getattr(opt, "chain_summary", []) or []
                _spot = company_info.get("price")
                if chain_summary:
                    # IV skew chart — plot BOTH call-IV and put-IV curves across strikes.
                    # Skew lives in the gap: puts bid above calls on the downside = crash fear.
                    _sk_strk = [r.get("strike") for r in chain_summary]
                    _call_iv = [(r.get("call_iv") or 0) * 100 if r.get("call_iv") is not None else None for r in chain_summary]
                    _put_iv = [(r.get("put_iv") or 0) * 100 if r.get("put_iv") is not None else None for r in chain_summary]
                    _has_call = any(v is not None for v in _call_iv)
                    _has_put = any(v is not None for v in _put_iv)
                    if _has_call or _has_put:
                        skew_fig = go.Figure()
                        if _has_put:
                            skew_fig.add_trace(go.Scatter(
                                x=_sk_strk, y=_put_iv, mode="lines+markers",
                                line=dict(color="#FF6E8A", width=2), marker=dict(size=6),
                                name="Put IV", connectgaps=True))
                        if _has_call:
                            skew_fig.add_trace(go.Scatter(
                                x=_sk_strk, y=_call_iv, mode="lines+markers",
                                line=dict(color="#42A5F5", width=2), marker=dict(size=6),
                                name="Call IV", connectgaps=True))
                        if _spot:
                            skew_fig.add_vline(x=_spot, line_dash="dash", line_color="#FFD54F",
                                               annotation_text=f"Spot ${_spot:.2f}",
                                               annotation_position="top",
                                               annotation_font_color="#FFD54F")
                        skew_fig.update_layout(
                            template="plotly_dark", height=300,
                            margin=dict(l=10, r=10, t=40, b=10),
                            title="IV Skew by Strike (put vs call)",
                            xaxis_title="Strike", yaxis_title="Implied Vol %",
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                        _plotly_chart(skew_fig, width="stretch")

                        # Plain-English skew read: compare downside-put IV vs upside-call IV
                        try:
                            _put_pairs = [(r["strike"], r["put_iv"]) for r in chain_summary
                                          if r.get("put_iv") and _spot and r["strike"] < _spot]
                            _call_pairs = [(r["strike"], r["call_iv"]) for r in chain_summary
                                           if r.get("call_iv") and _spot and r["strike"] > _spot]
                            if _put_pairs and _call_pairs:
                                _otm_put_iv = sum(v for _, v in _put_pairs) / len(_put_pairs) * 100
                                _otm_call_iv = sum(v for _, v in _call_pairs) / len(_call_pairs) * 100
                                _skew_gap = _otm_put_iv - _otm_call_iv
                                if _skew_gap > 3:
                                    st.caption(f"📉 **Put skew** — downside puts average {_otm_put_iv:.0f}% IV vs {_otm_call_iv:.0f}% for upside calls "
                                               f"(+{_skew_gap:.0f}pp). Market is paying up for crash protection — the normal equity fear pattern.")
                                elif _skew_gap < -3:
                                    st.caption(f"📈 **Call skew** — upside calls average {_otm_call_iv:.0f}% IV vs {_otm_put_iv:.0f}% for puts "
                                               f"({_skew_gap:.0f}pp). Demand skewed to upside — often a squeeze/momentum or takeover setup.")
                                else:
                                    st.caption(f"➖ **Flat skew** — put IV {_otm_put_iv:.0f}% ≈ call IV {_otm_call_iv:.0f}%. No strong directional fear priced in.")
                        except Exception:
                            pass

                    # Readable chain table (IVs as %, friendly column names).
                    # Moneyness is OPPOSITE for calls vs puts at the same strike, so show
                    # each side its own column: a call is ITM when strike < spot; a put is
                    # ITM when strike > spot. (`itm` in the row is the call's view only.)
                    _rows = []
                    for r in chain_summary:
                        _strike = r.get("strike")
                        if _spot and _strike is not None:
                            _call_m = "ITM" if _strike < _spot else "OTM"
                            _put_m = "ITM" if _strike > _spot else "OTM"
                        else:
                            # fall back to the stored call-view flag if we have no spot
                            _call_m = "ITM" if r.get("itm") else "OTM"
                            _put_m = "OTM" if r.get("itm") else "ITM"
                        _rows.append({
                            "Strike": _strike,
                            "Call IV": f"{r['call_iv']*100:.1f}%" if r.get("call_iv") is not None else "—",
                            "Call": _call_m,
                            "Put": _put_m,
                            "Put IV": f"{r['put_iv']*100:.1f}%" if r.get("put_iv") is not None else "—",
                            "Call OI": f"{r.get('call_oi', 0):,}",
                            "Put OI": f"{r.get('put_oi', 0):,}",
                            "Call Vol": f"{r.get('call_vol', 0):,}",
                            "Put Vol": f"{r.get('put_vol', 0):,}",
                        })
                    st.dataframe(pd.DataFrame(_rows), width="stretch", hide_index=True)
                    if _spot:
                        st.caption(f"Moneyness is relative to spot ${_spot:.2f} — a **call** is ITM when its strike is *below* spot; "
                                   f"a **put** is ITM when its strike is *above* spot. At the same strike they're always opposite.")
                else:
                    st.info("Options chain data unavailable.")
        else:
            err = getattr(opt, "error", None) if opt else None
            st.info(f"Options data unavailable.{f' ({err})' if err else ''}")

        st.divider()
        inst_risk = data.get("inst_risk")
        st.markdown("##### Institutional Risk Signals")
        if inst_risk:
            ir = inst_risk
            gex = getattr(ir, "gex", None)
            sm_ir = getattr(ir, "smart_money", None)
            credit = getattr(ir, "credit", None)

            # Position summary banner — split the run-on narrative into readable bullets
            pos_summary = getattr(ir, "position_summary", None)
            if pos_summary:
                import re as _re
                _sentences = [s.strip() for s in _re.split(r'(?<=[.!?])\s+', str(pos_summary)) if s.strip()]
                _bullets = "".join(
                    f"<div style='margin:0.15rem 0;color:#b0bec5;font-size:0.83rem;line-height:1.4'>• {_md_to_html(s)}</div>"
                    for s in _sentences)
                st.markdown(
                    f"<div style='padding:0.6rem 1rem;background:rgba(66,165,245,0.08);"
                    f"border-left:3px solid #42A5F5;border-radius:0 8px 8px 0'>{_bullets}</div>",
                    unsafe_allow_html=True,
                )

            # Two columns: GEX | Smart Money
            ir_gex_col, ir_sm_col = st.columns(2)

            with ir_gex_col:
                st.markdown("**GEX (Dealer Gamma)**")
                if gex:
                    above = gex.above_flip
                    regime_label = "STABLE" if above else "VOLATILE" if above is not None else "N/A"
                    regime_color = "#00C853" if above else "#FF1744" if above is not None else "#888"
                    regime_desc = "Price above gamma flip — dealers hedge by buying dips (stabilizing)." if above else "Price below gamma flip — dealers amplify moves (vol-amplifying)." if above is not None else ""
                    st.markdown(
                        f"<div style='padding:0.5rem 0.8rem;background:{regime_color}18;"
                        f"border:1px solid {regime_color}44;border-radius:8px;margin-bottom:0.5rem'>"
                        f"<span style='color:{regime_color};font-weight:700'>{regime_label}</span>"
                        f"  <span style='color:#b2b8be;font-size:0.78rem'>{regime_desc}</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    gex_m1, gex_m2, gex_m3 = st.columns(3)
                    gex_m1.metric("Total GEX ($M)", f"${gex.total_gex/1e6:.1f}M" if gex.total_gex else "N/A")
                    gex_m2.metric("Gamma Flip", f"${gex.gamma_flip:.2f}" if gex.gamma_flip else "N/A")
                    curr_px = company_info.get("price")
                    dist_to_flip = None
                    if curr_px and gex.gamma_flip:
                        dist_to_flip = (gex.gamma_flip - curr_px) / curr_px * 100
                    gex_m3.metric("Distance to Flip", f"{dist_to_flip:+.1f}%" if dist_to_flip is not None else "N/A")

                    top_walls = getattr(gex, "top_walls", []) or []
                    top_traps = getattr(gex, "top_trapdoors", []) or []
                    if top_walls or top_traps:
                        wall_names, wall_vals, wall_colors = [], [], []
                        for wl in top_walls[:4]:
                            wall_names.append(f"Wall ${getattr(wl, 'strike', '?')}")
                            wall_vals.append(getattr(wl, "gex_notional", 0) / 1e6)
                            wall_colors.append("#00C853")
                        for tr in top_traps[:4]:
                            wall_names.append(f"Trap ${getattr(tr, 'strike', '?')}")
                            wall_vals.append(getattr(tr, "gex_notional", 0) / 1e6)
                            wall_colors.append("#FF1744")
                        if wall_vals:
                            gex_bar = go.Figure()
                            gex_bar.add_trace(go.Bar(x=wall_names, y=wall_vals, marker_color=wall_colors,
                                                     text=[f"${v:.1f}M" for v in wall_vals], textposition="auto"))
                            gex_bar.update_layout(template="plotly_dark", height=220,
                                                  margin=dict(l=5, r=5, t=30, b=5),
                                                  title="GEX Walls & Trapdoors ($M)",
                                                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                                  showlegend=False)
                            _plotly_chart(gex_bar, width="stretch")

            with ir_sm_col:
                st.markdown("**Smart Money (13F)**")
                if sm_ir:
                    sm_m1, sm_m2, sm_m3 = st.columns(3)
                    conc_top5 = getattr(sm_ir, "concentration_top5", None)
                    sm_m1.metric("Top-5 Conc.", f"{conc_top5:.1%}" if conc_top5 is not None else "N/A")
                    net_bp = getattr(sm_ir, "net_buying_pressure", None)
                    sm_m2.metric("Net Buying QoQ", f"{net_bp:+.1%}" if net_bp is not None else "N/A")
                    hc = getattr(sm_ir, "high_conviction_count", None)
                    sm_m3.metric("High Conv. Holders", str(hc) if hc is not None else "N/A")
                    rec_tr = getattr(sm_ir, "rec_trend", "N/A")
                    tr_color = "#00C853" if rec_tr == "Improving" else "#FF1744" if rec_tr == "Deteriorating" else "#FFD54F"
                    st.markdown(
                        f"<div style='padding:0.4rem 0.7rem;background:{tr_color}18;"
                        f"border:1px solid {tr_color}44;border-radius:6px;margin:0.3rem 0'>"
                        f"<span style='color:{tr_color};font-weight:700'>Analyst Trend: {rec_tr}</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    holders_list = getattr(sm_ir, "holders", []) or []
                    if holders_list:
                        st.markdown("**Top Institutional Holders**")
                        for h in holders_list[:8]:
                            h_name = getattr(h, "name", "Unknown")
                            h_pct = getattr(h, "pct_held", 0) or 0
                            h_chg = getattr(h, "pct_change", None)
                            chg_str = f"  {h_chg:+.1%} QoQ" if h_chg is not None else ""
                            chg_color = "#00C853" if (h_chg or 0) > 0 else "#FF1744" if (h_chg or 0) < 0 else "#888"
                            st.markdown(
                                f"<div style='display:flex;justify-content:space-between;padding:0.2rem 0.5rem;"
                                f"border-bottom:1px solid rgba(255,255,255,0.04);font-size:0.82rem'>"
                                f"<span style='color:#ccc'>{h_name}</span>"
                                f"<span style='color:#b2b8be'>{h_pct:.2%}"
                                f"<span style='color:{chg_color}'>{chg_str}</span></span>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )

            # Credit proxy (full width)
            if credit:
                st.markdown("**Credit Risk Proxy**")
                cds_bps = getattr(credit, "cds_proxy_bps", None)
                cred_rating = getattr(credit, "credit_rating_proxy", "N/A")
                int_cov = getattr(credit, "interest_coverage", None)
                d_ebitda = getattr(credit, "debt_to_ebitda", None)
                cs01 = getattr(credit, "cs01_proxy", None)
                dv01 = getattr(credit, "dv01_proxy", None)
                cr_cols = st.columns(5)
                cr_cols[0].metric("CDS Proxy", f"{cds_bps:.0f}bps" if cds_bps is not None else "N/A",
                                  help="Synthetic credit default swap spread in basis points. Higher = market perceives more default risk.")
                cr_cols[1].metric("Credit Rating Proxy", cred_rating)
                cr_cols[2].metric("Interest Coverage", f"{int_cov:.1f}x" if int_cov is not None else "N/A")
                cr_cols[3].metric("Debt/EBITDA", f"{d_ebitda:.1f}x" if d_ebitda is not None else "N/A")
                cr_cols[4].metric("CS01 / DV01",
                                  f"${cs01/1e3:.0f}K / ${dv01/1e3:.0f}K" if cs01 and dv01 else "N/A")
        else:
            st.info("Institutional risk data unavailable.")

        forensic = data.get("forensic")
        if forensic and not getattr(forensic, "error", None):
            st.divider()
            st.markdown("##### Forensic NLP (EDGAR)")
            fr_verdict = getattr(forensic, "verdict", None)
            if fr_verdict:
                _fv_str = getattr(fr_verdict, "verdict", "N/A")
                _fv_score = getattr(fr_verdict, "score", None)
                _fv_color = {"Clean": "#1a7a4a", "Watch": "#b8860b", "Red Flag": "#c0704a", "Critical": "#c0392b"}.get(_fv_str, "#888")
                f1, f2 = st.columns(2)
                f1.metric("Forensic Verdict", _fv_str)
                f2.metric("Concern Score", f"{_fv_score:.0f}/100" if _fv_score is not None else "N/A")
                _fv_summary = getattr(fr_verdict, "summary", None)
                if _fv_summary:
                    st.caption(_fv_summary)
                _fv_flags = getattr(fr_verdict, "flags", []) or []
                for _ff in _fv_flags[:3]:
                    st.caption(f"⚠️ {_ff}")

            with st.expander("🧬 Forensic NLP — EDGAR MD&A Analysis", expanded=False):
                # Verdict banner
                if fr_verdict:
                    _fv_str = getattr(fr_verdict, "verdict", "N/A")
                    _fv_score = getattr(fr_verdict, "score", None)
                    _fv_color = {"Clean": "#1a7a4a", "Watch": "#b8860b", "Red Flag": "#c0704a", "Critical": "#c0392b"}.get(_fv_str, "#888")
                    st.markdown(
                        f"<div style='padding:0.8rem 1.2rem;background:{_fv_color}22;border:2px solid {_fv_color};"
                        f"border-radius:10px;margin-bottom:0.8rem'>"
                        f"<span style='color:{_fv_color};font-size:1.3rem;font-weight:800'>{_fv_str}</span>"
                        f"{'  ·  Score: ' + str(_fv_score) + '/100' if _fv_score is not None else ''}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                # Filing metadata
                fr_filing = getattr(forensic, "filing", None)
                if fr_filing:
                    fm1, fm2, fm3, fm4 = st.columns(4)
                    fm1.metric("Form Type", getattr(fr_filing, "form_type", "N/A"))
                    fm2.metric("Period", getattr(fr_filing, "period", "N/A"))
                    fm3.metric("Filed Date", getattr(fr_filing, "filed_date", "N/A"))
                    fm4.metric("Word Count", f"{getattr(fr_filing, 'word_count', 0):,}")

                # LM Linguistic Scores chart
                lm = getattr(fr_verdict, "lm_scores", None) if fr_verdict else None
                if lm:
                    st.markdown("**Loughran-McDonald Linguistic Scores**")
                    lm_metrics = [
                        ("Uncertainty", getattr(lm, "uncertainty_ratio", 0) * 100, 2.8),
                        ("Litigious", getattr(lm, "litigious_ratio", 0) * 100, 1.2),
                        ("Negative", getattr(lm, "negative_ratio", 0) * 100, 1.8),
                        ("Positive", getattr(lm, "positive_ratio", 0) * 100, 1.5),
                        ("Hedging", getattr(lm, "hedging_ratio", 0) * 100, 2.5),
                    ]
                    lm_fig = go.Figure()
                    lm_fig.add_trace(go.Bar(
                        x=[m[0] for m in lm_metrics],
                        y=[m[1] for m in lm_metrics],
                        name="Filing",
                        marker_color=["#FF8A65" if m[1] > m[2] else "#42A5F5" for m in lm_metrics],
                        text=[f"{m[1]:.2f}%" for m in lm_metrics],
                        textposition="auto",
                    ))
                    lm_fig.add_trace(go.Scatter(
                        x=[m[0] for m in lm_metrics],
                        y=[m[2] for m in lm_metrics],
                        mode="markers",
                        marker=dict(color="#FFD54F", size=10, symbol="diamond"),
                        name="Benchmark",
                    ))
                    lm_fig.update_layout(
                        template="plotly_dark", height=260,
                        margin=dict(l=10, r=10, t=30, b=10),
                        title="LM Scores vs Benchmarks",
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    )
                    _plotly_chart(lm_fig, width="stretch")

                # Flags list
                if fr_verdict:
                    _all_flags = getattr(fr_verdict, "flags", []) or []
                    if _all_flags:
                        st.markdown("**Detected Flags**")
                        for _fl in _all_flags:
                            st.markdown(f"<div style='padding:0.3rem 0.6rem;background:rgba(255,23,68,0.08);"
                                        f"border-left:3px solid #FF5722;border-radius:0 6px 6px 0;"
                                        f"margin-bottom:0.2rem;color:#ffab91;font-size:0.83rem'>⚠️ {_fl}</div>",
                                        unsafe_allow_html=True)
                    _fv_sum = getattr(fr_verdict, "summary", None)
                    if _fv_sum:
                        st.markdown("**Summary**")
                        st.markdown(f"<div style='padding:0.6rem 1rem;background:rgba(255,255,255,0.04);"
                                    f"border-radius:8px;color:#ccc;font-size:0.88rem;line-height:1.6'>{_fv_sum}</div>",
                                    unsafe_allow_html=True)

                ai_analysis = getattr(forensic, "ai_analysis", None)
                if ai_analysis:
                    with st.expander("AI Narrative Analysis", expanded=False):
                        st.markdown(ai_analysis)

        alt_data = data.get("alt_data")
        if alt_data:
            st.divider()
            st.markdown("##### Alternative Data")
            a1, a2 = st.columns(2)
            a1.metric("Overall Signal", getattr(alt_data, "overall_signal", "N/A"))
            sig_count = getattr(alt_data, "signal_count", None)
            a2.metric("Bullish Layers", str(sig_count) if sig_count is not None else "N/A")
            # Show sentiment sub-signal if available
            _alt_sent = getattr(alt_data, "sentiment", None)
            if _alt_sent:
                st.caption(f"News sentiment: {getattr(_alt_sent, 'direction', 'N/A')}  "
                           f"(score {getattr(_alt_sent, 'composite_score', 0):+.2f})")

            with st.expander("🔭 Alternative Data — 5 Layers", expanded=False):
                # Overall signal banner
                _ad_overall = getattr(alt_data, "overall_signal", "N/A")
                _ad_oc = "#00C853" if "Bull" in _ad_overall else "#FF1744" if "Bear" in _ad_overall else "#FFD54F"
                st.markdown(
                    f"<div style='padding:0.6rem 1rem;background:{_ad_oc}18;border:1px solid {_ad_oc}55;"
                    f"border-radius:8px;margin-bottom:0.7rem'>"
                    f"<span style='color:{_ad_oc};font-weight:700;font-size:1rem'>{_ad_overall}</span>"
                    f"  ·  Bullish layers: {sig_count if sig_count is not None else 'N/A'} / 5"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                # Layer 1: News Sentiment
                st.markdown("**Layer 1 — News Sentiment**")
                sent_l1 = getattr(alt_data, "sentiment", None)
                if sent_l1:
                    _l1c = st.columns(4)
                    _l1c[0].metric("Direction", getattr(sent_l1, "direction", "N/A"))
                    _l1c[1].metric("Composite Score", f"{getattr(sent_l1, 'composite_score', 0):+.3f}")
                    _l1c[2].metric("Articles", str(getattr(sent_l1, "article_count", "N/A")))
                    _l1c[3].metric("Bull / Bear", f"{getattr(sent_l1, 'bullish_count', 0)} / {getattr(sent_l1, 'bearish_count', 0)}")
                    _headlines = getattr(sent_l1, "top_headlines", []) or []
                    if _headlines:
                        with st.expander("Top Headlines", expanded=False):
                            for h in _headlines:
                                _ht = h.get("title", str(h)) if isinstance(h, dict) else str(h)
                                _hs = h.get("score", 0) if isinstance(h, dict) else 0
                                _hc = "#00C853" if _hs > 0.1 else "#FF1744" if _hs < -0.1 else "#888"
                                st.markdown(
                                    f"<div style='padding:0.3rem 0.6rem;border-left:3px solid {_hc};"
                                    f"border-radius:0 6px 6px 0;margin-bottom:0.2rem;color:#b0bec5;font-size:0.82rem'>"
                                    f"{_ht}</div>",
                                    unsafe_allow_html=True,
                                )
                else:
                    st.info("Sentiment data unavailable.")

                # Layer 2: Insider Flow
                st.markdown("**Layer 2 — Insider Flow**")
                ins_l2 = getattr(alt_data, "insider_flow", None)
                if ins_l2:
                    _l2c = st.columns(4)
                    _l2c[0].metric("Signal", getattr(ins_l2, "signal", "N/A"))
                    _l2c[1].metric("Buy Count", str(getattr(ins_l2, "buy_count", 0)))
                    _l2c[2].metric("Sell Count", str(getattr(ins_l2, "sell_count", 0)))
                    _nv = getattr(ins_l2, "net_value_bought", None)
                    _l2c[3].metric("Net Value Bought", format_large_number(_nv) if _nv is not None else "N/A")
                    _recent_t = getattr(ins_l2, "recent_trades", []) or []
                    if _recent_t:
                        with st.expander("Recent Insider Trades", expanded=False):
                            for t2 in _recent_t[:10]:
                                t2_name = getattr(t2, "name", "?")
                                t2_title = getattr(t2, "title", "") or ""
                                t2_type = getattr(t2, "transaction", "?") or "?"
                                t2_shares = getattr(t2, "shares", 0) or 0
                                t2_val = getattr(t2, "value", None)
                                # yfinance often omits transaction value → NaN; guard it
                                _val_ok = t2_val is not None and not (isinstance(t2_val, float) and np.isnan(t2_val)) and t2_val > 0
                                t2_date = getattr(t2, "date", "") or ""
                                t2_color = "#00C853" if "buy" in str(t2_type).lower() else "#FF1744" if any(w in str(t2_type).lower() for w in ("sell", "sale")) else "#888"
                                _meta = "  ·  ".join(x for x in (t2_title, t2_date) if x)
                                st.markdown(
                                    f"<div style='display:flex;justify-content:space-between;align-items:center;padding:0.3rem 0.5rem;"
                                    f"border-bottom:1px solid rgba(255,255,255,0.04);font-size:0.82rem'>"
                                    f"<span><span style='color:#ccc'>{t2_name}</span>"
                                    f"{f'<span style=\"color:#6a7a89;font-size:0.72rem\"> · {_meta}</span>' if _meta else ''}</span>"
                                    f"<span style='color:{t2_color};font-weight:600'>{t2_type}  {t2_shares:,} sh"
                                    f"{'  ' + format_large_number(t2_val) if _val_ok else ''}</span>"
                                    f"</div>",
                                    unsafe_allow_html=True,
                                )
                else:
                    st.info("Insider flow data unavailable.")

                # Layer 3: 13F Cluster
                st.markdown("**Layer 3 — 13F Cluster Buying**")
                clust_l3 = getattr(alt_data, "cluster_buying", None)
                if clust_l3:
                    st.markdown(
                        f"<div style='padding:0.5rem 0.8rem;background:rgba(102,126,234,0.08);"
                        f"border-left:3px solid #667eea;border-radius:0 8px 8px 0;margin-bottom:0.4rem'>"
                        f"<span style='color:#9fa8da;font-weight:700'>{getattr(clust_l3, 'consensus_signal', 'N/A')}</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    _new_ents = getattr(clust_l3, "new_entrants", []) or []
                    _exits = getattr(clust_l3, "exits", []) or []
                    if _new_ents:
                        with st.expander(f"New Entrants / Accumulators ({len(_new_ents)})", expanded=False):
                            for nh in _new_ents:
                                st.markdown(f"  + **{getattr(nh, 'name', '?')}**  {getattr(nh, 'pct_held', 0):.2%} held  ({getattr(nh, 'pct_change', 0):+.2%} QoQ)")
                    if _exits:
                        with st.expander(f"Exits / Reducers ({len(_exits)})", expanded=False):
                            for eh in _exits:
                                st.markdown(f"  - **{getattr(eh, 'name', '?')}**  {getattr(eh, 'pct_held', 0):.2%} held  ({getattr(eh, 'pct_change', 0):+.2%} QoQ)")
                else:
                    st.info("13F cluster data unavailable.")

                # Layer 4: Vanna/Charm
                st.markdown("**Layer 4 — Vanna/Charm (Options Flow)**")
                vc_l4 = getattr(alt_data, "vanna_charm", None)
                if vc_l4:
                    _l4c = st.columns(4)
                    _l4c[0].metric("Net Vanna ($M)", f"${getattr(vc_l4, 'net_vanna', 0)/1e6:.1f}M")
                    _l4c[1].metric("Net Charm ($M)", f"${getattr(vc_l4, 'net_charm', 0)/1e6:.1f}M")
                    _l4c[2].metric("Vanna Signal", getattr(vc_l4, "vanna_signal", "N/A"))
                    _l4c[3].metric("Charm Signal", getattr(vc_l4, "charm_signal", "N/A"))
                    with st.expander("What are Vanna & Charm?", expanded=False):
                        st.markdown(
                            "**Vanna** = rate of change of delta with respect to implied vol. "
                            "When IV drops (vol crush), dealers with positive net vanna must BUY shares to stay delta-neutral — supporting price.\n\n"
                            "**Charm** = rate of change of delta with respect to time (theta decay). "
                            "As options approach expiry, dealer hedges unwind — the direction depends on whether they are long or short calls/puts."
                        )
                else:
                    st.info("Vanna/Charm data unavailable.")

                # Layer 5: Congressional
                st.markdown("**Layer 5 — Congressional Trades**")
                cong_l5 = getattr(alt_data, "congressional", None)
                if cong_l5:
                    _l5c = st.columns(2)
                    _l5c[0].metric("Congressional Bias", getattr(cong_l5, "net_congressional_bias", "N/A"))
                    _l5c[1].metric("Alpha Signal", getattr(cong_l5, "alpha_signal", "N/A"))
                    _cong_trades = getattr(cong_l5, "trades", []) or []
                    if _cong_trades:
                        with st.expander(f"Congressional Trade Records ({len(_cong_trades)})", expanded=False):
                            cong_rows = []
                            for ct in _cong_trades:
                                cong_rows.append({
                                    "Member": getattr(ct, "member", "?"),
                                    "Party": getattr(ct, "party", "?"),
                                    "Chamber": getattr(ct, "chamber", "?"),
                                    "Date": getattr(ct, "trade_date", "?"),
                                    "Type": getattr(ct, "transaction", "?"),
                                    "Amount": getattr(ct, "amount_range", "?"),
                                })
                            if cong_rows:
                                st.dataframe(pd.DataFrame(cong_rows), width="stretch", hide_index=True)
                else:
                    st.info("Congressional trades data unavailable.")

        # Analysts & Investors expander
        _analyst_targets = data.get("analyst_targets", {})
        _rec_summary = data.get("recommendations_summary")
        _upgrades = data.get("upgrades_downgrades")
        _inst_holders = data.get("institutional_holders")
        _mf_holders = data.get("mutualfund_holders")
        _current_price_ai = company_info.get("price")

        with st.expander("📋 Analysts & Investors", expanded=False):
            # Price target chart + metrics
            if _analyst_targets and _current_price_ai:
                _fig_pt2 = create_price_target_chart(_current_price_ai, _analyst_targets)
                if _fig_pt2:
                    _plotly_chart(_fig_pt2, width="stretch")
                ai_m = st.columns(5)
                ai_m[0].metric("Current Price", f"${_current_price_ai:.2f}")
                ai_m[1].metric("Analyst Mean", f"${_analyst_targets.get('mean', 0):.2f}" if _analyst_targets.get('mean') else "N/A")
                ai_m[2].metric("Analyst Median", f"${_analyst_targets.get('median', 0):.2f}" if _analyst_targets.get('median') else "N/A")
                ai_m[3].metric("Analyst Low", f"${_analyst_targets.get('low', 0):.2f}" if _analyst_targets.get('low') else "N/A")
                ai_m[4].metric("Analyst High", f"${_analyst_targets.get('high', 0):.2f}" if _analyst_targets.get('high') else "N/A")

            # Recommendation distribution chart + colored boxes
            if _rec_summary is not None and len(_rec_summary) > 0:
                st.markdown("**Analyst Recommendation Distribution**")
                _rec_fig = create_recommendations_chart(_rec_summary)
                if _rec_fig:
                    _plotly_chart(_rec_fig, width="stretch")
                # Latest period summary boxes
                try:
                    _latest_rec = _rec_summary.iloc[0] if hasattr(_rec_summary, "iloc") else None
                    if _latest_rec is not None:
                        rec_categories = [
                            ("Strong Buy", "strongBuy", "#00C853"),
                            ("Buy", "buy", "#69F0AE"),
                            ("Hold", "hold", "#FFD54F"),
                            ("Sell", "sell", "#FF8A65"),
                            ("Strong Sell", "strongSell", "#FF1744"),
                        ]
                        rec_box_cols = st.columns(5)
                        for rbi, (rlbl, rkey, rclr) in enumerate(rec_categories):
                            rval = _latest_rec.get(rkey, 0) if hasattr(_latest_rec, "get") else getattr(_latest_rec, rkey, 0)
                            rec_box_cols[rbi].markdown(
                                f"<div style='text-align:center;padding:0.6rem;background:{rclr}18;"
                                f"border:1px solid {rclr}55;border-radius:8px'>"
                                f"<div style='color:{rclr};font-size:1.4rem;font-weight:800'>{rval or 0}</div>"
                                f"<div style='color:#b2b8be;font-size:0.7rem'>{rlbl}</div>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )
                except Exception:
                    pass

            # Recent analyst actions
            if _upgrades is not None and len(_upgrades) > 0:
                st.markdown("**Recent Analyst Actions**")
                try:
                    ud_display = _upgrades.reset_index(drop=False) if hasattr(_upgrades, "reset_index") else _upgrades
                    st.dataframe(ud_display.head(15), width="stretch", hide_index=True)
                except Exception:
                    st.dataframe(_upgrades.head(15) if hasattr(_upgrades, "head") else _upgrades, width="stretch", hide_index=True)

            # Institutional holders table
            if _inst_holders is not None and len(_inst_holders) > 0:
                st.markdown("**Top Institutional Holders**")
                try:
                    st.dataframe(_inst_holders.head(15), width="stretch", hide_index=True)
                except Exception:
                    st.dataframe(_inst_holders, width="stretch", hide_index=True)

            # Mutual fund holders table
            if _mf_holders is not None and len(_mf_holders) > 0:
                st.markdown("**Top Mutual Fund Holders**")
                try:
                    st.dataframe(_mf_holders.head(15), width="stretch", hide_index=True)
                except Exception:
                    st.dataframe(_mf_holders, width="stretch", hide_index=True)

        cal = data.get("event_calendar", {})
        if cal:
            st.divider()
            st.markdown("##### Event Calendar")
            earnings_date = cal.get("earnings_date") or cal.get("earnings") or cal.get("Earnings Date")
            if earnings_date:
                st.markdown(f"📅 **Next Earnings**: {earnings_date}")
            ex_div = cal.get("ex_dividend_date") or cal.get("Ex-Dividend Date")
            if ex_div:
                st.markdown(f"💰 **Ex-Dividend Date**: {ex_div}")

    # ── TAB 6: INTELLIGENCE — cross-signal synthesis moat ──
    with tab_intel:
        _render_intelligence_tab(ticker)

    with tab_advanced:
        _render_advanced_signals_tab(ticker)


@st.cache_resource(ttl=300, show_spinner=False)
def _portfolio_regime_snapshot():
    """Cheap portfolio scan: regime triggers (live prices, one batch) + bucket
    map. Cached 5 min so landing loads instantly on reruns. No deep analysis."""
    import regime_module as _rm
    rc = _rm.regime_check()
    rules = _rm.get_rules()
    try:
        triggers = (_rm.load_regime() or {}).get("triggers") or {}
    except Exception:
        triggers = {}
    return {"check": rc, "rules": rules, "triggers": triggers}


def _cached_verdict(ticker: str):
    """Last stored thesis verdict for a ticker — pure local SQLite read, no
    network. Returns (verdict, net_score, as_of) or (None, None, None)."""
    try:
        import thesis_ledger as _tl
        rows = _tl.history(ticker, limit=1)
        if rows:
            r = rows[0]
            al = (r.get("payload") or {}).get("alignment") or {}
            return al.get("verdict"), al.get("net_score"), r.get("as_of_date")
    except Exception:
        pass
    return None, None, None


@st.cache_resource(ttl=86400, show_spinner=False)
def _ticker_sector(ticker: str):
    """Best-effort sector label for a ticker (yfinance), cached 24h. Used to
    aim the new-name screener at the sectors the book is actually exposed to."""
    try:
        import yfinance as _yf
        info = _yf.Ticker(ticker).info or {}
        return info.get("sector")
    except Exception:
        return None


@st.cache_resource(ttl=300, show_spinner=False)
def _entry_candidates_addbook(book_key):
    """CHEAP add-to-book scan (shared logic in entry_scan.scan_add_to_book so the
    cockpit and the MCP tool stay in lockstep). Cached 5 min. book_key is a comma
    string so the cache key is hashable. Returns candidate dicts with display tags."""
    import entry_scan as _es
    book = [t for t in book_key.split(",") if t]
    res = _es.scan_add_to_book(book=book, check_earnings=True)
    _tagmap = {"IN_ZONE": ("IN ZONE", "#00C853"),
               "AT_EDGE": ("AT EDGE", "#69F0AE"),
               "APPROACHING": ("APPROACHING", "#FFD54F")}
    out = []
    for c in res.get("candidates", []):
        tag, tagc = _tagmap.get(c.get("tier"), (c.get("tier", ""), "#888"))
        out.append({**c, "gate": c.get("earnings_gate"), "tag": tag, "tagc": tagc})
    return out


@st.cache_resource(ttl=300, show_spinner=False)
def _premarket_brief_cached(book_key, with_sentiment):
    """Pre-market brief (shared logic in premarket_brief.run). Cached 5 min;
    book passed as comma-string for a hashable cache key. with_sentiment gates
    the LLM leg so a fast refresh can skip credits."""
    import premarket_brief as _pb
    book = [t for t in book_key.split(",") if t]
    return _pb.run(book=book, with_sentiment=with_sentiment)


def _cluster_edges(book):
    """Every link between two HELD names in the supply graph, one row per pair.
    Returns [{a, b, kinds, detail}]: kinds ⊆ {'Supply chain', 'Competitor'} (a
    pair can be both, e.g. supplier AND rival), detail says who supplies whom
    and/or the arena they compete in."""
    import supply_graph as _sg
    bookset, pairs = set(book), {}
    for tk in book:
        n = _sg.neighbors(tk)
        if not n.get("in_graph"):
            continue
        for grp, kind in (("suppliers", "Supply chain"), ("customers", "Supply chain"),
                          ("competitors", "Competitor")):
            for x in n.get(grp) or []:
                nb = x["ticker"]
                if nb not in bookset or nb == tk:
                    continue
                if grp == "suppliers":
                    detail = f"{nb} supplies {tk}: {x.get('what', '')}"
                elif grp == "customers":
                    detail = f"{tk} supplies {nb}: {x.get('what', '')}"
                else:
                    detail = f"compete in {x.get('arena', '')}"
                e = pairs.setdefault(tuple(sorted((tk, nb))), {"a": tk, "b": nb, "kinds": [], "details": []})
                if kind not in e["kinds"]:
                    e["kinds"].append(kind)
                if detail not in e["details"]:
                    e["details"].append(detail)
    return [{"a": e["a"], "b": e["b"], "kinds": e["kinds"], "detail": " · ".join(e["details"])}
            for e in pairs.values()]


@st.fragment
def _render_concentration_clusters(book):
    """Interactive cluster panel: exposure ranking, filterable pair list, and a
    shock simulator over supply_graph.read_through(). Runs as a fragment so
    filter changes rerun only this panel, not the whole cockpit."""
    import pandas as _pd
    try:
        import supply_graph as _sg
        edges = _cluster_edges(book)
    except Exception as exc:
        st.caption(f"Cluster map unavailable: {exc}")
        return
    if not edges:
        st.caption("No two holdings are directly linked in the supply-chain graph "
                   "(coverage is curated — absence isn't proof of independence).")
        return

    st.caption("Holdings linked in the supply-chain graph — a shock to one reads through "
               "to the other. Curated graph: a missing link means 'not modelled', not 'independent'.")

    # 1) exposure ranking — which holdings are hubs of correlated risk
    deg = {}
    for e in edges:
        for x, y in ((e["a"], e["b"]), (e["b"], e["a"])):
            deg.setdefault(x, set()).add(y)
    hub = _pd.DataFrame(
        [{"Holding": t, "Linked holdings": len(v), "Share of book": len(v) / max(len(book) - 1, 1),
          "Linked to": ", ".join(sorted(v))} for t, v in deg.items()]
    ).sort_values("Linked holdings", ascending=False)
    st.markdown("**Exposure map** — a shock to the top names touches the most of your book")
    st.dataframe(hub, hide_index=True, width="stretch",
                 column_config={"Share of book": st.column_config.ProgressColumn(
                     format="percent", min_value=0.0, max_value=1.0)})

    # 2) filterable pair list
    fc1, fc2 = st.columns([1, 1])
    kinds = fc1.multiselect("Relationship", ["Supply chain", "Competitor"],
                            default=["Supply chain", "Competitor"], key="_cl_kinds")
    def _sync_subject():
        # keep the shock simulator on the holding the user just focused
        if st.session_state.get("_cl_focus") in deg:
            st.session_state["_cl_subject"] = st.session_state["_cl_focus"]
    focus = fc2.selectbox("Focus on holding", ["All holdings"] + sorted(deg), key="_cl_focus",
                          on_change=_sync_subject)
    rows = [e for e in edges if set(e["kinds"]) & set(kinds)
            and (focus == "All holdings" or focus in (e["a"], e["b"]))]
    st.markdown(f"**Linked pairs** ({len(rows)} of {len(edges)})")
    if rows:
        st.dataframe(_pd.DataFrame([{"Pair": f"{e['a']} ↔ {e['b']}", "Relationship": " + ".join(e["kinds"]),
                                     "How they're linked": e["detail"]} for e in rows]),
                     hide_index=True, width="stretch")
    else:
        st.caption("No pairs match the current filters.")

    # 3) shock simulator — run the read-through engine on demand
    st.markdown("**What-if shock** — if one holding moves, which of your other holdings move with it?")
    sc1, sc2, sc3 = st.columns([1, 1, 1])
    names = sorted(deg)
    subject = sc1.selectbox("Holding", names, key="_cl_subject")
    direction = sc2.radio("Shock", ["negative", "positive"], horizontal=True, key="_cl_dir",
                          format_func=lambda d: "▼ Bad news" if d == "negative" else "▲ Good news")
    driver = sc3.selectbox("Driven by", ["demand", "supply", "pricing", "idiosyncratic"], key="_cl_drv",
                           help="Why it moved changes the read-through: a demand miss hits suppliers, "
                                "a supply constraint helps rivals, an idiosyncratic move stays put.")
    rt = _sg.read_through(subject, direction=direction, driver=driver,
                          portfolio=list(book), use_ai=False)
    hits = [h for h in rt.get("portfolio_hits", []) if h.get("ticker") != subject]
    if hits:
        _arrow = {"positive": "▲ helped", "negative": "▼ hurt", "neutral": "— little effect"}
        st.dataframe(_pd.DataFrame([{
            "Your holding": h["ticker"],
            "Effect": _arrow.get(h.get("read_through"), h.get("read_through", "")),
            "Link": h.get("what") or h.get("arena") or "",
            "Why": h.get("rationale", ""),
        } for h in hits]), hide_index=True, width="stretch")
    else:
        st.caption(f"No other holding reads through from a {direction} {driver} shock to {subject}.")

    if st.button(f"🔍 Load {subject} into the sidebar for full analysis", key="_cl_analyze"):
        st.session_state["_ticker_prefill"] = subject
        st.rerun(scope="app")


_SJ_CALLS = ["add", "buy", "trim", "sell", "exit", "tighten", "hold"]


def _sj_rerun():
    """Rerun just the journal fragment; fall back to a full rerun when the click
    arrived on a full-app run (fragment scope is only legal in fragment reruns)."""
    try:
        st.rerun(scope="fragment")
    except Exception:
        st.rerun()


@st.fragment
def _render_signal_journal(book, focus=None, k="sj"):
    """Interactive signal journal: record today's pre-committed triggers (or a
    manual call), score matured calls against what the price actually did, and
    review the hit-rate. Fragment so journal actions don't rerun the cockpit.
    `focus` limits the table to one ticker (per-stock tab); `k` namespaces keys."""
    import pandas as _pd
    try:
        import signal_journal as _sj
        s = _sj.get_signal_stats()
        rows = _sj.list_signals("all", limit=500)
    except Exception as exc:
        st.caption(f"Signal journal unavailable: {exc}")
        return

    def _pct(v):
        return f"{v:.0f}%" if v is not None else "—"

    due = [r for r in rows if not r.get("resolved_ts") and r.get("age_days") is not None
           and r["age_days"] >= (r.get("horizon_days") or 30)]
    m = st.columns(5)
    m[0].metric("Calls logged", s.get("total_signals", 0))
    m[1].metric("Open", s.get("unresolved", 0),
                delta=f"{len(due)} ready to score" if due else None, delta_color="off")
    m[2].metric("Scored", s.get("resolved", 0))
    m[3].metric("Exit/trim hit-rate", _pct(s.get("sell_accuracy")),
                help="Share of exit/trim/tighten calls followed by a fall over their horizon "
                     "— i.e. acting on them avoided an adverse move.")
    m[4].metric("Add/buy hit-rate", _pct(s.get("buy_accuracy")),
                help="Share of add/buy calls followed by a rise over their horizon.")

    if not rows:
        st.info("Nothing journaled yet, so there's nothing to score. Record today's triggers "
                "below; each call is checked against the actual price after its horizon "
                "(default 30 days), which is how the hit-rates fill in.")

    # 1) record — today's regime triggers, or a manual call
    a, b = st.columns([3, 2])
    with a:
        try:
            chk = _portfolio_regime_snapshot()["check"]
            actionable = [p for p in chk.get("positions", [])
                          if p.get("signal") != "hold" and p.get("price") is not None]
        except Exception as exc:
            chk, actionable = None, []
            st.caption(f"Regime triggers unavailable: {exc}")
        open_keys = {(r["ticker"], r["signal"]) for r in rows if not r.get("resolved_ts")}
        new = [p for p in actionable if (p["ticker"].upper(), p["signal"]) not in open_keys]
        st.markdown("**Today's pre-committed triggers**")
        if actionable:
            st.dataframe(_pd.DataFrame([{
                "Ticker": p["ticker"], "Call": p["signal"].upper(), "Price": p["price"],
                "Why": p["detail"],
                "Journal": "new" if p in new else "already open"} for p in actionable]),
                hide_index=True, width="stretch",
                column_config={"Price": st.column_config.NumberColumn(format="$%.2f")})
        else:
            st.caption("No holding is at a trigger right now — nothing to record.")
        hz = st.select_slider("Score after", options=[5, 10, 20, 30, 60, 90], value=30,
                              format_func=lambda d: f"{d} days", key=f"{k}_hz")
        if st.button(f"📸 Record {len(new)} new trigger(s)", key=f"{k}_snap",
                     disabled=not new, type="primary"):
            res = _sj.snapshot_regime({"positions": new}, horizon_days=hz)
            st.toast(f"Recorded {', '.join(res['logged']) or 'nothing'}")
            _sj_rerun()
    with b:
        with st.form(f"{k}_manual", clear_on_submit=True, border=True):
            st.markdown("**Log your own call**")
            opts = list(book) or ["SPY"]
            tk = st.selectbox("Holding", opts,
                              index=opts.index(focus) if focus in opts else 0)
            call = st.selectbox("Call", _SJ_CALLS, format_func=str.upper)
            mhz = st.select_slider("Score after", options=[5, 10, 20, 30, 60, 90], value=30,
                                   format_func=lambda d: f"{d} days")
            note = st.text_input("Why (optional)", placeholder="e.g. holistic STRONG BUY +0.55")
            if st.form_submit_button("➕ Log call"):
                _sj.log_signal(tk, call, note=note, source="manual", horizon_days=mhz,
                               fetch_price=True)
                st.toast(f"Logged {call.upper()} {tk} at the current price")
                _sj_rerun()

    if not rows:
        return

    # 2) review — filterable table; select rows to score now or delete
    st.markdown("**Journal**")
    f1, f2 = st.columns([2, 3])
    status = f1.radio("Show", ["All", "Open", "Scored"], horizontal=True, key=f"{k}_st")
    names = sorted({r["ticker"] for r in rows})
    pick = f2.multiselect("Tickers", names, default=[focus] if focus in names else [],
                          placeholder="All tickers", key=f"{k}_tk")
    view = [r for r in rows
            if (status == "All" or (status == "Open") == (not r.get("resolved_ts")))
            and (not pick or r["ticker"] in pick)]
    if not view:
        st.caption("No entries match these filters.")
    else:
        df = _pd.DataFrame([{
            "id": r["id"],
            "Logged": (r["ts"] or "")[:10],
            "Ticker": r["ticker"],
            "Call": r["signal"].upper(),
            "From": r.get("source") or "—",
            "Price then": r.get("price_at_signal"),
            "Horizon": min((r.get("age_days") or 0) / (r.get("horizon_days") or 30), 1.0)
                       if not r.get("resolved_ts") else 1.0,
            "Move": r.get("outcome_pct"),
            "vs SPY": r.get("excess_pct"),
            "Result": ("✅ right" if r.get("correct") == 1 else "❌ wrong" if r.get("correct") == 0
                       else "— not scored" if r.get("resolved_ts") else "⏳ open"),
            "Note": r.get("note") or "",
        } for r in view])
        ev = st.dataframe(
            df, hide_index=True, width="stretch", on_select="rerun",
            selection_mode="multi-row", key=f"{k}_tbl",
            column_config={
                "id": None,
                "Price then": st.column_config.NumberColumn(format="$%.2f"),
                "Horizon": st.column_config.ProgressColumn(
                    "Horizon elapsed", min_value=0.0, max_value=1.0, format="percent"),
                "Move": st.column_config.NumberColumn(format="%+.1f%%"),
                "vs SPY": st.column_config.NumberColumn(format="%+.1f%%"),
            })
        sel = [int(df.iloc[i]["id"]) for i in (ev.selection.rows if ev else [])]
        c1, c2, c3 = st.columns(3)
        if c1.button(f"⚖️ Score {len(due)} matured call(s)", key=f"{k}_due", disabled=not due):
            res = _sj.resolve_due()
            st.toast(f"Scored {len(res['resolved'])}"
                     + (f"; no price for {', '.join(res['no_price'])}" if res["no_price"] else ""))
            _sj_rerun()
        sel_open = [i for i in sel if not next(r for r in view if r["id"] == i).get("resolved_ts")]
        if c2.button(f"Score {len(sel_open)} selected now", key=f"{k}_now",
                     disabled=not sel_open,
                     help="Mark-to-market before the horizon ends. Counts toward hit-rates, "
                          "so use sparingly — early scoring rewards noise."):
            _sj.resolve_due(ids=sel_open)
            _sj_rerun()
        if c3.button(f"🗑 Delete {len(sel)} selected", key=f"{k}_del", disabled=not sel):
            for i in sel:
                _sj.delete_signal(i)
            _sj_rerun()

    # 3) what's working — hit-rate by call type
    bt = s.get("by_type") or {}
    if bt:
        st.markdown("**By call type** (scored calls only)")
        st.dataframe(_pd.DataFrame([{
            "Call": t.upper(), "Scored": v["count"], "Avg move": v["avg_outcome_pct"],
            "Hit-rate": (v["accuracy"] or 0) / 100 if v["accuracy"] is not None else None}
            for t, v in bt.items()]), hide_index=True, width="stretch",
            column_config={"Avg move": st.column_config.NumberColumn(format="%+.1f%%"),
                           "Hit-rate": st.column_config.ProgressColumn(
                               min_value=0.0, max_value=1.0, format="percent")})
    st.caption("Scoring is arithmetic: add/buy is right if the price rose over the horizon; "
               "exit/trim is right if it fell. HOLD is logged but not scored. Decision-support only.")


def render_portfolio_cockpit():
    """Portfolio-level landing view — the cockpit. Built ONLY on cheap layers
    (regime triggers, bucket map, supply-graph clusters, signal-journal, and
    locally-cached verdicts). No deep per-stock analysis, so it loads in seconds
    and never rate-limits. Drill into any name via the sidebar Analyze button.
    """
    import os as _os
    book = [t.strip().upper() for t in _os.getenv("PORTFOLIO_TICKERS", "").split(",") if t.strip()]
    if not book:
        return False  # no portfolio configured — caller shows the default card

    st.markdown(
        "<div style='padding:0.5rem 0 0.2rem'>"
        "<span style='font-size:1.9rem;font-weight:800;color:#fff'>Portfolio Cockpit</span>"
        "<span style='font-size:0.8rem;color:#9aa0a6;margin-left:0.8rem'>"
        f"{len(book)} holdings · cheap-layer view · drill in via Analyze</span></div>",
        unsafe_allow_html=True)

    # ── 0) PRE-MARKET BRIEF — overnight tape, gaps, news, sentiment ─────────
    with st.expander("🌅 Pre-Market Brief — overnight tape · gaps · news · sentiment", expanded=False):
        st.caption("The market-open read: index futures + VIX, per-name gaps vs your trigger "
                   "levels, overnight headlines (incl. supply-chain read-through), and "
                   "sentiment on movers. News/sentiment cost a few seconds + LLM credits, so "
                   "it runs on demand. Not investment advice.")
        _pmc1, _pmc2 = st.columns([1, 1])
        _with_sent = _pmc2.checkbox("Include AI sentiment on movers", value=True, key="_pm_sent")
        if _pmc1.button("🌅 Run pre-market brief", key="_pm_run"):
            with st.spinner("Reading the overnight tape, gaps, and news…"):
                try:
                    pb = _premarket_brief_cached(",".join(book), bool(_with_sent))
                except Exception as exc:
                    pb = {"error": str(exc)}
            if pb.get("error"):
                st.warning(f"Pre-market brief unavailable: {pb['error']}")
            else:
                # TAPE
                _tape = pb.get("tape") or {}
                _stance = _tape.get("stance", "UNKNOWN")
                _sc = {"RISK_ON": "#00C853", "RISK_OFF": "#FF1744", "FLAT": "#FFD54F"}.get(_stance, "#888")
                _vix = _tape.get("vix") or {}
                _futs = " · ".join(f"{f['label']} {f['change']*100:+.2f}%"
                                   for f in (_tape.get("futures") or []) if f.get("change") is not None)
                st.markdown(
                    f"<div style='background:{_sc}12;border:1px solid {_sc}55;border-radius:10px;"
                    f"padding:0.6rem 1rem;margin-bottom:0.6rem'>"
                    f"<span style='color:{_sc};font-size:1.05rem;font-weight:800'>TAPE: {_stance}</span>"
                    f"<span style='color:#aaa;font-size:0.82rem'> · {_futs}"
                    + (f" · VIX {_vix.get('level')} ({_vix.get('regime')})" if _vix else "")
                    + "</span></div>", unsafe_allow_html=True)

                # GAPS — biggest overnight moves + trigger flags
                _gaps = [g for g in (pb.get("gaps") or []) if g.get("gap") is not None]
                _notable = [g for g in _gaps if abs(g["gap"]) >= 0.02 or g.get("trigger_flag")]
                if _notable:
                    st.markdown("**Overnight gaps & trigger flags**")
                    for g in _notable[:10]:
                        _gc = "#00C853" if g["gap"] > 0 else "#FF1744"
                        _fl = (f" <span style='color:#FFA726;font-weight:700'>{g['trigger_flag']}</span>"
                               if g.get("trigger_flag") else "")
                        st.markdown(
                            f"<div style='padding:0.25rem 0.6rem;margin-bottom:0.2rem;font-size:0.85rem'>"
                            f"<span style='color:#fff;font-weight:700'>{g['ticker']}</span> "
                            f"<span style='color:{_gc};font-weight:700'>{g['gap']*100:+.1f}%</span> "
                            f"<span style='color:#b2b8be'>· ${g['last']:.2f}</span>{_fl}</div>",
                            unsafe_allow_html=True)
                else:
                    st.caption("No holding is gapping ≥2% or into a trigger — quiet tape for the book.")

                # NEWS — holdings + supply-chain read-through
                _heads = (pb.get("news") or {}).get("headlines") or []
                if _heads:
                    st.markdown("**Overnight headlines** (book + supply-chain read-through)")
                    for h in _heads[:8]:
                        _rt = (f" <span style='color:#42A5F5;font-size:0.72rem'>↳ reads through to "
                               f"{', '.join(h['reads_through_to'])}</span>" if h.get("reads_through_to") else "")
                        _mt = ", ".join(h.get("matches", [])[:4])
                        st.markdown(
                            f"<div style='border-left:2px solid #333;padding:0.2rem 0.7rem;margin-bottom:0.3rem'>"
                            f"<span style='color:#ddd;font-size:0.83rem'>{_md_to_html(h.get('title',''))}</span>"
                            f"<br><span style='color:#a6acb2;font-size:0.7rem'>{h.get('source','')} · [{_mt}]</span>"
                            + _rt + "</div>", unsafe_allow_html=True)
                else:
                    st.caption("No overnight headlines matched the book or its neighbours.")

                # SENTIMENT — LLM on movers/in-news
                _sent = pb.get("sentiment") or {}
                if _sent:
                    st.markdown("**AI sentiment on movers & in-news names**")
                    _cols = st.columns(min(len(_sent), 4))
                    for i, (tk, s) in enumerate(_sent.items()):
                        _stc = "#00C853" if s["score"] > 0.15 else "#FF1744" if s["score"] < -0.15 else "#FFD54F"
                        with _cols[i % len(_cols)]:
                            st.markdown(
                                f"<div style='background:{_stc}0f;border:1px solid {_stc}44;border-radius:8px;"
                                f"padding:0.4rem 0.6rem;margin-bottom:0.3rem;text-align:center'>"
                                f"<div style='color:#fff;font-weight:800;font-size:0.9rem'>{tk}</div>"
                                f"<div style='color:{_stc};font-weight:700;font-size:0.8rem'>{s['label']} {s['score']:+.2f}</div>"
                                f"<div style='color:#a6acb2;font-size:0.65rem'>{s['n']} articles</div></div>",
                                unsafe_allow_html=True)
                elif _with_sent:
                    st.caption("Sentiment unavailable (no movers/in-news names, or LLM provider offline).")

    try:
        snap = _portfolio_regime_snapshot()
    except Exception as exc:
        st.warning(f"Regime scan unavailable: {exc}")
        snap = {"check": {}, "rules": {}}
    rc = snap.get("check") or {}
    positions = rc.get("positions") or []
    alerts = rc.get("alerts") or []
    buckets = (snap.get("rules") or {}).get("buckets") or {}
    triggers = snap.get("triggers") or {}

    # ── 1) ACT TODAY — regime triggers firing right now ─────────────────────
    st.markdown("##### ⚡ Act Today")
    _act = [p for p in positions if (p.get("signal") or "").lower() in ("exit", "tighten", "trim", "add")]
    if _act:
        _sc = {"exit": "#FF1744", "tighten": "#FFA726", "trim": "#FFD54F", "add": "#00C853"}
        for p in sorted(_act, key=lambda x: {"exit": 0, "tighten": 1, "trim": 2, "add": 3}.get((x.get("signal") or "").lower(), 9)):
            _sig = (p.get("signal") or "").lower()
            c = _sc.get(_sig, "#888")
            st.markdown(
                f"<div style='border-left:4px solid {c};background:{c}0f;border-radius:0 10px 10px 0;"
                f"padding:0.6rem 1rem;margin-bottom:0.4rem'>"
                f"<span style='color:{c};font-weight:800'>{p.get('ticker')}</span> "
                f"<span style='color:{c};font-size:0.75rem;font-weight:700'>{_sig.upper()}</span> "
                f"<span style='color:#b2b8be;font-size:0.75rem'>· {p.get('status','')}</span>"
                f"<br><span style='color:#ccc;font-size:0.85rem'>{_md_to_html(p.get('detail',''))}</span></div>",
                unsafe_allow_html=True)
    else:
        st.success("No triggers firing — every position is within its pre-committed zone. Hold.")

    # ── 1b) ENTRY CANDIDATES — where to put money to work ───────────────────
    st.divider()
    st.markdown("##### 🎯 Entry Candidates")
    st.caption("Two questions: *add to what I already own?* and *what fresh names screen well?* "
               "Nothing here is a buy instruction — it flags where a pre-decided plan lines up "
               "with today's price. Not investment advice.")
    _add_tab, _new_tab = st.tabs(["➕ Add to Book", "✨ New Names"])

    # ── Add to Book: existing holdings near their pre-committed add-zone ──
    with _add_tab:
        try:
            cands = _entry_candidates_addbook(",".join(book))
        except Exception as _exc:
            cands = []
            st.caption(f"Add-to-book scan unavailable ({type(_exc).__name__}: {_exc}).")
        if not cands:
            _has_zones = any((triggers.get(t) or {}).get("add_lo") for t in book)
            if _has_zones:
                st.info("No holding is at or near its add-zone right now — prices sit above the "
                        "levels you pre-committed to. Patience is the position.")
            else:
                st.info("No add-zones are defined for your holdings yet. Set add_lo/add_hi in the "
                        "regime book to turn this into a live entry scan.")
        else:
            for c in cands:
                gate = c.get("gate")
                _blocked = bool(gate) and gate.get("gate") == "BLOCKED"
                _caution = bool(gate) and gate.get("gate") == "CAUTION"
                _edge = "#FF1744" if _blocked else ("#FFA726" if _caution else c["tagc"])
                _gate_html = ""
                if gate:
                    _gc = "#FF1744" if _blocked else "#FFA726"
                    _gate_html = (f" <span style='color:{_gc};font-size:0.72rem;font-weight:700'>"
                                  f"⛔ {gate.get('warning','earnings soon')}</span>")
                st.markdown(
                    f"<div style='border-left:4px solid {_edge};background:{_edge}0f;"
                    f"border-radius:0 10px 10px 0;padding:0.55rem 1rem;margin-bottom:0.4rem'>"
                    f"<span style='color:#fff;font-weight:800'>{c['ticker']}</span> "
                    f"<span style='color:{c['tagc']};font-size:0.72rem;font-weight:700'>{c['tag']}</span> "
                    f"<span style='color:#b2b8be;font-size:0.75rem'>· ${c['price']:.2f} "
                    f"vs add-zone ${c['add_lo']:.0f}–${c['add_hi']:.0f}</span>"
                    + _gate_html
                    + "</div>",
                    unsafe_allow_html=True)
            st.caption("Ranked by proximity to the add-zone you pre-set. ⛔ = earnings within 7 days — "
                       "the engine's rule is *never enter into an unknown print*.")

    # ── New Names: sector screener, minus what you already hold ──
    with _new_tab:
        st.caption("Heavier scan — pulls sector leaders and fundamentals live. Runs on demand, "
                   "not on every load, so the cockpit stays fast.")
        _held = set(book)
        _sectors_present = sorted({s for s in (_ticker_sector(t) for t in book) if s})
        if not _sectors_present:
            st.info("Couldn't resolve your holdings' sectors right now (data provider hiccup). Try again shortly.")
        else:
            _pick = st.multiselect(
                "Scan these sectors for fresh names (your book is exposed to them):",
                options=_sectors_present, default=_sectors_present[:2], key="_entry_new_sectors")
            if st.button("🔍 Scan for new names", key="_entry_new_scan"):
                found = []
                with st.spinner("Screening sector leaders…"):
                    for sec in _pick:
                        try:
                            res = run_stock_screener(sec, 25, 0, None, None, None, None)
                            for s in (res.titans or []):
                                if s.ticker.upper() in _held:
                                    continue  # already own it — not a *new* name
                                found.append((sec, s))
                        except Exception:
                            continue
                if not found:
                    st.info("No fresh names cleared the screen in the selected sectors "
                            "(everything ranked was already in your book, or data was thin).")
                else:
                    found.sort(key=lambda x: getattr(x[1], "composite_score", 0), reverse=True)
                    st.caption(f"{len(found)} names not in your book, ranked by quality score (0–100):")
                    for sec, s in found[:15]:
                        sc = getattr(s, "composite_score", 0)
                        _c = "#00C853" if sc >= 70 else "#FFD54F" if sc >= 55 else "#FF6E40"
                        _pe = f"P/E {s.pe_trailing:.0f}" if s.pe_trailing else "P/E —"
                        _roe = f"ROE {s.roe*100:.0f}%" if s.roe is not None else "ROE —"
                        st.markdown(
                            f"<div style='background:{_c}0f;border-left:3px solid {_c};"
                            f"border-radius:0 8px 8px 0;padding:0.5rem 1rem;margin-bottom:0.35rem'>"
                            f"<span style='color:#fff;font-weight:800'>{s.ticker}</span> "
                            f"<span style='color:{_c};font-weight:700;font-size:0.8rem'>{sc:.0f}</span> "
                            f"<span style='color:#b2b8be;font-size:0.75rem'>· {s.name} · {sec}</span>"
                            f"<br><span style='color:#c0c6cc;font-size:0.75rem'>{_pe} · {_roe} · "
                            f"rating: {s.analyst_rating}</span></div>",
                            unsafe_allow_html=True)
                    st.caption("Quality score only — valuation/quality snapshot, not a timing call. "
                               "Enter any name in the sidebar and Analyze for the full stack + entry gate.")

    # ── 2) THE BOOK — grouped by conviction bucket, with cached read ────────
    st.divider()
    st.markdown("##### 📚 The Book — by conviction bucket")
    _pos_by_tkr = {p.get("ticker"): p for p in positions}
    _bucket_color = {"core_compounder": "#00C853", "high_conviction_cyclical": "#42A5F5",
                     "cyclical_turnaround": "#FFA726", "watch_trim": "#FF6E40", "tracker": "#888"}
    for bname, b in buckets.items():
        tkrs = b.get("tickers") or []
        if not tkrs:
            continue
        bc = _bucket_color.get(bname, "#888")
        st.markdown(f"<span style='color:{bc};font-weight:700;font-size:0.9rem'>"
                    f"{bname.replace('_',' ').title()}</span> "
                    f"<span style='color:#a6acb2;font-size:0.75rem'>· {b.get('horizon','')}</span>",
                    unsafe_allow_html=True)
        cols = st.columns(min(len(tkrs), 5))
        for i, tk in enumerate(tkrs):
            with cols[i % len(cols)]:
                p = _pos_by_tkr.get(tk) or {}
                px = p.get("price")
                vd, net, _ = _cached_verdict(tk)
                _net_c = "#00C853" if (net or 0) > 0.3 else "#FF1744" if (net or 0) < -0.3 else "#FFD54F"
                _held = tk in book
                st.markdown(
                    f"<div style='background:rgba(255,255,255,0.03);border:1px solid {bc}33;"
                    f"border-radius:8px;padding:0.5rem 0.6rem;margin-bottom:0.4rem;opacity:{1 if _held else 0.55}'>"
                    f"<div style='font-weight:700;color:#fff;font-size:0.9rem'>{tk}"
                    + ("" if _held else " <span style='color:#a6acb2;font-size:0.6rem'>not held</span>")
                    + "</div>"
                    f"<div style='color:#c0c6cc;font-size:0.72rem'>{('$%.2f' % px) if px else '—'}</div>"
                    + (f"<div style='color:{_net_c};font-size:0.72rem;margin-top:0.15rem'>net {net:+.2f}</div>"
                       if net is not None else
                       "<div style='color:#9aa0a6;font-size:0.68rem;margin-top:0.15rem'>no cached read</div>")
                    + "</div>",
                    unsafe_allow_html=True)

    # ── 3) CONCENTRATION CLUSTERS — correlated bets in the book ─────────────
    st.divider()
    st.markdown("##### 🔗 Concentration Clusters")
    _render_concentration_clusters(tuple(book))

    # ── 4) SIGNAL JOURNAL — realised discipline ─────────────────────────────
    st.divider()
    st.markdown("##### 📓 Signal Journal")
    _render_signal_journal(tuple(book))

    st.caption("Cockpit uses fast layers only (live prices + local state). "
               "For full fundamentals/DCF/quality on a name, enter it in the sidebar and Analyze.")
    return True


def _render_advanced_signals_tab(ticker: str):
    """Analytical layers that live in the engine (MCP/CLI) but were absent from
    the GUI: market regime, commodity macro overlay, supply-chain read-through,
    and the signal journal's realised hit-rate. Each block is best-effort so one
    failure renders a note instead of blanking the tab.
    """
    st.caption("Engine layers beyond the per-stock stack — market regime, commodity "
               "macro overlay, supply-chain read-through, and signal-journal accuracy. "
               "Not investment advice.")

    # 1) Market regime — portfolio-level position status & triggers
    st.markdown("##### 🌐 Market Regime & Position Triggers")
    try:
        import regime_module as _rm
        rc = _rm.regime_check()
        positions = rc.get("positions") or []
        alerts = rc.get("alerts") or []
        this_pos = next((p for p in positions if (p.get("ticker") or "").upper() == ticker.upper()), None)
        if this_pos:
            _sig = (this_pos.get("signal") or "").lower()
            _sc = {"exit": "#FF1744", "tighten": "#FFA726", "trim": "#FFD54F",
                   "add": "#00C853", "hold": "#42A5F5"}.get(_sig, "#888")
            st.markdown(
                f"<div style='border-left:4px solid {_sc};background:{_sc}0f;border-radius:0 10px 10px 0;"
                f"padding:0.7rem 1rem;margin-bottom:0.5rem'>"
                f"<span style='color:{_sc};font-weight:700'>{ticker.upper()} · {this_pos.get('status','')}</span>"
                f" <span style='color:{_sc};font-size:0.78rem;font-weight:700'>{_sig.upper()}</span>"
                f"<br><span style='color:#ccc;font-size:0.85rem'>{_md_to_html(this_pos.get('detail',''))}</span>"
                f" <span style='color:#a6acb2;font-size:0.75rem'>· bucket: {this_pos.get('bucket','—')}</span>"
                f"</div>", unsafe_allow_html=True)
        else:
            st.caption(f"{ticker.upper()} is not a tracked regime position "
                       f"({len(positions)} position(s) monitored). Set holdings buckets to enable triggers.")
        if alerts:
            st.markdown("**Portfolio-wide triggers firing now**")
            for a in alerts:
                st.caption(f"• **{a.get('ticker')}** — {a.get('signal','').upper()}: {a.get('detail','')}")
    except Exception as exc:
        st.caption(f"Regime module unavailable: {exc}")

    # 2) Commodity macro overlay — leading-indicator regime
    st.divider()
    st.markdown("##### 🛢️ Commodity Macro Overlay")
    try:
        import commodities_signals as _cs
        cc = _cs.get_all_commodity_signals()
        _reg = cc.get("regime", "MACRO_NEUTRAL")
        _regc = {"MACRO_TAILWIND": "#00C853", "MACRO_HEADWIND": "#FF1744",
                 "MACRO_NEUTRAL": "#FFD54F"}.get(_reg, "#888")
        st.markdown(
            f"<div style='background:{_regc}12;border:1px solid {_regc}55;border-radius:10px;"
            f"padding:0.7rem 1rem;margin-bottom:0.6rem'>"
            f"<span style='color:{_regc};font-size:1.1rem;font-weight:800'>{_reg.replace('_',' ')}</span>"
            f"<span style='color:#b2b8be;font-size:0.8rem'> · composite {cc.get('composite_score',0):+.2f}</span></div>",
            unsafe_allow_html=True)
        cols = st.columns(4)
        for col, key, label in [(cols[0], "copper", "Copper"), (cols[1], "crude_oil", "Crude"),
                                (cols[2], "usd_strength", "USD"), (cols[3], "gold", "Gold")]:
            d = cc.get(key) or {}
            if d.get("available"):
                _s = d.get("score", 0)
                _c = "#00C853" if _s > 0.1 else "#FF1744" if _s < -0.1 else "#FFD54F"
                col.metric(label, d.get("signal", "—"), f"{_s:+.2f}")
            else:
                col.metric(label, "N/A")
        for impl in (cc.get("equity_implications") or []):
            st.caption(f"↳ {_md_to_html(_flag_text(impl))}", unsafe_allow_html=True)
    except Exception as exc:
        st.caption(f"Commodity overlay unavailable: {exc}")

    # 3) Supply-chain read-through — one-hop graph neighbours
    st.divider()
    st.markdown("##### 🔗 Supply-Chain Map")
    try:
        import supply_graph as _sg
        n = _sg.neighbors(ticker)
        if not n.get("in_graph"):
            st.caption(f"{ticker.upper()} is not in the supply-chain graph yet "
                       "(coverage is curated for portfolio names).")
        else:
            def _chain_block(title, items, fields):
                if not items:
                    return
                st.markdown(f"**{title}**")
                for it in items:
                    extra = " · ".join(str(it.get(f)) for f in fields if it.get(f))
                    st.caption(f"• **{it.get('ticker')}** {it.get('name','')} "
                               + (f"— {extra}" if extra else ""))
            _chain_block("⬆️ Suppliers", n.get("suppliers"), ["what", "materiality"])
            _chain_block("⬇️ Customers", n.get("customers"), ["what", "materiality"])
            _chain_block("⚔️ Competitors", n.get("competitors"), ["arena"])
            # Concentration signal: which neighbours are ALSO in the user's book.
            # This is the cross-holding exposure a single-stock view can't show.
            import os as _os
            _book = {t.strip().upper() for t in _os.getenv("PORTFOLIO_TICKERS", "").split(",") if t.strip()}
            if _book:
                _held = sorted({x["ticker"] for grp in ("suppliers", "customers", "competitors")
                                for x in (n.get(grp) or []) if x["ticker"] in _book})
                if _held:
                    st.markdown(
                        f"<div style='border-left:4px solid #FFA726;background:#FFA7260f;"
                        f"border-radius:0 10px 10px 0;padding:0.6rem 1rem;margin-top:0.5rem'>"
                        f"<span style='color:#FFA726;font-weight:700'>⚠️ Concentration:</span> "
                        f"<span style='color:#ccc'>you also hold "
                        f"<b>{', '.join(_held)}</b> in this chain — a shock to {ticker.upper()} "
                        f"reads through to {len(_held)} other book position(s).</span></div>",
                        unsafe_allow_html=True)
            st.caption("A demand/supply/pricing shock on this name reads through to the "
                       "neighbours above — use it to spot second-order exposure in the book.")
    except Exception as exc:
        st.caption(f"Supply-chain map unavailable: {exc}")

    # 4) Signal journal — realised accuracy of past alerts
    st.divider()
    st.markdown("##### 📓 Signal Journal — realised accuracy")
    st.caption("Hit-rates are portfolio-wide; the table starts filtered to "
               f"{ticker.upper()}.")
    _book = [t.strip().upper() for t in os.getenv("PORTFOLIO_TICKERS", "").split(",") if t.strip()]
    if ticker.upper() not in _book:
        _book.append(ticker.upper())
    _render_signal_journal(tuple(_book), focus=ticker.upper(), k="sj_adv")


def _render_intelligence_tab(ticker: str):
    """Cross-signal contradiction map, empirical layer weighting, peer-comps
    confidence, and day-over-day thesis diff — the synthesis layer built on top
    of the raw signals. Every block is best-effort so one failure never blanks
    the tab; unavailable pieces render an honest note instead of crashing.
    """
    st.caption("Synthesis layer — where the signals AGREE, where they FIGHT, and "
               "how that read has moved. Not investment advice.")

    # 1) Contradiction meta-layer (stances + tensions + weighted net lean)
    bundle = None
    con = None
    try:
        import intelligence_note as _intel
        import contradiction as _contra
        bundle = _intel._gather(ticker, 100_000.0)
        con = _contra.detect(bundle["layers"])
    except Exception as exc:
        st.warning(f"Contradiction layer unavailable: {exc}")

    if con:
        al = con.get("alignment") or {}
        net = al.get("net_score", 0.0)
        lean = "bullish" if net > 0.5 else "bearish" if net < -0.5 else "neutral"
        lean_color = {"bullish": "#00C853", "bearish": "#FF1744", "neutral": "#FFD54F"}[lean]
        weighting = al.get("weighting", "equal")
        badge_color = "#42A5F5" if weighting == "empirical" else "#666"
        st.markdown(
            f"<div style='background:linear-gradient(135deg,{lean_color}22,{lean_color}08);"
            f"border:2px solid {lean_color};border-radius:14px;padding:1.2rem 1.5rem;margin-bottom:0.8rem'>"
            f"<div style='display:flex;align-items:center;gap:1rem;flex-wrap:wrap'>"
            f"<div style='flex:1;min-width:220px'>"
            f"<div style='color:{lean_color};font-size:1.5rem;font-weight:800'>{al.get('verdict','')}</div>"
            f"<div style='color:#aaa;font-size:0.85rem;margin-top:0.3rem'>"
            f"{al.get('bullish',0)} bullish · {al.get('bearish',0)} bearish · {al.get('neutral',0)} neutral</div>"
            f"</div>"
            f"<div style='text-align:right;min-width:110px'>"
            f"<div style='color:{lean_color};font-size:2rem;font-weight:700'>{net:+.2f}</div>"
            f"<div style='color:#a6acb2;font-size:0.7rem'>WEIGHTED NET LEAN</div>"
            f"<div style='margin-top:0.3rem'><span style='background:{badge_color}33;color:{badge_color};"
            f"border:1px solid {badge_color};border-radius:6px;padding:2px 8px;font-size:0.7rem;font-weight:700'>"
            f"{weighting.upper()} WEIGHTS</span></div>"
            f"</div></div></div>",
            unsafe_allow_html=True,
        )
        if weighting == "equal":
            st.caption(f"ℹ️ {al.get('weighting_note','')} — weights calibrate automatically "
                       "once forward-return outcomes mature.")
        else:
            st.caption(f"✅ {al.get('weighting_note','')}")

        # Ranked tension cards
        tensions = con.get("contradictions") or []
        if tensions:
            st.markdown("##### ⚠️ Signal Tensions")
            sev_color = {"HIGH": "#FF1744", "MEDIUM": "#FFA726", "LOW": "#FFD54F"}
            for t in tensions:
                c = sev_color.get(t.get("severity"), "#888")
                st.markdown(
                    f"<div style='border-left:4px solid {c};background:{c}0f;"
                    f"border-radius:8px;padding:0.7rem 1rem;margin-bottom:0.5rem'>"
                    f"<div style='color:{c};font-weight:700;font-size:0.95rem'>"
                    f"{t.get('severity')} · {t.get('tension')}</div>"
                    f"<div style='color:#ccc;font-size:0.85rem;margin-top:0.3rem;line-height:1.5'>"
                    f"{t.get('read','')}</div>"
                    f"<div style='color:#b2b8be;font-size:0.78rem;margin-top:0.4rem'>"
                    f"🟢 {t.get('bullish_signal','')} &nbsp;|&nbsp; 🔴 {t.get('bearish_signal','')}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("No material cross-signal tensions — the layers broadly agree.")

        # Per-layer stance table (stance · strength · weight · reason)
        st.markdown("##### Per-Layer Stances")
        rows = []
        for st_obj in (con.get("stances") or {}).values():
            rows.append({
                "Layer": st_obj.get("layer", ""),
                "Stance": st_obj.get("stance", ""),
                "Strength": st_obj.get("strength", ""),
                "Score": round(st_obj.get("score", 0.0), 2),
                "Weight": st_obj.get("weight", 1.0),
                "Why": (st_obj.get("reason", "") or "")[:90],
            })
        if rows:
            import pandas as _pd
            df = _pd.DataFrame(rows).sort_values("Score", ascending=False)
            st.dataframe(df, width="stretch", hide_index=True)
            st.caption("Weight = empirical multiplier from measured forward-return IC "
                       "(1.00 until calibrated). Score is the layer's own signed read, unweighted.")

    # 2) Peer-comps confidence (the min-N floor result)
    if bundle:
        peers = (bundle.get("layers") or {}).get("peers") or {}
        if peers and not peers.get("error"):
            st.divider()
            conf = peers.get("confidence", "INSUFFICIENT")
            cc = {"HIGH": "#00C853", "MEDIUM": "#FFD54F", "LOW": "#FFA726",
                  "INSUFFICIENT": "#FF1744"}.get(conf, "#888")
            n_peers = peers.get("peer_count", 0)
            suppressed = peers.get("suppressed_ranks") or []
            st.markdown(f"##### Peer Comparison &nbsp; "
                        f"<span style='background:{cc}33;color:{cc};border:1px solid {cc};"
                        f"border-radius:6px;padding:2px 8px;font-size:0.75rem;font-weight:700'>"
                        f"{conf} CONFIDENCE</span>", unsafe_allow_html=True)
            st.caption(f"{n_peers} peers in set." + (
                f" Ranks suppressed for thin samples: {', '.join(suppressed)}."
                if suppressed else " All metrics cleared the minimum-sample floor."))

    # 3) Thesis ledger — always narrate the current state; add the day-over-day
    #    change narration when a prior snapshot exists to diff against.
    st.divider()
    st.markdown("##### 🧾 Thesis Ledger")
    try:
        import thesis_ledger as _ledger
        try:
            import llm_provider as _llm
            _model_name = _llm.describe()
        except Exception:
            _model_name = ""

        def _prose_badge(prose: str, base: str):
            """Show whether the model or the deterministic fallback produced prose."""
            by_model = bool(prose) and prose.strip() != (base or "").strip()
            if by_model:
                st.caption(f"🤖 Narrated by {_model_name or 'LLM'} · "
                           "scores & tensions above are deterministic")
            else:
                st.caption("📐 Deterministic narration (no LLM provider active)")

        snap = _ledger.snapshot(ticker)
        if snap.get("error"):
            st.caption(f"Snapshot unavailable: {snap['error']}")
        else:
            # ── State narration: resolve the current picture (fires every time) ──
            st.markdown("**Where the read stands now**")
            _rows = _ledger.history(ticker, limit=1)
            _payload = _rows[0]["payload"] if _rows else {}
            _state_base = _ledger._state_summary(ticker, _payload) if _payload else ""
            _state_prose = _ledger.narrate_state(_payload, ticker=ticker, use_ai=True)
            _prose_badge(_state_prose, _state_base)
            st.write(_state_prose or "State narration unavailable.")

            # ── Change narration: only when there's a prior snapshot to diff ──
            d = _ledger.diff(ticker)
            st.markdown("**What changed since last snapshot**")
            if d.get("error"):
                st.info(f"📸 First snapshot stored for {ticker} today "
                        "— a day-over-day change note will appear on the next run.")
            else:
                st.markdown(f"**{d.get('from_date')} → {d.get('to_date')}** · "
                            f"{'🔴 material change' if d.get('material_change') else '🟢 stable'}")
                _base = d.get("summary", "")
                _prose = _ledger.narrate(d, use_ai=True)
                _prose_badge(_prose, _base)
                st.write(_prose)
    except Exception as exc:
        st.caption(f"Thesis ledger unavailable: {exc}")


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
if analyze_btn:
    tickers = parse_tickers(ticker_input)
    if not tickers:
        st.warning("Please enter at least one stock ticker.")
        st.stop()

    # ---- Run analysis for all tickers ----
    stock_results = {}
    failed_tickers = []

    import time as _time

    progress = st.progress(0, text=f"Analyzing {len(tickers)} stock(s)...")
    rate_limited = False
    for idx, ticker in enumerate(tickers):
        progress.progress((idx) / len(tickers), text=f"Analyzing {ticker} ({idx + 1}/{len(tickers)})...")
        try:
            result = run_single_analysis(ticker, period, fundamental_weight)
            if result is not None:
                stock_results[ticker] = result
            else:
                failed_tickers.append(ticker)
        except Exception as e:
            if "RateLimit" in type(e).__name__ or "429" in str(e):
                rate_limited = True
                failed_tickers.append(ticker)
            else:
                failed_tickers.append(ticker)

        if idx < len(tickers) - 1:
            _time.sleep(2)
    progress.progress(1.0, text="Analysis complete!")

    if rate_limited:
        st.warning(
            "**Yahoo Finance rate limit reached.** The cloud server's IP is temporarily "
            "throttled. Try again in a few minutes, or analyze fewer stocks at once. "
            "Results are cached for 15 minutes so repeated runs will be faster."
        )

    if failed_tickers:
        st.warning(f"Could not fetch data for: **{', '.join(failed_tickers)}**. These tickers were skipped.")

    if not stock_results:
        st.error("No valid stock data found. Please try again in a few minutes (Yahoo Finance may be rate-limiting).")
        st.stop()

    # ==================================================================
    # SINGLE STOCK — go straight to detail view (same as before)
    # ==================================================================
    if len(stock_results) == 1:
        ticker = list(stock_results.keys())[0]
        data = stock_results[ticker]
        ci = data["company_info"]
        rec = data["recommendation"]
        fund_data = data.get("fund_data", {})

        # ── Report header bar ──
        vc = rec.score_color if hasattr(rec, "score_color") else "#888"
        verdict_label = rec.recommendation
        verdict_emoji = {"STRONG BUY": "🟢", "BUY": "🟢", "HOLD": "🟡", "SELL": "🔴", "STRONG SELL": "🔴"}.get(verdict_label, "⚪")
        price = ci.get("price", 0)
        hist = data.get("chart_df")
        day_chg_str = ""
        try:
            if hist is not None and len(hist) >= 2:
                prev = float(hist["Close"].iloc[-2])
                curr = float(hist["Close"].iloc[-1])
                pct = (curr - prev) / prev * 100
                arrow = "▲" if pct >= 0 else "▼"
                clr = "#00C853" if pct >= 0 else "#FF1744"
                day_chg_str = f"<span style='color:{clr};font-size:0.9rem'> {arrow} {abs(pct):.2f}%</span>"
        except Exception:
            pass

        analyst_target = fund_data.get("target_mean_price")
        upside_str = ""
        if analyst_target and price:
            upside = (analyst_target - price) / price * 100
            upside_str = f"<span style='color:#aaa;font-size:0.8rem'>  ·  Analyst target ${analyst_target:.0f} ({upside:+.0f}%)</span>"

        st.markdown(
            f"<div style='display:flex;align-items:flex-start;justify-content:space-between;"
            f"border-bottom:1px solid rgba(255,255,255,0.07);padding-bottom:0.9rem;margin-bottom:0.5rem'>"
            f"<div>"
            f"<div class='ticker-name'>{ci.get('name',ticker)} "
            f"<span style='color:#9aa0a6;font-weight:400;font-size:1rem'>({ticker})</span></div>"
            f"<div class='ticker-sub'>{ci.get('sector_label') or (ci.get('sector','—') + '  ·  ' + ci.get('industry','—'))}"
            f"  ·  {format_large_number(ci.get('market_cap'))} mkt cap</div>"
            f"</div>"
            f"<div style='text-align:right'>"
            f"<div class='ticker-price' style='color:#fff'>${price:.2f}{day_chg_str}</div>"
            f"<div style='margin-top:0.15rem'>"
            f"<span style='background:{vc}22;border:1px solid {vc}66;color:{vc};"
            f"padding:0.2rem 0.7rem;border-radius:6px;font-size:0.8rem;font-weight:700'>"
            f"{verdict_emoji} {verdict_label}</span>{upside_str}"
            f"</div></div></div>",
            unsafe_allow_html=True,
        )

        # ── Executive Summary strip (3 column blocks) ──
        dcf = data.get("dcf_result")
        qs  = data.get("quality_scores")
        rp  = data.get("risk_profile")

        ex_c1, ex_c2, ex_c3 = st.columns(3)
        with ex_c1:
            st.markdown("<div class='rpt-section'>VALUATION</div>", unsafe_allow_html=True)
            iv_str = f"${dcf.intrinsic_value:.0f}" if dcf and dcf.intrinsic_value else "—"
            mos_str = f"{dcf.margin_of_safety:+.0%}" if dcf and dcf.margin_of_safety is not None else "—"
            dcf_label = (dcf.valuation_label or "—") if dcf else "—"
            st.markdown(
                f"<div title='DCF 3-Stage Model: projects free cash flows for 5 years (high growth), "
                f"5 years (fade), then terminal value. Discounted at WACC. Compare to current price to find under/overvaluation.' "
                f"style='cursor:help'>"
                f"<div style='font-size:1.5rem;font-weight:700;color:#fff'>{iv_str}</div>"
                f"<div style='color:#b2b8be;font-size:0.78rem'>DCF Intrinsic Value</div>"
                f"</div>"
                f"<div style='margin-top:0.4rem;font-size:0.82rem;color:#aaa'>"
                f"<span title='Margin of Safety = (Intrinsic Value − Current Price) / Intrinsic Value. "
                f"Buffett target: buy only at &gt;30% MoS. Negative = paying above fair value.' "
                f"style='cursor:help'>MoS: <b style='color:#fff'>{mos_str}</b></span>"
                f"  ·  {dcf_label}</div>",
                unsafe_allow_html=True,
            )

        with ex_c2:
            st.markdown("<div class='rpt-section'>QUALITY</div>", unsafe_allow_html=True)
            piotr_str = f"{qs.piotroski_f}/9" if qs and qs.piotroski_f is not None else "—"
            altman_str = f"{qs.altman_z:.2f}" if qs and qs.altman_z else "—"
            altman_zone = (qs.altman_zone or "") if qs else ""
            beneish_str = ("🚨 Flag" if qs and qs.beneish_flag else "✅ Clean") if qs else "—"
            st.markdown(
                f"<div title='Piotroski F-Score: 9-point checklist of profitability, leverage, and efficiency signals. "
                f"0–2 = weak (short candidate), 3–6 = average, 7–9 = strong (long candidate). "
                f"Based on Joseph Piotroski (2000) — historically separates winners from losers in value stocks.' "
                f"style='cursor:help'>"
                f"<div style='font-size:1.5rem;font-weight:700;color:#fff'>F {piotr_str}</div>"
                f"<div style='color:#b2b8be;font-size:0.78rem'>Piotroski F-Score</div>"
                f"</div>"
                f"<div style='margin-top:0.4rem;font-size:0.82rem;color:#aaa'>"
                f"<span title='Altman Z-Score: bankruptcy prediction model using 5 financial ratios. "
                f"&gt;2.99 = Safe Zone (unlikely to go bankrupt), 1.81–2.99 = Grey Zone (watch closely), "
                f"&lt;1.81 = Distress Zone (high bankruptcy risk). Created by Edward Altman (1968).' "
                f"style='cursor:help'>Altman Z: <b style='color:#fff'>{altman_str}</b> {altman_zone}</span>"
                f"  ·  "
                f"<span title='Beneish M-Score: earnings manipulation detector using 8 financial ratios. "
                f"Score &gt; −1.78 suggests possible earnings manipulation. "
                f"Correctly identified Enron and WorldCom before their collapses. Named after Prof. Messod Beneish (1999).' "
                f"style='cursor:help'>Beneish: {beneish_str}</span></div>",
                unsafe_allow_html=True,
            )

        with ex_c3:
            st.markdown("<div class='rpt-section'>RISK</div>", unsafe_allow_html=True)
            sharpe_str = f"{rp.sharpe_approx:.2f}" if rp and rp.sharpe_approx else "—"
            maxdd_str = f"{rp.max_drawdown:.1%}" if rp and rp.max_drawdown else "—"
            var_str = f"{rp.var_95:.2%}" if rp and rp.var_95 else "—"
            st.markdown(
                f"<div title='Sharpe Ratio: annualised excess return per unit of volatility (vs risk-free rate). "
                f"&gt;1.0 = good, &gt;2.0 = excellent, &lt;0 = underperforming cash. "
                f"Use to compare risk-adjusted returns across different stocks.' "
                f"style='cursor:help'>"
                f"<div style='font-size:1.5rem;font-weight:700;color:#fff'>{sharpe_str}</div>"
                f"<div style='color:#b2b8be;font-size:0.78rem'>Sharpe Ratio</div>"
                f"</div>"
                f"<div style='margin-top:0.4rem;font-size:0.82rem;color:#aaa'>"
                f"<span title='Max Drawdown: largest peak-to-trough price decline in the analysis period. "
                f"Measures worst-case loss if you bought at the top and held to the bottom. "
                f"Key psychological risk metric — can you stomach this loss?' "
                f"style='cursor:help'>Max DD: <b style='color:#fff'>{maxdd_str}</b></span>"
                f"  ·  "
                f"<span title='Value at Risk (95%): statistical estimate of the maximum daily loss "
                f"you would expect to see on 95% of trading days. On the remaining 5% of days, "
                f"losses could exceed this figure (tail risk).' "
                f"style='cursor:help'>VaR 95%: <b style='color:#fff'>{var_str}</b></span></div>",
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── PDF export ──
        if st.button("📄 Export PDF Report", width="content"):
            try:
                from pdf_export import generate_report
                pdf_bytes = generate_report(
                    company_info=ci, fund_data=fund_data,
                    recommendation=rec, verdict=None,
                    dcf_result=dcf, quality_scores=qs,
                )
                st.download_button(
                    label="⬇ Download PDF",
                    data=pdf_bytes,
                    file_name=f"{ticker}_analysis_{date.today().isoformat()}.pdf",
                    mime="application/pdf",
                )
            except ModuleNotFoundError as e:
                if e.name == "pdf_export":
                    st.error("PDF export is unavailable: the pdf_export module has not been built.")
                else:
                    st.error("Install reportlab: `pip install reportlab`")
            except ImportError:
                st.error("Install reportlab: `pip install reportlab`")
            except Exception as e:
                st.error(f"PDF generation failed: {e}")

        render_stock_detail(ticker, data)
        st.stop()

    # ==================================================================
    # MULTI STOCK — Research report portfolio view
    # ==================================================================
    st.markdown(
        f"<div style='border-bottom:1px solid rgba(255,255,255,0.07);padding-bottom:0.6rem;margin-bottom:0.8rem'>"
        f"<span style='font-size:1.4rem;font-weight:700;color:#fff'>Portfolio Analysis</span>  "
        f"<span style='color:#9aa0a6;font-size:0.78rem'>{len(stock_results)} securities  ·  {period}  ·  "
        f"F/T weights: {fundamental_weight}/{technical_weight}%</span></div>",
        unsafe_allow_html=True,
    )

    ranked = sorted(stock_results.items(), key=lambda x: x[1]["recommendation"].overall_score, reverse=True)
    medals = {0: "🥇", 1: "🥈", 2: "🥉"}

    # Side-by-side cards — up to 4 per row
    cols_per_row = min(len(ranked), 4)
    rows = [ranked[i:i+cols_per_row] for i in range(0, len(ranked), cols_per_row)]

    for row in rows:
        cols = st.columns(len(row))
        for col_idx, (ticker, data) in enumerate(row):
            rec = data["recommendation"]
            ci  = data["company_info"]
            fd  = data.get("fund_data", {})
            vc  = rec.score_color if hasattr(rec, "score_color") else "#888"
            rank_idx = ranked.index((ticker, data))
            medal = medals.get(rank_idx, f"#{rank_idx+1}")

            # Score bar helper
            def _bar(label, score, width_px=90):
                pct = (score + 1) / 2 * 100
                clr = "#00C853" if score > 0.15 else "#FF1744" if score < -0.15 else "#FFD54F"
                return (
                    f"<div class='score-row'>"
                    f"<span class='score-label'>{label}</span>"
                    f"<div class='score-track'><div class='score-fill' style='width:{pct:.0f}%;background:{clr}'></div></div>"
                    f"<span class='score-val'>{score:+.2f}</span></div>"
                )

            pe   = fd.get("pe_trailing")
            roe  = fd.get("roe")
            rev  = fd.get("revenue_growth")
            marg = fd.get("net_margin")
            dcf  = data.get("dcf_result")
            mos_str = f"{dcf.margin_of_safety:+.0f}%" if dcf and dcf.margin_of_safety else "—"

            with cols[col_idx]:
                st.markdown(
                    f"<div class='rank-card'>"
                    f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem'>"
                    f"<span style='color:#9aa0a6;font-size:0.78rem'>{medal}</span>"
                    f"<span style='background:{vc}22;border:1px solid {vc}55;color:{vc};"
                    f"padding:0.15rem 0.5rem;border-radius:5px;font-size:0.72rem;font-weight:700'>"
                    f"{rec.recommendation}</span></div>"
                    f"<div style='font-weight:700;color:#fff;font-size:1rem;line-height:1.2'>{ticker}</div>"
                    f"<div style='color:#9aa0a6;font-size:0.75rem;margin-bottom:0.6rem'>{ci.get('name','')[:28]}</div>"
                    f"<div style='font-size:1.3rem;font-weight:600;color:#fff;margin-bottom:0.1rem'>"
                    f"${ci.get('price',0):.2f}</div>"
                    f"<div style='color:#9aa0a6;font-size:0.72rem;margin-bottom:0.7rem'>"
                    f"P/E {pe:.1f}" if pe else "P/E —"
                    f"  ·  ROE {roe*100:.1f}%" if roe else "  ·  ROE —"
                    f"  ·  DCF MoS {mos_str}</div>"
                    f"{_bar('Fundamental', rec.fundamental.overall_score)}"
                    f"{_bar('Technical', rec.technical.overall_score)}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    st.divider()

    # ---- Comparison dashboard tabs ----
    tab_rankings, tab_compare, tab_deep = st.tabs([
        "📋 Rankings & Scores",
        "📊 Comparison Charts",
        "🔍 Deep Dive",
    ])

    # ---- Rankings & Scores table ----
    with tab_rankings:
        rows = []
        for ticker, data in stock_results.items():
            ci = data["company_info"]
            fd = data["fund_data"]
            rec = data["recommendation"]
            rows.append({
                "Ticker": ticker,
                "Company": ci["name"],
                "Sector": ci["sector"],
                "Price": ci["price"],
                "Market Cap": ci["market_cap"],
                "Recommendation": rec.recommendation,
                "Overall Score": round(rec.overall_score, 3),
                "Fund. Score": round(rec.fundamental.overall_score, 3),
                "Tech. Score": round(rec.technical.overall_score, 3),
                "Confidence": rec.confidence,
                "P/E": fd.get("pe_trailing"),
                "PEG": fd.get("peg_ratio"),
                "ROE": fd.get("roe"),
                "Revenue Growth": fd.get("revenue_growth"),
                "Net Margin": fd.get("net_margin"),
                "Debt/Equity": fd.get("debt_to_equity"),
                "Dividend Yield": fd.get("dividend_yield"),
                "Beta": fd.get("beta"),
            })

        df_table = pd.DataFrame(rows)
        df_table = df_table.sort_values("Overall Score", ascending=False).reset_index(drop=True)
        df_table.index = df_table.index + 1
        df_table.index.name = "Rank"

        format_dict = {
            "Price": "${:.2f}",
            "Overall Score": "{:+.3f}",
            "Fund. Score": "{:+.3f}",
            "Tech. Score": "{:+.3f}",
        }

        def color_score(val):
            if pd.isna(val):
                return ""
            try:
                v = float(val)
                c = score_to_color(v)
                return f"color: {c}; font-weight: 600"
            except (ValueError, TypeError):
                return ""

        def format_market_cap(val):
            if pd.isna(val) or val is None:
                return "N/A"
            if val >= 1e12:
                return f"${val/1e12:.2f}T"
            if val >= 1e9:
                return f"${val/1e9:.1f}B"
            if val >= 1e6:
                return f"${val/1e6:.0f}M"
            return f"${val:,.0f}"

        display_df = df_table.copy()
        display_df["Market Cap"] = display_df["Market Cap"].apply(format_market_cap)
        display_df["Price"] = display_df["Price"].apply(lambda x: f"${x:.2f}" if x else "N/A")
        for col in ["ROE", "Revenue Growth", "Net Margin"]:
            display_df[col] = display_df[col].apply(lambda x: f"{x*100:.1f}%" if x is not None else "N/A")
        display_df["Dividend Yield"] = display_df["Dividend Yield"].apply(lambda x: f"{x*100:.2f}%" if x is not None else "—")
        display_df["P/E"] = display_df["P/E"].apply(lambda x: f"{x:.1f}" if x is not None else "N/A")
        display_df["PEG"] = display_df["PEG"].apply(lambda x: f"{x:.2f}" if x is not None else "N/A")
        display_df["Debt/Equity"] = display_df["Debt/Equity"].apply(lambda x: f"{x:.1f}" if x is not None else "N/A")
        display_df["Beta"] = display_df["Beta"].apply(lambda x: f"{x:.2f}" if x is not None else "N/A")

        st.dataframe(
            display_df.style.applymap(color_score, subset=["Overall Score", "Fund. Score", "Tech. Score"]),
            width="stretch",
            height=min(600, 60 + len(display_df) * 38),
        )

    # ---- Comparison charts ----
    with tab_compare:
        st.markdown("#### Score Comparison")
        _plotly_chart(create_comparison_bar(stock_results), width="stretch")

        st.markdown("#### Price Performance")
        _plotly_chart(create_normalized_price_chart(stock_results, period), width="stretch")

        st.markdown("#### Category Radar Overlay")
        _plotly_chart(create_multi_radar(stock_results), width="stretch")

        st.markdown("#### Key Metrics Comparison")
        metric_charts = [
            ("P/E Ratio (TTM)", "pe_trailing", ".1f"),
            ("Return on Equity", "roe", ".2%"),
            ("Revenue Growth", "revenue_growth", ".1%"),
            ("Net Margin", "net_margin", ".1%"),
            ("Debt to Equity", "debt_to_equity", ".1f"),
            ("PEG Ratio", "peg_ratio", ".2f"),
        ]
        chart_cols = st.columns(2)
        for i, (name, key, fmt) in enumerate(metric_charts):
            fig = create_metric_comparison_chart(stock_results, name, key, fmt)
            if fig:
                _plotly_chart(fig, width="stretch")

    # ---- Deep Dive ----
    with tab_deep:
        st.markdown("#### Select a stock for full analysis")
        selected = st.selectbox(
            "Stock",
            options=list(stock_results.keys()),
            format_func=lambda t: f"{t} — {stock_results[t]['company_info']['name']} "
                                  f"({stock_results[t]['recommendation'].recommendation})",
        )
        if selected:
            ci = stock_results[selected]["company_info"]
            st.markdown(f"### {ci['name']} ({selected})")
            st.caption(ci.get('sector_label') or f"{ci['sector']}  •  {ci['industry']}")
            render_stock_detail(selected, stock_results[selected])
else:
    # Portfolio owners land on the Cockpit (built on cheap layers so it loads
    # instantly). Falls back to the capability card when no PORTFOLIO_TICKERS.
    _showed_cockpit = False
    try:
        _showed_cockpit = render_portfolio_cockpit()
    except Exception:
        _showed_cockpit = False

    # Capability card — only when there's no portfolio to show a cockpit for.
    if not _showed_cockpit:
        st.markdown(
            "<div style='max-width:640px;margin:3rem auto 0 auto;text-align:center'>"
            "<div style='font-size:2.4rem;font-weight:700;color:#fff;margin-bottom:0.3rem'>"
            "Financial Analyst</div>"
            "<div style='font-size:0.9rem;color:#9aa0a6;letter-spacing:0.06em;text-transform:uppercase;"
            "margin-bottom:2.5rem'>Equity Research Platform</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        lc, mc, rc = st.columns([1, 2, 1])
        with mc:
            st.markdown(
                "<div style='background:rgba(15,17,30,0.8);border:1px solid rgba(255,255,255,0.07);"
                "border-radius:12px;padding:1.6rem 2rem'>"
                "<div style='font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;"
                "color:#9aa0a6;margin-bottom:1rem'>WHAT THIS TOOL COVERS</div>"
                "<div style='font-size:0.85rem;color:#b2b8be;line-height:1.9'>"
                "📊  Fundamental — valuation, margins, growth, financial health<br>"
                "📈  Technical — SMA/EMA, RSI, MACD, Bollinger, volume, ADX<br>"
                "📐  DCF — 3-stage intrinsic value + sensitivity table<br>"
                "🏆  Quality — Piotroski F, Altman Z, Beneish M scores<br>"
                "🏢  Peer Comps — percentile ranks vs sector<br>"
                "⚙️  Options — IV term rank, put/call ratio, max pain<br>"
                "🛡️  Risk — Sharpe, Sortino, Calmar, VaR, drawdown<br>"
                "🤖  AI — Claude-powered thesis, bull/bear case<br>"
                "📄  Export — full PDF research report"
                "</div>"
                "<div style='margin-top:1.2rem;padding-top:1rem;"
                "border-top:1px solid rgba(255,255,255,0.06);"
                "font-size:0.75rem;color:#333;text-align:center'>"
                "Enter a ticker in the sidebar and click Analyze"
                "</div></div>",
                unsafe_allow_html=True,
            )
