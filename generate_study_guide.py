#!/usr/bin/env python3
"""Generate Financial Analyst Study Guide PDF — clean single-column layout."""

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.colors import HexColor, white
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak, KeepTogether
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY, TA_RIGHT

OUTPUT = "/Users/yogesh.sharma/Documents/financial_analyst-main/Financial_Analyst_Study_Guide.pdf"

PAGE_W = A4[0]
L_MAR = 2 * cm
R_MAR = 2 * cm
CONTENT_W = PAGE_W - L_MAR - R_MAR   # ~17 cm usable width

C_NAVY   = HexColor("#0d1b2a")
C_BLUE   = HexColor("#1b4f72")
C_TEAL   = HexColor("#148f77")
C_RED    = HexColor("#c0392b")
C_ORANGE = HexColor("#d35400")
C_GOLD   = HexColor("#d4ac0d")
C_LIGHT  = HexColor("#f2f3f4")
C_PALE   = HexColor("#eaf4fb")
C_GREEN_L = HexColor("#d5f5e3")
C_RED_L   = HexColor("#fadbd8")
C_GOLD_L  = HexColor("#fef9e7")
C_GREY   = HexColor("#707b7c")
C_WHITE  = white
C_DARK   = HexColor("#1c2833")


# ── Styles ────────────────────────────────────────────────────────────────────
def S():
    base = getSampleStyleSheet()
    add = base.add

    add(ParagraphStyle("DocTitle",   fontName="Helvetica-Bold",  fontSize=28, textColor=C_WHITE,  leading=34, spaceAfter=4))
    add(ParagraphStyle("DocSub",     fontName="Helvetica",       fontSize=12, textColor=C_PALE,   leading=16, spaceAfter=0))
    add(ParagraphStyle("ChapNum",    fontName="Helvetica-Bold",  fontSize=11, textColor=C_TEAL,   leading=14, spaceAfter=2))
    add(ParagraphStyle("ChapTitle",  fontName="Helvetica-Bold",  fontSize=17, textColor=C_NAVY,   leading=22, spaceAfter=6, spaceBefore=4))
    add(ParagraphStyle("SecTitle",   fontName="Helvetica-Bold",  fontSize=12, textColor=C_BLUE,   leading=16, spaceAfter=4, spaceBefore=10))
    add(ParagraphStyle("Body",       fontName="Helvetica",       fontSize=9.5, textColor=C_DARK,  leading=15, spaceAfter=6, alignment=TA_JUSTIFY))
    add(ParagraphStyle("BodyL",      fontName="Helvetica",       fontSize=9.5, textColor=C_DARK,  leading=15, spaceAfter=4))
    add(ParagraphStyle("Bold",       fontName="Helvetica-Bold",  fontSize=9.5, textColor=C_DARK,  leading=15, spaceAfter=4))
    add(ParagraphStyle("Small",      fontName="Helvetica",       fontSize=8.5, textColor=C_GREY,  leading=13, spaceAfter=3))
    add(ParagraphStyle("TH",         fontName="Helvetica-Bold",  fontSize=8.5, textColor=C_WHITE, leading=12))
    add(ParagraphStyle("TD",         fontName="Helvetica",       fontSize=8.5, textColor=C_DARK,  leading=12, wordWrap='LTR'))
    add(ParagraphStyle("TDB",        fontName="Helvetica-Bold",  fontSize=8.5, textColor=C_DARK,  leading=12))
    add(ParagraphStyle("TDGreen",    fontName="Helvetica-Bold",  fontSize=8.5, textColor=C_TEAL,  leading=12))
    add(ParagraphStyle("TDRed",      fontName="Helvetica-Bold",  fontSize=8.5, textColor=C_RED,   leading=12))
    add(ParagraphStyle("TDOrange",   fontName="Helvetica-Bold",  fontSize=8.5, textColor=C_ORANGE,leading=12))
    add(ParagraphStyle("Callout",    fontName="Helvetica-Oblique",fontSize=9.5,textColor=C_BLUE,  leading=15, spaceAfter=6, leftIndent=12, rightIndent=12))
    add(ParagraphStyle("FooterStyle",fontName="Helvetica",       fontSize=7.5, textColor=C_GREY,  leading=10, alignment=TA_CENTER))
    add(ParagraphStyle("TocItem",    fontName="Helvetica",       fontSize=10,  textColor=C_DARK,  leading=16, leftIndent=8))
    add(ParagraphStyle("TocCh",      fontName="Helvetica-Bold",  fontSize=10,  textColor=C_BLUE,  leading=16))
    return base

styles = S()


# ── Helpers ───────────────────────────────────────────────────────────────────
def sp(h=0.2):
    return Spacer(1, h * cm)

def hr(color=C_TEAL, thickness=1):
    return HRFlowable(width="100%", thickness=thickness, color=color, spaceAfter=4, spaceBefore=4)

def p(text, style="Body"):
    return Paragraph(text, styles[style])

def callout(text):
    tbl = Table([[Paragraph(text, styles["Callout"])]], colWidths=[CONTENT_W])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0,0),(-1,-1), C_PALE),
        ("LINERIGHT",     (0,0),(0,-1), 3, C_TEAL),
        ("TOPPADDING",    (0,0),(-1,-1), 8),
        ("BOTTOMPADDING", (0,0),(-1,-1), 8),
        ("LEFTPADDING",   (0,0),(-1,-1), 12),
        ("RIGHTPADDING",  (0,0),(-1,-1), 10),
    ]))
    return tbl

def chapter_header(num, title):
    """Full-width dark header bar for each chapter."""
    inner = Table([
        [Paragraph(f"Chapter {num}", styles["ChapNum"]),
         Paragraph(title, styles["ChapTitle"])],
    ], colWidths=[2.8*cm, CONTENT_W - 2.8*cm])
    inner.setStyle(TableStyle([
        ("VALIGN",        (0,0),(-1,-1), "MIDDLE"),
        ("TOPPADDING",    (0,0),(-1,-1), 0),
        ("BOTTOMPADDING", (0,0),(-1,-1), 0),
        ("LEFTPADDING",   (0,0),(-1,-1), 0),
        ("RIGHTPADDING",  (0,0),(-1,-1), 0),
    ]))
    outer = Table([[inner]], colWidths=[CONTENT_W])
    outer.setStyle(TableStyle([
        ("BACKGROUND",    (0,0),(-1,-1), C_LIGHT),
        ("LINEBELOW",     (0,0),(-1,-1), 2.5, C_TEAL),
        ("TOPPADDING",    (0,0),(-1,-1), 10),
        ("BOTTOMPADDING", (0,0),(-1,-1), 10),
        ("LEFTPADDING",   (0,0),(-1,-1), 12),
        ("RIGHTPADDING",  (0,0),(-1,-1), 8),
    ]))
    return outer

def sec(title):
    return p(title, "SecTitle")

def make_table(rows, col_widths, header_row=True, row_colors=None):
    """
    Build a clean table. rows = list of lists (strings or Paragraphs).
    Strings auto-wrapped in TD paragraphs.
    """
    s = styles
    def wrap(cell, is_header):
        if isinstance(cell, str):
            return Paragraph(cell, s["TH"] if is_header else s["TD"])
        return cell

    wrapped = []
    for i, row in enumerate(rows):
        wrapped.append([wrap(cell, header_row and i == 0) for cell in row])

    tbl = Table(wrapped, colWidths=col_widths, repeatRows=1 if header_row else 0)

    ts = [
        ("FONTSIZE",      (0,0),(-1,-1), 8.5),
        ("TOPPADDING",    (0,0),(-1,-1), 5),
        ("BOTTOMPADDING", (0,0),(-1,-1), 5),
        ("LEFTPADDING",   (0,0),(-1,-1), 7),
        ("RIGHTPADDING",  (0,0),(-1,-1), 7),
        ("VALIGN",        (0,0),(-1,-1), "TOP"),
        ("GRID",          (0,0),(-1,-1), 0.4, C_GREY),
        ("ROWBACKGROUNDS",(0,1),(-1,-1), [C_WHITE, C_LIGHT]),
    ]
    if header_row:
        ts += [
            ("BACKGROUND",  (0,0),(-1,0), C_NAVY),
            ("TEXTCOLOR",   (0,0),(-1,0), C_WHITE),
            ("FONTNAME",    (0,0),(-1,0), "Helvetica-Bold"),
        ]
    if row_colors:
        for idx, color in row_colors.items():
            ts.append(("BACKGROUND", (0, idx),(-1, idx), color))

    tbl.setStyle(TableStyle(ts))
    return tbl

def score_badge(text, color):
    t = Table([[Paragraph(text, ParagraphStyle("b", fontName="Helvetica-Bold",
               fontSize=8, textColor=C_WHITE, leading=10))]],
              colWidths=[2.2*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(-1,-1), color),
        ("TOPPADDING", (0,0),(-1,-1), 3),
        ("BOTTOMPADDING",(0,0),(-1,-1), 3),
        ("LEFTPADDING", (0,0),(-1,-1), 6),
        ("ALIGN",      (0,0),(-1,-1), "CENTER"),
        ("ROUNDEDCORNERS", [4]),
    ]))
    return t


# ── COVER ─────────────────────────────────────────────────────────────────────
def cover(story):
    cover_tbl = Table([[
        Paragraph("Financial Analyst", styles["DocTitle"]),
        Paragraph("Study Guide", styles["DocTitle"]),
    ], [
        Paragraph("Complete reference for every metric, score, and signal", styles["DocSub"]),
        Paragraph("", styles["DocSub"]),
    ]], colWidths=[CONTENT_W * 0.6, CONTENT_W * 0.4])

    banner = Table([[cover_tbl]], colWidths=[CONTENT_W])
    banner.setStyle(TableStyle([
        ("BACKGROUND",    (0,0),(-1,-1), C_NAVY),
        ("TOPPADDING",    (0,0),(-1,-1), 30),
        ("BOTTOMPADDING", (0,0),(-1,-1), 30),
        ("LEFTPADDING",   (0,0),(-1,-1), 20),
        ("RIGHTPADDING",  (0,0),(-1,-1), 20),
    ]))
    story.append(banner)
    story.append(sp(0.5))
    story.append(callout(
        "This guide is written for someone who is new to financial analysis. "
        "Each chapter explains not just WHAT a metric is, but WHY it matters and "
        "HOW to act on it. Read it once end-to-end, then use it as a quick reference."
    ))
    story.append(sp(0.3))
    story.append(p("Contents", "ChapTitle"))
    story.append(hr())

    toc = [
        ("1", "How the System Works — The 7-Pillar Framework"),
        ("2", "The Composite Score — Your Single-Number Verdict"),
        ("3", "Fundamental Analysis — Is the Business Good?"),
        ("4", "Technical Analysis — What Is the Price Doing?"),
        ("5", "Quality Scores — Piotroski · Altman · Beneish"),
        ("6", "DCF Valuation — Intrinsic Value & Margin of Safety"),
        ("7", "Options Signals — What Are Traders Betting?"),
        ("8", "Peer Comparables — How Does It Stack Up?"),
        ("9", "Governance & Risk — Hidden Dangers"),
        ("10", "Macro & Sector Analysis — The Big Picture"),
        ("11", "News Sentiment — Reading the Crowd"),
        ("12", "Support & Resistance — Where to Buy and Sell"),
        ("13", "Portfolio Management — Position Sizing & Stop-Loss"),
        ("14", "Earnings Watch — Trading the Print"),
        ("15", "Quick Reference — All Thresholds on One Page"),
    ]
    for num, title in toc:
        row = Table([[
            Paragraph(num, styles["TocCh"]),
            Paragraph(title, styles["TocItem"]),
        ]], colWidths=[0.8*cm, CONTENT_W - 0.8*cm])
        row.setStyle(TableStyle([
            ("VALIGN",        (0,0),(-1,-1), "MIDDLE"),
            ("TOPPADDING",    (0,0),(-1,-1), 3),
            ("BOTTOMPADDING", (0,0),(-1,-1), 3),
            ("LEFTPADDING",   (0,0),(-1,-1), 0),
            ("RIGHTPADDING",  (0,0),(-1,-1), 0),
            ("LINEBELOW",     (0,0),(-1,-1), 0.3, C_GREY),
        ]))
        story.append(row)
    story.append(PageBreak())


# ── CH 1: 7-PILLAR FRAMEWORK ──────────────────────────────────────────────────
def ch1(story):
    story.append(chapter_header("1", "How the System Works — The 7-Pillar Framework"))
    story.append(sp(0.3))
    story.append(p(
        "Every stock analysis in this system combines <b>seven independent perspectives</b>. "
        "Think of each as a specialist giving their opinion before you make a decision. "
        "The final verdict is only issued when the specialists are examined together — "
        "no single number can tell the whole story."
    ))
    story.append(callout(
        "Mental model: You are getting a second, third, and fourth opinion before "
        "committing your money. If 6 out of 7 specialists agree — you act with confidence. "
        "If they disagree — you wait."
    ))
    story.append(sp(0.2))
    story.append(sec("The 7 Pillars"))

    W = CONTENT_W
    rows = [
        ["Pillar", "What It Measures", "The Question It Answers"],
        ["Fundamental", "Revenue, margins, ROIC, P/E, debt", "Is this a good business making real money?"],
        ["Technical", "Price trends, moving averages, volume", "What is the market currently doing with the stock?"],
        ["Macro", "GDP, interest rates, inflation", "Is the economy helping or hurting right now?"],
        ["Sector", "Industry rotation, peer momentum", "Is money flowing into or out of this industry?"],
        ["Sentiment", "News headlines, analyst upgrades", "What do professionals and the crowd think today?"],
        ["Governance", "Board quality, earnings track record", "Is management trustworthy and on your side?"],
        ["Risk", "Volatility, drawdown, Sharpe ratio", "Is the return worth the risk being taken?"],
    ]
    story.append(make_table(rows, [3.2*cm, 6.5*cm, 7.3*cm]))
    story.append(sp(0.2))
    story.append(p(
        "Each pillar produces a score roughly between <b>−1.0 and +1.0</b>. "
        "These are weighted and combined into the <b>Composite Score</b> — explained next chapter. "
        "A pillar that shows BULLISH pulls the composite up. BEARISH pulls it down. "
        "NEUTRAL contributes nothing in either direction."
    ))
    story.append(PageBreak())


# ── CH 2: COMPOSITE SCORE ─────────────────────────────────────────────────────
def ch2(story):
    story.append(chapter_header("2", "The Composite Score — Your Single-Number Verdict"))
    story.append(sp(0.3))
    story.append(p(
        "The Composite Score is the <b>first number you look at</b>. It summarises "
        "all 7 pillars into a single verdict between −1.0 and +1.0. "
        "Positive = more bullish signals. Negative = more bearish."
    ))
    story.append(sp(0.2))
    story.append(sec("Score → Action Table"))

    W = CONTENT_W
    c1, c2, c3, c4 = 3*cm, 3*cm, 5.5*cm, 5.5*cm
    rows = [
        ["Score Range", "Verdict", "What It Means", "What You Do"],
        ["≥ +0.45",           "STRONG BUY",  "Almost all pillars bullish — rare, high conviction", "Enter aggressively at aggressive entry price"],
        ["+0.18 to +0.44",   "BUY",          "More positive signals than negative", "Enter at patient entry, set stop-loss immediately"],
        ["−0.17 to +0.17",   "HOLD",         "Mixed signals — no clear edge either way", "Hold if already owned. No fresh capital."],
        ["−0.18 to −0.44",   "SELL",         "More negative than positive signals", "Reduce position size or exit entirely"],
        ["≤ −0.45",           "STRONG SELL",  "Most pillars bearish — act quickly", "Exit immediately, protect capital"],
    ]
    tbl = make_table(rows, [c1, c2, c3, c4],
        row_colors={1: C_GREEN_L, 2: C_GREEN_L, 4: C_RED_L, 5: C_RED_L})
    story.append(tbl)
    story.append(sp(0.3))

    story.append(sec("Confidence Levels"))
    story.append(p(
        "Every verdict also carries a <b>confidence level</b>: HIGH, MEDIUM, or LOW. "
        "This tells you how much the 7 pillars agree with each other."
    ))
    conf_rows = [
        ["Confidence", "What It Means", "Real-World Implication"],
        ["HIGH",   "Multiple pillars strongly agree on direction", "Act with full position size"],
        ["MEDIUM", "General agreement but some conflicting signals", "Act with reduced position, wider stop"],
        ["LOW",    "Signals are mixed — the score could flip with one event", "Wait for confirmation, tiny position only"],
    ]
    story.append(make_table(conf_rows, [2.5*cm, 7*cm, 7.5*cm]))
    story.append(sp(0.2))
    story.append(callout(
        "A STRONG BUY at LOW confidence is riskier than a BUY at HIGH confidence. "
        "Always read score and confidence together."
    ))
    story.append(sp(0.3))
    story.append(sec("Real Examples From Your Portfolio"))
    ex_rows = [
        ["Ticker", "Score", "Verdict", "Confidence", "Why"],
        ["TSM",  "+0.354", "BUY",       "HIGH",   "Piotroski 9/9, ROIC>WACC, technical BUY — all pillars align"],
        ["AAPL", "+0.153", "HOLD",      "MEDIUM", "Best fundamental score but technical weak — mixed"],
        ["TSLA", "−0.155", "HOLD",      "LOW",    "Tech signal decent but DCF massively overvalued"],
        ["NKE",  "−0.210", "SELL",      "MEDIUM", "Revenue flat, earnings −35%, technical downtrend"],
    ]
    story.append(make_table(ex_rows, [2*cm, 2*cm, 2.5*cm, 2.5*cm, 9*cm]))
    story.append(PageBreak())


# ── CH 3: FUNDAMENTAL ANALYSIS ────────────────────────────────────────────────
def ch3(story):
    story.append(chapter_header("3", "Fundamental Analysis — Is the Business Good?"))
    story.append(sp(0.3))
    story.append(p(
        "Fundamentals tell you about the <b>quality of the business itself</b> — not the "
        "stock price, but the underlying company. A great business at the wrong price is "
        "a bad investment. A mediocre business at a cheap price can also be a bad investment. "
        "These metrics help you evaluate both dimensions."
    ))

    story.append(sec("3.1  Valuation Multiples — Cheap or Expensive?"))
    story.append(p(
        "These ratios compare the stock price to the financial output of the business. "
        "They answer: <i>how much are you paying for each dollar of earnings, revenue, or assets?</i>"
    ))
    val_rows = [
        ["Metric", "Simple Meaning", "Good Range", "Red Flag"],
        ["P/E Trailing",  "Price ÷ last 12 months earnings per share",       "15–25x for mature companies",       "Above 50x without fast growth"],
        ["P/E Forward",   "Price ÷ next 12 months expected EPS",              "More useful than trailing",         "Above 35x for slow-growth stocks"],
        ["PEG Ratio",     "Forward P/E ÷ earnings growth rate",               "Below 1.0 = potentially cheap",     "Above 2.0 = likely overvalued"],
        ["P/B Ratio",     "Price ÷ book value (net assets) per share",        "1–3x for most stocks",              "Above 10x without strong ROE"],
        ["P/S Ratio",     "Price ÷ revenue per share",                        "Below 5x is reasonable",            "Above 20x is very expensive"],
        ["EV/EBITDA",     "Enterprise value ÷ operating profit + depreciation","10–20x is normal",                 "Above 30x is premium territory"],
    ]
    story.append(make_table(val_rows, [2.5*cm, 5.5*cm, 4.5*cm, 4.5*cm]))
    story.append(sp(0.2))

    story.append(sec("3.2  Profitability Margins — How Much Does It Keep?"))
    story.append(p(
        "Every dollar of revenue passes through multiple cost layers before becoming profit. "
        "Margins show how efficiently the company converts sales into actual money."
    ))
    margin_rows = [
        ["Margin", "What Gets Subtracted", "World-Class Example"],
        ["Gross Margin",     "Cost of making the product (raw materials, manufacturing)",  "NVDA: 75%  |  AAPL: 46%  |  NKE: 40%"],
        ["Operating Margin", "Gross profit minus running the business (salaries, rent, R&D)", "META: 40%  |  MSFT: 46%  |  AMZN: 11%"],
        ["Net Margin",       "Operating profit minus interest and taxes — the final take",    "GOOGL: 29%  |  MSFT: 39%  |  TSLA: 4%"],
    ]
    story.append(make_table(margin_rows, [3.2*cm, 7.3*cm, 6.5*cm]))
    story.append(sp(0.2))

    story.append(sec("3.3  ROIC vs WACC — The Most Important Metric"))
    story.append(callout(
        "ROIC = Return on Invested Capital. How much profit does the business earn "
        "on every dollar invested in it?\n\n"
        "WACC = Weighted Average Cost of Capital. What does it cost to run and fund the business?\n\n"
        "Rule: If ROIC > WACC → the company is CREATING value for you.\n"
        "      If ROIC < WACC → the company is DESTROYING value, even if it looks profitable."
    ))
    roic_rows = [
        ["Example", "ROIC", "WACC", "Spread", "Verdict"],
        ["NVDA",  "72.6%", "16.7%", "+55.9%", "Exceptional — every dollar invested earns 73 cents profit"],
        ["AAPL",  "65.1%", "10.1%", "+55.0%", "World-class capital efficiency"],
        ["MSFT",  "26.9%", "10.0%", "+16.9%", "Very strong — durable competitive advantage"],
        ["BABA",  "10.3%",  "5.0%", "+5.3%",  "Marginally positive — barely creating value"],
        ["INTC",   "1.3%", "15.4%", "−14.1%", "Destroying value — avoid until turnaround proven"],
    ]
    story.append(make_table(roic_rows, [2.5*cm, 2.5*cm, 2.5*cm, 2.5*cm, 8*cm],
        row_colors={1: C_GREEN_L, 2: C_GREEN_L, 3: C_GREEN_L, 5: C_RED_L}))
    story.append(sp(0.2))

    story.append(sec("3.4  Growth Metrics"))
    growth_rows = [
        ["Metric", "What It Measures", "Why It Matters"],
        ["Revenue Growth YoY",   "How fast sales are expanding year over year",     "Sustained 15%+ is excellent. Below 5% = stagnating."],
        ["Earnings Growth YoY",  "How fast profits are growing",                    "Should ideally outpace revenue growth (margins improving)."],
        ["EPS vs Estimate",      "Actual earnings vs analyst consensus forecast",   "Beat = stock rises. Miss = stock falls. Consistent misses = red flag."],
        ["Earnings Surprise %",  "(Actual − Estimate) ÷ Estimate × 100",           "BABA missed 4 quarters in a row — management cannot forecast."],
    ]
    story.append(make_table(growth_rows, [3.5*cm, 6*cm, 7.5*cm]))
    story.append(PageBreak())


# ── CH 4: TECHNICAL ANALYSIS ─────────────────────────────────────────────────
def ch4(story):
    story.append(chapter_header("4", "Technical Analysis — What Is the Price Doing?"))
    story.append(sp(0.3))
    story.append(p(
        "Technical analysis completely ignores the company's business. It only looks at "
        "<b>price movements and trading volume</b> to predict future direction. "
        "The logic: price reflects all known information, and human behaviour creates "
        "repeatable patterns in charts."
    ))
    story.append(callout(
        "Analogy: Fundamentals tell you WHAT to buy. Technicals tell you WHEN to buy it. "
        "A great company entering a technical downtrend is still a bad entry — "
        "you'll lose money waiting for it to recover."
    ))

    story.append(sec("4.1  Moving Averages — Smoothing Out the Noise"))
    story.append(p(
        "A moving average takes the average price over a set number of days. "
        "This removes daily noise and shows the underlying trend direction."
    ))
    ma_rows = [
        ["Indicator", "What It Is", "Bullish Signal", "Bearish Signal"],
        ["SMA 50",      "Average of last 50 daily closes",         "Price trades ABOVE the 50d line",       "Price drops BELOW the 50d line"],
        ["SMA 200",     "Average of last 200 daily closes",        "Price trades ABOVE the 200d line",      "Price drops BELOW (Death Cross)"],
        ["Golden Cross","50d MA crosses above 200d MA",            "Strong long-term buy confirmation",     "—"],
        ["Death Cross", "50d MA crosses below 200d MA",            "—",                                     "Strong long-term sell warning"],
        ["EMA 12/26",   "Exponential MA — weights recent prices more", "EMA12 above EMA26",                "EMA12 crosses below EMA26"],
    ]
    story.append(make_table(ma_rows, [2.8*cm, 4.5*cm, 4.5*cm, 4.2*cm]))
    story.append(sp(0.2))

    story.append(sec("4.2  Momentum Indicators"))
    mom_rows = [
        ["Indicator", "Range", "What It Shows", "Bullish", "Bearish"],
        ["RSI",             "0–100", "Relative Strength — is it overbought or oversold?",     "RSI > 50 and rising",         "RSI < 50 and falling. <30 = oversold bounce possible"],
        ["MACD",            "Line chart", "Trend momentum — is acceleration increasing?",     "MACD line above signal line", "MACD crosses below signal line"],
        ["OBV",             "Running total", "Volume flow — is smart money buying or selling?","OBV rising with price",      "OBV falling as price rises (distribution)"],
        ["Bollinger Bands", "±2 std devs", "Price extremes relative to recent range",         "Price near lower band = oversold", "Price near upper band = overbought"],
    ]
    story.append(make_table(mom_rows, [2.3*cm, 2.2*cm, 4.5*cm, 3.8*cm, 4.2*cm]))
    story.append(sp(0.2))

    story.append(sec("4.3  Technical Score — What the System Calculates"))
    tech_rows = [
        ["Score", "Signal", "Meaning", "Action"],
        ["> +0.20",         "BUY",      "Uptrend confirmed, volume positive, momentum strong",  "Enter — trend is your friend"],
        ["+0.05 to +0.19",  "WEAK BUY", "More bullish signals than bearish",                    "Consider entry on pullback to support"],
        ["−0.05 to +0.04",  "NEUTRAL",  "Mixed — no clear edge",                                "Wait for clarity"],
        ["−0.19 to −0.06",  "CAUTION",  "Bearish signals emerging",                             "Don't add. Tighten stop-loss."],
        ["< −0.20",         "SELL",     "Downtrend confirmed, volume distributing",              "Exit or significantly reduce position"],
    ]
    story.append(make_table(tech_rows, [2.8*cm, 2.5*cm, 6*cm, 5.7*cm],
        row_colors={1: C_GREEN_L, 2: C_GREEN_L, 4: C_RED_L, 5: C_RED_L}))
    story.append(PageBreak())


# ── CH 5: QUALITY SCORES ─────────────────────────────────────────────────────
def ch5(story):
    story.append(chapter_header("5", "Quality Scores — Piotroski · Altman · Beneish"))
    story.append(sp(0.3))
    story.append(p(
        "These three scores are used by professional fund managers worldwide. "
        "They are <b>purely mathematical</b> — no human judgement, no forecasts. "
        "Each score answers a fundamentally different question about the company's health."
    ))

    story.append(sec("5.1  Piotroski F-Score (0–9) — Financial Health Report Card"))
    story.append(p(
        "Created by Stanford professor Joseph Piotroski. Awards 1 point for each of "
        "9 financial health tests being positive. High scores predict outperformance; "
        "low scores predict underperformance."
    ))
    pio_rows = [
        ["Score", "Label", "Meaning", "What To Do"],
        ["8–9", "STRONG",  "Passing nearly all financial health tests",       "Strong signal — buy or hold with confidence"],
        ["6–7", "GOOD",    "Mostly healthy, minor concerns",                  "Acceptable — monitor regularly"],
        ["4–5", "MIXED",   "Half positive, half negative — caution needed",   "Do more research before committing capital"],
        ["0–3", "WEAK",    "Multiple financial stress signals detected",       "Avoid or exit — distress warning"],
    ]
    story.append(make_table(pio_rows, [1.8*cm, 2.2*cm, 7*cm, 6*cm],
        row_colors={1: C_GREEN_L, 2: C_GREEN_L, 4: C_RED_L}))
    story.append(sp(0.2))
    story.append(p("<b>The 9 signals tested (1 point each):</b>"))
    tests = [
        "1. ROA positive (company is profitable on assets)",
        "2. Operating cash flow positive (real cash coming in)",
        "3. ROA improving year over year",
        "4. Cash flow > Net Income (earnings are backed by real cash, not accounting tricks)",
        "5. Long-term debt reducing (leverage improving)",
        "6. Current ratio improving (short-term liquidity getting better)",
        "7. No new shares issued (no dilution of your ownership)",
        "8. Gross margin improving (pricing power increasing)",
        "9. Asset turnover improving (using assets more efficiently)",
    ]
    for t in tests:
        story.append(p(f"  {t}", "BodyL"))
    story.append(sp(0.3))

    story.append(sec("5.2  Altman Z-Score — Bankruptcy Predictor"))
    story.append(p(
        "Edward Altman's 1968 model predicts whether a company will go bankrupt within 2 years. "
        "Combines 5 financial ratios into one number. Still one of the most accurate predictors "
        "after 50+ years."
    ))
    alt_rows = [
        ["Z-Score", "Zone", "Risk Level", "Meaning"],
        ["> 3.0",       "SAFE",    "Low",    "Financially sound — very unlikely to face bankruptcy"],
        ["1.81–2.99",   "GREY",    "Medium", "Some financial stress — watch closely, reduce position size"],
        ["< 1.81",      "DISTRESS","HIGH",   "Elevated bankruptcy risk within 2 years — extreme caution"],
    ]
    story.append(make_table(alt_rows, [2.5*cm, 2.5*cm, 2.5*cm, 9.5*cm],
        row_colors={1: C_GREEN_L, 2: C_GOLD_L, 3: C_RED_L}))
    story.append(sp(0.2))
    story.append(callout(
        "Portfolio note: BABA Z-Score = 1.79 (DISTRESS). TEAM = 2.84 (GREY). "
        "Both are real warnings — BABA has regulatory risk + earnings collapse. "
        "TEAM is GAAP-negative despite strong revenue growth. "
        "Note: Z-Score is less reliable for financial companies like IBKR."
    ))
    story.append(sp(0.3))

    story.append(sec("5.3  Beneish M-Score — Earnings Manipulation Detector"))
    story.append(p(
        "Developed by Mesod Beneish in 1999. Detects whether management may be "
        "manipulating earnings through accounting tricks. <b>Famously would have "
        "flagged Enron before its collapse.</b>"
    ))
    ben_rows = [
        ["M-Score", "Flag", "Meaning"],
        ["Below −1.78", "✓ CLEAN",         "Earnings appear genuine — no manipulation signals"],
        ["Above −1.78", "⚠ REVIEW NEEDED", "Possible earnings manipulation — investigate before investing"],
    ]
    story.append(make_table(ben_rows, [3*cm, 3.5*cm, 10.5*cm],
        row_colors={1: C_GREEN_L, 2: C_RED_L}))
    story.append(PageBreak())


# ── CH 6: DCF ────────────────────────────────────────────────────────────────
def ch6(story):
    story.append(chapter_header("6", "DCF Valuation — Intrinsic Value & Margin of Safety"))
    story.append(sp(0.3))
    story.append(callout(
        "The core question DCF answers:\n\n"
        "\"If I owned this entire company and collected every dollar of cash it will "
        "ever generate — what is that total stream of future cash worth in today's money?\"\n\n"
        "That answer is the Intrinsic Value."
    ))

    story.append(sec("6.1  Free Cash Flow — The Starting Point"))
    story.append(p(
        "<b>FCF = Operating Cash Flow − Capital Expenditure</b>"
    ))
    story.append(p(
        "FCF is the real cash the business generates after paying for everything to keep running. "
        "It is the most honest profitability number — harder to manipulate than reported earnings "
        "because cash in the bank is real, accounting entries are not."
    ))
    story.append(sp(0.2))

    story.append(sec("6.2  The 3-Stage Growth Model"))
    stage_rows = [
        ["Stage", "Years", "Growth Rate Used", "Logic"],
        ["Stage 1", "Years 1–5",   "Recent revenue + earnings growth blend (max 40%)", "Company is still in high-growth phase"],
        ["Stage 2", "Years 6–10",  "Half of Stage 1 rate",                             "Growth slows as company matures and competition increases"],
        ["Terminal","Year 10+",    "3% forever",                                        "Long-term GDP growth — the business keeps going but normalises"],
    ]
    story.append(make_table(stage_rows, [2.2*cm, 2.2*cm, 6*cm, 6.6*cm]))
    story.append(sp(0.2))

    story.append(sec("6.3  WACC — The Discount Rate"))
    story.append(p(
        "A dollar in 10 years is worth less than a dollar today because of inflation, "
        "risk, and opportunity cost. WACC (Weighted Average Cost of Capital) is the rate "
        "used to shrink future cash flows back to today's value."
    ))
    wacc_rows = [
        ["WACC Range", "Type of Company", "Example"],
        ["7–9%",   "Large, stable, low-risk blue chips",      "Berkshire Hathaway, consumer staples"],
        ["9–12%",  "Normal established companies",             "MSFT (10%), AAPL (10%), GOOGL (11%)"],
        ["12–17%", "Higher-risk growth or volatile stocks",    "NVDA (17%), ONON (16%), TSLA (14%)"],
        ["17%+",   "Very high-risk speculative companies",      "Early-stage, unprofitable startups"],
    ]
    story.append(make_table(wacc_rows, [2.5*cm, 6.5*cm, 8*cm]))
    story.append(sp(0.2))

    story.append(sec("6.4  Margin of Safety — Your Error Buffer"))
    story.append(p(
        "Margin of Safety = the gap between intrinsic value and what you pay. "
        "<b>The bigger the gap in your favour, the safer the investment.</b> "
        "You will never calculate intrinsic value perfectly. Margin of safety "
        "protects you when your assumptions are wrong."
    ))
    mos_rows = [
        ["Margin of Safety", "Label", "Plain English"],
        ["> +50%",          "Significantly Undervalued", "Paying 50 cents for a dollar — exceptional opportunity"],
        ["+10% to +50%",    "Moderately Undervalued",    "Good entry — room for error in your assumptions"],
        ["−10% to +10%",    "Fairly Valued",             "Paying roughly what it's worth — needs growth to deliver returns"],
        ["−10% to −30%",    "Moderately Overvalued",     "Paying a premium — needs perfect execution to justify"],
        ["Below −30%",      "Significantly Overvalued",  "Very expensive — one bad quarter can cause significant loss"],
    ]
    story.append(make_table(mos_rows, [3.5*cm, 4.5*cm, 9*cm],
        row_colors={1: C_GREEN_L, 2: C_GREEN_L, 4: C_RED_L, 5: C_RED_L}))
    story.append(sp(0.2))

    story.append(sec("6.5  Your Portfolio — DCF Reality Check"))
    port_rows = [
        ["Ticker", "Intrinsic Value", "Current Price", "Margin of Safety", "Read"],
        ["META",   "$1,819",  "$602",  "+67%", "Massive cushion — FCF machine priced cheaply relative to cash flow"],
        ["GOOGL",  "$1,074",  "$395",  "+63%", "Most undervalued in watchlist on pure cash flow basis"],
        ["NFLX",   "$151",    "$88",   "+42%", "Undervalued — strong FCF growth not yet in price"],
        ["MSFT",   "$338",    "$408",  "−17%", "Quality premium — investors paying for Azure AI future"],
        ["TSLA",   "$30",     "$435",  "−93%", "Priced entirely on future hope — needs robotaxi/energy to materialise"],
    ]
    story.append(make_table(port_rows, [2*cm, 3*cm, 2.8*cm, 3.2*cm, 6*cm],
        row_colors={1: C_GREEN_L, 2: C_GREEN_L, 3: C_GREEN_L, 5: C_RED_L}))
    story.append(sp(0.2))
    story.append(callout(
        "Important: DCF is a tool, not a crystal ball. For high-growth companies "
        "(ONON, TSLA, SHOP) that reinvest all cash, trailing FCF is low — making DCF "
        "produce a very low intrinsic value. This doesn't mean they're worthless. "
        "It means the market is pricing in future growth that hasn't happened yet. "
        "Always pair DCF with growth rates, Piotroski score, and analyst targets."
    ))
    story.append(PageBreak())


# ── CH 7: OPTIONS ─────────────────────────────────────────────────────────────
def ch7(story):
    story.append(chapter_header("7", "Options Signals — What Are Traders Betting?"))
    story.append(sp(0.3))
    story.append(p(
        "Options are contracts giving the right to buy (call) or sell (put) a stock at "
        "a fixed price. You don't need to trade options to use these signals — the options "
        "market reveals what sophisticated traders expect and how much uncertainty exists."
    ))

    story.append(sec("7.1  Implied Volatility (IV) — The Market's Fear Gauge"))
    story.append(p(
        "IV is the market's estimate of how much a stock will move in the future. "
        "<b>High IV = high uncertainty = expensive options.</b> "
        "It spikes before earnings, major events, and market crashes."
    ))
    iv_rows = [
        ["Metric", "What It Measures", "How to Read It"],
        ["IV Rank (0–100)",      "Where current IV sits vs its 52-week range",      "100 = most expensive options all year. Earnings eve is typically 80–100."],
        ["IV Percentile (0–100%)","% of past year IV was below current level",       "90th = only 10% of the time were options more expensive than today."],
        ["IV Premium",           "Current IV minus 30-day realised volatility",      "Positive = options overpriced vs actual moves. Option sellers have edge."],
        ["Realised Vol (30d)",   "What volatility HAS actually been over 30 days",   "Compare vs IV: if IV >> realised, options are expensive to buy."],
    ]
    story.append(make_table(iv_rows, [3.5*cm, 5.5*cm, 8*cm]))
    story.append(sp(0.2))

    story.append(sec("7.2  IV Crush — The Earnings Trap"))
    story.append(callout(
        "Before earnings: everyone buys options to bet on the move → IV spikes → options expensive.\n\n"
        "After earnings print: uncertainty is resolved → IV collapses instantly → this is IV CRUSH.\n\n"
        "Result: Even if the stock moves in your direction after earnings, the premium collapse "
        "can wipe out your option profit. ONON example: IV Rank 100/100 the night of earnings, "
        "Max Pain at $34 — exactly at the entry price."
    ))
    story.append(sp(0.2))

    story.append(sec("7.3  Put/Call Ratios — Which Way Is the Crowd Leaning?"))
    story.append(p("Calls = bullish bets. Puts = bearish bets. The ratio reveals crowd sentiment."))
    pc_rows = [
        ["Ratio", "Signal", "Meaning"],
        ["P/C OI > 1.2",    "Bearish",  "More put contracts open than calls — traders hedging or betting on decline"],
        ["P/C OI 0.7–1.0",  "Neutral",  "Roughly balanced — no strong directional bias from the crowd"],
        ["P/C OI < 0.7",    "Bullish",  "More call contracts — traders betting on upside"],
        ["P/C Vol > 1.5",   "Strongly Bearish", "Heavy put BUYING today — smart money buying downside protection urgently"],
    ]
    story.append(make_table(pc_rows, [2.8*cm, 3*cm, 11.2*cm],
        row_colors={1: C_RED_L, 2: C_GOLD_L, 3: C_GREEN_L}))
    story.append(sp(0.2))

    story.append(sec("7.4  Max Pain — The Gravity Price"))
    story.append(p(
        "Max Pain is the price where the maximum number of options expire worthless — "
        "meaning option buyers lose the most and market makers profit the most. "
        "Stock prices tend to drift toward max pain as expiration approaches "
        "because market makers hedge their books to push price there. "
        "<b>Use it as a gravity point, not a guarantee.</b>"
    ))
    story.append(PageBreak())


# ── CH 8: PEER COMPS ──────────────────────────────────────────────────────────
def ch8(story):
    story.append(chapter_header("8", "Peer Comparables — How Does It Stack Up?"))
    story.append(sp(0.3))
    story.append(p(
        "No metric means anything in isolation. A P/E of 25x is cheap for a fast-growing "
        "tech company but expensive for a slow retailer. Peer comparables benchmark "
        "the stock against its actual sector competitors."
    ))
    story.append(callout(
        "Example: ONON's Fwd P/E is 88th percentile in Consumer Cyclical — one of the "
        "most expensive in the sector. But Revenue Growth is 100th percentile — fastest grower. "
        "Conclusion: You are paying a premium specifically for growth leadership."
    ))

    story.append(sec("8.1  Percentile Ranks — Where Does It Sit Vs Peers?"))
    pct_rows = [
        ["Percentile", "For Valuation Metrics (P/E, EV/EBITDA)", "For Quality Metrics (ROE, Margins, Growth)"],
        ["90th–100th", "Most expensive stock in the sector",   "Best quality/growth in the sector — market leader"],
        ["50th–89th",  "Above-median valuation",               "Above-average quality — solid performer"],
        ["20th–49th",  "Below-median valuation — relatively cheap", "Below-average quality — investigate why"],
        ["0th–19th",   "Cheapest in sector — possible value trap",  "Weakest fundamentals — high caution"],
    ]
    story.append(make_table(pct_rows, [2.5*cm, 7.5*cm, 7*cm]))
    story.append(sp(0.2))

    story.append(sec("8.2  The Ideal Setup"))
    story.append(p(
        "The best opportunity: <b>low valuation percentile + high quality percentile</b>. "
        "You are buying a strong business cheaply relative to peers. "
        "The worst setup: high valuation + low quality — you are overpaying for a weak business."
    ))
    story.append(PageBreak())


# ── CH 9: GOVERNANCE & RISK ──────────────────────────────────────────────────
def ch9(story):
    story.append(chapter_header("9", "Governance & Risk — Hidden Dangers"))
    story.append(sp(0.3))
    story.append(p(
        "Great financials can be destroyed by bad management. Governance analysis looks "
        "for warning signs that the people running the company may not be acting "
        "in your interest as a shareholder."
    ))

    story.append(sec("9.1  Governance Red Flags"))
    gov_rows = [
        ["Severity", "Common Examples", "What It Means For You"],
        ["CRITICAL", "Missed earnings 4+ quarters in a row; CEO dumping shares near announcements; ISS concerns about board independence",
         "Management credibility destroyed or interests misaligned. Treat guidance with scepticism."],
        ["HIGH",     "Excessive share dilution; CEO pay 1000x+ median employee; no independent board oversight",
         "Shareholder interests not protected. Monitor closely and size position conservatively."],
        ["MEDIUM",   "Directors trading near announcement windows; audit committee concerns",
         "Possible insider activity. Monitor but don't panic — common in smaller companies."],
        ["LOW",      "Standard governance practices, no material issues",
         "Normal — no action required."],
    ]
    story.append(make_table(gov_rows, [2*cm, 6.5*cm, 8.5*cm],
        row_colors={1: C_RED_L, 2: C_RED_L, 3: C_GOLD_L}))
    story.append(sp(0.2))
    story.append(callout(
        "Portfolio note: Most of your tech holdings (META, MSFT, NVDA) have CRITICAL "
        "ISS governance flags. This is VERY COMMON for large-cap tech. It reflects things "
        "like Zuckerberg's dual-class share structure or Elon Musk's compensation — "
        "not fraud. Context matters enormously. Don't sell a great business "
        "because of an ISS flag alone."
    ))
    story.append(sp(0.3))

    story.append(sec("9.2  Risk Profile Metrics"))
    risk_rows = [
        ["Metric", "What It Measures", "Good", "Concern"],
        ["Max Drawdown",     "Largest peak-to-trough fall in stock history",       "< 40%",        "> 60% — very volatile stock, wide stops needed"],
        ["Sharpe Ratio",     "Return earned per unit of risk taken",               "> 1.0 is good", "< 0 — losing money on a risk-adjusted basis"],
        ["Annual Volatility","Standard deviation of daily returns × √252",         "< 25% = calm",  "> 50% = very volatile (ONON: 46%, TEAM: 60%)"],
        ["Beta",             "How much the stock moves relative to the S&P 500",   "0.5–1.0 = mild","Beta 2.0 = moves double the market — both ways"],
        ["ATR (14-day)",     "Average daily price range over 14 days in dollars",  "Context-dependent", "High ATR = you need wider stops to avoid noise"],
    ]
    story.append(make_table(risk_rows, [3*cm, 5*cm, 3.5*cm, 5.5*cm]))
    story.append(PageBreak())


# ── CH 10: MACRO & SECTOR ─────────────────────────────────────────────────────
def ch10(story):
    story.append(chapter_header("10", "Macro & Sector Analysis — The Big Picture"))
    story.append(sp(0.3))
    story.append(p(
        "Even the best stock in the best sector will struggle if the economy is in recession. "
        "Macro analysis ensures you are not swimming against the tide. "
        "Think of it as checking the weather forecast before planning a hike."
    ))

    story.append(sec("10.1  The Economic Cycle — Four Phases"))
    cycle_rows = [
        ["Phase", "GDP", "Interest Rates", "Best Sectors to Own", "Sectors to Reduce"],
        ["Expansion", "Rising",      "Low to rising",  "Technology, Consumer Discretionary, Industrials", "Utilities, Staples"],
        ["Peak",      "High, slowing","High",           "Energy, Materials, Financials",                   "Technology, Growth stocks"],
        ["Contraction","Falling",    "Falling",        "Utilities, Healthcare, Staples",                  "Consumer Discretionary, Tech"],
        ["Recovery",  "Low, rising", "Low",            "Financials, Industrials, Materials",              "Utilities, Staples"],
    ]
    story.append(make_table(cycle_rows, [2.5*cm, 2.2*cm, 3*cm, 5.3*cm, 4*cm]))
    story.append(sp(0.2))
    story.append(callout(
        "Current phase (May 2026): EXPANSION — GDP rising, employment strong, "
        "corporate earnings growing. This favours Technology, Consumer Discretionary, "
        "Industrials. Your portfolio (META, MSFT, NVDA, AAPL) is well-positioned."
    ))
    story.append(sp(0.2))

    story.append(sec("10.2  Sector Rotation — Follow the Money"))
    story.append(p(
        "Institutional money constantly rotates between sectors as conditions change. "
        "When Technology is up +1.3% and Utilities are up +0.9% on the same day — "
        "that is mixed. When Technology leads and Staples lag — growth money is flowing in. "
        "When Utilities and Staples lead — institutions are going defensive (warning sign)."
    ))
    story.append(PageBreak())


# ── CH 11: SENTIMENT ──────────────────────────────────────────────────────────
def ch11(story):
    story.append(chapter_header("11", "News Sentiment — Reading the Crowd"))
    story.append(sp(0.3))
    story.append(p(
        "News sentiment analysis counts bullish vs bearish headlines, analyst "
        "upgrades/downgrades, and news tone to produce a sentiment score. "
        "Sentiment can move stocks dramatically in the short term even when "
        "fundamentals haven't changed at all."
    ))
    sent_rows = [
        ["Score", "Signal", "Meaning", "Action"],
        ["+0.30 to +0.50", "STRONGLY BULLISH", "5+ bullish headlines, upgrades, positive surprises",       "Near-term catalyst — supports entry timing"],
        ["+0.10 to +0.29", "BULLISH",          "More positive than negative news flow",                    "Confirms thesis — hold or add"],
        ["−0.09 to +0.09", "NEUTRAL",          "Mixed or no significant news",                             "Neither adds nor subtracts from thesis"],
        ["−0.10 to −0.29", "BEARISH",          "More negative headlines, analyst downgrades",              "Re-examine thesis — tighten stop-loss"],
        ["−0.30 to −0.50", "STRONGLY BEARISH", "Major negative news, scandal, guidance cuts",              "Immediate review — consider full exit"],
    ]
    story.append(make_table(sent_rows, [3*cm, 3.5*cm, 5.5*cm, 5*cm],
        row_colors={1: C_GREEN_L, 2: C_GREEN_L, 4: C_RED_L, 5: C_RED_L}))
    story.append(sp(0.2))
    story.append(callout(
        "The most valuable sentiment signal is DIVERGENCE:\n\n"
        "• Sentiment very bullish but stock not going up → DISTRIBUTION (institutions selling into good news)\n"
        "• Sentiment very bearish but stock not going down → ACCUMULATION (smart money quietly buying)\n\n"
        "Both are early warning signals of a trend change."
    ))
    story.append(PageBreak())


# ── CH 12: SUPPORT & RESISTANCE ──────────────────────────────────────────────
def ch12(story):
    story.append(chapter_header("12", "Support & Resistance — Where to Buy and Sell"))
    story.append(sp(0.3))
    story.append(p(
        "Support and resistance levels are price zones where buying and selling "
        "historically concentrate. They are the most practical tool for deciding "
        "<b>exactly where</b> to place your buy order, stop-loss, and take-profit target."
    ))

    story.append(sec("12.1  Support Levels — Buy Zones"))
    story.append(p(
        "Support is a price level where buyers historically stepped in and overwhelmed sellers. "
        "Price tends to bounce at support. The closer your entry to support, "
        "the tighter your stop-loss can be — improving your risk/reward ratio."
    ))
    sup_rows = [
        ["Level", "Distance From Current", "Strategy"],
        ["S1 — First Support",  "Usually 2–5% below current",  "Aggressive entry zone — best for active traders accepting higher risk"],
        ["S2 — Second Support", "Usually 5–10% below",         "Patient entry — better price, more margin of safety"],
        ["S3 — Deep Support",   "10–20% below",                "Best value entry — only reached during corrections or bad earnings"],
        ["52-week Low",         "Historical floor",             "Last line of defence — a break below signals trend fully broken"],
    ]
    story.append(make_table(sup_rows, [3*cm, 4*cm, 10*cm]))
    story.append(sp(0.2))

    story.append(sec("12.2  Resistance Levels — Take-Profit Zones"))
    story.append(p(
        "Resistance is a price where sellers historically overwhelmed buyers. "
        "Use as take-profit targets. <b>Never buy right below strong resistance</b> — "
        "your upside is capped and the trade risk/reward is poor."
    ))
    story.append(sp(0.2))

    story.append(sec("12.3  Stop-Loss Methods"))
    stop_rows = [
        ["Method", "Placement", "Best Used When"],
        ["Fixed 2%",       "2% below your entry price",            "Low-volatility stocks — tight, disciplined risk control"],
        ["Fixed 5%",       "5% below entry price",                 "Medium-volatility stocks — standard for most positions"],
        ["ATR-based",      "1.5× ATR below entry",                 "All stocks — adapts automatically to actual daily volatility"],
        ["Below S1",       "Just below nearest support level",     "Technical traders — most logically placed stop"],
        ["20-day Low",     "Lowest price of last 20 trading days", "Trend-following — exit when short-term trend breaks"],
    ]
    story.append(make_table(stop_rows, [2.5*cm, 5*cm, 9.5*cm]))
    story.append(sp(0.2))

    story.append(sec("12.4  Risk/Reward Ratio — The Math of Profitable Trading"))
    story.append(p(
        "<b>R:R = (Target Price − Entry Price) ÷ (Entry Price − Stop-Loss Price)</b>"
    ))
    story.append(p(
        "Always calculate this BEFORE entering. The minimum acceptable ratio is 2:1 — "
        "you risk $1 to potentially make $2. Below 2:1, the math doesn't work in your favour "
        "even with a 60% win rate."
    ))
    rr_rows = [
        ["R:R Ratio", "You Risk $1 To Make...", "Min Win Rate to Break Even", "Verdict"],
        ["1:1",  "$1",  "50% — very hard to sustain",   "Avoid — insufficient edge"],
        ["2:1",  "$2",  "34% — achievable minimum",     "Acceptable — minimum threshold"],
        ["3:1",  "$3",  "25% — professional standard",  "Good — most setups should target this"],
        ["5:1+", "$5+", "17% — exceptional",            "Best — AMZN, UBER setups currently offer this"],
    ]
    story.append(make_table(rr_rows, [2*cm, 4*cm, 5.5*cm, 5.5*cm],
        row_colors={1: C_RED_L, 2: C_GOLD_L, 3: C_GREEN_L, 4: C_GREEN_L}))
    story.append(PageBreak())


# ── CH 13: PORTFOLIO MANAGEMENT ──────────────────────────────────────────────
def ch13(story):
    story.append(chapter_header("13", "Portfolio Management — Position Sizing & Stop-Loss"))
    story.append(sp(0.3))
    story.append(p(
        "Owning good stocks is only half the job. Managing the portfolio as a whole — "
        "how much to hold in each, when to trim, how to rebalance — is what separates "
        "consistent investors from lucky ones."
    ))

    story.append(sec("13.1  Target Weight System"))
    story.append(p(
        "The system assigns a target percentage of portfolio for each holding. "
        "When a stock runs up past its target, trim it back. When below target, consider adding."
    ))
    wt_rows = [
        ["Position Type", "Target Weight", "Rationale"],
        ["Core holding (MSFT, META)",    "15–25%", "High conviction anchor — proven, durable business"],
        ["Growth position (AAPL, NVDA)", "8–12%",  "High growth, higher risk — sized for upside"],
        ["Watchlist tracking (1 share)", "< 1%",   "Monitoring only — no real capital at risk"],
        ["Defensive (BRK-B)",            "5–7%",   "Portfolio ballast — reduces volatility in downturns"],
        ["Maximum single position",      "25%",    "Hard cap — above this, one bad stock ruins your year"],
    ]
    story.append(make_table(wt_rows, [4.5*cm, 3*cm, 9.5*cm]))
    story.append(sp(0.2))

    story.append(sec("13.2  1-Share Tracking Positions"))
    story.append(callout(
        "The system uses a 1-share position as a FREE watchlist tracker.\n\n"
        "Benefits: You receive broker earnings alerts. The stock appears in your portfolio view. "
        "The system runs analysis and shows BUY recommendations when the score is strong enough.\n\n"
        "Rule: The system SUPPRESSES all SELL signals for 1-share positions — there's nothing "
        "meaningful to sell. It only shows BUY/STRONG BUY when the score crosses the threshold, "
        "signalling to convert to a full position."
    ))
    story.append(sp(0.2))

    story.append(sec("13.3  Rebalance Simulation"))
    story.append(p(
        "The rebalance tool compares current weights to target weights and calculates "
        "exactly how many shares to buy or sell to reach the target. It runs in stages:"
    ))
    reb_rows = [
        ["Stage", "Action", "Timing"],
        ["Stage 1", "Sell overweight positions (META, TEAM, MSFT, NFLX) to free capital", "Execute this week"],
        ["Stage 2", "Buy underweight positions (AAPL, AMZN, GOOGL) after sells settle",   "After T+1 settlement"],
        ["Stage 3", "Buy NVDA at limit $211 entry price",                                  "After May 20 earnings print"],
    ]
    story.append(make_table(reb_rows, [2*cm, 9.5*cm, 5.5*cm]))
    story.append(PageBreak())


# ── CH 14: EARNINGS WATCH ─────────────────────────────────────────────────────
def ch14(story):
    story.append(chapter_header("14", "Earnings Watch — Trading the Print"))
    story.append(sp(0.3))
    story.append(p(
        "Earnings are the most important single event for any stock. Prices can move "
        "5–15% in minutes. The system automates the entire workflow — pre-earnings "
        "alert, post-print polling, automatic analysis, and Discord notification."
    ))

    story.append(sec("14.1  Automated Workflow"))
    ew_rows = [
        ["Time", "What Fires", "Purpose"],
        ["T − 10 min",  "Discord alert — earnings in 10 minutes",     "Ensures you are watching at the right moment"],
        ["T − 2 min",   "earnings_watch.py starts",                   "Begins polling price every 30 seconds"],
        ["T = Print",   "Earnings released",                          "First price movement captured immediately"],
        ["T + seconds", "On ±2.5% move → full analysis runs",        "Filters noise, fires on meaningful move"],
        ["T + minutes", "Discord alert with verdict + entry levels",  "Score, direction, S1/R1, stop-loss, action plan"],
    ]
    story.append(make_table(ew_rows, [2.5*cm, 5*cm, 9.5*cm]))
    story.append(sp(0.2))

    story.append(sec("14.2  Post-Earnings Action Framework"))
    action_rows = [
        ["Price Move", "Signal", "Action"],
        ["> +5%",          "Strong Beat",  "Enter on pullback to S1. Do NOT chase the open spike."],
        ["+2% to +5%",     "Beat",         "Watch for consolidation above current level before entering."],
        ["−2% to +2%",     "In-line",      "IV crush compresses options. Wait for direction confirmation — no rush."],
        ["−2% to −5%",     "Weak / Miss",  "Wait for named support to hold before buying the dip."],
        ["< −5%",          "Strong Miss",  "Do not enter. Wait for price to stabilise over 1–2 days minimum."],
    ]
    story.append(make_table(action_rows, [2.5*cm, 2.5*cm, 12*cm],
        row_colors={1: C_GREEN_L, 2: C_GREEN_L, 4: C_RED_L, 5: C_RED_L}))
    story.append(sp(0.2))

    story.append(sec("14.3  What Numbers to Watch in the Release"))
    num_rows = [
        ["Metric", "Beat Is Bullish", "Miss Is Bearish", "Importance"],
        ["EPS vs Estimate",     "EPS > consensus",       "EPS < consensus",       "★★★ Immediate market reaction"],
        ["Revenue vs Estimate", "Revenue > consensus",   "Revenue < consensus",   "★★★ Growth trajectory signal"],
        ["Gross Margin",        "Expanding year-on-year","Compressing YoY",       "★★★ Pricing power intact?"],
        ["Full-Year Guidance",  "Raised or maintained",  "Lowered or withdrawn",  "★★★★ Most important — future direction"],
        ["Forward EPS ests.",   "Analysts raise post-print","Analysts cut",       "★★ Determines future P/E multiple"],
    ]
    story.append(make_table(num_rows, [3.5*cm, 4*cm, 4*cm, 5.5*cm]))
    story.append(PageBreak())


# ── CH 15: QUICK REFERENCE ────────────────────────────────────────────────────
def ch15(story):
    story.append(chapter_header("15", "Quick Reference — All Thresholds on One Page"))
    story.append(sp(0.3))

    story.append(sec("Composite Score → Verdict"))
    cs_rows = [
        ["Score", "Verdict", "Action"],
        ["≥ +0.45",        "STRONG BUY",  "Enter aggressively at aggressive entry price"],
        ["+0.18 to +0.44", "BUY",         "Enter at patient entry price with stop-loss set"],
        ["−0.17 to +0.17", "HOLD",        "Hold only — no fresh capital"],
        ["−0.18 to −0.44", "SELL",        "Reduce or exit position"],
        ["≤ −0.45",        "STRONG SELL", "Exit immediately"],
    ]
    story.append(make_table(cs_rows, [3.5*cm, 3.5*cm, 10*cm],
        row_colors={1: C_GREEN_L, 2: C_GREEN_L, 4: C_RED_L, 5: C_RED_L}))
    story.append(sp(0.3))

    story.append(sec("Quality Scores at a Glance"))
    q_rows = [
        ["Score", "Green (Healthy)", "Yellow (Caution)", "Red (Warning)"],
        ["Piotroski F (0–9)",  "7–9 = Strong",         "4–6 = Mixed",             "0–3 = Weak / Stress"],
        ["Altman Z",           "> 3.0 = Safe Zone",     "1.81–2.99 = Grey Zone",   "< 1.81 = Distress Zone"],
        ["Beneish M",          "< −1.78 = Clean",       "Near −1.78 = Monitor",    "> −1.78 = Manipulation Risk"],
    ]
    story.append(make_table(q_rows, [3.8*cm, 4.4*cm, 4.4*cm, 4.4*cm],
        row_colors={1: None, 2: None, 3: None}))
    story.append(sp(0.3))

    story.append(sec("Key Fundamental Benchmarks"))
    fb_rows = [
        ["Metric",            "Strong",              "Acceptable",         "Weak"],
        ["Gross Margin",      "> 60% (software)",    "30–60%",             "< 20% (commodity)"],
        ["ROIC vs WACC",      "ROIC > WACC + 10%",   "ROIC > WACC",        "ROIC < WACC"],
        ["Revenue Growth",    "> 20% YoY",           "10–20% YoY",         "< 5% YoY"],
        ["Net Margin",        "> 20%",               "10–20%",             "< 5%"],
        ["EV/EBITDA",         "< 15x",               "15–25x",             "> 30x"],
        ["PEG Ratio",         "< 1.0",               "1.0–1.5",            "> 2.0"],
    ]
    story.append(make_table(fb_rows, [4*cm, 4.3*cm, 4.3*cm, 4.4*cm]))
    story.append(sp(0.3))

    story.append(sec("Watchlist Alert Triggers"))
    wl_rows = [
        ["Alert", "Trigger", "Action"],
        ["🟢 BUY TRIGGER",   "Price ≤ patient entry price",        "Run analysis. Prepare limit order."],
        ["🟡 APPROACHING",   "Price within 2% of patient entry",   "Watch closely. Review analysis."],
        ["⚠ STOP WARNING",   "Price within 2% of stop-loss",       "Be ready to sell. Check position now."],
        ["🚨 STOP BREACH",   "Price at or below stop-loss",        "Sell immediately. No hesitation."],
        ["📊 EARNINGS ALERT","10 min before earnings print",       "Watch Discord for post-print verdict."],
    ]
    story.append(make_table(wl_rows, [3.5*cm, 6*cm, 7.5*cm]))
    story.append(sp(0.3))

    story.append(sec("Options Signal Quick Read"))
    opt_rows = [
        ["Metric",             "Bullish Read",                       "Bearish Read"],
        ["IV Rank",            "< 30 — options cheap, calm market",  "> 80 — expensive, event risk, IV crush danger"],
        ["P/C OI Ratio",       "< 0.7 — more calls = bullish lean",  "> 1.2 — more puts = bearish lean"],
        ["Max Pain vs Price",  "Price well above max pain",          "Price at or below max pain (gravity pulls down)"],
        ["IV vs Realised Vol", "IV < Realised — options cheap",      "IV >> Realised — options expensive, seller's edge"],
    ]
    story.append(make_table(opt_rows, [3.5*cm, 6.5*cm, 7*cm]))

    story.append(sp(0.4))
    story.append(hr())
    story.append(p(
        "Financial Analyst Study Guide  ·  Generated May 2026  ·  "
        "7-Pillar Forensic Analysis Framework",
        "FooterStyle"
    ))


# ── BUILD ─────────────────────────────────────────────────────────────────────
def build():
    doc = SimpleDocTemplate(
        OUTPUT, pagesize=A4,
        leftMargin=L_MAR, rightMargin=R_MAR,
        topMargin=1.5*cm, bottomMargin=1.5*cm,
        title="Financial Analyst Study Guide",
        author="Financial Analyst System",
    )
    story = []
    cover(story)
    ch1(story);  story.append(PageBreak())
    ch2(story);  story.append(PageBreak())
    ch3(story);  story.append(PageBreak())
    ch4(story);  story.append(PageBreak())
    ch5(story);  story.append(PageBreak())
    ch6(story)
    ch7(story);  story.append(PageBreak())
    ch8(story)
    ch9(story)
    ch10(story); story.append(PageBreak())
    ch11(story)
    ch12(story)
    ch13(story)
    ch14(story)
    ch15(story)
    doc.build(story)
    print(f"✅  PDF saved → {OUTPUT}")


if __name__ == "__main__":
    build()
