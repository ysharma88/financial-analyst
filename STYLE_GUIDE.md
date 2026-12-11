# Financial Analyst — UI Style Guide

Design reference for the Streamlit app. Values are extracted from the inline
`<style>` block and chart code in `app.py`. Base theme colors are now also
declared in `.streamlit/config.toml`.

The overall look is a **dark "research terminal"**: deep navy surfaces, cool-grey
text, a green→amber→red semantic scale for financial signals, and an indigo accent.

---

## Typography

A single typeface — **Inter** — carries the entire UI, loaded from Google Fonts
(weights 400 / 500 / 600 / 700) with a generic `sans-serif` fallback.

```css
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
```

> The webfont import stays in `app.py` because `config.toml` cannot load a
> Google Font; the native theme uses `font = "sans serif"` as the fallback.

Hierarchy is driven by small sizes plus uppercase + wide letter-spacing rather
than large type.

| Element | Size | Weight | Treatment |
|---|---|---|---|
| Ticker price | 2.0 rem | 700 | largest element |
| Ticker name | 1.6 rem | 700 | `#fff` |
| Metric value | 1.15 rem | 600 | — |
| Body / tabs | 0.80–0.85 rem | 400 | — |
| Ticker sub-label | 0.82 rem | — | `#9aa0a6` |
| Metric label | 0.72 rem | — | uppercase, `letter-spacing: 0.06em` |
| Section header (`.rpt-section`) | 0.68 rem | 700 | uppercase, `letter-spacing: 0.12em` |

Charts use Plotly's `plotly_dark` template default font (not overridden).

---

## Base & surface colors

| Role | Color | Notes |
|---|---|---|
| App canvas / sidebar | `#0d0f1a` | dark navy (`backgroundColor`) |
| Secondary surface | `#0f111e` | cards / inputs (`secondaryBackgroundColor`) |
| Card background | `rgba(15,17,30,0.8)` | metric cards, rank cards |
| Hairline border | `rgba(255,255,255,0.06–0.07)` | dividers, card edges |
| Chart background | `rgba(0,0,0,0)` | transparent over `plotly_dark` |

## Text colors

| Role | Color |
|---|---|
| Primary heading | `#fff` |
| Primary body | `#b2b8be` |
| Secondary | `#a6acb2`, `#9aa0a6` |
| Muted / shorthand | `#aaa`, `#ccc`, `#888` |
| Track / fill bg | `#333` |

## Accent

| Role | Color |
|---|---|
| Primary accent (chips, hover borders, progress) | `#667eea` (indigo) |
| Accent companions | `#9fa8da`, `#5C6BC0` |

---

## Semantic signal palette

The core of the system — a 5-step buy/sell/hold scale, used both as a score
gradient (`score_to_color`) and as discrete verdict colors.

| Meaning | Color | Score threshold |
|---|---|---|
| Strong Buy / up | `#00C853` | ≥ 0.30 |
| Buy | `#69F0AE` | ≥ 0.10 |
| Hold / neutral | `#FFD54F` | −0.10 … 0.10 |
| Sell | `#FF8A65` | ≥ −0.30 |
| Strong Sell / down | `#FF1744` | < −0.30 |

Secondary signal colors: `#FFA726` (orange warning), `#42A5F5` (blue, e.g. SMA lines).

---

## Chart series palette (`TICKER_COLORS`)

15-color categorical rotation for multi-ticker plots:

`#667eea` · `#42A5F5` · `#26a69a` · `#FFA726` · `#AB47BC` · `#ef5350` ·
`#66BB6A` · `#FF7043` · `#5C6BC0` · `#26C6DA` · `#FFCA28` · `#8D6E63` ·
`#78909C` · `#EC407A` · `#9CCC65`
