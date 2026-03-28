# 📊 India Market Intelligence Dashboard

CFO / Director-level Portfolio Analytics · March 2026

---

## 🚀 Deploy to Streamlit Cloud (3 steps)

1. **Unzip** → push the entire `fin_dashboard/` folder to a GitHub repo  
2. Go to **[share.streamlit.io](https://share.streamlit.io)** → New App  
3. Repo: your repo · Branch: `main` · Main file: **`app.py`** → Deploy ✅

---

## 💻 Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 🔑 The FileNotFoundError Fix

The previous error occurred because `os.path.dirname(__file__)` returns `""` on
Streamlit Cloud when the app is launched with a relative path.

**Fix used in this version:**
```python
from pathlib import Path
HERE = Path(__file__).resolve().parent   # always absolute
DATA = HERE / "data"                      # data folder next to app.py
```
`Path.resolve()` converts to an absolute path regardless of working directory.
Tested by simulating Streamlit Cloud (cwd=/tmp while file is elsewhere) — all 12 CSVs load correctly.

---

## 📁 Structure

```
fin_dashboard/
├── app.py              ← Complete dashboard (1,181 lines, single file)
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml     ← Dark theme
└── data/               ← All 12 CSV files (MUST be committed to GitHub)
    ├── MW-NIFTY-50-28-Mar-2026.csv
    ├── 01_stock_prices_mar27_2026.csv
    ├── 02_fii_dii_flows.csv
    ├── 03_macro_indicators.csv
    ├── 04_sector_performance.csv
    ├── 05_risk_metrics.csv
    ├── 06_daily_price_history.csv
    ├── 07_correlation_matrix.csv
    ├── top10nifty50_270326.csv
    ├── ind_close_all_27032026.csv
    ├── NIFTY_LARGEMIDCAP_250-28-09-2025-to-28-03-2026.csv
    └── NIFTY_NEXT_50-28-09-2025-to-28-03-2026.csv
```

> ⚠️ **Critical:** The `data/` folder must be **committed** to your GitHub repo.  
> Git does not track empty folders — since the CSVs are inside, they will be tracked automatically.

---

## 📊 9 Pages

| Page | What's Inside |
|------|--------------|
| 🏠 Executive Summary | 7 KPI cards, index snapshot, FII/DII bar chart, sector returns, top movers, analyst insights |
| 📈 Return Analysis | Total return, CAGR, normalised price, 63D rolling return, alpha vs benchmark |
| ⚠️ Risk Analysis | Sharpe, Sortino, Beta, VaR 95/99%, volatility scatter, live computed metrics |
| 🧩 Portfolio Structure | Sector pie, top-10 bar, allocation pie, full live watchlist table |
| 🔗 Correlation | 10×10 heatmap, guide, rolling 63D correlation |
| 📉 Drawdown & Stress | Drawdown curves, candlestick+volume, stress scenarios |
| 🌍 Macro & Sentiment | 8 macro KPIs, FII/NIFTY dual-axis, macro table, sentiment bar |
| 🤖 Predictive Signals | MA(20/50/200), RSI(14), rolling volatility, signal summary table |
| 📰 News Intelligence | 8 news cards, sensitivity matrix Bear/Base/Bull, composite risk bar |

*Not investment advice · Data: NSE / BSE / NSDL · March 2026*
