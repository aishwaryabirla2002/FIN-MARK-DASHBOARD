"""
India Market Intelligence Dashboard — v3
CFO / Director-level Portfolio Analytics | March 2026

DEPLOYMENT: Streamlit Cloud + GitHub
Path fix: uses pathlib.Path(__file__).resolve().parent — guaranteed on all platforms.
"""

# ── stdlib ────────────────────────────────────────────────────────────────────
import warnings
import os
from pathlib import Path

# ── third-party (installed from requirements.txt) ────────────────────────────
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 1.  PAGE CONFIG  — MUST be first Streamlit call
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="India Market Intelligence | March 2026",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# 2.  BULLETPROOF PATH RESOLUTION
#     pathlib.Path(__file__).resolve() gives the absolute path of THIS script.
#     .parent gives the folder containing it.
#     Works locally, on Streamlit Cloud, Docker, anywhere.
# ─────────────────────────────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
DATA  = _HERE / "data"

def dp(filename: str) -> Path:
    """Return absolute Path to a file in the data/ folder."""
    return DATA / filename

# ─────────────────────────────────────────────────────────────────────────────
# 3.  CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── base ── */
[data-testid="stAppViewContainer"]{background:#0d1117;color:#e6edf3;}
[data-testid="stSidebar"]{background:#161b22;border-right:1px solid #30363d;}
[data-testid="stHeader"]{background:transparent;}
section[data-testid="stSidebar"] > div:first-child{padding-top:1rem;}
h1,h2,h3{color:#e6edf3 !important;font-family:'Segoe UI',sans-serif;}
p,li,label,.stMarkdown{color:#8b949e;font-family:'Segoe UI',sans-serif;}

/* ── KPI card ── */
.kcard{background:#161b22;border:1px solid #30363d;border-radius:10px;
       padding:14px 10px;text-align:center;margin:3px 0;}
.kl{font-size:10px;color:#8b949e;text-transform:uppercase;
    letter-spacing:1px;margin-bottom:4px;}
.kv{font-size:21px;font-weight:700;font-family:'Segoe UI',sans-serif;line-height:1.2;}
.ks{font-size:11px;margin-top:3px;}
.ku{color:#3fb950;} .kd{color:#f85149;} .kw{color:#e3b341;} .kn{color:#58a6ff;}

/* ── section header ── */
.sh{background:#161b22;border-left:4px solid #58a6ff;padding:9px 13px;
    border-radius:0 7px 7px 0;margin:16px 0 10px;}
.st2{font-size:14px;font-weight:700;color:#e6edf3;margin:0;}
.ss{font-size:11px;color:#8b949e;margin:2px 0 0;}

/* ── insight box ── */
.ibox{background:#1c2128;border:1px solid #30363d;border-radius:9px;
      padding:13px 15px;margin:7px 0;}
.ititle{font-size:11px;font-weight:700;text-transform:uppercase;
        letter-spacing:1px;margin-bottom:8px;}
.irow{font-size:12px;color:#8b949e;margin:5px 0;line-height:1.5;}
.irow strong{color:#e6edf3;}

/* ── news card ── */
.ncard{background:#161b22;border-left:4px solid;border-radius:8px;
       padding:12px 14px;margin:6px 0;}
.ntag{font-size:10px;font-weight:700;letter-spacing:1px;
      padding:2px 7px;border-radius:4px;display:inline-block;margin-bottom:5px;}
.nh{font-size:13px;font-weight:600;color:#e6edf3;margin:3px 0;}
.nm{font-size:11px;color:#8b949e;}
.nb{font-size:12px;color:#8b949e;line-height:1.55;margin-top:4px;}

/* ── badge ── */
.badge{display:inline-block;font-size:10px;font-weight:700;
       padding:2px 8px;border-radius:20px;}
.bx{background:#3d1f1f;color:#f85149;}
.bh{background:#2d2008;color:#e3b341;}
.bm{background:#1a2438;color:#58a6ff;}
.bl{background:#162217;color:#3fb950;}

/* ── misc ── */
div[data-testid="metric-container"]{background:#161b22;
  border:1px solid #30363d;border-radius:10px;padding:12px;}
.stTabs [data-baseweb="tab"]{background:transparent;color:#8b949e;}
.stTabs [aria-selected="true"]{background:#161b22;color:#e6edf3 !important;
  border-top:2px solid #58a6ff;}
.stDataFrame{border:1px solid #30363d;border-radius:8px;}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# 4.  ANALYTICS HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def cagr(s: pd.Series, n: int = 252) -> float:
    s = s.dropna()
    if len(s) < 2 or s.iloc[0] == 0:
        return np.nan
    return float((s.iloc[-1] / s.iloc[0]) ** (n / len(s)) - 1)

def sharpe(ret: pd.Series, rf: float = 0.0525, n: int = 252) -> float:
    r = ret.dropna()
    if len(r) < 10:
        return np.nan
    rf_d = (1 + rf) ** (1 / n) - 1
    ex = r - rf_d
    return float(ex.mean() / ex.std() * np.sqrt(n)) if ex.std() != 0 else np.nan

def sortino(ret: pd.Series, rf: float = 0.0525, n: int = 252) -> float:
    r = ret.dropna()
    if len(r) < 10:
        return np.nan
    rf_d = (1 + rf) ** (1 / n) - 1
    dn = r[r < 0].std()
    return float((r.mean() - rf_d) / dn * np.sqrt(n)) if dn != 0 else np.nan

def maxdd(s: pd.Series) -> float:
    s = s.dropna()
    if len(s) < 2:
        return np.nan
    return float(((s - s.cummax()) / s.cummax()).min())

def var95(ret: pd.Series) -> float:
    r = ret.dropna()
    return float(np.percentile(r, 5)) if len(r) > 10 else np.nan

def beta(sr: pd.Series, mr: pd.Series) -> float:
    df = pd.concat([sr, mr], axis=1).dropna()
    if len(df) < 10:
        return np.nan
    try:
        c = np.cov(df.values.T)
        return float(c[0, 1] / c[1, 1]) if c[1, 1] != 0 else np.nan
    except Exception:
        return np.nan

def dd_series(s: pd.Series) -> pd.Series:
    s = s.dropna()
    return (s - s.cummax()) / s.cummax() * 100

def rsi(s: pd.Series, w: int = 14) -> pd.Series:
    d = s.diff()
    g = d.clip(lower=0).rolling(w).mean()
    l = (-d.clip(upper=0)).rolling(w).mean()
    rs = g / l.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

# ─────────────────────────────────────────────────────────────────────────────
# 5.  PLOTLY DEFAULTS & COLOR PALETTE
# ─────────────────────────────────────────────────────────────────────────────
PL = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#8b949e", family="Segoe UI"),
    xaxis=dict(gridcolor="#21262d", zeroline=False, tickfont=dict(color="#8b949e")),
    yaxis=dict(gridcolor="#21262d", zeroline=False, tickfont=dict(color="#8b949e")),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#8b949e")),
    margin=dict(l=52, r=20, t=40, b=50),
)
C = ["#58a6ff","#3fb950","#e3b341","#f85149","#bc8cff",
     "#79c0ff","#ffa657","#d2a8ff","#56d364","#ff7b72"]

# ─────────────────────────────────────────────────────────────────────────────
# 6.  UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def kpi(lbl, val, sub="", cls="kn"):
    return (f'<div class="kcard"><div class="kl">{lbl}</div>'
            f'<div class="kv {cls}">{val}</div>'
            f'<div class="ks {cls}">{sub}</div></div>')

def sec(title, sub=""):
    return (f'<div class="sh"><p class="st2">{title}</p>'
            f'<p class="ss">{sub}</p></div>')

def ibox(title, rows, tc="#58a6ff", bc="#58a6ff"):
    inner = "".join(
        f'<div class="irow"><span style="color:{r[0]};margin-right:6px;">●</span>'
        f'{r[1]}</div>' for r in rows)
    return (f'<div class="ibox" style="border-left:4px solid {bc};">'
            f'<div class="ititle" style="color:{tc};">{title}</div>{inner}</div>')

def ncard(tag, col, headline, meta, body):
    return (f'<div class="ncard" style="border-left-color:{col};">'
            f'<span class="ntag" style="background:{col}22;color:{col};">{tag}</span>'
            f'<div class="nh">{headline}</div>'
            f'<div class="nm">{meta}</div>'
            f'<div class="nb">{body}</div></div>')

def badge(s):
    cls = {"EXTREME":"bx","HIGH":"bh","MEDIUM":"bm","LOW":"bl"}.get(s,"bm")
    return f'<span class="badge {cls}">{s}</span>'

def dir_html(d):
    c = "#3fb950" if d=="UP" else "#f85149" if d=="DOWN" else "#e3b341"
    return f'<span style="color:{c};font-weight:700;">{d}</span>'

def html_table(df, escape=False):
    return (df.to_html(index=False, escape=escape, border=0)
            .replace("<table",
                     '<table style="width:100%;border-collapse:collapse;'
                     'font-size:12px;color:#8b949e;"')
            .replace("<th>",
                     '<th style="padding:6px 9px;background:#161b22;color:#e6edf3;'
                     'font-size:11px;border-bottom:1px solid #30363d;text-align:left;">')
            .replace("<td>",
                     '<td style="padding:5px 9px;border-bottom:1px solid #21262d;">'))

# ─────────────────────────────────────────────────────────────────────────────
# 7.  DATA LOADING  (cached; paths via pathlib — 100 % portable)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading market data…")
def load_data() -> dict:
    # ── NIFTY 50 watchlist ────────────────────────────────────────────────────
    nw = pd.read_csv(str(dp("MW-NIFTY-50-28-Mar-2026.csv")))
    nw.columns = [c.strip().replace("\n","").strip() for c in nw.columns]
    nw = nw[nw["SYMBOL"].notna()].copy()
    nw = nw[~nw["SYMBOL"].astype(str).str.contains("NIFTY 50", na=False)].copy()
    for col in ["OPEN","HIGH","LOW","PREV. CLOSE","LTP","CHNG",
                "%CHNG","52W H","52W L","30 D   %CHNG","365 D   %CHNG"]:
        if col in nw.columns:
            nw[col] = pd.to_numeric(
                nw[col].astype(str).str.replace(",","").str.strip(), errors="coerce")
    nw = nw.dropna(subset=["LTP"]).reset_index(drop=True)
    nw["SYMBOL"] = nw["SYMBOL"].astype(str).str.strip()

    # ── Structured CSVs ───────────────────────────────────────────────────────
    stocks = pd.read_csv(str(dp("01_stock_prices_mar27_2026.csv")))
    fii    = pd.read_csv(str(dp("02_fii_dii_flows.csv")))
    macro  = pd.read_csv(str(dp("03_macro_indicators.csv")))
    sector = pd.read_csv(str(dp("04_sector_performance.csv")))
    risk   = pd.read_csv(str(dp("05_risk_metrics.csv")))

    # ── Price history ─────────────────────────────────────────────────────────
    hist = pd.read_csv(str(dp("06_daily_price_history.csv")))
    hist["Date"] = pd.to_datetime(hist["Date"], errors="coerce")
    hist = hist.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    # ── Correlation ───────────────────────────────────────────────────────────
    corr = pd.read_csv(str(dp("07_correlation_matrix.csv")), index_col=0)

    # ── Top-10 weightages ─────────────────────────────────────────────────────
    top10 = pd.read_csv(str(dp("top10nifty50_270326.csv")))
    top10.columns = [c.strip() for c in top10.columns]
    wt_col = next((c for c in top10.columns if "WEIGHT" in c.upper()), None)
    if wt_col:
        top10[wt_col] = pd.to_numeric(top10[wt_col], errors="coerce")

    # ── All NSE indices ───────────────────────────────────────────────────────
    idx = pd.read_csv(str(dp("ind_close_all_27032026.csv")))
    idx.columns = [c.strip() for c in idx.columns]

    # ── LargeMidCap history ───────────────────────────────────────────────────
    lm = pd.read_csv(str(dp("NIFTY_LARGEMIDCAP_250-28-09-2025-to-28-03-2026.csv")))
    lm.columns = [c.strip() for c in lm.columns]
    lm["Date"] = pd.to_datetime(lm["Date"], format="%d-%b-%Y", errors="coerce")
    lm = lm.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    # ── NIFTY Next 50 history ─────────────────────────────────────────────────
    nx = pd.read_csv(str(dp("NIFTY_NEXT_50-28-09-2025-to-28-03-2026.csv")))
    nx.columns = [c.strip() for c in nx.columns]
    nx["Date"] = pd.to_datetime(nx["Date"], format="%d-%b-%Y", errors="coerce")
    nx = nx.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    return dict(nw=nw, stocks=stocks, fii=fii, macro=macro, sector=sector,
                risk=risk, hist=hist, corr=corr, top10=top10, idx=idx,
                lm=lm, nx=nx)

# ── Load with clear error message ─────────────────────────────────────────────
try:
    D = load_data()
except FileNotFoundError as _e:
    st.error(f"**CSV file not found:** `{_e}`\n\n"
             f"Make sure the `data/` folder with all 12 CSV files is committed to "
             f"your GitHub repo alongside `app.py`.")
    st.stop()
except Exception as _e:
    st.error(f"**Data loading error:** `{_e}`")
    st.stop()

nw      = D["nw"];    stocks = D["stocks"]; fii    = D["fii"]
macro   = D["macro"]; sector = D["sector"]; rdf    = D["risk"]
hist    = D["hist"];  corr   = D["corr"];   top10  = D["top10"]
indices = D["idx"];   lm     = D["lm"];     nx     = D["nx"]
SCOLS   = [c for c in hist.columns if c != "Date"]

# ─────────────────────────────────────────────────────────────────────────────
# 8.  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div style="padding:8px 0 6px;">'
        '<span style="font-size:22px;font-weight:700;color:#e6edf3;">📊 Market Intel</span><br>'
        '<span style="font-size:11px;color:#8b949e;">India Portfolio Analytics</span><br>'
        '<span style="font-size:10px;color:#3fb950;">● Live · March 2026</span>'
        '</div>', unsafe_allow_html=True)
    st.divider()
    PAGE = st.radio("nav", [
        "🏠 Executive Summary",
        "📈 Return Analysis",
        "⚠️ Risk Analysis",
        "🧩 Portfolio Structure",
        "🔗 Correlation & Diversification",
        "📉 Drawdown & Stress",
        "🌍 Macro & Sentiment",
        "🤖 Predictive Signals",
        "📰 News Intelligence",
    ], label_visibility="collapsed")
    st.divider()
    SEL = st.multiselect(
        "Stocks for analysis", options=SCOLS,
        default=["NIFTY50","TCS","HDFC Bank","ICICI Bank","BEL"],
        max_selections=8)
    if not SEL:
        SEL = ["NIFTY50"]
    st.divider()
    st.markdown('<div style="font-size:10px;color:#484f58;">Not investment advice.<br>'
                'Data: NSE/BSE/NSDL · Mar 2026</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# 9.  PAGES
# ─────────────────────────────────────────────────────────────────────────────

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — EXECUTIVE SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
if "Executive Summary" in PAGE:
    st.markdown('<h1 style="font-size:26px;color:#e6edf3;margin-bottom:2px;">'
                '📊 India Market Intelligence Dashboard</h1>', unsafe_allow_html=True)
    st.caption("CFO / Director-level Analytics · March 28, 2026 · Real NSE / BSE Data")

    # ── KPI strip ─────────────────────────────────────────────────────────────
    k = st.columns(7)
    kpis = [("NIFTY 50","22,819","-486 pts (-2.09%)","kd"),
            ("SENSEX","73,583","-1,690 (-2.25%)","kd"),
            ("BRENT CRUDE","$109.9","Danger zone","kd"),
            ("USD/INR","₹94.82","All-time low","kd"),
            ("INDIA VIX","24.64","Elevated >18","kw"),
            ("NIFTY P/E","17.5×","Below 5Y avg","kn"),
            ("GOLD","$4,457","Safe haven","ku")]
    for i,(l,v,s,c) in enumerate(kpis):
        k[i].markdown(kpi(l,v,s,c), unsafe_allow_html=True)

    st.divider()

    # ── Index table + FII/DII chart ───────────────────────────────────────────
    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.markdown(sec("Index Snapshot", "March 27, 2026 close"), unsafe_allow_html=True)
        targets = ["Nifty 50","Nifty Bank","Nifty IT","Nifty Auto","Nifty Metal",
                   "Nifty Pharma","Nifty FMCG","Nifty PSU Bank",
                   "NIFTY Midcap 100","NIFTY Smallcap 100"]
        isub = indices[indices["Index Name"].isin(targets)].copy()
        isub["Change(%)"] = pd.to_numeric(isub["Change(%)"], errors="coerce")
        isub["Closing Index Value"] = pd.to_numeric(
            isub["Closing Index Value"].astype(str).str.replace(",",""), errors="coerce")
        isub["P/E"] = pd.to_numeric(isub["P/E"], errors="coerce")

        def fmt_c(v):
            c = "#3fb950" if v > 0 else "#f85149"
            return f'<span style="color:{c};font-weight:600;">{v:+.2f}%</span>'

        isub["Chg"] = isub["Change(%)"].apply(fmt_c)
        isub["Close"] = isub["Closing Index Value"].apply(
            lambda x: f"{x:,.1f}" if pd.notna(x) else "")
        isub["PE"] = isub["P/E"].apply(lambda x: f"{x:.1f}×" if pd.notna(x) else "")
        disp = isub[["Index Name","Close","Chg","PE"]].rename(
            columns={"Index Name":"Index"})
        st.markdown(html_table(disp, escape=False), unsafe_allow_html=True)

    with col2:
        st.markdown(sec("FII vs DII Flows","12-month capital flows"), unsafe_allow_html=True)
        bc = ["#f85149" if v < 0 else "#3fb950" for v in fii["FII_Net_Cr"]]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=fii["Month"],y=fii["FII_Net_Cr"],name="FII",
                             marker_color=bc, opacity=0.85))
        fig.add_trace(go.Bar(x=fii["Month"],y=fii["DII_Net_Cr"],name="DII",
                             marker_color="#58a6ff", opacity=0.7))
        fig.add_hline(y=0, line_color="#484f58")
        fig.update_layout(**PL, height=280, barmode="group",
                          title=dict(text="FII / DII Monthly Flows (₹ Cr)",
                                     font=dict(color="#e6edf3",size=12)))
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ── Sector returns + Top movers ───────────────────────────────────────────
    ca, cb = st.columns(2)
    with ca:
        st.markdown(sec("Sector Returns — FY26 Budget-to-Date"), unsafe_allow_html=True)
        sp = sector.dropna(subset=["FY26_BtD_Return_Pct"]).sort_values("FY26_BtD_Return_Pct")
        sc = ["#3fb950" if v>0 else "#f85149" for v in sp["FY26_BtD_Return_Pct"]]
        fig = go.Figure(go.Bar(
            x=sp["FY26_BtD_Return_Pct"], y=sp["Sector"], orientation="h",
            marker_color=sc,
            text=[f"{v:+.1f}%" for v in sp["FY26_BtD_Return_Pct"]],
            textposition="outside", textfont=dict(size=10,color="#8b949e")))
        fig.add_vline(x=7.5, line_dash="dash", line_color="#e3b341",
                      annotation_text="NIFTY +7.5%",
                      annotation_font_color="#e3b341", annotation_font_size=10)
        fig.update_layout(**PL, height=360,
                          title=dict(text="Sector vs Benchmark",
                                     font=dict(color="#e6edf3",size=12)))
        st.plotly_chart(fig, use_container_width=True)

    with cb:
        st.markdown(sec("NIFTY 50 Top Movers","March 27 close"), unsafe_allow_html=True)
        nm = nw.dropna(subset=["%CHNG"]).sort_values("%CHNG")
        mv = pd.concat([nm.head(5), nm.tail(5)])
        mc = ["#3fb950" if v>0 else "#f85149" for v in mv["%CHNG"]]
        fig = go.Figure(go.Bar(
            x=mv["%CHNG"], y=mv["SYMBOL"], orientation="h",
            marker_color=mc,
            text=[f"{v:+.1f}%" for v in mv["%CHNG"]],
            textposition="outside", textfont=dict(size=10,color="#8b949e")))
        fig.add_vline(x=0, line_color="#484f58")
        fig.update_layout(**PL, height=360,
                          title=dict(text="Top 5 Gainers & Losers",
                                     font=dict(color="#e6edf3",size=12)))
        st.plotly_chart(fig, use_container_width=True)

    # ── Key Insights ──────────────────────────────────────────────────────────
    st.markdown(sec("🔥 Key Analyst Insights","March 28, 2026"), unsafe_allow_html=True)
    i1,i2,i3 = st.columns(3)
    with i1:
        st.markdown(ibox("📉 Risk Signals",[
            ("#f85149","FII outflows <strong>₹88,180 Cr March</strong> — 2nd highest ever; YTD ₹1L Cr+"),
            ("#f85149","Rupee <strong>₹94.82 all-time low</strong> — 4% fall since conflict"),
            ("#f85149","<strong>Brent $109.9</strong> — Iran rejected ceasefire proposal"),
            ("#f85149","HDFC Bank <strong>-26% from 52W high</strong> — SEBI governance probe")],
            "#f85149","#f85149"), unsafe_allow_html=True)
    with i2:
        st.markdown(ibox("✅ Opportunity Signals",[
            ("#3fb950","NIFTY PE <strong>17.5× below 5Y avg 19.6×</strong> — oversold entry"),
            ("#3fb950","<strong>DII buying ₹42,840 Cr</strong> in March prevents capitulation"),
            ("#3fb950","IT sector <strong>rupee tailwind</strong> — only gainer on March 27"),
            ("#3fb950","<strong>Q3 FY26 PAT +9% YoY</strong> — highest in 7 quarters")],
            "#3fb950","#3fb950"), unsafe_allow_html=True)
    with i3:
        st.markdown(ibox("🎯 Decision Triggers",[
            ("#e3b341","<strong>Apr 6</strong>: Iran deadline — ceasefire = NIFTY +10-15%"),
            ("#e3b341","<strong>Apr 8</strong>: RBI MPC — rate hold; inflation tone critical"),
            ("#e3b341","<strong>Apr 9-18</strong>: Q4 FY26 earnings — TCS, Infosys, HDFC"),
            ("#58a6ff","Consensus: NIFTY <strong>27,200–28,500 by Dec 2026</strong>")],
            "#e3b341","#e3b341"), unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — RETURN ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif "Return Analysis" in PAGE:
    st.markdown('<h2 style="color:#e6edf3;">📈 Return Analysis</h2>', unsafe_allow_html=True)
    st.caption("Total Return · CAGR · YTD · Rolling Returns · Benchmark Comparison")

    valid = [s for s in SEL if s in hist.columns]
    if not valid:
        st.warning("No valid stocks selected — use the sidebar."); st.stop()

    # metric cards
    cols = st.columns(len(valid))
    mrows = []
    for i, stk in enumerate(valid):
        s = hist[stk].dropna()
        ret = s.pct_change().dropna()
        tr  = (s.iloc[-1]/s.iloc[0]-1)*100
        cg  = cagr(s)*100
        sh  = sharpe(ret)
        vo  = ret.std()*np.sqrt(252)*100
        md  = maxdd(s)*100
        cl  = "ku" if tr>=0 else "kd"
        cols[i].markdown(kpi(stk,f"{tr:+.1f}%",f"CAGR {cg:+.1f}%",cl),unsafe_allow_html=True)
        mrows.append({"Stock":stk,"Total Ret %":round(tr,1),"CAGR %":round(cg,1),
                      "Sharpe":round(sh,2) if pd.notna(sh) else "N/A",
                      "Vol %":round(vo,1),"Max DD %":round(md,1)})

    st.divider()
    st.markdown(sec("Performance Metrics"), unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(mrows).set_index("Stock"), use_container_width=True,
                 column_config={
                     "Total Ret %": st.column_config.NumberColumn(format="%.1f%%"),
                     "CAGR %":      st.column_config.NumberColumn(format="%.1f%%"),
                     "Sharpe":      st.column_config.NumberColumn(format="%.2f"),
                     "Vol %":       st.column_config.NumberColumn(format="%.1f%%"),
                     "Max DD %":    st.column_config.NumberColumn(format="%.1f%%"),
                 })
    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(sec("Normalized Price (Base = 100)"), unsafe_allow_html=True)
        fig = go.Figure()
        for i, stk in enumerate(valid):
            s = hist[stk].dropna()
            fig.add_trace(go.Scatter(
                x=hist["Date"][:len(s)], y=s/s.iloc[0]*100, name=stk,
                line=dict(color=C[i%len(C)], width=2)))
        fig.add_hline(y=100, line_dash="dash", line_color="#484f58")
        fig.update_layout(**PL, height=350,
                          title=dict(text="Normalized Performance",
                                     font=dict(color="#e6edf3",size=12)))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown(sec("63-Day Rolling Return"), unsafe_allow_html=True)
        fig = go.Figure()
        for i, stk in enumerate(valid):
            fig.add_trace(go.Scatter(
                x=hist["Date"], y=hist[stk].pct_change(63)*100, name=stk,
                line=dict(color=C[i%len(C)], width=2)))
        fig.add_hline(y=0, line_color="#484f58")
        fig.update_layout(**PL, height=350, yaxis_ticksuffix="%",
                          title=dict(text="63-Day Rolling Return (%)",
                                     font=dict(color="#e6edf3",size=12)))
        st.plotly_chart(fig, use_container_width=True)

    if "NIFTY50" in hist.columns:
        st.divider()
        st.markdown(sec("Benchmark Comparison vs NIFTY 50"), unsafe_allow_html=True)
        bench = hist["NIFTY50"].pct_change().dropna()
        arows = []
        for stk in valid:
            if stk == "NIFTY50": continue
            s = hist[stk].dropna()
            sr = s.pct_change().dropna()
            alp = (sr.mean()-bench.mean())*252*100
            b   = beta(sr, bench)
            out = (s.iloc[-1]/s.iloc[0] - hist["NIFTY50"].iloc[-1]/hist["NIFTY50"].iloc[0])*100
            arows.append({"Stock":stk,
                          "Ann. Alpha %":round(alp,2),
                          "Beta vs NIFTY":round(b,2) if pd.notna(b) else "N/A",
                          "Total Outperf %":round(out,1)})
        if arows:
            st.dataframe(pd.DataFrame(arows).set_index("Stock"), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 — RISK ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif "Risk Analysis" in PAGE:
    st.markdown('<h2 style="color:#e6edf3;">⚠️ Risk Analysis</h2>', unsafe_allow_html=True)
    st.caption("Volatility · Sharpe · Sortino · Beta · Max Drawdown · VaR")

    r = st.columns(5)
    r[0].markdown(kpi("INDIA VIX","24.64","Elevated (norm 12-18)","kw"),unsafe_allow_html=True)
    r[1].markdown(kpi("NIFTY MAX DD","-13.5%","From Dec 26,326 peak","kd"),unsafe_allow_html=True)
    r[2].markdown(kpi("FII MARCH","-₹88K Cr","Record sell","kd"),unsafe_allow_html=True)
    r[3].markdown(kpi("PCR","0.78","Bearish tilt","kd"),unsafe_allow_html=True)
    r[4].markdown(kpi("RBI REPO","5.25%","On hold","kw"),unsafe_allow_html=True)

    st.divider()
    c1, c2 = st.columns(2)

    with c1:
        st.markdown(sec("Risk Metrics by Stock"), unsafe_allow_html=True)
        st.dataframe(rdf.set_index("Stock"), use_container_width=True,
                     column_config={
                         "Daily_Vol_Pct":  st.column_config.NumberColumn("Daily Vol%",format="%.2f%%"),
                         "Annual_Vol_Pct": st.column_config.NumberColumn("Ann Vol%",format="%.1f%%"),
                         "Beta":           st.column_config.NumberColumn(format="%.2f"),
                         "Max_DD_Pct":     st.column_config.NumberColumn("Max DD%",format="%.1f%%"),
                         "Sharpe":         st.column_config.NumberColumn(format="%.2f"),
                         "Sortino":        st.column_config.NumberColumn(format="%.2f"),
                         "VaR_95_Pct":     st.column_config.NumberColumn("VaR95%",format="%.2f%%"),
                         "Alpha_Pct":      st.column_config.NumberColumn("Alpha%",format="%.1f%%"),
                         "Corr_NIFTY":     st.column_config.NumberColumn("Corr",format="%.2f"),
                     })

    with c2:
        st.markdown(sec("Sharpe vs Volatility"), unsafe_allow_html=True)
        rc = rdf.dropna(subset=["Sharpe","Annual_Vol_Pct","Max_DD_Pct"]).copy()
        fig = px.scatter(rc, x="Annual_Vol_Pct", y="Sharpe",
                         size=rc["Max_DD_Pct"].abs(), color="Sharpe",
                         color_continuous_scale=["#f85149","#e3b341","#3fb950"],
                         hover_name="Stock", text="Stock",
                         labels={"Annual_Vol_Pct":"Volatility (%)","Sharpe":"Sharpe Ratio"})
        fig.update_traces(textposition="top center", textfont_size=10)
        fig.add_hline(y=1.0, line_dash="dash", line_color="#e3b341",
                      annotation_text="Sharpe=1", annotation_font_color="#e3b341")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font=dict(color="#8b949e"), height=350,
                          coloraxis_showscale=False, showlegend=False,
                          xaxis=dict(gridcolor="#21262d",ticksuffix="%"),
                          yaxis=dict(gridcolor="#21262d"),
                          margin=dict(l=52,r=20,t=30,b=40))
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    valid = [s for s in SEL if s in hist.columns]
    if valid:
        st.markdown(sec("Computed Live Risk — Selected Stocks"), unsafe_allow_html=True)
        bench_r = hist["NIFTY50"].pct_change().dropna() if "NIFTY50" in hist.columns else None
        rows = []
        for stk in valid:
            s = hist[stk].dropna()
            if len(s) < 20: continue
            ret = s.pct_change().dropna()
            rows.append({
                "Stock":stk,
                "VaR 95%":f"{var95(ret)*100:.2f}%",
                "VaR 99%":f"{np.percentile(ret.dropna(),1)*100:.2f}%",
                "Sharpe":f"{sharpe(ret):.2f}",
                "Sortino":f"{sortino(ret):.2f}",
                "Ann.Vol":f"{ret.std()*np.sqrt(252)*100:.1f}%",
                "Max DD":f"{maxdd(s)*100:.1f}%",
                "Beta":f"{beta(ret,bench_r):.2f}" if bench_r is not None else "N/A",
            })
        if rows:
            st.dataframe(pd.DataFrame(rows).set_index("Stock"), use_container_width=True)

    st.divider()
    st.markdown(sec("Annualized Volatility Comparison"), unsafe_allow_html=True)
    rv = rdf.sort_values("Annual_Vol_Pct")
    vc = ["#3fb950" if v<16 else "#e3b341" if v<22 else "#f85149"
          for v in rv["Annual_Vol_Pct"]]
    fig = go.Figure(go.Bar(
        x=rv["Annual_Vol_Pct"], y=rv["Stock"], orientation="h",
        marker_color=vc,
        text=[f"{v:.1f}%" for v in rv["Annual_Vol_Pct"]],
        textposition="outside", textfont=dict(size=10,color="#8b949e")))
    fig.add_vline(x=12.4, line_dash="dash", line_color="#58a6ff",
                  annotation_text="NIFTY 12.4%", annotation_font_color="#58a6ff")
    fig.update_layout(**PL, height=380, xaxis_ticksuffix="%",
                      title=dict(text="Annualized Volatility (Higher = More Risk)",
                                 font=dict(color="#e6edf3",size=12)))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(ibox("⚠️ Risk Intelligence",[
        ("#f85149","<strong>Tata Motors</strong>: Sharpe 0.72, Max DD -34.8% — worst risk profile"),
        ("#f85149","<strong>HDFC Bank</strong>: governance + systemic (6.4% NIFTY weight)"),
        ("#3fb950","<strong>TCS & HUL</strong>: best Sharpe (1.42/1.28) — defensive anchors"),
        ("#3fb950","<strong>Gold ETF corr=0.05</strong> — best portfolio hedge available")],
        "#f85149","#f85149"), unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 4 — PORTFOLIO STRUCTURE
# ══════════════════════════════════════════════════════════════════════════════
elif "Portfolio Structure" in PAGE:
    st.markdown('<h2 style="color:#e6edf3;">🧩 Portfolio Structure & Allocation</h2>',
                unsafe_allow_html=True)
    st.caption("Asset Allocation · Sector Exposure · Top Holdings · Concentration Risk")

    p = st.columns(4)
    p[0].markdown(kpi("FINANCIALS","33.5%","Concentration risk","kw"),unsafe_allow_html=True)
    p[1].markdown(kpi("IT WEIGHT","13.8%","After -11.5% decline","kw"),unsafe_allow_html=True)
    p[2].markdown(kpi("OIL & GAS","12.1%","Crude sensitive","kd"),unsafe_allow_html=True)
    p[3].markdown(kpi("TOP-5 CONC.","47.5%","NIFTY top 5","kw"),unsafe_allow_html=True)
    st.divider()

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(sec("NIFTY 50 Sector Weights"), unsafe_allow_html=True)
        sw = {"Financial Svcs":33.5,"IT":13.8,"Oil & Gas":12.1,"Automobile":8.4,
              "Consumer":8.0,"Metals":6.2,"Pharma":5.5,"Telecom":5.0,"Others":7.5}
        fig = go.Figure(go.Pie(
            labels=list(sw.keys()), values=list(sw.values()), hole=0.52,
            marker=dict(colors=C, line=dict(color="#0d1117",width=2)),
            textinfo="label+percent", textfont=dict(size=10,color="#e6edf3")))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
                          height=300, margin=dict(l=5,r=5,t=5,b=5),
                          annotations=[dict(text="NIFTY 50",x=0.5,y=0.5,
                                            font=dict(size=11,color="#e6edf3"),showarrow=False)])
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown(sec("Top 10 Holdings Weight"), unsafe_allow_html=True)
        t10 = top10.copy()
        wt_col = next((c for c in t10.columns if "WEIGHT" in c.upper()), None)
        sym_col = next((c for c in t10.columns if c.upper() in ("SYMBOL","SECURITY")), None)
        if wt_col and sym_col:
            t10 = t10.sort_values(wt_col, ascending=True)
            fig = go.Figure(go.Bar(
                x=t10[wt_col], y=t10[sym_col].astype(str).str.strip(),
                orientation="h", marker_color=C[:len(t10)],
                text=[f"{v:.2f}%" for v in t10[wt_col]],
                textposition="outside", textfont=dict(size=10,color="#8b949e")))
            fig.update_layout(**PL, height=300,
                              title=dict(text="Weightage %",font=dict(color="#e6edf3",size=12)))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Could not auto-detect columns in top10 CSV.")

    with c3:
        st.markdown(sec("Suggested Portfolio"), unsafe_allow_html=True)
        ba = {"Large-cap":40,"Mid-cap":15,"Defence PSU":12,"Gold ETF":15,
              "Pharma/IT":10,"Debt":8}
        fig = go.Figure(go.Pie(
            labels=list(ba.keys()), values=list(ba.values()), hole=0.5,
            marker=dict(colors=C, line=dict(color="#0d1117",width=2)),
            textinfo="label+percent", textfont=dict(size=9,color="#e6edf3")))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
                          height=300, margin=dict(l=5,r=5,t=5,b=5),
                          annotations=[dict(text="Balanced",x=0.5,y=0.5,
                                            font=dict(size=11,color="#e6edf3"),showarrow=False)])
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.markdown(sec("NIFTY 50 Live Watchlist — March 28, 2026"), unsafe_allow_html=True)
    nd = nw[["SYMBOL","LTP","%CHNG","52W H","52W L","30 D   %CHNG","365 D   %CHNG"]].copy()
    nd.columns = ["Symbol","LTP","Day%","52W High","52W Low","30D%","1Y%"]
    st.dataframe(nd, use_container_width=True,
                 column_config={
                     "Day%": st.column_config.NumberColumn(format="%.2f%%"),
                     "30D%": st.column_config.NumberColumn(format="%.2f%%"),
                     "1Y%":  st.column_config.NumberColumn(format="%.2f%%"),
                 }, height=420)

    st.markdown(ibox("🧩 Structure Intelligence",[
        ("#f85149","<strong>33.5% Financials</strong> — one sector drives a third of the index"),
        ("#f85149","<strong>Top-5 stocks = 47.5%</strong> — Reliance alone is 10.17%"),
        ("#3fb950","<strong>IT at 13.8%</strong> post -11.5% — compressed valuation = opportunity"),
        ("#3fb950","15% Gold ETF reduces portfolio drawdown ~8% with minimal return cost")],
        "#e3b341","#e3b341"), unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 5 — CORRELATION & DIVERSIFICATION
# ══════════════════════════════════════════════════════════════════════════════
elif "Correlation" in PAGE:
    st.markdown('<h2 style="color:#e6edf3;">🔗 Correlation & Diversification</h2>',
                unsafe_allow_html=True)
    st.caption("Correlation Matrix · Rolling Correlation · Diversification Insights")

    d = st.columns(4)
    d[0].markdown(kpi("NIFTY-BANKING","0.88","High — limited hedge","kd"),unsafe_allow_html=True)
    d[1].markdown(kpi("NIFTY-GOLD","0.05","Near-zero — ideal hedge","ku"),unsafe_allow_html=True)
    d[2].markdown(kpi("NIFTY-USD/INR","-0.61","Natural hedge","ku"),unsafe_allow_html=True)
    d[3].markdown(kpi("NIFTY-IT","0.72","High positive","kw"),unsafe_allow_html=True)
    st.divider()

    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.markdown(sec("Asset Correlation Heatmap"), unsafe_allow_html=True)
        cv = corr.values.tolist()
        lb = list(corr.columns)
        fig = go.Figure(go.Heatmap(
            z=cv, x=lb, y=lb,
            colorscale=[[0,"#f85149"],[0.35,"#ff9800"],[0.5,"#21262d"],
                        [0.65,"#1c6bc4"],[1,"#0d47a1"]],
            zmid=0, zmin=-1, zmax=1,
            text=[[f"{v:.2f}" for v in row] for row in cv],
            texttemplate="%{text}", textfont=dict(size=11,color="#e6edf3"),
            showscale=True,
            colorbar=dict(tickfont=dict(color="#8b949e"),
                          title=dict(text="r",font=dict(color="#8b949e")))))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font=dict(color="#8b949e"), height=470,
                          xaxis=dict(tickangle=45,tickfont=dict(size=10)),
                          yaxis=dict(tickfont=dict(size=10)),
                          margin=dict(l=110,r=60,t=30,b=120))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown(sec("Correlation Guide"), unsafe_allow_html=True)
        for bg,tc,rng,lbl,desc in [
            ("#0d47a1","#79c0ff","≥ 0.7","HIGH POSITIVE","Move together — no benefit"),
            ("#1c6bc4","#79c0ff","0.5–0.7","MOD POSITIVE","Similar direction"),
            ("#21262d","#8b949e","0.1–0.5","LOW POSITIVE","Acceptable diversification"),
            ("#21262d","#8b949e","-0.1–0.1","NEAR ZERO","Ideal — independent"),
            ("#7a1f1f","#fca5a5","-0.5–-0.1","NEGATIVE","Partial hedge"),
            ("#9b0000","#fca5a5","< -0.5","STRONG INVERSE","Excellent hedge")]:
            st.markdown(
                f'<div style="background:{bg};border-radius:6px;padding:7px 11px;margin:4px 0;">'
                f'<span style="color:{tc};font-weight:700;font-size:11px;">{rng} — {lbl}</span>'
                f'<div style="color:#8b949e;font-size:11px;margin-top:2px;">{desc}</div></div>',
                unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(ibox("🔗 Key Insights",[
            ("#f85149","<strong>Banking+NIFTY: 0.88</strong> — systemic concentration risk"),
            ("#3fb950","<strong>Gold: 0.05</strong> — best hedge; 15% reduces DD by ~8%"),
            ("#3fb950","<strong>USD/INR: -0.61</strong> — natural portfolio hedge"),
            ("#e3b341","<strong>Defence 0.48 + Pharma 0.42</strong> — genuine diversifiers")],
            "#58a6ff","#58a6ff"), unsafe_allow_html=True)

    valid = [s for s in SEL if s in hist.columns]
    if len(valid) >= 2:
        st.divider()
        st.markdown(sec("Rolling 63-Day Correlation"), unsafe_allow_html=True)
        s1n, s2n = valid[0], valid[1]
        rc = (hist[s1n].pct_change().dropna()
              .rolling(63).corr(hist[s2n].pct_change().dropna()))
        fig = go.Figure(go.Scatter(
            x=hist["Date"], y=rc, fill="tozeroy",
            fillcolor="rgba(88,166,255,0.1)",
            line=dict(color="#58a6ff",width=2), name=f"{s1n} vs {s2n}"))
        fig.add_hline(y=0, line_color="#484f58")
        fig.add_hline(y=0.7, line_dash="dash", line_color="#e3b341",
                      annotation_text="0.7", annotation_font_color="#e3b341")
        fig.update_layout(**PL, height=260,
                          yaxis=dict(range=[-1.1,1.1],gridcolor="#21262d"),
                          title=dict(text=f"Rolling Corr: {s1n} vs {s2n}",
                                     font=dict(color="#e6edf3",size=12)))
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 6 — DRAWDOWN & STRESS
# ══════════════════════════════════════════════════════════════════════════════
elif "Drawdown" in PAGE:
    st.markdown('<h2 style="color:#e6edf3;">📉 Drawdown & Stress Analysis</h2>',
                unsafe_allow_html=True)
    st.caption("Drawdown Curves · Worst Loss · Candlestick History · Stress Scenarios")

    dd = st.columns(4)
    dd[0].markdown(kpi("NIFTY MAX DD","-13.5%","From Dec 26,326","kd"),unsafe_allow_html=True)
    dd[1].markdown(kpi("HDFC BANK DD","-26%","From ₹1,020 peak","kd"),unsafe_allow_html=True)
    dd[2].markdown(kpi("RECOVERY","23,500","Decisive close needed","kw"),unsafe_allow_html=True)
    dd[3].markdown(kpi("MARCH MTD","-8.5%","Month-to-date","kd"),unsafe_allow_html=True)
    st.divider()

    valid = [s for s in SEL if s in hist.columns]
    c1, c2 = st.columns(2)

    with c1:
        st.markdown(sec("Drawdown Curves"), unsafe_allow_html=True)
        fig = go.Figure()
        for i, stk in enumerate(valid):
            s = hist[stk].dropna()
            ds = dd_series(s)
            fig.add_trace(go.Scatter(
                x=hist["Date"][:len(ds)], y=ds, name=stk,
                line=dict(color=C[i%len(C)],width=2)))
        fig.add_hline(y=-10, line_dash="dash", line_color="#e3b341",
                      annotation_text="-10%", annotation_font_color="#e3b341",
                      annotation_font_size=10)
        fig.add_hline(y=-20, line_dash="dash", line_color="#f85149",
                      annotation_text="-20% Danger", annotation_font_color="#f85149",
                      annotation_font_size=10)
        fig.update_layout(**PL, height=350, yaxis_ticksuffix="%",
                          title=dict(text="Drawdown from Peak (%)",
                                     font=dict(color="#e6edf3",size=12)))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown(sec("LargeMidCap 250 — Candlestick"), unsafe_allow_html=True)
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.72,0.28], vertical_spacing=0.04)
        fig.add_trace(go.Candlestick(
            x=lm["Date"], open=lm["Open"], high=lm["High"],
            low=lm["Low"], close=lm["Close"],
            increasing_line_color="#3fb950", decreasing_line_color="#f85149",
            name="LargeMidCap"), row=1, col=1)
        if "Shares Traded" in lm.columns:
            fig.add_trace(go.Bar(
                x=lm["Date"], y=lm["Shares Traded"],
                marker_color="#58a6ff", opacity=0.5, name="Volume"), row=2, col=1)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font=dict(color="#8b949e"), height=350, showlegend=False,
                          xaxis=dict(gridcolor="#21262d",rangeslider_visible=False),
                          yaxis=dict(gridcolor="#21262d"),
                          xaxis2=dict(gridcolor="#21262d"),
                          yaxis2=dict(gridcolor="#21262d"),
                          margin=dict(l=52,r=20,t=30,b=40))
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.markdown(sec("Stress Scenario Analysis"), unsafe_allow_html=True)
    st.dataframe(pd.DataFrame({
        "Scenario":   ["Ceasefire (Bull)","Stalemate (Base)","Hormuz Blockade (Bear)","RBI Hike","FII ₹2L Cr Exit"],
        "Prob":       ["25-35%","50-55%","15-25%","10-15%","20-30%"],
        "Brent":      ["$75-90","$95-110","$120-140","$105-115","$105-115"],
        "USD/INR":    ["₹88-91","₹92-96","₹98-104","₹95-98","₹96-100"],
        "NIFTY":      ["+15 to +22%","-2 to +2%","-15 to -25%","-8 to -12%","-10 to -15%"],
        "Winner":     ["Banking/Auto","IT/Pharma","Gold/IT Export","Nothing","Gold/IT"],
        "Loser":      ["Gold ETF","OMCs/Aviation","Banking/Cement","Real Estate","Midcap"],
    }), use_container_width=True, hide_index=True)

    st.markdown(ibox("📉 Drawdown Intelligence",[
        ("#e3b341","NIFTY falls 10-15% every year historically. -13.5% is <strong>within normal range</strong>."),
        ("#f85149","<strong>IndiGo worst March: -22% MTD</strong>. ICRA cut aviation to Negative."),
        ("#3fb950","<strong>DII+SIP ₹26K Cr/month</strong> acts as automatic market floor."),
        ("#e3b341","NIFTY needs <strong>close above 23,500</strong> to confirm recovery.")],
        "#f85149","#f85149"), unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 7 — MACRO & SENTIMENT
# ══════════════════════════════════════════════════════════════════════════════
elif "Macro" in PAGE:
    st.markdown('<h2 style="color:#e6edf3;">🌍 Macro & Sentiment Dashboard</h2>',
                unsafe_allow_html=True)
    st.caption("VIX · Rates · Inflation · Oil · FII/DII · News Sentiment")

    mk = st.columns(8)
    mkd = [("BRENT","$109.9","DANGER","kd"),("USD/INR","₹94.82","Record low","kd"),
           ("VIX","24.64","Elevated","kw"),("RBI REPO","5.25%","On hold","kw"),
           ("CPI","3.84%","Low — rising risk","ku"),("GDP","7.3% IMF","GS: 5.9%","kw"),
           ("GOLD","$4,457","Safe haven","ku"),("US 10Y","4.42%","EM pressure","kd")]
    for i,(l,v,s,c) in enumerate(mkd):
        mk[i].markdown(kpi(l,v,s,c), unsafe_allow_html=True)
    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(sec("FII / DII vs NIFTY"), unsafe_allow_html=True)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        bc = ["#f85149" if v<0 else "#3fb950" for v in fii["FII_Net_Cr"]]
        fig.add_trace(go.Bar(x=fii["Month"],y=fii["FII_Net_Cr"],name="FII",
                             marker_color=bc,opacity=0.8), secondary_y=False)
        fig.add_trace(go.Bar(x=fii["Month"],y=fii["DII_Net_Cr"],name="DII",
                             marker_color="#58a6ff",opacity=0.6), secondary_y=False)
        fig.add_trace(go.Scatter(x=fii["Month"],y=fii["NIFTY_Close"],name="NIFTY",
                                 line=dict(color="#e3b341",width=2.5)), secondary_y=True)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font=dict(color="#8b949e"), height=330, barmode="group",
                          legend=dict(bgcolor="rgba(0,0,0,0)"),
                          xaxis=dict(gridcolor="#21262d"),
                          yaxis=dict(gridcolor="#21262d",title=dict(text="₹ Crore",font=dict(color="#8b949e"))),
                          yaxis2=dict(title=dict(text="NIFTY",font=dict(color="#e3b341")),
                                      tickfont=dict(color="#e3b341")),
                          margin=dict(l=55,r=65,t=30,b=45))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown(sec("Macro Indicators"), unsafe_allow_html=True)
        md = macro[["Indicator","Value","Unit","Change","Signal"]].copy()
        def sfmt(s):
            cmap = {"Bullish":"#3fb950","Bearish":"#f85149","Caution":"#e3b341",
                    "Watch":"#e3b341","Neutral":"#8b949e","Rising":"#f85149",
                    "DANGER":"#f85149","On Hold":"#e3b341","Still Expanding":"#3fb950"}
            c = cmap.get(str(s),"#8b949e")
            return f'<span style="color:{c};font-weight:700;">{s}</span>'
        md["Signal"] = md["Signal"].apply(sfmt)
        st.markdown(html_table(md, escape=False), unsafe_allow_html=True)

    st.divider()
    st.markdown(sec("News Sentiment Score"), unsafe_allow_html=True)
    sc_cats = ["Iran Conflict","FII Flows","Rupee/Currency","Earnings Quality",
               "Valuation","RBI Policy","DII Flows","GDP","Gold","IPL/Consumption"]
    sc_vals = [2,2,2,7,8,5,8,6,9,7]
    sc_dirs = ["Bearish","Bearish","Bearish","Bullish","Bullish","Neutral",
               "Bullish","Bullish","Bullish","Bullish"]
    sdf = pd.DataFrame({"Category":sc_cats,"Score":sc_vals,"Dir":sc_dirs}).sort_values("Score")
    sc2 = ["#3fb950" if d=="Bullish" else "#f85149" if d=="Bearish" else "#e3b341"
           for d in sdf["Dir"]]
    fig = go.Figure(go.Bar(
        x=sdf["Score"], y=sdf["Category"], orientation="h", marker_color=sc2,
        text=[f"{v}/10" for v in sdf["Score"]],
        textposition="outside", textfont=dict(size=10,color="#8b949e")))
    fig.add_vline(x=5, line_dash="dash", line_color="#484f58",
                  annotation_text="Neutral 5", annotation_font_color="#8b949e")
    fig.update_layout(**PL, height=330,
                      xaxis=dict(range=[0,11],gridcolor="#21262d"),
                      title=dict(text="Sentiment: 0=Extreme Bear, 10=Extreme Bull",
                                 font=dict(color="#e6edf3",size=12)))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(ibox("🌍 Macro Intelligence",[
        ("#f85149","<strong>US 10Y 4.42%</strong> + Fed pause = EM capital outflow continues"),
        ("#f85149","<strong>Rupee ₹94.82</strong> — each ₹1 fall = $1.5bn extra annual import"),
        ("#3fb950","<strong>India CPI 3.84%</strong> — low; crude spike may push to 4.5-5%"),
        ("#3fb950","<strong>SIP ₹26,000 Cr/month</strong> — structural floor; retail stays invested")],
        "#e3b341","#e3b341"), unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 8 — PREDICTIVE SIGNALS
# ══════════════════════════════════════════════════════════════════════════════
elif "Predictive" in PAGE:
    st.markdown('<h2 style="color:#e6edf3;">🤖 Predictive Signals & Technical Indicators</h2>',
                unsafe_allow_html=True)
    st.caption("20/50/200 DMA · RSI · Trend Signal · Rolling Volatility · Momentum")

    valid = [s for s in SEL if s in hist.columns]

    if valid:
        sig_cols = st.columns(min(len(valid),5))
        for i,stk in enumerate(valid[:5]):
            s = hist[stk].dropna()
            if len(s) < 20: continue
            cur   = s.iloc[-1]
            ma50  = s.rolling(50).mean().iloc[-1] if len(s)>=50  else None
            ma200 = s.rolling(200).mean().iloc[-1] if len(s)>=200 else None
            rv    = calc_rsi(s) if False else rsi(s)
            rv_v  = rv.iloc[-1] if len(rv)>0 and not pd.isna(rv.iloc[-1]) else 50.0
            if ma200 and cur>ma200 and rv_v>50:  sig,cls = "BULLISH","ku"
            elif ma200 and cur<ma200 and rv_v<50: sig,cls = "BEARISH","kd"
            else:                                 sig,cls = "NEUTRAL","kw"
            sig_cols[i%5].markdown(kpi(stk,sig,f"RSI {rv_v:.1f}",cls),unsafe_allow_html=True)
    st.divider()

    sel2 = st.selectbox("Select stock for technical analysis",
                        options=valid if valid else SCOLS)
    if sel2 and sel2 in hist.columns:
        s = hist[sel2].dropna()
        dates = hist["Date"][:len(s)]

        st.markdown(sec(f"{sel2} — Moving Averages"), unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=dates,y=s,name=sel2,
                                 line=dict(color="#e6edf3",width=1.5),opacity=0.9))
        if len(s)>=20:
            fig.add_trace(go.Scatter(x=dates,y=s.rolling(20).mean(),name="20 DMA",
                                     line=dict(color="#3fb950",width=1.5,dash="dot")))
        if len(s)>=50:
            fig.add_trace(go.Scatter(x=dates,y=s.rolling(50).mean(),name="50 DMA",
                                     line=dict(color="#e3b341",width=2)))
        if len(s)>=200:
            fig.add_trace(go.Scatter(x=dates,y=s.rolling(200).mean(),name="200 DMA",
                                     line=dict(color="#f85149",width=2)))
        fig.update_layout(**PL, height=350,
                          title=dict(text=f"{sel2} — MA(20/50/200)",
                                     font=dict(color="#e6edf3",size=12)))
        st.plotly_chart(fig, use_container_width=True)

        cp1, cp2 = st.columns(2)
        with cp1:
            st.markdown(sec("RSI(14)"), unsafe_allow_html=True)
            rsi_s = rsi(s)
            fig = go.Figure(go.Scatter(x=dates, y=rsi_s,
                                       line=dict(color="#bc8cff",width=2), name="RSI(14)"))
            fig.add_hline(y=70, line_dash="dash", line_color="#f85149",
                          annotation_text="Overbought", annotation_font_color="#f85149",
                          annotation_font_size=10)
            fig.add_hline(y=30, line_dash="dash", line_color="#3fb950",
                          annotation_text="Oversold", annotation_font_color="#3fb950",
                          annotation_font_size=10)
            fig.add_hline(y=50, line_dash="dot", line_color="#484f58")
            fig.update_layout(**PL, height=260,
                              yaxis=dict(range=[0,100],gridcolor="#21262d"),
                              title=dict(text=f"RSI(14) — {sel2}",
                                         font=dict(color="#e6edf3",size=12)))
            st.plotly_chart(fig, use_container_width=True)

        with cp2:
            st.markdown(sec("30-Day Rolling Volatility"), unsafe_allow_html=True)
            rvol = s.pct_change().rolling(30).std()*np.sqrt(252)*100
            fig = go.Figure(go.Scatter(
                x=dates, y=rvol, fill="tozeroy",
                fillcolor="rgba(248,81,73,0.1)",
                line=dict(color="#f85149",width=2), name="30D Vol"))
            fig.update_layout(**PL, height=260, yaxis_ticksuffix="%",
                              title=dict(text=f"Rolling Volatility — {sel2}",
                                         font=dict(color="#e6edf3",size=12)))
            st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.markdown(sec("Signal Summary — All Selected"), unsafe_allow_html=True)
    srows = []
    for stk in valid:
        s = hist[stk].dropna()
        if len(s) < 50: continue
        cur   = s.iloc[-1]
        ma50v = s.rolling(50).mean().iloc[-1]
        ma200v= s.rolling(200).mean().iloc[-1] if len(s)>=200 else None
        rv2   = rsi(s).iloc[-1]
        if pd.isna(rv2): rv2 = 50.0
        vl    = s.pct_change().rolling(30).std().iloc[-1]*np.sqrt(252)*100
        a200  = "✅ Above" if ma200v and cur>ma200v else "❌ Below"
        a50   = "✅ Above" if cur>ma50v else "❌ Below"
        rl    = "Overbought" if rv2>70 else "Oversold" if rv2<30 else "Neutral"
        tr    = ("BULLISH" if ma200v and cur>ma200v and rv2>50 else
                 "BEARISH" if ma200v and cur<ma200v and rv2<50 else "NEUTRAL")
        srows.append({"Stock":stk,"vs 200DMA":a200,"vs 50DMA":a50,
                      "RSI(14)":round(rv2,1),"RSI Signal":rl,
                      "30D Vol%":round(vl,1) if pd.notna(vl) else "N/A","Trend":tr})
    if srows:
        st.dataframe(pd.DataFrame(srows).set_index("Stock"), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 9 — NEWS INTELLIGENCE
# ══════════════════════════════════════════════════════════════════════════════
elif "News" in PAGE:
    st.markdown('<h2 style="color:#e6edf3;">📰 News Intelligence & Sensitivity</h2>',
                unsafe_allow_html=True)
    st.caption("Latest events · Impact scoring · Stock sensitivity · Risk matrix")

    n = st.columns(5)
    n[0].markdown(kpi("CRUDE","EXTREME","Primary driver","kd"),unsafe_allow_html=True)
    n[1].markdown(kpi("FII","BEARISH","Every Mar day sold","kd"),unsafe_allow_html=True)
    n[2].markdown(kpi("GOVERNANCE","HIGH","HDFC Bank probe","kw"),unsafe_allow_html=True)
    n[3].markdown(kpi("VALUATION","ATTRACTIVE","17.5× < 5Y avg","ku"),unsafe_allow_html=True)
    n[4].markdown(kpi("SENTIMENT","5.1/10","Mixed — event driven","kw"),unsafe_allow_html=True)
    st.divider()

    news = [
        ("🔴 CRASH","#f85149","Sensex -1,690 pts | Nifty -487 | ₹8L Cr Wiped Out",
         "March 27, 2026 | Business Standard / BusinessToday",
         "Iran rejected ceasefire. Brent rebounds to $109.9. Rupee ₹94.82 all-time low. "
         "Reliance -4.55%, IndiGo -4.54%, Bajaj Finance -4.11%. Only IT (+0.9%) bucked trend."),
        ("🔴 GEOPOLITICAL","#f85149","US-Iran Standoff: April 6 Deadline — Iran Dismisses Proposal",
         "March 26-27, 2026 | Reuters",
         "Iran dismissed 15-point US ceasefire. Trump extended pause to April 6. Binary event: "
         "ceasefire = NIFTY +10-15%; no deal = NIFTY retest 22,000."),
        ("🔴 GOVERNANCE","#f85149","HDFC Bank — Chairman Resigns | AT1 Mis-selling | SEBI Review",
         "March 18-27, 2026 | Business Standard",
         "Chairman resigned citing ethical concerns. Three seniors terminated for AT1 bond mis-selling "
         "at Dubai branch. SEBI reviewing. Stock -26% from 52W high. 6.4% NIFTY weight = systemic risk."),
        ("🔴 FLOWS","#f85149","FII ₹88,180 Cr March — YTD Crosses ₹1 Lakh Crore",
         "March 1-27, 2026 | NSDL",
         "FIIs sold every trading day in March. $11bn outflow — 2nd highest ever. "
         "DII ₹42,840 Cr + SIP ₹26,000 Cr/month prevents capitulation."),
        ("🟡 MACRO","#e3b341","Goldman Sachs Cuts India GDP to 5.9% — Raises CPI 70bps",
         "March 24-27, 2026 | Goldman Sachs",
         "Every $10/bbl sustained crude rise reduces India GDP ~0.3-0.4%, widens CAD $15bn. "
         "IMF maintains 7.3%."),
        ("🟢 VALUATION","#3fb950","NIFTY PE 17.5× — Below 5Y Avg — ICICIdirect: Attractive Entry",
         "March 25-26, 2026 | ICICIdirect",
         "Q3 FY26 PAT +9% YoY — highest in 7 quarters. "
         "Staggered buying recommended on every 200-300pt dip below 23,000."),
        ("🟡 CURRENCY","#e3b341","Rupee ₹94.82 Record Low — Analysts See ₹98 Risk",
         "March 27, 2026 | NDTV Business",
         "Winners: IT, Pharma, Auto exporters. Losers: OMCs, Aviation, USD-debt companies. "
         "Post-ceasefire target ₹90 (Equinomics)."),
        ("🟢 POSITIVE","#3fb950","Govt Cuts Fuel Excise | IPL 2026 Opens | DMart 3 New Stores",
         "March 27-28, 2026 | NDTV / BCCI",
         "OMCs get ₹1,500 Cr relief. IPL 2026 starts (RCB vs SRH) — Zomato, FMCG, media benefit. "
         "DMart consumption recovery story intact."),
    ]
    for tag,col,headline,meta,body in news:
        st.markdown(ncard(tag,col,headline,meta,body), unsafe_allow_html=True)

    st.divider()
    st.markdown(sec("Stock Sensitivity — Scenario Impact"), unsafe_allow_html=True)
    sens = [
        ["Reliance","Iran/Crude","DOWN","EXTREME","-9%","-4%","+7%","O2C margin compression"],
        ["IndiGo","Crude+Airspace","DOWN","EXTREME","-12%","-5%","+10%","ATF=30% of costs"],
        ["HDFC Bank","Governance","DOWN","HIGH","-8%","-2%","+5%","SEBI enforcement"],
        ["SBI/PSU Banks","FII selling","DOWN","HIGH","-7%","-3%","+8%","High FII ownership"],
        ["Bajaj Finance","FII beta","DOWN","HIGH","-9%","-4%","+6%","Rate cut timeline"],
        ["ICICI Bank","FII+rates","DOWN","MEDIUM","-5%","-1%","+9%","Earnings quality"],
        ["TCS/Infosys","Rupee","UP","LOW","+1%","+2%","+5%","Dollar revenues"],
        ["Sun Pharma","Rupee+US","UP","LOW","+2%","+3%","+6%","API export earnings"],
        ["NTPC","Rate+energy","MIXED","LOW","-2%","0%","+5%","Regulated tariffs"],
        ["BEL/HAL","Defence","UP","MEDIUM","+3%","+5%","+10%","Budget+geopolitical"],
        ["HUL/ITC","Rural+GST","MIXED","MEDIUM","-3%","+1%","+4%","Input vs volume"],
        ["Gold ETF","Safe haven","UP","HIGH","+8%","+3%","-3%","Ceasefire unwinds"],
    ]
    sdf = pd.DataFrame(sens, columns=["Stock","Driver","Dir","Sensitivity",
                                       "Bear","Base","Bull","Mechanism"])
    sdf["Sensitivity"] = sdf["Sensitivity"].apply(badge)
    sdf["Dir"] = sdf["Dir"].apply(dir_html)
    st.markdown(html_table(sdf, escape=False), unsafe_allow_html=True)

    st.divider()
    st.markdown(sec("Composite Risk Dashboard"), unsafe_allow_html=True)
    r_cats  = ["Geopolitical","FII Flow","Currency","VIX/Vol",
               "Earnings","Valuation","DII Support","Sentiment"]
    r_scores= [8,8,8,6,5,3,3,5]
    r_cols  = ["#f85149" if v>=7 else "#e3b341" if v>=5 else "#3fb950"
               for v in r_scores]
    fig = go.Figure(go.Bar(
        x=r_scores, y=r_cats, orientation="h", marker_color=r_cols,
        text=[f"{v}/10" for v in r_scores],
        textposition="outside", textfont=dict(size=11,color="#8b949e")))
    fig.add_vline(x=5, line_dash="dash", line_color="#484f58",
                  annotation_text="Neutral 5", annotation_font_color="#8b949e")
    fig.update_layout(**PL, height=300,
                      xaxis=dict(range=[0,11],gridcolor="#21262d"),
                      title=dict(text="Risk Score: 10=Extreme Bear, 1=Extreme Bull",
                                 font=dict(color="#e6edf3",size=12)))
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    '<div style="margin-top:28px;padding:10px 0;border-top:1px solid #21262d;'
    'text-align:center;font-size:11px;color:#484f58;">'
    'India Market Intelligence Dashboard · March 2026 · '
    'Data: NSE/BSE/NSDL · Not investment advice'
    '</div>',
    unsafe_allow_html=True)
