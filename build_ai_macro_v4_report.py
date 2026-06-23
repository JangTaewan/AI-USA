import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


ROOT = Path(__file__).resolve().parent
REPORT_DATE = datetime.now().strftime("%Y-%m-%d")
HTML_PATH = ROOT / f"ai-macro-v4-report-{REPORT_DATE}.html"
JSON_PATH = ROOT / f"ai-macro-v4-report-{REPORT_DATE}.raw.json"
CACHE_DIR = ROOT / ".yfinance-cache"


MACRO_SOURCES = [
    {
        "name": "Federal Reserve FOMC statement",
        "url": "https://www.federalreserve.gov/newsevents/pressreleases/monetary20260617a.htm",
        "date": "2026-06-17",
        "query": "latest FOMC federal funds target range June 2026",
        "key_facts": [
            "FOMC maintained the federal funds target range at 3.50%-3.75%.",
            "Statement described economic activity as solid and inflation as elevated versus the 2% goal.",
        ],
    },
    {
        "name": "Federal Reserve Summary of Economic Projections",
        "url": "https://www.federalreserve.gov/monetarypolicy/fomcprojtabl20260617.htm",
        "date": "2026-06-17",
        "query": "latest FOMC SEP projected policy path June 2026",
        "key_facts": [
            "June SEP median 2026 federal funds rate projection was 3.8%, up from March projection of 3.4%.",
            "June SEP median 2026 PCE inflation projection was 3.6%, up from March projection of 2.7%.",
        ],
    },
    {
        "name": "BLS Consumer Price Index Summary",
        "url": "https://www.bls.gov/news.release/cpi.nr0.htm",
        "date": "2026-06-10",
        "query": "latest CPI May 2026 BLS all items core inflation",
        "key_facts": [
            "May CPI-U rose 0.5% month over month and 4.2% year over year.",
            "Core CPI rose 0.2% month over month and 2.9% year over year.",
            "Energy rose 3.9% month over month and 23.5% year over year.",
        ],
    },
    {
        "name": "BEA Personal Income and Outlays",
        "url": "https://www.bea.gov/news/2026/personal-income-and-outlays-april-2026",
        "date": "2026-05-28",
        "query": "latest PCE April 2026 BEA price index core PCE",
        "key_facts": [
            "April PCE price index rose 0.4% month over month and 3.8% year over year.",
            "Core PCE rose 0.2% month over month and 3.3% year over year.",
        ],
    },
    {
        "name": "BLS Employment Situation",
        "url": "https://www.bls.gov/news.release/empsit.nr0.htm",
        "date": "2026-06-05",
        "query": "latest nonfarm payrolls May 2026 unemployment rate",
        "key_facts": [
            "May nonfarm payrolls increased by 172,000.",
            "The unemployment rate was unchanged at 4.3%.",
        ],
    },
]


MACRO_REGIME = {
    "label": "通胀反弹 / 高利率压制 / 经济未衰退",
    "stance": "AI 多头保留进攻，但降低追涨冲动；防守端以黄金、能源和短久期现金类工具为主，长债只在增长转弱或收益率回落时右侧介入。",
    "offense_weight_target": 0.65,
    "defense_weight_target": 0.25,
    "cash_weight_target": 0.10,
    "rationale": [
        "CPI 与 PCE 重新高于目标，且能源项是主要上行压力，滞胀/通胀尾部风险上升。",
        "非农和失业率仍显示劳动力市场未进入衰退，AI 资本开支 Beta 仍可进攻。",
        "SEP 将 2026 年政策利率中位数上修到 3.8%，对高估值科技股形成估值折现压力。",
    ],
}


MACRO_VALIDATION = {
    "fed": {
        "as_of": "2026-06-17",
        "target_range": "3.50%-3.75%",
        "source": "Federal Reserve FOMC statement",
    },
    "cpi": {
        "as_of": "2026-05",
        "headline_yoy_pct": 4.2,
        "headline_mom_pct": 0.5,
        "core_yoy_pct": 2.9,
        "source": "BLS CPI release and BLS public API series CUUR0000SA0/CUUR0000SA0L1E",
    },
    "pce": {
        "as_of": "2026-04",
        "headline_yoy_pct": 3.8,
        "core_yoy_pct": 3.3,
        "source": "BEA/FRED series PCEPI and PCEPILFE",
    },
    "employment": {
        "as_of": "2026-05",
        "nonfarm_payroll_change": 172000,
        "unemployment_rate_pct": 4.3,
        "source": "BLS Employment Situation and BLS public API series CES0000000001/LNS14000000",
    },
}


INDUSTRY_THESIS = {
    "ai_beta": [
        "AI 性能瓶颈正在从单芯片算力转向带宽、互连、功耗、散热、良率和系统集成。",
        "先进封装的 3D 堆叠和混合键合，是 Chiplet、HBM 与高性能 AI 加速器继续演进的关键基础。",
        "材料、CMP、清洗、热界面材料、载板、检测量测和翘曲控制，是先进封装良率的核心约束。",
        "推理阶段利润贡献更直接，推理瓶颈偏存储与系统成本；ASIC、HBM、大显存 GPU、CPO/光通信和低成本云推理能力受益。",
    ],
    "local_preferred": ["GOOGL", "AMD", "AVGO", "GLW", "BESIY", "TOELY", "000660.KS"],
    "local_avoid_or_reduce": ["NVDA", "ORCL", "MSFT"],
}


HOLDINGS = {
    "QQQI": {"name": "QQQI", "cost": 46.58, "weight_pct": 10.54, "bucket": "AI产业链"},
    "GOOGL": {"name": "谷歌", "cost": 304.0, "weight_pct": 7.94, "bucket": "AI产业链"},
    "AVGO": {"name": "博通", "cost": 459.0, "weight_pct": 5.32, "bucket": "AI产业链"},
    "TOELY": {"name": "东京电子ADR", "cost": None, "weight_pct": 6.59, "bucket": "AI产业链"},
    "BESIY": {"name": "BESI ADR", "cost": None, "weight_pct": 5.34, "bucket": "AI产业链"},
    "AMD": {"name": "AMD", "cost": 536.0, "weight_pct": 5.24, "bucket": "AI产业链"},
    "GLW": {"name": "康宁", "cost": 195.0, "weight_pct": 5.56, "bucket": "AI产业链"},
    "000660.KS": {"name": "海力士", "cost": 2890000.0, "weight_pct": 5.19, "bucket": "AI产业链"},
    "INTC": {"name": "英特尔", "cost": 137.0, "weight_pct": 5.19, "bucket": "AI产业链"},
    "DXJ": {"name": "日本对冲ETF", "cost": 142.8, "weight_pct": 13.91, "bucket": "日韩ETF"},
    "EWY": {"name": "韩国ETF", "cost": 147.44, "weight_pct": 17.98, "bucket": "日韩ETF"},
    "3441.HK": {"name": "03441.HK", "cost": 11.2, "weight_pct": 6.67, "bucket": "红利"},
    "XLE": {"name": "能源ETF", "cost": 56.57, "weight_pct": 2.64, "bucket": "滞涨风险对冲"},
    "IAU": {"name": "黄金ETF", "cost": 52.7, "weight_pct": 2.66, "bucket": "滞涨风险对冲"},
}


AI_CANDIDATES = [
    {
        "ticker": "NVDA",
        "name": "NVIDIA",
        "segment": "GPU / AI accelerator",
        "source": "主动扩展: GPU 训练与推理核心",
        "asset_type": "high_beta_stock",
        "industry_score_base": 33,
    },
    {
        "ticker": "AVGO",
        "name": "Broadcom",
        "segment": "ASIC / CPO / networking",
        "source": "本地文件+主动扩展: ASIC与CPO",
        "asset_type": "high_beta_stock",
        "industry_score_base": 35,
    },
    {
        "ticker": "AMD",
        "name": "AMD",
        "segment": "GPU / CPU / inference",
        "source": "本地文件+主动扩展: 大显存推理GPU与CPU占比提升",
        "asset_type": "high_beta_stock",
        "industry_score_base": 33,
    },
    {
        "ticker": "GOOGL",
        "name": "Alphabet",
        "segment": "TPU / cloud inference",
        "source": "本地文件+主动扩展: TPU+XLA低成本推理",
        "asset_type": "high_beta_stock",
        "industry_score_base": 34,
    },
    {
        "ticker": "TSM",
        "name": "TSMC ADR",
        "segment": "foundry / CoWoS",
        "source": "主动扩展: 先进制程与CoWoS",
        "asset_type": "high_beta_stock",
        "industry_score_base": 34,
    },
    {
        "ticker": "MU",
        "name": "Micron",
        "segment": "HBM / memory",
        "source": "主动扩展: HBM供给瓶颈",
        "asset_type": "high_beta_stock",
        "industry_score_base": 32,
    },
    {
        "ticker": "MRVL",
        "name": "Marvell",
        "segment": "custom silicon / optical DSP",
        "source": "主动扩展: 定制芯片与光互连",
        "asset_type": "high_beta_stock",
        "industry_score_base": 31,
    },
    {
        "ticker": "ASML",
        "name": "ASML ADR",
        "segment": "lithography equipment",
        "source": "主动扩展: 前道先进制程设备",
        "asset_type": "high_beta_stock",
        "industry_score_base": 30,
    },
    {
        "ticker": "AMAT",
        "name": "Applied Materials",
        "segment": "semicap equipment",
        "source": "主动扩展: 半导体设备",
        "asset_type": "high_beta_stock",
        "industry_score_base": 29,
    },
    {
        "ticker": "LRCX",
        "name": "Lam Research",
        "segment": "semicap equipment",
        "source": "主动扩展: 存储/先进制程设备",
        "asset_type": "high_beta_stock",
        "industry_score_base": 29,
    },
    {
        "ticker": "KLAC",
        "name": "KLA",
        "segment": "inspection / metrology",
        "source": "本地文件+主动扩展: 检测量测与良率",
        "asset_type": "high_beta_stock",
        "industry_score_base": 30,
    },
    {
        "ticker": "ENTG",
        "name": "Entegris",
        "segment": "advanced materials / cleaning",
        "source": "本地文件+主动扩展: CMP/清洗/材料",
        "asset_type": "high_beta_stock",
        "industry_score_base": 30,
    },
    {
        "ticker": "ONTO",
        "name": "Onto Innovation",
        "segment": "advanced packaging metrology",
        "source": "本地文件+主动扩展: 封装检测量测",
        "asset_type": "high_beta_stock",
        "industry_score_base": 29,
    },
    {
        "ticker": "AMKR",
        "name": "Amkor",
        "segment": "advanced packaging OSAT",
        "source": "主动扩展: 先进封装代工",
        "asset_type": "high_beta_stock",
        "industry_score_base": 28,
    },
    {
        "ticker": "INTC",
        "name": "Intel",
        "segment": "foundry / glass substrate",
        "source": "本地持仓+主动扩展: 玻璃基板/代工期权",
        "asset_type": "high_beta_stock",
        "industry_score_base": 23,
    },
    {
        "ticker": "GLW",
        "name": "Corning",
        "segment": "glass substrate / optical fiber",
        "source": "本地文件+持仓: 玻璃基板与光通信材料",
        "asset_type": "high_beta_stock",
        "industry_score_base": 28,
    },
    {
        "ticker": "COHR",
        "name": "Coherent",
        "segment": "optical transceivers / lasers",
        "source": "主动扩展: 光通信/CPO瓶颈",
        "asset_type": "high_beta_stock",
        "industry_score_base": 31,
    },
    {
        "ticker": "LITE",
        "name": "Lumentum",
        "segment": "optical components",
        "source": "主动扩展: 光通信",
        "asset_type": "high_beta_stock",
        "industry_score_base": 28,
    },
    {
        "ticker": "VRT",
        "name": "Vertiv",
        "segment": "liquid cooling / power",
        "source": "主动扩展: 液冷/温控/电力瓶颈",
        "asset_type": "high_beta_stock",
        "industry_score_base": 34,
    },
    {
        "ticker": "ETN",
        "name": "Eaton",
        "segment": "power equipment",
        "source": "主动扩展: 数据中心电力设备",
        "asset_type": "high_beta_stock",
        "industry_score_base": 31,
    },
    {
        "ticker": "GEV",
        "name": "GE Vernova",
        "segment": "grid / power generation",
        "source": "主动扩展: 电网与发电设备",
        "asset_type": "high_beta_stock",
        "industry_score_base": 30,
    },
    {
        "ticker": "CEG",
        "name": "Constellation Energy",
        "segment": "nuclear / power supply",
        "source": "主动扩展: AI数据中心核电/电力",
        "asset_type": "high_beta_stock",
        "industry_score_base": 30,
    },
    {
        "ticker": "SMH",
        "name": "VanEck Semiconductor ETF",
        "segment": "semiconductor ETF",
        "source": "主动扩展: 半导体Beta工具",
        "asset_type": "sector_etf",
        "industry_score_base": 29,
    },
    {
        "ticker": "QQQI",
        "name": "NEOS Nasdaq-100 High Income ETF",
        "segment": "Nasdaq income ETF",
        "source": "本地持仓: 纳指收益增强",
        "asset_type": "sector_etf",
        "industry_score_base": 22,
    },
]


DEFENSE_CANDIDATES = [
    {
        "ticker": "IAU",
        "name": "iShares Gold Trust",
        "segment": "gold",
        "source": "本地持仓+宏观通胀对冲",
        "asset_type": "hedge_etf",
        "macro_score_base": 34,
        "hedge_role": "通胀/地缘冲突/实际利率回落",
    },
    {
        "ticker": "GLD",
        "name": "SPDR Gold Shares",
        "segment": "gold",
        "source": "主动扩展: 黄金流动性工具",
        "asset_type": "hedge_etf",
        "macro_score_base": 34,
        "hedge_role": "通胀/地缘冲突/实际利率回落",
    },
    {
        "ticker": "XLE",
        "name": "Energy Select Sector SPDR",
        "segment": "energy",
        "source": "本地持仓+宏观能源通胀对冲",
        "asset_type": "hedge_etf",
        "macro_score_base": 35,
        "hedge_role": "能源通胀/中东供应冲击",
    },
    {
        "ticker": "USO",
        "name": "United States Oil Fund",
        "segment": "oil",
        "source": "主动扩展: 原油冲击对冲",
        "asset_type": "hedge_etf",
        "macro_score_base": 31,
        "hedge_role": "油价上行风险",
    },
    {
        "ticker": "TLT",
        "name": "iShares 20+ Year Treasury Bond ETF",
        "segment": "long duration treasury",
        "source": "主动扩展: 衰退/降息对冲",
        "asset_type": "hedge_etf",
        "macro_score_base": 21,
        "hedge_role": "衰退或降息预期升温",
    },
    {
        "ticker": "IEF",
        "name": "iShares 7-10 Year Treasury Bond ETF",
        "segment": "intermediate treasury",
        "source": "主动扩展: 温和避险",
        "asset_type": "hedge_etf",
        "macro_score_base": 23,
        "hedge_role": "增长放缓/利率下行",
    },
    {
        "ticker": "SHY",
        "name": "iShares 1-3 Year Treasury Bond ETF",
        "segment": "short treasury",
        "source": "主动扩展: 现金等价物",
        "asset_type": "hedge_etf",
        "macro_score_base": 28,
        "hedge_role": "高利率防守/现金替代",
    },
    {
        "ticker": "BIL",
        "name": "SPDR Bloomberg 1-3 Month T-Bill ETF",
        "segment": "T-bills",
        "source": "主动扩展: 现金等价物",
        "asset_type": "hedge_etf",
        "macro_score_base": 29,
        "hedge_role": "高利率现金替代",
    },
    {
        "ticker": "UUP",
        "name": "Invesco DB US Dollar Index Bullish Fund",
        "segment": "US dollar",
        "source": "主动扩展: 强美元/避险工具",
        "asset_type": "hedge_etf",
        "macro_score_base": 28,
        "hedge_role": "美元走强/全球避险",
    },
    {
        "ticker": "SCHD",
        "name": "Schwab US Dividend Equity ETF",
        "segment": "dividend quality",
        "source": "主动扩展: 红利防守",
        "asset_type": "hedge_etf",
        "macro_score_base": 24,
        "hedge_role": "波动下降/股息防守",
    },
    {
        "ticker": "USMV",
        "name": "iShares MSCI USA Min Vol Factor ETF",
        "segment": "min volatility equity",
        "source": "主动扩展: 低波动权益盾牌",
        "asset_type": "hedge_etf",
        "macro_score_base": 23,
        "hedge_role": "权益回撤缓冲",
    },
]


HOLDING_REVIEW_CANDIDATES = [
    {
        "ticker": "BESIY",
        "name": "BE Semiconductor Industries ADR",
        "segment": "hybrid bonding / advanced packaging",
        "source": "本地持仓映射: BESI",
        "asset_type": "high_beta_stock",
        "industry_score_base": 32,
    },
    {
        "ticker": "TOELY",
        "name": "Tokyo Electron ADR",
        "segment": "semicap equipment",
        "source": "本地持仓映射: 东京电子",
        "asset_type": "high_beta_stock",
        "industry_score_base": 30,
    },
    {
        "ticker": "000660.KS",
        "name": "SK Hynix",
        "segment": "HBM / memory",
        "source": "本地持仓映射: 海力士",
        "asset_type": "high_beta_stock",
        "industry_score_base": 34,
    },
    {
        "ticker": "DXJ",
        "name": "WisdomTree Japan Hedged Equity ETF",
        "segment": "Japan hedged equity",
        "source": "本地持仓: 日本对冲ETF",
        "asset_type": "sector_etf",
        "industry_score_base": 18,
    },
    {
        "ticker": "EWY",
        "name": "iShares MSCI South Korea ETF",
        "segment": "Korea equity",
        "source": "本地持仓: 韩国ETF",
        "asset_type": "sector_etf",
        "industry_score_base": 20,
    },
    {
        "ticker": "3441.HK",
        "name": "CSOP EWSELECT ETF",
        "segment": "Hong Kong dividend ETF",
        "source": "本地持仓映射: 03441.HK",
        "asset_type": "sector_etf",
        "industry_score_base": 16,
    },
]


def safe_float(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def round_or_none(value, digits=2):
    value = safe_float(value)
    if value is None:
        return None
    return round(value, digits)


def fmt(value, digits=2, suffix=""):
    value = safe_float(value)
    if value is None:
        return "NA"
    return f"{value:,.{digits}f}{suffix}"


def fmt_pct(value, digits=1):
    value = safe_float(value)
    if value is None:
        return "NA"
    return f"{value:.{digits}f}%"


def compact_money(value):
    value = safe_float(value)
    if value is None:
        return "NA"
    abs_v = abs(value)
    if abs_v >= 1e12:
        return f"${value/1e12:.2f}T"
    if abs_v >= 1e9:
        return f"${value/1e9:.1f}B"
    if abs_v >= 1e6:
        return f"${value/1e6:.1f}M"
    return f"${value:,.0f}"


def normalize_history(raw, ticker):
    if raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        if ticker in raw.columns.get_level_values(0):
            df = raw[ticker].copy()
        elif ticker in raw.columns.get_level_values(-1):
            df = raw.xs(ticker, axis=1, level=-1).copy()
        else:
            return pd.DataFrame()
    else:
        df = raw.copy()
    df = df.dropna(how="all")
    if "Close" not in df.columns or "Volume" not in df.columns:
        return pd.DataFrame()
    return df


def calc_rsi(close, window=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def revenue_growth_yoy(ticker_obj):
    try:
        stmt = ticker_obj.quarterly_income_stmt
        if stmt is None or stmt.empty:
            return None
        if "Total Revenue" not in stmt.index:
            return None
        revenue = stmt.loc["Total Revenue"].dropna()
        if len(revenue) < 5:
            return None
        latest = safe_float(revenue.iloc[0])
        year_ago = safe_float(revenue.iloc[4])
        if latest is None or year_ago in (None, 0):
            return None
        return (latest / year_ago - 1) * 100
    except Exception:
        return None


def get_info(ticker_obj):
    try:
        return ticker_obj.get_info()
    except Exception:
        try:
            return ticker_obj.info
        except Exception:
            return {}


def collect_market_data(candidates):
    yf.set_tz_cache_location(str(CACHE_DIR))
    tickers = sorted({item["ticker"] for item in candidates})
    raw = yf.download(
        tickers=tickers,
        period="1y",
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        threads=True,
        progress=False,
        timeout=30,
    )
    market = {}
    errors = {}
    for ticker in tickers:
        df = normalize_history(raw, ticker)
        if df.empty or len(df.dropna(how="all")) < 60:
            try:
                df = yf.Ticker(ticker).history(period="1y", interval="1d", auto_adjust=False)
            except Exception:
                df = pd.DataFrame()
        if df.empty:
            market[ticker] = {"ticker": ticker, "data_status": "no_history"}
            errors[ticker] = "No historical data returned"
            continue
        close = df["Close"].dropna()
        volume = df["Volume"].dropna()
        if len(close) < 60:
            market[ticker] = {"ticker": ticker, "data_status": "insufficient_history"}
            errors[ticker] = f"Only {len(close)} close observations returned"
            continue

        latest_close = safe_float(close.iloc[-1])
        latest_date = close.index[-1].strftime("%Y-%m-%d")
        ret_1m = (latest_close / safe_float(close.iloc[-22]) - 1) * 100 if len(close) >= 22 and safe_float(close.iloc[-22]) else None
        ma20 = safe_float(close.rolling(20).mean().iloc[-1])
        ma50 = safe_float(close.rolling(50).mean().iloc[-1])
        ma200 = safe_float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None
        rsi14 = safe_float(calc_rsi(close, 14).iloc[-1])
        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        bb_upper = safe_float((bb_mid + 2 * bb_std).iloc[-1])
        bb_lower = safe_float((bb_mid - 2 * bb_std).iloc[-1])
        adv20_shares = safe_float(volume.tail(20).mean())
        adv20_dollar = adv20_shares * latest_close if adv20_shares is not None and latest_close is not None else None
        ma50_dev = (latest_close / ma50 - 1) * 100 if latest_close is not None and ma50 not in (None, 0) else None

        ticker_obj = yf.Ticker(ticker)
        info = get_info(ticker_obj)
        fast = {}
        try:
            fast = dict(ticker_obj.fast_info)
        except Exception:
            fast = {}
        market_cap = (
            safe_float(info.get("marketCap"))
            or safe_float(fast.get("marketCap"))
            or safe_float(info.get("totalAssets"))
            or safe_float(info.get("netAssets"))
        )
        forward_pe = safe_float(info.get("forwardPE"))
        quote_type = info.get("quoteType") or info.get("typeDisp") or None
        revenue_growth = revenue_growth_yoy(ticker_obj)

        market[ticker] = {
            "ticker": ticker,
            "data_status": "ok",
            "latest_date": latest_date,
            "latest_price": round_or_none(latest_close, 2),
            "return_1m_pct": round_or_none(ret_1m, 2),
            "ma20": round_or_none(ma20, 2),
            "ma50": round_or_none(ma50, 2),
            "ma200": round_or_none(ma200, 2),
            "rsi14": round_or_none(rsi14, 2),
            "bollinger_upper": round_or_none(bb_upper, 2),
            "bollinger_lower": round_or_none(bb_lower, 2),
            "avg_volume_20d": round_or_none(adv20_shares, 0),
            "avg_dollar_volume_20d": round_or_none(adv20_dollar, 0),
            "market_cap": round_or_none(market_cap, 0),
            "forward_pe": round_or_none(forward_pe, 2),
            "revenue_growth_latest_q_yoy_pct": round_or_none(revenue_growth, 2),
            "ma50_deviation_pct": round_or_none(ma50_dev, 2),
            "quote_type": quote_type,
            "source": "Yahoo Finance via yfinance",
        }
    return market, errors


def asset_is_etf(item):
    return item["asset_type"] in {"sector_etf", "hedge_etf"}


def hard_filter(item, metrics):
    if metrics.get("data_status") != "ok":
        return False, "数据不足，无法输出建仓"
    is_etf = asset_is_etf(item)
    market_cap = safe_float(metrics.get("market_cap"))
    adv = safe_float(metrics.get("avg_dollar_volume_20d"))
    if item.get("review_only"):
        return True, "持仓审查项，非美/ADR映射不作为美股新建仓输出"
    if not is_etf and (market_cap is None or market_cap < 2_000_000_000):
        return False, "总市值低于20亿美元或缺失"
    if not is_etf and (adv is None or adv <= 50_000_000):
        return False, "20日日均成交额低于5000万美元或缺失"
    return True, "通过硬过滤"


def technical_score(item, metrics):
    if metrics.get("data_status") != "ok":
        return 0, ["数据不足"]
    price = safe_float(metrics.get("latest_price"))
    ma20 = safe_float(metrics.get("ma20"))
    ma50 = safe_float(metrics.get("ma50"))
    ma200 = safe_float(metrics.get("ma200"))
    rsi = safe_float(metrics.get("rsi14"))
    dev = safe_float(metrics.get("ma50_deviation_pct"))
    score = 0
    notes = []
    if price is not None and ma50 is not None and price > ma50:
        score += 12
        notes.append("价格站上MA50")
    elif price is not None and ma50 is not None:
        notes.append("价格位于MA50下方")
    if ma20 is not None and ma50 is not None and ma20 > ma50:
        score += 6
        notes.append("MA20高于MA50")
    if price is not None and ma200 is not None and price > ma200:
        score += 6
        notes.append("价格站上MA200")
    if ma50 is not None and ma200 is not None and ma50 > ma200:
        score += 5
        notes.append("MA50高于MA200")
    if rsi is not None:
        if 45 <= rsi <= 70:
            score += 6
            notes.append("RSI处于健康区间")
        elif 70 < rsi < 80:
            score += 3
            notes.append("RSI偏热但未极端")
        elif rsi < 40:
            score -= 4
            notes.append("RSI偏弱")
    if dev is not None:
        if 0 <= dev <= 12:
            score += 5
            notes.append("MA50乖离温和")
        elif dev < 0:
            score -= 3
            notes.append("MA50乖离为负")

    extreme, extreme_reason = is_extreme(item, metrics)
    if price is not None and ma50 is not None and price < ma50:
        score = 0
        notes.append("有效跌破MA50，技术分归零")
    elif extreme:
        score = max(0, score - 15)
        notes.append(f"极值惩罚: {extreme_reason}")
    return max(0, min(35, score)), notes


def is_extreme(item, metrics):
    rsi = safe_float(metrics.get("rsi14"))
    dev = safe_float(metrics.get("ma50_deviation_pct"))
    if item["asset_type"] in {"sector_etf", "hedge_etf"}:
        if rsi is not None and rsi >= 80:
            return True, "ETF/对冲资产RSI>=80"
        if dev is not None and dev > 15:
            return True, "ETF/对冲资产向上偏离MA50超过15%"
    else:
        if rsi is not None and rsi >= 85:
            return True, "高弹性科技股RSI>=85"
        if dev is not None and dev > 35:
            return True, "高弹性科技股向上偏离MA50超过35%"
    return False, ""


def macro_score_for_ai(metrics):
    score = 18
    pe = safe_float(metrics.get("forward_pe"))
    if pe is not None and pe > 60:
        score -= 4
    elif pe is not None and pe < 30:
        score += 2
    rev = safe_float(metrics.get("revenue_growth_latest_q_yoy_pct"))
    if rev is not None and rev > 20:
        score += 2
    elif rev is not None and rev < 0:
        score -= 2
    return max(0, min(25, score))


def macro_score_for_defense(item, metrics):
    base = item.get("macro_score_base", 25)
    if item["ticker"] in {"IAU", "GLD", "XLE", "USO", "BIL", "SHY", "UUP"}:
        base += 2
    if item["ticker"] in {"TLT", "IEF"}:
        base -= 3
    return max(0, min(40, base))


def executable_adjustment(item, metrics, action, passed, extreme):
    if metrics.get("data_status") != "ok" or not passed:
        return -35, ["数据或硬过滤不满足执行条件"]
    price = safe_float(metrics.get("latest_price"))
    ma20 = safe_float(metrics.get("ma20"))
    ma50 = safe_float(metrics.get("ma50"))
    ma200 = safe_float(metrics.get("ma200"))
    rsi = safe_float(metrics.get("rsi14"))
    dev = safe_float(metrics.get("ma50_deviation_pct"))
    score = 0
    notes = []
    if price is not None and ma50 is not None:
        if price >= ma50:
            score += 8
            notes.append("站上MA50，具备右侧基础")
            if dev is not None and 0 <= dev <= 8:
                score += 10
                notes.append("距离MA50较近，买点可执行")
            elif dev is not None and 8 < dev <= 18:
                score += 2
                notes.append("趋势强但买点偏高")
            elif dev is not None and dev > 18:
                score -= 8
                notes.append("乖离偏大，等待回踩")
        else:
            score -= 18
            notes.append("跌破MA50，不执行新增买入")
    if price is not None and ma20 is not None and ma50 is not None and ma20 > ma50 and price > ma20:
        score += 4
        notes.append("短期趋势延续")
    if price is not None and ma200 is not None and price < ma200:
        score -= 12
        notes.append("低于MA200，风险收益结构差")
    if rsi is not None:
        if 45 <= rsi <= 68:
            score += 6
            notes.append("RSI处于可操作区")
        elif 68 < rsi < 80:
            score -= 2
            notes.append("RSI偏热，降低追入优先级")
        elif rsi < 40:
            score -= 8
            notes.append("动量偏弱")
    if extreme:
        score -= 25
        notes.append("触发极值惩罚")
    if action in {"破位清仓/规避", "风险处置", "剔除"}:
        score -= 25
        notes.append("动作状态不适合新增风险")
    elif action == "观察":
        score -= 8
        notes.append("仅观察，等待触发条件")
    return score, notes


def target_weight_for_item(item, metrics, action, executable_score):
    current = safe_float((HOLDINGS.get(item["ticker"]) or {}).get("weight_pct"))
    if current is None:
        if action == "右侧持有/回踩加仓" and executable_score >= 75:
            return 3.0, "新建观察仓2%-3%"
        if action == "右侧持有/回踩加仓" and executable_score >= 65:
            return 1.5, "小仓试探1%-2%"
        return 0.0, "暂不建仓"
    if action in {"风险处置", "破位清仓/规避"}:
        return 0.0, f"从{current:.1f}%降至0%"
    if action == "极值减仓候选":
        target = max(0.0, current * 0.75)
        return round(target, 2), f"减仓约1/4，从{current:.1f}%降至{target:.1f}%"
    if action == "观察":
        target = max(0.0, current * 0.8)
        return round(target, 2), f"降至观察仓，约{target:.1f}%"
    if executable_score >= 78:
        target = min(current + 2.0, 12.0)
        return round(target, 2), f"右侧加仓，目标{target:.1f}%"
    if executable_score >= 65:
        return round(current, 2), f"维持约{current:.1f}%"
    target = max(0.0, current * 0.85)
    return round(target, 2), f"小幅降仓至{target:.1f}%"


def score_candidates(candidates, market, side):
    scored = []
    for item in candidates:
        item = dict(item)
        metrics = market.get(item["ticker"], {"data_status": "missing"})
        passed, filter_reason = hard_filter(item, metrics)
        tech, tech_notes = technical_score(item, metrics)
        extreme, extreme_reason = is_extreme(item, metrics)
        if side == "ai":
            macro = macro_score_for_ai(metrics)
            industry = item["industry_score_base"]
        else:
            macro = macro_score_for_defense(item, metrics)
            industry = 18 if item["ticker"] in {"IAU", "GLD", "XLE", "USO", "BIL", "SHY", "UUP"} else 14
        total = macro + industry + tech
        if not passed:
            total = max(0, total - 30)
        action = classify_action(item, metrics, passed, extreme)
        trade_plan = build_trade_plan(item, metrics, action, side, extreme, extreme_reason)
        exec_adj, exec_notes = executable_adjustment(item, metrics, action, passed, extreme)
        executable_score = max(0, min(100, total + exec_adj))
        target_weight, position_advice = target_weight_for_item(item, metrics, action, executable_score)
        scored.append(
            {
                **item,
                "held": item["ticker"] in HOLDINGS,
                "holding": HOLDINGS.get(item["ticker"]),
                "hard_filter_pass": passed,
                "filter_reason": filter_reason,
                "macro_score": round_or_none(macro, 1),
                "industry_score": round_or_none(industry, 1),
                "technical_score": round_or_none(tech, 1),
                "total_score": round_or_none(total, 1),
                "executable_score": round_or_none(executable_score, 1),
                "executable_notes": exec_notes,
                "technical_notes": tech_notes,
                "extreme_flag": extreme,
                "extreme_reason": extreme_reason if extreme else None,
                "metrics": metrics,
                "action": action,
                "target_weight_pct": target_weight,
                "position_advice": position_advice,
                "trade_plan": trade_plan,
            }
        )
    return sorted(scored, key=lambda x: (x["hard_filter_pass"], x["total_score"]), reverse=True)


def classify_action(item, metrics, passed, extreme):
    if not passed:
        return "风险处置" if item["ticker"] in HOLDINGS else "剔除"
    price = safe_float(metrics.get("latest_price"))
    ma50 = safe_float(metrics.get("ma50"))
    ma200 = safe_float(metrics.get("ma200"))
    rsi = safe_float(metrics.get("rsi14"))
    if extreme:
        return "极值减仓候选"
    if price is not None and ma50 is not None and price < ma50:
        if ma200 is not None and price < ma200:
            return "破位清仓/规避"
        return "观察"
    if rsi is not None and rsi >= 75 and item["asset_type"] in {"sector_etf", "hedge_etf"}:
        return "观察"
    if price is not None and ma50 is not None and price >= ma50:
        return "右侧持有/回踩加仓"
    return "观察"


def build_trade_plan(item, metrics, action, side, extreme, extreme_reason):
    price = safe_float(metrics.get("latest_price"))
    ma20 = safe_float(metrics.get("ma20"))
    ma50 = safe_float(metrics.get("ma50"))
    ma200 = safe_float(metrics.get("ma200"))
    lower = safe_float(metrics.get("bollinger_lower"))
    if price is None:
        return {
            "entry_or_add": "NA",
            "trim_rule": "NA",
            "stop_loss": "NA",
            "invalidating_condition": "数据不足，不开新仓。",
        }

    support = ma50 if ma50 else price * 0.95
    entry_level = max(support, price * 0.97)
    if ma20 and price > ma20:
        entry = f"不追高；等待回踩 MA20/MA50 区间 ${min(ma20, price):.2f}-${support:.2f} 后缩量企稳并重新放量突破当日高点。"
    elif ma50 and price >= ma50:
        entry = f"价格仍在 MA50 上方，回踩 ${support:.2f} 附近缩量企稳时分批建仓/加仓。"
    else:
        entry = f"仅观察；需先收复 MA50 ${support:.2f} 并连续2日站稳后，才允许右侧建仓。"

    if item["asset_type"] in {"sector_etf", "hedge_etf"}:
        trim = "若偏离 MA50 超过15%且 RSI 进入超买区，削减1/4仓位；触发极值后禁止追高。"
    else:
        trim = "若偏离 MA50 达35%-40%或 RSI>=85，削减1/4仓位或收回本金，保留底仓跟随趋势。"
    if extreme:
        trim = f"已触发极值: {extreme_reason}；立即进入减仓候选，不新增风险敞口。"

    stop_candidates = [v for v in [ma50 * 0.97 if ma50 else None, ma200 * 0.98 if ma200 else None, lower * 0.98 if lower else None] if v]
    stop = min(stop_candidates) if stop_candidates else price * 0.9
    if action in {"破位清仓/规避", "风险处置"}:
        stop_text = f"若无法快速收复 MA50 ${ma50:.2f}，按破位处理；跌破 ${stop:.2f} 强制清仓。" if ma50 else f"跌破 ${stop:.2f} 强制清仓。"
    else:
        stop_text = f"有效跌破 MA50 后技术分归零；跌破 ${stop:.2f} 或宏观/产业逻辑被证伪时强制清仓。"

    invalidation = "AI资本开支下修、订单/毛利率恶化或Fed进一步转鹰导致估值压缩。"
    if side == "defense":
        invalidation = "通胀压力快速回落且风险资产重新右侧扩张时，防守仓需降至目标下限。"

    return {
        "entry_or_add": entry,
        "trim_rule": trim,
        "stop_loss": stop_text,
        "stop_level": round_or_none(stop, 2),
        "entry_reference_level": round_or_none(entry_level, 2),
        "invalidating_condition": invalidation,
    }


def table_rows(items, side):
    rows = []
    for x in items:
        m = x["metrics"]
        holding = x.get("holding") or {}
        rows.append(
            "<tr>"
            f"<td>{x['ticker']}</td>"
            f"<td>{x['name']}</td>"
            f"<td>{x['segment']}</td>"
            f"<td>{fmt(holding.get('weight_pct'), 1)}%</td>"
            f"<td>{fmt(m.get('latest_price'))}</td>"
            f"<td>{fmt_pct(m.get('return_1m_pct'))}</td>"
            f"<td>{fmt(m.get('ma50'))}</td>"
            f"<td>{fmt(m.get('rsi14'), 1)}</td>"
            f"<td>{fmt_pct(m.get('ma50_deviation_pct'))}</td>"
            f"<td>{compact_money(m.get('avg_dollar_volume_20d'))}</td>"
            f"<td>{compact_money(m.get('market_cap'))}</td>"
            f"<td>{fmt(m.get('forward_pe'), 1)}</td>"
            f"<td>{fmt_pct(m.get('revenue_growth_latest_q_yoy_pct'))}</td>"
            f"<td>{fmt(x['macro_score'], 1)} / {fmt(x['industry_score'], 1)} / {fmt(x['technical_score'], 1)}</td>"
            f"<td><b>{fmt(x['total_score'], 1)}</b></td>"
            f"<td><b>{fmt(x.get('executable_score'), 1)}</b></td>"
            f"<td>{x['action']}</td>"
            f"<td>{fmt(x.get('target_weight_pct'), 1)}%</td>"
            f"<td>{x.get('position_advice', '')}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def action_cards(items, limit=None, sort_key="executable_score"):
    selected = [x for x in items if x["action"] not in {"剔除"} and x["hard_filter_pass"]]
    selected = sorted(selected, key=lambda x: safe_float(x.get(sort_key)) or 0, reverse=True)
    if limit:
        selected = selected[:limit]
    cards = []
    for x in selected:
        p = x["trade_plan"]
        cards.append(
            f"""
            <article class="card">
                <div class="card-head">
                    <h3>{x['ticker']} <span>{x['name']}</span></h3>
                    <b>{x['action']}</b>
                </div>
                <p class="muted">{x['segment']} | 综合分 {fmt(x['total_score'], 1)} | 可执行分 {fmt(x.get('executable_score'), 1)} | {x.get('position_advice', '')}</p>
                <p><strong>买点:</strong> {p['entry_or_add']}</p>
                <p><strong>极值减仓:</strong> {p['trim_rule']}</p>
                <p><strong>止损:</strong> {p['stop_loss']}</p>
            </article>
            """
        )
    return "\n".join(cards)


def extreme_list(items):
    xs = [x for x in items if x["extreme_flag"]]
    if not xs:
        return "<p class='muted'>当前无标的触发分层极值规则；仍禁止在偏离MA50过大的单日放量上涨后追高。</p>"
    return "\n".join(
        f"<li><b>{x['ticker']}</b> {x['name']}: {x['extreme_reason']}，动作={x['action']}。</li>" for x in xs
    )


def risk_disposals(items):
    xs = [x for x in items if x["held"] and not x["hard_filter_pass"]]
    if not xs:
        return "<p class='muted'>已持仓标的中未发现因市值/流动性硬过滤触发的强制风险处置项。</p>"
    return "\n".join(f"<li><b>{x['ticker']}</b>: {x['filter_reason']}。</li>" for x in xs)


def table_header(context):
    name_col = "对冲角色" if context == "defense" else "细分主线"
    return (
        "<thead><tr>"
        "<th>代码</th><th>名称</th>"
        f"<th>{name_col}</th>"
        "<th>当前权重</th><th>最新价</th><th>1个月</th><th>MA50</th><th>RSI</th><th>MA50乖离</th>"
        "<th>20日成交额</th><th>市值/资产</th><th>Forward P/E</th><th>近季营收YoY</th>"
        "<th>宏观/产业/技术</th><th>综合分</th><th>可执行分</th><th>动作</th><th>目标权重</th><th>仓位建议</th>"
        "</tr></thead>"
    )


def table_block(items, context):
    return f"""
    <div class="table-wrap">
      <table>
        {table_header(context)}
        <tbody>{table_rows(items, context)}</tbody>
      </table>
    </div>
    """


def current_holdings(ai_scored, defense_scored, holding_review):
    merged = {}
    for item in ai_scored + defense_scored + holding_review:
        if item.get("held"):
            merged[item["ticker"]] = item
    return sorted(merged.values(), key=lambda x: safe_float(x.get("executable_score")) or 0, reverse=True)


def executable_ranking(items):
    actionable = [x for x in items if x["hard_filter_pass"] and x["action"] not in {"剔除"}]
    return sorted(actionable, key=lambda x: safe_float(x.get("executable_score")) or 0, reverse=True)


def generate_html(ai_scored, defense_scored, holding_review, market_errors):
    holdings = current_holdings(ai_scored, defense_scored, holding_review)
    ai_comprehensive = [x for x in ai_scored if x["hard_filter_pass"]]
    ai_executable = executable_ranking(ai_scored)
    def_comprehensive = [x for x in defense_scored if x["hard_filter_pass"]]
    def_executable = executable_ranking(defense_scored)
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>宏观-产业-结构 V4.1 美股AI组合战术报告 {REPORT_DATE}</title>
<style>
:root {{
  --bg: #f6f7f9;
  --ink: #17202a;
  --muted: #64707d;
  --line: #d9dee5;
  --panel: #ffffff;
  --ai: #0f766e;
  --def: #7c3aed;
  --warn: #b45309;
  --bad: #b91c1c;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", Arial, sans-serif;
  color: var(--ink);
  background: var(--bg);
  line-height: 1.55;
}}
header {{
  padding: 28px 32px;
  background: #111827;
  color: #f9fafb;
}}
header h1 {{ margin: 0 0 8px; font-size: 28px; letter-spacing: 0; }}
header p {{ margin: 0; color: #d1d5db; max-width: 1180px; }}
main {{ padding: 24px 32px 48px; max-width: 1480px; margin: 0 auto; }}
section {{ margin: 0 0 24px; }}
h2 {{ font-size: 22px; margin: 0 0 12px; }}
h3 {{ font-size: 17px; margin: 0; }}
.grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }}
.panel, .card {{
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 16px;
}}
.panel.ai {{ border-top: 4px solid var(--ai); }}
.panel.def {{ border-top: 4px solid var(--def); }}
.panel.hold {{ border-top: 4px solid #2563eb; }}
.kpi {{ display: flex; flex-direction: column; gap: 6px; }}
.kpi b {{ font-size: 20px; }}
.muted {{ color: var(--muted); }}
.small {{ font-size: 13px; }}
table {{
  width: 100%;
  border-collapse: collapse;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  overflow: hidden;
  display: table;
}}
th, td {{
  padding: 9px 10px;
  border-bottom: 1px solid var(--line);
  text-align: left;
  vertical-align: top;
  font-size: 13px;
}}
th {{ background: #eef2f7; color: #374151; position: sticky; top: 0; }}
tr:last-child td {{ border-bottom: 0; }}
.table-wrap {{ overflow-x: auto; border-radius: 8px; }}
.cards {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
.card-head {{ display: flex; justify-content: space-between; gap: 12px; align-items: start; }}
.card-head span {{ display: block; color: var(--muted); font-size: 13px; font-weight: 500; }}
.card-head b {{ color: var(--ai); white-space: nowrap; }}
.def .card-head b {{ color: var(--def); }}
.warn {{ color: var(--warn); }}
.bad {{ color: var(--bad); }}
ul {{ margin: 8px 0 0 20px; padding: 0; }}
li {{ margin-bottom: 6px; }}
@media (max-width: 980px) {{
  header, main {{ padding-left: 16px; padding-right: 16px; }}
  .grid, .cards {{ grid-template-columns: 1fr; }}
  th, td {{ font-size: 12px; }}
}}
</style>
</head>
<body>
<header>
  <h1>宏观-产业-结构 V4.1 美股 AI 组合战术报告</h1>
  <p>生成日期：{REPORT_DATE}。数据源：Yahoo Finance/yfinance、Fed、BLS、BEA；报告拆分为当前持仓建议、AI产业链标的、宏观对冲标的。</p>
</header>
<main>
  <section class="grid">
    <div class="panel">
      <div class="kpi"><span class="muted">宏观天象</span><b>{MACRO_REGIME['label']}</b><span>{MACRO_REGIME['stance']}</span></div>
    </div>
    <div class="panel">
      <div class="kpi"><span class="muted">建议阵型</span><b>进攻 {MACRO_REGIME['offense_weight_target']:.0%} / 防守 {MACRO_REGIME['defense_weight_target']:.0%} / 现金 {MACRO_REGIME['cash_weight_target']:.0%}</b><span>在高利率与通胀反弹下，进攻仓位只做右侧，不做左侧摊平。</span></div>
    </div>
    <div class="panel">
      <div class="kpi"><span class="muted">硬过滤</span><b>个股市值≥20亿美元，20日日均成交额&gt;5000万美元</b><span>ETF/对冲工具豁免流动性门槛；未通过的非持仓不输出建仓。</span></div>
    </div>
  </section>

  <section class="panel">
    <h2>宏观扫描</h2>
    <ul>
      <li>Fed：6月17日维持联邦基金目标区间 3.50%-3.75%，SEP 将 2026 年政策利率中位数上修至 3.8%。</li>
      <li>CPI：5月 CPI 同比 4.2%，核心 CPI 同比 2.9%，能源同比 23.5%，通胀反弹来自能源冲击。</li>
      <li>PCE：4月 PCE 同比 3.8%，核心 PCE 同比 3.3%，仍高于 2% 目标。</li>
      <li>就业：5月非农新增 17.2 万，失业率 4.3%，尚未进入衰退型坍塌。</li>
    </ul>
  </section>

  <section class="panel hold">
    <h2>第一部分：当前持仓建议</h2>
    <p class="muted">覆盖本地 `持仓.md` 中所有可映射标的。这里优先回答“当前仓位怎么调”，所以按可执行分排序，并给出目标权重或调整幅度。</p>
    <h3>当前持仓评分榜</h3>
    {table_block(holdings, "ai")}
    <h3>当前持仓动作表</h3>
    <div class="cards">{action_cards(holdings, limit=None)}</div>
    <h3>已持仓未通过硬过滤或数据异常</h3>
    <ul>{risk_disposals(holdings)}</ul>
  </section>

  <section class="panel ai">
    <h2>第二部分：AI 产业链标的</h2>
    <p class="muted">产业 Beta：算力基础设施、HBM/ASIC、先进封装、液冷电力、光通信。综合分看质量，可执行分看当前是否适合动作。</p>
    <h3>AI 产业链综合分榜单</h3>
    {table_block(ai_comprehensive, "ai")}
    <h3>AI 产业链可执行分榜单</h3>
    {table_block(ai_executable, "ai")}
    <div class="cards">{action_cards(ai_executable, limit=10)}</div>
    <h3>情绪过热高危名单</h3>
    <ul>{extreme_list(ai_comprehensive)}</ul>
  </section>

  <section class="panel def">
    <h2>第三部分：宏观对冲标的</h2>
    <p class="muted">当前宏观天象偏通胀反弹与高利率压制，综合榜看宏观适配度，可执行榜看买入/再平衡时机。</p>
    <h3>对冲标的综合分榜单</h3>
    {table_block(def_comprehensive, "defense")}
    <h3>对冲标的可执行分榜单</h3>
    {table_block(def_executable, "defense")}
    <div class="cards def">{action_cards(def_executable, limit=8)}</div>
  </section>

  <section class="panel">
    <h2>数据完整度</h2>
    <h3>数据抓取异常</h3>
    <p class="muted small">{json.dumps(market_errors, ensure_ascii=False) if market_errors else "无核心抓取异常；个别ETF的估值或营收字段按NA处理。"}</p>
  </section>
</main>
</body>
</html>
"""
    HTML_PATH.write_text(html, encoding="utf-8")


def generate_json(ai_scored, defense_scored, holding_review, market_errors):
    holdings = current_holdings(ai_scored, defense_scored, holding_review)
    ai_comprehensive = [x for x in ai_scored if x["hard_filter_pass"]]
    ai_executable = executable_ranking(ai_scored)
    def_comprehensive = [x for x in defense_scored if x["hard_filter_pass"]]
    def_executable = executable_ranking(defense_scored)
    raw = {
        "report_date": REPORT_DATE,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task_framework": "宏观-产业-结构 V4.1",
        "macro_regime": MACRO_REGIME,
        "macro_validation": MACRO_VALIDATION,
        "macro_sources": MACRO_SOURCES,
        "industry_thesis": INDUSTRY_THESIS,
        "holdings_constraints": HOLDINGS,
        "candidate_pool": {
            "ai_core_offense": {
                "query_logic": "合并本地AI产业链文件、本地持仓、主动扩展的美股AI产业链候选；覆盖GPU/ASIC/HBM/先进封装/设备材料/液冷电力/光通信/半导体ETF。",
                "returned_count": len(AI_CANDIDATES),
                "sources": sorted({x["source"] for x in AI_CANDIDATES}),
                "items": AI_CANDIDATES,
            },
            "macro_defense_hedge": {
                "query_logic": "按通胀反弹、衰退降息、强美元避险三类宏观天象扩展对冲ETF；当前优先通胀与现金类防守。",
                "returned_count": len(DEFENSE_CANDIDATES),
                "sources": sorted({x["source"] for x in DEFENSE_CANDIDATES}),
                "items": DEFENSE_CANDIDATES,
            },
            "holding_review_only": {
                "query_logic": "映射本地持仓中的非美/ADR/日韩ETF，用于仓位约束和风险处置审查；不纳入美股新建仓动作榜。",
                "returned_count": len(HOLDING_REVIEW_CANDIDATES),
                "sources": sorted({x["source"] for x in HOLDING_REVIEW_CANDIDATES}),
                "items": HOLDING_REVIEW_CANDIDATES,
            },
        },
        "scoring_methodology": {
            "score_formula": "综合分 = 宏观顺风共振分 + 产业景气度分 + 技术面右侧趋势分",
            "executable_score_formula": "可执行分 = 综合分 + 买点接近度 + 风险收益结构 + 流动性/持仓适配度 - 极值惩罚 - 破位惩罚",
            "hard_filter": "非ETF个股需总市值>=20亿美元且20日日均成交额>5000万美元；ETF/对冲工具豁免流动性门槛。",
            "extreme_penalty": {
                "etf_or_hedge": "RSI>=80或向上偏离MA50>15%触发极值，技术分大幅扣除并进入减仓候选。",
                "high_beta_stock": "RSI>=85或向上偏离MA50>35%触发极值，技术分大幅扣除并提示减仓。",
                "ma50_break": "任何标的有效跌破MA50，技术面分归零。",
            },
            "no_left_side_averaging": True,
        },
        "data_requirements": {
            "fields": [
                "latest_price",
                "return_1m_pct",
                "ma20",
                "ma50",
                "ma200",
                "rsi14",
                "bollinger_upper",
                "bollinger_lower",
                "avg_dollar_volume_20d",
                "market_cap",
                "forward_pe",
                "revenue_growth_latest_q_yoy_pct",
            ],
            "missing_policy": "缺失字段写入null，HTML展示为NA。",
            "market_data_source": "Yahoo Finance via yfinance",
        },
        "part_1_current_holdings": {
            "scoreboard": holdings,
            "action_table": [x for x in holdings if x["action"] not in {"剔除"}],
            "risk_disposals": [x for x in holdings if not x["hard_filter_pass"] or x["metrics"].get("data_status") != "ok"],
        },
        "part_2_ai_chain": {
            "comprehensive_score_ranking": ai_comprehensive,
            "executable_score_ranking": ai_executable,
            "overheated_high_risk": [x for x in ai_comprehensive if x["extreme_flag"]],
        },
        "part_3_macro_hedges": {
            "comprehensive_score_ranking": def_comprehensive,
            "executable_score_ranking": def_executable,
            "recommended_allocation": {
                "current_context": "当前科技与日韩权益暴露高，防守端现有XLE+IAU约5.3%，低于通胀反弹宏观天象下25%防守目标。",
                "target": {
                    "gold_IAU_or_GLD_pct": 8,
                    "energy_XLE_pct": 6,
                    "cash_like_BIL_or_SHY_pct": 6,
                    "dollar_UUP_pct": 2,
                    "duration_TLT_or_IEF_pct": 3,
                },
                "rebalance_trigger": "若CPI/PCE继续高于预期或能源继续推升通胀，将防守仓向25%靠拢；若Fed转向降息且通胀回落，降低能源/UUP、提高TLT/IEF。",
            },
        },
        "holding_review_only": {
            "ranking": holding_review,
            "action_list": [x for x in holding_review if x["action"] not in {"剔除"}],
        },
        "legacy_keys_note": "V4.1 uses part_1_current_holdings, part_2_ai_chain, and part_3_macro_hedges instead of the old two-area layout.",
        "market_data_errors": market_errors,
    }
    JSON_PATH.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    review_candidates = [dict(x, review_only=True) for x in HOLDING_REVIEW_CANDIDATES]
    candidates = AI_CANDIDATES + DEFENSE_CANDIDATES + review_candidates
    market, errors = collect_market_data(candidates)
    ai_scored = score_candidates(AI_CANDIDATES, market, "ai")
    defense_scored = score_candidates(DEFENSE_CANDIDATES, market, "defense")
    holding_review = score_candidates(review_candidates, market, "ai")
    generate_html(ai_scored, defense_scored, holding_review, errors)
    generate_json(ai_scored, defense_scored, holding_review, errors)
    print(str(HTML_PATH))
    print(str(JSON_PATH))
    print(f"AI candidates: {len(ai_scored)}, defense candidates: {len(defense_scored)}, holding review: {len(holding_review)}, errors: {len(errors)}")


if __name__ == "__main__":
    main()
