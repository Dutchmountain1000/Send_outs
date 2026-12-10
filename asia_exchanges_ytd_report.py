import os
import time
import smtplib
from pathlib import Path
from datetime import date, datetime, timedelta
from email.message import EmailMessage
from email.utils import make_msgid

import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from great_tables import GT, loc, style
from tabulate import tabulate

# --- LOAD CREDENTIALS FROM LOCAL ENV FILE ---
BASE_DIR = Path(__file__).resolve().parent


def load_env_file(filename: str) -> None:
    """Load KEY=VALUE pairs from a local env file without overriding existing env vars."""
    env_path = BASE_DIR / filename
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


# Check gemail_config.env first, then fall back to gmail_config.env if present
load_env_file("gemail_config.env")
load_env_file("gmail_config.env")

# --- CONFIGURATION ---
YEAR = date.today().year
START_DATE = f"{YEAR}-01-01"
END_DATE = (date.today() + timedelta(days=1)).isoformat()

INDICES = {
    "Nikkei 225 (Japan)": {"ticker": "^N225", "ccy": "JPY"},
    "Hang Seng (Hong Kong)": {"ticker": "^HSI", "ccy": "HKD"},
    "CSI 300 (China)": {"ticker": "000300.SS", "ccy": "CNY"},
    "KOSPI (South Korea)": {"ticker": "^KS11", "ccy": "KRW"},
    "TAIEX (Taiwan)": {"ticker": "^TWII", "ccy": "TWD"},
    "Nifty 50 (India)": {"ticker": "^NSEI", "ccy": "INR"},
    "STI (Singapore)": {"ticker": "^STI", "ccy": "SGD"},
    "S&P/ASX 200 (Australia)": {"ticker": "^AXJO", "ccy": "AUD"},
}

EXCHANGE_CONSTITUENTS: dict[str, dict[str, str]] = {
    "Nikkei 225 (Japan)": {
        "7203.T": "Toyota Motor",
        "6758.T": "Sony Group",
        "9984.T": "SoftBank Group",
        "8035.T": "Tokyo Electron",
        "6857.T": "Advantest",
        "9983.T": "Fast Retailing",
        "6501.T": "Hitachi",
        "8306.T": "Mitsubishi UFJ Financial",
        "8316.T": "Sumitomo Mitsui Financial",
        "8411.T": "Mizuho Financial",
        "6098.T": "Recruit Holdings",
        "4063.T": "Shin-Etsu Chemical",
        "6367.T": "Daikin Industries",
        "6861.T": "Keyence",
        "7974.T": "Nintendo",
        "4502.T": "Takeda Pharmaceutical",
        "4568.T": "Daiichi Sankyo",
        "9432.T": "NTT",
        "9433.T": "KDDI",
        "8058.T": "Mitsubishi Corp",
        "8001.T": "ITOCHU",
        "8031.T": "Mitsui & Co.",
        "7011.T": "Mitsubishi Heavy Ind.",
        "6902.T": "DENSO",
        "7267.T": "Honda Motor",
    },
    "Hang Seng (Hong Kong)": {
        "0700.HK": "Tencent Holdings",
        "9988.HK": "Alibaba Group",
        "3690.HK": "Meituan",
        "9618.HK": "JD.com",
        "1810.HK": "Xiaomi",
        "9999.HK": "NetEase",
        "9888.HK": "Baidu",
        "1211.HK": "BYD Company",
        "0005.HK": "HSBC Holdings",
        "1299.HK": "AIA Group",
        "0939.HK": "China Construction Bank",
        "1398.HK": "ICBC",
        "3988.HK": "Bank of China",
        "2318.HK": "Ping An Insurance",
        "0388.HK": "Hong Kong Exchanges",
        "0941.HK": "China Mobile",
        "0883.HK": "CNOOC",
        "0857.HK": "PetroChina",
        "0386.HK": "Sinopec",
        "0016.HK": "Sun Hung Kai Properties",
        "0001.HK": "CK Hutchison",
        "0002.HK": "CLP Holdings",
        "0003.HK": "HK & China Gas",
        "0027.HK": "Galaxy Entertainment",
        "1928.HK": "Sands China",
    },
    "CSI 300 (China)": {
        "600519.SS": "Kweichow Moutai",
        "300750.SZ": "CATL",
        "601318.SS": "Ping An Insurance",
        "600036.SS": "China Merchants Bank",
        "000858.SZ": "Wuliangye Yibin",
        "000333.SZ": "Midea Group",
        "600900.SS": "China Yangtze Power",
        "601166.SS": "Industrial Bank",
        "601398.SS": "ICBC",
        "601939.SS": "China Construction Bank",
        "601288.SS": "Agricultural Bank of China",
        "601857.SS": "PetroChina",
        "601088.SS": "China Shenhua Energy",
        "601899.SS": "Zijin Mining",
        "600276.SS": "Jiangsu Hengrui Pharma",
        "300760.SZ": "Mindray Medical",
        "002594.SZ": "BYD Company",
        "600030.SS": "CITIC Securities",
        "600887.SS": "Inner Mongolia Yili",
        "603259.SS": "WuXi AppTec",
        "688981.SS": "SMIC",
        "002415.SZ": "Hikvision",
        "600309.SS": "Wanhua Chemical",
        "601668.SS": "China State Construction",
        "601766.SS": "CRRC Corp",
    },
    "KOSPI (South Korea)": {
        "005930.KS": "Samsung Electronics",
        "000660.KS": "SK Hynix",
        "373220.KS": "LG Energy Solution",
        "207940.KS": "Samsung Biologics",
        "005380.KS": "Hyundai Motor",
        "000270.KS": "Kia Corp",
        "068270.KS": "Celltrion",
        "005490.KS": "POSCO Holdings",
        "035420.KS": "NAVER",
        "035720.KS": "Kakao",
        "105560.KS": "KB Financial Group",
        "055550.KS": "Shinhan Financial",
        "086790.KS": "Hana Financial Group",
        "051910.KS": "LG Chem",
        "006400.KS": "Samsung SDI",
        "012330.KS": "Hyundai Mobis",
        "028260.KS": "Samsung C&T",
        "032830.KS": "Samsung Life Insurance",
        "003670.KS": "POSCO Future M",
        "015760.KS": "Korea Electric Power",
        "017670.KS": "SK Telecom",
        "030200.KS": "KT Corp",
        "096770.KS": "SK Innovation",
        "010130.KS": "Korea Zinc",
        "329180.KS": "HD Hyundai Heavy Ind.",
    },
    "TAIEX (Taiwan)": {
        "2330.TW": "TSMC",
        "2317.TW": "Hon Hai (Foxconn)",
        "2454.TW": "MediaTek",
        "2382.TW": "Quanta Computer",
        "2308.TW": "Delta Electronics",
        "2881.TW": "Fubon Financial",
        "2882.TW": "Cathay Financial",
        "2891.TW": "CTBC Financial",
        "2303.TW": "United Microelectronics",
        "3711.TW": "ASE Technology",
        "2412.TW": "Chunghwa Telecom",
        "1301.TW": "Formosa Plastics",
        "1303.TW": "Nan Ya Plastics",
        "2002.TW": "China Steel",
        "2886.TW": "Mega Financial",
        "2884.TW": "E.SUN Financial",
        "3231.TW": "Wistron",
        "2357.TW": "ASUSTeK Computer",
        "3008.TW": "LARGAN Precision",
        "2345.TW": "Accton Technology",
        "6669.TW": "Wiwynn",
        "2379.TW": "Realtek Semiconductor",
        "3034.TW": "Novatek Microelectronics",
        "2603.TW": "Evergreen Marine",
        "2912.TW": "President Chain Store",
    },
    "Nifty 50 (India)": {
        "RELIANCE.NS": "Reliance Industries",
        "TCS.NS": "Tata Consultancy Services",
        "HDFCBANK.NS": "HDFC Bank",
        "ICICIBANK.NS": "ICICI Bank",
        "BHARTIARTL.NS": "Bharti Airtel",
        "INFY.NS": "Infosys",
        "SBIN.NS": "State Bank of India",
        "LICI.NS": "Life Insurance Corp",
        "ITC.NS": "ITC Limited",
        "HINDUNILVR.NS": "Hindustan Unilever",
        "LT.NS": "Larsen & Toubro",
        "BAJFINANCE.NS": "Bajaj Finance",
        "HCLTECH.NS": "HCL Technologies",
        "MARUTI.NS": "Maruti Suzuki",
        "SUNPHARMA.NS": "Sun Pharma",
        "ADANIENT.NS": "Adani Enterprises",
        "KOTAKBANK.NS": "Kotak Mahindra Bank",
        "TITAN.NS": "Titan Company",
        "ONGC.NS": "ONGC",
        "TATAMOTORS.NS": "Tata Motors",
        "NTPC.NS": "NTPC",
        "AXISBANK.NS": "Axis Bank",
        "ULTRACEMCO.NS": "UltraTech Cement",
        "WIPRO.NS": "Wipro",
        "M&M.NS": "Mahindra & Mahindra",
    },
    "STI (Singapore)": {
        "D05.SI": "DBS Group",
        "O39.SI": "OCBC Bank",
        "U11.SI": "United Overseas Bank",
        "Z74.SI": "Singtel",
        "C6L.SI": "Singapore Airlines",
        "BN4.SI": "Keppel Ltd",
        "C09.SI": "City Developments",
        "U96.SI": "Sembcorp Industries",
        "S68.SI": "Singapore Exchange",
        "S63.SI": "ST Engineering",
        "A17U.SI": "CapitaLand Ascendas REIT",
        "C38U.SI": "CapitaLand Integrated Comm.",
        "9CI.SI": "CapitaLand Investment",
        "N2IU.SI": "Mapletree Pan Asia Comm.",
        "ME8U.SI": "Mapletree Industrial Trust",
        "M44U.SI": "Mapletree Logistics Trust",
        "G13.SI": "Genting Singapore",
        "Y92.SI": "Thai Beverage",
        "F34.SI": "Wilmar International",
        "H78.SI": "Hongkong Land",
        "J36.SI": "Jardine Matheson",
        "C07.SI": "Jardine Cycle & Carriage",
        "S58.SI": "SATS Ltd",
        "V03.SI": "Venture Corp",
        "BS6.SI": "Yangzijiang Shipbuilding",
    },
    "S&P/ASX 200 (Australia)": {
        "CBA.AX": "Commonwealth Bank",
        "BHP.AX": "BHP Group",
        "CSL.AX": "CSL Limited",
        "NAB.AX": "National Australia Bank",
        "WBC.AX": "Westpac Banking",
        "ANZ.AX": "ANZ Group",
        "WES.AX": "Wesfarmers",
        "MQG.AX": "Macquarie Group",
        "GMG.AX": "Goodman Group",
        "FMG.AX": "Fortescue",
        "RIO.AX": "Rio Tinto",
        "WDS.AX": "Woodside Energy",
        "TLS.AX": "Telstra Group",
        "WOW.AX": "Woolworths Group",
        "COL.AX": "Coles Group",
        "TCL.AX": "Transurban Group",
        "ALL.AX": "Aristocrat Leisure",
        "QBE.AX": "QBE Insurance",
        "STO.AX": "Santos",
        "NCM.AX": "Newmont (ASX)",
        "NST.AX": "Northern Star Resources",
        "S32.AX": "South32",
        "REA.AX": "REA Group",
        "XRO.AX": "Xero",
        "COH.AX": "Cochlear",
    },
}

GMAIL_SENDER = os.environ["GMAIL_SENDER"]
GMAIL_APP_PASSWORD = os.environ["GMAIL_APP_PASSWORD"]
RECIPIENT_EMAIL = os.environ.get("RECIPIENT_EMAIL", GMAIL_SENDER)

MTD_CHART_PATH = BASE_DIR / "asia_exchanges_mtd_performance.png"
YTD_CHART_PATH = BASE_DIR / "asia_exchanges_ytd_performance.png"


def fetch_indices_data(start_date: str, end_date: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch YTD daily closes; return MTD % series, YTD % series, and summary table."""
    ytd_series = {}
    mtd_series = {}
    summary_rows = []

    for name, meta in INDICES.items():
        try:
            hist = yf.download(
                meta["ticker"],
                start=start_date,
                end=end_date,
                progress=False,
                auto_adjust=False,
            )
        except Exception as exc:
            print(f"Dropping {name} ({meta['ticker']}): download error ({exc})")
            continue

        if hist.empty or "Close" not in hist:
            print(f"Dropping {name} ({meta['ticker']}): no price data returned")
            continue

        close = hist["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = close.dropna()

        if len(close) < 2 or close.nunique() < 2:
            print(f"Dropping {name} ({meta['ticker']}): insufficient or flat YTD data")
            continue

        close.index = pd.to_datetime(close.index).tz_localize(None)

        # Month-to-date slice anchored to the latest observation's calendar month
        latest_dt = close.index[-1]
        mtd_close = close[(close.index.year == latest_dt.year) & (close.index.month == latest_dt.month)]
        if mtd_close.empty:
            mtd_close = close.tail(1)
        mtd_start = float(mtd_close.iloc[0])
        mtd_pct_curve = ((mtd_close / mtd_start) - 1.0) * 100.0
        mtd_last_pct = float(mtd_pct_curve.iloc[-1])

        start_val = float(close.iloc[0])
        prev_val = float(close.iloc[-2])
        last_val = float(close.iloc[-1])

        day_chg = last_val - prev_val
        day_pct = ((last_val / prev_val) - 1.0) * 100.0
        ytd_chg = last_val - start_val
        ytd_pct = ((last_val / start_val) - 1.0) * 100.0

        ytd_series[name] = ((close / start_val) - 1.0) * 100.0
        mtd_series[name] = mtd_pct_curve
        summary_rows.append(
            {
                "Index": name,
                "Ccy": meta["ccy"],
                "YTD_Start": start_val,
                "Close": last_val,
                "Day_Chg": day_chg,
                "Day_Pct": day_pct,
                "MTD_Pct": mtd_last_pct,
                "YTD_Chg": ytd_chg,
                "YTD_Pct": ytd_pct,
                "Last_Date": latest_dt.strftime("%Y-%m-%d"),
                "Month_Label": latest_dt.strftime("%B %Y"),
            }
        )

    if not summary_rows:
        raise RuntimeError("No valid Asian index data returned from yfinance.")

    mtd_pct_df = pd.DataFrame(mtd_series).sort_index().ffill()
    ytd_pct_df = pd.DataFrame(ytd_series).sort_index().ffill()
    summary_df = pd.DataFrame(summary_rows)
    return mtd_pct_df, ytd_pct_df, summary_df


def _extract_close_from_batch(raw: pd.DataFrame, ticker: str, single_ticker: bool) -> pd.Series | None:
    """Safely extract a non-null Close Series across single- or multi-ticker yf.download shapes."""
    if raw is None or raw.empty:
        return None
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            lvl0 = raw.columns.get_level_values(0)
            lvl1 = raw.columns.get_level_values(-1)
            if ticker in lvl0 and "Close" in raw[ticker].columns:
                series = raw[ticker]["Close"]
            elif "Close" in lvl0 and ticker in raw["Close"].columns:
                series = raw["Close"][ticker]
            elif "Close" in lvl1 and ticker in lvl0:
                series = raw.xs((ticker, "Close"), axis=1, level=(0, -1))
            elif single_ticker and "Close" in lvl0:
                series = raw["Close"]
            else:
                return None
        else:
            if "Close" not in raw.columns:
                return None
            series = raw["Close"]

        if isinstance(series, pd.DataFrame):
            series = series.iloc[:, 0]
        return series.dropna()
    except Exception:
        return None


def _fetch_single_ticker_close(ticker: str, start_date: str, end_date: str) -> pd.Series | None:
    """Single-ticker fallback via Ticker.history() when batched yf.download misses a symbol."""
    try:
        hist = yf.Ticker(ticker).history(
            start=start_date,
            end=end_date,
            interval="1d",
            auto_adjust=False,
        )
        if hist is None or hist.empty or "Close" not in hist.columns:
            return None
        series = hist["Close"]
        if isinstance(series, pd.DataFrame):
            series = series.iloc[:, 0]
        return series.dropna()
    except Exception:
        return None


def _compute_ticker_metrics(close: pd.Series, ref_date: str) -> dict | None:
    """Compute Close, Day %, MTD %, YTD %, Last_Date, and Stale flag from a Close Series."""
    if close is None or close.empty or len(close) < 2:
        return None

    close = close.copy()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    latest_dt = close.index[-1]
    last_date_str = latest_dt.strftime("%Y-%m-%d")

    mtd_close = close[(close.index.year == latest_dt.year) & (close.index.month == latest_dt.month)]
    if mtd_close.empty:
        mtd_close = close.tail(1)

    mtd_start = float(mtd_close.iloc[0])
    start_val = float(close.iloc[0])
    prev_val = float(close.iloc[-2])
    last_val = float(close.iloc[-1])

    if start_val == 0 or mtd_start == 0 or prev_val == 0:
        return None

    return {
        "Close": last_val,
        "Day_Pct": ((last_val / prev_val) - 1.0) * 100.0,
        "MTD_Pct": ((last_val / mtd_start) - 1.0) * 100.0,
        "YTD_Pct": ((last_val / start_val) - 1.0) * 100.0,
        "Last_Date": last_date_str,
        "Stale": last_date_str < ref_date,
    }


def fetch_constituents_data(
    start_date: str,
    end_date: str,
    ref_date: str | None = None,
    fallback_pause_sec: float = 0.5,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """
    Batch-fetch YTD and MTD constituent performance, retry missed tickers one-by-one,
    flag stale dates against ref_date, and return (per_exchange_df, per_exchange_feed_info).
    """
    all_tickers = sorted({t for stocks in EXCHANGE_CONSTITUENTS.values() for t in stocks})
    raw = yf.download(
        all_tickers,
        start=start_date,
        end=end_date,
        group_by="ticker",
        progress=False,
        auto_adjust=False,
        threads=True,
    )

    close_by_ticker: dict[str, pd.Series] = {}
    batch_misses: list[str] = []
    single_mode = len(all_tickers) == 1

    for ticker in all_tickers:
        close = _extract_close_from_batch(raw, ticker, single_ticker=single_mode)
        if close is not None and len(close) >= 2:
            close_by_ticker[ticker] = close
        else:
            batch_misses.append(ticker)

    still_failed: list[str] = []
    for ticker in batch_misses:
        time.sleep(fallback_pause_sec)
        fb_close = _fetch_single_ticker_close(ticker, start_date=start_date, end_date=end_date)
        if fb_close is not None and len(fb_close) >= 2:
            close_by_ticker[ticker] = fb_close
        else:
            still_failed.append(ticker)

    observed_dates = []
    for close in close_by_ticker.values():
        idx = pd.to_datetime(close.index).tz_localize(None)
        if not idx.empty:
            observed_dates.append(idx[-1].strftime("%Y-%m-%d"))
    effective_ref_date = ref_date or (max(observed_dates) if observed_dates else date.today().isoformat())

    metrics_by_ticker: dict[str, dict] = {}
    for ticker, close in close_by_ticker.items():
        m = _compute_ticker_metrics(close, ref_date=effective_ref_date)
        if m is not None:
            metrics_by_ticker[ticker] = m
        else:
            still_failed.append(ticker)

    still_failed_set = set(still_failed)
    per_exchange: dict[str, pd.DataFrame] = {}
    feed_info: dict[str, dict] = {}

    for exchange_name, stock_map in EXCHANGE_CONSTITUENTS.items():
        rows = []
        delayed_items: list[tuple[str, str, str]] = []
        unavailable_items: list[tuple[str, str]] = []
        fresh_count = 0

        for ticker, company_name in stock_map.items():
            if ticker in metrics_by_ticker:
                m = metrics_by_ticker[ticker]
                rows.append(
                    {
                        "Ticker": ticker,
                        "Company": company_name,
                        "Close": m["Close"],
                        "Day_Pct": m["Day_Pct"],
                        "MTD_Pct": m["MTD_Pct"],
                        "YTD_Pct": m["YTD_Pct"],
                        "Last_Date": m["Last_Date"],
                        "Stale": m["Stale"],
                    }
                )
                if m["Stale"]:
                    delayed_items.append((ticker, company_name, m["Last_Date"]))
                else:
                    fresh_count += 1
            elif ticker in still_failed_set:
                unavailable_items.append((ticker, company_name))

        per_exchange[exchange_name] = pd.DataFrame(rows) if rows else pd.DataFrame()
        feed_info[exchange_name] = {
            "ref_date": effective_ref_date,
            "total": len(stock_map),
            "fresh": fresh_count,
            "delayed": delayed_items,
            "unavailable": unavailable_items,
        }

    return per_exchange, feed_info


def render_console_summary(summary: pd.DataFrame) -> str:
    """Format closing summary table for console output."""
    disp = pd.DataFrame(
        {
            "Index": summary["Index"],
            "Ccy": summary["Ccy"],
            "Start": summary["YTD_Start"].map(lambda x: f"{x:,.2f}"),
            "Close": summary["Close"].map(lambda x: f"{x:,.2f}"),
            "Day %": summary["Day_Pct"].map(lambda x: f"{x:+.2f}%"),
            "MTD %": summary["MTD_Pct"].map(lambda x: f"{x:+.2f}%"),
            "YTD %": summary["YTD_Pct"].map(lambda x: f"{x:+.2f}%"),
        }
    )
    return tabulate(
        disp,
        headers=["Index", "Ccy", "Start", "Close", "Day %", "MTD %", "YTD %"],
        tablefmt="simple",
        showindex=False,
        colalign=("left", "center", "right", "right", "right", "right", "right"),
    )


def build_great_table_html(summary: pd.DataFrame, as_of_date: str) -> str:
    """Build a styled Great Tables HTML table with inline CSS for email clients."""
    display_cols = ["Index", "Ccy", "YTD_Start", "Close", "Day_Chg", "Day_Pct", "MTD_Pct", "YTD_Pct"]
    tbl_df = summary[display_cols].copy()

    gt = (
        GT(tbl_df)
        .tab_header(
            title=f"Asian Equity Exchanges — Closing, MTD & YTD Performance ({YEAR})",
            subtitle=f"As of {as_of_date}",
        )
        .tab_spanner(label="Level", columns=["YTD_Start", "Close"])
        .tab_spanner(label="Daily", columns=["Day_Chg", "Day_Pct"])
        .tab_spanner(label="Period Returns", columns=["MTD_Pct", "YTD_Pct"])
        .cols_label(
            YTD_Start="Start",
            Close="Close",
            Day_Chg="Chg",
            Day_Pct="Day %",
            MTD_Pct="MTD %",
            YTD_Pct="YTD %",
        )
        .fmt_number(columns=["YTD_Start", "Close"], decimals=2, sep_mark=",")
        .fmt_number(columns=["Day_Chg"], decimals=2, sep_mark=",", force_sign=True)
        .fmt_number(columns=["Day_Pct", "MTD_Pct", "YTD_Pct"], decimals=2, pattern="{x}%", force_sign=True)
        .cols_align(align="left", columns=["Index"])
        .cols_align(align="center", columns=["Ccy"])
        .cols_align(align="right", columns=["YTD_Start", "Close", "Day_Chg", "Day_Pct", "MTD_Pct", "YTD_Pct"])
        .opt_stylize(style=1, color="blue")
        .tab_style(
            style=style.text(color="#1b5e20", weight="bold"),
            locations=loc.body(columns=["Day_Chg", "Day_Pct"], rows=tbl_df.index[tbl_df["Day_Pct"] >= 0].tolist()),
        )
        .tab_style(
            style=style.text(color="#b71c1c", weight="bold"),
            locations=loc.body(columns=["Day_Chg", "Day_Pct"], rows=tbl_df.index[tbl_df["Day_Pct"] < 0].tolist()),
        )
        .tab_style(
            style=style.text(color="#1b5e20", weight="bold"),
            locations=loc.body(columns=["MTD_Pct"], rows=tbl_df.index[tbl_df["MTD_Pct"] >= 0].tolist()),
        )
        .tab_style(
            style=style.text(color="#b71c1c", weight="bold"),
            locations=loc.body(columns=["MTD_Pct"], rows=tbl_df.index[tbl_df["MTD_Pct"] < 0].tolist()),
        )
        .tab_style(
            style=style.text(color="#1b5e20", weight="bold"),
            locations=loc.body(columns=["YTD_Pct"], rows=tbl_df.index[tbl_df["YTD_Pct"] >= 0].tolist()),
        )
        .tab_style(
            style=style.text(color="#b71c1c", weight="bold"),
            locations=loc.body(columns=["YTD_Pct"], rows=tbl_df.index[tbl_df["YTD_Pct"] < 0].tolist()),
        )
        .tab_options(table_font_size="90.75%")
    )
    return gt.as_raw_html(inline_css=True)


def build_stock_movers_table_html(
    stocks_df: pd.DataFrame, metric_col: str, direction: str, title: str, subtitle: str
) -> str:
    """Build a Top 10 Gainers or Losers Great Tables HTML table for individual shares."""
    ascending = direction.lower() == "losers"
    metric_label = "MTD %" if metric_col == "MTD_Pct" else "YTD %"

    ranked = (
        stocks_df.sort_values(metric_col, ascending=ascending)
        .head(10)
        .reset_index(drop=True)
    )
    ranked.insert(0, "Rank", ranked.index + 1)

    tbl_df = ranked[["Rank", "Company", "Ticker", "Close", metric_col]].copy()
    tbl_df = tbl_df.rename(columns={metric_col: "Return_Pct"})

    gt = (
        GT(tbl_df)
        .tab_header(title=title, subtitle=subtitle)
        .cols_label(
            Rank="#",
            Company="Share",
            Ticker="Ticker",
            Close="Close",
            Return_Pct=metric_label,
        )
        .fmt_number(columns=["Close"], decimals=2, sep_mark=",")
        .fmt_number(columns=["Return_Pct"], decimals=2, pattern="{x}%", force_sign=True)
        .cols_align(align="center", columns=["Rank"])
        .cols_align(align="left", columns=["Company", "Ticker"])
        .cols_align(align="right", columns=["Close", "Return_Pct"])
        .opt_stylize(style=1, color="blue")
        .tab_style(
            style=style.text(color="#1b5e20", weight="bold"),
            locations=loc.body(columns=["Return_Pct"], rows=tbl_df.index[tbl_df["Return_Pct"] >= 0].tolist()),
        )
        .tab_style(
            style=style.text(color="#b71c1c", weight="bold"),
            locations=loc.body(columns=["Return_Pct"], rows=tbl_df.index[tbl_df["Return_Pct"] < 0].tolist()),
        )
        .tab_options(table_width="100%", table_font_size="90.75%")
    )
    return gt.as_raw_html(inline_css=True)


def _side_by_side_tables_html(left_html: str, right_html: str) -> str:
    """Render two HTML tables side-by-side using an email-safe two-column table layout."""
    return f"""
    <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="width: 100%; border-collapse: collapse; margin-top: 8px; margin-bottom: 14px;">
      <tr>
        <td width="50%" valign="top" style="width: 50%; vertical-align: top; padding-right: 8px; font-size: 90.75%;">
          {left_html}
        </td>
        <td width="50%" valign="top" style="width: 50%; vertical-align: top; padding-left: 8px; font-size: 90.75%;">
          {right_html}
        </td>
      </tr>
    </table>
    """


def build_all_exchange_movers_html(
    per_exchange_stocks: dict[str, pd.DataFrame],
    per_exchange_feed: dict[str, dict],
    month_label: str,
    as_of_date: str,
) -> str:
    """Build side-by-side Top 10 Gainers & Losers (MTD and YTD) using non-stale shares when available."""
    blocks = []
    for exchange_name in INDICES:
        stocks_df = per_exchange_stocks.get(exchange_name)
        if stocks_df is None or stocks_df.empty:
            continue

        info = per_exchange_feed.get(exchange_name, {})
        ref_dt = info.get("ref_date", as_of_date)

        if "Stale" in stocks_df.columns:
            fresh_df = stocks_df.loc[~stocks_df["Stale"]].copy()
        else:
            fresh_df = stocks_df.copy()

        if not fresh_df.empty:
            ranked_df = fresh_df
            scope_note = f"Fresh as of {ref_dt} ({len(fresh_df)} shares)"
        else:
            ranked_df = stocks_df.copy()
            scope_note = f"Fallback: no fresh {ref_dt} closes yet; using latest available ({len(ranked_df)} shares)"

        ccy = INDICES[exchange_name]["ccy"]
        sub = f"{exchange_name} ({ccy}) • {scope_note}"

        mtd_gainers = build_stock_movers_table_html(
            ranked_df, "MTD_Pct", "gainers", f"Top 10 Gainers — MTD ({month_label})", sub
        )
        mtd_losers = build_stock_movers_table_html(
            ranked_df, "MTD_Pct", "losers", f"Top 10 Losers — MTD ({month_label})", sub
        )
        ytd_gainers = build_stock_movers_table_html(
            ranked_df, "YTD_Pct", "gainers", f"Top 10 Gainers — YTD ({YEAR})", sub
        )
        ytd_losers = build_stock_movers_table_html(
            ranked_df, "YTD_Pct", "losers", f"Top 10 Losers — YTD ({YEAR})", sub
        )

        blocks.append(
            f"""
            <h4 style="margin-top: 22px; margin-bottom: 6px; color: #1f4e78; border-bottom: 1px solid #d0d7de; padding-bottom: 4px;">
              {exchange_name} ({ccy}) — Individual Share Top 10 Movers
            </h4>
            {_side_by_side_tables_html(mtd_gainers, mtd_losers)}
            {_side_by_side_tables_html(ytd_gainers, ytd_losers)}
            """
        )

    return "\n".join(blocks)


def build_feed_status_html(per_exchange_feed: dict[str, dict], as_of_date: str) -> str:
    """Build an HTML section at the bottom of the email detailing delayed and unavailable share feeds."""
    exchange_rows = []
    any_issues = False

    for exchange_name in INDICES:
        info = per_exchange_feed.get(exchange_name)
        if not info:
            continue

        total = info.get("total", 0)
        fresh = info.get("fresh", 0)
        delayed = info.get("delayed", [])
        unavailable = info.get("unavailable", [])

        if delayed or unavailable:
            any_issues = True

        delayed_str = (
            ", ".join(f"{t} ({comp}, {dt})" for t, comp, dt in delayed) if delayed else "None"
        )
        unavailable_str = (
            ", ".join(f"{t} ({comp})" for t, comp in unavailable) if unavailable else "None"
        )

        exchange_rows.append(
            f"""
            <tr>
              <td style="padding: 6px 8px; border-bottom: 1px solid #e5e7eb; font-weight: bold;">{exchange_name}</td>
              <td style="padding: 6px 8px; border-bottom: 1px solid #e5e7eb; text-align: center;">{fresh}/{total}</td>
              <td style="padding: 6px 8px; border-bottom: 1px solid #e5e7eb; text-align: center;">{len(delayed)}</td>
              <td style="padding: 6px 8px; border-bottom: 1px solid #e5e7eb; text-align: center;">{len(unavailable)}</td>
              <td style="padding: 6px 8px; border-bottom: 1px solid #e5e7eb; font-size: 12px; color: #555;">{delayed_str}</td>
              <td style="padding: 6px 8px; border-bottom: 1px solid #e5e7eb; font-size: 12px; color: #555;">{unavailable_str}</td>
            </tr>
            """
        )

    status_banner = (
        f"<p style='margin: 6px 0 10px 0; font-size: 13px; color: #444;'>"
        f"Reference close date: <strong>{as_of_date}</strong>. Stale-dated shares (<code>Last_Date &lt; {as_of_date}</code>) "
        f"are excluded from Top 10 mover rankings whenever fresh shares are available for that exchange."
        f"</p>"
    )

    if not any_issues:
        status_banner += (
            "<p style='margin: 0 0 10px 0; font-size: 13px; color: #1b5e20;'>"
            "<strong>All constituent shares returned fresh data with no delayed or unavailable symbols.</strong>"
            "</p>"
        )

    return f"""
    <div style="margin-top: 28px; padding-top: 14px; border-top: 2px solid #1f4e78;">
      <h3 style="margin: 0 0 6px 0; color: #1f4e78;">Data Feed Status — Delayed &amp; Unavailable Shares</h3>
      {status_banner}
      <table width="100%" cellpadding="0" cellspacing="0" border="0" style="width: 100%; border-collapse: collapse; font-size: 90.75%;">
        <thead>
          <tr style="background-color: #f3f6fa; color: #1f4e78; text-align: left;">
            <th style="padding: 7px 8px; border-bottom: 2px solid #cbd5e1;">Exchange</th>
            <th style="padding: 7px 8px; border-bottom: 2px solid #cbd5e1; text-align: center;">Fresh</th>
            <th style="padding: 7px 8px; border-bottom: 2px solid #cbd5e1; text-align: center;">Delayed</th>
            <th style="padding: 7px 8px; border-bottom: 2px solid #cbd5e1; text-align: center;">Unavailable</th>
            <th style="padding: 7px 8px; border-bottom: 2px solid #cbd5e1;">Delayed Shares (Last Date)</th>
            <th style="padding: 7px 8px; border-bottom: 2px solid #cbd5e1;">Unavailable / Failed Shares</th>
          </tr>
        </thead>
        <tbody>
          {"".join(exchange_rows)}
        </tbody>
      </table>
    </div>
    """


def _plot_group_curves(
    ax, pct_df: pd.DataFrame, columns: list[str], title: str, ylabel: str, palette: list[str]
) -> None:
    """Plot up to 4 return curves on a single subplot axis."""
    for idx, col in enumerate(columns):
        latest_pct = pct_df[col].iloc[-1]
        ax.plot(
            pct_df.index,
            pct_df[col],
            linewidth=1.8,
            color=palette[idx % len(palette)],
            label=f"{col} ({latest_pct:+.2f}%)",
        )
    ax.axhline(0, color="#333333", linewidth=1, linestyle="--")
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", ncol=2, fontsize=8.5, frameon=True)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))


def build_mtd_charts(mtd_pct_df: pd.DataFrame, month_label: str, chart_path: Path) -> None:
    """Generate two 4-exchange Month-to-Date (MTD) % graphs."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8.2), gridspec_kw={"height_ratios": [1, 1]})

    available_cols = list(mtd_pct_df.columns)
    group_1 = available_cols[:4]
    group_2 = available_cols[4:8]

    palette_1 = ["#1f4e78", "#2e7d32", "#c62828", "#6a1b9a"]
    palette_2 = ["#ef6c00", "#00838f", "#455a64", "#ad1457"]

    _plot_group_curves(
        ax1,
        mtd_pct_df,
        group_1,
        f"Asian Exchanges (Group 1 of 2) — MTD Performance ({month_label})",
        "MTD Return (%)",
        palette_1,
    )
    _plot_group_curves(
        ax2,
        mtd_pct_df,
        group_2,
        f"Asian Exchanges (Group 2 of 2) — MTD Performance ({month_label})",
        "MTD Return (%)",
        palette_2,
    )

    plt.tight_layout()
    plt.savefig(chart_path, dpi=150)
    plt.close(fig)


def build_ytd_charts(ytd_pct_df: pd.DataFrame, summary: pd.DataFrame, chart_path: Path) -> None:
    """Generate two 4-exchange Year-to-Date (YTD) % graphs plus a YTD ranking bar chart."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(11, 11.5), gridspec_kw={"height_ratios": [1.15, 1.15, 1.1]}
    )

    available_cols = list(ytd_pct_df.columns)
    group_1 = available_cols[:4]
    group_2 = available_cols[4:8]

    palette_1 = ["#1f4e78", "#2e7d32", "#c62828", "#6a1b9a"]
    palette_2 = ["#ef6c00", "#00838f", "#455a64", "#ad1457"]

    _plot_group_curves(
        ax1,
        ytd_pct_df,
        group_1,
        f"Asian Exchanges (Group 1 of 2) — YTD Performance ({YEAR})",
        "YTD Return (%)",
        palette_1,
    )
    _plot_group_curves(
        ax2,
        ytd_pct_df,
        group_2,
        f"Asian Exchanges (Group 2 of 2) — YTD Performance ({YEAR})",
        "YTD Return (%)",
        palette_2,
    )

    ranked = summary.sort_values("YTD_Pct", ascending=True)
    colors = ["#2e7d32" if v >= 0 else "#c62828" for v in ranked["YTD_Pct"]]
    bars = ax3.barh(ranked["Index"], ranked["YTD_Pct"], color=colors, alpha=0.85, height=0.6)
    ax3.axvline(0, color="#333333", linewidth=1)
    ax3.set_xlabel("YTD Return (%)", fontsize=10, fontweight="bold")
    ax3.set_title("YTD Return Ranking at Latest Close", fontsize=11, fontweight="bold", pad=8)

    for bar, val in zip(bars, ranked["YTD_Pct"]):
        offset = 0.25 if val >= 0 else -0.25
        ha = "left" if val >= 0 else "right"
        ax3.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.2f}%",
            va="center",
            ha=ha,
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )

    margin = max(2.0, ranked["YTD_Pct"].abs().max() * 0.18)
    ax3.set_xlim(min(0, ranked["YTD_Pct"].min()) - margin, max(0, ranked["YTD_Pct"].max()) + margin)

    plt.tight_layout()
    plt.savefig(chart_path, dpi=150)
    plt.close(fig)


def send_email_report(
    summary: pd.DataFrame,
    gt_html: str,
    exchange_movers_html: str,
    feed_status_html: str,
    mtd_chart_path: Path,
    ytd_chart_path: Path,
) -> None:
    """Send daily HTML summary with MTD charts before YTD charts, per-exchange share movers, and no attachments."""
    as_of_date = summary["Last_Date"].max()
    month_label = summary["Month_Label"].iloc[0]
    nikkei_matches = summary.loc[summary["Index"] == "Nikkei 225 (Japan)"]
    nikkei = nikkei_matches.iloc[0] if not nikkei_matches.empty else summary.iloc[0]
    best = summary.sort_values("YTD_Pct", ascending=False).iloc[0]
    worst = summary.sort_values("YTD_Pct", ascending=True).iloc[0]

    msg = EmailMessage()
    msg["Subject"] = (
        f"Asian Exchanges Close ({as_of_date}): "
        f"{nikkei['Index']} {nikkei['Close']:,.2f} ({nikkei['Day_Pct']:+.2f}% | MTD {nikkei['MTD_Pct']:+.2f}% | YTD {nikkei['YTD_Pct']:+.2f}%)"
    )
    msg["From"] = GMAIL_SENDER
    msg["To"] = RECIPIENT_EMAIL

    mtd_cid = make_msgid(domain="asia-exchanges-mtd.local")[1:-1]
    ytd_cid = make_msgid(domain="asia-exchanges-ytd.local")[1:-1]

    html_body = f"""
    <html>
      <body style="font-family: Arial, sans-serif; color: #222;">
        <h2>Daily Asian Exchanges Closing Report ({as_of_date})</h2>
        <ul>
          <li><strong>{nikkei['Index']}:</strong> {nikkei['Close']:,.2f} ({nikkei['Day_Pct']:+.2f}% today | {nikkei['MTD_Pct']:+.2f}% MTD | {nikkei['YTD_Pct']:+.2f}% YTD)</li>
          <li><strong>YTD Leader:</strong> {best['Index']} ({best['YTD_Pct']:+.2f}% YTD)</li>
          <li><strong>YTD Laggard:</strong> {worst['Index']} ({worst['YTD_Pct']:+.2f}% YTD)</li>
        </ul>
        <div style="margin-top: 16px; margin-bottom: 16px; font-size: 90.75%;">
          {gt_html}
        </div>
        <h3>Month-to-Date Performance ({month_label} — 2 Graphs of 4 Exchanges)</h3>
        <p><img src="cid:{mtd_cid}" alt="Asian Exchanges MTD Performance Charts" style="max-width: 100%; height: auto; border: 1px solid #ddd;" /></p>
        <h3>Year-to-Date Performance ({YEAR} — 2 Graphs of 4 Exchanges)</h3>
        <p><img src="cid:{ytd_cid}" alt="Asian Exchanges YTD Performance Charts" style="max-width: 100%; height: auto; border: 1px solid #ddd;" /></p>
        <h3>Individual Shares — Top 10 Gainers &amp; Losers per Exchange (MTD &amp; YTD)</h3>
        {exchange_movers_html}
        {feed_status_html}
      </body>
    </html>
    """
    msg.set_content("Your email client does not support HTML.")
    msg.add_alternative(html_body, subtype="html")

    html_part = msg.get_payload()[-1]
    html_part.add_related(
        mtd_chart_path.read_bytes(),
        maintype="image",
        subtype="png",
        cid=f"<{mtd_cid}>",
        filename=mtd_chart_path.name,
    )
    html_part.add_related(
        ytd_chart_path.read_bytes(),
        maintype="image",
        subtype="png",
        cid=f"<{ytd_cid}>",
        filename=ytd_chart_path.name,
    )

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(GMAIL_SENDER, GMAIL_APP_PASSWORD)
        smtp.send_message(msg)


if __name__ == "__main__":
    mtd_pct_df, ytd_pct_df, summary_df = fetch_indices_data(START_DATE, END_DATE)
    as_of_date = summary_df["Last_Date"].max()
    month_label = summary_df["Month_Label"].iloc[0]

    per_exchange_stocks, per_exchange_feed = fetch_constituents_data(
        START_DATE, END_DATE, ref_date=as_of_date
    )

    print(render_console_summary(summary_df))
    build_mtd_charts(mtd_pct_df, month_label, MTD_CHART_PATH)
    build_ytd_charts(ytd_pct_df, summary_df, YTD_CHART_PATH)
    gt_html = build_great_table_html(summary_df, as_of_date)
    exchange_movers_html = build_all_exchange_movers_html(
        per_exchange_stocks, per_exchange_feed, month_label, as_of_date
    )
    feed_status_html = build_feed_status_html(per_exchange_feed, as_of_date)
    send_email_report(
        summary_df,
        gt_html,
        exchange_movers_html,
        feed_status_html,
        MTD_CHART_PATH,
        YTD_CHART_PATH,
    )
    print(f"Asian Exchanges report sent successfully at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")