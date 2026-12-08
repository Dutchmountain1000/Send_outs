import os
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
    "S&P 500": {"ticker": "^GSPC", "ccy": "USD"},
    "Nasdaq Composite": {"ticker": "^IXIC", "ccy": "USD"},
    "Dow Jones Industrial": {"ticker": "^DJI", "ccy": "USD"},
    "Russell 2000": {"ticker": "^RUT", "ccy": "USD"},
    "Nasdaq 100": {"ticker": "^NDX", "ccy": "USD"},
    "NYSE Composite": {"ticker": "^NYA", "ccy": "USD"},
    "Philadelphia Semiconductor": {"ticker": "^SOX", "ccy": "USD"},
    "S&P/TSX Composite (Canada)": {"ticker": "^GSPTSE", "ccy": "CAD"},
}

GMAIL_SENDER = os.environ["GMAIL_SENDER"]
GMAIL_APP_PASSWORD = os.environ["GMAIL_APP_PASSWORD"]
RECIPIENT_EMAIL = os.environ.get("RECIPIENT_EMAIL", GMAIL_SENDER)

MTD_CHART_PATH = BASE_DIR / "us_exchanges_mtd_performance.png"
YTD_CHART_PATH = BASE_DIR / "us_exchanges_ytd_performance.png"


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
                "YTD_Pct": ytd_pct,
                "Last_Date": latest_dt.strftime("%Y-%m-%d"),
                "Month_Label": latest_dt.strftime("%B %Y"),
            }
        )

    if not summary_rows:
        raise RuntimeError("No valid US index data returned from yfinance.")

    mtd_pct_df = pd.DataFrame(mtd_series).sort_index().ffill()
    ytd_pct_df = pd.DataFrame(ytd_series).sort_index().ffill()
    summary_df = pd.DataFrame(summary_rows)
    return mtd_pct_df, ytd_pct_df, summary_df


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
            title=f"US Equity Exchanges — Closing, MTD & YTD Performance ({YEAR})",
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
        f"US Exchanges (Group 1 of 2) — MTD Performance ({month_label})",
        "MTD Return (%)",
        palette_1,
    )
    _plot_group_curves(
        ax2,
        mtd_pct_df,
        group_2,
        f"US Exchanges (Group 2 of 2) — MTD Performance ({month_label})",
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
        f"US Exchanges (Group 1 of 2) — YTD Performance ({YEAR})",
        "YTD Return (%)",
        palette_1,
    )
    _plot_group_curves(
        ax2,
        ytd_pct_df,
        group_2,
        f"US Exchanges (Group 2 of 2) — YTD Performance ({YEAR})",
        "YTD Return (%)",
        palette_2,
    )

    # Panel 3: Current YTD % Horizontal Bar Ranking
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
    summary: pd.DataFrame, gt_html: str, mtd_chart_path: Path, ytd_chart_path: Path
) -> None:
    """Send daily HTML summary with MTD charts before YTD charts inline via Gmail SMTP (no attachments)."""
    as_of_date = summary["Last_Date"].max()
    month_label = summary["Month_Label"].iloc[0]
    sp500 = summary.loc[summary["Index"] == "S&P 500"].iloc[0]
    best = summary.sort_values("YTD_Pct", ascending=False).iloc[0]
    worst = summary.sort_values("YTD_Pct", ascending=True).iloc[0]

    msg = EmailMessage()
    msg["Subject"] = (
        f"US Exchanges Close ({as_of_date}): "
        f"S&P 500 {sp500['Close']:,.2f} ({sp500['Day_Pct']:+.2f}% | MTD {sp500['MTD_Pct']:+.2f}% | YTD {sp500['YTD_Pct']:+.2f}%)"
    )
    msg["From"] = GMAIL_SENDER
    msg["To"] = RECIPIENT_EMAIL

    mtd_cid = make_msgid(domain="us-exchanges-mtd.local")[1:-1]
    ytd_cid = make_msgid(domain="us-exchanges-ytd.local")[1:-1]

    html_body = f"""
    <html>
      <body style="font-family: Arial, sans-serif; color: #222;">
        <h2>Daily US Exchanges Closing Report ({as_of_date})</h2>
        <ul>
          <li><strong>S&amp;P 500:</strong> {sp500['Close']:,.2f} ({sp500['Day_Pct']:+.2f}% today | {sp500['MTD_Pct']:+.2f}% MTD | {sp500['YTD_Pct']:+.2f}% YTD)</li>
          <li><strong>YTD Leader:</strong> {best['Index']} ({best['YTD_Pct']:+.2f}% YTD)</li>
          <li><strong>YTD Laggard:</strong> {worst['Index']} ({worst['YTD_Pct']:+.2f}% YTD)</li>
        </ul>
        <div style="margin-top: 16px; margin-bottom: 16px; font-size: 90.75%;">
          {gt_html}
        </div>
        <h3>Month-to-Date Performance ({month_label} — 2 Graphs of 4 Exchanges)</h3>
        <p><img src="cid:{mtd_cid}" alt="US Exchanges MTD Performance Charts" style="max-width: 100%; height: auto; border: 1px solid #ddd;" /></p>
        <h3>Year-to-Date Performance ({YEAR} — 2 Graphs of 4 Exchanges)</h3>
        <p><img src="cid:{ytd_cid}" alt="US Exchanges YTD Performance Charts" style="max-width: 100%; height: auto; border: 1px solid #ddd;" /></p>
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

    print(render_console_summary(summary_df))
    build_mtd_charts(mtd_pct_df, month_label, MTD_CHART_PATH)
    build_ytd_charts(ytd_pct_df, summary_df, YTD_CHART_PATH)
    gt_html = build_great_table_html(summary_df, as_of_date)
    send_email_report(summary_df, gt_html, MTD_CHART_PATH, YTD_CHART_PATH)
    print(f"US Exchanges report sent successfully at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")