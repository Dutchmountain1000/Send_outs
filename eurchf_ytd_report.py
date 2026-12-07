import os
import smtplib
from pathlib import Path
from datetime import date, datetime
from email.message import EmailMessage
from email.utils import make_msgid
import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from great_tables import GT, loc, style
from tabulate import tabulate

# --- LOAD CREDENTIALS FROM LOCAL ENV FILE ---
BASE_DIR = Path(__file__).resolve().parent


def load_env_file(filename: str = "gmail_config.env") -> None:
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


load_env_file("gmail_config.env")

# --- CONFIGURATION ---
PORTFOLIO_EUR = 540_000.0
YEAR = date.today().year
START_DATE = f"{YEAR}-01-01"
END_DATE = date.today().isoformat()

GMAIL_SENDER = os.environ["GMAIL_SENDER"]
GMAIL_APP_PASSWORD = os.environ["GMAIL_APP_PASSWORD"]
RECIPIENT_EMAIL = os.environ.get("RECIPIENT_EMAIL", GMAIL_SENDER)

CHART_PATH = BASE_DIR / "eurchf_ytd_performance.png"
CSV_PATH = BASE_DIR / f"eurchf_ytd_{YEAR}.csv"


def fetch_eurchf_ytd(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch daily ECB reference EUR/CHF rates from Frankfurter API."""
    url = f"https://api.frankfurter.app/{start_date}..{end_date}?from=EUR&to=CHF"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    data = resp.json()["rates"]

    records = [
        {"Date": pd.to_datetime(dt), "EURCHF": rates["CHF"]}
        for dt, rates in sorted(data.items())
    ]
    return pd.DataFrame(records).sort_values("Date").reset_index(drop=True)


def calculate_portfolio_pnl(df: pd.DataFrame, notional_eur: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate daily CHF value, daily FX P&L, YTD FX P&L, and monthly totals."""
    start_rate = df.loc[0, "EURCHF"]

    df["Portfolio_CHF"] = notional_eur * df["EURCHF"]
    df["Daily_Rate_Chg"] = df["EURCHF"].diff().fillna(0.0)
    df["Daily_PnL_CHF"] = df["Portfolio_CHF"].diff().fillna(0.0)
    df["YTD_PnL_CHF"] = df["Portfolio_CHF"] - (notional_eur * start_rate)
    df["YTD_Return_Pct"] = ((df["EURCHF"] / start_rate) - 1.0) * 100.0

    # Unique internal column names to avoid duplicate 'End' labels
    df["Month"] = df["Date"].dt.to_period("M")
    monthly = (
        df.groupby("Month")
        .agg(
            Start_Rate=("EURCHF", "first"),
            End_Rate=("EURCHF", "last"),
            Pnl=("Daily_PnL_CHF", "sum"),
            End_Portfolio=("Portfolio_CHF", "last"),
            Cum_PnL=("YTD_PnL_CHF", "last"),
        )
        .reset_index()
    )
    monthly["Month"] = monthly["Month"].astype(str)
    return df, monthly


def render_console_monthly(monthly: pd.DataFrame) -> str:
    """Format monthly values for clean console output."""
    disp = pd.DataFrame({
        "Month": monthly["Month"],
        "Start": monthly["Start_Rate"].map(lambda x: f"{x:.2f}"),
        "End": monthly["End_Rate"].map(lambda x: f"{x:.2f}"),
        "Pnl": monthly["Pnl"].map(lambda x: f"{round(x):,}"),
        "End ": monthly["End_Portfolio"].map(lambda x: f"{round(x):,}"),
        "Cum": monthly["Cum_PnL"].map(lambda x: f"{round(x):,}"),
    })
    return tabulate(
        disp,
        headers=["Month", "Start", "End", "Pnl", "End", "Cum"],
        tablefmt="simple",
        showindex=False,
        colalign=("left", "right", "right", "right", "right", "right"),
    )


def build_great_table_html(monthly: pd.DataFrame, notional_eur: float) -> str:
    """Build a styled Great Tables HTML table with inline CSS for email clients."""
    gt = (
        GT(monthly)
        .tab_header(
            title=f"Monthly EUR/CHF FX Performance ({YEAR})",
            subtitle=f"Notional: EUR {round(notional_eur):,}",
        )
        .tab_spanner(label="EUR/CHF", columns=["Start_Rate", "End_Rate"])
        .tab_spanner(label="Portfolio", columns=["Pnl", "End_Portfolio", "Cum_PnL"])
        .cols_label(
            Start_Rate="Start",
            End_Rate="End",
            End_Portfolio="End",
            Cum_PnL="Cum",
        )
        .fmt_number(columns=["Start_Rate", "End_Rate"], decimals=2)
        .fmt_number(columns=["Pnl", "End_Portfolio", "Cum_PnL"], decimals=0, sep_mark=",")
        .cols_align(align="left", columns=["Month"])
        .cols_align(align="right", columns=["Start_Rate", "End_Rate", "Pnl", "End_Portfolio", "Cum_PnL"])
        .opt_stylize(style=1, color="blue")
        .tab_style(
            style=style.text(color="#1b5e20", weight="bold"),
            locations=loc.body(columns=["Pnl"], rows=monthly.index[monthly["Pnl"] >= 0].tolist()),
        )
        .tab_style(
            style=style.text(color="#b71c1c", weight="bold"),
            locations=loc.body(columns=["Pnl"], rows=monthly.index[monthly["Pnl"] < 0].tolist()),
        )
        .tab_style(
            style=style.text(color="#1b5e20", weight="bold"),
            locations=loc.body(columns=["Cum_PnL"], rows=monthly.index[monthly["Cum_PnL"] >= 0].tolist()),
        )
        .tab_style(
            style=style.text(color="#b71c1c", weight="bold"),
            locations=loc.body(columns=["Cum_PnL"], rows=monthly.index[monthly["Cum_PnL"] < 0].tolist()),
        )
        .tab_options(table_font_size="90.75%")
    )
    return gt.as_raw_html(inline_css=True)


def build_charts(df: pd.DataFrame, chart_path: Path, notional_eur: float) -> None:
    """Generate a two-panel chart: (1) EUR/CHF Rate and (2) YTD CHF FX P&L."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.1]}
    )

    # Panel 1: EUR/CHF Historical Rate
    ax1.plot(df["Date"], df["EURCHF"], color="#1f4e78", linewidth=1.8, label="EUR/CHF (ECB)")
    ax1.axhline(
        df.loc[0, "EURCHF"],
        color="#7f7f7f",
        linestyle="--",
        linewidth=1,
        label=f"YTD Start ({df.loc[0, 'EURCHF']:.2f})",
    )
    ax1.set_title(
        f"EUR/CHF Exchange Rate & YTD FX P&L on €{notional_eur:,.0f} Portfolio ({YEAR})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax1.set_ylabel("EUR/CHF Rate", fontsize=10, fontweight="bold")
    ax1.legend(loc="best", frameon=True)

    # Panel 2: Cumulative YTD P&L in CHF
    pnl = df["YTD_PnL_CHF"]
    ax2.plot(
        df["Date"],
        pnl,
        color="#2e7d32" if pnl.iloc[-1] >= 0 else "#c62828",
        linewidth=1.8,
        label="Cumulative YTD FX P&L (CHF)",
    )
    ax2.fill_between(df["Date"], pnl, 0, where=(pnl >= 0), color="#2e7d32", alpha=0.15, interpolate=True)
    ax2.fill_between(df["Date"], pnl, 0, where=(pnl < 0), color="#c62828", alpha=0.15, interpolate=True)
    ax2.axhline(0, color="#333333", linewidth=1)
    ax2.set_ylabel("YTD P&L (CHF)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Date", fontsize=10, fontweight="bold")
    ax2.legend(loc="best", frameon=True)

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(chart_path, dpi=150)
    plt.close(fig)


def send_email_report(
    df: pd.DataFrame, monthly_gt_html: str, chart_path: Path, csv_path: Path
) -> None:
    """Send daily HTML summary with inline chart in email body and CSV attached via Gmail SMTP."""
    latest = df.iloc[-1]
    first = df.iloc[0]

    msg = EmailMessage()
    msg["Subject"] = (
        f"EUR/CHF Daily FX Report ({latest['Date'].strftime('%Y-%m-%d')}): "
        f"{latest['EURCHF']:.2f} | YTD P&L: CHF {round(latest['YTD_PnL_CHF']):+,}"
    )
    msg["From"] = GMAIL_SENDER
    msg["To"] = RECIPIENT_EMAIL

    # Generate unique Content-ID for inline chart image
    chart_cid = make_msgid(domain="eurchf-report.local")[1:-1]

    html_body = f"""
    <html>
      <body style="font-family: Arial, sans-serif; color: #222;">
        <h2>Daily EUR/CHF Portfolio FX Report ({latest['Date'].strftime('%Y-%m-%d')})</h2>
        <p><strong>Portfolio Notional:</strong> EUR {round(PORTFOLIO_EUR):,}</p>
        <ul>
          <li><strong>Latest EUR/CHF Rate:</strong> {latest['EURCHF']:.2f} (YTD Start: {first['EURCHF']:.2f})</li>
          <li><strong>Daily FX P&amp;L:</strong> CHF {round(latest['Daily_PnL_CHF']):+,}</li>
          <li><strong>Current Portfolio Value:</strong> CHF {round(latest['Portfolio_CHF']):,}</li>
          <li><strong>Cumulative YTD FX P&amp;L:</strong> CHF {round(latest['YTD_PnL_CHF']):+,} ({latest['YTD_Return_Pct']:+.2f}%)</li>
        </ul>
        <h3>EUR/CHF Rate &amp; YTD FX P&amp;L Chart</h3>
        <p><img src="cid:{chart_cid}" alt="EUR/CHF Rate and YTD FX P&amp;L Chart" style="max-width: 100%; height: auto; border: 1px solid #ddd;" /></p>
        <div style="margin-top: 16px; margin-bottom: 16px; font-size: 90.75%;">
          {monthly_gt_html}
        </div>
        <p style="font-size: 12px; color: #666;">Full daily CSV history attached.</p>
      </body>
    </html>
    """
    msg.set_content("Your email client does not support HTML. See attached CSV.")
    msg.add_alternative(html_body, subtype="html")

    # Attach chart inline inside the HTML part using Content-ID
    html_part = msg.get_payload()[-1]
    html_part.add_related(
        chart_path.read_bytes(),
        maintype="image",
        subtype="png",
        cid=f"<{chart_cid}>",
        filename=chart_path.name,
    )

    # Attach CSV file
    msg.add_attachment(csv_path.read_bytes(), maintype="text", subtype="csv", filename=csv_path.name)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(GMAIL_SENDER, GMAIL_APP_PASSWORD)
        smtp.send_message(msg)


if __name__ == "__main__":
    df_rates = fetch_eurchf_ytd(START_DATE, END_DATE)
    df_daily, df_monthly = calculate_portfolio_pnl(df_rates, PORTFOLIO_EUR)

    print(render_console_monthly(df_monthly))
    df_daily.drop(columns=["Month"]).to_csv(CSV_PATH, index=False)

    build_charts(df_daily, CHART_PATH, PORTFOLIO_EUR)
    monthly_gt_html = build_great_table_html(df_monthly, PORTFOLIO_EUR)
    send_email_report(df_daily, monthly_gt_html, CHART_PATH, CSV_PATH)
    print(f"Report sent successfully at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")