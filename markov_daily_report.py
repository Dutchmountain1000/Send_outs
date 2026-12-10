"""Daily Markov regime report using great_tables, inline charts, and Gmail SMTP."""

from __future__ import annotations

import logging
import os
import smtplib
import sys
import time
import warnings
from dataclasses import dataclass
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Iterable

warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("hmmlearn").setLevel(logging.ERROR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from great_tables import GT, loc, md, style

from markov_regime import (
    STATES,
    build_transition_matrix,
    fit_hmm,
    label_regimes,
    n_step_forecast,
    signal_from_matrix,
    stationary_distribution,
    walk_forward_backtest,
)

REPO_ROOT = Path(__file__).resolve().parent

DEFAULT_TICKERS: list[tuple[str, str]] = [
    ("SPY", "S&P 500 ETF"),
    ("QQQ", "Nasdaq-100 ETF"),
    ("EURCHF=X", "EUR/CHF Spot"),
    ("EURUSD=X", "EUR/USD Spot"),
    ("^STOXX50E", "EURO STOXX 50"),
]


@dataclass
class TickerReport:
    ticker: str
    label: str
    status: str
    rows: int
    start_date: str
    end_date: str
    current_regime: str
    next_signal: float
    persist_bear: float
    persist_sideways: float
    persist_bull: float
    stat_bear: float
    stat_sideways: float
    stat_bull: float
    sharpe: float
    max_drawdown: float
    hmm_bull_daily_pct: float | None
    close_series: pd.Series | None = None
    regime_labels: pd.Series | None = None
    note: str = ""


def load_env_config() -> None:
    """Load key=value entries from gemail_config.env or gmail_config.env if present."""
    for filename in ("gemail_config.env", "gmail_config.env"):
        env_path = REPO_ROOT / filename
        if not env_path.exists():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def _extract_close(df: pd.DataFrame) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=float)
    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            close = df["Close"]
        else:
            close = df.iloc[:, 0]
    else:
        close = df["Close"] if "Close" in df.columns else df.iloc[:, 0]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    s = pd.to_numeric(close, errors="coerce").dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return s.sort_index()


def fetch_ticker_close(ticker: str, years: int = 10) -> tuple[pd.Series, str]:
    """Fetch daily Close via single-ticker yf.Ticker().history() with retry fallback."""
    end_ts = pd.Timestamp.now("UTC").tz_localize(None).normalize() + pd.Timedelta(days=1)
    start_ts = end_ts - pd.DateOffset(years=years)

    for attempt in (1, 2):
        try:
            tkr = yf.Ticker(ticker)
            hist = tkr.history(
                start=start_ts.strftime("%Y-%m-%d"),
                end=end_ts.strftime("%Y-%m-%d"),
                interval="1d",
                auto_adjust=True,
            )
            close = _extract_close(hist)
            if not close.empty:
                return close, ""
        except Exception as exc:  # noqa: BLE001
            err_msg = f"history error attempt {attempt}: {exc}"
        else:
            err_msg = f"empty history attempt {attempt}"

        try:
            dl = yf.download(
                ticker,
                start=start_ts.strftime("%Y-%m-%d"),
                end=end_ts.strftime("%Y-%m-%d"),
                progress=False,
                auto_adjust=True,
                threads=False,
            )
            close = _extract_close(dl)
            if not close.empty:
                return close, ""
        except Exception as exc:  # noqa: BLE001
            err_msg = f"download fallback error attempt {attempt}: {exc}"

        if attempt == 1:
            time.sleep(3)

    return pd.Series(dtype=float), err_msg


def analyze_ticker(
    ticker: str,
    label: str,
    years: int = 10,
    window: int = 20,
    threshold: float = 0.02,
    stale_max_days: int = 7,
) -> TickerReport:
    """Run observable Markov + walk-forward + optional HMM analysis for one instrument."""
    close, err = fetch_ticker_close(ticker, years=years)
    if close.empty or len(close) < window + 30:
        return TickerReport(
            ticker=ticker,
            label=label,
            status="FAILED",
            rows=len(close),
            start_date="-",
            end_date="-",
            current_regime="-",
            next_signal=float("nan"),
            persist_bear=float("nan"),
            persist_sideways=float("nan"),
            persist_bull=float("nan"),
            stat_bear=float("nan"),
            stat_sideways=float("nan"),
            stat_bull=float("nan"),
            sharpe=float("nan"),
            max_drawdown=float("nan"),
            hmm_bull_daily_pct=None,
            note=err or "insufficient rows",
        )

    now_utc = pd.Timestamp.now("UTC").tz_localize(None)
    age_days = (now_utc - close.index.max()).days
    status = "STALE" if age_days > stale_max_days else "OK"
    note = f"last bar {age_days}d old" if status == "STALE" else "live feed"

    labels = label_regimes(close, window=window, threshold=threshold)
    P = build_transition_matrix(labels)
    pi = stationary_distribution(P)
    _ = n_step_forecast(P, 5)  # available for extension

    current_state = int(labels.iloc[-1])
    signal = signal_from_matrix(P, current_state)
    wf = walk_forward_backtest(close, labels, min_train=252)

    hmm_bull_pct: float | None = None
    try:
        returns = close.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        model, _ = fit_hmm(returns, n_components=3, random_state=42)
        if model is not None:
            means = np.array([model.means_[k][0] for k in range(model.n_components)], dtype=float)
            hmm_bull_pct = float(np.max(means) * 100.0)
    except Exception:  # noqa: BLE001
        hmm_bull_pct = None

    return TickerReport(
        ticker=ticker,
        label=label,
        status=status,
        rows=len(close),
        start_date=str(close.index.min().date()),
        end_date=str(close.index.max().date()),
        current_regime=STATES[current_state],
        next_signal=signal,
        persist_bear=float(P[0, 0] * 100.0),
        persist_sideways=float(P[1, 1] * 100.0),
        persist_bull=float(P[2, 2] * 100.0),
        stat_bear=float(pi[0] * 100.0),
        stat_sideways=float(pi[1] * 100.0),
        stat_bull=float(pi[2] * 100.0),
        sharpe=float(wf["sharpe"]),
        max_drawdown=float(wf["max_drawdown"] * 100.0),
        hmm_bull_daily_pct=hmm_bull_pct,
        close_series=close,
        regime_labels=labels,
        note=note,
    )


def _fmt_pct(val: float, decimals: int = 1, signed: bool = False) -> str:
    if not np.isfinite(val):
        return "-"
    return f"{val:+.{decimals}f}%" if signed else f"{val:.{decimals}f}%"


def _fmt_num(val: float, decimals: int = 2, signed: bool = False) -> str:
    if not np.isfinite(val):
        return "-"
    return f"{val:+.{decimals}f}" if signed else f"{val:.{decimals}f}"


def build_summary_table_html(reports: list[TickerReport], run_date_str: str) -> str:
    """Build inline-CSS HTML table using great_tables with centered column headers."""
    col_persist = "Persist (Bear / Sideways / Bull)"
    col_stationary = "Stationary (Bear / Sideways / Bull)"

    rows_data = []
    for r in reports:
        rows_data.append(
            {
                "Instrument": f"{r.ticker} ({r.label})",
                "Status": r.status,
                "Regime": r.current_regime,
                "Signal": _fmt_num(r.next_signal, 3, signed=True),
                col_persist: (
                    f"{_fmt_pct(r.persist_bear)} / {_fmt_pct(r.persist_sideways)} / {_fmt_pct(r.persist_bull)}"
                ),
                col_stationary: (
                    f"{_fmt_pct(r.stat_bear)} / {_fmt_pct(r.stat_sideways)} / {_fmt_pct(r.stat_bull)}"
                ),
                "WF Sharpe": _fmt_num(r.sharpe, 2),
                "WF Max DD": _fmt_pct(r.max_drawdown, 1),
                "HMM Bull/d": "-" if r.hmm_bull_daily_pct is None else f"{r.hmm_bull_daily_pct:+.2f}%",
                "Last Bar": r.end_date,
            }
        )

    df_tbl = pd.DataFrame(rows_data)
    gt_tbl = (
        GT(df_tbl)
        .tab_header(
            title="Markov Regime & Walk-Forward Summary",
            subtitle=f"Run date: {run_date_str} | 20d rolling return (+/-2.0% threshold) | No lookahead",
        )
        .cols_label(
            **{
                col_persist: md("Persist<br><span style='font-weight:400;font-size:85%;'>(Bear / Sideways / Bull)</span>"),
                col_stationary: md("Stationary<br><span style='font-weight:400;font-size:85%;'>(Bear / Sideways / Bull)</span>"),
                "WF Sharpe": md("WF<br>Sharpe"),
                "WF Max DD": md("WF<br>Max DD"),
                "HMM Bull/d": md("HMM<br>Bull/d"),
                "Last Bar": md("Last<br>Bar"),
            }
        )
        .cols_align(align="left", columns=["Instrument", "Status", "Regime", "Last Bar"])
        .cols_align(
            align="right",
            columns=[
                "Signal",
                col_persist,
                col_stationary,
                "WF Sharpe",
                "WF Max DD",
                "HMM Bull/d",
            ],
        )
        .tab_style(
            style=[style.fill(color="#f4f6f9"), style.text(weight="bold", align="center")],
            locations=loc.column_header(),
        )
        .tab_style(
            style=style.text(size="90.75%"),
            locations=loc.body(),
        )
        .tab_options(
            table_font_size="90.75%",
            data_row_padding="5px",
            column_labels_padding="8px",
        )
    )
    return gt_tbl.as_raw_html(inline_css=True)


def render_inline_chart_png(reports: list[TickerReport], out_path: Path) -> bool:
    """Render a compact 2-panel chart (normalized price & stationary regime mix) to PNG."""
    valid = [r for r in reports if r.close_series is not None and not r.close_series.empty]
    if not valid:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)

    # Panel 1: Rebased 1-year (or full available) price performance
    for r in valid:
        s = r.close_series.iloc[-252:] if len(r.close_series) >= 252 else r.close_series
        rebased = (s / s.iloc[0]) * 100.0
        ax1.plot(rebased.index, rebased.values, linewidth=1.6, label=r.ticker)
    ax1.set_title("1-Year Rebased Close (Base = 100)", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="best", fontsize=8, frameon=True)
    ax1.tick_params(axis="both", labelsize=8)

    # Panel 2: Long-run stationary regime mix
    tickers = [r.ticker for r in valid]
    bear_vals = np.array([0.0 if not np.isfinite(r.stat_bear) else r.stat_bear for r in valid])
    side_vals = np.array([0.0 if not np.isfinite(r.stat_sideways) else r.stat_sideways for r in valid])
    bull_vals = np.array([0.0 if not np.isfinite(r.stat_bull) else r.stat_bull for r in valid])

    y_pos = np.arange(len(tickers))
    ax2.barh(y_pos, bear_vals, color="#c0392b", height=0.58, label="Bear")
    ax2.barh(y_pos, side_vals, left=bear_vals, color="#7f8c8d", height=0.58, label="Sideways")
    ax2.barh(y_pos, bull_vals, left=bear_vals + side_vals, color="#1e8449", height=0.58, label="Bull")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(tickers, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Stationary Share (%)", fontsize=8.5)
    ax2.set_title("Stationary Regime Mix", fontsize=10, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8, frameon=True)
    ax2.tick_params(axis="x", labelsize=8)

    plt.tight_layout()
    fig.savefig(out_path, format="png", dpi=150)
    plt.close(fig)
    return out_path.exists()


def build_model_and_glossary_html() -> str:
    """Build inline-styled model explanation, glossary, and outcome reading guide."""
    return """
    <div style="margin-top:20px;padding:14px 16px;background:#ffffff;border:1px solid #e2e8f0;border-radius:4px;font-size:90.75%;line-height:1.5;">
      <h3 style="margin:0 0 8px 0;font-size:105%;color:#0f172a;">How the Markov Regime Model Works</h3>
      <p style="margin:0 0 8px 0;">
        Each instrument is classified daily into one of three observable regimes—<strong>Bear</strong>, <strong>Sideways</strong>, or <strong>Bull</strong>—based on its <strong>20-day rolling return</strong> relative to a <strong>&plusmn;2.0%</strong> threshold (below -2.0% = Bear, between -2.0% and +2.0% = Sideways, above +2.0% = Bull). From historical regime transitions, the model estimates a state transition matrix, next-day persistence probabilities, and the long-run steady-state distribution.
      </p>
      <p style="margin:0 0 14px 0;">
        To avoid lookahead bias, the <strong>walk-forward backtest</strong> steps day by day after an initial training window, refitting on historical data available up to day <em>t</em> and evaluating a simple directional rule driven by the sign of <code>Signal</code>. A separate 3-state <strong>Gaussian Hidden Markov Model (HMM)</strong> fits latent return states directly to daily return series to estimate average daily drift by regime.
      </p>

      <h3 style="margin:0 0 8px 0;font-size:105%;color:#0f172a;">Codes, Metrics &amp; Table Columns</h3>
      <table style="width:100%;border-collapse:collapse;">
        <tbody>
          <tr>
            <td style="padding:4px 10px 4px 0;vertical-align:top;white-space:nowrap;font-weight:600;color:#0f172a;">Bear / Sideways / Bull (B / S / Bu)</td>
            <td style="padding:4px 0;vertical-align:top;">The three market regimes: Bear (&lt; -2.0% over 20 days), Sideways (-2.0% to +2.0%), and Bull (&gt; +2.0%).</td>
          </tr>
          <tr>
            <td style="padding:4px 10px 4px 0;vertical-align:top;white-space:nowrap;font-weight:600;color:#0f172a;">Regime</td>
            <td style="padding:4px 0;vertical-align:top;">Current regime on the latest trading bar using the 20-day rolling return rule.</td>
          </tr>
          <tr>
            <td style="padding:4px 10px 4px 0;vertical-align:top;white-space:nowrap;font-weight:600;color:#0f172a;">Signal</td>
            <td style="padding:4px 0;vertical-align:top;">Net directional score implied by the regime transition matrix (positive leans bullish/long, negative leans bearish/short, near zero is neutral/choppy).</td>
          </tr>
          <tr>
            <td style="padding:4px 10px 4px 0;vertical-align:top;white-space:nowrap;font-weight:600;color:#0f172a;">Persist</td>
            <td style="padding:4px 0;vertical-align:top;">Self-transition probability: the likelihood of staying in Bear, Sideways, or Bull on the next trading day once in that state.</td>
          </tr>
          <tr>
            <td style="padding:4px 10px 4px 0;vertical-align:top;white-space:nowrap;font-weight:600;color:#0f172a;">Stationary</td>
            <td style="padding:4px 0;vertical-align:top;">Long-run steady-state share of time the transition matrix implies each regime occupies over the long run.</td>
          </tr>
          <tr>
            <td style="padding:4px 10px 4px 0;vertical-align:top;white-space:nowrap;font-weight:600;color:#0f172a;">WF Sharpe</td>
            <td style="padding:4px 0;vertical-align:top;"><strong>Walk-Forward Sharpe Ratio</strong>: annualized risk-adjusted return (mean daily return / daily volatility &times; &radic;252) from out-of-sample walk-forward trading on the raw <code>Signal</code> sign.</td>
          </tr>
          <tr>
            <td style="padding:4px 10px 4px 0;vertical-align:top;white-space:nowrap;font-weight:600;color:#0f172a;">WF Max DD</td>
            <td style="padding:4px 0;vertical-align:top;"><strong>Walk-Forward Maximum Drawdown</strong>: worst peak-to-trough percentage drop along the simulated walk-forward equity curve.</td>
          </tr>
          <tr>
            <td style="padding:4px 10px 4px 0;vertical-align:top;white-space:nowrap;font-weight:600;color:#0f172a;">HMM Bull/d</td>
            <td style="padding:4px 0;vertical-align:top;">Estimated average daily return (in %) of the highest-mean ("Bull") regime from a 3-state Gaussian HMM fitted on daily returns.</td>
          </tr>
          <tr>
            <td style="padding:4px 10px 4px 0;vertical-align:top;white-space:nowrap;font-weight:600;color:#0f172a;">Last Bar</td>
            <td style="padding:4px 0;vertical-align:top;">Date of the most recent market bar retrieved for that instrument.</td>
          </tr>
        </tbody>
      </table>

      <h3 style="margin:14px 0 8px 0;font-size:105%;color:#0f172a;">How to Read WF Sharpe, WF Max DD &amp; HMM Bull/d</h3>
      <table style="width:100%;border-collapse:collapse;">
        <tbody>
          <tr>
            <td style="padding:4px 10px 4px 0;vertical-align:top;white-space:nowrap;font-weight:600;color:#0f172a;">WF Sharpe</td>
            <td style="padding:4px 0;vertical-align:top;">
              <strong>Strong (&gt; +1.0):</strong> Solid risk-adjusted out-of-sample return per unit of volatility (uncommon for an un-tuned rule).<br>
              <strong>Weak / Marginal (0.0 to +1.0):</strong> Modest positive edge; low values (&lt; +0.3) indicate noisy or fragile risk-adjusted returns.<br>
              <strong>Negative (&lt; 0.0):</strong> The walk-forward sign rule lost money net over the test window (often from lagging regime flips or shorting rallies).
            </td>
          </tr>
          <tr>
            <td style="padding:4px 10px 4px 0;vertical-align:top;white-space:nowrap;font-weight:600;color:#0f172a;">WF Max DD</td>
            <td style="padding:4px 0;vertical-align:top;">
              <strong>Shallow / Contained (e.g., 0% to -15%):</strong> Limited peak-to-trough equity loss along the walk-forward path.<br>
              <strong>Moderate to Deep (-15% to -35%):</strong> Substantial interim drawdowns requiring strong recovery discipline.<br>
              <strong>Severe (&lt; -35%):</strong> Deep capital erosion—either a sharp adverse shock or a persistent downward equity curve when WF Sharpe is negative.
            </td>
          </tr>
          <tr>
            <td style="padding:4px 10px 4px 0;vertical-align:top;white-space:nowrap;font-weight:600;color:#0f172a;">HMM Bull/d</td>
            <td style="padding:4px 0;vertical-align:top;">
              <strong>Positive &amp; Meaningful (e.g., &gt; +0.10%/d):</strong> The highest-mean latent regime captures clear positive daily drift.<br>
              <strong>Near Zero / Weak (around 0.00% to +0.10%/d):</strong> Mild or range-bound upward drift in the top HMM state.<br>
              <strong>Negative (&lt; 0.00%/d):</strong> Even the highest-mean HMM state had negative average daily drift over the sample—a sign of broad bearishness or noisy regime separation.
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    """


def build_email_html(table_html: str, has_chart: bool, reports: list[TickerReport], run_date_str: str) -> str:
    """Assemble HTML email body with inline CID chart, feed status, and model/glossary footer."""
    chart_block = (
        '<div style="margin:16px 0;text-align:center;">'
        '<img src="cid:markov_regimes_chart" alt="Markov Regime Chart" '
        'style="max-width:100%;height:auto;border:1px solid #e2e8f0;border-radius:4px;" />'
        "</div>"
        if has_chart
        else ""
    )

    feed_items = []
    for r in reports:
        feed_items.append(
            f"<li><strong>{r.ticker}</strong> [{r.status}]: {r.rows} rows "
            f"({r.start_date} to {r.end_date}) — {r.note}</li>"
        )
    feed_html = "<ul style='margin:6px 0 0 18px;padding:0;line-height:1.45;'>" + "".join(feed_items) + "</ul>"
    glossary_html = build_model_and_glossary_html()

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    font-size: 90.75%;
    color: #1e293b;
    margin: 16px;
  }}
  .wrap {{
    max-width: 980px;
    margin: 0 auto;
  }}
  .feed-box {{
    margin-top: 18px;
    padding: 10px 14px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    font-size: 90.75%;
  }}
  .disclaimer {{
    margin-top: 12px;
    color: #64748b;
    font-size: 90.75%;
  }}
</style>
</head>
<body>
  <div class="wrap">
    <h2 style="margin:0 0 8px 0;">Daily Markov Regime Send-Out ({run_date_str})</h2>
    {table_html}
    {chart_block}
    <div class="feed-box">
      <strong>Feed Status &amp; Coverage</strong>
      {feed_html}
    </div>
    {glossary_html}
    <p class="disclaimer">
      Historical walk-forward backtest results are not forward-looking investment advice.
    </p>
  </div>
</body>
</html>"""


def send_gmail_html(subject: str, html_body: str, chart_path: Path | None) -> None:
    """Send HTML email with inline CID image (no file attachments) via Gmail SMTP."""
    sender = os.environ.get("GMAIL_SENDER", "").strip()
    app_password = os.environ.get("GMAIL_APP_PASSWORD", "").strip()
    recipient = os.environ.get("RECIPIENT_EMAIL", "").strip() or sender

    if not sender or not app_password or not recipient:
        raise RuntimeError("Missing GMAIL_SENDER, GMAIL_APP_PASSWORD, or RECIPIENT_EMAIL.")

    msg = MIMEMultipart("related")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient

    alt_part = MIMEMultipart("alternative")
    alt_part.attach(MIMEText("HTML email client required to view this daily Markov report.", "plain", "utf-8"))
    alt_part.attach(MIMEText(html_body, "html", "utf-8"))
    msg.attach(alt_part)

    if chart_path is not None and chart_path.exists():
        img = MIMEImage(chart_path.read_bytes(), _subtype="png")
        img.add_header("Content-ID", "<markov_regimes_chart>")
        img.add_header("Content-Disposition", "inline", filename=chart_path.name)
        msg.attach(img)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as server:
        server.login(sender, app_password)
        server.sendmail(sender, [recipient], msg.as_string())


def main(argv: Iterable[str] | None = None) -> int:
    load_env_config()
    args_list = list(sys.argv[1:] if argv is None else argv)
    dry_run = "--dry-run" in args_list

    run_ts = pd.Timestamp.now("UTC")
    run_date_str = run_ts.strftime("%Y-%m-%d %H:%M UTC")

    reports = [
        analyze_ticker(ticker=tkr, label=lbl, years=10, window=20, threshold=0.02)
        for tkr, lbl in DEFAULT_TICKERS
    ]

    table_html = build_summary_table_html(reports, run_date_str=run_date_str)
    chart_path = REPO_ROOT / ".markov_chart.png"
    has_chart = render_inline_chart_png(reports, chart_path)
    html_body = build_email_html(table_html, has_chart=has_chart, reports=reports, run_date_str=run_date_str)

    if dry_run:
        preview_path = REPO_ROOT / ".markov_report_preview.html"
        preview_path.write_text(html_body, encoding="utf-8")
        print(f"Dry run complete. Preview written to {preview_path}")
    else:
        send_gmail_html(
            subject=f"Markov Regime Daily Report — {run_ts.strftime('%Y-%m-%d')}",
            html_body=html_body,
            chart_path=chart_path if has_chart else None,
        )
        print("Daily Markov regime email sent.")

    if chart_path.exists():
        try:
            chart_path.unlink()
        except OSError:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())