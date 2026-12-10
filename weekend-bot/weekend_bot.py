import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

# Paths relative to weekend-bot/
BOT_DIR = Path(__file__).resolve().parent
DATA_DIR = BOT_DIR / "data"
LOG_PATH = BOT_DIR / "bot_log.csv"
BACKTEST_JSON_PATH = BOT_DIR / "backtest_summary.json"
SIGNAL_HTML_PATH = BOT_DIR / "latest_signal.html"
SIGNAL_TXT_PATH = BOT_DIR / "latest_signal.txt"

# Strategy parameters (matching weekend_test.py)
COINS = [
    "BTC-USD", "ETH-USD", "BNB-USD", "XRP-USD", "ADA-USD",
    "SOL-USD", "DOGE-USD", "DOT-USD", "AVAX-USD", "LINK-USD",
    "LTC-USD", "BCH-USD", "ATOM-USD", "XLM-USD", "ALGO-USD",
    "ETC-USD", "FIL-USD", "AAVE-USD", "SNX-USD",
]
MA_WINDOW = 20
FEE_RATE = 0.0012
START_CAPITAL = 1000.0
NUM_POTS = len(COINS)


def load_backtest_summary() -> dict | None:
    """Loads cached backtest metrics written by weekend_test.py if available."""
    if not BACKTEST_JSON_PATH.exists():
        return None
    try:
        return json.loads(BACKTEST_JSON_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def compute_trade_performance(current_prices: dict[str, float]) -> tuple[list[dict], list[dict], float]:
    """
    Reconstructs open and closed weekend trades from bot_log.csv.
    Returns (open_trades, closed_trades, realized_net_pnl).
    """
    if not LOG_PATH.exists():
        return [], [], 0.0

    with LOG_PATH.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        return [], [], 0.0

    # Active lot tracking per coin: {"entry_ts": str, "entry_px": float, "qty": float, "entry_cost": float}
    active_lots: dict[str, dict] = {}
    closed_trades: list[dict] = []
    realized_net_pnl = 0.0

    # Track prior prices from earlier log snapshots as fallback if a coin is missing in current_prices
    last_known_px: dict[str, float] = dict(current_prices)

    for row in rows:
        ts = row.get("timestamp_utc", "")
        action = row.get("action", "")
        eq_val = float(row.get("equity") or START_CAPITAL)
        cash_val = float(row.get("cash") or 0.0)
        pos_field = row.get("positions") or ""

        row_pos: dict[str, float] = {}
        for item in pos_field.split(";"):
            if ":" in item:
                sym, qty_s = item.split(":", 1)
                qty_f = float(qty_s)
                if qty_f > 0:
                    row_pos[sym] = qty_f

        # Infer implied price on entry/exit rows when possible
        pos_value_implied = max(0.0, eq_val - cash_val)
        total_qty_implied = sum(row_pos.values())

        if action == "THURSDAY CLOSE ENTRY":
            for sym, qty in row_pos.items():
                if sym not in active_lots:
                    px = current_prices.get(sym) or last_known_px.get(sym)
                    if not px and total_qty_implied > 0:
                        px = pos_value_implied / total_qty_implied
                    px = float(px or 0.0)
                    # Note: in run_once(), qty = (spend * (1 - FEE_RATE)) / price
                    gross_notional = qty * px / (1.0 - FEE_RATE) if px > 0 else 0.0
                    active_lots[sym] = {
                        "coin": sym,
                        "entry_date": ts[:10],
                        "entry_px": px,
                        "qty": qty,
                        "entry_cost": gross_notional,
                    }

        elif action == "SUNDAY CLOSE EXIT" and active_lots:
            # Estimate total exit proceeds from cash change if available
            for sym, lot in list(active_lots.items()):
                exit_px = float(current_prices.get(sym) or last_known_px.get(sym) or lot["entry_px"])
                net_proceeds = lot["qty"] * exit_px * (1.0 - FEE_RATE)
                net_pnl = net_proceeds - lot["entry_cost"]
                net_pct = (net_pnl / lot["entry_cost"]) * 100.0 if lot["entry_cost"] > 0 else 0.0
                realized_net_pnl += net_pnl
                closed_trades.append(
                    {
                        "coin": sym,
                        "entry_date": lot["entry_date"],
                        "exit_date": ts[:10],
                        "entry_px": lot["entry_px"],
                        "exit_px": exit_px,
                        "net_pnl": net_pnl,
                        "net_pct": net_pct,
                    }
                )
                del active_lots[sym]

    open_trades: list[dict] = []
    for sym, lot in active_lots.items():
        live_px = float(current_prices.get(sym) or last_known_px.get(sym) or lot["entry_px"])
        est_net_proceeds = lot["qty"] * live_px * (1.0 - FEE_RATE)
        unreal_pnl = est_net_proceeds - lot["entry_cost"]
        unreal_pct = (unreal_pnl / lot["entry_cost"]) * 100.0 if lot["entry_cost"] > 0 else 0.0
        open_trades.append(
            {
                "coin": sym,
                "entry_date": lot["entry_date"],
                "entry_px": lot["entry_px"],
                "last_px": live_px,
                "unreal_pnl": unreal_pnl,
                "unreal_pct": unreal_pct,
            }
        )

    return open_trades, closed_trades, realized_net_pnl


def build_overview_sections(current_prices: dict[str, float]) -> tuple[str, str]:
    """Builds plain-text and HTML sections for Backtest Summary + Entered/Closed Trades."""
    bt = load_backtest_summary()
    open_trades, closed_trades, realized_pnl = compute_trade_performance(current_prices)
    unrealized_pnl = sum(t["unreal_pnl"] for t in open_trades)

    # --- Plain text ---
    txt_parts = ["\n--- BACKTEST SUMMARY OVERVIEW ---"]
    if bt:
        txt_parts.append(
            f"Period: {bt.get('period', '2021-09-23 to 2026-09-20')} | "
            f"Rule: {bt.get('rule', 'Thu buy / Sun sell, 20D MA, 0.12% fee/side')}"
        )
        txt_parts.append(
            f"Start: ${float(bt.get('start_capital', START_CAPITAL)):,.2f} -> "
            f"End: ${float(bt.get('final_equity', 0.0)):,.2f} "
            f"({float(bt.get('total_return_pct', 0.0)):+.2f}% vs Hold "
            f"{float(bt.get('hold_return_pct', 0.0)):+.2f}%)"
        )
        txt_parts.append(
            f"CAGR: {float(bt.get('cagr_pct', 0.0)):+.2f}% | "
            f"Max DD: {float(bt.get('max_drawdown_pct', 0.0)):.2f}% | "
            f"Win Rate: {float(bt.get('win_rate_pct', 0.0)):.1f}% | "
            f"Trades: {int(bt.get('total_trades', 0))}"
        )
    else:
        txt_parts.append("No backtest_summary.json found yet (run weekend_test.py to generate).")

    txt_parts.append("\n--- ENTERED TRADES & WEEKEND PERFORMANCE ---")
    txt_parts.append(
        f"Realized Net P&L: ${realized_pnl:+,.2f} | Open Est. Net P&L: ${unrealized_pnl:+,.2f}"
    )
    if open_trades:
        txt_parts.append("Open Positions:")
        for t in open_trades:
            txt_parts.append(
                f"  - {t['coin']} (in {t['entry_date']} @ {t['entry_px']:.4f}, now {t['last_px']:.4f}): "
                f"${t['unreal_pnl']:+.2f} ({t['unreal_pct']:+.2f}%)"
            )
    else:
        txt_parts.append("Open Positions: None")

    if closed_trades:
        txt_parts.append("Recent Closed Trades:")
        for t in closed_trades[-8:]:
            txt_parts.append(
                f"  - {t['coin']} ({t['entry_date']} -> {t['exit_date']}, "
                f"{t['entry_px']:.4f} -> {t['exit_px']:.4f}): "
                f"${t['net_pnl']:+.2f} ({t['net_pct']:+.2f}%)"
            )

    # --- HTML ---
    if bt:
        bt_html = f"""
        <h4 style="margin: 16px 0 6px;">Backtest Summary Overview</h4>
        <p style="color: #555; font-size: 12px; margin: 0 0 8px;">
          {bt.get('period', '2021-09-23 to 2026-09-20')} &middot;
          {bt.get('universe', '19 coins')} &middot;
          {bt.get('rule', 'Thu buy / Sun sell, 20D MA, 0.12% fee/side')}
        </p>
        <table style="border-collapse: collapse; width: 100%; max-width: 640px; font-size: 12px;">
          <tr style="background: #f5f5f5;">
            <th style="padding: 5px 8px; border: 1px solid #ddd; text-align: left;">Start</th>
            <th style="padding: 5px 8px; border: 1px solid #ddd; text-align: left;">Final Equity</th>
            <th style="padding: 5px 8px; border: 1px solid #ddd; text-align: left;">Return</th>
            <th style="padding: 5px 8px; border: 1px solid #ddd; text-align: left;">Buy &amp; Hold</th>
            <th style="padding: 5px 8px; border: 1px solid #ddd; text-align: left;">CAGR</th>
            <th style="padding: 5px 8px; border: 1px solid #ddd; text-align: left;">Max DD</th>
            <th style="padding: 5px 8px; border: 1px solid #ddd; text-align: left;">Win Rate</th>
            <th style="padding: 5px 8px; border: 1px solid #ddd; text-align: left;">Trades</th>
          </tr>
          <tr>
            <td style="padding: 5px 8px; border: 1px solid #ddd;">${float(bt.get('start_capital', START_CAPITAL)):,.2f}</td>
            <td style="padding: 5px 8px; border: 1px solid #ddd;"><strong>${float(bt.get('final_equity', 0.0)):,.2f}</strong></td>
            <td style="padding: 5px 8px; border: 1px solid #ddd;">{float(bt.get('total_return_pct', 0.0)):+.2f}%</td>
            <td style="padding: 5px 8px; border: 1px solid #ddd;">{float(bt.get('hold_return_pct', 0.0)):+.2f}%</td>
            <td style="padding: 5px 8px; border: 1px solid #ddd;">{float(bt.get('cagr_pct', 0.0)):+.2f}%</td>
            <td style="padding: 5px 8px; border: 1px solid #ddd;">{float(bt.get('max_drawdown_pct', 0.0)):.2f}%</td>
            <td style="padding: 5px 8px; border: 1px solid #ddd;">{float(bt.get('win_rate_pct', 0.0)):.1f}%</td>
            <td style="padding: 5px 8px; border: 1px solid #ddd;">{int(bt.get('total_trades', 0))}</td>
          </tr>
        </table>
        """
    else:
        bt_html = """
        <h4 style="margin: 16px 0 6px;">Backtest Summary Overview</h4>
        <p style="color: #666; font-size: 12px;">Run <code>weekend_test.py</code> to generate <code>backtest_summary.json</code>.</p>
        """

    if open_trades:
        open_lis = "".join(
            f"<li><strong>{t['coin']}</strong> (entry {t['entry_date']} @ {t['entry_px']:.4f}, "
            f"last {t['last_px']:.4f}): <strong>${t['unreal_pnl']:+.2f}</strong> ({t['unreal_pct']:+.2f}%)</li>"
            for t in open_trades
        )
    else:
        open_lis = "<li>None</li>"

    if closed_trades:
        closed_trs = "".join(
            f"<tr>"
            f"<td style='padding: 5px 8px; border: 1px solid #ddd;'>{t['coin']}</td>"
            f"<td style='padding: 5px 8px; border: 1px solid #ddd;'>{t['entry_date']}</td>"
            f"<td style='padding: 5px 8px; border: 1px solid #ddd;'>{t['exit_date']}</td>"
            f"<td style='padding: 5px 8px; border: 1px solid #ddd;'>{t['entry_px']:.4f}</td>"
            f"<td style='padding: 5px 8px; border: 1px solid #ddd;'>{t['exit_px']:.4f}</td>"
            f"<td style='padding: 5px 8px; border: 1px solid #ddd;'><strong>${t['net_pnl']:+.2f}</strong></td>"
            f"<td style='padding: 5px 8px; border: 1px solid #ddd;'>{t['net_pct']:+.2f}%</td>"
            f"</tr>"
            for t in closed_trades[-8:]
        )
    else:
        closed_trs = (
            "<tr><td colspan='7' style='padding: 5px 8px; border: 1px solid #ddd; color: #666;'>"
            "No closed trades logged yet</td></tr>"
        )

    trades_html = f"""
    <h4 style="margin: 16px 0 6px;">Entered Trades &amp; Weekend Performance</h4>
    <p style="font-size: 12px; margin: 4px 0;">
      Realized Net P&amp;L: <strong>${realized_pnl:+,.2f}</strong> &middot;
      Open Est. Net P&amp;L: <strong>${unrealized_pnl:+,.2f}</strong>
    </p>
    <p style="font-size: 12px; margin: 6px 0 2px;"><strong>Open Positions:</strong></p>
    <ul style="font-size: 12px; margin: 0 0 10px; padding-left: 18px;">{open_lis}</ul>
    <table style="border-collapse: collapse; width: 100%; max-width: 640px; font-size: 12px;">
      <tr style="background: #f5f5f5;">
        <th style="padding: 5px 8px; border: 1px solid #ddd; text-align: left;">Coin</th>
        <th style="padding: 5px 8px; border: 1px solid #ddd; text-align: left;">Entry</th>
        <th style="padding: 5px 8px; border: 1px solid #ddd; text-align: left;">Exit</th>
        <th style="padding: 5px 8px; border: 1px solid #ddd; text-align: left;">Entry Px</th>
        <th style="padding: 5px 8px; border: 1px solid #ddd; text-align: left;">Exit Px</th>
        <th style="padding: 5px 8px; border: 1px solid #ddd; text-align: left;">Net P&amp;L</th>
        <th style="padding: 5px 8px; border: 1px solid #ddd; text-align: left;">Return</th>
      </tr>
      {closed_trs}
    </table>
    """

    return "\n".join(txt_parts), bt_html + trades_html


def write_signal_summary(
    action: str,
    selected_coins: list[str],
    equity: float,
    cash: float,
    notes: str = "",
    current_prices: dict[str, float] | None = None,
) -> None:
    """Writes formatted HTML and plain-text summaries for your Gmail send-out script."""
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    coins_str = ", ".join(selected_coins) if selected_coins else "None (100% Cash)"
    prices_map = current_prices or {}
    txt_overview, html_overview = build_overview_sections(prices_map)

    txt = (
        f"Weekend Crypto Bot — {action} ({stamp})\n"
        f"Qualifying Coins (> {MA_WINDOW}D MA): {coins_str}\n"
        f"Portfolio Equity: ${equity:,.2f} | Cash Buffer: ${cash:,.2f}\n"
        f"{notes}\n"
        f"{txt_overview}\n"
    ).strip()

    html = f"""
    <div style="font-family: Arial, sans-serif; line-height: 1.5; color: #222;">
      <h3 style="margin-bottom: 6px;">Weekend Crypto Bot — {action}</h3>
      <p style="color: #555; margin-top: 0;">Run time: {stamp}</p>
      <table style="border-collapse: collapse; width: 100%; max-width: 520px;">
        <tr>
          <td style="padding: 6px 10px; border: 1px solid #ddd;"><strong>Qualifying Coins (&gt; {MA_WINDOW}D MA)</strong></td>
          <td style="padding: 6px 10px; border: 1px solid #ddd;">{coins_str}</td>
        </tr>
        <tr>
          <td style="padding: 6px 10px; border: 1px solid #ddd;"><strong>Portfolio Equity</strong></td>
          <td style="padding: 6px 10px; border: 1px solid #ddd;">${equity:,.2f}</td>
        </tr>
        <tr>
          <td style="padding: 6px 10px; border: 1px solid #ddd;"><strong>Cash Buffer</strong></td>
          <td style="padding: 6px 10px; border: 1px solid #ddd;">${cash:,.2f}</td>
        </tr>
      </table>
      {f'<p style="margin-top: 10px;">{notes}</p>' if notes else ''}
      {html_overview}
    </div>
    """.strip()

    SIGNAL_TXT_PATH.write_text(txt, encoding="utf-8")
    SIGNAL_HTML_PATH.write_text(html, encoding="utf-8")


def fetch_daily_close(ticker: str) -> pd.Series:
    """Downloads recent daily closes and updates local CSV cache."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = DATA_DIR / f"{ticker.replace('-', '_')}_1d.csv"

    df = yf.download(ticker, period="90d", interval="1d", progress=False, auto_adjust=True)
    if df.empty:
        if cache_file.exists():
            cached = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            return cached["Close"].squeeze()
        return pd.Series(dtype=float)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.to_csv(cache_file)
    return df["Close"].dropna()


def load_state() -> dict:
    """Reads latest position and cash state from bot_log.csv."""
    if not LOG_PATH.exists():
        return {"cash": START_CAPITAL, "positions": {}, "last_action": "INIT"}

    with LOG_PATH.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        return {"cash": START_CAPITAL, "positions": {}, "last_action": "INIT"}

    last = rows[-1]
    positions = {}
    if last.get("positions"):
        for item in last["positions"].split(";"):
            if ":" in item:
                sym, qty = item.split(":", 1)
                positions[sym] = float(qty)

    return {
        "cash": float(last["cash"]),
        "positions": positions,
        "last_action": last.get("action", "INIT"),
    }


def append_log(action: str, coins: list[str], cash: float, equity: float, positions: dict) -> None:
    """Appends a new state row to bot_log.csv."""
    file_exists = LOG_PATH.exists()
    pos_str = ";".join(f"{k}:{v:.8f}" for k, v in positions.items())
    coins_str = ",".join(coins) if coins else "NONE"

    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["timestamp_utc", "action", "coins", "cash", "equity", "positions"],
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "action": action,
                "coins": coins_str,
                "cash": f"{cash:.4f}",
                "equity": f"{equity:.4f}",
                "positions": pos_str,
            }
        )


def evaluate_signals() -> tuple[list[str], dict[str, float]]:
    """Checks which coins closed above their 20-day moving average."""
    qualifying = []
    latest_prices = {}

    for ticker in COINS:
        closes = fetch_daily_close(ticker)
        if len(closes) < MA_WINDOW:
            continue

        last_close = float(closes.iloc[-1])
        ma_20 = float(closes.iloc[-MA_WINDOW:].mean())
        sym = ticker.replace("-USD", "")
        latest_prices[sym] = last_close

        if last_close > ma_20:
            qualifying.append(sym)

    return qualifying, latest_prices


def run_once() -> None:
    now_utc = datetime.now(timezone.utc)
    weekday = now_utc.weekday()  # Mon=0 ... Thu=3, Fri=4 ... Sun=6
    state = load_state()
    cash = state["cash"]
    positions = state["positions"]

    qualifying, prices = evaluate_signals()

    # Friday 00:30 UTC evaluates Thursday daily close -> BUY qualifying coins
    if weekday == 4 and not positions:
        pot_size = cash / NUM_POTS
        new_positions = {}
        for sym in qualifying:
            price = prices.get(sym)
            if price and price > 0:
                spend = pot_size
                qty = (spend * (1.0 - FEE_RATE)) / price
                new_positions[sym] = qty
                cash -= spend

        positions = new_positions
        pos_value = sum(qty * prices.get(sym, 0.0) for sym, qty in positions.items())
        equity = cash + pos_value
        action = "THURSDAY CLOSE ENTRY"
        notes = (
            f"Allocated 1/{NUM_POTS} pot (${pot_size:,.2f}) per qualifying coin after {FEE_RATE*100:.2f}% fee."
            if positions
            else "No coins closed above the 20-day MA. Holding 100% cash over the weekend."
        )
        append_log(action, list(positions.keys()), cash, equity, positions)
        write_signal_summary(action, list(positions.keys()), equity, cash, notes, prices)
        print(f"[{action}] Coins: {list(positions.keys()) or 'None'} | Equity: ${equity:,.2f}")

    # Monday 00:30 UTC evaluates Sunday daily close -> SELL all open positions
    elif weekday == 0 and positions:
        proceeds = 0.0
        closed_syms = list(positions.keys())
        for sym, qty in positions.items():
            price = prices.get(sym, 0.0)
            proceeds += qty * price * (1.0 - FEE_RATE)

        cash += proceeds
        positions = {}
        equity = cash
        action = "SUNDAY CLOSE EXIT"
        notes = f"Closed weekend positions ({', '.join(closed_syms)}) back to USD cash after {FEE_RATE*100:.2f}% fee."
        append_log(action, [], cash, equity, positions)
        write_signal_summary(action, [], equity, cash, notes, prices)
        print(f"[{action}] Closed: {closed_syms} | Cash/Equity: ${equity:,.2f}")

    # Manual / mid-week status check
    else:
        pos_value = sum(qty * prices.get(sym, 0.0) for sym, qty in positions.items())
        equity = cash + pos_value
        action = "STATUS CHECK"
        active = list(positions.keys()) if positions else qualifying
        notes = (
            f"Currently holding: {', '.join(positions.keys())}."
            if positions
            else f"Currently in cash. Coins currently above {MA_WINDOW}D MA: {', '.join(qualifying) or 'None'}."
        )
        write_signal_summary(action, active, equity, cash, notes, prices)
        print(f"[{action}] {notes} | Equity: ${equity:,.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Weekend Crypto Practice Bot")
    parser.add_argument("--once", action="store_true", help="Run a single check and exit")
    args = parser.parse_args()
    run_once()