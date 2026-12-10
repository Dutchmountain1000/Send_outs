import warnings
warnings.filterwarnings("ignore")

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import settings

settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_JSON_PATH = Path(__file__).resolve().parent / "backtest_summary.json"


def fetch_closes(coins: list[str], start: str = "2020-06-01") -> pd.DataFrame:
    """Download and cache daily USD closes; sanitize dead-coin spikes."""
    series_dict = {}
    for coin in coins:
        sym = settings.to_yahoo_symbol(coin)
        cache_path = settings.DATA_DIR / f"{coin}_1d.csv"

        if cache_path.exists():
            s = pd.read_csv(cache_path, index_col=0, parse_dates=True)["Close"]
        else:
            df = yf.download(sym, start=start, interval="1d", auto_adjust=True, progress=False)
            if df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                s = df["Close"][sym]
            else:
                s = df["Close"]
            s = s.dropna()
            s = s[s > 0]
            s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
            s = s[~s.index.duplicated(keep="last")]
            s.to_frame(name="Close").to_csv(cache_path)
            time.sleep(0.15)

        if not s.empty:
            series_dict[coin] = s

    prices = pd.DataFrame(series_dict).sort_index()
    # Filter dead-coin bad prints (>100% single-day jump -> treat as 0 / dead)
    pct = prices.pct_change()
    bad_spike = pct > 1.0
    for col in prices.columns:
        if bad_spike[col].any():
            first_bad = bad_spike[col].idxmax()
            prices.loc[first_bad:, col] = 0.0

    # Hold stopped coins at their last valid price
    prices = prices.ffill()
    return prices


def run_pot_strategy(
    prices: pd.DataFrame,
    start_date: str = "2021-09-23",
    end_date: str = "2026-09-20",
    buy_day: int = settings.BUY_DAY,
    sell_day: int = settings.SELL_DAY,
    ma_window: int = settings.MA_WINDOW,
    fee: float = settings.FEE_RATE,
    capital: float = settings.START_CAPITAL,
) -> dict:
    """Equal-pot weekly strategy: buy on buy_day close if close > MA, sell on sell_day close."""
    ma = prices.rolling(ma_window, min_periods=ma_window).mean()
    sub_p = prices.loc[start_date:end_date]
    sub_ma = ma.loc[start_date:end_date]

    n_coins = len(prices.columns)
    balance = capital
    sunday_curve = []
    weekend_returns = []
    active_weekend_trades = 0
    winning_weekend_trades = 0

    buy_dates = sub_p.index[sub_p.index.dayofweek == buy_day]
    for b_date in buy_dates:
        # Next matching sell_day within 6 days
        days_ahead = (sell_day - buy_day) % 7
        if days_ahead == 0:
            days_ahead = 7
        s_date = b_date + pd.Timedelta(days=days_ahead)
        if s_date not in sub_p.index:
            continue

        p_buy = sub_p.loc[b_date]
        p_sell = sub_p.loc[s_date]
        m_buy = sub_ma.loc[b_date]

        qual = (p_buy > m_buy) & (p_buy > 0) & (p_sell >= 0) & m_buy.notna()
        pot = balance / n_coins
        week_pnl = 0.0
        n_qual = int(qual.sum())

        for coin in prices.columns:
            if qual[coin]:
                entry = p_buy[coin] * (1.0 + fee)
                exit_p = p_sell[coin] * (1.0 - fee)
                trade_pnl = pot * ((exit_p / entry) - 1.0)
                week_pnl += trade_pnl
                if trade_pnl > 0:
                    winning_weekend_trades += 1

        if n_qual > 0:
            active_weekend_trades += n_qual

        prev_bal = balance
        balance += week_pnl
        weekend_returns.append((s_date, balance / prev_bal - 1.0))
        sunday_curve.append((s_date, balance))

    curve = pd.Series(dict(sunday_curve))
    wk_ret = pd.Series(dict(weekend_returns))
    max_dd = ((curve / curve.cummax()) - 1.0).min() if not curve.empty else 0.0

    # Calendar year returns
    yearly = {}
    if not curve.empty:
        for yr, grp in curve.groupby(curve.index.year):
            prev_yr_end = curve[curve.index.year < yr]
            base = prev_yr_end.iloc[-1] if not prev_yr_end.empty else capital
            yearly[yr] = (grp.iloc[-1] / base) - 1.0

    win_rate_pct = (
        (winning_weekend_trades / active_weekend_trades) * 100.0
        if active_weekend_trades > 0
        else 0.0
    )

    return {
        "final": balance,
        "max_dd": max_dd,
        "losing_weekends": int((wk_ret < 0).sum()),
        "total_weekends": len(wk_ret),
        "total_trades": active_weekend_trades,
        "win_rate_pct": win_rate_pct,
        "yearly": yearly,
        "curve": curve,
    }


def run_buy_and_hold(
    prices: pd.DataFrame,
    start_date: str = "2021-09-23",
    end_date: str = "2026-09-20",
    capital: float = settings.START_CAPITAL,
) -> dict:
    sub = prices.loc[start_date:end_date]
    n_coins = len(sub.columns)
    pot = capital / n_coins
    units = {}
    cash = {}

    for col in sub.columns:
        valid = sub[col][sub[col] > 0]
        if valid.empty:
            units[col] = 0.0
            cash[col] = pot
        else:
            units[col] = pot / valid.iloc[0]
            cash[col] = 0.0

    # Track on Sundays to match strategy drawdown cadence
    sundays = sub.index[sub.index.dayofweek == 6]
    vals = []
    for dt in sundays:
        total = 0.0
        for col in sub.columns:
            px = sub.loc[dt, col]
            if pd.notna(px) and px > 0 and units[col] > 0:
                total += units[col] * px
            else:
                total += cash[col]
        vals.append((dt, total))

    curve = pd.Series(dict(vals))
    max_dd = ((curve / curve.cummax()) - 1.0).min()
    return {"final": curve.iloc[-1], "max_dd": max_dd, "curve": curve}


def run_anyday_3slot(prices: pd.DataFrame, start_date="2021-09-23", end_date="2026-09-20") -> float:
    """Any-day entry holding 3 days, 3 overlapping slots per coin pot."""
    ma = prices.rolling(settings.MA_WINDOW, min_periods=settings.MA_WINDOW).mean()
    sub_p = prices.loc[start_date:end_date]
    sub_ma = ma.loc[start_date:end_date]
    n_coins = len(prices.columns)
    pots = {c: settings.START_CAPITAL / n_coins for c in prices.columns}
    # Active positions per coin: list of (exit_date, slot_capital, entry_price)
    active = {c: [] for c in prices.columns}

    for dt in sub_p.index:
        for c in prices.columns:
            # Close exiting positions first
            remaining = []
            for ex_dt, slot_cap, ent_px in active[c]:
                if dt >= ex_dt:
                    px = sub_p.loc[dt, c]
                    exit_px = (px if pd.notna(px) and px > 0 else 0.0) * (1.0 - settings.FEE_RATE)
                    pots[c] += slot_cap * (exit_px / ent_px)
                else:
                    remaining.append((ex_dt, slot_cap, ent_px))
            active[c] = remaining

            # Enter if qualifies and slot free (<3 active)
            px = sub_p.loc[dt, c]
            m = sub_ma.loc[dt, c]
            if len(active[c]) < 3 and pd.notna(px) and pd.notna(m) and px > m and px > 0:
                free_slots = 3 - len(active[c])
                alloc = pots[c] / free_slots
                if alloc > 0:
                    pots[c] -= alloc
                    ex_dt = dt + pd.Timedelta(days=3)
                    active[c].append((ex_dt, alloc, px * (1.0 + settings.FEE_RATE)))

    # Settle remaining at end
    total = sum(pots.values())
    last_dt = sub_p.index[-1]
    for c in prices.columns:
        px = sub_p.loc[last_dt, c]
        for _, slot_cap, ent_px in active[c]:
            total += slot_cap * ((px * (1.0 - settings.FEE_RATE)) / ent_px)
    return total


def run_whole_balance(prices: pd.DataFrame, start_date="2021-09-23", end_date="2026-09-20") -> dict:
    """Split entire balance equally across ONLY qualifying coins each Thursday."""
    ma = prices.rolling(settings.MA_WINDOW, min_periods=settings.MA_WINDOW).mean()
    sub_p = prices.loc[start_date:end_date]
    sub_ma = ma.loc[start_date:end_date]
    balance = settings.START_CAPITAL
    curve = []

    for b_date in sub_p.index[sub_p.index.dayofweek == 3]:
        s_date = b_date + pd.Timedelta(days=3)
        if s_date not in sub_p.index:
            continue
        p_buy, p_sell, m_buy = sub_p.loc[b_date], sub_p.loc[s_date], sub_ma.loc[b_date]
        qual_coins = [c for c in prices.columns if pd.notna(m_buy[c]) and p_buy[c] > m_buy[c] and p_buy[c] > 0]
        if qual_coins:
            pot = balance / len(qual_coins)
            new_bal = 0.0
            for c in qual_coins:
                ent = p_buy[c] * (1.0 + settings.FEE_RATE)
                ex = p_sell[c] * (1.0 - settings.FEE_RATE)
                new_bal += pot * (ex / ent)
            balance = new_bal
        curve.append((s_date, balance))

    s_curve = pd.Series(dict(curve))
    max_dd = ((s_curve / s_curve.cummax()) - 1.0).min()
    return {"final": balance, "max_dd": max_dd}


def compute_cagr_pct(final_val: float, start_val: float, curve: pd.Series) -> float:
    """Computes annualized return (%) across the backtest date span."""
    if start_val <= 0 or final_val <= 0 or curve.empty:
        return 0.0
    days = (curve.index[-1] - curve.index[0]).days
    years = days / 365.25 if days > 0 else 1.0
    return ((final_val / start_val) ** (1.0 / years) - 1.0) * 100.0


def save_backtest_summary(
    res19: dict,
    hold19: dict,
    start_date: str = "2021-09-23",
    end_date: str = "2026-09-20",
) -> None:
    """Writes weekend-bot/backtest_summary.json for weekend_bot.py signal emails."""
    start_cap = float(settings.START_CAPITAL)
    final_eq = float(res19["final"])
    hold_final = float(hold19["final"])

    total_ret_pct = ((final_eq - start_cap) / start_cap) * 100.0 if start_cap else 0.0
    hold_ret_pct = ((hold_final - start_cap) / start_cap) * 100.0 if start_cap else 0.0
    cagr_pct = compute_cagr_pct(final_eq, start_cap, res19["curve"])
    max_dd_pct = float(res19["max_dd"]) * 100.0

    payload = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "period": f"{start_date} to {end_date}",
        "universe": f"{len(settings.COINS_19)} coins",
        "rule": (
            f"Buy day {settings.BUY_DAY} / Sell day {settings.SELL_DAY}, "
            f"{settings.MA_WINDOW}D MA, {settings.FEE_RATE * 100:.2f}% fee/side"
        ),
        "start_capital": round(start_cap, 2),
        "final_equity": round(final_eq, 2),
        "total_return_pct": round(total_ret_pct, 2),
        "hold_return_pct": round(hold_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "win_rate_pct": round(float(res19.get("win_rate_pct", 0.0)), 1),
        "total_trades": int(res19.get("total_trades", 0)),
    }

    SUMMARY_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote backtest summary JSON to {SUMMARY_JSON_PATH}")


if __name__ == "__main__":
    print("Fetching/loading cached prices...")
    p19 = fetch_closes(settings.COINS_19, start="2021-08-01")
    p27 = fetch_closes(settings.COINS_27, start="2020-06-01")
    p97 = fetch_closes(settings.COINS_TOP100_2021, start="2020-06-01")

    # 1. Last 4 Thursdays
    ma19 = p19.rolling(settings.MA_WINDOW).mean()
    thursdays = p19.index[p19.index.dayofweek == 3][-4:]
    print("\n1) LAST 4 THURSDAYS (19 COINS):")
    for dt in thursdays:
        q = [c for c in p19.columns if p19.loc[dt, c] > ma19.loc[dt, c]]
        print(f"   {dt.strftime('%Y-%m-%d')}: {q if q else 'None (100% cash)'}")

    # 2. Main 5-year backtest vs Hold
    res19 = run_pot_strategy(p19)
    hold19 = run_buy_and_hold(p19)
    print("\n2) MAIN BACKTEST (19 COINS, 2021-09-23 to 2026-09-20):")
    print(f"   Weekend Rule: ${res19['final']:,.2f} | Worst Drop: {res19['max_dd']*100:.1f}% | Losing Weekends: {res19['losing_weekends']}/{res19['total_weekends']}")
    print(f"   Yearly: " + ", ".join(f"{k}: {v*100:+.1f}%" for k, v in res19["yearly"].items()))
    print(f"   Buy & Hold:   ${hold19['final']:,.2f} | Worst Drop: {hold19['max_dd']*100:.1f}%")

    save_backtest_summary(res19, hold19)

    # 3. Thursday vs Any-day on 27 unseen coins
    res27 = run_pot_strategy(p27)
    any27 = run_anyday_3slot(p27)
    profitable_27 = sum(
        run_pot_strategy(p27[[c]])["final"] > settings.START_CAPITAL for c in p27.columns
    )
    print("\n3) WHY THURSDAY (27 UNSEEN COINS):")
    print(f"   Thursday Rule: ${res27['final']:,.2f} (Profitable on {profitable_27}/{len(p27.columns)} coins)")
    print(f"   Any-Day Entry: ${any27:,.2f}")

    # 4. Top 100 from 2021 (survivorship bias check)
    res97 = run_pot_strategy(p97)
    hold97 = run_buy_and_hold(p97)
    prof_97 = 0
    beat_97 = 0
    for c in p97.columns:
        r_c = run_pot_strategy(p97[[c]])["final"]
        h_c = run_buy_and_hold(p97[[c]])["final"]
        if r_c > settings.START_CAPITAL:
            prof_97 += 1
        if r_c > h_c:
            beat_97 += 1
    print("\n4) TOP 100 COINS FROM 2021 (DEAD COINS INCLUDED):")
    print(f"   Weekend Rule: ${res97['final']:,.2f} | Worst Drop: {res97['max_dd']*100:.1f}%")
    print(f"   Buy & Hold:   ${hold97['final']:,.2f} | Worst Drop: {hold97['max_dd']*100:.1f}%")
    print(f"   Profitable Coins: {prof_97}/{len(p97.columns)} | Beat Holding: {beat_97}/{len(p97.columns)}")

    # 5. Whole-balance version
    wb19 = run_whole_balance(p19)
    print("\n5) WHOLE-BALANCE SIZING (NO 19-POT CASH BUFFER):")
    print(f"   Whole Balance: ${wb19['final']:,.2f} | Worst Drop: {wb19['max_dd']*100:.1f}%")

    # 6. Save Chart
    plt.figure(figsize=(10, 5))
    plt.plot(res19["curve"].index, res19["curve"].values, label=f"Weekend Rule (${res19['final']:,.0f})", linewidth=2)
    plt.plot(hold19["curve"].index, hold19["curve"].values, label=f"Buy & Hold (${hold19['final']:,.0f})", alpha=0.8)
    plt.title("Weekend 20-Day MA Rule vs. Buy & Hold (19 Coins, $1,000 Start)")
    plt.ylabel("Portfolio Value (USD)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(settings.CHART_FILE, dpi=150)
    print(f"\nSaved chart to: {settings.CHART_FILE}")