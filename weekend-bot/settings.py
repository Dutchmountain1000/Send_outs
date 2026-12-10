from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOG_FILE = BASE_DIR / "bot_log.csv"
CHART_FILE = BASE_DIR / "weekend_test.png"

# Core strategy parameters
BUY_DAY = 3          # Thursday (Monday=0 ... Sunday=6)
SELL_DAY = 6         # Sunday
MA_WINDOW = 20       # 20-day simple moving average (including signal day)
FEE_RATE = 0.0012    # 0.12% per side (buy and sell)
START_CAPITAL = 1000.0
LIVE_TRADING = False # Practice mode only until explicitly changed

# Main 19-coin universe
COINS_19 = [
    "AAVE", "BAT", "BCH", "BNB", "BTC", "CHZ", "CRV", "DOGE", "ENJ", "ETC",
    "ETH", "LINK", "LTC", "MANA", "QTUM", "SNX", "SUSHI", "TRX", "XRP",
]

# 27 out-of-sample coins
COINS_27 = [
    "AAVE", "MKR", "SNX", "CRV", "SUSHI", "YFI", "BAT", "ZIL", "ENJ", "CHZ",
    "THETA", "KSM", "EGLD", "RUNE", "ONE", "QTUM", "ICX", "ONT", "DCR", "DGB",
    "RVN", "SC", "MANA", "SAND", "WAVES", "LSK", "KAVA",
]

# Top 100 coins from Sept 2021 (97 available on Yahoo Finance)
COINS_TOP100_2021 = [
    "BTC", "ETH", "ADA", "BNB", "XRP", "SOL", "DOT", "DOGE", "LUNA", "UNI",
    "AVAX", "LINK", "ALGO", "LTC", "BCH", "ATOM", "FIL", "ICP", "XLM", "VET",
    "TRX", "ETC", "FTT", "THETA", "XTZ", "EGLD", "XMR", "AXS", "CAKE", "EOS",
    "AAVE", "KLAY", "GRT", "SHIB", "CRO", "NEAR", "HBAR", "BSV", "NEO", "KSM",
    "QNT", "MKR", "WAVES", "AMP", "CEL", "HNT", "COMP", "ONE", "RUNE", "BTT",
    "DASH", "CHZ", "HOT", "DCR", "TFUEL", "XEM", "ZEC", "ENJ", "STX", "MANA",
    "SUSHI", "SNX", "YFI", "TEL", "CELO", "QTUM", "NEXO", "HT", "OKB", "ZIL",
    "KCS", "BAT", "LRC", "BTG", "ICX", "SC", "ONT", "RVN", "ZEN", "CRV",
    "OMG", "AR", "SRM", "NANO", "DGB", "UMA", "ANKR", "IOST", "BNT", "1INCH",
    "WRX", "XDC", "KDA", "LEO", "FLOW", "AUDIO", "SAND",
]

YAHOO_TICKER_MAP = {
    "LUNA": "LUNC-USD",
    "UNI": "UNI7083-USD",
    "GRT": "GRT6719-USD",
    "COMP": "COMP5692-USD",
    "STX": "STX4847-USD",
    "NANO": "XNO-USD",
}

def to_yahoo_symbol(coin: str) -> str:
    return YAHOO_TICKER_MAP.get(coin, f"{coin}-USD")