"""
Price data collection around earnings call dates.

Author: Prashant

Pulls close prices on call_date and t+1/t+3/t+5 trading days via yfinance,
plus a benchmark index over the same window so returns can be benchmark-adjusted
(raw price moves on a given day are dominated by market-wide moves, so comparing
sentiment against a raw return would be a weak/misleading regression target).
"""

import json
from pathlib import Path

import pandas as pd
import yfinance as yf

RAW_DIR = Path(__file__).parent / "raw" / "prices"
HORIZONS = (1, 3, 5)


def fetch_price_window(ticker: str, call_date: str, benchmark: str = "^GSPC") -> dict:
    """
    Fetch close prices for `ticker` and `benchmark` spanning call_date through
    t+5 trading days. Returns a dict of dated closes for both series so
    returns_calc.py can compute simple and benchmark-adjusted returns.
    """
    start = pd.Timestamp(call_date) - pd.Timedelta(days=3)
    end = pd.Timestamp(call_date) + pd.Timedelta(days=14)  # buffer for t+5 trading days incl. weekends/holidays

    stock = yf.download(ticker, start=start, end=end, progress=False)
    bench = yf.download(benchmark, start=start, end=end, progress=False)

    if stock.empty or bench.empty:
        raise ValueError(f"No price data returned for {ticker} around {call_date}")

    return {
        "ticker": ticker,
        "benchmark": benchmark,
        "call_date": call_date,
        "stock_closes": stock["Close"].to_dict(),
        "benchmark_closes": bench["Close"].to_dict(),
    }


def save_price_window(data: dict) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    fname = f"{data['ticker']}_{data['call_date']}.json".replace(" ", "_")
    path = RAW_DIR / fname
    with open(path, "w") as f:
        json.dump({k: (v if not isinstance(v, dict) else {str(kk): vv for kk, vv in v.items()})
                    for k, v in data.items()}, f, indent=2, default=str)
    return path


def load_all_price_windows() -> list[dict]:
    if not RAW_DIR.exists():
        return []
    out = []
    for f in sorted(RAW_DIR.glob("*.json")):
        with open(f) as fh:
            out.append(json.load(fh))
    return out


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print(
            "Usage: python fetch_prices.py <TICKER> <CALL_DATE YYYY-MM-DD> [BENCHMARK]\n"
            "Requires network access to Yahoo Finance — run this on your own "
            "machine, not in a sandboxed environment without internet access."
        )
        sys.exit(0)

    ticker, call_date = sys.argv[1], sys.argv[2]
    benchmark = sys.argv[3] if len(sys.argv) > 3 else "^GSPC"
    data = fetch_price_window(ticker, call_date, benchmark)
    path = save_price_window(data)
    print(f"Saved price window to {path}")
