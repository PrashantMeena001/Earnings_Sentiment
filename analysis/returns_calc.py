"""
Post-call return computation: simple returns and benchmark-adjusted returns
at t+1, t+3, t+5 trading days.

Author: Prashant

Benchmark-adjusting matters here: a stock moving +2% the day after a call
means little if the whole market moved +2% that day. Subtracting the
benchmark's return isolates the reaction attributable to the call itself,
which is what should actually correlate with call sentiment.
"""

HORIZONS = (1, 3, 5)


def simple_return(price_start: float, price_end: float) -> float:
    return (price_end - price_start) / price_start


def benchmark_adjusted_return(stock_start: float, stock_end: float,
                               bench_start: float, bench_end: float) -> float:
    return simple_return(stock_start, stock_end) - simple_return(bench_start, bench_end)


def compute_returns_for_record(price_record: dict) -> dict:
    """
    price_record schema (see fetch_prices.py / generate_demo_data.py):
    {
        "stock_closes": {"call_date": p0, "t1": p1, "t3": p3, "t5": p5},
        "benchmark_closes": {"call_date": b0, "t1": b1, "t3": b3, "t5": b5},
    }
    """
    stock = price_record["stock_closes"]
    bench = price_record["benchmark_closes"]

    result = {"ticker": price_record["ticker"], "call_date": price_record["call_date"]}
    for h in HORIZONS:
        key = f"t{h}"
        if key not in stock or key not in bench:
            continue
        result[f"return_t{h}"] = simple_return(stock["call_date"], stock[key])
        result[f"benchmark_adj_return_t{h}"] = benchmark_adjusted_return(
            stock["call_date"], stock[key], bench["call_date"], bench[key]
        )
    return result
