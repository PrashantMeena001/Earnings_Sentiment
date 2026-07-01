"""
End-to-end pipeline orchestrator: loads raw transcripts + prices, runs
preprocessing, sentiment (FinBERT + VADER), hedging, returns, sentiment
surprise, and regression — then writes a consolidated CSV + summary JSON
that dashboard/app.py reads.

Author: Prashant

Usage:
    python run_pipeline.py                  # uses whatever is in data/raw/
    python data/generate_demo_data.py        # (optional) populate data/raw/ with synthetic demo data first

Set SKIP_FINBERT=1 in the environment to use a fast lexicon-based stand-in
for FinBERT instead of downloading the real model from HuggingFace — useful
for quick local smoke-testing on a machine without a HuggingFace connection.
Do NOT use SKIP_FINBERT for any numbers that go in the README or a resume;
those must come from the real ProsusAI/finbert model.
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from data.fetch_transcripts import load_all_transcripts
from data.fetch_prices import load_all_price_windows
from nlp_pipeline import preprocess, sentiment_vader, uncertainty_score
from analysis import returns_calc, sentiment_surprise, regression

SKIP_FINBERT = os.environ.get("SKIP_FINBERT") == "1"

if SKIP_FINBERT:
    from nlp_pipeline import _finbert_stub as sentiment_finbert
else:
    from nlp_pipeline import sentiment_finbert

OUTPUT_DIR = Path(__file__).parent / "data" / "processed"


def build_dataset() -> pd.DataFrame:
    transcripts = load_all_transcripts()
    prices = {(p["ticker"], p["call_date"]): p for p in load_all_price_windows()}

    rows = []
    for record in transcripts:
        pre = preprocess.preprocess_record(record)
        prepared_sentences, qa_sentences = pre["prepared_sentences"], pre["qa_sentences"]

        fb = sentiment_finbert.score_record(prepared_sentences, qa_sentences)
        vd = sentiment_vader.score_record(prepared_sentences, qa_sentences)
        hedge = uncertainty_score.score_record(
            record.get("prepared_remarks_text", ""), record.get("qa_text", "")
        )

        row = {
            "company": record["company"],
            "quarter": record["quarter"],
            "call_date": record["call_date"],
            "prepared_sentiment": fb["prepared_net_sentiment"],
            "qa_sentiment": fb["qa_net_sentiment"],
            "prepared_sentiment_vader": vd["prepared_net_sentiment_vader"],
            "qa_sentiment_vader": vd["qa_net_sentiment_vader"],
            "prepared_hedging_density": hedge["prepared_hedging_density"],
            "qa_hedging_density": hedge["qa_hedging_density"],
        }

        key = (record["company"], record["call_date"])
        if key in prices:
            ret = returns_calc.compute_returns_for_record(prices[key])
            row.update({k: v for k, v in ret.items() if k not in ("ticker", "call_date")})

        rows.append(row)

    df = pd.DataFrame(rows)
    df["prepared_sentiment_surprise"] = sentiment_surprise.compute_sentiment_surprise(
        df, "prepared_sentiment"
    )
    df["qa_sentiment_surprise"] = sentiment_surprise.compute_sentiment_surprise(
        df, "qa_sentiment"
    )
    return df


def main():
    df = build_dataset()
    if df.empty:
        print("No transcripts found in data/raw/transcripts/. "
              "Run data/generate_demo_data.py for a synthetic demo, or "
              "data/fetch_transcripts.py with a real Kaggle CSV.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / "sentiment_returns_dataset.csv", index=False)
    print(f"Wrote {len(df)} rows to {OUTPUT_DIR / 'sentiment_returns_dataset.csv'}")

    divergence = sentiment_vader.divergence_report(
        df["prepared_sentiment"].tolist(), df["prepared_sentiment_vader"].tolist()
    )

    reg_results = regression.run_all_specifications(df)
    best_specs = regression.summarize_best_specification(reg_results)

    summary = {
        "n_calls": len(df),
        "n_companies": df["company"].nunique(),
        "finbert_vs_vader_divergence": divergence,
        "best_regression_by_horizon": best_specs,
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
