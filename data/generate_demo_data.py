"""
Synthetic demo data generator.

Author: Prashant

NOT part of the original data-collection spec. This exists because Kaggle and
Yahoo Finance require live network access that isn't available in every dev
environment (e.g. sandboxed build/test environments). It generates transcripts
and price windows with the exact same schema as fetch_transcripts.py /
fetch_prices.py so the rest of the pipeline (preprocessing, sentiment, regression,
dashboard) can be built, tested and demoed end-to-end offline.

IMPORTANT: numbers produced from this synthetic data are NOT real findings.
Before using any result in a resume bullet or README, rerun the pipeline with
data/fetch_transcripts.py (real Kaggle CSV) and data/fetch_prices.py (real
yfinance calls) on a machine with normal internet access, then regenerate
regression outputs.

The generator deliberately injects a real (but modest, noisy) relationship
between sentiment and returns so the regression/demo isn't testing against
pure noise — this mirrors the kind of weak-but-real signal expected in real
earnings-call data.
"""

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

random.seed(42)

TRANSCRIPT_DIR = Path(__file__).parent / "raw" / "transcripts"
PRICE_DIR = Path(__file__).parent / "raw" / "prices"

COMPANIES = {
    # sector, ticker
    "TechCorp": "tech",
    "CloudWorks": "tech",
    "SiliconEdge": "tech",
    "DataForge": "tech",
    "NationalBank": "banking",
    "MeridianFinancial": "banking",
    "CapitalTrust": "banking",
    "UnionLending": "banking",
}

POSITIVE_PHRASES = [
    "We delivered record revenue this quarter, well above our guidance.",
    "Margins expanded meaningfully driven by strong operating leverage.",
    "Customer demand remains robust and we are raising full-year guidance.",
    "We are very pleased with the execution across every business line.",
    "This was an outstanding quarter with broad-based strength.",
]
NEGATIVE_PHRASES = [
    "We faced significant headwinds that pressured margins this quarter.",
    "Demand was softer than expected and we are lowering guidance.",
    "The macro environment remains challenging and uncertain.",
    "We experienced unexpected cost pressures that weighed on profitability.",
    "This was a difficult quarter given volatile market conditions.",
]
NEUTRAL_PHRASES = [
    "Revenue came in roughly in line with our internal expectations.",
    "We continue to execute against our multi-year strategic plan.",
    "Operating expenses were consistent with the prior quarter.",
    "We are maintaining our full-year guidance range at this time.",
]
HEDGE_PHRASES = [
    "It remains to be seen how demand evolves over the next few quarters.",
    "We are cautiously monitoring the uncertain macro backdrop.",
    "This could be challenging depending on how conditions develop.",
    "Visibility remains limited given ongoing volatility.",
]


def _build_section(sentiment_level: float, n_sentences: int = 10) -> str:
    """sentiment_level in [-1, 1] biases sentence sampling toward pos/neg/hedge."""
    sentences = []
    for _ in range(n_sentences):
        r = random.random()
        if r < 0.15:
            sentences.append(random.choice(HEDGE_PHRASES))
        elif sentiment_level > 0 and r < 0.15 + 0.55 * abs(sentiment_level):
            sentences.append(random.choice(POSITIVE_PHRASES))
        elif sentiment_level < 0 and r < 0.15 + 0.55 * abs(sentiment_level):
            sentences.append(random.choice(NEGATIVE_PHRASES))
        else:
            sentences.append(random.choice(NEUTRAL_PHRASES))
    return " ".join(sentences)


def generate_transcripts_and_prices(n_quarters: int = 10):
    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    PRICE_DIR.mkdir(parents=True, exist_ok=True)

    start_date = datetime(2022, 1, 20)
    true_sentiments = {}  # (company, quarter_idx) -> underlying sentiment used to drive both text and price

    for company in COMPANIES:
        # each company drifts slowly so trailing-baseline / surprise has real structure
        base = random.uniform(-0.3, 0.3)
        for q in range(n_quarters):
            call_date = start_date + timedelta(days=90 * q + random.randint(-4, 4))
            drift = random.uniform(-0.5, 0.5)
            sentiment_level = max(-1, min(1, base + drift * 0.4))
            true_sentiments[(company, q)] = sentiment_level

            prepared = _build_section(sentiment_level, n_sentences=14)
            qa = _build_section(sentiment_level * 0.7 + random.uniform(-0.2, 0.2), n_sentences=10)

            record = {
                "company": company,
                "sector": COMPANIES[company],
                "quarter": f"Q{(q % 4) + 1}FY{22 + q // 4}",
                "call_date": call_date.strftime("%Y-%m-%d"),
                "prepared_remarks_text": prepared,
                "qa_text": qa,
                "speaker_segments": [
                    {"speaker": "CEO", "role": "management", "text": prepared[:200]},
                    {"speaker": "Analyst", "role": "analyst", "text": "Can you walk us through the guidance?"},
                    {"speaker": "CFO", "role": "management", "text": qa[:200]},
                ],
            }
            fname = f"{company}_{record['quarter']}.json"
            with open(TRANSCRIPT_DIR / fname, "w") as f:
                json.dump(record, f, indent=2)

            # price reaction: mostly driven by sentiment_level + noise, deliberately
            # made noisy/weak (realistic) rather than a clean deterministic mapping
            base_price = 100 + hash(company) % 50
            prices = {"call_date": base_price}
            cum_return = 0.0
            for t in (1, 3, 5):
                cum_return += sentiment_level * random.uniform(0.15, 0.45) + random.gauss(0, 0.8)
                prices[f"t{t}"] = round(base_price * (1 + cum_return / 100), 2)
            bench_prices = {"call_date": 4500}
            bcum = 0.0
            for t in (1, 3, 5):
                bcum += random.gauss(0, 0.5)
                bench_prices[f"t{t}"] = round(4500 * (1 + bcum / 100), 2)

            price_record = {
                "ticker": company,
                "benchmark": "DEMO_INDEX",
                "call_date": record["call_date"],
                "stock_closes": prices,
                "benchmark_closes": bench_prices,
            }
            pfname = f"{company}_{record['call_date']}.json"
            with open(PRICE_DIR / pfname, "w") as f:
                json.dump(price_record, f, indent=2)

    print(f"Generated {len(COMPANIES) * n_quarters} synthetic transcript+price records "
          f"in {TRANSCRIPT_DIR} and {PRICE_DIR}")


if __name__ == "__main__":
    generate_transcripts_and_prices()
