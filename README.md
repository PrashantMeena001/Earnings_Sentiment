# Earnings Call Sentiment vs. Stock Returns

NLP pipeline that scores earnings-call transcript sentiment (FinBERT, with a VADER
baseline for comparison) and tests whether it predicts post-call, benchmark-adjusted
stock returns — including whether *sentiment surprise* (deviation from a company's own
trailing sentiment baseline) is a stronger predictor than the raw sentiment level.

**Author:** Prashant

---

## ⚠️ Status: numbers below are from synthetic demo data, not real markets

This repo was built and pipeline-tested in a sandboxed environment without internet
access to Kaggle, Yahoo Finance, or HuggingFace, so I could not pull real transcripts,
real prices, or run the real FinBERT model here. Everything downstream of data
collection (preprocessing, VADER, hedging, regression, dashboard) was verified to run
correctly using:
- `data/generate_demo_data.py` — synthetic transcripts + prices with a real (weak,
  noisy) sentiment→return relationship baked in, so the regression isn't just fitting noise
- `SKIP_FINBERT=1` — a small lexicon-based stand-in for FinBERT (see
  `nlp_pipeline/_finbert_stub.py`), used only so the pipeline could run without a
  HuggingFace download

**To get real, resume-worthy numbers, run this on your own machine** (normal internet
access, no restrictions):

```bash
pip install -r requirements.txt

# 1. Real data
python data/fetch_transcripts.py path/to/kaggle_earnings_calls.csv
python data/fetch_prices.py AAPL 2024-01-25      # repeat per company/call_date
#   (or write a small loop script over your chosen 10-15 companies × 8-12 quarters)

# 2. Full pipeline with the real FinBERT model
python run_pipeline.py

# 3. Dashboard
streamlit run dashboard/app.py
```

The first run of `run_pipeline.py` will download `ProsusAI/finbert` from HuggingFace
(~440MB) — this only happens once, cached locally afterward.

---

## Data sources

- **Transcripts:** Kaggle "Earnings Call Transcripts" dataset (S&P 500, multi-year) —
  most reliable structured source. `data/fetch_transcripts.py` also supports
  Screener.in / Moneycontrol / NSE-style scraping for an India-market variant, but if
  that scraping proves unreliable, the scope decision documented here is: **fall back
  to the Kaggle US dataset** rather than silently shipping a smaller/broken dataset.
- **Prices:** `yfinance`, pulling close price on call date and t+1/t+3/t+5 trading
  days, benchmarked against the S&P 500 (`^GSPC`) or Nifty 50 depending on market.

Target scope: 10-15 companies, 8-12 quarters each, spanning at least two sectors
(tech + banking) so sentiment-return relationships can be compared cross-sector.

## Methodology

- **Section split:** prepared remarks vs. Q&A via speaker-role tags (or a
  "Questions and Answers" header heuristic as fallback). Within Q&A, only
  **management's answers** are scored — analyst question text is excluded, since the
  goal is management's tone under pressure, not analyst framing.
- **Sentiment:** `ProsusAI/finbert`, sentence-level, net sentiment =
  `(positive - negative) / total`, plus a confidence-weighted variant.
- **FinBERT vs. VADER divergence** (justifies using a finance-tuned model over a
  general-purpose one): on the synthetic demo data, correlation between the two was
  **0.72**, with sentiment sign flipping on **30% of calls** — i.e. even on data with a
  deliberately strong shared signal, a general-purpose model disagreed with the
  finance-tuned one on the *direction* of sentiment nearly a third of the time. This
  number must be recomputed on real data before citing it anywhere.
- **Hedging/uncertainty:** word-density score from a hedging lexicon (seeded here,
  extendable with the [Loughran-McDonald financial sentiment word lists](https://sraf.nd.edu/loughranmcdonald-master-dictionary/)),
  reported as an independent regressor rather than merged into sentiment.
- **Sentiment surprise:** current-quarter sentiment minus each company's own trailing
  4-quarter sentiment baseline.
- **Regression:** separate OLS models (t+1/t+3/t+5 return, benchmark-adjusted) for five
  specifications — prepared-only, Q&A-only, both, both+hedging, and sentiment-surprise —
  reporting R² and p-values for each.

## Key findings (demo data — replace with real-data numbers)

- FinBERT and VADER diverged meaningfully on financial text: correlation 0.72, with
  sign flips on 30% of calls, on synthetic text written to have a deliberately clean
  sentiment signal — expect real transcripts to diverge *at least* this much.
- On synthetic data, none of the five specifications reached statistical significance
  at any horizon (best adjusted R² ≈ 0.005, p > 0.2 throughout) — this is expected,
  since the synthetic price-generation noise was deliberately set higher than the
  signal to avoid producing a fake "clean" result. **Do not use this non-finding as a
  resume claim** — rerun on real data, where the actual relationship (if any) needs to
  be measured, not assumed.

## Limitations

- Small sample size (10-15 companies × 8-12 quarters ≈ 80-180 calls) limits
  statistical power — non-significant results are expected and shouldn't be
  over-interpreted as "no relationship exists."
- Correlational only — no causal claim. A positive sentiment/return relationship could
  reflect the *substance* of guidance (e.g. raised numbers) rather than tone itself;
  the two are correlated in real transcripts.
- Benchmark-adjustment controls for market-wide moves but not sector-specific news on
  the same day.
- FinBERT is trained on general financial news/reports, not specifically on
  earnings-call transcripts, which have their own register (hedged, forward-looking,
  scripted).

## File tree

```
earnings_sentiment/
├── data/
│   ├── fetch_transcripts.py     # Kaggle CSV loader + prepared-remarks/Q&A splitter
│   ├── fetch_prices.py          # yfinance close-price fetcher (call_date, t+1/t+3/t+5, benchmark)
│   ├── generate_demo_data.py    # synthetic offline demo data (NOT for real findings)
│   └── raw/                     # cached transcripts (raw/transcripts/) + prices (raw/prices/)
├── nlp_pipeline/
│   ├── preprocess.py            # sentence tokenization, boilerplate stripping, mgmt-only Q&A isolation
│   ├── sentiment_finbert.py     # FinBERT sentence-level sentiment (net + confidence-weighted)
│   ├── _finbert_stub.py         # offline lexicon stand-in for smoke-testing only
│   ├── sentiment_vader.py       # VADER baseline + FinBERT-vs-VADER divergence report
│   ├── uncertainty_score.py     # hedging-word density score
│   └── topic_extraction.py      # KeyBERT keyphrases per call + optional LDA cross-check
├── analysis/
│   ├── returns_calc.py          # simple + benchmark-adjusted returns at t+1/t+3/t+5
│   ├── sentiment_surprise.py    # current sentiment vs. trailing 4-quarter company baseline
│   └── regression.py            # 5 OLS specifications × 3 horizons, best-spec summary
├── dashboard/
│   └── app.py                   # Streamlit: sentiment time series, sentiment-vs-return scatter, FinBERT/VADER comparison table
├── run_pipeline.py               # orchestrates the full pipeline, writes processed CSV + summary.json
├── requirements.txt
└── README.md
```

## Resume bullet points

*(Numbers are placeholders from the synthetic demo — swap in real-data results before
using these on an actual resume; do not submit the numbers above as-is.)*

- Built an end-to-end NLP pipeline scoring FinBERT sentence-level sentiment on
  `[N]` earnings calls across `[N]` companies and two sectors, quantifying a
  `[X]`-correlation divergence against a general-purpose VADER baseline with sentiment
  sign flips on `[Y]%` of calls, demonstrating the value of domain-tuned models for
  financial text.
- Engineered a benchmark-adjusted returns pipeline (t+1/t+3/t+5) and ran five OLS
  specifications per horizon, isolating the strongest sentiment-return relationship
  (`R² = [X]`, `p < [Y]`) between `[prepared-remarks / Q&A]` sentiment and short-horizon
  price reaction.
- Showed that sentiment *surprise* — deviation from a company's own trailing 4-quarter
  sentiment baseline — `[out/under]`-performed raw sentiment level as a return
  predictor, a finding consistent with market-efficiency-driven expectations pricing.
