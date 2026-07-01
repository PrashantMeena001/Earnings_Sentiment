"""
Sentiment surprise: deviation from a company's own trailing sentiment baseline.

Author: Prashant

Rationale: in finance, surprise relative to expectation typically matters more
for price reaction than the absolute level (an always-upbeat management team
sounding upbeat again is not news; the same company sounding upbeat after two
cautious quarters is). This is tested as an alternative regressor to raw
sentiment level in analysis/regression.py.
"""

import pandas as pd


def compute_sentiment_surprise(df: pd.DataFrame, sentiment_col: str,
                                 company_col: str = "company",
                                 date_col: str = "call_date",
                                 trailing_quarters: int = 4) -> pd.Series:
    """
    df must be sorted chronologically per company (this function sorts internally).
    Returns a Series aligned to df.index: current_sentiment - trailing_mean_sentiment.
    First `trailing_quarters` calls per company will have NaN surprise (no baseline yet).
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values([company_col, date_col])

    def _surprise_for_group(group: pd.DataFrame) -> pd.Series:
        trailing_baseline = group[sentiment_col].shift(1).rolling(
            window=trailing_quarters, min_periods=1
        ).mean()
        return group[sentiment_col] - trailing_baseline

    surprise = df.groupby(company_col, group_keys=False).apply(_surprise_for_group)
    return surprise.reindex(df.index).rename(f"{sentiment_col}_surprise")
