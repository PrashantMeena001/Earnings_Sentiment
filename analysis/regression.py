"""
OLS regressions of benchmark-adjusted returns on sentiment (and hedging /
sentiment-surprise variants), run separately for t+1, t+3, t+5 horizons.

Author: Prashant

Five specifications per horizon, matching the project spec:
  a) prepared_remarks_sentiment alone
  b) qa_sentiment alone
  c) both together (tests relative explanatory power when controlling for the other)
  d) both + hedging_density
  e) sentiment_surprise in place of raw sentiment level

Caveats (also stated in README): small sample size limits statistical power,
no causal claim is being made, and results are correlational — they could
reflect confounding factors like the substance of guidance rather than tone
alone.
"""

import statsmodels.api as sm

SPECIFICATIONS = {
    "a_prepared_only": ["prepared_sentiment"],
    "b_qa_only": ["qa_sentiment"],
    "c_both": ["prepared_sentiment", "qa_sentiment"],
    "d_both_plus_hedging": ["prepared_sentiment", "qa_sentiment", "qa_hedging_density"],
    "e_surprise": ["prepared_sentiment_surprise", "qa_sentiment_surprise"],
}


def run_regression(df, y_col: str, x_cols: list[str]):
    """Runs a single OLS spec, dropping rows with NaNs in the relevant columns."""
    cols = [y_col] + x_cols
    sub = df[cols].dropna()
    if len(sub) < len(x_cols) + 2:
        return None  # not enough observations to fit meaningfully

    X = sm.add_constant(sub[x_cols])
    y = sub[y_col]
    model = sm.OLS(y, X).fit()
    return model


def run_all_specifications(df, horizons=(1, 3, 5)) -> dict:
    """
    Returns {horizon: {spec_name: fitted_model_or_None}}.
    df is expected to have columns: benchmark_adj_return_t{h} for each horizon,
    plus the regressor columns referenced in SPECIFICATIONS.
    """
    results = {}
    for h in horizons:
        y_col = f"benchmark_adj_return_t{h}"
        results[h] = {}
        for spec_name, x_cols in SPECIFICATIONS.items():
            results[h][spec_name] = run_regression(df, y_col, x_cols)
    return results


def summarize_best_specification(results: dict) -> dict:
    """
    For each horizon, picks the specification with the highest adjusted R²
    among fits that converged, and reports whether its coefficients are
    statistically significant (p < 0.05).
    """
    summary = {}
    for h, specs in results.items():
        best_name, best_model = None, None
        for name, model in specs.items():
            if model is None:
                continue
            if best_model is None or model.rsquared_adj > best_model.rsquared_adj:
                best_name, best_model = name, model
        if best_model is None:
            summary[h] = None
            continue
        summary[h] = {
            "specification": best_name,
            "r_squared": best_model.rsquared,
            "r_squared_adj": best_model.rsquared_adj,
            "n_obs": int(best_model.nobs),
            "p_values": best_model.pvalues.to_dict(),
            "coefficients": best_model.params.to_dict(),
            "significant_at_5pct": {
                var: p < 0.05 for var, p in best_model.pvalues.items()
            },
        }
    return summary
