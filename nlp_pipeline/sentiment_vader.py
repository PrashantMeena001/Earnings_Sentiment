"""
VADER baseline sentiment scoring, used as a general-purpose comparison point
against FinBERT to quantify how much domain-specific training matters for
financial text (see README's FinBERT-vs-VADER divergence figure).

Author: Prashant
"""

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()

POS_THRESHOLD = 0.05
NEG_THRESHOLD = -0.05


def score_sentences(sentences: list[str]) -> list[dict]:
    results = []
    for sentence in sentences:
        scores = _analyzer.polarity_scores(sentence)
        compound = scores["compound"]
        if compound >= POS_THRESHOLD:
            label = "positive"
        elif compound <= NEG_THRESHOLD:
            label = "negative"
        else:
            label = "neutral"
        results.append({"sentence": sentence, "label": label, "compound": compound})
    return results


def net_sentiment(sentences: list[str]) -> float:
    scored = score_sentences(sentences)
    if not scored:
        return 0.0
    pos = sum(1 for s in scored if s["label"] == "positive")
    neg = sum(1 for s in scored if s["label"] == "negative")
    return (pos - neg) / len(scored)


def score_record(prepared_sentences: list[str], qa_sentences: list[str]) -> dict:
    return {
        "prepared_net_sentiment_vader": net_sentiment(prepared_sentences),
        "qa_net_sentiment_vader": net_sentiment(qa_sentences),
    }


def divergence_report(finbert_scores: list[float], vader_scores: list[float]) -> dict:
    """
    Quantifies how much FinBERT and VADER diverge on the same financial text:
    Pearson correlation between the two score series, and the fraction of
    calls where the sign of net sentiment flips between models.
    """
    import numpy as np

    finbert_arr = np.array(finbert_scores)
    vader_arr = np.array(vader_scores)

    if len(finbert_arr) < 2 or finbert_arr.std() == 0 or vader_arr.std() == 0:
        correlation = float("nan")
    else:
        correlation = float(np.corrcoef(finbert_arr, vader_arr)[0, 1])

    sign_flips = int(np.sum(np.sign(finbert_arr) != np.sign(vader_arr)))
    flip_pct = sign_flips / len(finbert_arr) if len(finbert_arr) else float("nan")

    return {
        "correlation": correlation,
        "sign_flip_count": sign_flips,
        "sign_flip_pct": flip_pct,
        "n": len(finbert_arr),
    }
