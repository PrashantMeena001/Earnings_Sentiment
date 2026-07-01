"""
Lexicon-based stand-in for sentiment_finbert.py, used ONLY for offline
smoke-testing (SKIP_FINBERT=1) when there's no network access to download
ProsusAI/finbert from HuggingFace.

Author: Prashant

This is NOT a substitute for the real model in any reported result — it
exists purely so the rest of the pipeline (regression, dashboard) can be
exercised end-to-end without a model download. Real runs must use
sentiment_finbert.py.
"""

POS_WORDS = {"record", "strong", "robust", "outstanding", "pleased", "raising",
             "expanded", "growth", "beat", "exceeded", "delivered"}
NEG_WORDS = {"headwinds", "pressured", "softer", "lowering", "challenging",
             "uncertain", "difficult", "volatile", "weighed", "unexpected"}


def _label_sentence(sentence: str) -> str:
    words = set(sentence.lower().replace(",", "").replace(".", "").split())
    pos_hits = len(words & POS_WORDS)
    neg_hits = len(words & NEG_WORDS)
    if pos_hits > neg_hits:
        return "positive"
    if neg_hits > pos_hits:
        return "negative"
    return "neutral"


def net_sentiment(sentences: list[str]) -> float:
    if not sentences:
        return 0.0
    labels = [_label_sentence(s) for s in sentences]
    pos = labels.count("positive")
    neg = labels.count("negative")
    return (pos - neg) / len(labels)


def confidence_weighted_sentiment(sentences: list[str]) -> float:
    return net_sentiment(sentences)  # stub: no real confidence scores available


def score_record(prepared_sentences: list[str], qa_sentences: list[str]) -> dict:
    return {
        "prepared_net_sentiment": net_sentiment(prepared_sentences),
        "prepared_weighted_sentiment": confidence_weighted_sentiment(prepared_sentences),
        "qa_net_sentiment": net_sentiment(qa_sentences),
        "qa_weighted_sentiment": confidence_weighted_sentiment(qa_sentences),
    }
