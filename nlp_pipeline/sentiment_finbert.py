"""
FinBERT sentence-level sentiment scoring for financial text.

Author: Prashant

Uses ProsusAI/finbert, which is trained on financial text and correctly
classifies domain-specific language (e.g. "aggressive growth" as positive,
"headwinds" as negative) that general-purpose sentiment models misread —
this is the core justification for using it over VADER, quantified in
sentiment_vader.py's divergence comparison.
"""

from functools import lru_cache

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "ProsusAI/finbert"
BATCH_SIZE = 32


@lru_cache(maxsize=1)
def _load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    return tokenizer, model, device


def score_sentences(sentences: list[str]) -> list[dict]:
    """Returns [{sentence, label, confidence}] for each sentence."""
    if not sentences:
        return []

    tokenizer, model, device = _load_model()
    results = []

    for i in range(0, len(sentences), BATCH_SIZE):
        batch = sentences[i:i + BATCH_SIZE]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)

        # FinBERT label order: 0=positive, 1=negative, 2=neutral
        labels = ["positive", "negative", "neutral"]
        for sentence, prob in zip(batch, probs):
            idx = int(torch.argmax(prob))
            results.append({
                "sentence": sentence,
                "label": labels[idx],
                "confidence": float(prob[idx]),
            })

    return results


def net_sentiment(sentences: list[str]) -> float:
    """(positive_count - negative_count) / total_count."""
    scored = score_sentences(sentences)
    if not scored:
        return 0.0
    pos = sum(1 for s in scored if s["label"] == "positive")
    neg = sum(1 for s in scored if s["label"] == "negative")
    return (pos - neg) / len(scored)


def confidence_weighted_sentiment(sentences: list[str]) -> float:
    """sum(confidence * polarity) / total, polarity in {+1, 0, -1}."""
    scored = score_sentences(sentences)
    if not scored:
        return 0.0
    polarity_map = {"positive": 1, "negative": -1, "neutral": 0}
    total = sum(s["confidence"] * polarity_map[s["label"]] for s in scored)
    return total / len(scored)


def score_record(prepared_sentences: list[str], qa_sentences: list[str]) -> dict:
    return {
        "prepared_net_sentiment": net_sentiment(prepared_sentences),
        "prepared_weighted_sentiment": confidence_weighted_sentiment(prepared_sentences),
        "qa_net_sentiment": net_sentiment(qa_sentences),
        "qa_weighted_sentiment": confidence_weighted_sentiment(qa_sentences),
    }
