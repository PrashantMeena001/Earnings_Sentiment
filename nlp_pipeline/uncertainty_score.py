"""
Hedging/uncertainty density scoring — an independent signal from sentiment
polarity (a call can sound positive while still being heavily hedged, or vice
versa), so this is reported as a separate regressor rather than merged into
the sentiment score.

Author: Prashant

Lexicon seeded from common hedging terms and extendable with the publicly
available Loughran-McDonald financial sentiment word lists
(https://sraf.nd.edu/loughranmcdonald-master-dictionary/) for a fuller
finance-specific uncertainty vocabulary.
"""

import re

HEDGE_LEXICON = {
    "may", "might", "could", "uncertain", "uncertainty", "challenging",
    "headwind", "headwinds", "cautious", "cautiously", "volatile", "volatility",
    "unpredictable", "difficult", "risk", "risks", "risky", "unclear",
    "possibly", "potentially", "depends", "depending", "remains to be seen",
    "wait and see", "monitor", "monitoring", "softening", "soft", "pressure",
    "pressures", "pressured", "headline risk", "macro uncertainty",
    "limited visibility", "cautious optimism", "temper", "tempered",
    "somewhat", "relatively", "approximately", "roughly", "subject to",
    "contingent", "assuming", "if conditions", "should", "would",
}

# multi-word phrases need direct substring matching rather than tokenization
_MULTIWORD = [term for term in HEDGE_LEXICON if " " in term]
_SINGLEWORD = {term for term in HEDGE_LEXICON if " " not in term}

_WORD_PATTERN = re.compile(r"[a-zA-Z']+")


def hedge_word_count(text: str) -> int:
    text_lower = text.lower()
    count = 0
    for phrase in _MULTIWORD:
        count += text_lower.count(phrase)
    words = _WORD_PATTERN.findall(text_lower)
    count += sum(1 for w in words if w in _SINGLEWORD)
    return count


def hedging_density(text: str) -> float:
    """hedge_word_count / total_word_count."""
    words = _WORD_PATTERN.findall(text)
    if not words:
        return 0.0
    return hedge_word_count(text) / len(words)


def score_record(prepared_text: str, qa_text: str) -> dict:
    return {
        "prepared_hedging_density": hedging_density(prepared_text),
        "qa_hedging_density": hedging_density(qa_text),
    }
