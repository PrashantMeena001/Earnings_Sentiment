"""
Transcript preprocessing: sentence tokenization and management-only Q&A isolation.

Author: Prashant
"""

import re

BOILERPLATE_PATTERNS = [
    re.compile(r"ladies and gentlemen.*?(?=\.)", re.IGNORECASE),
    re.compile(r"this call is being recorded.*?(?=\.)", re.IGNORECASE),
    re.compile(r"forward[- ]looking statements?.*?(?=\.)", re.IGNORECASE),
    re.compile(r"please stand by.*?(?=\.)", re.IGNORECASE),
]

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def strip_boilerplate(text: str) -> str:
    for pattern in BOILERPLATE_PATTERNS:
        text = pattern.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def sentence_tokenize(text: str) -> list[str]:
    """Lightweight sentence splitter (avoids an nltk punkt download dependency)."""
    text = strip_boilerplate(text)
    if not text:
        return []
    sentences = _SENTENCE_SPLIT.split(text)
    return [s.strip() for s in sentences if len(s.strip()) > 3]


def management_only_qa(record: dict) -> str:
    """
    Isolate management's answers within Q&A, excluding analyst question text —
    we care about management's tone under pressure, not the analysts' framing.
    Falls back to the full qa_text if speaker_segments aren't available/tagged.
    """
    segments = record.get("speaker_segments", [])
    mgmt_segments = [s["text"] for s in segments if s.get("role") == "management"]
    if mgmt_segments:
        return " ".join(mgmt_segments)
    return record.get("qa_text", "")


def preprocess_record(record: dict) -> dict:
    """Returns sentence lists for prepared remarks and management-only Q&A."""
    prepared_sentences = sentence_tokenize(record.get("prepared_remarks_text", ""))
    qa_text = management_only_qa(record)
    qa_sentences = sentence_tokenize(qa_text)
    return {
        "company": record["company"],
        "quarter": record["quarter"],
        "call_date": record["call_date"],
        "prepared_sentences": prepared_sentences,
        "qa_sentences": qa_sentences,
    }
