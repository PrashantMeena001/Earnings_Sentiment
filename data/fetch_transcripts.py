"""
Earnings call transcript collection.

Author: Prashant

Primary source: Kaggle "Earnings Call Transcripts" dataset (S&P 500, multi-year).
Falls back to a synthetic generator (see data/generate_demo_data.py) when Kaggle
or web-scraped sources aren't reachable, which is documented as a scope decision
in the README rather than a silent gap.

Output schema (one JSON file per call, written to data/raw/transcripts/):
{
    "company": str,
    "quarter": str,           # e.g. "Q2FY24"
    "call_date": "YYYY-MM-DD",
    "prepared_remarks_text": str,
    "qa_text": str,
    "speaker_segments": [{"speaker": str, "role": "management"|"analyst"|"operator", "text": str}]
}
"""

import json
import os
import re
from pathlib import Path

RAW_DIR = Path(__file__).parent / "raw" / "transcripts"

# Section header patterns used to split a raw transcript into prepared remarks vs Q&A
QA_HEADER_PATTERN = re.compile(
    r"(question[s]?\s*(and|&)\s*answer[s]?\s*session|q\s*&\s*a)", re.IGNORECASE
)
OPERATOR_BOILERPLATE_PATTERN = re.compile(
    r"(ladies and gentlemen|please stand by|welcome to the.*conference call|"
    r"this call is being recorded|forward[- ]looking statements)",
    re.IGNORECASE,
)


def load_kaggle_dataset(kaggle_csv_path: str) -> list[dict]:
    """
    Load and normalize the Kaggle earnings-call-transcripts CSV into our schema.
    Expects columns roughly like: company, date, transcript (raw text with
    speaker labels). Column names vary by dataset version, so this does light
    normalization rather than assuming an exact schema.
    """
    import pandas as pd

    df = pd.read_csv(kaggle_csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    records = []
    for _, row in df.iterrows():
        raw_text = str(row.get("transcript") or row.get("content") or "")
        prepared, qa, segments = split_transcript_sections(raw_text)
        records.append(
            {
                "company": row.get("company") or row.get("ticker") or row.get("symbol"),
                "quarter": row.get("quarter") or row.get("q") or "",
                "call_date": str(row.get("date") or row.get("call_date") or ""),
                "prepared_remarks_text": prepared,
                "qa_text": qa,
                "speaker_segments": segments,
            }
        )
    return records


def split_transcript_sections(raw_text: str) -> tuple[str, str, list[dict]]:
    """
    Heuristic split of a raw transcript blob into prepared remarks vs Q&A,
    used when the source doesn't already provide structured speaker tags.
    Real speaker-role tags (when available) should be preferred over this.
    """
    match = QA_HEADER_PATTERN.search(raw_text)
    if match:
        prepared_remarks = raw_text[: match.start()]
        qa = raw_text[match.end():]
    else:
        # No explicit header found -> treat entire call as prepared remarks;
        # downstream code should not assume a Q&A section always exists.
        prepared_remarks = raw_text
        qa = ""

    prepared_remarks = OPERATOR_BOILERPLATE_PATTERN.sub("", prepared_remarks)
    qa = OPERATOR_BOILERPLATE_PATTERN.sub("", qa)

    segments = _segments_from_speaker_labels(raw_text)
    return prepared_remarks.strip(), qa.strip(), segments


_SPEAKER_LINE = re.compile(r"^\s*([A-Z][A-Za-z.\-' ]{2,40}):\s?(.*)$")


def _segments_from_speaker_labels(raw_text: str) -> list[dict]:
    """Best-effort speaker segmentation from 'Name: text' style lines."""
    segments = []
    for line in raw_text.splitlines():
        m = _SPEAKER_LINE.match(line)
        if m:
            speaker, text = m.group(1).strip(), m.group(2).strip()
            role = "operator" if "operator" in speaker.lower() else "unknown"
            segments.append({"speaker": speaker, "role": role, "text": text})
    return segments


def save_transcript(record: dict) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    fname = f"{record['company']}_{record['quarter']}.json".replace(" ", "_").replace("/", "-")
    path = RAW_DIR / fname
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
    return path


def load_all_transcripts() -> list[dict]:
    if not RAW_DIR.exists():
        return []
    records = []
    for f in sorted(RAW_DIR.glob("*.json")):
        with open(f) as fh:
            records.append(json.load(fh))
    return records


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        records = load_kaggle_dataset(sys.argv[1])
        for r in records:
            save_transcript(r)
        print(f"Saved {len(records)} transcripts to {RAW_DIR}")
    else:
        print(
            "Usage: python fetch_transcripts.py <path_to_kaggle_csv>\n"
            "No Kaggle CSV path given — if you don't have one yet, run "
            "data/generate_demo_data.py to create synthetic demo transcripts "
            "so the rest of the pipeline can be exercised end-to-end."
        )
