"""
Keyphrase / topic extraction from prepared remarks using KeyBERT.

Author: Prashant

KeyBERT alone is sufficient for the core deliverable (recurring per-company
themes like "margin pressure" or "guidance raise"); an LDA cross-check is
included but optional and only worth running once the core pipeline works.
"""

from collections import Counter
from functools import lru_cache


@lru_cache(maxsize=1)
def _load_keybert():
    from keybert import KeyBERT
    return KeyBERT()


def extract_keyphrases(text: str, top_n: int = 5) -> list[tuple[str, float]]:
    if not text.strip():
        return []
    kw_model = _load_keybert()
    return kw_model.extract_keywords(
        text, keyphrase_ngram_range=(1, 3), stop_words="english", top_n=top_n
    )


def aggregate_company_themes(records_with_keyphrases: list[dict]) -> dict[str, Counter]:
    """
    records_with_keyphrases: [{"company": str, "keyphrases": [(phrase, score), ...]}]
    Returns {company: Counter(phrase -> frequency across calls)}
    """
    themes: dict[str, Counter] = {}
    for record in records_with_keyphrases:
        company = record["company"]
        themes.setdefault(company, Counter())
        for phrase, _score in record["keyphrases"]:
            themes[company][phrase] += 1
    return themes


def lda_cross_check(all_texts: list[str], n_topics: int = 6, n_top_words: int = 8) -> list[list[str]]:
    """Optional LDA cross-check across the full corpus (5-8 topics)."""
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer

    vectorizer = CountVectorizer(stop_words="english", max_df=0.9, min_df=2)
    doc_term_matrix = vectorizer.fit_transform(all_texts)
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
    lda.fit(doc_term_matrix)

    feature_names = vectorizer.get_feature_names_out()
    topics = []
    for topic in lda.components_:
        top_indices = topic.argsort()[-n_top_words:][::-1]
        topics.append([feature_names[i] for i in top_indices])
    return topics
