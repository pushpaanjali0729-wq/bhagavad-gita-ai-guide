"""Retrieve relevant verses: semantic search (FAISS) with a keyword + topic fallback."""
import re

from config import (CANDIDATE_POOL, CATEGORY_BOOST, MIN_KEYWORD_SCORE,
                    MIN_SEMANTIC_SCORE, TOP_K)
from src.data_loader import theme_list

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "is", "am", "are", "was", "be", "to", "of", "in",
    "on", "for", "with", "my", "me", "i", "im", "it", "this", "that", "what", "how", "do",
    "does", "should", "can", "dont", "so", "just", "really", "about", "feel", "feeling",
    "want", "need", "help", "please", "know", "get", "have", "has", "been", "not", "no",
    "yes", "there", "they", "them", "their", "at", "as", "if", "from", "by", "up", "out",
    "all", "too", "very", "some", "any", "much", "more", "like", "when", "why", "who",
}


def _stem(word):
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def tokenize(text):
    return {_stem(w) for w in re.findall(r"[a-z]+", text.lower())
            if w not in STOPWORDS and len(w) > 2}


class Retriever:
    def __init__(self, df, index=None):
        self.df = df
        self.index = index
        self.fallback_reason = None
        self._token_sets = [tokenize(t) for t in df["search_text"]]
        self._theme_sets = [set(theme_list(t)) for t in df["themes"]]

    @property
    def mode(self):
        if self.index is not None and self.fallback_reason is None:
            return "semantic"
        return "keyword"

    def _semantic_candidates(self, query):
        from src.embedder import embed_texts

        vector = embed_texts([query])
        scores, ids = self.index.search(vector, CANDIDATE_POOL)
        return {
            int(i): float(s)
            for i, s in zip(ids[0], scores[0])
            if i >= 0 and s >= MIN_SEMANTIC_SCORE
        }

    def _keyword_candidates(self, query, categories):
        query_tokens = tokenize(query)
        wanted = set(categories)
        scores = {}
        for i, (tokens, themes) in enumerate(zip(self._token_sets, self._theme_sets)):
            overlap = len(query_tokens & tokens) / len(query_tokens) if query_tokens else 0.0
            topic_hits = len(wanted & themes)
            score = overlap + 0.3 * topic_hits
            if score >= MIN_KEYWORD_SCORE:
                scores[i] = score
        top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:CANDIDATE_POOL]
        return dict(top)

    def retrieve(self, query, categories=None, top_k=TOP_K):
        categories = list(categories or [])
        candidates = None
        if self.mode == "semantic":
            try:
                candidates = self._semantic_candidates(query)
            except Exception as exc:
                self.fallback_reason = f"Semantic search unavailable ({exc}). Using keyword search."
        if candidates is None:
            candidates = self._keyword_candidates(query, categories)
            use_boost = False
        else:
            use_boost = True

        ranked = []
        for i, base in candidates.items():
            score = base
            if use_boost:
                score += CATEGORY_BOOST * len(set(categories) & self._theme_sets[i])
            row = self.df.iloc[i]
            ranked.append({
                "verse_id": row["verse_id"],
                "chapter": int(row["chapter"]),
                "verse": int(row["verse"]),
                "sanskrit": row["sanskrit"],
                "english_meaning": row["english_meaning"],
                "themes": row["themes"],
                "score": round(min(score, 1.0), 3),
            })
        ranked.sort(key=lambda v: v["score"], reverse=True)
        return ranked[:top_k]
