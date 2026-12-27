"""End-to-end pipeline: safety check -> topic detection -> retrieval -> generation -> citation check."""
from dataclasses import dataclass, field
from typing import List, Optional

from config import DATA_PATH, MAX_HISTORY_TURNS, TOP_K
from src.data_loader import load_verses
from src.emotion import detect_categories
from src.llm import LLMError, chat, is_ollama_running
from src.prompts import build_messages, find_citations
from src.retriever import Retriever
from src.safety import CRISIS_MESSAGE, is_crisis
from src.vector_store import load_index, make_fingerprint

INSUFFICIENT_MESSAGE = (
    "I could not find a verse in my knowledge base that clearly speaks to this question, "
    "so I would rather not guess. Try describing your situation in a little more detail: "
    "what you are facing, and what worries you most about it."
)

VERSES_ONLY_TEXT = (
    "These verses are the closest matches to what you shared. Read each one slowly, then ask yourself:\n\n"
    "1. Which teaching feels closest to my situation?\n"
    "2. What part of this is within my control today?"
)


@dataclass
class GuidanceResponse:
    answer: str
    verses: List[dict] = field(default_factory=list)
    categories: List[str] = field(default_factory=list)
    mode: str = "verses_only"       # "llm", "verses_only", "safety"
    note: Optional[str] = None
    crisis: bool = False
    insufficient: bool = False


def _trim_history(history):
    if not history:
        return []
    recent = [m for m in history if m.get("role") in ("user", "assistant")]
    return recent[-(MAX_HISTORY_TURNS * 2):]


class GitaGuide:
    def __init__(self, data_path=DATA_PATH):
        self.df = load_verses(data_path)
        fingerprint = make_fingerprint(self.df["search_text"].tolist())
        index, self.index_status = load_index(len(self.df), fingerprint)
        self.retriever = Retriever(self.df, index)

    def ask(self, question, history=None, use_llm=True, top_k=TOP_K):
        question = (question or "").strip()
        if not question:
            raise ValueError("Please type a question first.")

        if is_crisis(question):
            return GuidanceResponse(answer=CRISIS_MESSAGE, mode="safety", crisis=True)

        categories = detect_categories(question)
        verses = self.retriever.retrieve(question, categories, top_k=top_k)
        if not verses:
            return GuidanceResponse(answer=INSUFFICIENT_MESSAGE, categories=categories,
                                    insufficient=True)

        if not use_llm:
            return GuidanceResponse(answer=VERSES_ONLY_TEXT, verses=verses,
                                    categories=categories, mode="verses_only")

        if not is_ollama_running():
            return GuidanceResponse(
                answer=VERSES_ONLY_TEXT, verses=verses, categories=categories, mode="verses_only",
                note="Ollama is not running. Start it with `ollama serve`. Showing verses directly.",
            )

        try:
            answer = chat(build_messages(question, verses, _trim_history(history)))
        except LLMError as exc:
            return GuidanceResponse(
                answer=VERSES_ONLY_TEXT, verses=verses, categories=categories, mode="verses_only",
                note=f"{exc} Showing verses directly.",
            )

        note = self._check_citations(answer, verses)
        return GuidanceResponse(answer=answer, verses=verses, categories=categories,
                                mode="llm", note=note)

    def _check_citations(self, answer, verses):
        """Flag citations that do not exist in the dataset or were not retrieved."""
        cited = find_citations(answer)
        if not cited:
            return None
        known_ids = set(self.df["verse_id"])
        retrieved_ids = {v["verse_id"] for v in verses}
        if cited - known_ids:
            return "Some references in this answer are not in the knowledge base. Please verify them."
        if cited - retrieved_ids:
            return "This answer mentions verses that were not retrieved for your question. Check the verse cards."
        return None
