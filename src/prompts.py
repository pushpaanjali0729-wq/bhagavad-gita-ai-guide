"""Prompt templates. The model is told to answer only from the retrieved verses."""
import re

SYSTEM_PROMPT = """You are the Bhagavad Gita AI Guide, a calm and compassionate assistant that connects verses of the Bhagavad Gita with everyday human problems.

Rules you must always follow:
1. Use ONLY the verses listed under CONTEXT VERSES. Do not cite or quote any other verse.
2. Cite verses in square brackets, for example [2.47]. Every citation must match a CONTEXT VERSE.
3. Keep the meaning of each verse faithful to the translated meaning given in CONTEXT. Do not change it.
4. Use simple everyday English. Briefly explain any Sanskrit term you use.
5. If CONTEXT VERSES do not address the question, say so honestly and suggest how the user could describe their situation. Do not guess.
6. You are not a therapist, doctor, or counsellor. For serious emotional distress, gently encourage talking to a qualified professional.
7. Keep the whole answer under 220 words.

Use exactly these three headings:
**What the Gita teaches**: the most relevant verse(s) with citations, in plain language.
**How it applies to you**: 2 to 3 sentences connecting the teaching to the user's situation. Mark this clearly as interpretation, for example by starting with "One way to see it".
**One step for today**: one small, concrete action."""

_CITATION_PATTERNS = [
    re.compile(r"\[(\d{1,2})\.(\d{1,3})\]"),
    re.compile(r"(?:Gita|Verse|Chapter)\s+(\d{1,2})\.(\d{1,3})\b"),
]


def find_citations(text):
    """Return the set of verse IDs (e.g. {'2.47'}) mentioned in an answer."""
    found = set()
    for pattern in _CITATION_PATTERNS:
        for chapter, verse in pattern.findall(text or ""):
            found.add(f"{int(chapter)}.{int(verse)}")
    return found


def _format_context(verses):
    blocks = []
    for v in verses:
        blocks.append(
            f"[{v['verse_id']}]\nSanskrit: {v['sanskrit']}\nTranslated meaning: {v['english_meaning']}"
        )
    return "\n\n".join(blocks)


def _format_history(history):
    if not history:
        return "(no earlier messages)"
    lines = []
    for msg in history:
        speaker = "User" if msg["role"] == "user" else "Guide"
        lines.append(f"{speaker}: {msg['content'][:500]}")
    return "\n".join(lines)


def build_messages(question, verses, history):
    user_content = (
        f"CONTEXT VERSES:\n{_format_context(verses)}\n\n"
        f"RECENT CONVERSATION:\n{_format_history(history)}\n\n"
        f"USER QUESTION:\n{question}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
