"""Keyword-based topic detection (a lightweight, explainable 'emotion-aware' layer)."""
import re

CATEGORY_KEYWORDS = {
    "academic": ["exam", "exams", "study", "studies", "marks", "grades", "college", "class",
                 "homework", "syllabus", "semester", "assignment", "revision", "test", "results",
                 "school", "academic"],
    "career": ["job", "career", "work", "office", "interview", "salary", "promotion", "boss",
               "profession", "startup", "business", "employer", "resume", "placement"],
    "fear": ["fail", "failure", "failing", "afraid", "fear", "scared", "worried", "worry",
             "anxious", "anxiety", "nervous", "panic", "doubt", "risk"],
    "relationships": ["friend", "friends", "relationship", "love", "breakup", "partner", "family",
                      "parents", "marriage", "lonely", "loneliness", "wife", "husband",
                      "girlfriend", "boyfriend", "attached", "attachment", "betrayed", "betrayal", "cheated", "fight", "argument"],
    "motivation": ["motivation", "motivated", "lazy", "procrastinate", "procrastination",
                   "discipline", "focus", "distracted", "habit", "consistency", "bored",
                   "tired", "quit", "stuck", "procrastinating", "disciplined", "lazy", "unmotivated"],
    "decision": ["decide", "decision", "choose", "choice", "confused", "confusion", "dilemma",
                 "option", "options", "path"],
    "emotions": ["angry", "anger", "sad", "sadness", "depressed", "depression", "stress",
                 "stressed", "overwhelmed", "grief", "jealous", "jealousy", "hurt", "upset",
                 "frustrated", "guilt"],
    "growth": ["growth", "purpose", "meaning", "identity", "improve", "self", "life", "peace",
               "happiness", "wisdom", "learn"],
}

CATEGORY_LABELS = {
    "academic": "Academics",
    "career": "Career",
    "fear": "Fear & Failure",
    "relationships": "Relationships",
    "motivation": "Motivation & Discipline",
    "decision": "Decisions",
    "emotions": "Emotions & Stress",
    "growth": "Growth & Purpose",
}

MAX_CATEGORIES = 3


def detect_categories(text):
    """Return up to MAX_CATEGORIES topic keys, strongest match first."""
    lowered = (text or "").lower()
    scores = {}
    for category, keywords in CATEGORY_KEYWORDS.items():
        hits = sum(1 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", lowered))
        if hits:
            scores[category] = hits
    ranked = sorted(scores, key=lambda c: scores[c], reverse=True)
    return ranked[:MAX_CATEGORIES]
