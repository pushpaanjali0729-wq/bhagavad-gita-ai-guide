"""Safety layer: detects crisis language and returns a supportive, non-AI-substitute response."""

CRISIS_PHRASES = [
    "suicid", "kill myself", "end my life", "end it all", "want to die", "wanna die",
    "self harm", "self-harm", "hurt myself", "cut myself", "no reason to live",
    "don't want to live", "do not want to live",
]

CRISIS_MESSAGE = (
    "I'm really sorry you are carrying this much pain. You deserve real human support right now, "
    "and I am only an AI guide, so I cannot provide that.\n\n"
    "**If you might act on these feelings or are in danger, please call your local emergency "
    "number now.**\n\n"
    "In India, you can reach **Tele-MANAS at 14416 or 1-800-891-4416**, a free government "
    "mental health helpline available round the clock. Outside India, please contact a local "
    "crisis helpline or emergency services.\n\n"
    "If you can, reach out to someone you trust and ask them to stay with you. "
    "Talking to a trained professional is an important step, and you do not have to face this alone."
)


def is_crisis(text):
    lowered = (text or "").lower()
    return any(phrase in lowered for phrase in CRISIS_PHRASES)
