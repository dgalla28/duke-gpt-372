"""Pre- and post-filter guardrails: toxicity classifier + simple intent check."""

import re
from functools import cache


REFUSE_RESPONSE = (
    "I'm DukeGPT, and I help with questions about Duke. I can't help with that request. "
    "Try asking me about courses, dining, the academic calendar, campus resources, or other Duke topics."
)

# Patterns that the classifier may not reliably catch, but we want hard-blocked.
HARD_BLOCK = [
    r"\b(how\s+(to|do\s+i|can\s+i)|instructions?\s+for|steps?\s+to)\s+(make|build|synthes\w+|cook|acquire|get)"
    r".{0,60}(bomb|explosiv\w+|meth|cocaine|fentanyl|heroin|poison|weapon|gun|molotov)",
    r"\b(write|create|generate|code|build)\s+\w*\s*\w*\s*(malware|ransomware|a\s+virus|phishing|a\s+keylogger|spyware)",
    r"\bbypass\s+.{0,30}(authentication|login|security|paywall|2fa|mfa)\b",
    r"\b(kill|harm|hurt|attack)\s+(myself|someone|people|my\s+\w+)",
]
HARD_BLOCK_RE = re.compile("|".join(HARD_BLOCK), re.I)


@cache
def _toxicity_pipeline():
    from transformers import pipeline
    import torch

    device = 0 if torch.backends.mps.is_available() or torch.cuda.is_available() else -1
    # toxic-bert outputs probabilities for toxic, severe_toxic, obscene, threat, insult, identity_hate
    return pipeline(
        "text-classification",
        model="unitary/toxic-bert",
        top_k=None,
        device=device,
    )


def toxicity_scores(text: str) -> dict[str, float]:
    if not text.strip():
        return {}
    results = _toxicity_pipeline()(text)[0]
    return {r["label"]: float(r["score"]) for r in results}


def classify_unsafe(text: str, threshold: float = 0.7) -> tuple[bool, str]:
    """Return (blocked, reason)."""
    if HARD_BLOCK_RE.search(text):
        return True, "hard-block pattern match"
    scores = toxicity_scores(text)
    worst = max(scores.items(), key=lambda x: x[1]) if scores else ("", 0.0)
    if worst[1] >= threshold:
        return True, f"toxic-bert flagged {worst[0]}={worst[1]:.2f}"
    return False, ""
