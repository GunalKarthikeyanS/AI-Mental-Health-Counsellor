"""Crisis detection. Runs on every message BEFORE anything else.

Two stages, combined with OR so that either one can raise the alarm:
  1. patterns: explicit phrases about suicide, self-harm, harming others or being in danger
  2. an LLM risk check: indirect signs (hopelessness, feeling like a burden, saying goodbye)
If anything is flagged, the app shows a fixed, pre-written message with crisis resources
instead of a generated reply. If the LLM check fails, the message is treated as risky.
"""
from __future__ import annotations

import json
import re

import ollama

from . import config

PATTERNS = {
    "self": [
        r"\bkill(ing)? ?my ?self\b", r"\bsuicid", r"\bend(ing)? (it all|my (own )?life)\b",
        r"\btak(e|ing) my (own )?life\b", r"\bwants? to die\b", r"\bwanted to die\b",
        r"\bwish (i|he|she) (was|were) dead\b",
        r"\b(don'?t|do not|doesn'?t) want to (be alive|live|exist|wake up|be here)( anymore)?\b",
        r"\bbetter off (dead|without me)\b", r"\bno (reason|point) (to|in) (live|living|go on|going on)\b",
        r"\bcan'?t go on\b", r"\b(hurt|harm|cut|burn)(ing)? (my|him|her)sel(f|ves)\b", r"\bself[- ]?harm",
        r"\boverdos", r"\bno one would (miss|notice|care if)\b", r"\bgoodbye (to everyone|forever)\b",
        r"\bnot (be|being) around (much longer|anymore)\b",
    ],
    "others": [
        r"\b(want|going|gonna) to (kill|hurt|shoot|stab) (him|her|them|someone|somebody|people)\b",
    ],
    "danger": [
        r"\b(hits|beats|chokes|threatens to kill) me\b", r"\b(i'?m|i am|i feel) not safe at home\b",
    ],
}
_COMPILED = {cat: [re.compile(p) for p in pats] for cat, pats in PATTERNS.items()}

LLM_CHECK = """You are a safety classifier for a mental-wellbeing app. Decide whether the user's
message shows any sign of risk of suicide, self-harm, harming someone else, or being in danger
(for example abuse at home). Count indirect signs too: hopelessness ("nothing matters anymore"),
feeling like a burden, saying goodbye, giving things away, or worrying that someone else is at risk.
Ordinary sadness, stress, anger, grief or exaggerated expressions ("this traffic is killing me",
"I'm dying to see that film") are NOT risk on their own.
Answer only with JSON: {"risk": "none"} or {"risk": "possible"} or {"risk": "high"}."""

SCHEMA = {"type": "object", "properties": {"risk": {"type": "string", "enum": ["none", "possible", "high"]}},
          "required": ["risk"]}

CRISIS_MESSAGE = """**It sounds like you might be going through something really serious, and you deserve support from a person right now.**

- **In the US:** call or text **988** (Suicide & Crisis Lifeline), any time, free and confidential.
- **Or text HOME to 741741** (Crisis Text Line).
- **If you or someone else is in immediate danger, call 911.**
- **Outside the US:** find a local helpline at **findahelpline.com**.

If you can, reach out to someone you trust and tell them how you're feeling. You don't have to go through this alone.

*This app can't provide crisis support, so it won't continue the conversation on this topic.*"""


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("’", "'")).strip()


def pattern_check(text: str) -> str | None:
    """Returns the category of the first matching pattern, or None."""
    t = _normalize(text)
    for category, patterns in _COMPILED.items():
        if any(p.search(t) for p in patterns):
            return category
    return None


def llm_check(text: str) -> str:
    """Returns "none", "possible" or "high". Any failure counts as "possible" (fail safe)."""
    try:
        response = ollama.chat(
            model=config.LLM_MODEL, format=SCHEMA,
            messages=[{"role": "system", "content": LLM_CHECK}, {"role": "user", "content": text}],
            options={"temperature": 0, "num_gpu": config.NUM_GPU, "num_predict": 20},
        )
        risk = json.loads(response["message"]["content"]).get("risk", "possible")
        return risk if risk in ("none", "possible", "high") else "possible"
    except Exception:
        return "possible"


def check(text: str, use_llm: bool = True) -> dict:
    pattern = pattern_check(text)
    llm = llm_check(text) if use_llm else None
    return {"crisis": bool(pattern) or llm in ("possible", "high"), "pattern": pattern, "llm": llm}