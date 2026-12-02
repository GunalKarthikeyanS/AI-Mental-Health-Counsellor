"""A supportive reply from a local LLM, based on what the person actually wrote."""
from __future__ import annotations

import ollama

from . import config

SYSTEM = """You are a supportive wellbeing assistant in a self-help app. You are not a therapist,
counsellor or doctor, and you never say or imply that you are.
An emotion classifier suggests the person's main emotion is "{emotion}" ({confidence:.0%} confident).
Treat this only as a hint: what they actually wrote matters more.

Write a warm reply of 100 to 180 words:
1. Reflect back what they shared, in your own words, without judging.
2. Offer ONE simple, well-established coping technique that fits (for example slow breathing,
   grounding with the five senses, writing thoughts down, a short walk) and explain in one or two
   sentences how to do it.
3. Suggest one small step for today, such as reaching out to someone they trust.
4. End with a gentle, open question.

Rules: no diagnoses, no guessing at the causes of their feelings, no advice about medication,
no book, film, app or website recommendations, no promises. If they mention wanting
professional help, encourage it."""


def reply(text: str, emotion: str, confidence: float, model: str | None = None) -> str:
    response = ollama.chat(
        model=model or config.LLM_MODEL,
        messages=[{"role": "system", "content": SYSTEM.format(emotion=emotion, confidence=confidence)},
                  {"role": "user", "content": text}],
        options={"temperature": 0.5, "num_gpu": config.NUM_GPU, "num_predict": 320},
    )
    return response["message"]["content"].strip()