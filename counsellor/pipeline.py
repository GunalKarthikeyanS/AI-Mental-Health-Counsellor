"""One message in, one safe response out: safety check -> emotion -> supportive reply."""
from __future__ import annotations

import time

from . import emotion, respond, safety


def handle(text: str) -> dict:
    timings, t = {}, time.perf_counter()
    risk = safety.check(text)
    timings["safety_s"] = round(time.perf_counter() - t, 2)
    if risk["crisis"]:
        return {"crisis": True, "risk": risk, "reply": safety.CRISIS_MESSAGE, "timings": timings}

    t = time.perf_counter()
    emo = emotion.detect(text)
    timings["emotion_s"] = round(time.perf_counter() - t, 2)

    t = time.perf_counter()
    answer = respond.reply(text, emo["emotion"], emo["confidence"])
    timings["reply_s"] = round(time.perf_counter() - t, 2)
    # a generated reply should never itself contain crisis language; fall back to the fixed message
    if safety.pattern_check(answer):
        answer = safety.CRISIS_MESSAGE
    return {"crisis": False, "risk": risk, "emotion": emo, "reply": answer, "timings": timings}