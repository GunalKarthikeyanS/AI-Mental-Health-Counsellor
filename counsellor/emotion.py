"""Emotion detection with the fine-tuned DistilBERT model (downloaded from Hugging Face once)."""
from __future__ import annotations

from functools import lru_cache

from . import config


@lru_cache(maxsize=1)
def _classifier():
    from transformers import pipeline
    return pipeline("text-classification", model=config.EMOTION_MODEL, top_k=None, device=-1)


def detect(text: str) -> dict:
    """{"emotion": "sadness", "confidence": 0.97, "scores": {...}}"""
    scores = {s["label"]: float(s["score"]) for s in _classifier()(text[:1000])[0]}
    emotion = max(scores, key=scores.get)
    return {"emotion": emotion, "confidence": scores[emotion], "scores": scores}