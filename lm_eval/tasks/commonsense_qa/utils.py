from __future__ import annotations

from typing import Any


def bpb_text(doc: dict[str, Any]) -> str:
    """Return the question-only context used for natural-continuation BPB."""
    return f"Question: {doc['question'].strip()}\nAnswer:"


def bpb_target(doc: dict[str, Any]) -> str:
    """Return the full text of the correct answer choice."""
    answer_index = doc["choices"]["label"].index(doc["answerKey"])
    return doc["choices"]["text"][answer_index]
