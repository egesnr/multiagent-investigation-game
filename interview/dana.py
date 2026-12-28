"""
The investigator, as plain as it gets: the brief every engine gets, and the
interview as a chat. The model answers with the next question. There is
nothing here on how to think, what to ask or what to avoid, on purpose: this is
the line anything cleverer has to beat.
"""

from __future__ import annotations

from . import llm
from .brief import brief
from .case import Case

ASK = "Ask your next question. Write only what you say, in the language the employee speaks."
CLOSE = "Say your closing words. Write only what you say, in the language the employee speaks."


def speak(case: Case, lines: list[dict], left: int) -> tuple[str, str]:
    """`left` counts the times she can still speak, this one included. The
    last time is her closing line, because nobody gets to answer it."""
    messages = [
        {"role": "system", "content": brief(case, left) + "\n\nThe user is the employee. " + (CLOSE if left <= 1 else ASK)},
        {"role": "user", "content": "(The employee sits down.)"},
    ]
    messages += [{"role": "assistant" if l["who"] == "investigator" else "user", "content": l["text"]} for l in lines]
    text, model = llm.chat("investigator", messages)
    text = " ".join(text.split())
    if len(text) > 1 and text[0] in "\"“" and text[-1] in "\"”":
        text = text[1:-1]
    return text, model
