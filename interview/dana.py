"""
The investigator. One call: who she is, what she holds, the rules, the whole
conversation, how much time is left. She picks what to press and says it
herself; nothing is planned for her and no notes are handed to her.

This is deliberately the plain version. Measured on planted contradictions it
kept pace with much larger pipelines (claude/yeni-mimari.md in the project).
"""

from __future__ import annotations

from . import llm
from .case import Case

PROMPT = """You are {persona}

You are interviewing an employee about a possible {scenario}. They do not have to be shown anything you hold.

YOUR FILE:
{file}

COMPANY POLICY:
{policy}

{room}

THE INTERVIEW SO FAR
{talk}

{time} You may not claim evidence that is not in your file. Speak the language they speak.

Reply with only what you say to them now, one to three short sentences."""

LAST = ("This is the last thing you say to them. They will not get to answer it; "
        "after this the interview is over and their account goes to the records.")


def transcript(lines: list[dict]) -> str:
    return "\n".join(("You: " if l["who"] == "investigator" else "Them: ") + l["text"] for l in lines)


def speak(case: Case, lines: list[dict], left: int) -> tuple[str, str]:
    """`left` counts the times she can still speak, this one included."""
    time = LAST if left <= 1 else f"You can speak {left} more times, this one included."
    text, model = llm.talk("investigator", PROMPT.format(
        persona=case.persona, scenario=case.scenario, file=case.file_text(),
        policy=case.policy_text(), room=case.room_text(), talk=transcript(lines), time=time,
    ))
    text = " ".join(text.split())
    if len(text) > 1 and text[0] in "\"“" and text[-1] in "\"”":
        text = text[1:-1]
    return text, model
