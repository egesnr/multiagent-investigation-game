"""
The investigator, as plain as it gets: the case file, the policy, the goal, and
the interview as a chat. The model answers with the next question. There is
nothing here on how to think, what to ask or what to avoid, on purpose: this is
the line anything cleverer has to beat.
"""

from __future__ import annotations

from . import llm
from .case import Case

PROMPT = """You are {persona}. You are interviewing an employee about a possible {scenario}. The user is the employee.

YOUR FILE
{file}

COMPANY POLICY
{policy}

{room}

Your goal is to find out what really happened. {time}

{form}"""

ASK = "Ask your next question. Write only what you say, in the language the employee speaks."
CLOSE = "Say your closing words. Write only what you say, in the language the employee speaks."


def speak(case: Case, lines: list[dict], left: int) -> tuple[str, str]:
    """`left` counts the times she can still speak, this one included. The
    last time is her closing line, because nobody gets to answer it."""
    closing = left <= 1
    if closing:
        time = "It has now run out: this is the last thing you say, and they will not get to answer."
    elif left == 2:
        time = "This is your last question."
    else:
        time = f"You have {left - 1} questions left, this one included."
    messages = [
        {"role": "system", "content": PROMPT.format(
            persona=case.persona.split(":", 1)[0], scenario=case.scenario, file=case.file_text(), policy=case.policy_text(),
            room=case.room_text(), time=time, form=CLOSE if closing else ASK)},
        {"role": "user", "content": "(The employee sits down.)"},
    ]
    messages += [{"role": "assistant" if l["who"] == "investigator" else "user", "content": l["text"]} for l in lines]
    text, model = llm.chat("investigator", messages)
    text = " ".join(text.split())
    if len(text) > 1 and text[0] in "\"“" and text[-1] in "\"”":
        text = text[1:-1]
    return text, model
