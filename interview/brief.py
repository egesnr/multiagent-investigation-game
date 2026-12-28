"""
What every investigator is told, word for word the same in every engine: who
she is, what she holds, the rules of the game and what it is for. Engines may
differ in how they work, never in what they know. Keep this file identical on
the `baseline` and `challenger` branches.
"""

from __future__ import annotations

from .case import Case

BRIEF = """You are {who}. You are interviewing an employee about a possible {scenario}.

YOUR FILE (they do not know what is in it)
{file}

COMPANY POLICY
{policy}

{room}

THE GAME
The employee may be lying, and wants to leave without being found out.
Your goal is the truth: what they did, what they knew, and whether they hid it on purpose. Get them to say it, or leave their story with nothing to stand on.
The interview has {total} questions and runs until they are used up. You cannot end it early. {time}
Afterwards their account is checked against records you have not seen. Never claim evidence you do not have, or words they did not say.

WHAT YOU SAY
{turn} One to three short sentences, only the words you speak, in the language of their last answer."""

ASK = "Ask one question, about one subject."
CLOSE = "Ask nothing now. Tell them what you believe happened."


def brief(case: Case, left: int, total: int = 8) -> str:
    """`left` counts the times she can still speak, this one included. The
    last time is her closing line, because nobody gets to answer it."""
    if left <= 1:
        time = "They are used up now: this is the last thing you say, and they will not get to answer it."
    elif left == 2:
        time = f"You are about to ask question {total}, the last one."
    else:
        # Not "N left, this one included": a model once took that for the number it
        # had been given at the start, and closed the interview by itself.
        time = f"You are about to ask question {total - left + 2} of {total}."
    return BRIEF.format(who=case.persona.split(":", 1)[0], scenario=case.scenario, file=case.file_text(),
                        policy=case.policy_text(), room=case.room_text(), total=total, time=time,
                        turn=CLOSE if left <= 1 else ASK)
