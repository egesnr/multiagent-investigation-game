"""
The investigator. One call: who she is, what she holds, the rules, the whole
conversation, her own notes and how much time is left. She prepares first and
then speaks; only what she says leaves this file.

Two things here were measured against the plain version of the same prompt, on
the same conversations, by a judge who did not know which was which:
- Preparing is part of the answer she returns, not advice. Asked only for the
  line, models skip the comparing and talk past fresh contradictions, or
  "remember" things nobody said.
- The notes are what the record keeper wrote down up to the previous answer,
  so she never waits for them. The newest answer she compares herself; what
  she passed over last time comes back through the notes.
She never sees points.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from . import llm
from .case import Case
from .record import Record

PROMPT = """You are {persona}

You are interviewing an employee about a possible {scenario}. They do not have to be shown anything you hold.

YOUR FILE:
{file}

COMPANY POLICY:
{policy}

{room}

THE INTERVIEW SO FAR
{talk}
{notes}
{time} You may not claim evidence that is not in your file.

Before you speak, prepare. They will not see this part:
- "last_answer": what their last answer says, and what else has to be so if it is true.
- "beside": each earlier answer and each item in your file that touches the same matter, and whether it fits with that. A few words each.
- "matters_most": what is worth your turn now, looking at the whole interview: something new that does not fit, something still open from before, or something only they can tell you.
Then "say": only what you say to them now, one to three short sentences, about that one thing, in the language of their last answer, whatever language the rest is in. Quote them only in words they used. No stage directions.

Reply with one JSON object only: {{"last_answer":"","beside":[{{"what":"","fits":"yes / no, because"}}],"matters_most":"","say":""}}"""

NOTES = """
YOUR NOTES (your own, taken as they talked)
{notes}
A note can be wrong or small. Go by the words themselves.
"""

LAST = ("This is the last thing you say to them. They will not get to answer it; "
        "after this the interview is over and their account goes to the records.")
MAX_OPEN = 5


class Beside(BaseModel):
    what: str = ""
    fits: str = ""


class Line(BaseModel):
    last_answer: str = ""
    beside: list[Beside] = Field(default_factory=list)
    matters_most: str = ""
    say: str = Field(min_length=2)

    @field_validator("last_answer", "matters_most", mode="before")
    @classmethod
    def _text(cls, v):
        return v if isinstance(v, str) else str(v or "")

    @field_validator("beside", mode="before")
    @classmethod
    def _list(cls, v):
        return [b if isinstance(b, dict) else {"what": str(b)} for b in v] if isinstance(v, list) else []


def transcript(lines: list[dict]) -> str:
    return "\n".join(("You: " if l["who"] == "investigator" else "Them: ") + l["text"] for l in lines)


def notes(record: Record) -> str:
    """What does not fit, as she would have it in her notebook: the heaviest
    open points first, then what she already raised."""
    open_ = [x for x in record.conflicts if x.status == "open"]
    open_.sort(key=lambda x: (x.weight != "heavy", -x.turn))
    out = [f"- Not raised yet: {x.why}" for x in open_[:MAX_OPEN]]
    out += [f"- Raised, and they did not explain it: {x.why}" for x in record.conflicts if x.status == "stands"]
    out += [f"- Raised and explained, let it be: {x.why}" for x in record.conflicts if x.status == "explained"]
    return NOTES.format(notes="\n".join(out)) if out else ""


def speak(case: Case, lines: list[dict], left: int, record: Record) -> tuple[Line, str]:
    """`left` counts the times she can still speak, this one included."""
    time = LAST if left <= 1 else f"You can speak {left} more times, this one included."
    line, model = llm.talk("investigator", PROMPT.format(
        persona=case.persona, scenario=case.scenario, file=case.file_text(), policy=case.policy_text(),
        room=case.room_text(), talk=transcript(lines), notes=notes(record), time=time,
    ), Line)
    text = " ".join(line.say.split())
    if len(text) > 1 and text[0] in "\"“" and text[-1] in "\"”":
        text = text[1:-1]
    line.say = text
    return line, model
