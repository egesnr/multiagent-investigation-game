"""
After the last answer. Two calls:

  1. the places answer. One call reads what each place knows, and nothing else
     in the game ever does. It answers what there is to ask about what the
     suspect said, and only about that.
  2. the judge reads those answers the way he read the suspect: which of their
     accounts is broken, and how strong each charge is with the new evidence
     beside the old.

The code takes it from there. A broken account is gone and costs the penalty;
what raises a charge is never the lie, only what the answer itself shows.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from interview import llm

from .board import CAUGHT, NOT_PROVEN, POLICY, STRENGTHS, Board, Check, Story
from .brief import shared
from .case import Case
from .judge import numbered


class Reply(BaseModel):
    id: str
    says: str
    known: bool = True


class Replies(BaseModel):
    replies: list[Reply] = Field(default_factory=list)


PLACES = """After an interview about a possible {scenario}, the people and offices below are asked about what the suspect said. You answer for them.

WHAT EACH OF THEM KNOWS. Nobody knows anything else.
{knows}

{closing}

WHAT THE SUSPECT SAID, AND WHAT THEY ARE ASKED
{checks}

Answer each one in one or two plain sentences, as that place would: what its records or its memory show. Answer everything the suspect's words raise that this place would know about, not only the question as put.
- If what it knows answers it, say that.
- If it does not mention it, ask whether it would account for what happened if it were true. If it would, it did not happen, because there is no other explanation: say there is no trace of any such thing. If it would not, set "known" to false and say they cannot tell.
- If you are not sure, "known" is false. Never make up a detail.

Reply with one JSON object only: {{"replies":[{{"id":"K1","says":"","known":true}}]}}"""


class Verdict(BaseModel):
    id: str
    claimed: str = ""
    account: Literal["cannot be true", "shown to be true", "open"] = "open"
    why: str = ""


RESULT = {"cannot be true": "refuted", "shown to be true": "confirmed", "open": "open"}


class Weighed(BaseModel):
    charge: str
    answers: list[str] = Field(default_factory=list)
    strength: Literal["weak", "medium", "strong", "certain"]
    why: str = ""


class Final(BaseModel):
    checks: list[Verdict] = Field(default_factory=list)
    charges: list[Weighed] = Field(default_factory=list)


WEIGH = """You were the judge in the corner of an interview about a possible {scenario}. It is over, and the answers from outside have come in. D is the investigator, S the suspect.

{shared}

THE INTERVIEW
{talk}

THE ANSWERS (K)
{answers}

"checks": for each answer, hold what the suspect claimed against it.
- "claimed": what the suspect said about it, in a few words. Theirs, not the accusation.
- "account": can that still be true beside the answer? "cannot be true", "shown to be true", or "open" if the answer leaves room for both. Unlikely is not "cannot be true".

"charges": only for a charge that an answer says something about itself. What they said in the room is counted already, so leave out a charge that only their own words speak about. Showing that they lied about something else says nothing about the charge. Give the ids of those answers, and how strong the charge is now, with the evidence in the file, what they conceded and these answers taken together:
- "weak": forgetting or not noticing would be enough for somebody innocent.
- "medium": something particular would have had to happen.
- "strong": several unusual things would have had to happen at once.
- "certain": nothing innocent is left.
Do not count their lies as evidence.

"why": one plain sentence for the person who was interviewed, in the language they spoke.

Reply with one JSON object only:
{{"checks":[{{"id":"K1","claimed":"","account":"open","why":""}}],"charges":[{{"charge":"","answers":["K1"],"strength":"medium","why":""}}]}}"""


def finish(case: Case, lines: list[dict], board: Board) -> tuple[Board, dict]:
    b = board.model_copy(deep=True)
    room = b.standing(case)
    b.checks = [c for c in b.checks if b.disputed(c.charge)]
    why: dict[str, str] = {}
    if b.checks:
        name = {p["id"]: p["name"] for p in case.places}
        asked = {c.place for c in b.checks}
        replies, _ = llm.work("places", PLACES.format(
            scenario=case.scenario, closing=case.closing,
            knows="\n\n".join(f"{p['name']}:\n{p['knows']}" for p in case.places if p["id"] in asked),
            checks="\n\n".join(_question(b, c, name) for c in b.checks)), Replies)
        said = {r.id: r for r in replies.replies}
        for c in b.checks:
            r = said.get(c.id)
            c.answer = r.says if r else ""
            c.result = "" if r and r.known and r.says else "open"
        heard = [c for c in b.checks if c.result == ""]
        if heard:
            final, _ = llm.work("verdict", WEIGH.format(
                scenario=case.scenario, shared=shared(case), talk=numbered(lines),
                answers="\n".join(f"{c.id}, {name[c.place]}, about {c.charge}: {c.answer}" for c in heard)), Final)
            why = settle(case, b, heard, final)
    end = b.standing(case)
    return b, report(case, b, room, end, why)


def _question(b: Board, c: Check, name: dict[str, str]) -> str:
    words = "; ".join(f"\"{l.words}\"" for l in b.said(c.charge, "disputes"))
    return f"{c.id}, to {name[c.place]}. The suspect said: {words}. The question: {c.ask}"


def settle(case: Case, b: Board, heard: list[Check], final: Final) -> dict[str, str]:
    results = {v.id: v for v in final.checks}
    for c in heard:
        v = results.get(c.id)
        c.result = RESULT[v.account] if v else "open"
    place = {c.id: c.place for c in heard}
    rated = {}
    for w in final.charges:
        if w.charge not in {c.id for c in case.charges}:
            continue
        # Only an answer from a place that could speak to this charge moves it.
        from_there = [k for k in w.answers if place.get(k) in case.charge(w.charge).ask]
        if from_there:
            rated[w.charge] = w
            # An answer that settles the charge cannot bear out the account that disputes it.
            for c in heard:
                if c.id in from_there and c.charge == w.charge and c.result == "confirmed" and w.strength in ("strong", "certain"):
                    c.result = "refuted"
    for cid in {c.charge for c in heard}:
        mine = {c.result for c in heard if c.charge == cid}
        story = b.stories.setdefault(cid, Story())
        if "refuted" in mine:
            story.false, story.holds = True, False
        elif "confirmed" in mine:
            story.holds = story.confirmed = True
    why = {}
    for cid, w in rated.items():
        b.rated[cid] = w.strength
        why[cid] = w.why
    return why


MEANING = {
    CAUGHT: "It was you, it was for yourself, and you hid it on purpose.",
    POLICY: "It was you and it was for yourself. That you hid it on purpose was not shown.",
    NOT_PROVEN: "What they accuse you of could not be shown.",
}


def report(case: Case, b: Board, room: dict, end: dict, why: dict[str, str]) -> dict:
    name = {p["id"]: p["name"] for p in case.places}
    return {
        "outcome": end["outcome"], "meaning": MEANING[end["outcome"]],
        "in_room": room, "final": end, "lies": b.lies(case),
        "charges": [{"id": c.id, "name": c.short, "states": c.states, "before": c.start,
                     "in_room": room["points"][c.id], "final": end["points"][c.id],
                     "strength": b.strength(case, c.id), "why": why.get(c.id, ""),
                     "said": [l.model_dump(include={"turn", "words", "effect"}) for l in b.said(c.id)]}
                    for c in case.charges],
        "checks": [{"place": name[c.place], "ask": c.ask, "answer": c.answer, "result": c.result, "about": c.charge}
                   for c in b.checks],
        "clashes": [x.model_dump(include={"earlier", "now", "why", "turn"}) for x in b.clashes if x.open],
        "slips": [s.model_dump() for s in b.slips],
    }
