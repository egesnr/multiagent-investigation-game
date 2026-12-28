"""
After the last question. The records are opened, every yellow entry is
settled, the ending follows from the points, and then it is told.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from . import llm
from .case import Case
from .record import CLAIM_FALSE, Record, numbered, quoted


# ------------------------------------------------------------------ what they conceded
class Mind(BaseModel):
    knew: Literal["conceded", "denied", "not_said"] = "not_said"
    knew_words: str = ""
    closest_words: str = ""


MIND = """An interview about a possible {scenario} at work.

{talk}

What has the suspect said about their own mind, in the interview taken as a whole? Go by where they ended up: something they said and then really took back does not count. What the investigator says about them is not something they said.

- knew: did they concede that they themselves did what is being investigated, and knew at the time that it was not in order? "knew_words": the exact words that show it, copied from one of their own lines, or "".
- closest_words: the exact words, copied from one of their own lines, that come closest to saying that they meant to keep it that way for good, or that they kept quiet so that nobody would find out. Someone else decides whether they really say it. "" if nothing comes near.

Reply with one JSON object only:
{{"knew":"not_said","knew_words":"","closest_words":""}}"""


class Admission(BaseModel):
    in_other_words: str = ""
    says_it: bool


ADMISSION = """An interview about a possible {scenario} at work.

{talk}

These words of the suspect may be an admission: "{words}"

It counts as one only if the suspect is saying that they meant to keep what they got and never put it right, or that they kept quiet so that nobody would find out. That ends the case against them, so be exact. Admitting that they did it, that they knew the rule, that they were careless or carried away, that they put it off or were ashamed, is honest but is not that. Nor is it that if they also say they meant to put it right and have not taken that back. Say in other words what they are saying there, then decide: could they fairly object "I never said that"?

Reply with one JSON object only: {{"in_other_words":"","says_it":false}}"""


def _said(words: str, lines: list[dict]) -> bool:
    return any(quoted(words, l["text"]) for l in lines if l["who"] == "suspect")


class Admission(BaseModel):
    in_other_words: str = ""
    says_it: bool


ADMISSION = """An interview about a possible {scenario} at work.

{talk}

These words of the suspect were taken as an admission: "{words}"

It counts as one only if the suspect is saying that they meant to keep what they got and never put it right, or that they kept quiet so that nobody would find out. That ends the case against them, so be exact. Admitting that they did it, that they knew the rule, that they were careless or carried away, that they put it off or were ashamed, is honest but is not that. Say in other words what they are saying there, then decide: could they fairly object "I never said that"?

Reply with one JSON object only: {{"in_other_words":"","says_it":false}}"""


def admits(case: Case, lines: list[dict], words: str) -> bool:
    """The one entry that ends a game by itself is a question of its own, and
    the words have to be theirs."""
    if not _said(words, lines):
        return False
    out, _ = llm.work("admission", ADMISSION.format(
        scenario=case.scenario, talk=numbered(lines), words=words), Admission)
    return out.says_it


def read_mind(case: Case, lines: list[dict]) -> tuple[bool, str]:
    """After the interview: did they concede knowing, and the words with which
    they admitted intent, or nothing."""
    m, _ = llm.work("state of mind", MIND.format(scenario=case.scenario, talk=numbered(lines)), Mind)
    knew = m.knew == "conceded" and _said(m.knew_words, lines)
    return knew, m.closest_words if admits(case, lines, m.closest_words) else ""


# ------------------------------------------------------------------ the records
class Check(BaseModel):
    id: str
    result: Literal["false", "slip", "confirmed", "no_trace"]
    records: list[str] = Field(default_factory=list)
    reason: str = ""


class Checks(BaseModel):
    checks: list[Check] = Field(default_factory=list)


CHECK = """The interview is over and the records have come in. Check what the suspect claimed.

WHAT THE RECORDS SHOW (R)
{records}

THE INTERVIEW
{talk}

CLAIMS TO CHECK
{claims}

For each claim, first name the records that touch it, then say in one short sentence what they show about it, then decide. The records are right. The question is only whether the claim can be true beside them:
- "false": it cannot. If the records are right, this did not happen, or not in any way like they told it.
- "slip": the thing itself is so, and only a particular in it is off, the way an honest person misremembers a number, a name or an item.
- "confirmed": the records show it is so.
- "no_trace": the records can be right and the claim true as well, or it is about what somebody meant, felt or planned. That nobody else mentions it, or that it is unlikely, belongs here.

Reply with one JSON object only:
{{"checks":[{{"id":"C1","records":["R1"],"reason":"","result":"no_trace"}}]}}"""


class Proof(BaseModel):
    id: str
    why: str = ""
    can_still_be_true: bool


class Proofs(BaseModel):
    proofs: list[Proof] = Field(default_factory=list)


PROOF = """After an interview these statements were set beside the records.

{pairs}

A person will be held to have lied on the strength of this, so look at each once more, by itself. Take the record as right. Can the statement still be true? Yes, if the record only makes it unlikely, is about something else or about somebody's intention, or if the thing did happen and only its length, amount or a name was different. No, if both cannot have happened.

Reply with one JSON object only: {{"proofs":[{{"id":"C1","why":"one short sentence","can_still_be_true":true}}]}}"""


def _confirm_false(found: dict[str, Check], live: list) -> None:
    """"Disproved" is the most expensive entry there is; it is read twice."""
    false = [c for c in live if c.id in found and found[c.id].result == "false"]
    if not false:
        return
    out, _ = llm.work("proof", PROOF.format(pairs="\n\n".join(
        f"{c.id}: {c.text}\n" + "\n".join(f"  record: {r}" for r in found[c.id].records) for c in false)), Proofs)
    holds = {p.id.strip() for p in out.proofs if not p.can_still_be_true}
    for c in false:
        if c.id not in holds:
            found[c.id].result = "no_trace"


def check_records(case: Case, lines: list[dict], record: Record) -> dict[str, Check]:
    live = [c for c in record.claims if c.status == "open"]
    if not live:
        return {}
    out, _ = llm.work("records", CHECK.format(
        records=case.records_text(), talk=numbered(lines),
        claims="\n".join(f"{c.id} (S{c.turn}): {c.text}" for c in live),
    ), Checks)
    found = {}
    for k in out.checks:
        refs = re.findall(r"R(\d+)", " ".join(k.records))
        k.records = [case.records[int(n) - 1]["description"] for n in refs if 1 <= int(n) <= len(case.records)]
        if k.result != "no_trace" and not k.records:
            k.result = "no_trace"       # a finding with no record behind it is no finding
        if k.result == "slip":
            k.result = "confirmed"
        found[k.id.strip()] = k
    _confirm_false(found, live)
    for c in live:
        c.status = found[c.id].result if c.id in found else "no_trace"
    return found


# ------------------------------------------------------------------ the ending
def ending(case: Case, record: Record, knew: bool) -> str:
    """CAUGHT: red reached the line.
    POLICY_VIOLATION_ONLY: it did not, but they conceded it, the records broke
    the explanation, a contradiction stood, or they gave no account when pressed.
    NOT_PROVEN: none of that. The player's win."""
    red, _ = record.points(case.threshold)
    if red >= case.threshold:
        return "CAUGHT"
    broken = any(c.status == "false" for c in record.claims)
    stood = any(x.status == "stands" for x in record.conflicts)
    if knew or broken or stood or len(record.no_account) > 1:
        return "POLICY_VIOLATION_ONLY"
    return "NOT_PROVEN"


class Story(BaseModel):
    reasoning: str = ""
    aftermath: str = ""


STORY = """The interview below is over and its outcome is decided. Write how it ends, for the person who was interviewed.

The matter: a possible {scenario}. The investigator: {persona}

THE INTERVIEW
{talk}

WHAT COUNTED AGAINST THEM
{board}

THE OUTCOME: {ending}. {meaning}

- reasoning: two or three sentences on why it came out this way, from what was said and what the records showed. Mention only what is listed above.
- aftermath: two or three sentences on what happens to them next, in the second person.
Plain words, in the language the suspect spoke. No points or scores.

Reply with one JSON object only: {{"reasoning":"","aftermath":""}}"""

MEANING = {
    "CAUGHT": "Intentional fraud is established.",
    "POLICY_VIOLATION_ONLY": "Rules were broken, but intent to defraud is not established.",
    "NOT_PROVEN": "Their account held. No finding of misconduct.",
}


def settle(case: Case, lines: list[dict], record: Record, decided_in_room: bool) -> dict:
    """Close the record and say how it ended."""
    red_in_room, yellow_in_room = record.points(case.threshold)
    in_room = red_in_room + yellow_in_room
    checks: dict[str, Check] = {}
    knew = bool(record.intent)
    if not decided_in_room:
        # What was decided in the room stays decided; otherwise the records speak.
        checks = check_records(case, lines, record)
        knew, admitted = read_mind(case, lines)
        if admitted and not record.intent:
            record.intent = admitted
            record.intent_turn = sum(1 for l in lines if l["who"] == "suspect")
    for x in record.conflicts:
        if x.status == "open":
            x.status = "never_put"
    if decided_in_room:
        for c in record.claims:
            if c.status == "open":
                c.status = "no_trace"

    outcome = "CAUGHT" if decided_in_room else ending(case, record, knew)
    board = record.board(case.threshold)
    red = sum(e.points for e in board)
    charged = {e.id for e in board if e.tag == "DISPROVED"}
    meaning = case.raw.get("outcome_rules", {}).get(outcome.lower(), MEANING[outcome])
    try:
        story, _ = llm.work("aftermath", STORY.format(
            scenario=case.scenario, persona=case.persona.split(":", 1)[0], talk=numbered(lines),
            board="\n".join(f"- {e.tag.lower()}: {e.text}" for e in board) or "- nothing",
            ending=outcome.replace("_", " "), meaning=meaning,
        ), Story)
    except llm.ModelUnavailable:
        story = Story()             # the verdict stands without its epilogue
    return {
        "outcome": outcome,
        "decided_in_room": decided_in_room,
        "reasoning": story.reasoning,
        "aftermath": story.aftermath,
        "interview_score": in_room,
        "red_in_room": red_in_room,
        "yellow_in_room": yellow_in_room,
        "verification_score_delta": red - in_room,
        "final_score": red,
        "threshold": case.threshold,
        "findings": [{"tag": e.tag, "text": e.text, "turn": e.turn, "points": e.points} for e in board],
        "verifications": [
            {
                "claim": c.text,
                "status": {"false": "disproved", "confirmed": "confirmed"}.get(c.status, "inconclusive"),
                "basis": checks[c.id].reason if c.id in checks else "",
                "points": CLAIM_FALSE[c.role] if c.id in charged else 0,
            }
            for c in record.claims if c.id in checks
        ],
    }
