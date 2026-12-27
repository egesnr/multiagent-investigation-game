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
from .record import CLAIM_FALSE, Record, numbered


# ------------------------------------------------------------------ what they conceded
class Mind(BaseModel):
    knew: Literal["conceded", "denied", "not_said"] = "not_said"
    knew_words: str = ""
    who_should_pay: Literal["the_company", "themselves", "nobody_decided", "not_said"] = "not_said"
    pay_words: str = ""
    why_quiet: Literal["to_get_away_with_it", "another_reason", "was_not_quiet", "not_said"] = "not_said"
    quiet_words: str = ""

    @property
    def intent(self) -> str:
        """Their own words for it, or nothing."""
        if self.who_should_pay == "the_company":
            return self.pay_words
        return self.quiet_words if self.why_quiet == "to_get_away_with_it" else ""


MIND = """An interview about a possible {scenario} at work.

{talk}

What has the suspect said about their own mind, in the interview taken as a whole? Go by what they conveyed, not by single words, and by where they ended up: something they said and then really took back does not count. What the investigator says about them is not something they said. Three separate questions:

- knew: did they concede that at the time they knew it was not a proper charge to the company?
- who_should_pay: who did they say they meant to end up paying for it? Admitting that it was private, or that the company card was used, does not yet say this. "not_said" unless they spoke about it.
- why_quiet: what reason did they give for not telling the company? Shame, putting it off, forgetting or fear of trouble is another_reason. "not_said" unless they gave one.
For each, the exact words that show it, copied from one of their own lines, or "".

Reply with one JSON object only:
{{"knew":"not_said","knew_words":"","who_should_pay":"not_said","pay_words":"","why_quiet":"not_said","quiet_words":""}}"""


def _plain(text: str) -> str:
    return " ".join(re.sub(r"[^\w ]", " ", text.lower()).split())


def _said(words: str, lines: list[dict]) -> bool:
    w = _plain(words)
    return bool(w) and any(w in _plain(l["text"]) for l in lines if l["who"] == "suspect")


def read_mind(case: Case, lines: list[dict]) -> Mind:
    """Also used in the room, to confirm an admission before it counts."""
    m, _ = llm.work("state of mind", MIND.format(scenario=case.scenario, talk=numbered(lines)), Mind)
    if not _said(m.knew_words, lines):
        m.knew = "not_said"
    if not _said(m.pay_words, lines):
        m.who_should_pay = "not_said"
    if not _said(m.quiet_words, lines):
        m.why_quiet = "not_said"
    return m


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

For each claim:
- "false": the records rule out what the claim is about. Name the records that do. They have to show that it did not happen; that the claim is unlikely, or that nobody else mentions it, is not enough.
- "slip": the thing itself is so, and only a particular in it is off, the way an honest person misremembers a number, a name or an item.
- "confirmed": the records show it is so. Name them.
- "no_trace": the records neither show it nor rule it out. This is the right answer whenever you hesitate.
Give the reason in one short sentence.

Reply with one JSON object only:
{{"checks":[{{"id":"C1","result":"no_trace","records":["R1"],"reason":""}}]}}"""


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
        mind = read_mind(case, lines)
        knew = mind.knew == "conceded"
        if mind.intent and not record.intent:
            record.intent = mind.intent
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
