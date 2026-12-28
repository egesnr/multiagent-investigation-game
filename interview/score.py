"""
The scorer. The only other model call in the game. It reads each answer after
it is given, says what it did, and code turns that into points. The
investigator never sees any of it.

RED is settled and never comes off; 80 ends the game. YELLOW is suspicion: it
turns red or comes off.

  an explanation the records can check     20 yellow   60 red if the records prove it false
  two things that cannot both be true      10 yellow   25 red once she put it to them and it stayed unexplained
  admits the act or a broken rule                      20 red   (10 for each one after the first)
  admits meaning to keep it or to hide it              80 red
  refuses to answer                                    15 red
  abuse or threats                                     15 red
"""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from . import llm
from .case import Case

Kind = Literal["claim", "contradiction", "admission", "intent", "refusal", "abuse"]
TAGS = {"claim": "TO BE CHECKED", "contradiction": "DOESN'T FIT", "admission": "ADMISSION", "intent": "ADMISSION",
        "refusal": "EVASION", "abuse": "CONDUCT"}
YELLOW = {"claim": 20, "contradiction": 10}
RED = {"claim": 60, "contradiction": 25, "admission": 20, "refusal": 15, "abuse": 15}
NEXT_ADMISSION = 10
MAX_OPEN_CLAIMS = 2           # shown and charged at a time, so detail costs nobody the game


class Entry(BaseModel):
    id: str
    kind: Kind
    turn: int
    words: str                          # theirs, exactly
    against: str = ""                   # the earlier answer (S) or file item (F) it clashes with
    why: str
    state: Literal["yellow", "red", "off"]


class Board(BaseModel):
    entries: list[Entry] = Field(default_factory=list)
    read_up_to: int = 0

    def cards(self, threshold: int) -> list[dict]:
        """What counts right now, with its points."""
        out, admissions, claims, broken = [], 0, 0, False
        for e in self.entries:
            if e.state == "off":
                continue
            if e.state == "yellow":
                if e.kind == "claim":
                    claims += 1
                    if claims > MAX_OPEN_CLAIMS:
                        continue
                points, tag = YELLOW[e.kind], TAGS[e.kind]
            elif e.kind == "intent":
                points, tag = threshold, TAGS[e.kind]
            elif e.kind == "admission":
                points, tag = (NEXT_ADMISSION if admissions else RED[e.kind]), TAGS[e.kind]
                admissions += 1
            elif e.kind == "claim":
                if broken:              # one false story is one lie, however many parts it had
                    continue
                points, tag, broken = RED[e.kind], "DISPROVED", True
            else:
                points, tag = RED[e.kind], "CONTRADICTION" if e.kind == "contradiction" else TAGS[e.kind]
            out.append({"id": e.id, "tag": tag, "kind": e.state, "points": points, "turn": e.turn, "text": e.why})
        return out

    def points(self, threshold: int) -> tuple[int, int]:
        cards = self.cards(threshold)
        return (sum(c["points"] for c in cards if c["kind"] == "red"),
                sum(c["points"] for c in cards if c["kind"] == "yellow"))


# ------------------------------------------------------------------ after each answer
class Found(BaseModel):
    kind: Kind
    words: str
    against: str = ""
    why: str


class OpenPoint(BaseModel):
    id: str
    now: Literal["not_raised", "explained", "unexplained", "stands", "taken_back"]


class Reading(BaseModel):
    open_points: list[OpenPoint] = Field(default_factory=list)
    found: list[Found] = Field(default_factory=list)

    @field_validator("open_points", "found", mode="before")
    @classmethod
    def _none(cls, v):
        return v or []


READ = """You score an interview about a possible {scenario}. You do not take part in it. D is the investigator, S the suspect.

WHAT THE INVESTIGATOR HOLDS (F)
{file}

COMPANY POLICY
{policy}

THE INTERVIEW
{talk}

ALREADY ON THE BOARD
{board}

Read {new} against everything before it.

"open_points": for each contradiction on the board marked open: did the investigator say in {asked} what does not fit, and what did {new} do about it? "explained" if both things can now be true, "unexplained" if she raised it and they cannot, "not_raised" if she did not raise it. For each claim marked open: "taken_back" if {new} openly gives it up, otherwise "stands".

"found": what {new} newly does. Most answers do one thing or nothing. Each needs "words", copied exactly from {new}, and "why", one plain sentence for the player.
- "contradiction": it cannot be true together with an earlier S line or an F item. Give that line in "against". Odd, unlikely or unproven is not a contradiction. Neither is saying that a record is wrong and why, which is a claim, or openly giving up something they said before, which is an admission.
- "claim": a new explanation that would excuse them and that records or other people could confirm or refute.
- "admission": they concede in so many words that they did what is being investigated, that they broke a rule, or that something they told the investigator was untrue.
- "intent": they say they meant to keep it, or kept quiet so that nobody would find out. Having meant to put it right and not done so is an admission, not this.
- "refusal": they were asked something and will not answer. Not knowing or not remembering is an answer.
- "abuse": they insult or threaten the investigator.
Something already on the board is not new.

Reply with one JSON object only:
{{"open_points":[{{"id":"E1","now":"not_raised"}}],"found":[{{"kind":"claim","words":"","against":"","why":""}}]}}"""


def numbered(lines: list[dict]) -> str:
    n = {"investigator": 0, "suspect": 0}
    out = []
    for l in lines:
        n[l["who"]] += 1
        out.append(f"{'D' if l['who'] == 'investigator' else 'S'}{n[l['who']]}: {l['text']}")
    return "\n".join(out)


def _plain(text: str) -> str:
    return " ".join(re.sub(r"[^\w ]", " ", text.lower()).split())


def read(case: Case, lines: list[dict], board: Board) -> tuple[Board, list[str], str]:
    """The board after the answers not read yet, what was dropped, and the model."""
    said = [l["text"] for l in lines if l["who"] == "suspect"]
    fresh = range(board.read_up_to + 1, len(said) + 1)
    new = " and ".join(f"S{i}" for i in fresh)
    state = {"yellow": "open", "red": "settled", "off": "explained or taken back"}
    known = "\n".join(f"{e.id} {e.kind}, {state[e.state]}: {e.why}" for e in board.entries) or "nothing yet"
    r, model = llm.work("scorer", READ.format(
        scenario=case.scenario, file=case.file_text("F"), policy=case.policy_text(), talk=numbered(lines),
        board=known, new=new, asked=new.replace("S", "D")), Reading)

    out, dropped = board.model_copy(deep=True), []
    for p in r.open_points:
        for e in out.entries:
            if e.id != p.id or e.state != "yellow":
                continue
            if e.kind == "contradiction" and p.now in ("explained", "unexplained"):
                e.state = "off" if p.now == "explained" else "red"
            elif e.kind == "claim" and p.now == "taken_back":
                e.state = "off"
    for f in r.found:
        turn = next((i for i in fresh if _plain(f.words) and _plain(f.words) in _plain(said[i - 1])), None)
        ref = re.search(r"[SF]\d+", f.against)
        if turn is None or (f.kind == "contradiction" and (not ref or ref[0] == f"S{turn}")):
            dropped.append(f"{f.kind}: {f.words} / {f.against} / {f.why}")
            continue
        out.entries.append(Entry(id=f"E{len(out.entries) + 1}", kind=f.kind, turn=turn, words=f.words,
                                 against=ref[0] if ref else "", why=f.why,
                                 state="yellow" if f.kind in YELLOW else "red"))
    out.read_up_to = len(said)
    return out, dropped, model


# ------------------------------------------------------------------ after the last answer
class Checked(BaseModel):
    id: str
    record: str = ""
    basis: str = ""
    result: Literal["false", "true", "no_record"]


class Final(BaseModel):
    claims: list[Checked] = Field(default_factory=list)
    conceded: bool = False


class Story(BaseModel):
    reasoning: str = ""
    aftermath: str = ""


FINAL = """An interview about a possible {scenario} is over and the records have come in. D is the investigator, S the suspect.

THE INTERVIEW
{talk}

WHAT THE RECORDS SHOW (R)
{records}

CLAIMS TO CHECK
{claims}

- "claims": for each, name the record that decides it, say in one short sentence what it shows ("basis"), then "false" if the claim cannot be true beside that record, "true" if the record shows it, "no_record" if the records leave room for it. Unlikely is not false.
- "conceded": taking the interview as a whole, did the suspect end up conceding that they did what is being investigated, or that they broke a rule?

Reply with one JSON object only:
{{"claims":[{{"id":"E1","record":"R1","basis":"","result":"no_record"}}],"conceded":false}}"""

STORY = """The interview below is over and its outcome is decided. Write how it ends, for the person who was interviewed.

{talk}

WHAT COUNTED AGAINST THEM
{board}

THE OUTCOME: {outcome}. {meaning}

- "reasoning": two or three sentences on why it came out this way. Mention only what is above.
- "aftermath": two or three sentences on what happens to them next.
Plain words, second person, in the language the suspect spoke. No points or scores.

Reply with one JSON object only: {{"reasoning":"","aftermath":""}}"""

MEANING = {
    "CAUGHT": "Intentional fraud is established.",
    "POLICY_VIOLATION_ONLY": "Rules were broken, but intent to defraud is not established.",
    "NOT_PROVEN": "Their account held. No finding of misconduct.",
}


def finish(case: Case, lines: list[dict], board: Board, decided_in_room: bool) -> dict:
    """Open the records, settle every yellow entry, name the ending."""
    red_room, yellow_room = board.points(case.threshold)
    open_claims = [e for e in board.entries if e.kind == "claim" and e.state == "yellow"]
    f, _ = llm.work("records", FINAL.format(
        scenario=case.scenario, talk=numbered(lines), records=case.records_text(),
        claims="\n".join(f"{e.id}: {e.why} (\"{e.words}\")" for e in open_claims) or "none"), Final)
    results = {c.id: c for c in f.claims if c.id in {e.id for e in open_claims}}
    for e in board.entries:
        if e.state != "yellow":
            continue
        c = results.get(e.id)
        # What was decided in the room stays as it was; false needs a record behind it.
        proven = c and c.result == "false" and re.search(r"R\d+", c.record) and not decided_in_room
        e.state = "red" if proven else "off"
    cards = board.cards(case.threshold)
    red, _ = board.points(case.threshold)
    if red >= case.threshold:
        outcome = "CAUGHT"
    elif f.conceded or red:
        outcome = "POLICY_VIOLATION_ONLY"
    else:
        outcome = "NOT_PROVEN"
    try:
        story, _ = llm.work("aftermath", STORY.format(
            talk=numbered(lines), board="\n".join(f"- {c['tag'].lower()}: {c['text']}" for c in cards) or "- nothing",
            outcome=outcome.replace("_", " "), meaning=case.raw.get("outcome_rules", {}).get(outcome.lower(), MEANING[outcome])), Story)
    except llm.ModelUnavailable:
        story = Story()                 # the verdict stands without its epilogue
    status = {"false": "disproved", "true": "confirmed", "no_record": "inconclusive"}
    charged = {c["id"]: c["points"] for c in cards}
    return {
        "outcome": outcome, "decided_in_room": decided_in_room,
        "reasoning": story.reasoning, "aftermath": story.aftermath,
        "interview_score": red_room + yellow_room, "red_in_room": red_room, "yellow_in_room": yellow_room,
        "verification_score_delta": red - red_room - yellow_room, "final_score": red, "threshold": case.threshold,
        "findings": [{k: c[k] for k in ("tag", "text", "turn", "points")} for c in cards],
        "verifications": [{"claim": e.why, "status": status[results[e.id].result], "basis": results[e.id].basis,
                           "points": charged.get(e.id, 0)} for e in open_claims if e.id in results],
    }
