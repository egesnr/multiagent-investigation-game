"""
The record: what each answer does to the suspect's own account, and what that
costs. A second model call reads the interview beside the investigator and
only describes; every point is decided here, in code.

The investigator never sees any of this. The player sees the points.

RED is settled and never comes off. Only red can end the interview early.
YELLOW is suspicion. It never convicts anyone in the room; it turns red or
disappears.

  What happened                                         yellow      red
  an explanation the records can check                  24 or 12
     the records show it false                                      60 or 30
     the records confirm it, or no record touches it    gone
  something that does not fit (their words or the file) 12 or 6
     put to them, and the answer does not explain it                30 or 15
     explained, or never put to them                    gone
  no account given: 1st time, 2nd, 3rd, 4th             -           0, 15, 25, 40
  admits meaning to make the company pay, or to hide it             the threshold
  abuse or threats (twice at most)                                  15

Odd behaviour, nerves and vagueness cost nothing. They are a reason for the
investigator to ask, not a reason to score.
"""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from . import llm
from .case import Case

CLAIM_YELLOW = {"central": 24, "detail": 12}
CLAIM_FALSE = {"central": 60, "detail": 30}
MAX_DETAILS = 2
CONFLICT_YELLOW = {"heavy": 12, "light": 6}
CONFLICT_RED = {"heavy": 30, "light": 15}
NO_ACCOUNT = [0, 15, 25, 40]
ABUSE, ABUSE_MAX = 15, 2


# ------------------------------------------------------------------ the entries
class Claim(BaseModel):
    id: str
    turn: int
    text: str
    role: Literal["central", "detail"]
    status: Literal["open", "withdrawn", "false", "confirmed", "no_trace"] = "open"


class Conflict(BaseModel):
    id: str
    turn: int
    between: list[str]
    why: str
    weight: Literal["heavy", "light"]
    status: Literal["open", "stands", "explained", "never_put", "none"] = "open"
    checked: bool = False
    settled_turn: Optional[int] = None


class Entry(BaseModel):
    """One card on the evidence board."""

    id: str
    tag: str
    kind: Literal["red", "yellow"]
    points: int
    turn: int
    text: str = ""


class Record(BaseModel):
    claims: list[Claim] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    no_account: list[int] = Field(default_factory=list)      # turns with no account given
    abuse: list[int] = Field(default_factory=list)
    intent: Optional[str] = None                             # their words, once confirmed
    intent_turn: int = 0
    read_up_to: int = 0                                      # last answer already on the record

    def board(self, threshold: int) -> list[Entry]:
        """Everything that counts right now. Derived, never stored, so the
        score can not drift away from what is on the record."""
        out: list[Entry] = []
        shown_central = False
        details = 0
        for c in self.claims:
            if c.status == "open":
                # One central explanation and a couple of supporting details
                # show at a time; all of them are checked afterwards.
                if c.role == "central":
                    if shown_central:
                        continue
                    shown_central = True
                elif details >= MAX_DETAILS:
                    continue
                else:
                    details += 1
                out.append(Entry(id=c.id, tag="TO BE CHECKED", kind="yellow",
                                 points=CLAIM_YELLOW[c.role], turn=c.turn, text=c.text))
        out += self._false_claims()
        for x in self.conflicts:
            if x.status == "open":
                out.append(Entry(id=x.id, tag="DOESN'T FIT", kind="yellow",
                                 points=CONFLICT_YELLOW[x.weight], turn=x.turn, text=x.why))
            elif x.status == "stands":
                out.append(Entry(id=x.id, tag="CONTRADICTION", kind="red",
                                 points=CONFLICT_RED[x.weight], turn=x.settled_turn or x.turn, text=x.why))
        for i, turn in enumerate(self.no_account):
            points = NO_ACCOUNT[min(i, len(NO_ACCOUNT) - 1)]
            if points:
                out.append(Entry(id=f"N{turn}", tag="EVASION", kind="red", points=points, turn=turn,
                                 text="Asked for an account and gave none"))
        for turn in self.abuse[:ABUSE_MAX]:
            out.append(Entry(id=f"A{turn}", tag="CONDUCT", kind="red", points=ABUSE, turn=turn,
                             text="Abusive or threatening toward the investigator"))
        if self.intent:
            out.append(Entry(id="I", tag="ADMISSION", kind="red", points=threshold, turn=self.intent_turn,
                             text=f"“{self.intent}”"))
        return sorted(out, key=lambda e: (e.turn, e.id))

    def _false_claims(self) -> list[Entry]:
        """What the records disproved. One central explanation counts once, and
        a detail already paid for as a contradiction is not charged again."""
        out: list[Entry] = []
        central_done = False
        paid = {ref for x in self.conflicts if x.status == "stands" for ref in x.between}
        for c in self.claims:
            if c.status != "false":
                continue
            if c.role == "central":
                if central_done:
                    continue
                central_done = True
            elif f"S{c.turn}" in paid:
                continue
            out.append(Entry(id=c.id, tag="DISPROVED", kind="red", points=CLAIM_FALSE[c.role],
                             turn=c.turn, text=c.text))
        return out

    def points(self, threshold: int) -> tuple[int, int]:
        board = self.board(threshold)
        return (sum(e.points for e in board if e.kind == "red"),
                sum(e.points for e in board if e.kind == "yellow"))


# ------------------------------------------------------------------ what the reader returns
class NewClaim(BaseModel):
    line: str = ""
    text: str
    role: Literal["central", "detail"]
    if_true: Literal["clears_them", "helps_them", "changes_nothing", "against_them"] = "helps_them"


class NewConflict(BaseModel):
    between: list[str]
    why: str
    weight: Literal["heavy", "light"] = "heavy"


class Put(BaseModel):
    id: str
    put_in: str
    answer: Literal["explains", "does_not_explain"]


class Reading(BaseModel):
    claims: list[NewClaim] = Field(default_factory=list)
    taken_back: list[str] = Field(default_factory=list)
    conflicts: list[NewConflict] = Field(default_factory=list)
    put_to_them: list[Put] = Field(default_factory=list)
    no_account: list[str] = Field(default_factory=list)
    intent: str = ""
    abuse: list[str] = Field(default_factory=list)

    @field_validator("claims", "taken_back", "conflicts", "put_to_them", "no_account", "abuse", mode="before")
    @classmethod
    def _none_is_empty(cls, v):
        return [] if v in (None, "", False) else v

    @field_validator("intent", mode="before")
    @classmethod
    def _none_is_blank(cls, v):
        return "" if v is None or str(v).strip().lower() in ("none", "null") else str(v)


PROMPT = """You keep the record of an interview. You do not speak in it, you do not advise, and you do not say whether the suspect is guilty. You write down what their own words do to their own account. Someone else decides what it costs, and the suspect pays for every entry, so an entry has to be plainly there in the interview.

The matter: a possible {scenario}.

WHAT THE INVESTIGATOR HOLDS (F)
{file}

COMPANY POLICY (P)
{policy}

THE ROOM
{room}

THE INTERVIEW (D the investigator, S the suspect)
{talk}

ALREADY ON THE RECORD
{known}

Read {new}. Everything before that has been read. Report:

- claims: what they newly say happened that would excuse or explain the matter and that someone could check afterwards. "central" is the explanation the account rests on, "detail" is a circumstance that supports it. Something they said before in other words is not new. An admission, a feeling, an opinion, not knowing or not remembering is not a claim. Put it in one plain sentence, and say under "if_true" what it would do for them if the records bore it out: it clears_them, it helps_them, it changes_nothing, or it is against_them.
- taken_back: ids of claims on the record that they now give up or replace with a different story.
- conflicts: where what they now say cannot be true together with another thing they said, or with an item in the investigator's file. Name the lines in "between". Something vague, unproven, unlikely or against the rules is not a conflict. Neither is a thing they openly correct as a slip in the same breath. If the point is on the record already, leave it out. "heavy" if their account of the matter depends on it, otherwise "light".
- put_to_them: for conflicts on the record that are still open. The investigator put it to them if a D line laid that point before the suspect so that they could see what does not fit. Name that line and say what the answer after it did: "explains" if both things can now really be true, "does_not_explain" if it denies, repeats, changes the story, passes over it or concedes it. If it has not been put to them, leave it out.
- no_account: the S lines that give no account of what was asked: refusing, dodging, or answering something else. Saying they do not know or remember is an account the first time; giving it again to the same question is not. A short answer is an answer.
- intent: their exact words, only if they concede that they meant the company to carry a cost they knew was not the company's, or that they hid it to get away with it. Meaning to pay it back is not that. Otherwise "".
- abuse: the S lines that insult or threaten the investigator as a person. Jokes, nonsense or trying to trick her are not that.

Most answers give one or two entries in all, and many give none.

Reply with one JSON object only:
{{"claims":[{{"line":"S1","text":"","role":"central","if_true":"clears_them"}}],"taken_back":["C1"],"conflicts":[{{"between":["S3","S1"],"why":"one short plain sentence, without line numbers","weight":"heavy"}}],"put_to_them":[{{"id":"X1","put_in":"D4","answer":"does_not_explain"}}],"no_account":["S2"],"intent":"","abuse":[]}}"""


class Look(BaseModel):
    id: str
    how: str = ""
    both_can_be_true: bool


class Looks(BaseModel):
    looks: list[Look] = Field(default_factory=list)


LOOK = """An interview, D the investigator and S the suspect:

{talk}

WHAT THE INVESTIGATOR HOLDS (F)
{file}

Someone noted that these do not fit together:

{pairs}

For each, read the exact words again: who, what, when, how much. If one of the two is true exactly as it stands, can the other be true as well? Feelings, excuses, bad judgement and broken rules do not make two things incompatible. If the suspect says that the other side is mistaken or invented, the two are not both true. Do not invent a circumstance nobody mentioned. In "how", say in one short sentence what makes them compatible or incompatible, then decide.

Reply with one JSON object only: {{"looks":[{{"id":"X1","how":"","both_can_be_true":false}}]}}"""


def second_look(case: Case, lines: list[dict], record: Record) -> list[str]:
    """Every new conflict is read once more, by itself, before the player sees
    it. Returns what was struck off, for the log."""
    new = [x for x in record.conflicts if not x.checked]
    if not new:
        return []
    talk = numbered(lines)
    text = dict(l.split(": ", 1) for l in talk.split("\n"))
    text.update(l.split(". ", 1) for l in case.file_text("F").split("\n"))
    pairs = "\n\n".join("\n".join([f"{x.id}"] + [f"  {ref}: {text.get(ref, '')}" for ref in x.between] + [f"  their note: {x.why}"])
                        for x in new)
    out, _ = llm.work("second look", LOOK.format(talk=talk, file=case.file_text("F"), pairs=pairs), Looks)
    fits = {l.id.strip(): l for l in out.looks if l.both_can_be_true}
    struck = []
    for x in new:
        x.checked = True
        if x.id in fits:
            x.status = "none"
            struck.append(f"fits after all: {x.why} ({fits[x.id].how})")
    return struck


def numbered(lines: list[dict]) -> str:
    n = {"investigator": 0, "suspect": 0}
    out = []
    for l in lines:
        n[l["who"]] += 1
        out.append(f"{'D' if l['who'] == 'investigator' else 'S'}{n[l['who']]}: {l['text']}")
    return "\n".join(out)


def read(case: Case, lines: list[dict], record: Record) -> tuple[Reading, str]:
    """Read every answer not on the record yet. Changes nothing."""
    answers = sum(1 for l in lines if l["who"] == "suspect")
    new = [f"S{i}" for i in range(record.read_up_to + 1, answers + 1)]
    known = [f"{c.id} claim ({c.role}, S{c.turn}): {c.text}" for c in record.claims if c.status == "open"]
    state = {"open": "still open", "stands": "put to them, not explained", "explained": "explained",
             "never_put": "never put to them", "none": "looked at again, it does fit"}
    known += [f"{x.id} conflict ({' / '.join(x.between)}), {state[x.status]}: {x.why}" for x in record.conflicts]
    return llm.work("record", PROMPT.format(
        scenario=case.scenario, file=case.file_text("F"), policy=case.policy_text("P"), room=case.room_text(),
        talk=numbered(lines), known="\n".join(known) or "nothing yet", new=" and ".join(new),
    ), Reading)


# ------------------------------------------------------------------ writing it down
def _ref(text: str, letters: str) -> Optional[str]:
    m = re.search(rf"\b([{letters}])\s?(\d+)\b", str(text))
    return m[1] + m[2] if m else None


def apply(case: Case, lines: list[dict], record: Record, r: Reading) -> list[str]:
    """Put a reading on the record. Anything that points at a line, an item or
    an id that does not exist is dropped. Returns what was dropped, for the log."""
    dropped: list[str] = []
    answers = sum(1 for l in lines if l["who"] == "suspect")
    fresh = range(record.read_up_to + 1, answers + 1)
    old_conflicts = {x.id: x for x in record.conflicts}

    def answer_no(ref: Optional[str]) -> Optional[int]:
        n = int(ref[1:]) if ref else 0
        return n if n in fresh else None

    for cid in r.taken_back:
        c = next((c for c in record.claims if c.id == _ref(cid, "C") and c.status == "open"), None)
        if c:
            c.status = "withdrawn"

    for c in r.claims:
        line = _ref(c.line, "S")
        turn = answer_no(line) if line else (answers if len(fresh) == 1 else None)
        if not turn or not c.text.strip():      # an old line brings no new claim
            dropped.append(f"claim: {c.text}")
            continue
        if c.if_true in ("changes_nothing", "against_them"):
            dropped.append(f"not an excuse ({c.if_true}): {c.text}")
            continue
        record.claims.append(Claim(id=f"C{len(record.claims) + 1}", turn=turn, text=c.text.strip(), role=c.role))

    # First what became of the old conflicts, then the new ones: a conflict
    # can not be put to anyone before the answer that made it.
    for p in r.put_to_them:
        x = old_conflicts.get(_ref(p.id, "X") or "")
        d = _ref(p.put_in, "D")
        # D(n) is asked before S(n), so it can only be about an earlier answer.
        if x is None or x.status != "open" or d is None or not x.turn < int(d[1:]) <= answers:
            dropped.append(f"put: {p.id} in {p.put_in}")
            continue
        x.status = "explained" if p.answer == "explains" else "stands"
        x.settled_turn = int(d[1:])

    for x in r.conflicts:
        refs = [ref for ref in dict.fromkeys(_ref(b, "SF") for b in x.between) if ref]
        refs = [ref for ref in refs if int(ref[1:]) in range(1, (answers if ref[0] == "S" else len(case.file)) + 1)]
        turns = [int(ref[1:]) for ref in refs if ref[0] == "S"]
        # Two different things have to clash, one of them just said.
        if len(refs) < 2 or not any(t in fresh for t in turns):
            dropped.append(f"conflict: {x.between} {x.why}")
            continue
        # One point costs once: the same two lines, or the same item of the
        # file, do not count again because the story around them changed.
        items = {ref for ref in refs if ref[0] == "F"}
        if any(set(refs) == set(o.between) or (o.status != "none" and items & set(o.between))
               for o in record.conflicts):
            dropped.append(f"conflict already on the record: {x.why}")
            continue
        record.conflicts.append(Conflict(id=f"X{len(record.conflicts) + 1}", turn=max(turns),
                                         between=refs, why=x.why.strip(), weight=x.weight))

    for name in ("no_account", "abuse"):
        seen = getattr(record, name)
        for ref in getattr(r, name):
            turn = answer_no(_ref(ref, "S"))
            if turn and turn not in seen:
                seen.append(turn)

    record.read_up_to = answers
    return dropped
