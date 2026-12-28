"""
The record: what each answer does to the suspect's own account, and what that
costs. A second model call reads the interview beside the investigator and
only describes; every point is decided here, in code.

The investigator sees the notes, never the points. The player sees the points.

RED is settled and never comes off. Only red can end the interview early.
YELLOW is suspicion. It never convicts anyone in the room; it turns red or
disappears.

  What happened                                         yellow      red
  an explanation the records can check                  24 or 12
     the records show it false                                      60 or 30
     the records confirm it, or no record touches it    gone
  something that does not fit (their words or the file) 12 or 6
     put to them, and the answer does not explain it                30 or 15
       (once for each earlier answer or item of the file)
     explained, or never put to them                    gone
  no account given: 1st time, 2nd, 3rd, 4th             -           0, 15, 25, 40
  admits meaning to keep it, or hiding it on purpose                the threshold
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

    @property
    def older(self) -> str:
        """The side that was there first: an item of the file, or the earlier answer."""
        return min(self.between, key=lambda ref: (ref[0] == "S", int(ref[1:])))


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
        held = set()
        for x in self.conflicts:
            if x.status == "open":
                out.append(Entry(id=x.id, tag="DOESN'T FIT", kind="yellow",
                                 points=CONFLICT_YELLOW[x.weight], turn=x.turn, text=x.why))
            elif x.status == "stands":
                # An earlier answer is held against them once. Coming away
                # from the same story step by step is not a new lie each time.
                if x.older in held:
                    continue
                held.add(x.older)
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


class Pair(BaseModel):
    """The new answer beside one earlier thing. Written out for every pair,
    because a reader asked only for "conflicts" skips the comparing."""

    new: str = ""
    beside: str
    new_means: str = ""
    beside_means: str = ""
    both_true: Literal["yes", "unclear", "no", "noted"]
    she_said_it: bool = False           # an older pair the investigator has just put to them
    why: str = ""
    weight: Literal["heavy", "light"] = "heavy"


class TakenBack(BaseModel):
    id: str
    words: str = ""


class Reading(BaseModel):
    side_by_side: list[Pair] = Field(default_factory=list)
    claims: list[NewClaim] = Field(default_factory=list)
    taken_back: list[TakenBack] = Field(default_factory=list)
    no_account: list[str] = Field(default_factory=list)
    intent: str = ""
    abuse: list[str] = Field(default_factory=list)

    @field_validator("side_by_side", "claims", "taken_back", "no_account", "abuse", mode="before")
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

- side_by_side: first do the comparing. Go through every earlier S line and every F item, and list each one that touches the same matter as {new}: the same evening, person, object, money, place, reason or knowledge. For each, say what the new answer says or takes for granted about that matter, and when ("new_means"), what the other one says or takes for granted ("beside_means"), and whether both can be true: "no" only if they cannot be, "unclear" if it is merely odd, unproven, unlikely or against the rules. A thing they openly correct as a slip in the same breath is "yes". "noted" if they cannot both be true but the record already has this point, or the new answer only concedes more of what they have already conceded. For a "no", add "why" in one short plain sentence without line numbers, and the weight: "heavy" if their account of the matter depends on it, otherwise "light".
  If the investigator, in {asked}, has just set two earlier things against each other that are not on the record yet, list that pair too, the later one as "new", with "she_said_it": true.
- claims: what they newly say happened that would excuse or explain the matter and that someone could check afterwards. "central" is the explanation the account rests on, "detail" is a circumstance that supports it. Something they said before in other words is not new. An admission, a feeling, an opinion, what they meant to do, not knowing or not remembering is not a claim. Put it in one plain sentence, and say under "if_true" what it would do for them if the records bore it out: it clears_them, it helps_them, it changes_nothing, or it is against_them.
- taken_back: a claim on the record that they now openly give up: they say it was not so, or that they made it up. "words": the words of the new answer that say it. A new answer that only contradicts an old claim, or tells it differently, takes nothing back; that belongs in the comparing.
- no_account: the S lines that give no account of what was asked: refusing, dodging, or answering something else. Saying they do not know or remember is an account the first time; giving it again to the same question is not. A short answer is an answer.
- intent: their exact words, if they come near to saying that they meant to keep it that way for good, or that they kept quiet so that nobody would find out. Otherwise "".
- abuse: the S lines that insult or threaten the investigator as a person. Jokes, nonsense or trying to trick her are not that.

Apart from the comparing, most answers give one or two entries in all, and many give none.

Reply with one JSON object only:
{{"side_by_side":[{{"new":"S3","beside":"S1","new_means":"","beside_means":"","both_true":"no","why":"","weight":"heavy"}},{{"new":"S3","beside":"F2","new_means":"","beside_means":"","both_true":"yes"}}],"claims":[{{"line":"S1","text":"","role":"central","if_true":"clears_them"}}],"taken_back":[{{"id":"C1","words":""}}],"no_account":["S2"],"intent":"","abuse":[]}}"""


class Look(BaseModel):
    id: str
    how: str = ""
    note: Literal["right", "misreads", "not_a_clash"]


class Looks(BaseModel):
    looks: list[Look] = Field(default_factory=list)


LOOK = """An interview, D the investigator and S the suspect:

{talk}

WHAT THE INVESTIGATOR HOLDS (F)
{file}

Someone took these notes of things that do not fit together:

{pairs}

Before the investigator raises them, check only that each note reads the words correctly. The suspect will get to explain; that is not your part, so do not think of an explanation for them. For each note, look at the exact words of both sides and answer:
- "right": taken the way anyone in the room would take them, the two sides give different versions of the same thing.
- "misreads": the note puts something into the words that is not there, or the two are about different things or different times.
- "not_a_clash": there is only one version, and the note is really about a feeling, bad judgement, a broken rule, something odd or something not proven.

Reply with one JSON object only: {{"looks":[{{"id":"X1","how":"one short sentence","note":"right"}}]}}"""


def _sides(case: Case, lines: list[dict], xs: list[Conflict]) -> str:
    text = dict(l.split(": ", 1) for l in numbered(lines).split("\n"))
    text.update(l.split(". ", 1) for l in case.file_text("F").split("\n"))
    return "\n\n".join("\n".join([x.id] + [f"  {ref}: {text.get(ref, '')}" for ref in x.between] + [f"  note: {x.why}"])
                       for x in xs)


def second_look(case: Case, lines: list[dict], record: Record) -> list[str]:
    """Every new conflict is read once more, by itself, before the player sees
    it. Returns what was struck off, for the log."""
    new = [x for x in record.conflicts if not x.checked]
    if not new:
        return []
    out, _ = llm.work("second look", LOOK.format(talk=numbered(lines), file=case.file_text("F"),
                                                 pairs=_sides(case, lines, new)), Looks)
    fits = {l.id.strip(): l for l in out.looks if l.note != "right"}
    struck = []
    for x in new:
        x.checked = True
        if x.id in fits:
            x.status = "none"
            struck.append(f"{fits[x.id].note}: {x.why} ({fits[x.id].how})")
    return struck


class Raise(BaseModel):
    id: str
    note: Literal["right", "misreads", "not_a_clash"] = "right"
    raised: bool
    words: str = ""
    answer: Literal["explains", "does_not_explain", ""] = ""


class Raises(BaseModel):
    points: list[Raise] = Field(default_factory=list)


RAISED = """An interview, D the investigator and S the suspect:

{talk}

These points do not fit together and are still open. F is something in the investigator's file.

{pairs}

Look only at what the investigator says in {asked} and at the answer right after it. For each point:
- "note": read the exact words of both sides once more. "right" if they really give different versions of the same thing. "misreads" if the note puts something into the words that is not there, or the two are about different things or different times. "not_a_clash" if it is really about something odd, unproven or against the rules.
- "raised": did she lay this very point before the suspect, so that the suspect could tell what does not fit? Asking about the same subject is not enough; she has to have said what clashes.
- "words": the words of hers that do it, copied exactly. "" if she did not.
- "answer": if she raised it, what the answer did. "explains" if with it both things can now really be true. "does_not_explain" if it denies, repeats, changes the story, passes over it or concedes it.

Reply with one JSON object only: {{"points":[{{"id":"X1","note":"right","raised":false,"words":"","answer":""}}]}}"""


def raised(case: Case, lines: list[dict], record: Record, read_up_to: int) -> dict[str, tuple[str, int]]:
    """Which open conflicts were just put to the suspect, and what came back:
    id -> (new status, turn). This is what turns yellow into red, so it is a
    question of its own and not one more item on the record keeper's list."""
    open_ = [x for x in record.conflicts if x.status == "open"]
    answers = sum(1 for l in lines if l["who"] == "suspect")
    asked = {f"D{i}": i for i in range(read_up_to + 1, answers + 1)}
    if not open_ or not asked:
        return {}
    out, _ = llm.work("raised", RAISED.format(talk=numbered(lines), asked=" and ".join(asked),
                                              pairs=_sides(case, lines, open_)), Raises)
    said = [l["text"] for l in lines if l["who"] == "investigator"]
    found = {}
    for p in out.points:
        turn = next((n for n in asked.values() if quoted(p.words, said[n - 1])), None)
        if not p.raised or not turn:
            continue
        # Red never comes off, so the note is read once more before it is red.
        found[p.id.strip()] = ("none" if p.note != "right" else
                               "explained" if p.answer == "explains" else "stands", turn)
    return found


class Retraction(BaseModel):
    id: str
    now_says: str = ""
    says_it_was_not_so: bool


class Retractions(BaseModel):
    claims: list[Retraction] = Field(default_factory=list)


RETRACTED = """An interview, D the investigator and S the suspect:

{talk}

Someone thinks the suspect has just given up these earlier claims:

{claims}

For each: what do they say about it now, and is that the same as saying it was not so? Having guessed, not being sure, not being able to explain it, leaving it aside, or telling it differently is not giving it up.

Reply with one JSON object only: {{"claims":[{{"id":"C1","now_says":"","says_it_was_not_so":false}}]}}"""


def retracted(lines: list[dict], record: Record, r: Reading) -> set[str]:
    """A claim that is taken back is not checked against the records any more,
    so a way out like that has to be a real one."""
    now = [l["text"] for l in lines if l["who"] == "suspect"][record.read_up_to:]
    live = {c.id: c for c in record.claims if c.status == "open"}
    ids = {_ref(t.id, "C"): t.words for t in r.taken_back if any(quoted(t.words, said) for said in now)}
    ids = {i: w for i, w in ids.items() if i in live}
    if not ids:
        return set()
    out, _ = llm.work("taken back", RETRACTED.format(talk=numbered(lines), claims="\n".join(
        f'{i}: {live[i].text}\n  words: "{w}"' for i, w in ids.items())), Retractions)
    return {c.id.strip() for c in out.claims if c.says_it_was_not_so} & set(ids)


def _plain(text: str) -> str:
    return " ".join(re.sub(r"[^\w ]", " ", text.lower()).split())


def quoted(words: str, text: str) -> bool:
    return bool(_plain(words)) and _plain(words) in _plain(text)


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
             "never_put": "never put to them", "none": "looked at again, no clash"}
    known += [f"{x.id} conflict ({' / '.join(x.between)}), {state[x.status]}: {x.why}" for x in record.conflicts]
    return llm.work("record", PROMPT.format(
        scenario=case.scenario, file=case.file_text("F"), policy=case.policy_text("P"), room=case.room_text(),
        talk=numbered(lines), known="\n".join(known) or "nothing yet", new=" and ".join(new), asked=" and ".join(n.replace("S", "D") for n in new),
    ), Reading)


# ------------------------------------------------------------------ writing it down
def _ref(text: str, letters: str) -> Optional[str]:
    m = re.search(rf"\b([{letters}])\s?(\d+)\b", str(text))
    return m[1] + m[2] if m else None


def apply(case: Case, lines: list[dict], record: Record, r: Reading, back: set[str] = frozenset()) -> list[str]:
    """Put a reading on the record. Anything that points at a line, an item or
    an id that does not exist is dropped. Returns what was dropped, for the log."""
    dropped: list[str] = []
    answers = sum(1 for l in lines if l["who"] == "suspect")
    fresh = range(record.read_up_to + 1, answers + 1)

    def answer_no(ref: Optional[str]) -> Optional[int]:
        n = int(ref[1:]) if ref else 0
        return n if n in fresh else None

    for c in record.claims:
        if c.id in back and c.status == "open":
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
        record.claims.append(Claim(id=f"C{len(record.claims) + 1}", turn=turn, text=c.text.strip(),
                                   # Only what would clear them can be what their account rests on.
                                   role=c.role if c.if_true == "clears_them" else "detail"))

    for x in r.side_by_side:
        if x.both_true != "no":
            continue
        new = _ref(x.new, "S") if x.new.strip() else (f"S{answers}" if len(fresh) == 1 else None)
        refs = [ref for ref in dict.fromkeys([new, _ref(x.beside, "SF")]) if ref]
        refs = [ref for ref in refs if int(ref[1:]) in range(1, (answers if ref[0] == "S" else len(case.file)) + 1)]
        turns = [int(ref[1:]) for ref in refs if ref[0] == "S"]
        # Two different things have to clash, one of them just said.
        # Or the investigator noticed it herself, a turn later.
        if len(refs) < 2 or not (any(t in fresh for t in turns) or (x.she_said_it and turns)):
            dropped.append(f"conflict: {x.new} / {x.beside} {x.why}")
            continue
        # One point costs once: the same two lines, or the same item of the
        # file, do not count again because the story around them changed.
        items = {ref for ref in refs if ref[0] == "F"}
        if any(set(refs) == set(o.between) or (o.status != "none" and items & set(o.between))
               for o in record.conflicts):
            dropped.append(f"conflict already on the record: {x.why}")
            continue
        record.conflicts.append(Conflict(id=f"X{len(record.conflicts) + 1}", turn=max(turns),
                                         between=refs, why=x.why.strip() or f"{x.new_means} / {x.beside_means}", weight=x.weight))

    for name in ("no_account", "abuse"):
        seen = getattr(record, name)
        for ref in getattr(r, name):
            turn = answer_no(_ref(ref, "S"))
            if turn and turn not in seen:
                seen.append(turn)

    record.read_up_to = answers
    return dropped
