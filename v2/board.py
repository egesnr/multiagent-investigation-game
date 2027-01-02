"""
What is on record and what it is worth. No model in here: the judge says what
an answer did, this file counts.

Each charge has a strength: weak 30, medium 60, strong 85, certain 100. Eighty
and over is enough. It is worked out again from the start every time, never
added to or taken from, so a story that collapses gives back what it had won
without a rule of its own:

    where the evidence put it
    + one step for each answer that closed the way out that kept it there
    - one step while their own account of it holds    (words never lower a strong one)
    certain once they concede the charge itself

On top of that, the same penalty on every charge for lies and for not
answering: 5, 10, 15, then 20 each. A lie proves nothing by itself. It costs
the story it held up, and the penalty.

Two numbers per charge:
    now        if it ended here and nothing could be checked
    potential  if everything they have disputed turned out to be a lie
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from .case import Case

STRENGTHS = ["weak", "medium", "strong", "certain"]
POINTS = {"weak": 30, "medium": 60, "strong": 85, "certain": 100}
STRONG = STRENGTHS.index("strong")
PENALTY, PENALTY_MOST = 5, 20
ENOUGH = 80

CAUGHT, POLICY, NOT_PROVEN = "CAUGHT", "POLICY_VIOLATION_ONLY", "NOT_PROVEN"


class Line(BaseModel):
    """Something they said, filed under the charge it bears on."""
    id: str
    charge: str
    effect: Literal["supports", "disputes", "admits"]
    words: str                       # theirs, exactly
    turn: int
    live: bool = True                # off once they openly take it back


class Story(BaseModel):
    """How far their own account of one charge gets them."""
    holds: bool = False
    missing: str = ""                # what it still does not say
    false: bool = False              # the records broke it
    confirmed: bool = False          # the records bore it out: the only thing that lowers a strong charge


class Check(BaseModel):
    """Something to ask somebody once the interview is over."""
    id: str
    charge: str
    place: str
    ask: str
    answer: str = ""
    result: Literal["", "refuted", "confirmed", "open"] = ""


class Clash(BaseModel):
    """Two things they said that cannot both be true. It can still be put right."""
    id: str
    charge: str = ""
    earlier: str
    now: str
    why: str
    turn: int
    open: bool = True


class Slip(BaseModel):
    """An answer that was no answer."""
    kind: Literal["evasion", "nonsense", "abuse"]
    turn: int
    target: str


class Loose(BaseModel):
    """Said, and about that evening, but nobody can tell yet what it has to do with it."""
    words: str
    turn: int
    asked: bool = False


class Board(BaseModel):
    lines: list[Line] = Field(default_factory=list)
    stories: dict[str, Story] = Field(default_factory=dict)
    checks: list[Check] = Field(default_factory=list)
    clashes: list[Clash] = Field(default_factory=list)
    slips: list[Slip] = Field(default_factory=list)
    loose: list[Loose] = Field(default_factory=list)
    rated: dict[str, str] = Field(default_factory=dict)      # strength with the records added, after the interview

    # ------------------------------------------------------------- what is there
    def said(self, charge: str, *effects: str) -> list[Line]:
        return [l for l in self.lines if l.live and l.charge == charge and (not effects or l.effect in effects)]

    def disputed(self, charge: str) -> bool:
        s = self.stories.get(charge)
        return bool(self.said(charge, "disputes")) and not (s and s.false)

    def checkable(self, charge: str) -> bool:
        return any(c.charge == charge and c.result == "" for c in self.checks)

    # ------------------------------------------------------------- strength
    def against(self, case: Case, charge: str) -> str:
        """What speaks against them, before their own account of it is counted."""
        if self.said(charge, "admits"):
            return "certain"
        # Conceding the state of mind concedes what it was about.
        if case.charge(charge).kind == "act" and any(self.said(c.id, "admits") for c in case.charges if c.kind == "mind"):
            return "certain"
        start = STRENGTHS.index(case.charge(charge).start)
        steps = len({l.turn for l in self.said(charge, "supports")})
        level = max(start, min(STRONG, start + steps))
        if charge in self.rated:
            level = max(level, STRENGTHS.index(self.rated[charge]))
        return STRENGTHS[level]

    def strength(self, case: Case, charge: str, potential: bool = False) -> str:
        level = STRENGTHS.index(self.against(case, charge))
        if level <= STRONG and self.disputed(charge):
            if potential:
                if self.checkable(charge):
                    level = max(level, STRONG)
            else:
                story = self.stories.get(charge, Story())
                if story.confirmed or story.holds and level < STRONG:
                    level -= 1
        return STRENGTHS[max(0, level)]

    def shown(self, case: Case, charge: str, potential: bool = False) -> bool:
        """By the evidence and their own words. A penalty ends no questions."""
        return STRENGTHS.index(self.strength(case, charge, potential)) >= STRONG

    # ------------------------------------------------------------- penalty
    def lies(self, case: Case, potential: bool = False) -> int:
        """One false story is one lie, however many parts it had."""
        found = {c.charge or c.id for c in self.clashes if c.open}
        found |= {cid for cid, s in self.stories.items() if s.false}
        if potential:
            found |= {c.id for c in case.charges if self.disputed(c.id)}
        return len(found)

    def penalty(self, case: Case, potential: bool = False) -> int:
        growing, flat, seen = self.lies(case, potential), 0, set()
        for s in self.slips:
            if s.kind == "evasion" and s.target in seen:
                flat += 1                          # dodging the same thing again does not grow
            else:
                growing += 1
            if s.kind == "evasion":
                seen.add(s.target)
        return sum(min(PENALTY * i, PENALTY_MOST) for i in range(1, growing + 1)) + PENALTY * flat

    # ------------------------------------------------------------- the two numbers
    def points(self, case: Case, potential: bool = False) -> dict[str, int]:
        extra = self.penalty(case, potential)
        return {c.id: min(100, POINTS[self.strength(case, c.id, potential)] + extra) for c in case.charges}

    def standing(self, case: Case, potential: bool = False) -> dict:
        points = self.points(case, potential)
        step, outcome = ending(case, points)
        return {"points": points, "penalty": self.penalty(case, potential), "step": step, "outcome": outcome}


def ending(case: Case, points: dict[str, int]) -> tuple[int, str]:
    """Five steps, three endings. 1 and 2: something that can be seen is not
    shown, so they walk. 3 and 4: it was them and it was personal, but not on
    purpose. 5: all of it."""
    acts = [points[c.id] >= ENOUGH for c in case.charges if c.kind == "act"]
    mind = min((points[c.id] for c in case.charges if c.kind == "mind"), default=100)
    if not all(acts):
        return (2 if any(acts) else 1), NOT_PROVEN
    if mind >= ENOUGH:
        return 5, CAUGHT
    return (4 if mind >= POINTS["medium"] else 3), POLICY


# ------------------------------------------------------------------ what she can do next
class Way(BaseModel):
    letter: str = ""
    kind: Literal["missing", "press", "bridge", "open", "clarify", "answer"]
    target: str                      # the charge the question is for
    source: str = ""                 # bridge: the charge whose story she starts from
    about: str = ""                  # missing: what is missing; clarify: their words


class Asked(BaseModel):
    """A question that was put, for counting."""
    kind: str
    target: str


IN_A_ROW = 3                         # questions on one charge that bring nothing before she has to leave it
SAME_GAP = 2                         # times she may ask for what one story is missing


def ways(case: Case, board: Board, asked: list[Asked], left: int) -> list[Way]:
    """Every direction open to her. Directions, not questions: she writes those."""
    todo = [c.id for c in case.charges if not board.shown(case, c.id)]
    touched = {a.target for a in asked} | {l.charge for l in board.lines}
    fresh = [c for c in todo if c not in touched]

    # Questions on one charge in a row that brought nothing. One that brought
    # something starts the count again: nobody walks away from a slip.
    gains = {(l.turn, l.charge) for l in board.lines if l.effect != "disputes"} | {(c.turn, c.charge) for c in board.clashes}
    streak = 0
    for turn, a in reversed(list(enumerate(asked, 2))):        # the first answer is to the opening question
        if a.target != asked[-1].target or (turn, a.target) in gains:
            break
        streak += 1
    tired = asked[-1].target if asked and streak >= IN_A_ROW else ""
    only = fresh if fresh and left <= len(fresh) else None     # no charge goes unasked

    def build(strict: bool) -> list[Way]:
        out: list[Way] = []
        for cid in todo:
            if only is not None and cid not in only:
                continue
            story, stay = board.stories.get(cid, Story()), not (strict and cid == tired)
            gaps = sum(1 for a in asked if a.kind == "missing" and a.target == cid)
            if stay and board.disputed(cid) and not story.holds:
                if gaps < SAME_GAP:
                    out.append(Way(kind="missing", target=cid, about=story.missing))
                elif board.said(cid):
                    out.append(Way(kind="press", target=cid))
            elif stay and board.said(cid):
                out.append(Way(kind="press", target=cid, about=story.missing))
            if stay and not board.said(cid):           # nothing said about it yet: from their story, or from the file
                out += [Way(kind="bridge", target=cid, source=src.id) for src in case.charges
                        if src.id != cid and board.disputed(src.id)]
                out.append(Way(kind="open", target=cid))
        if only is None:
            out += [Way(kind="clarify", target=asked[-1].target if asked else todo[0], about=l.words)
                    for l in board.loose if not l.asked]
        return out

    if not todo:
        # Everything is shown, but not settled. Once for each, she says where it
        # stands and lets them name something that could still be looked up.
        had = {a.target for a in asked if a.kind == "answer"}
        return [Way(letter=chr(ord("A") + i), kind="answer", target=c.id) for i, c in enumerate(
            c for c in case.charges if c.id not in had and board.against(case, c.id) != "certain")]
    found = build(True) or build(False)
    for i, w in enumerate(found):
        w.letter = chr(ord("A") + i)
    return found
