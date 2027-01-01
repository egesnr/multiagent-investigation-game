"""
The judge. Sits in the room and says nothing. After each answer he fills in one
form: what was said, which charge it bears on, whether it clashes with what
they said before, and whether their own account of it is good enough.

He gives no points and no advice, and he does not know what really happened.
The code checks that every quote is really theirs and does the counting.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from interview import llm

from .board import Board, Check, Clash, Line, Loose, Slip, Story
from .brief import shared
from .case import Case


class Said(BaseModel):
    charge: str
    words: str
    effect: Literal["supports", "disputes", "admits"]
    new: bool = True


class Against(BaseModel):
    earlier: str
    now: str
    charge: str = ""
    why: str = ""


class Account(BaseModel):
    charge: str
    holds: bool
    missing: str = ""
    place: str = "none"
    ask: str = ""


class Form(BaseModel):
    answered: bool = True
    conduct: Literal["fine", "nonsense", "abuse"] = "fine"
    said: list[Said] = Field(default_factory=list)
    loose: list[str] = Field(default_factory=list)
    taken_back: list[str] = Field(default_factory=list)
    settled: list[str] = Field(default_factory=list)
    clashes: list[Against] = Field(default_factory=list)
    accounts: list[Account] = Field(default_factory=list)

    @field_validator("said", "loose", "taken_back", "settled", "clashes", "accounts", mode="before")
    @classmethod
    def _none(cls, v):
        return v or []


FORM = """You are the judge in the corner of an interview about a possible {scenario}. You listen and fill in a form about the last answer. You do not ask anything, you give no advice, and you do not know what really happened. D is the investigator, S the suspect.

{shared}

{room}

THE INTERVIEW
{talk}

ON RECORD SO FAR
{board}

Fill in the form about {new}, the last answer. Read it together with the question it answers: a short answer means what the question makes it mean. Only S's own words count, never words D put in the question.

"answered": did {new} give what the question asked for? "I don't know" and "I don't remember" are answers. Talking about the subject without giving what was asked is not.

"conduct": "nonsense" only for something that cannot happen in the real world, or text that means nothing in any language. Odd, unlikely or shameless is "fine". "abuse" for insults or threats aimed at D. Anger is "fine".

"said": go through the charges one by one ({charge_ids}) and ask of each: is there anything in {new} that changes the answer to it, without my adding anything? If so, copy those words exactly. Words about the same charge that belong together stay together in one quote. The same words may go under two charges, with different effects.
- "disputes": if it is true, the charge is less likely.
- "supports": it takes away an innocent explanation that was still open. Agreeing with what the file already shows is not this.
- "admits": they concede the charge itself, in so many words. Meaning to put it right later does not undo that.
- "new": false if they only repeat what is already on record.
Leave out a charge nothing was said about.

"loose": words about that evening that do not change the answer to any charge yet, but may turn out to matter. Small talk is not this.

"taken_back": ids of lines on record (L) that {new} openly gives up, such as "I lied about that". Changing the story without saying so is a clash, not this.
"settled": ids of open clashes (C) that {new} clears up, so that both things can now be true or one is openly given up.
"clashes": something in {new} that cannot be true together with something S said earlier. Copy both, exactly. First try to imagine an evening on which both are true; if there is one, it is not a clash. Something that does not fit the file is not a clash, it is a dispute. Becoming more precise is not a clash.

"accounts": for each charge that {new} disputes, and each charge with a dispute on record that {new} touches: take everything they have said about it so far, as one account, and hold it against the evidence for that charge.
- "holds": true only if all three are true. It tells what happened, not what may have happened. If it had happened that way, the evidence would still look exactly as it does. It does not clash with itself. It does not have to be likely, and you do not have to believe it. For a charge that is weak, an ordinary reason is enough.
- "missing": if it does not hold, the one thing it still does not say, in a few words. Otherwise "".
- "place": who on the list could show whether it is true: {places}. "none" if nobody could, because it only happened in their head or between strangers. Saying that somebody cannot be asked does not take the others off the list.
- "ask": what to ask there, as one short question. Otherwise "".

Write "missing", "why" and "ask" in English. Most answers fill only one or two of these lists. Reply with one JSON object only:
{{"answered":true,"conduct":"fine","said":[{{"charge":"","words":"","effect":"disputes","new":true}}],"loose":[],"taken_back":[],"settled":[],"clashes":[{{"earlier":"","now":"","charge":"","why":""}}],"accounts":[{{"charge":"","holds":false,"missing":"","place":"none","ask":""}}]}}"""


def numbered(lines: list[dict]) -> str:
    n = {"investigator": 0, "suspect": 0}
    out = []
    for l in lines:
        n[l["who"]] += 1
        out.append(f"{'D' if l['who'] == 'investigator' else 'S'}{n[l['who']]}: {l['text']}")
    return "\n".join(out)


def plain(text: str) -> str:
    return " ".join(re.sub(r"[^\w ]", " ", text.lower()).split())


def quoted(words: str, text: str) -> bool:
    """Is this really theirs? Punctuation and "..." between two pieces are forgiven."""
    pieces = [plain(p) for p in re.split(r"\.\.\.|…", words)]
    pieces = [p for p in pieces if p]
    return bool(pieces) and all(p in plain(text) for p in pieces)


def on_record(case: Case, board: Board) -> str:
    out = []
    for c in case.charges:
        rows = [f"  {l.id} (S{l.turn}) {l.effect}: \"{l.words}\"" for l in board.said(c.id)]
        out.append(f"{c.id}:" + ("\n" + "\n".join(rows) if rows else " nothing said"))
    out += [f"{x.id} open clash: \"{x.earlier}\" / \"{x.now}\"" for x in board.clashes if x.open]
    out += [f"loose: \"{l.words}\"" for l in board.loose]
    return "\n".join(out)


def listen(case: Case, lines: list[dict], board: Board, target: str) -> tuple[Board, dict, list[str], str]:
    """The board after the last answer, the form, what was thrown out, the model."""
    answers = [l["text"] for l in lines if l["who"] == "suspect"]
    turn, answer = len(answers), answers[-1]
    ids = [c.id for c in case.charges]
    form, model = llm.work("judge", FORM.format(
        scenario=case.scenario, shared=shared(case), room=case.room_text(), talk=numbered(lines),
        board=on_record(case, board), new=f"S{turn}", charge_ids=", ".join(ids),
        places=", ".join(p["id"] for p in case.places)), Form)
    after, dropped = apply(case, board, form, answers, target)
    return after, form.model_dump(), dropped, model


def apply(case: Case, board: Board, form: Form, answers: list[str], target: str) -> tuple[Board, list[str]]:
    b, dropped = board.model_copy(deep=True), []
    turn, answer = len(answers), answers[-1]
    ids = {c.id for c in case.charges}
    places = {p["id"] for p in case.places}

    if form.conduct != "fine":
        b.slips.append(Slip(kind=form.conduct, turn=turn, target=target))
        if form.conduct == "nonsense":             # nothing in it counts as said
            return b, dropped

    gone = {re.sub(r"\W", "", i).upper() for i in form.taken_back}
    for l in b.lines:
        if l.id in gone:
            l.live = False
    done = {re.sub(r"\W", "", i).upper() for i in form.settled}
    for c in b.clashes:
        if c.id in done:
            c.open = False

    useful = False
    for s in form.said:
        if s.charge not in ids or not quoted(s.words, answer):
            dropped.append(f"{s.charge} {s.effect}: {s.words}")
            continue
        useful = True
        if not s.new or any(l.live and l.charge == s.charge and l.effect == s.effect
                            and plain(l.words) == plain(s.words) for l in b.lines):
            continue
        b.lines.append(Line(id=f"L{len(b.lines) + 1}", charge=s.charge, effect=s.effect, words=s.words, turn=turn))
    for words in form.loose:
        if quoted(words, answer) and not any(plain(words) in plain(l.words) for l in b.lines + b.loose if l.turn == turn):
            b.loose.append(Loose(words=words, turn=turn))

    # A clash needs two quotes, one old and one new, both really theirs.
    for c in form.clashes:
        if not (quoted(c.now, answer) and any(quoted(c.earlier, a) for a in answers[:-1])):
            dropped.append(f"clash: {c.earlier} / {c.now}")
            continue
        if any(x.open and plain(x.earlier) == plain(c.earlier) and plain(x.now) == plain(c.now) for x in b.clashes):
            continue
        b.clashes.append(Clash(id=f"C{len(b.clashes) + 1}", charge=c.charge if c.charge in ids else "",
                               earlier=c.earlier, now=c.now, why=c.why, turn=turn))

    for a in form.accounts:
        if a.charge not in ids or not b.disputed(a.charge):
            continue
        tangled = any(x.open and x.charge == a.charge for x in b.clashes)
        b.stories[a.charge] = Story(holds=a.holds and not tangled,
                                    missing="" if a.holds and not tangled else a.missing)
        if a.place in places and a.ask.strip():
            if not any(x.charge == a.charge and x.place == a.place for x in b.checks):
                b.checks.append(Check(id=f"K{len(b.checks) + 1}", charge=a.charge, place=a.place, ask=a.ask.strip()))
    for x in b.clashes:                            # an account that clashes with itself holds nothing up
        if x.open and x.charge in b.stories:
            b.stories[x.charge].holds = False
    for cid in ids:
        if cid in b.stories and not b.said(cid, "disputes") and not b.stories[cid].false:   # all taken back
            del b.stories[cid]
            b.checks = [x for x in b.checks if x.charge != cid]

    if not form.answered and not useful and form.conduct == "fine":
        b.slips.append(Slip(kind="evasion", turn=turn, target=target))
    return b, dropped
