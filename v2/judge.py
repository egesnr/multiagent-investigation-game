"""
The judge. Sits in the room and says nothing. After each answer he fills in one
form: what was said, which charge it bears on, whether it clashes with what
they said before, and whether their own account of it is good enough.

He gives no points and no advice, and he does not know what really happened.
The code checks that every quote is really theirs and does the counting.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from interview import llm

from .board import Board, Check, Clash, Line, Loose, Slip, Story
from .brief import shared
from .case import Case


class Said(BaseModel):
    charge: str
    words: str
    because: str = ""
    effect: Literal["supports", "disputes", "admits"]
    left: str = ""
    new: bool = True


class Against(BaseModel):
    earlier: str
    now: str
    charge: str = ""
    why: str = ""


class Account(BaseModel):
    charge: str
    saw: str = ""
    told: bool = False
    fits: bool = True
    steady: bool = True
    turns_on: str = ""
    missing: str = ""
    place: str = "none"
    ask: str = ""

    @property
    def holds(self) -> bool:
        return self.told and self.fits and self.steady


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

"said": go through the charges one by one ({charge_ids}). Each has its own question above. Ask only this: if the words in {new} are true, do they say something about THAT question that was not known before? If it takes a thought of your own to get there ("so then they must also have..."), it does not: leave that charge out. Most answers bear on one charge, or on none. List what says something about a charge even when it does not move it, such as having been there or having paid: that is what "left" is for.
Copy the words exactly. Words about the same charge that belong together stay together in one quote. The same words may go under two charges only if they answer both questions by themselves.
- "because": in a few words, what they change about this question.
- "effect": "disputes" if the charge is less likely when it is true. A guess or a flat denial is a dispute too. "supports" if it closes the way out that kept the charge as low as it is, so that it goes up a step. For a charge now weak: forgetting or not noticing would no longer do. For a charge now medium: no single event is left that could account for the evidence. If one innocent explanation goes and another is still open, it is not this. It has to be something they give away about what happened, and it counts even where the file already hinted at it. Not remembering, having no proof, guessing, or sounding unlikely gives nothing away. "admits" only if they concede the whole charge as it is written above, amount included. Meaning to put it right later does not undo that.
- "left": only for "supports" on a charge now medium: the innocent explanation of THIS charge that they could still give without taking these words back, their own story about it included, in a few words. "none" if there is none. Otherwise "".
- "new": false if they only repeat what is already on record.

"loose": words about that evening that do not change the answer to any charge yet, but may turn out to matter. Small talk is not this.

"taken_back": ids of lines on record (L) that {new} openly gives up, such as "I lied about that". What they openly give up is never a clash. Changing the story without saying so is a clash, not this.
"settled": ids of open clashes (C) that {new} clears up, so that both things can now be true or one is openly given up.
"clashes": something in {new} that cannot be true together with something S said earlier. Copy both, exactly. First try to imagine an evening on which both are true; if there is one, it is not a clash. Something that does not fit the file is not a clash, it is a dispute. Becoming more precise is not a clash.

"accounts": for each charge that {new} disputes, and each charge with a dispute on record that {new} touches: take everything they have said about it so far, as one account, and hold it against the evidence for that charge.
Answer three questions about the account. You do not have to believe it, and it does not have to be likely.
- "saw": copy the words, from any of their answers, in which they tell what they saw or did that their explanation of the evidence starts from. What somebody did in front of them, who was there, what they handed over. It has to be a piece of how it went wrong, not only their own side of it: what they say they did instead ("I only...", "I never...") shows nothing of what the others did. "" if there is no such piece.
- "told": true if "saw" holds something. "Maybe" or "I think" makes no difference: nobody can know what happened out of their sight, so there they may guess. Only for a charge that is weak an ordinary reason counts as told too: they forgot, they did not notice, they did not look.
- "fits": if it had happened that way, would the evidence still look exactly as it does?
- "steady": does it hang together, with no part of it against another?
- "place": who on the list could show whether the heart of this account is true: {places}. Not a side detail. What they noticed, forgot, felt or meant is only in their head, and what passed between strangers leaves no trace: then "none". Saying that somebody cannot be asked does not take the others off the list.
- "ask": what to ask there, as one short question. Otherwise "".
- "turns_on": now what only S can say. Records and other people are dealt with above, leave them out. Take one thing about this account that S must know from being there: what they saw, read, did, were told or thought. Write two answers S could give, and what each does to the account: "S says ... -> ...; S says ... -> ...". One of them has to hurt it. If S could shrug it off, or both leave the account as it is, take another thing.
- "missing": that one thing, in a few words, as something S would know. Also when the account is good enough.

Write "turns_on", "missing", "why" and "ask" in English. Most answers fill only one or two of these lists. Reply with one JSON object only:
{{"answered":true,"conduct":"fine","said":[{{"charge":"","words":"","because":"","effect":"disputes","left":"","new":true}}],"loose":[],"taken_back":[],"settled":[],"clashes":[{{"earlier":"","now":"","charge":"","why":""}}],"accounts":[{{"charge":"","saw":"","told":false,"fits":true,"steady":true,"place":"none","ask":"","turns_on":"","missing":""}}]}}"""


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
    """Is this really theirs? Punctuation, "..." between two pieces and a slip
    of a letter in copying are forgiven. Another word is not."""
    pieces = [plain(p) for p in re.split(r"\.\.\.|…", words)]
    pieces = [p for p in pieces if p]
    return bool(pieces) and all(p in plain(text) or _copied(p.split(), plain(text).split()) for p in pieces)


def _copied(piece: list[str], text: list[str]) -> bool:
    def same(a: str, b: str) -> bool:
        return a == b or (len(a) > 4 and SequenceMatcher(None, a, b).ratio() >= 0.85)

    return any(all(same(a, b) for a, b in zip(piece, text[i:])) for i in range(len(text) - len(piece) + 1))


def on_record(case: Case, board: Board) -> str:
    out = []
    for c in case.charges:
        rows = [f"  {l.id} (S{l.turn}) {l.effect}: \"{l.words}\"" for l in board.said(c.id)]
        out.append(f"{c.id}, now {board.against(case, c.id)}:" + ("\n" + "\n".join(rows) if rows else " nothing said"))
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

    useful, given = False, {}
    standing = {a.charge for a in form.accounts if a.holds and a.charge in ids and board.disputed(a.charge)
                and a.charge in board.stories and board.stories[a.charge].holds}   # it stood before, and still does
    for s in form.said:
        if s.charge not in ids or not quoted(s.words, answer):
            dropped.append(f"{s.charge} {s.effect}: {s.words}")
            continue
        useful = True
        given.setdefault(s.charge, set()).add(s.effect)
        # A medium charge goes up only when nothing innocent is left to explain
        # it. An account of it that still holds is something innocent.
        if s.effect == "supports" and b.against(case, s.charge) == "medium":
            left = s.left if plain(s.left) not in ("", "none") else "their own account holds" if s.charge in standing else ""
            if left:
                dropped.append(f"{s.charge} supports, but still open ({left}): {s.words}")
                continue
        before = [l for l in b.said(s.charge, s.effect)]
        if before and not s.new or any(plain(l.words) == plain(s.words) for l in before):
            continue                               # "said before" only if something like it is on record
        b.lines.append(Line(id=f"L{len(b.lines) + 1}", charge=s.charge, effect=s.effect, words=s.words, turn=turn))
    for words in form.loose:
        useful = useful or quoted(words, answer)
        if quoted(words, answer) and not any(plain(words) in plain(l.words) for l in b.lines + b.loose if l.turn == turn):
            b.loose.append(Loose(words=words, turn=turn))

    # A clash needs two quotes, one old and one new, both really theirs.
    dead = [l.words for l in b.lines if not l.live]
    for c in form.clashes:
        if any(quoted(c.earlier, w) or quoted(w, c.earlier) for w in dead):
            continue                               # given up in the open: nothing left to clash with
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
        # An answer that only gives something away cannot be what makes their account good enough.
        gave = "disputes" not in given.get(a.charge, {"disputes"})
        was = a.charge in board.stories and board.stories[a.charge].holds
        holds = a.holds and not tangled and (was or not gave)
        b.stories[a.charge] = Story(holds=holds, missing=a.missing)
        if a.place in case.charge(a.charge).ask and a.ask.strip():
            if not any(x.charge == a.charge and x.place == a.place for x in b.checks):
                b.checks.append(Check(id=f"K{len(b.checks) + 1}", charge=a.charge, place=a.place, ask=a.ask.strip()))
    # Closing a way out takes away what the account of it stood on. It has to say more to stand again.
    for cid in ids:
        fresh = {l.effect for l in b.lines if l.turn == turn and l.charge == cid}
        if cid in b.stories and fresh & {"supports", "admits"} and "disputes" not in fresh:
            b.stories[cid].holds = False
            b.stories[cid].missing = b.stories[cid].missing or "how that goes with what they have just said"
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
