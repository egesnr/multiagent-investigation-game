"""
Dana. She reads what the judge reads, sees where each charge stands, and gets
the directions that are open. She picks one and writes the question herself.

The code keeps the bad directions off the list (the same charge over and over,
a gap already asked about twice, a charge nobody has asked about while the
questions run out). Which of the good ones to take, and how, is hers.
"""

from __future__ import annotations

from pydantic import BaseModel

from interview import llm

from .board import Asked, Board, Way
from .brief import shared
from .case import Case

ASK = """You are {who}. You are interviewing an employee. In the room they answer to you.

{shared}

{room}

WHAT YOU ARE HERE FOR
In {total} questions, find out as much as you can about three things: whether they did it, what it was for, and what they knew. Their answer may be a lie, and it may not be.
Never claim evidence you do not have, or words they did not say. {time}

THE INTERVIEW SO FAR
{talk}

WHERE IT STANDS
{board}

HOW YOU WORK
- Get them to commit before you show what does not fit. A vague story cannot be pressed and cannot be checked.
- What can be asked afterwards will be settled without you. Spend your questions where only they can tell you.
- Every question starts from what they just said, or from something they said before. They must be able to hear that you listened.
- To press is to put two things side by side that do not sit well together: their words and the file, or their words and what anyone would have done. Never ask for what they have already told you.
- To cross over is to take their story as true for a moment and ask what follows from it about something else: suppose it went the way they say, what did they see, know or do then?

OPEN TO YOU NOW
{ways}

Choose one direction and write the question.
"choice": its letter.
"before": which of your own questions so far (D) comes closest to the one you have in mind, and what they answered to it. If they have answered it, that is not your question any more: start from the answer instead.
"lever": what you are using, in a few words. For pressing, the two things that do not sit well together.
"question": what you say. One question about one thing, one to three short sentences, only the words you speak, in the language of their last answer, and as formal with them as before. D and S numbers are for you, never say them.

Reply with one JSON object only: {{"choice":"A","before":"","lever":"","question":""}}"""

CLOSE = """You are {who}. You have just interviewed an employee.

{shared}

THE INTERVIEW
{talk}

The questions are used up. This is the last thing you say, and they will not get to answer it. Ask nothing. In one to three short sentences, tell them what you make of it, and that what they told you will now be checked. Never claim evidence you do not have, or words they did not say. Only the words you speak, in the language of their last answer."""


class Move(BaseModel):
    choice: str = ""
    before: str = ""
    lever: str = ""
    question: str


def board_text(case: Case, board: Board) -> str:
    out = []
    for c in case.charges:
        rows = [f"{c.id} ({c.states}) Now {board.strength(case, c.id)}."]
        for l in board.said(c.id):
            rows.append(f"  They said (S{l.turn}): \"{l.words}\"")
        if not board.said(c.id):
            rows.append("  Nothing said about it yet.")
        story = board.stories.get(c.id)
        if story and board.disputed(c.id):
            rows.append("  Their account holds for now." + (f" Weakest spot: {story.missing}." if story.missing else "") if story.holds
                        else f"  Their account is not enough yet. Missing: {story.missing or 'it does not hang together'}.")
        if board.shown(case, c.id):
            rows.append("  This one is shown.")
        elif board.disputed(c.id) and board.shown(case, c.id, potential=True):
            names = {p["id"]: p["name"] for p in case.places}
            who = sorted({names[x.place] for x in board.checks if x.charge == c.id})
            rows.append(f"  If it is a lie, this will show it afterwards: {', '.join(who) or 'the records'}.")
        else:
            rows.append("  Nothing that can be checked afterwards will settle it. Only they can.")
        out.append("\n".join(rows))
    for x in board.clashes:
        if x.open:
            out.append(f"Cannot both be true: \"{x.earlier}\" and \"{x.now}\".")
    return "\n".join(out)


def way_text(case: Case, w: Way) -> str:
    name = {c.id: c.short.lower() for c in case.charges}
    if w.kind == "missing":
        return f"{w.letter}. {name[w.target]}: get what their account is missing" + (f" ({w.about})" if w.about else "")
    if w.kind == "press":
        return f"{w.letter}. {name[w.target]}: press what they said about it" + (f" (weakest spot: {w.about})" if w.about else "")
    if w.kind == "bridge":
        return f"{w.letter}. cross over from their account of \"{name[w.source]}\" to \"{name[w.target]}\""
    if w.kind == "open":
        return f"{w.letter}. {name[w.target]}: open it yourself, from the file"
    if w.kind == "answer":
        return f"{w.letter}. {name[w.target]}: tell them what speaks for it, and ask if there is anybody or anything that would show otherwise"
    return f"{w.letter}. \"{w.about}\": find out what that has to do with any of this"


def ask(case: Case, lines: list[dict], board: Board, ways: list[Way], number: int, total: int) -> tuple[Move, Way, str]:
    """Her next question, the direction it takes, and the model."""
    from .judge import numbered

    time = f"You are about to ask question {number} of {total}." if number < total else \
        f"You are about to ask question {total}, the last one."
    move = way = None
    for _ in range(2):
        prompt = ASK.format(who=case.persona.split(":", 1)[0], shared=shared(case), room=case.room_text(), total=total,
                            time=time, talk=numbered(lines), board=board_text(case, board),
                            ways="\n".join(way_text(case, w) for w in ways))
        move, model = llm.talk_work("dana", prompt, Move)
        way = next((w for w in ways if w.letter == move.choice.strip()[:1].upper()), None)
        # She may only press with two things in hand. Without them, the other ways are left.
        if way and way.kind == "press" and not move.lever.strip() and any(w.kind != "press" for w in ways):
            ways = [w for w in ways if w.kind != "press"]
            continue
        break
    move.question = " ".join(move.question.split())
    return move, way or ways[0], model


def close(case: Case, lines: list[dict]) -> tuple[str, str]:
    from .judge import numbered

    text, model = llm.chat("closing", [{"role": "user", "content": CLOSE.format(
        who=case.persona.split(":", 1)[0], shared=shared(case), talk=numbered(lines))}])
    return " ".join(text.split()).strip("\"“”"), model
