"""
The investigator's voice. It turns the mind's move into one spoken line.

The speaker is given only the facts already shown plus the one this move
discloses. The move's wording comes from the mind, which knows everything, so
every line is then read by a separate reviewer that does hold the full file
and says what the line would give away. The code acts on that reading; it
never looks for particular words.
"""

from __future__ import annotations

from . import llm
from .case import Case
from .prompts import line_review_messages, speaker_messages
from .state import GameState, LineReviewOut, Move, SpeakerOut

ATTEMPTS = 3
MAX_WORDS = 30
MAX_WORDS_READ_BACK = 65


def allowed_facts(case: Case, state: GameState, move: Move) -> list[dict]:
    ids = [e.fact_id for e in state.notebook.evidence if e.shown]
    if move.disclose_fact_id and move.disclose_fact_id not in ids:
        ids.append(move.disclose_fact_id)
    return [case.facts[i] for i in ids if i in case.facts]


def review(case: Case, state: GameState, move: Move, line: str, allowed: list[dict],
           record_name: str | None) -> tuple[list[str], list[str]]:
    """(harmful, clumsy) problems with a line. A harmful line is never said; a
    clumsy one is said if nothing better comes."""
    allowed_ids = {f["id"] for f in allowed}
    held = [f for f in case.investigator_facts() if f["id"] not in allowed_ids]
    harmful: list[str] = []
    clumsy: list[str] = []
    try:
        system, user = line_review_messages(case, state, line, allowed, held, record_name)
        out = llm.call_json("line review", system, user, LineReviewOut, temperature=0.0)
        held_ids = {f["id"] for f in held}
        revealed = [i for i in out.reveals_fact_ids if i in held_ids]
        if revealed:
            harmful.append("it gives away something from the file that has not been shown: "
                           + "; ".join(case.facts[i]["description"] for i in revealed))
        if out.unsupported_assertion.strip():
            harmful.append(f"it asserts something nobody has said or shown: {out.unsupported_assertion.strip()}")
        if out.ends_the_interview and move.type != "close":
            harmful.append("it ends the interview, and the interview is not ending")
        if out.separate_questions > 1:
            clumsy.append("it asks more than one thing")
    except RuntimeError:
        pass  # the speaker itself never saw the held facts; do not lose the turn
    limit = MAX_WORDS_READ_BACK if move.type == "read_back" else MAX_WORDS
    if len(line.split()) > limit:
        clumsy.append(f"it is too long ({len(line.split())} words, at most {limit})")
    return harmful, clumsy


def speak(case: Case, state: GameState, move: Move) -> tuple[str | None, list[str]]:
    """(line, problems). The line is None when no attempt could be said."""
    facts = allowed_facts(case, state, move)
    record_name = None
    if move.mention_record_id:
        record_name = next((r["name"] for r in case.records if r["id"] == move.mention_record_id), None)
    system, user = speaker_messages(case, state, move, facts, record_name)
    prompt = user
    usable: str | None = None
    problems: list[str] = []
    for attempt in range(ATTEMPTS):
        label = "speaker" if attempt == 0 else "speaker retry"
        line = llm.call_json(label, system, prompt, SpeakerOut, temperature=0.5).line.strip()
        harmful, clumsy = review(case, state, move, line, facts, record_name)
        if not harmful and not clumsy:
            return line, problems
        problems += harmful
        if not harmful:
            if usable is not None:
                return line, problems
            usable = line
        prompt = (f"{user}\n\nYou drafted: {line}\nIt cannot be said because "
                  + "; ".join(harmful + clumsy) + ". Say the move another way, without that.")
    return usable, problems
