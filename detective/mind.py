"""
The investigator's mind: one strong call per turn that reads the answer,
rewrites the notebook and chooses the next move.

The code around it does three things the prompt alone cannot guarantee:
grounds every quote (scoring.apply_reading), refuses a move that would show
a fact the file does not hold or one already shown, and keeps the evidence
ledger, the challenge state and the refusal warnings itself.
"""

from __future__ import annotations

from . import llm
from .case import Case
from .prompts import mind_messages
from .state import GameState, MindOut, Move


def think(case: Case, state: GameState) -> MindOut:
    system, user = mind_messages(case, state)
    return llm.call_json("mind", system, user, MindOut, strong=True, temperature=0.3)


def update_notebook(state: GameState, out: MindOut) -> None:
    nb = state.notebook
    if out.hypotheses:
        nb.hypotheses = out.hypotheses
    if out.elements:
        nb.elements = out.elements
    if out.topics:
        nb.topics = out.topics
    nb.next_intention = out.next_intention or nb.next_intention


def sanitize_move(case: Case, state: GameState, move: Move) -> tuple[Move, list[str]]:
    """Make the chosen move legal. A move that cannot be played as chosen is
    downgraded to a probe on the same topic rather than dropped, so the turn
    always has something sensible to say."""
    notes: list[str] = []
    nb = state.notebook
    shown = {e.fact_id for e in nb.evidence if e.shown}
    visible = case.investigator_fact_ids()

    if move.type == "disclose":
        fid = move.disclose_fact_id
        if not fid or fid not in visible:
            notes.append(f"disclose dropped: {fid!r} is not a known fact")
            move.type, move.disclose_fact_id = "probe", None
        elif fid in shown:
            notes.append(f"disclose dropped: {fid} was already shown")
            move.type, move.disclose_fact_id = "probe", None
    else:
        move.disclose_fact_id = None

    if move.type == "challenge":
        open_ids = {i.id for i in nb.inconsistencies if i.status in ("open", "challenged")}
        if move.challenge_id not in open_ids:
            notes.append(f"challenge dropped: {move.challenge_id!r} is not an open conflict")
            move.type, move.challenge_id = "probe", None
    else:
        move.challenge_id = None

    if move.mention_record_id and move.mention_record_id not in case.record_ids():
        notes.append(f"record mention dropped: {move.mention_record_id!r}")
        move.mention_record_id = None

    # Ending early is allowed only when the interview has run its course, when
    # they have refused three material questions (nothing more will come), or
    # when their account has been read back and confirmed.
    remaining = state.max_questions - state.question_count
    refused = len({r.subject for r in nb.refusals if r.material})
    read_back_done = any(t.move.get("type") == "read_back" for t in state.turns)
    if (move.type == "close" and state.question_count < 6 and remaining > 1
            and refused < 3 and not (read_back_done and state.question_count >= 4)):
        notes.append("close too early: turned into a read-back")
        move.type = "read_back"
        # The words were written for a goodbye; a read-back needs its own.
        move.content = "Sum up, in their own words, what they have told you so far, and ask whether that is accurate."
    return move, notes


def commit_move(state: GameState, move: Move) -> None:
    """Record what the move does to the evidence ledger and the notebook, once
    it is certain to be spoken."""
    nb = state.notebook
    turn = state.question_count
    if move.type == "disclose" and move.disclose_fact_id:
        for e in nb.evidence:
            if e.fact_id == move.disclose_fact_id:
                e.shown, e.shown_turn = True, turn
    if move.type == "challenge" and move.challenge_id:
        for i in nb.inconsistencies:
            if i.id == move.challenge_id and i.status == "open":
                i.status = "challenged"
    if move.type == "consequence" and move.topic and move.topic not in nb.warned_subjects:
        nb.warned_subjects.append(move.topic)
    if move.mention_record_id and move.mention_record_id not in nb.records_mentioned:
        nb.records_mentioned.append(move.mention_record_id)
