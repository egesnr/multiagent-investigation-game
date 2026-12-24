"""
The investigator's mind: one strong call per turn that reads the answer,
rewrites the notebook and chooses the next move.

The code around it does three things the prompt alone cannot guarantee:
grounds every quote (scoring.apply_reading), refuses a move that would show
a fact the file does not hold or one already shown, and keeps the evidence
ledger, the challenge state and the refusal warnings itself.
"""

from __future__ import annotations

from . import llm, scoring
from .case import Case
from .prompts import mind_messages, second_reading_messages, state_of_mind_messages
from .state import GameState, MindOut, Move, SecondReadingOut, StateOfMindOut


def think(case: Case, state: GameState) -> MindOut:
    system, user = mind_messages(case, state)
    return llm.call_json("mind", system, user, MindOut, strong=True, temperature=0.3)


def rethink_move(case: Case, state: GameState, move: Move, problems: list[str]) -> Move:
    """The chosen move could not be put into words that may be said, so the
    move is what is wrong. Choose another; the reading already stands."""
    note = (f"\n\nYou have already read this answer. You then chose this move: {move.model_dump_json()}\n"
            "It could not be said, because " + "; ".join(problems) + ". Choose a different move that avoids that. "
            "To put a fact from the file to them, the move must be a disclose of that fact.")
    system, user = mind_messages(case, state, note)
    return sanitize_move(case, state, llm.call_json("mind (new move)", system, user, MindOut, strong=True).move)[0]


def read_state_of_mind(case: Case, state: GameState) -> StateOfMindOut:
    """An independent reading of what they have conceded about their own mind,
    over the whole conversation. A part whose quote was never said is reset."""
    system, user = state_of_mind_messages(case, state)
    out = llm.call_json("state of mind", system, user, StateOfMindOut, strong=True, temperature=0.1)
    answers = [t["text"] for t in state.transcript if t["role"] == "suspect"]

    def said(quote: str) -> bool:
        return any(scoring.quote_in(quote, a) for a in answers)

    if out.knowing_conduct == "conceded" and not said(out.knowing_quote):
        out.knowing_conduct = "not_addressed"
    if out.who_was_to_bear_it == "the_company" and not said(out.bear_quote):
        out.who_was_to_bear_it = "not_addressed"
    if out.concealed_to_escape_it == "conceded" and not said(out.concealed_quote):
        out.concealed_to_escape_it = "not_addressed"

    # Each concession that would decide the game alone must be read the same
    # way by a second reader who starts from the words, not from the finding.
    if out.who_was_to_bear_it == "the_company" and not _stands(
            case, state, out.bear_quote,
            "at the time, they meant the company to end up bearing what was theirs to bear"):
        out.who_was_to_bear_it = "not_addressed"
    if out.concealed_to_escape_it == "conceded" and not _stands(
            case, state, out.concealed_quote,
            "they kept it from the company in order to avoid what would follow if it were known, "
            "such as having to pay, return or give something up"):
        out.concealed_to_escape_it = "not_addressed"
    return out


def _stands(case: Case, state: GameState, quote: str, meaning: str) -> bool:
    system, user = second_reading_messages(case, state, quote, meaning)
    out = llm.call_json("second reading", system, user, SecondReadingOut, strong=True, temperature=0.1)
    return out.verdict == "conveyed"


def intent_quote(som: StateOfMindOut) -> str:
    """The words that concede intent, or empty. Intent is conceded when they
    meant the company to bear it, or hid it to escape bearing it themselves."""
    if som.who_was_to_bear_it == "the_company":
        return som.bear_quote
    if som.concealed_to_escape_it == "conceded":
        return som.concealed_quote
    return ""


def confirm_intent(case: Case, state: GameState, out: MindOut) -> list[str]:
    """An intent admission can decide the game on its own, so the mind's flag
    only opens the question; the independent reading settles it. If that call
    fails nothing is booked now: the review after the interview runs anyway."""
    flagged = out.reading.intent_admission
    if not flagged or state.notebook.intent_admissions:
        return []
    try:
        som = read_state_of_mind(case, state)
    except RuntimeError:
        out.reading.intent_admission = None
        return [f"intent admission left to the final review (reader unavailable): {flagged!r}"]
    if not intent_quote(som):
        out.reading.intent_admission = None
        return [f"intent admission not confirmed: {flagged!r} ({som.reason})"]
    return []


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
