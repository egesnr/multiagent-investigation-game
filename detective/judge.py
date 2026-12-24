"""
What happens after the suspect leaves the room.

1. The records check (strong model): every material defense the suspect
   committed to is checked against the authored world, minus the suspect's
   inner state. Disproved needs a named fact; anything else is inconclusive.
2. The state-of-mind review (strong model): what they conceded about their
   own mind, read once more over the whole conversation.
3. The ending (code): scoring.settle turns the checks into points, and
   scoring.outcome applies the three ending rules.
4. The aftermath (fast model), written for the ending already decided.
"""

from __future__ import annotations

from . import llm, scoring
from .case import Case
from .mind import intent_quote, read_state_of_mind
from .prompts import narrative_messages, verify_messages
from .state import Finding, GameState, NarrativeOut, Verification, VerifyOut


# The duty is to answer a repeated inquiry, so one or two answers are too few.
MIN_QUESTIONS_FOR_NO_ACCOUNT = 3


def check_records(case: Case, state: GameState) -> list[Verification]:
    live = [c for c in state.notebook.commitments if not c.withdrawn]
    has_defense = any(c.role == "central_defense" for c in live)
    claims = [
        {"commitment_id": c.id, "quote": c.quote, "topic": c.topic, "role": c.role}
        for c in live
        if c.material and (c.role == "central_defense" or (c.role == "defense_detail" and has_defense))
    ]
    if not claims:
        return []
    system, user = verify_messages(case, state, claims)
    out = llm.call_json("records check", system, user, VerifyOut, strong=True, temperature=0.1)
    valid_facts = {f["id"] for f in case.verifiable_facts()}
    known = {c["commitment_id"] for c in claims}
    checked: list[Verification] = []
    for v in out.verifications:
        if v.commitment_id not in known:
            continue
        v.fact_ids = [f for f in v.fact_ids if f in valid_facts]
        if v.status in ("disproved", "confirmed") and not v.fact_ids:
            # A verdict with no record behind it is not a verdict.
            v.status = "inconclusive"
        if v.status == "withdrawn":
            next(c for c in live if c.id == v.commitment_id).withdrawn = True
        checked.append(v)
    return checked


def settle_intent(state: GameState, findings: list[Finding], quote: str) -> list[Finding]:
    """The whole conversation has the last word on intent, both ways: an
    admission missed in the room is added, one it does not support comes off."""
    kept = [f for f in findings if f.subject != "intent"]
    booked = [f for f in findings if f.subject == "intent"]
    if not quote:
        return kept
    return kept + (booked or [Finding(
        turn=state.question_count, tag="ADMISSION", points=scoring.INTENT_ADMISSION, locked=True,
        text=f"Admitted intent: \"{quote}\"", subject="intent",
    )])


def resolve(case: Case, state: GameState) -> dict:
    interview_score = scoring.score(state)
    verifications = check_records(case, state)
    final_findings, summary = scoring.settle(state, verifications)
    som = read_state_of_mind(case, state)
    final_findings = settle_intent(state, final_findings, intent_quote(som))
    if not som.gave_an_account and state.question_count >= MIN_QUESTIONS_FOR_NO_ACCOUNT:
        short = case.threshold - sum(f.points for f in final_findings)
        if short > 0:
            final_findings.append(Finding(
                turn=state.question_count, tag="EVASION", points=short, locked=True,
                text="Never gave an account of the matter in the whole interview", subject="no-account"))
    final_score = sum(f.points for f in final_findings)

    admitted = som.knowing_conduct == "conceded"
    admission_quote = som.knowing_quote if admitted else ""
    central_disproved = any(f.subject == "disproved:central" for f in final_findings)
    contradiction_stood = any(
        i.status == "stands" and i.material for i in state.notebook.inconsistencies
    )
    refused = any(r.material for r in state.notebook.refusals)
    ending = scoring.outcome(
        case, final_score,
        knowing_spend_admitted=admitted,
        central_disproved=central_disproved,
        contradiction_stood=contradiction_stood,
        refused=refused,
    )

    findings_view = [f.model_dump(include={"turn", "tag", "text", "points"}) for f in final_findings]
    system, user = narrative_messages(case, state, ending, final_score, findings_view, summary)
    try:
        narrative = llm.call_json("aftermath", system, user, NarrativeOut, temperature=0.4)
    except RuntimeError:
        narrative = NarrativeOut(confidence="moderate", reasoning="", aftermath="")

    return {
        "outcome": ending,
        "decided_in_room": state.decided_in_room,
        "aftermath": narrative.aftermath,
        "reasoning": narrative.reasoning,
        "confidence": narrative.confidence,
        "interview_score": interview_score,
        "verification_score_delta": final_score - interview_score,
        "final_score": final_score,
        "threshold": case.threshold,
        "findings": findings_view,
        "verifications": summary,
        "ending_inputs": {
            "knowing_spend_admitted": admitted,
            "admission_quote": admission_quote,
            "state_of_mind": som.model_dump(),
            "central_disproved": central_disproved,
            "contradiction_stood": contradiction_stood,
            "refused": refused,
        },
    }
