"""
What happens after the suspect leaves the room.

1. The records check (strong model): every material defense the suspect
   committed to is checked against the authored world, minus the suspect's
   inner state. Disproved needs a named fact; anything else is inconclusive.
2. The ending (code): scoring.settle turns the checks into points, and
   scoring.outcome applies the three ending rules.
3. The aftermath (fast model), written for the ending already decided.
"""

from __future__ import annotations

from . import llm, scoring
from .case import Case
from .prompts import admission_messages, narrative_messages, verify_messages
from .state import AdmissionOut, GameState, NarrativeOut, Verification, VerifyOut


def check_records(case: Case, state: GameState) -> list[Verification]:
    has_defense = any(c.role == "central_defense" for c in state.notebook.commitments)
    claims = [
        {"commitment_id": c.id, "quote": c.quote, "topic": c.topic, "role": c.role}
        for c in state.notebook.commitments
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
        checked.append(v)
    return checked


def knowing_spend_admitted(case: Case, state: GameState) -> tuple[bool, str]:
    system, user = admission_messages(case, state)
    out = llm.call_json("admission check", system, user, AdmissionOut, strong=True, temperature=0.1)
    if not out.admitted:
        return False, ""
    answers = [t["text"] for t in state.transcript if t["role"] == "suspect"]
    if out.quote and any(scoring.quote_in(out.quote, a) for a in answers):
        return True, out.quote
    return False, ""


def resolve(case: Case, state: GameState) -> dict:
    interview_score = scoring.score(state)
    verifications = check_records(case, state)
    final_findings, summary = scoring.settle(state, verifications)
    final_score = sum(f.points for f in final_findings)

    admitted, admission_quote = knowing_spend_admitted(case, state)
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
            "central_disproved": central_disproved,
            "contradiction_stood": contradiction_stood,
            "refused": refused,
        },
    }
