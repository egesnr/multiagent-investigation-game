"""
The case plan, written once before the interview.

A plan is the same for every game of a case, so it is cached next to the case
file and reused: every game starts from the same considered plan, and the
first question carries no planning delay. Delete the .plan.json file (or set
DETECTIVE_REPLAN=1) to write a new one.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from . import llm
from .case import Case
from .prompts import planner_messages
from .state import EvidenceItem, Notebook, PlanOut


def _plan_path(case: Case) -> Path:
    # DETECTIVE_PLAN_TAG keeps plans written by different models apart
    # (restaurant_case.plan.<tag>.json), so a test on one provider does not
    # overwrite the plan another one uses.
    tag = os.environ.get("DETECTIVE_PLAN_TAG", "").strip()
    return Path(case.path).with_suffix(f".plan.{tag}.json" if tag else ".plan.json")


def _case_hash(case: Case) -> str:
    """Only what the planner reads: a change to the player's briefing or to a
    fact the investigator cannot see does not call for a new plan."""
    planner_inputs = {
        "persona": case.persona,
        "facts": sorted(case.investigator_facts(), key=lambda f: f["id"]),
        "policy": case.policy_rules,
        "records": case.records,
        "outcome_rules": case.outcome_rules,
        "opening": case.opening_question(),
    }
    return hashlib.sha256(json.dumps(planner_inputs, sort_keys=True).encode()).hexdigest()[:16]


def _sanitize(case: Case, plan: PlanOut) -> PlanOut:
    """Keep only evidence the investigator actually holds, and make sure every
    fact they hold has an entry (held by default)."""
    visible = case.investigator_fact_ids()
    seen: set[str] = set()
    evidence: list[EvidenceItem] = []
    for e in plan.evidence:
        if e.fact_id in visible and e.fact_id not in seen:
            seen.add(e.fact_id)
            evidence.append(EvidenceItem(fact_id=e.fact_id, plan=e.plan))
    for fid in sorted(visible - seen):
        evidence.append(EvidenceItem(fact_id=fid, plan="Hold until their account of this topic is on record."))
    plan.evidence = evidence
    if not plan.topics:
        raise ValueError("plan has no topics")
    return plan


def load_or_make_plan(case: Case) -> PlanOut:
    path = _plan_path(case)
    h = _case_hash(case)
    if path.exists() and os.environ.get("DETECTIVE_REPLAN") != "1":
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached.get("case_hash") == h:
                return PlanOut.model_validate(cached["plan"])
        except (OSError, ValueError):
            pass
    system, user = planner_messages(case)
    plan = llm.call_json("planner", system, user, PlanOut, strong=True, temperature=0.4)
    plan = _sanitize(case, plan)
    path.write_text(
        json.dumps({"case_hash": h, "model": llm.STRONG_MODEL, "plan": plan.model_dump()},
                   indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return plan


def notebook_from_plan(plan: PlanOut) -> Notebook:
    return Notebook(
        hypotheses=list(plan.hypotheses),
        elements=list(plan.elements),
        topics=list(plan.topics),
        evidence=list(plan.evidence),
        next_intention=plan.strategy,
    )
