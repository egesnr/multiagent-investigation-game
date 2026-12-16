"""
The investigator's voice. It turns the mind's move into one spoken line.

It is given only the facts already shown to the suspect plus the one this
move discloses, so it cannot leak evidence it never sees. The code then
checks the few things a line must never do (state a number nobody said, ask
two questions, run on) and asks once more if it did.
"""

from __future__ import annotations

import re

from . import llm
from .case import Case
from .prompts import speaker_messages
from .state import GameState, Move, SpeakerOut

_NUM = re.compile(r"\$?\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").replace("$", "").rstrip(".") for n in _NUM.findall(text or "")}


def allowed_facts(case: Case, state: GameState, move: Move) -> list[dict]:
    ids = [e.fact_id for e in state.notebook.evidence if e.shown]
    if move.disclose_fact_id and move.disclose_fact_id not in ids:
        ids.append(move.disclose_fact_id)
    return [case.facts[i] for i in ids if i in case.facts]


def _problems(line: str, move: Move, allowed_text: str) -> list[str]:
    problems = []
    stray = _numbers(line) - _numbers(allowed_text)
    if stray:
        problems.append(f"it states numbers nobody has said or shown: {sorted(stray)}")
    if line.count("?") > 1:
        problems.append("it asks more than one question")
    limit = 65 if move.type == "read_back" else 30
    if len(line.split()) > limit:
        problems.append(f"it is too long ({len(line.split())} words)")
    return problems


def speak(case: Case, state: GameState, move: Move) -> str:
    facts = allowed_facts(case, state, move)
    record_name = None
    if move.mention_record_id:
        record_name = next((r["name"] for r in case.records if r["id"] == move.mention_record_id), None)
    system, user = speaker_messages(case, state, move, facts, record_name)
    allowed_text = " ".join(
        [move.content, record_name or ""]
        + [f"{f['description']} {f['true_value']}" for f in facts]
        + [t["text"] for t in state.transcript]
    )
    out = llm.call_json("speaker", system, user, SpeakerOut, temperature=0.6)
    line = out.line.strip()
    problems = _problems(line, move, allowed_text)
    if problems:
        retry_user = user + (
            f"\n\nYour line was: {line}\nIt cannot be used because " + "; ".join(problems)
            + ". Say it again without that."
        )
        out = llm.call_json("speaker retry", system, retry_user, SpeakerOut, temperature=0.4)
        line2 = out.line.strip()
        problems2 = _problems(line2, move, allowed_text)
        if not any(p.startswith("it states numbers") for p in problems2):
            # Too long or two questions is clumsy, not harmful: say it.
            return line2
        # A number nobody said could be invented evidence. The move's own
        # words are the safe fallback.
        return move.content.strip() or line2
    return line
