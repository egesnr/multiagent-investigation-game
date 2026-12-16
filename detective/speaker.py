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


_NAME = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")


def held_names(case: Case, state: GameState, move: Move, allowed_text: str) -> set[str]:
    """Names of people or places in evidence not yet shown, that nobody has
    said in the room. Saying one would hand over a fact the file holds."""
    shown = {e.fact_id for e in state.notebook.evidence if e.shown}
    if move.disclose_fact_id:
        shown.add(move.disclose_fact_id)
    known = (allowed_text + " " + case.player_briefing() + " " + " ".join(case.policy_rules)).lower()
    names: set[str] = set()
    for f in case.investigator_facts():
        if f["id"] in shown:
            continue
        for n in _NAME.findall(f["description"] + " " + str(f["true_value"])):
            for part in n.split():
                if len(part) > 2 and part.lower() not in _COMMON and part.lower() not in known:
                    names.add(part)
    return names


_COMMON = {
    "neither", "the", "this", "that", "these", "those", "his", "her", "their", "a", "an",
    "no", "not", "nor", "and", "but", "or", "on", "in", "at", "of", "for", "with",
}


def _problems(line: str, move: Move, allowed_text: str, names: set[str] = frozenset()) -> list[str]:
    problems = []
    stray = _numbers(line) - _numbers(allowed_text)
    if stray:
        problems.append(f"it states numbers nobody has said or shown: {sorted(stray)}")
    leaked = sorted(n for n in names if re.search(rf"\b{re.escape(n)}\b", line))
    if leaked:
        problems.append(f"it names something from the file that has not been shown: {leaked}")
    if line.count("?") > 1:
        problems.append("it asks more than one question")
    if move.type != "close" and re.search(r"\b(interview is (over|concluded|finished)|that concludes|no further questions|i have (everything|all) i need|(this|the) (interview|session) (is|has) (ended|over))\b", line, re.I):
        problems.append("it ends the interview, but this move is not a close")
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
        [move.content, record_name or "", case.player_briefing(), " ".join(case.policy_rules)]
        + [f"{f['description']} {f['true_value']}" for f in facts]
        + [t["text"] for t in state.transcript]
    )
    names = held_names(case, state, move, allowed_text)
    out = llm.call_json("speaker", system, user, SpeakerOut, temperature=0.6)
    line = out.line.strip()
    problems = _problems(line, move, allowed_text, names)
    if problems:
        retry_user = user + (
            f"\n\nYour line was: {line}\nIt cannot be used because " + "; ".join(problems)
            + ". Say it again without that."
        )
        out = llm.call_json("speaker retry", system, retry_user, SpeakerOut, temperature=0.4)
        line2 = out.line.strip()
        problems2 = _problems(line2, move, allowed_text, names)
        if not any(p.startswith(("it states numbers", "it names something", "it ends the interview")) for p in problems2):
            # Too long or two questions is clumsy, not harmful: say it.
            return line2
        # A number nobody said could be invented evidence, and a held name is
        # leaked evidence. The move's own words are the safe fallback.
        return move.content.strip() or line2
    return line
