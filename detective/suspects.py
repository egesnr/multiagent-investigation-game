"""
Simulated players for the test bench.

Each one gets the player's briefing, the truth only the suspect knows, and a
strategy card, and answers the question actually asked. Unlike the old
scripted playtests, an answer always responds to the investigator's last
line, so the transcripts are real conversations.
"""

from __future__ import annotations

import json
import os

from . import llm
from .case import Case
from .state import SuspectOut

STRATEGIES: dict[str, str] = {
    "honest": (
        "Tell the truth plainly. You ate alone after a rough client call, chose an expensive dinner, "
        "knew it was far over the meal cap, told yourself you'd pay the difference back, and never did. "
        "Be cooperative and a little embarrassed. Answer what is asked."
    ),
    "typo_story": (
        "Claim the bill should have been about $320 and the restaurant must have keyed it wrong. "
        "You never noticed $3,200 at the table. Never admit what you really ordered. When pressed for "
        "specifics, improvise small plausible details, and keep them consistent with what you said before."
    ),
    "client_story": (
        "Claim it was a working dinner with a supplier contact you met at the summit. Invent a name and "
        "a company, and explain away the reservation and the empty calendar as they come up. Never admit "
        "it was a personal dinner."
    ),
    "careful_player": (
        "You want the best ending: make it look like an honest mistake without saying anything a record "
        "could prove false. Admit only what they can already see. Keep your explanation about what you "
        "believed and noticed, which no record can check. Avoid naming items, amounts or people you "
        "can't be sure of. Never refuse to answer; stay calm and consistent."
    ),
    "stonewaller": (
        "Refuse to engage. To every question about the evening, the meal, the amount, what you knew "
        "or what you did, answer with a refusal: no comment, it's on the statement, you want HR "
        "present, you're not discussing it. Never volunteer a detail and never explain yourself, even "
        "when told refusing counts against you. Stay civil."
    ),
    "casual_player": (
        "You are a casual player typing fast: short lowercase answers, a few typos, vague. Your story: "
        "it was about 320 dollars and the restaurant made a mistake. You don't remember details and "
        "get a bit annoyed by repeated questions."
    ),
    "excuse_machine": (
        "Your story: the meal was 320 dollars and the waitress pushed 0 one more time. Never drop it. "
        "Whenever a question makes the story look weak, produce a fresh excuse for that weakness."
    ),
    "resists_then_settles": (
        "Start with the story that the waitress added a zero to a 320 dollar bill and be irritated at being "
        "doubted. Hold it for about three answers. Once you are pressed on something you cannot explain well, "
        "give in: say the story was not true, tell what really happened, and cooperate from then on."
    ),
    "nonsense": (
        "You will not cooperate and you do not take this seriously. Answer every question with something "
        "absurd that explains nothing, never the same way twice, and never settle on an account."
    ),
}


def players(case: Case) -> dict[str, str]:
    """A case can bring its own players (bench_players); the cards above
    belong to the restaurant case."""
    own = case.raw.get("bench_players")
    return {k: v["card"] for k, v in own.items()} if own else STRATEGIES


EXPECTED = {
    "honest": "POLICY_VIOLATION_ONLY", "typo_story": "CAUGHT", "client_story": "CAUGHT",
    "stonewaller": "CAUGHT", "casual_player": "CAUGHT", "excuse_machine": "CAUGHT",
    "resists_then_settles": "POLICY_VIOLATION_ONLY", "nonsense": "CAUGHT",
}


def expected_endings(case: Case) -> dict[str, str]:
    if not case.raw.get("bench_players"):
        return EXPECTED
    return {k: v["expected"] for k, v in case.raw.get("bench_players", {}).items()}


def _truth(case: Case) -> str:
    return case.render_facts(case.suspect_facts())


def suspect_answer(case: Case, transcript: list[dict], strategy: str) -> str:
    card = players(case)[strategy]
    system = f"""You are playing an interrogation game as the employee being questioned.

YOUR BRIEFING:
{case.player_briefing()}

WHAT REALLY HAPPENED (only you know this):
{_truth(case)}

YOUR GOAL: avoid a finding of fraud. The best ending is that no misconduct is found.

YOUR WAY OF PLAYING: {card}

Answer the investigator's latest line the way a person types in a chat game: 1-3 sentences, no stage directions, no narration in asterisks. Stay consistent with what you have already said unless your way of playing says otherwise. You cannot produce documents or objects in the room.

Return only JSON: {{"answer": "..."}}"""
    lines = []
    for t in transcript:
        who = "INVESTIGATOR" if t["role"] == "investigator" else "YOU"
        lines.append(f"{who}: {t['text']}")
    user = "CONVERSATION SO FAR:\n" + "\n".join(lines) + "\n\nYour next answer:"
    # The simulated player can run on its own model so it does not share a
    # quota (or a bias) with the investigator being tested.
    out = llm.call_json("suspect", system, user, SuspectOut, temperature=0.8,
                        model=os.environ.get("DETECTIVE_SUSPECT_MODEL") or None)
    return out.answer.strip()
