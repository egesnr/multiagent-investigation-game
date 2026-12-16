"""
The case file as the detective engine reads it.

Kept separate from models.CaseFile on purpose: the old engine ignores the
fields added for this one (obtainable_records, outcome_rules), and nothing
here changes how it loads.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CASE_PATH = str(Path(__file__).resolve().parent.parent / "case_files" / "restaurant_case.json")

# Facts that describe the suspect's inner state rather than anything a record
# could show. The judge never uses them to disprove a claim: a lie that no
# record can check is the player's win, not something to read off their mind.
INNER_FACT_IDS_DEFAULT = ("true_reason",)


@dataclass
class Case:
    path: str
    raw: dict
    facts: dict[str, dict] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str = DEFAULT_CASE_PATH) -> "Case":
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        facts = {f["id"]: f for f in raw.get("facts", [])}
        return cls(path=path, raw=raw, facts=facts)

    # --- simple fields -------------------------------------------------
    @property
    def persona(self) -> str:
        return self.raw.get("persona", "")

    @property
    def persona_name(self) -> str:
        return self.persona.split(",", 1)[0].strip()

    @property
    def scenario_type(self) -> str:
        return self.raw.get("scenario_type", "")

    @property
    def threshold(self) -> int:
        return int(self.raw.get("arrest_threshold", 80))

    @property
    def policy_rules(self) -> list[str]:
        return list(self.raw.get("policy_rules", []))

    @property
    def records(self) -> list[dict]:
        return list(self.raw.get("obtainable_records", []))

    @property
    def outcome_rules(self) -> dict:
        return dict(self.raw.get("outcome_rules", {}))

    @property
    def inner_fact_ids(self) -> set[str]:
        return set(self.raw.get("inner_fact_ids", INNER_FACT_IDS_DEFAULT))

    # --- fact views ----------------------------------------------------
    def investigator_facts(self) -> list[dict]:
        return [f for f in self.facts.values() if "investigator_start" in f.get("visible_to", [])]

    def investigator_fact_ids(self) -> set[str]:
        return {f["id"] for f in self.investigator_facts()}

    def suspect_facts(self) -> list[dict]:
        return [f for f in self.facts.values() if "suspect" in f.get("visible_to", [])]

    def verifiable_facts(self) -> list[dict]:
        """Everything the post-interview check may rest on: every authored fact
        about the world, hidden records included, minus the suspect's inner state."""
        return [f for f in self.facts.values() if f["id"] not in self.inner_fact_ids]

    def record_ids(self) -> set[str]:
        return {r["id"] for r in self.records}

    @staticmethod
    def fact_line(f: dict) -> str:
        return f"- [{f['id']}] {f['description']}: {f['true_value']}"

    def render_facts(self, facts: list[dict]) -> str:
        return "\n".join(self.fact_line(f) for f in facts) or "- None"

    def render_records(self) -> str:
        return "\n".join(f"- [{r['id']}] {r['name']}" for r in self.records) or "- None"

    def render_policy(self) -> str:
        return "\n".join(f"- {p}" for p in self.policy_rules) or "- None"

    def render_outcome_rules(self) -> str:
        rules = self.outcome_rules
        return "\n".join(f"- {k.upper()}: {v}" for k, v in rules.items()) or "- None"

    def room_description(self) -> str:
        objects = self.raw.get("room_objects", [])
        people = self.raw.get("present_people", [])
        return (
            "Objects in the room: " + ("; ".join(objects) or "none") + "\n"
            "People in the room: " + ("; ".join(people) or "none")
        )

    def opening_question(self) -> str:
        amount = next(
            (f["true_value"] for f in self.investigator_facts()
             if str(f.get("true_value", "")).strip().startswith("$")),
            None,
        )
        if amount:
            return (
                "Walk me through this expense from the beginning. "
                f"I want you to explain the {amount} transaction."
            )
        return f"Walk me through what happened in this {self.scenario_type} review."

    def player_briefing(self) -> str:
        """What the player (or a simulated player) knows, in second person."""
        lines = [self.raw.get("player_situation", "")]
        for t in self.raw.get("player_timeline", []):
            lines.append(f"- {t['when']}: {t['what']}")
        for d in self.raw.get("player_details", []):
            lines.append(f"- {d['title']}: {d.get('full') or d.get('text')}")
        lines.append("Company rules:")
        for r in self.raw.get("player_rules", []):
            lines.append(f"- {r.get('full') or r.get('text')}")
        for c in self.raw.get("player_conduct", []):
            lines.append(f"- {c.get('full') or c.get('text')}")
        return "\n".join(l.replace("**", "") for l in lines if l)
