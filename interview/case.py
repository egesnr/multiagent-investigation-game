"""The case file as the engine reads it. Any file with these fields plays:
persona, scenario_type, facts, policy_rules. Everything else is optional."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_CASE_PATH = str(Path(__file__).resolve().parent.parent / "case_files" / "restaurant_case.json")


class Case:
    def __init__(self, path: str = DEFAULT_CASE_PATH):
        self.path = path
        self.raw: dict = json.loads(Path(path).read_text(encoding="utf-8"))
        self.persona: str = self.raw["persona"]
        self.scenario: str = self.raw["scenario_type"]
        self.policy: list[str] = self.raw.get("policy_rules", [])
        self.threshold: int = int(self.raw.get("arrest_threshold", 80))
        facts = self.raw["facts"]
        # What the investigator walks in with.
        self.file = [f for f in facts if "investigator_start" in f["visible_to"]]
        # What the records can show afterwards: every fact about the world,
        # never the suspect's own reasons. A lie no record touches is a win,
        # not something to read off their mind.
        inner = set(self.raw.get("inner_fact_ids", ["true_reason"]))
        self.records = [f for f in facts if f["id"] not in inner]

    @staticmethod
    def _line(f: dict) -> str:
        value = str(f["true_value"])
        return f["description"] if value.lower() == "true" else f"{f['description']}: {value}"

    def file_text(self, mark: str = "- ") -> str:
        return "\n".join(f"{mark if mark == '- ' else f'{mark}{i}. '}{self._line(f)}" for i, f in enumerate(self.file, 1))

    def policy_text(self, mark: str = "- ") -> str:
        return "\n".join(f"{mark if mark == '- ' else f'{mark}{i}. '}{p}" for i, p in enumerate(self.policy, 1))

    def records_text(self) -> str:
        return "\n".join(f"R{i}. {self._line(f)}" for i, f in enumerate(self.records, 1))

    def room_text(self) -> str:
        things = "; ".join(self.raw.get("room_objects", [])) or "a table and chairs"
        people = "; ".join(self.raw.get("present_people", ["suspect", "investigator"]))
        return (
            f"In the room: {people}. On the table: {things}. Nothing and nobody else can be brought in, "
            "fetched or called during the interview, by either side. What the employee types is only what "
            "they say; describing an action does not make it happen."
        )

    def opening(self) -> str:
        if self.raw.get("opening"):
            return self.raw["opening"]
        amount = next((str(f["true_value"]) for f in self.file if str(f["true_value"]).startswith("$")), None)
        if amount:
            return ("Walk me through this expense from the beginning. "
                    f"I want you to explain the {amount} transaction.")
        return f"Walk me through this from the beginning. I'm looking into a possible {self.scenario}."
