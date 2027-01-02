"""The case file as V2 reads it: the baseline's fields plus the "v2" block.

  accusation   the whole thing in one sentence
  charges      what has to be shown, each with its evidence and how strong that
               evidence is before anyone speaks (weak, medium, strong), and which
               places could speak to it
  places       who can be asked after the interview, and what each of them knows
  closing      the sentence that answers whatever nobody thought of
"""

from __future__ import annotations

from interview.case import DEFAULT_CASE_PATH, Case as BaseCase

__all__ = ["Case", "Charge", "DEFAULT_CASE_PATH"]


class Charge:
    def __init__(self, raw: dict, facts: dict[str, dict]):
        self.id: str = raw["id"]
        self.kind: str = raw["kind"]                # "act" (can be seen) or "mind" (only they know)
        self.short: str = raw["short"]
        self.states: str = raw["states"]
        self.question: str = raw["question"]        # the one thing an answer has to change to bear on this charge
        self.start: str = raw["start"]
        self.why: str = raw.get("why", "")
        self.ask: list[str] = raw["ask"]            # the places that could speak to this charge
        self.evidence = [BaseCase._line(facts[f]) for f in raw["facts"]]


class Case(BaseCase):
    def __init__(self, path: str = DEFAULT_CASE_PATH):
        super().__init__(path)
        if "v2" not in self.raw:
            raise ValueError(f"{path} has no \"v2\" block: accusation, charges, places and closing")
        v2 = self.raw["v2"]
        held = {f["id"]: f for f in self.file}      # evidence is only ever what the investigator holds
        self.accusation: str = v2["accusation"]
        self.charges = [Charge(c, held) for c in v2["charges"]]
        self.places: list[dict] = v2["places"]
        self.closing: str = v2["closing"]

    def charge(self, cid: str) -> Charge:
        return next(c for c in self.charges if c.id == cid)

    def opening(self) -> str:
        return self.raw["v2"].get("opening") or super().opening()

    def places_text(self) -> str:
        """Names only. Nobody in the room knows what they will say."""
        return "\n".join(f"- {p['id']}: {p['name']}" for p in self.places)
