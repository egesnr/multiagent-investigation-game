"""
V2 behind the page that is there now, until the page knows V2's two readings.

The page draws one bar with a red part and a yellow part. Red stands for where
the player is now, yellow for how much further it goes if their account turns
out to be a lie. The bar is a picture of the five steps, not a score. V2's own
numbers travel along untouched under "now" and "potential" for the new page.
"""

from __future__ import annotations

from .engine import Game

BAR = {1: 0, 2: 20, 3: 45, 4: 65, 5: 100}
TAG = {"supports": "AGAINST YOU", "admits": "ADMISSION", "disputes": "TO BE CHECKED"}


class PageGame(Game):
    def _bar(self, r: dict) -> tuple[int, int]:
        red = BAR[r["now"]["step"]]
        return red, max(0, BAR[r["potential"]["step"]] - red)

    def _cards(self) -> list[dict]:
        cards = [{"id": l.id, "tag": TAG[l.effect], "kind": "yellow" if l.effect == "disputes" else "red",
                  "points": 0, "turn": l.turn, "text": l.words} for l in self.board.lines if l.live]
        cards += [{"id": c.id, "tag": "DOESN'T FIT", "kind": "yellow", "points": 0, "turn": c.turn,
                   "text": f"{c.earlier} / {c.now}"} for c in self.board.clashes if c.open]
        cards += [{"id": f"X{i}", "tag": "CONDUCT" if s.kind == "abuse" else "EVASION", "kind": "red", "points": 0,
                   "turn": s.turn, "text": s.kind} for i, s in enumerate(self.board.slips)]
        return sorted(cards, key=lambda c: c["turn"])

    def turn(self, answer: str) -> dict:
        r = super().turn(answer)
        red, yellow = self._bar(r)
        cards = self._cards()
        return {**r, "blocked": False, "score": red + yellow, "red": red, "yellow": yellow,
                "threshold": self.case.threshold, "decided_in_room": r["now"]["step"] == 5, "board": cards,
                "findings": [c for c in cards if c["turn"] == r["question_count"]]}

    def resolve(self) -> dict:
        v = super().resolve()
        room, end = BAR[v["in_room"]["step"]], BAR[v["final"]["step"]]
        status = {"refuted": "disproved", "confirmed": "confirmed"}
        return {**v, "decided_in_room": v["in_room"]["step"] == 5,
                "reasoning": " ".join([v["meaning"]] + [c["why"] for c in v["charges"] if c["why"]]), "aftermath": "",
                "interview_score": room, "red_in_room": room, "yellow_in_room": 0, "verification_score_delta": end - room,
                "final_score": end, "threshold": self.case.threshold,
                "findings": [{k: c[k] for k in ("tag", "text", "turn", "points")} for c in self._cards()],
                "verifications": [{"claim": c["ask"], "status": status.get(c["result"], "inconclusive"),
                                   "basis": f"{c['place']}: {c['answer'] or 'could not say'}", "points": 0}
                                  for c in v["checks"]]}
