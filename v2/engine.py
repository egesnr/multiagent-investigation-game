"""
The game loop.

    game = Game()
    print(game.opening())
    result = game.turn("my answer")     # the judge, then the count, then Dana
    ...
    verdict = game.resolve()            # once result["ended"]

Two calls per answer, one after the other, because Dana has to know what the
judge heard. If either fails the answer is not used up: send it again.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import dana, judge, records
from .board import Asked, Board, ways
from .case import DEFAULT_CASE_PATH, Case

MAX_QUESTIONS = 8
LOG_DIR = Path(os.environ.get("INTERVIEW_LOG_DIR", "interview_logs"))
_pool = ThreadPoolExecutor(max_workers=8)


class Game:
    def __init__(self, case_path: str = DEFAULT_CASE_PATH, max_questions: int = MAX_QUESTIONS, log: bool = True):
        self.case = Case(case_path)
        self.max_questions = max_questions
        self.lines: list[dict] = []
        self.board = Board()
        self.asked: list[Asked] = []
        self.answers = 0
        self.ended = False
        self.verdict: dict | None = None
        self.turns: list[dict] = []
        self.log_path = LOG_DIR / f"v2_{time.strftime('%Y%m%d_%H%M%S')}_{id(self) & 0xffff:04x}.json" if log else None

    def opening(self) -> str:
        q = self.case.opening()
        self.lines = [{"who": "investigator", "text": q}]
        return q

    def _target(self) -> str:
        """What the last question was about. The opening one is about the first charge."""
        return self.asked[-1].target if self.asked else self.case.charges[0].id

    def turn(self, answer: str) -> dict:
        if self.ended:
            raise RuntimeError("the interview has ended")
        answer = " ".join(answer.split())
        if not answer:
            raise ValueError("an empty answer")
        started = time.perf_counter()
        lines = self.lines + [{"who": "suspect", "text": answer}]
        n = self.answers + 1
        left = self.max_questions - n                # questions she can still ask

        closing = _pool.submit(dana.close, self.case, lines) if left <= 0 else None
        board, form, dropped, judge_model = judge.listen(self.case, lines, self.board, self._target())
        heard = time.perf_counter()

        open_ways = ways(self.case, board, self.asked, left) if left > 0 else []
        move = way = None
        if open_ways:
            move, way, dana_model = dana.ask(self.case, lines, board, open_ways, n + 1, self.max_questions)
            said = move.question
        else:                                        # used up, or nothing left to ask about
            said, dana_model = (closing or _pool.submit(dana.close, self.case, lines)).result()

        asked = list(self.asked)
        if way:
            asked.append(Asked(kind=way.kind, target=way.target))
            if way.kind == "clarify":
                for l in board.loose:
                    l.asked = l.asked or l.words == way.about
        # Nothing is kept until both of them have answered.
        self.lines = lines + [{"who": "investigator", "text": said}]
        self.board, self.asked, self.answers, self.ended = board, asked, n, not open_ways

        result = {
            "question_count": n, "max_questions": self.max_questions, "next_line": said, "ended": self.ended,
            "now": board.standing(self.case), "potential": board.standing(self.case, potential=True),
            "judge": form, "ways": [dana.way_text(self.case, w) for w in open_ways],
            "choice": {**way.model_dump(), "lever": move.lever} if way else None,
            "seconds": round(time.perf_counter() - started, 1), "judge_seconds": round(heard - started, 1),
        }
        self.turns.append({"answer": answer, **result, "dropped": dropped, "models": [judge_model, dana_model],
                           "board": board.model_dump()})
        self._save()
        return result

    def resolve(self) -> dict:
        if not self.ended:
            raise RuntimeError("the interview is still going")
        if self.verdict is None:
            self.board, self.verdict = records.finish(self.case, self.lines, self.board)
            self._save()
        return self.verdict

    def _save(self) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text(json.dumps({
            "engine": "v2", "case": self.case.path, "lines": self.lines, "turns": self.turns, "verdict": self.verdict,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
