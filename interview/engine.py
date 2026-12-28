"""
The game loop.

    game = Game()
    print(game.opening())
    result = game.turn("my answer")     # what the page or the terminal shows
    ...
    verdict = game.resolve()            # once result["ended"]

Two calls per answer, side by side: Dana speaks, the scorer scores. If the
scorer fails the interview goes on and the next turn scores both answers; if
Dana fails, the answer is not used up.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import dana, llm, score
from .case import DEFAULT_CASE_PATH, Case

MAX_QUESTIONS = 8
EARLIEST_ARREST = 3          # nobody is caught before their third answer
LOG_DIR = Path(os.environ.get("INTERVIEW_LOG_DIR", "interview_logs"))
_pool = ThreadPoolExecutor(max_workers=8)


class Game:
    def __init__(self, case_path: str = DEFAULT_CASE_PATH, max_questions: int = MAX_QUESTIONS, log: bool = True):
        self.case = Case(case_path)
        self.max_questions = max_questions
        self.lines: list[dict] = []
        self.board = score.Board()
        self.answers = 0
        self.ended = False
        self.decided_in_room = False
        self.verdict: dict | None = None
        self.turns: list[dict] = []
        self.log_path = LOG_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{id(self) & 0xffff:04x}.json" if log else None

    def opening(self) -> str:
        q = self.case.opening()
        self.lines = [{"who": "investigator", "text": q}]
        return q

    def turn(self, answer: str) -> dict:
        if self.ended:
            raise RuntimeError("the interview has ended")
        answer = " ".join(answer.split())
        if not answer:
            raise ValueError("an empty answer")
        started = time.perf_counter()
        lines = self.lines + [{"who": "suspect", "text": answer}]
        n = self.answers + 1
        left = self.max_questions - n + 1       # times she can still speak

        scoring = _pool.submit(self._score, lines)
        said, model = dana.speak(self.case, lines, left)
        spoke = time.perf_counter()
        board, dropped, scorer = scoring.result()

        red, yellow = board.points(self.case.threshold)
        decided = red >= self.case.threshold and n >= EARLIEST_ARREST
        if decided and left > 1:                # it is over: what she says now is her closing line
            said, model = dana.speak(self.case, lines, 1)

        before = {(c["id"], c["kind"]) for c in self.board.cards(self.case.threshold)}
        cards = board.cards(self.case.threshold)
        self.lines = lines + [{"who": "investigator", "text": said}]
        self.board, self.answers, self.decided_in_room = board, n, decided
        self.ended = decided or left <= 1
        result = {
            "blocked": False,
            "question_count": n,
            "max_questions": self.max_questions,
            "score": red + yellow, "red": red, "yellow": yellow, "threshold": self.case.threshold,
            "next_line": said,
            "findings": [{k: c[k] for k in ("id", "tag", "kind", "points")}
                         for c in cards if (c["id"], c["kind"]) not in before],
            "board": [{k: c[k] for k in ("id", "tag", "kind", "points", "turn")} for c in cards],
            "ended": self.ended,
            "decided_in_room": decided,
            "seconds": round(time.perf_counter() - started, 1),
        }
        self.turns.append({"answer": answer, "said": said, "model": model, "scorer": scorer, "dropped": dropped,
                           "red": red, "yellow": yellow, "seconds": result["seconds"],
                           "dana_seconds": round(spoke - started, 1), "board": cards})
        self._save()
        return result

    def _score(self, lines: list[dict]) -> tuple[score.Board, list[str], str]:
        try:
            return score.read(self.case, lines, self.board)
        except llm.ModelUnavailable as exc:
            return self.board, [f"not scored yet: {exc}"], "-"

    def resolve(self) -> dict:
        if not self.ended:
            raise RuntimeError("the interview is still going")
        if self.verdict is None:
            board = self.board
            if board.read_up_to < self.answers:
                board, _, _ = score.read(self.case, self.lines, board)
            board = board.model_copy(deep=True)
            self.verdict = score.finish(self.case, self.lines, board, self.decided_in_room)
            self.board = board
            self._save()
        return self.verdict

    def _save(self) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text(json.dumps({
            "case": self.case.path, "lines": self.lines, "turns": self.turns,
            "board": self.board.model_dump(), "verdict": self.verdict,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
