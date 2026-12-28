"""
The game loop.

    game = Game()
    print(game.opening())
    result = game.turn("my answer")     # what the page or the terminal shows
    ...
    verdict = game.resolve()            # once result["ended"]

Each turn two calls run side by side: the investigator answers, and the record
keeper writes down what the answer did. The player waits for the slower one,
not for both. If the record keeper fails, the interview goes on and the next
turn reads both answers; if the investigator fails, the answer is not used up.
"""

from __future__ import annotations

import copy
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import dana, llm, record as rec
from .case import DEFAULT_CASE_PATH, Case
from .verdict import admits, settle

MAX_QUESTIONS = 8
EARLIEST_ARREST = 3          # nobody is caught before their third answer
LOG_DIR = Path(os.environ.get("INTERVIEW_LOG_DIR", "interview_logs"))
_pool = ThreadPoolExecutor(max_workers=8)
_side = ThreadPoolExecutor(max_workers=8)     # for calls made from inside a _pool job


class Game:
    def __init__(self, case_path: str = DEFAULT_CASE_PATH, max_questions: int = MAX_QUESTIONS, log: bool = True):
        self.case = Case(case_path)
        self.max_questions = max_questions
        self.lines: list[dict] = []
        self.record = rec.Record()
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

    # ------------------------------------------------------------ one answer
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

        reading = _pool.submit(self._read, lines, n)
        try:
            line, model = dana.speak(self.case, lines, left, self.record)
        except llm.ModelUnavailable:
            reading.cancel()
            raise                               # the answer stands unsent
        new_record, dropped, keeper = reading.result()

        red, _ = new_record.points(self.case.threshold)
        decided = red >= self.case.threshold and n >= EARLIEST_ARREST
        if decided and left > 1:
            # She has enough. What she was about to ask becomes her last word.
            line, model = dana.speak(self.case, lines, 1, new_record)

        said = line.say
        before = {(e.id, e.kind): e for e in self.record.board(self.case.threshold)}
        self.lines = lines + [{"who": "investigator", "text": said}]
        self.record, self.answers = new_record, n
        self.decided_in_room = decided
        self.ended = decided or left <= 1

        board = self.record.board(self.case.threshold)
        red, yellow = self.record.points(self.case.threshold)
        result = {
            "blocked": False,
            "question_count": n,
            "max_questions": self.max_questions,
            "score": red + yellow,
            "red": red,
            "yellow": yellow,
            "threshold": self.case.threshold,
            "next_line": said,
            # New on the board this turn, or just turned from yellow to red.
            "findings": [{"id": e.id, "tag": e.tag, "kind": e.kind, "points": e.points}
                         for e in board if (e.id, e.kind) not in before],
            "board": [e.model_dump(exclude={"text"}) for e in board],
            "ended": self.ended,
            "decided_in_room": decided,
            "seconds": round(time.perf_counter() - started, 1),
        }
        self.turns.append({"answer": answer, "said": said, "prepared": line.model_dump(exclude={"say"}), "model": model, "record_model": keeper,
                           "dropped": dropped, "red": red, "yellow": yellow, "seconds": result["seconds"],
                           "board": [e.model_dump() for e in board]})
        self._save()
        return result

    def _read(self, lines: list[dict], n: int) -> tuple[rec.Record, list[str], str]:
        """The record after this answer, worked out on a copy."""
        new = self.record.model_copy(deep=True)
        raising = _side.submit(rec.raised, self.case, lines, self.record, self.record.read_up_to)
        try:
            reading, model = rec.read(self.case, lines, new)
            settled = raising.result()
            back = rec.retracted(lines, new, reading)
        except llm.ModelUnavailable as exc:
            return new, [f"not read yet: {exc}"], "-"
        dropped = rec.apply(self.case, lines, new, reading, back)
        self._settle(new, settled)
        try:
            dropped += rec.second_look(self.case, lines, new)
        except llm.ModelUnavailable:
            pass                                # looked at again next turn
        # What the investigator noticed herself is new on the record, but the
        # suspect has already answered to it.
        known = {x.id for x in self.record.conflicts}
        if any(x.id not in known and x.status == "open" and x.turn <= self.record.read_up_to for x in new.conflicts):
            late = new.model_copy(deep=True)
            late.conflicts = [x for x in late.conflicts if x.id not in known and x.turn <= self.record.read_up_to]
            try:
                self._settle(new, rec.raised(self.case, lines, late, self.record.read_up_to))
            except llm.ModelUnavailable:
                pass
        if reading.intent and not new.intent:
            try:
                if admits(self.case, lines, reading.intent):
                    new.intent, new.intent_turn = reading.intent, n
                else:
                    dropped.append(f"no admission: {reading.intent}")
            except llm.ModelUnavailable:
                pass                            # the final reading will catch it
        return new, dropped, model

    @staticmethod
    def _settle(record: rec.Record, settled: dict[str, tuple[str, int]]) -> None:
        for x in record.conflicts:
            if x.id in settled:
                x.status, x.settled_turn = settled[x.id]

    # ------------------------------------------------------------ afterwards
    def resolve(self) -> dict:
        if not self.ended:
            raise RuntimeError("the interview is still going")
        if self.verdict is None:
            record = copy.deepcopy(self.record)
            if record.read_up_to < self.answers:
                record, dropped, model = self._read(self.lines, self.answers)
                if model == "-":
                    raise llm.ModelUnavailable(dropped[0])
            self.verdict = settle(self.case, self.lines, record, self.decided_in_room)
            self.record = record
            self._save()
        return self.verdict

    def _save(self) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text(json.dumps({
            "case": self.case.path, "lines": self.lines, "turns": self.turns,
            "record": self.record.model_dump(), "verdict": self.verdict,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
