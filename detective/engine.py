"""
The detective engine's game loop.

Per turn: reality gate (fast) -> the mind reads the answer and picks a move
(strong) -> the code grounds the reading and scores it -> the speaker says
the move and a reviewer reads the line before it is spoken (fast). Four model
calls instead of eight, and only one has to think. A fifth runs only when the
mind thinks it heard an admission of intent.

    game = Game()                     # loads the case and its cached plan
    question = game.opening()
    result = game.turn("my answer")  # dict for the UI / bench
    verdict = game.resolve()          # after the last turn
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from . import llm, scoring
from .case import DEFAULT_CASE_PATH, Case
from .judge import resolve as judge_resolve
from .mind import commit_move, confirm_intent, rethink_move, sanitize_move, think, update_notebook
from .planner import load_or_make_plan, notebook_from_plan
from .prompts import gate_messages
from .speaker import speak
from .state import GameState, GateOut, TurnLog

CLOSING_LINE = (
    "That concludes the interview. Your statements will now be reviewed "
    "against the available evidence."
)
DECIDED_LINE = "I have enough for now. This interview is concluded."

LOG_DIR = Path(os.environ.get("DETECTIVE_LOG_DIR", "detective_logs"))


class Game:
    def __init__(self, case_path: str = DEFAULT_CASE_PATH, max_questions: int = 8, log: bool = True):
        self.case = Case.load(case_path)
        self.plan = load_or_make_plan(self.case)
        self.state = GameState(
            case_path=case_path,
            notebook=notebook_from_plan(self.plan),
            max_questions=max_questions,
        )
        self.id = uuid.uuid4().hex[:10]
        self.log_path = None
        if log:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            self.log_path = LOG_DIR / f"game_{time.strftime('%Y%m%d_%H%M%S')}_{self.id}.log"
            self._log("PLAN", json.dumps(self.plan.model_dump(), indent=1, ensure_ascii=False))

    # ------------------------------------------------------------ helpers
    def _log(self, title: str, body: str) -> None:
        if not self.log_path:
            return
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"{'=' * 70}\n{title}\n{'-' * 70}\n{body.rstrip()}\n\n")

    def opening(self) -> str:
        q = self.case.opening_question()
        # The opening names the amount: that fact is already in front of them.
        for e in self.state.notebook.evidence:
            value = str(self.case.facts.get(e.fact_id, {}).get("true_value", ""))
            if len(value) > 3 and value in q:
                e.shown, e.shown_turn = True, 0
        self.state.transcript.append({"role": "investigator", "text": q})
        self.state.last_line = q
        return q

    def _gate(self, answer: str) -> GateOut:
        system, user = gate_messages(self.case, self.state, answer)
        try:
            return llm.call_json("reality gate", system, user, GateOut, temperature=0.0)
        except RuntimeError:
            # The gate guards a corner case; a failed gate must not lose a turn.
            return GateOut(analysis_text=answer)

    # ------------------------------------------------------------ the turn
    def turn(self, answer: str) -> dict:
        st = self.state
        if st.ended:
            raise RuntimeError("the interview has ended")
        llm.reset_call_log()
        started = time.perf_counter()
        st.last_world_notice = None

        gate = self._gate(answer)
        if gate.has_blocked_action:
            st.last_world_notice = gate.blocked_message or "That can't happen in this room."
        analysed = gate.analysis_text.strip() if gate.has_blocked_action else answer.strip()
        if gate.has_blocked_action and not analysed:
            # Nothing was said, only a blocked action: the question stands.
            self._log(f"BLOCKED ACTION (question {st.question_count + 1} not consumed)",
                      f"input: {answer}\nnotice: {st.last_world_notice}")
            return {
                "blocked": True,
                "notice": st.last_world_notice,
                "question_count": st.question_count,
                "max_questions": st.max_questions,
            }

        question = st.last_line
        st.transcript.append({"role": "suspect", "text": analysed})
        st.question_count += 1

        last_move = st.last_move
        out = think(self.case, st)
        unconfirmed = confirm_intent(self.case, st, out)
        new_findings, dropped = scoring.apply_reading(
            st, self.case, out.reading, analysed,
            last_move.type if last_move else None,
            last_move.challenge_id if last_move else None,
        )
        dropped = unconfirmed + dropped
        update_notebook(st, out)
        move, move_notes = sanitize_move(self.case, st, out.move)
        dropped.extend(move_notes)

        score = scoring.score(st)
        line: str
        if st.question_count >= st.max_questions:
            line, st.ended = CLOSING_LINE, True
        elif scoring.locked_score(st) >= self.case.threshold and st.question_count >= 3:
            line, st.ended, st.decided_in_room = DECIDED_LINE, True, True
        elif move.type == "close":
            line, st.ended = CLOSING_LINE, True
        else:
            line, problems = speak(self.case, st, move)
            if line is None:
                move = rethink_move(self.case, st, move, problems)
                line, more = speak(self.case, st, move)
                problems += more
            # Nothing sayable twice over: put the standing question again.
            line = line or question
            dropped.extend(f"line rejected: {p}" for p in problems)
            commit_move(st, move)
        st.transcript.append({"role": "investigator", "text": line})
        st.last_move = move
        st.last_line = line

        timings = [c.__dict__ for c in llm.call_log()]
        st.turns.append(TurnLog(
            turn=st.question_count, question=question, answer=analysed,
            reading=out.reading.model_dump(), dropped=dropped, move=move.model_dump(),
            line=line, new_findings=new_findings, timings=timings,
        ))
        elapsed = time.perf_counter() - started
        self._log(
            f"TURN {st.question_count}",
            "\n".join([
                f"Q: {question}",
                f"A: {analysed}" + (f"   [raw: {answer}]" if analysed != answer.strip() else ""),
                "",
                "READING:", json.dumps(out.reading.model_dump(), indent=1, ensure_ascii=False),
                "DROPPED AS UNGROUNDED: " + ("; ".join(dropped) or "none"),
                "NEW FINDINGS: " + ("; ".join(f"{f.tag} +{f.points} ({'locked' if f.locked else 'to check'}): {f.text}" for f in new_findings) or "none"),
                f"SCORE: {score} (locked {scoring.locked_score(st)})",
                "",
                "HYPOTHESES: " + json.dumps([h.model_dump() for h in st.notebook.hypotheses], ensure_ascii=False),
                "TOPICS: " + json.dumps([t.model_dump() for t in st.notebook.topics], ensure_ascii=False),
                "MOVE: " + json.dumps(move.model_dump(), ensure_ascii=False),
                "NEXT INTENTION: " + st.notebook.next_intention,
                "",
                f"SAID: {line}",
                "",
                "TIMING: " + ", ".join(f"{c['label']} {c['seconds']:.1f}s" for c in timings) + f" | turn {elapsed:.1f}s",
            ]),
        )
        return {
            "blocked": False,
            "notice": st.last_world_notice,
            "question_count": st.question_count,
            "max_questions": st.max_questions,
            "score": score,
            "tier": scoring.tier(score),
            "thread": f"{move.type}: {move.topic}" if move.topic else move.type,
            "next_line": line,
            "findings": [
                {"tag": f.tag, "points": f.points, "text": f.text} for f in new_findings if f.points > 0
            ],
            "ended": st.ended,
            "decided_in_room": st.decided_in_room,
            "seconds": round(elapsed, 1),
        }

    def resolve(self) -> dict:
        llm.reset_call_log()
        verdict = judge_resolve(self.case, self.state)
        self._log("RESOLUTION", json.dumps(verdict, indent=1, ensure_ascii=False))
        return verdict

    def to_record(self) -> dict:
        return {"id": self.id, "state": self.state.model_dump()}
