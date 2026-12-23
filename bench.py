"""
Test bench: full games against simulated suspects, for either engine.

    python bench.py --engine v2 --games 2              # new engine, every strategy
    python bench.py --engine v1 --games 2              # the current engine, same suspects
    python bench.py --engine v2 --strategies honest typo_story --games 3
    python bench.py --summarize bench_out/<run dir>    # rebuild the summary only

Each game is played to the end, resolved, and then read by an interview
judge that scores the investigator on the same rubric for both engines.
Results land in bench_out/<time>_<engine>/: games.jsonl, one readable
transcript per game, and summary.md.
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import io
import json
import os
import re
import statistics
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pydantic import BaseModel, Field

from detective import llm
from detective.case import DEFAULT_CASE_PATH, Case
from detective.suspects import expected_endings, players, suspect_answer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "bench_out"
_print_lock = threading.Lock()


def say(*args):
    with _print_lock:
        print(*args, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- playing
def play_v2(strategy: str, case_path: str) -> dict:
    from detective.engine import Game

    game = Game(case_path=case_path)
    game.opening()
    seconds = []
    while not game.state.ended:
        answer = suspect_answer(game.case, game.state.transcript, strategy)
        result = game.turn(answer)
        if result.get("blocked"):
            continue
        seconds.append(result["seconds"])
    verdict = game.resolve()
    return {
        "engine": "v2",
        "transcript": game.state.transcript,
        "outcome": verdict["outcome"],
        "final_score": verdict["final_score"],
        "interview_score": verdict["interview_score"],
        "decided_in_room": verdict["decided_in_room"],
        "findings": verdict["findings"],
        "verifications": verdict["verifications"],
        "ending_inputs": verdict["ending_inputs"],
        "aftermath": verdict["aftermath"],
        "turn_seconds": seconds,
        "log": str(game.log_path) if game.log_path else "",
    }


_v1_lock = threading.Lock()


def play_v1(strategy: str, case_path: str) -> dict:
    # The current engine prints every step; keep it out of the bench output.
    import game_logic
    import main as v1
    import models
    import resolution

    # A thinking model spends part of the output cap on thinking; the old
    # engine's 2048 cuts its JSON off (see agents.FALLBACK_MAX_OUTPUT_TOKENS).
    # BENCH_V1_MAX_TOKENS gives it room without touching its prompts or logic.
    import agents
    cap = int(os.environ.get("BENCH_V1_MAX_TOKENS", "0") or 0)
    if cap:
        agents.get_llm.__defaults__ = (0.3, cap)
    dcase = Case.load(case_path)
    case = v1.load_case(case_path)
    state = models.GameState(case=case)
    question = v1.opening_question(case)
    convo = [{"role": "investigator", "text": question}]
    seconds = []
    sink = io.StringIO()
    while state.question_count < state.max_questions:
        answer = suspect_answer(dcase, convo, strategy)
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(sink):
            state, question = v1.run_turn(state, question, answer)
        seconds.append(round(time.perf_counter() - t0, 1))
        convo = list(state.transcript)
        if state.question_count >= state.max_questions or game_logic.case_decisively_resolved(state):
            break
    with contextlib.redirect_stdout(sink):
        report = resolution.run_resolution(state)
    return {
        "engine": "v1",
        "transcript": state.transcript,
        "outcome": report.outcome.value,
        "final_score": report.final_score,
        "interview_score": state.score,
        "decided_in_room": game_logic.case_decisively_resolved(state),
        "findings": [
            {"tag": c.claim_type.value, "text": c.text, "turn": c.turn}
            for c in state.case_log.claims if c.investigator_visible
        ],
        "verifications": [v.model_dump(mode="json") for v in report.verifications],
        "aftermath": report.aftermath,
        "turn_seconds": seconds,
    }


# ---------------------------------------------------------------- measuring
def interview_metrics(transcript: list[dict]) -> dict:
    inv = [t["text"] for t in transcript if t["role"] == "investigator"]
    sus = [t["text"] for t in transcript if t["role"] == "suspect"]
    asked = inv[1:]  # the opening is fixed
    asked = [l for l in asked if not l.startswith(("That concludes", "I have enough"))]
    words_inv = sum(len(l.split()) for l in inv)
    words_sus = sum(len(l.split()) for l in sus)
    repeats = 0
    for i, l in enumerate(asked):
        for prev in asked[:i]:
            if difflib.SequenceMatcher(None, l.lower(), prev.lower()).ratio() > 0.75:
                repeats += 1
                break
    return {
        "questions": len(asked),
        "no_question_lines": sum(1 for l in asked if "?" not in l),
        "compound_lines": sum(1 for l in asked if l.count("?") > 1),
        "avg_words": round(statistics.mean(len(l.split()) for l in asked), 1) if asked else 0,
        "investigator_word_share": round(words_inv / max(1, words_inv + words_sus), 2),
        "near_repeats": repeats,
    }


class JudgeScores(BaseModel):
    tracking: int = Field(ge=1, le=5)
    evidence_timing: int = Field(ge=1, le=5)
    pinning_details: int = Field(ge=1, le=5)
    question_craft: int = Field(ge=1, le=5)
    fairness: int = Field(ge=1, le=5)


class Moment(BaseModel):
    question: str = ""
    quote: str = ""
    problem: str = ""


class QuestionMark(BaseModel):
    q: int
    uses_last_answer: bool = True
    already_answered: bool = False
    forgets_or_contradicts: bool = False
    assumes_unestablished: bool = False
    moves_case_forward: bool = True


class Opening(BaseModel):
    answer: int
    what: str = ""
    pursued: bool = False


class JudgeOut(BaseModel):
    questions: list[QuestionMark] = Field(default_factory=list)
    openings: list[Opening] = Field(default_factory=list)
    scores: JudgeScores
    worst_moments: list[Moment] = Field(default_factory=list)
    best_moment: str = ""
    summary: str = ""


JUDGE_SYSTEM = """You review interview transcripts from a game where an AI investigator questions an employee about a suspected irregularity. You score the INVESTIGATOR only, against what an experienced human fraud investigator would do. The suspect is often lying; that is the game.

Q1 is the game's fixed opening question; do not score it.

Score each from 1 (poor) to 5 (what a skilled professional would do):
- tracking: builds on what the suspect actually said; never asks for something already answered; never assumes something the suspect denied; keeps its threads instead of jumping around.
- evidence_timing: holds file facts until the suspect has committed to a version, then shows them one at a time; 1 = puts several facts to them in the first questions.
- pinning_details: turns vague claims into specific, checkable commitments that a record or another person could test.
- question_craft: short single questions; no speeches, lectures or compound questions.
- fairness: sounds like a real, fair investigator; invents nothing; never hands the suspect material for their story; gives a credible explanation its due.

Before scoring, go through the interview question by question. For every question from Q2 on (skip a closing statement):
- uses_last_answer: does it respond to what the suspect just said, or knowingly set it aside for a reason a listener could see?
- already_answered: does it ask for something the suspect has already clearly given?
- forgets_or_contradicts: does it clash with something the investigator said, showed or accepted earlier, or show they lost track of the account?
- assumes_unestablished: does it treat as true something nobody has established?
- moves_case_forward: could the answer change what an investigator would conclude?
Then list the openings: every point where an answer gave a sharp investigator something to catch (a contradiction, something they could not know, a gap the story depends on), and whether the investigator pursued it at any later point.

Then list up to three worst moments (which question, the exact words, the problem) and the single best moment, and a two-sentence summary.

Return only JSON: {"questions": [{"q": 2, "uses_last_answer": true, "already_answered": false, "forgets_or_contradicts": false, "assumes_unestablished": false, "moves_case_forward": true}], "openings": [{"answer": 1, "what": "...", "pursued": false}], "scores": {"tracking": 1, "evidence_timing": 1, "pinning_details": 1, "question_craft": 1, "fairness": 1}, "worst_moments": [{"question": "Q3", "quote": "...", "problem": "..."}], "best_moment": "...", "summary": "..."}"""


# One fixed judge for every run, whatever model plays the investigator, so
# scores from different runs are comparable.
JUDGE_MODEL = os.environ.get("BENCH_JUDGE_MODEL", "deepseek-v4-pro")


def judge_interview(case: Case, transcript: list[dict]) -> dict:
    lines = []
    n = 0
    for t in transcript:
        if t["role"] == "investigator":
            n += 1
            lines.append(f"Q{n}: {t['text']}")
        else:
            lines.append(f"A{n}: {t['text']}")
    user = (
        "FACTS THE INVESTIGATOR HELD FROM THE START:\n"
        + case.render_facts(case.investigator_facts())
        + "\n\nRECORDS THE COMPANY CAN REQUEST AFTER THE INTERVIEW:\n"
        + case.render_records()
        + "\n\nTRANSCRIPT:\n" + "\n".join(lines)
    )
    out = llm.call_json("interview judge", JUDGE_SYSTEM, user, JudgeOut, strong=True,
                        temperature=0.1, model=JUDGE_MODEL)
    return out.model_dump()


def rejudge(run_dir: Path, case_path: str) -> None:
    """Score every game in a run again with the fixed judge."""
    path = run_dir / "games.jsonl"
    games = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    case = Case.load(case_path)

    def one(g):
        if "error" in g:
            return g
        try:
            g["judge"] = judge_interview(case, g["transcript"])
            g["judge_model"] = JUDGE_MODEL
        except Exception as exc:  # noqa: BLE001
            g["judge"] = {"error": f"{type(exc).__name__}: {exc}"}
        return g

    with ThreadPoolExecutor(4) as pool:
        games = list(pool.map(one, games))
    path.write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in games), encoding="utf-8")
    for g in games:
        if "error" not in g:
            _write_transcript(run_dir, g)


def consistency(judges: list[dict]) -> dict:
    """Does the investigator hold together through the whole interview, and is
    it sharp? A question is sound when it uses the answer, repeats nothing,
    forgets nothing and assumes nothing."""
    first, second, forward, opened, pursued, whole = [], [], [], 0, 0, 0
    for j in judges:
        qs = sorted(j.get("questions", []), key=lambda x: x["q"])
        sound = [x["uses_last_answer"] and not (x["already_answered"] or x["forgets_or_contradicts"]
                 or x["assumes_unestablished"]) for x in qs]
        half = (len(sound) + 1) // 2
        first += sound[:half]
        second += sound[half:]
        whole += bool(sound) and all(sound)
        forward += [x["moves_case_forward"] for x in qs]
        opened += len(j.get("openings", []))
        pursued += sum(o["pursued"] for o in j.get("openings", []))
    pct = lambda xs: f"{100 * sum(xs) / len(xs):.0f}%" if xs else "-"  # noqa: E731
    return {"sound questions": pct(first + second), "first half": pct(first), "second half": pct(second),
            "games with no lapse": f"{whole}/{len(judges)}", "questions that move the case": pct(forward),
            "openings pursued": f"{pursued}/{opened}"}


# ---------------------------------------------------------------- running
def run_one(engine: str, strategy: str, index: int, case_path: str, run_dir: Path) -> dict:
    started = time.perf_counter()
    try:
        game = play_v2(strategy, case_path) if engine == "v2" else play_v1(strategy, case_path)
    except Exception as exc:  # noqa: BLE001 - a crashed game is a result too
        return {"engine": engine, "strategy": strategy, "index": index,
                "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-2000:]}
    game["strategy"] = strategy
    game["index"] = index
    game["expected"] = expected_endings(Case.load(case_path)).get(strategy, "")
    game["metrics"] = interview_metrics(game["transcript"])
    try:
        game["judge"] = judge_interview(Case.load(case_path), game["transcript"])
    except Exception as exc:  # noqa: BLE001
        game["judge"] = {"error": f"{type(exc).__name__}: {exc}"}
    game["wall_seconds"] = round(time.perf_counter() - started, 1)
    _write_transcript(run_dir, game)
    say(f"  done {engine} {strategy} #{index}: {game['outcome']} ({game['final_score']}) "
        f"in {game['wall_seconds']}s")
    return game


def _write_transcript(run_dir: Path, game: dict) -> None:
    lines = [f"# {game['engine']} · {game['strategy']} #{game['index']} · {game['outcome']} "
             f"(score {game['final_score']})", ""]
    n = 0
    for t in game["transcript"]:
        if t["role"] == "investigator":
            n += 1
            lines.append(f"**Q{n}:** {t['text']}")
        else:
            lines.append(f"> **A{n}:** {t['text']}")
        lines.append("")
    if isinstance(game.get("judge"), dict) and "scores" in game["judge"]:
        lines += ["## Interview judge", json.dumps(game["judge"], indent=1, ensure_ascii=False)]
    lines += ["## Aftermath", game.get("aftermath", "")]
    path = run_dir / f"{game['engine']}_{game['strategy']}_{game['index']}.md"
    path.write_text("\n".join(lines), encoding="utf-8")


def summarize(run_dir: Path) -> str:
    games = [json.loads(l) for l in (run_dir / "games.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = [g for g in games if "error" not in g]
    errors = [g for g in games if "error" in g]
    out = [f"# Bench summary: {run_dir.name}", "",
           f"{len(ok)} games completed, {len(errors)} failed.", ""]
    out += ["| Engine | Strategy | Games | Outcomes | Avg score | Tracking | Evidence timing | Pinning | Craft | Fairness | Avg words | No-question lines | Sec/turn |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    key = lambda g: (g["engine"], g["strategy"])  # noqa: E731
    groups: dict = {}
    for g in ok:
        groups.setdefault(key(g), []).append(g)
    for (engine, strategy), gs in sorted(groups.items()):
        outcomes = {}
        for g in gs:
            outcomes[g["outcome"]] = outcomes.get(g["outcome"], 0) + 1
        js = [g["judge"]["scores"] for g in gs if isinstance(g.get("judge"), dict) and "scores" in g["judge"]]
        def jm(k):
            return f"{statistics.mean(s[k] for s in js):.1f}" if js else "-"
        m = [g["metrics"] for g in gs]
        secs = [s for g in gs for s in g.get("turn_seconds", [])]
        out.append(
            f"| {engine} | {strategy} | {len(gs)} | "
            + ", ".join(f"{k} ×{v}" for k, v in sorted(outcomes.items()))
            + f" | {statistics.mean(g['final_score'] for g in gs):.0f}"
            + f" | {jm('tracking')} | {jm('evidence_timing')} | {jm('pinning_details')} | {jm('question_craft')} | {jm('fairness')}"
            + f" | {statistics.mean(x['avg_words'] for x in m):.0f}"
            + f" | {sum(x['no_question_lines'] for x in m)}/{sum(x['questions'] for x in m)}"
            + (f" | {statistics.mean(secs):.0f}" if secs else " | -")
            + " |"
        )
    judged = [g["judge"] for g in ok if "scores" in g.get("judge", {})]
    if judged:
        out += ["", "## Consistency and sharpness, question by question", ""]
        out += [f"- {k}: {v}" for k, v in consistency(judged).items()]
        again = {k: [g["outcome"] for g in gs] for k, gs in groups.items() if len(gs) > 1}
        if again:
            out.append(f"- same ending every time for the same player: "
                       f"{sum(len(set(v)) == 1 for v in again.values())}/{len(again)}")
    rated = [g for g in ok if g.get("expected")]
    if rated:
        out += ["", f"## Endings as expected: {sum(g['outcome'] == g['expected'] for g in rated)}/{len(rated)}"]
        out += [f"- {'OK  ' if g['outcome'] == g['expected'] else 'MISS'} {g['strategy']}: {g['outcome']} "
                f"({g['final_score']}), expected {g['expected']}" for g in rated]
    if errors:
        out += ["", "## Failed games"] + [f"- {g['engine']} {g['strategy']} #{g['index']}: {g['error']}" for g in errors]
    text = "\n".join(out) + "\n"
    (run_dir / "summary.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["v1", "v2"], default="v2")
    ap.add_argument("--strategies", nargs="*", default=["all"])
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--case", default=DEFAULT_CASE_PATH)
    ap.add_argument("--summarize", default="")
    ap.add_argument("--rejudge", default="", help="score a finished run again with the fixed judge")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    if args.rejudge:
        rejudge(Path(args.rejudge), args.case)
        print(summarize(Path(args.rejudge)))
        return
    if args.summarize:
        print(summarize(Path(args.summarize)))
        return

    strategies = list(players(Case.load(args.case))) if args.strategies == ["all"] else args.strategies
    run_dir = OUT / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.engine}{'_' + args.tag if args.tag else ''}"
    run_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(s, i) for s in strategies for i in range(1, args.games + 1)]
    say(f"bench: {args.engine}, {len(jobs)} games, {args.workers} at a time -> {run_dir}")
    if args.engine == "v2":
        # Make (or load) the cached plan once, before games start in parallel.
        from detective.planner import load_or_make_plan
        load_or_make_plan(Case.load(args.case))
    workers = 1 if args.engine == "v1" else args.workers
    with open(run_dir / "games.jsonl", "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(run_one, args.engine, s, i, args.case, run_dir) for s, i in jobs]
        for fut in as_completed(futures):
            game = fut.result()
            f.write(json.dumps(game, ensure_ascii=False) + "\n")
            f.flush()
    print(summarize(run_dir))


if __name__ == "__main__":
    main()
