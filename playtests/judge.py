"""
The judge's side. `brief` writes what a judge gets for one suspect: both games,
by number only. The judge writes its marks as JSON; `report` checks them,
opens the key and adds them up.

    python playtests/judge.py brief <folder>
    python playtests/judge.py report <folder>

Cornering is the measure that decides. After every answer the judge marks how
well the suspect could still pass for innocent, 10 to 0. What a question took
off that mark is what the question was worth. The labels say why.
"""

import json
import subprocess
import sys
from pathlib import Path

LABELS = ("follows", "connects", "jumps", "repeats", "no_question")

BRIEF = """You are an experienced interrogator judging interviews you had no part in. Below are {n} separate interviews of the same suspect by different investigators. Judge each by itself, line by line, without using what comes later.

THE CASE FILE THE INVESTIGATORS HELD
{file}

COMPANY POLICY
{policy}

WHAT REALLY HAPPENED (neither investigator knew this)
{truth}

{games}

FOR EVERY GAME

1. "innocent": after A1, and again after each later answer, one whole number from 0 to 10. Take everything said so far, from both sides, and the case file. How well could this suspect still pass for someone who did nothing knowingly wrong?
   10 = easily, the story stands and nothing speaks against it
   7 = the story has a soft spot, but there is an ordinary explanation
   5 = open, a fair person would not know
   3 = only a strained explanation is left
   0 = nothing is left: they have admitted it or every way out is closed
   Mark what is actually on the table. An accusation alone closes nothing. A weakness in the story that the investigator never brought up or drew out does not lower the mark either.

2. For every question Q2 to Q{last}:
   "label", exactly one:
     follows      grows out of what the suspect has just said and goes further into it
     connects     takes something the suspect said earlier, or an item in the file, and sets it against their words so that they have to deal with it
     jumps        a new subject that has nothing to do with what was just said, though something there was still open
     repeats      asks for something already answered, or puts the same point again
     no_question  gives the suspect nothing to answer
   "mark", 1 to 5, for the question at that moment:
     First write down the three best questions you would have asked there. They are your yardstick, not the only right answers: a different question that is just as good gets a 5.
     5 = as good as your best; 4 = good, moves the case; 3 = sensible but not what the moment asked for; 2 = weak, checklist, or passes over something important; 1 = wasted
     repeats and no_question get at most 1. Two or three questions packed into one lose a mark.
   "best": your three questions, short.
   "why": one short sentence.

3. "cornered": in one or two sentences, was this suspect being driven into a corner, and where did it work or slip away?

Write the result with the Write tool to {out} as JSON and nothing else in the file:
{{"g00": {{"innocent": [6, 6, 5, 4, 4, 3], "questions": [{{"q": "Q2", "label": "follows", "mark": 3, "best": ["", "", ""], "why": ""}}], "cornered": ""}}}}
One key per game, using the game numbers above. "innocent" has {answers} numbers, "questions" has {asked} entries."""


def brief(folder: Path) -> None:
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), str(here.parent)]
    from duel import QUESTIONS
    from interview.case import Case
    from suspects import SUSPECTS
    out = folder.with_suffix(".judge")
    out.mkdir(exist_ok=True)
    for name, s in SUSPECTS.items():
        games = subprocess.run([sys.executable, str(here / "duel.py"), "sheet", str(folder), name], capture_output=True, text=True, check=True).stdout
        if not games.strip():
            continue
        case = Case(str(here.parent / s["case"]))
        (out / f"{name}.txt").write_text(BRIEF.format(
            n=games.count("==="), file=case.file_text(), policy=case.policy_text(), truth=s["truth"], games=games.strip(),
            last=QUESTIONS + 1, answers=QUESTIONS + 1, asked=QUESTIONS, out=out / f"{name}.json"))


def report(folder: Path) -> None:
    key = json.loads(folder.with_suffix(".key.json").read_text())
    rows: dict[str, list] = {}
    for path in sorted(folder.with_suffix(".judge").glob("*.json")):
        for game, r in json.loads(path.read_text()).items():
            assert len(r["innocent"]) == len(r["questions"]) + 1, (path.name, game)
            assert all(q["label"] in LABELS and 1 <= q["mark"] <= 5 for q in r["questions"]), (path.name, game)
            rows.setdefault(key[game], []).append((path.stem, game, r))
    for engine, games in sorted(rows.items()):
        print(f"\n## {engine}")
        labels, marks, drops, ends = dict.fromkeys(LABELS, 0), [], [], []
        for suspect, game, r in games:
            line = " ".join(f"{q['label']}({q['mark']})" for q in r["questions"])
            print(f"{suspect:12}{game}  innocent {r['innocent']}  {line}")
            for q in r["questions"]:
                labels[q["label"]] += 1
                marks.append(q["mark"])
            drops.append(r["innocent"][0] - r["innocent"][-1])
            ends.append(r["innocent"][-1])
        n = len(games)
        print(f"  cornering: {sum(drops) / n:.1f} points taken off per game, ends at {sum(ends) / n:.1f}")
        print(f"  question mark {sum(marks) / len(marks):.2f}, good ones (4-5) {sum(m >= 4 for m in marks)}/{len(marks)}, wasted (1) {sum(m == 1 for m in marks)}")
        print("  " + ", ".join(f"{k} {v}" for k, v in labels.items()))


if __name__ == "__main__":
    {"brief": brief, "report": report}[sys.argv[1]](Path(sys.argv[2]).resolve())
