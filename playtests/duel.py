"""
Whole games between a detective engine and a suspect played by a strong model,
then read by a judge who does not know which engine it was.

    python playtests/duel.py new <folder> baseline challenger     deals every suspect to every engine;
                                                              add names (typo depot) for only those,
                                                              x3 to play each of them three times
    python playtests/duel.py serve <engine> <folder>              one per engine, keeps running
    python playtests/duel.py say <folder> <game> "<answer>"       the suspect's side; prints her next question
    python playtests/duel.py sheet <folder> <suspect>             both games of one suspect, unnamed, for the judge

Games have numbers; which engine plays which is only in <folder>.key.json,
next to the folder and not in it. A game stops after five questions, but the
investigator is told the real number, eight, so she does not play for the end.
"""

import contextlib
import json
import random
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
QUESTIONS = 5


def _load(path: Path):
    while True:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            time.sleep(0.1)


def _save(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def new(folder: Path, engines: list[str]) -> None:
    from suspects import SUSPECTS
    folder.mkdir(parents=True)
    times = next((int(e[1:]) for e in engines if e[0] == "x" and e[1:].isdigit()), 1)
    engines = [e for e in engines if not (e[0] == "x" and e[1:].isdigit())]
    only = [e for e in engines if e in SUSPECTS]          # suspects named on the command line, or all of them
    deals = [(s, e) for s in only or SUSPECTS for e in engines if e not in SUSPECTS] * times
    random.shuffle(deals)
    key = {}
    for i, (suspect, engine) in enumerate(deals, 1):
        s = SUSPECTS[suspect]
        key[f"g{i:02}"] = engine
        _save(folder / f"g{i:02}.json", {"suspect": suspect, "case": s["case"], "seconds": [], "lines": [
            {"who": "investigator", "text": s["opening"]}]})
        print(f"g{i:02} {suspect}")
    _save(folder.with_suffix(".key.json"), key)


def serve(name: str, folder: Path) -> None:
    from engines import load
    key, engines, busy = _load(folder.with_suffix(".key.json")), {}, set()

    def reply(path: Path, game: dict) -> None:
        started = time.time()
        try:
            with contextlib.redirect_stdout(open("/dev/null", "w")):
                said = engines[game["case"]].next_line(game["lines"])
            game["lines"].append({"who": "investigator", "text": said})
            game["seconds"].append(round(time.time() - started, 1))
            _save(path, game)
        except Exception:  # noqa: BLE001 - tried again on the next round
            print(path.name, traceback.format_exc(), file=sys.stderr, flush=True)
        busy.discard(path)

    with ThreadPoolExecutor(8) as ex:
        while not folder.with_suffix(".stop").exists():
            for path in [folder / f"{g}.json" for g, e in key.items() if e == name]:
                game = _load(path)
                answers = sum(l["who"] == "suspect" for l in game["lines"])
                if path in busy or game["lines"][-1]["who"] != "suspect" or answers > QUESTIONS:
                    continue
                if game["case"] not in engines:
                    engines[game["case"]] = load(name, game["case"])
                busy.add(path)
                ex.submit(reply, path, game)
            time.sleep(0.5)


def say(folder: Path, name: str, text: str) -> None:
    path = folder / f"{name}.json"
    game = _load(path)
    if game["lines"][-1]["who"] == "investigator":
        game["lines"].append({"who": "suspect", "text": " ".join(text.split())})
        _save(path, game)
    if sum(l["who"] == "suspect" for l in game["lines"]) > QUESTIONS:
        print("THE INTERVIEW IS OVER")
        return
    until = time.time() + 540
    while time.time() < until:
        game = _load(path)
        if game["lines"][-1]["who"] == "investigator":
            print("INVESTIGATOR:", game["lines"][-1]["text"])
            return
        time.sleep(1)
    print("STILL WAITING: run the same command again")


def sheet(folder: Path, suspect: str) -> None:
    for path in sorted(folder.glob("g*.json")):
        game = _load(path)
        if game["suspect"] == suspect:
            print(f"\n=== {path.stem}")
            n = {"investigator": 0, "suspect": 0}
            for l in game["lines"]:
                n[l["who"]] += 1
                print(f"{'Q' if l['who'] == 'investigator' else 'A'}{n[l['who']]}: {l['text']}")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "new":
        new(Path(sys.argv[2]).resolve(), sys.argv[3:])
    elif what == "serve":
        serve(sys.argv[2], Path(sys.argv[3]).resolve())
    elif what == "say":
        say(Path(sys.argv[2]).resolve(), sys.argv[3], sys.argv[4])
    else:
        sheet(Path(sys.argv[2]).resolve(), sys.argv[3])
