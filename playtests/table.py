"""
Live games against all three detectives, without knowing which is which.

    python playtests/table.py serve <baseline|challenger|main> <folder>     one per engine, keeps running
    python playtests/table.py new <folder> <story>=<case file>:<opening>
    python playtests/table.py say <folder> <answers.json>                   {"story_A": "my answer", ...}, waits for all of them

Each story is dealt to the engines as A, B and C in a random order, kept in
<folder>/key.json. The player holds facts, not lines: the same question gets
the same truth or the same lie whenever it comes, so a different order of
questions does not break the game.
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
ENGINES = ("baseline", "challenger", "main")


def serve(name: str, folder: Path) -> None:
    from engines import load
    # One engine per process; a second case gets its own copy of it.
    engines, busy = {}, set()

    def reply(path: Path, game: dict) -> None:
        started = time.time()
        try:
            with contextlib.redirect_stdout(open("/dev/null", "w")):
                said = engines[game["case"]].next_line(game["lines"])
        except Exception:  # noqa: BLE001
            print(path.name, traceback.format_exc(), file=sys.stderr, flush=True)
            busy.discard(path)
            return
        game["lines"].append({"who": "investigator", "text": said})
        game["seconds"].append(round(time.time() - started, 1))
        path.write_text(json.dumps(game, ensure_ascii=False, indent=1), encoding="utf-8")
        busy.discard(path)

    with ThreadPoolExecutor(6) as ex:
        while not (folder / "stop").exists():
            key = json.loads((folder / "key.json").read_text()) if (folder / "key.json").exists() else {}
            for stem, engine in key.items():
                path = folder / f"{stem}.json"
                if engine != name or path in busy:
                    continue
                try:
                    game = json.loads(path.read_text(encoding="utf-8"))
                except ValueError:
                    continue
                if game["case"] not in engines:
                    engines[game["case"]] = load(name, game["case"])
                if game["lines"][-1]["who"] == "suspect":
                    busy.add(path)
                    ex.submit(reply, path, game)
            time.sleep(0.5)


def new(folder: Path, spec: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    story, rest = spec.split("=", 1)
    case, opening = rest.split(":", 1)
    kept = folder / "key.json"
    key = json.loads(kept.read_text()) if kept.exists() else {}
    for letter, engine in zip("ABC", random.sample(ENGINES, 3)):
        (folder / f"{story}_{letter}.json").write_text(json.dumps(
            {"case": case, "lines": [{"who": "investigator", "text": opening}], "seconds": []}))
        key[f"{story}_{letter}"] = engine
    kept.write_text(json.dumps(key))


def say(folder: Path, answers: dict) -> None:
    for stem, text in answers.items():
        path = folder / f"{stem}.json"
        game = json.loads(path.read_text(encoding="utf-8"))
        assert game["lines"][-1]["who"] == "investigator", stem
        game["lines"].append({"who": "suspect", "text": text})
        path.write_text(json.dumps(game, ensure_ascii=False, indent=1), encoding="utf-8")
    left = set(answers)
    while left:
        for stem in sorted(left):
            try:
                game = json.loads((folder / f"{stem}.json").read_text(encoding="utf-8"))
            except ValueError:
                continue
            if game["lines"][-1]["who"] == "investigator":
                print(f"{stem}: {game['lines'][-1]['text']}\n", flush=True)
                left.discard(stem)
        time.sleep(1)


if __name__ == "__main__":
    what, folder = sys.argv[1], Path(sys.argv[3] if sys.argv[1] == "serve" else sys.argv[2]).resolve()
    if what == "serve":
        serve(sys.argv[2], folder)
    elif what == "new":
        new(folder, sys.argv[3])
    else:
        say(folder, json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")))
