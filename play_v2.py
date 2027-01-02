"""Play V2 in the terminal, with everything it thinks on show:

    python play_v2.py               the judge's form, the points and her directions after every answer
    python play_v2.py --quiet       only the conversation and the two endings, as a player would know them
"""

import sys

from interview.llm import ModelUnavailable
from v2.case import DEFAULT_CASE_PATH
from v2.engine import Game

ENDING = {"CAUGHT": "arrested", "POLICY_VIOLATION_ONLY": "policy violation", "NOT_PROVEN": "walks free"}


def row(label: str, s: dict) -> str:
    points = "  ".join(f"{k} {v}" for k, v in s["points"].items())
    return f"  {label:<10} {points}   -> {ENDING[s['outcome']]}" + (f"  (penalty {s['penalty']})" if s["penalty"] else "")


def show(r: dict) -> None:
    f = r["judge"]
    print("\n  JUDGE")
    print(f"    answered: {'yes' if f['answered'] else 'NO'}" + ("" if f["conduct"] == "fine" else f", {f['conduct']}"))
    for s in f["said"]:
        print(f"    {s['charge']} {s['effect']}: \"{s['words']}\"" + ("" if s["new"] else " (already said)"))
    for w in f["loose"]:
        print(f"    not placed yet: \"{w}\"")
    for c in f["clashes"]:
        print(f"    clash: \"{c['earlier']}\" / \"{c['now']}\"")
    for a in f["accounts"]:
        print(f"    account of {a['charge']}: " + ("holds" if a["told"] and a["fits"] and a["steady"] else f"not enough, missing: {a['missing']}")
              + (f"; to ask {a['place']}: {a['ask']}" if a["place"] != "none" else "; nobody can be asked"))
    if r["choice"]:
        print("  DANA")
        for w in r["ways"]:
            print(f"    {w}")
        print(f"    chose {r['choice']['letter']}: {r['choice']['lever']}")


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--quiet"]
    quiet = "--quiet" in sys.argv
    game = Game(args[0] if args else DEFAULT_CASE_PATH)
    raw = game.case.raw
    print("\n" + raw.get("player_situation", "").replace("**", ""))
    for t in raw.get("player_timeline", []):
        print(f"  {t['when']}: {t['what']}".replace("**", ""))
    print(f"\n{game.max_questions} questions.\n\nDana: {game.opening()}")
    while not game.ended:
        try:
            answer = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not answer:
            continue
        try:
            r = game.turn(answer)
        except ModelUnavailable as exc:
            print(f"  [no model answered, send it again: {exc}]")
            continue
        if quiet:
            print(f"  [now: {ENDING[r['now']['outcome']]}; if it all comes out: {ENDING[r['potential']['outcome']]}]")
        else:
            show(r)
            print(row("now", r["now"]))
            print(row("potential", r["potential"]))
            print(f"  {r['seconds']}s, of which the judge {r['judge_seconds']}s")
        print(f"\nDana: {r['next_line']}")
    while True:
        try:
            v = game.resolve()
            break
        except ModelUnavailable as exc:
            print(f"  [no model answered: {exc}]")
            try:
                input("  Enter to try again ")
            except (EOFError, KeyboardInterrupt):
                return
    print("\nAFTER THE INTERVIEW")
    for c in v["checks"]:
        print(f"  {c['place']}: {c['answer'] or 'could not say'}  [{c['result']}]")
    print()
    for c in v["charges"]:
        print(f"  {c['name']}: {c['in_room']} -> {c['final']}" + (f"  {c['why']}" if c["why"] else ""))
    print(row("final", v["final"]))
    print(f"\n{ENDING[v['outcome']].upper()}. {v['meaning']}")


if __name__ == "__main__":
    main()
