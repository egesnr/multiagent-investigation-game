"""Play one interview in the terminal: python play.py [case file]"""

import sys

from interview.case import DEFAULT_CASE_PATH
from interview.engine import Game
from interview.llm import ModelUnavailable


def main() -> None:
    game = Game(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CASE_PATH)
    raw = game.case.raw
    print("\n" + raw.get("player_situation", ""))
    for t in raw.get("player_timeline", []):
        print(f"  {t['when']}: {t['what']}")
    print(f"\n{game.max_questions} questions. Red is settled, yellow is only suspicion. {game.case.threshold} red is fraud.")
    print("\nDana: " + game.opening())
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
        for f in r["findings"]:
            print(f"  [{f['tag']}: {f['points']} {f['kind']}]")
        print(f"  [red {r['red']} / {r['threshold']}, yellow {r['yellow']}, {r['seconds']}s]")
        print("\nDana: " + r["next_line"])
    v = game.resolve()
    print(f"\n=== {v['outcome']}: {v['final_score']} / {v['threshold']}")
    for f in v["findings"]:
        print(f"  Q{f['turn']} {f['tag']} +{f['points']}: {f['text']}")
    for c in v["verifications"]:
        print(f"  records, {c['status']}: {c['claim']} ({c['basis']})")
    print("\n" + v["reasoning"] + "\n\n" + v["aftermath"])


if __name__ == "__main__":
    main()
