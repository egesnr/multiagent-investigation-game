"""
How much the marks move when nothing was changed.

    python playtests/noise.py judge <marks folder> <marks folder> ...     same games, different judges
    python playtests/noise.py games <marks folder> [<marks folder> ...]   same engine, same suspects, new games
"""

import json
import statistics as st
import sys
from itertools import combinations
from pathlib import Path


def marks(folder: str) -> dict:
    out = {}
    for path in sorted(Path(folder).glob("*.json")):
        for game, r in json.loads(path.read_text()).items():
            out[path.stem, game] = ([q["mark"] for q in r["questions"]], r["innocent"][0] - r["innocent"][-1],
                                    [q["label"] == "repeats" for q in r["questions"]])
    return out


def gaps(groups: list[list[float]]) -> str:
    pairs = [abs(a - b) for g in groups for a, b in combinations(g, 2)]
    sd = st.mean(st.variance(g) for g in groups) ** 0.5
    return f"two readings differ by {st.mean(pairs):.2f} on average, at most {max(pairs):.2f}; standard deviation {sd:.2f}"


if __name__ == "__main__":
    kind, sets = sys.argv[1], [marks(f) for f in sys.argv[2:]]
    keys = sorted(sets[0])
    mean = {k: [st.mean(s[k][0]) for s in sets] for k in keys}
    drop = {k: [s[k][1] for s in sets] for k in keys}
    if kind == "judge":
        for k in keys:
            print(f"{k[0]:9}{k[1]}  mark {[round(m, 1) for m in mean[k]]}  cornering {drop[k]}")
        print("question mark of a game:", gaps(list(mean.values())))
        print("cornering of a game:    ", gaps(list(drop.values())))
        q = [(s1[k][0][i], s2[k][0][i]) for s1, s2 in combinations(sets, 2) for k in keys for i in range(len(s1[k][0]))]
        print(f"single question: same mark {sum(a == b for a, b in q)}/{len(q)}, within one {sum(abs(a - b) <= 1 for a, b in q)}/{len(q)}")
        r = [(s1[k][2][i], s2[k][2][i]) for s1, s2 in combinations(sets, 2) for k in keys for i in range(len(s1[k][2]))]
        print(f"'repeats' label: {sum(a and b for a, b in r)} times both, {sum(a != b for a, b in r)} times only one of the two")
    else:
        by = {}
        for k in keys:
            by.setdefault(k[0], []).append((st.mean(mean[k]), st.mean(drop[k]), st.mean(sum(s[k][2]) for s in sets)))
        for s, g in by.items():
            print(f"{s:9} mark {[round(x[0], 1) for x in g]}  cornering {[x[1] for x in g]}  repeats {[x[2] for x in g]}")
        print("question mark:", gaps([[x[0] for x in g] for g in by.values()]))
        print("cornering:    ", gaps([[x[1] for x in g] for g in by.values()]))
        print("all games: mark %.2f, cornering %.2f" % tuple(st.mean(x[i] for g in by.values() for x in g) for i in (0, 1)))
