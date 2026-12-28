"""python playtests/run_moments.py <baseline|challenger|main> <out folder> [times] [moment,moment]"""

import contextlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engines import load  # noqa: E402
from moments import MOMENTS  # noqa: E402

name, out, times = sys.argv[1], Path(sys.argv[2]).resolve(), int(sys.argv[3]) if len(sys.argv) > 3 else 3
out.mkdir(parents=True, exist_ok=True)
engine = load(name)


def run(moment: str) -> None:
    path = out / f"{name}__{moment}.json"
    if path.exists():
        return
    lines = [{"who": "investigator" if i % 2 == 0 else "suspect", "text": t} for i, t in enumerate(MOMENTS[moment][1])]
    said, took = [], []
    for _ in range(times):
        started = time.time()
        try:
            with contextlib.redirect_stdout(open("/dev/null", "w")):
                said.append(engine.next_line(lines))
        except Exception as exc:  # noqa: BLE001
            print(f"{name} {moment} FAILED {type(exc).__name__}: {str(exc)[:300]}", file=sys.stderr, flush=True)
            continue
        took.append(round(time.time() - started, 1))
    if said:
        path.write_text(json.dumps({"engine": name, "moment": moment, "said": said, "seconds": took}, ensure_ascii=False, indent=1))
    print(name, moment, len(said), took, file=sys.stderr, flush=True)


which = sys.argv[4].split(",") if len(sys.argv) > 4 else list(MOMENTS)
with ThreadPoolExecutor(3) as ex:
    list(ex.map(run, which))
