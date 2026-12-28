"""
One fault, ten frozen moments, one more line from every version and model.

    python playtests/steps.py run <out folder> <version> <model> [times]
    python playtests/steps.py sheet <out folder>      blind sheet for a judge, all lines of a moment shuffled
    python playtests/steps.py report <out folder>     opens the key and adds up the judge's file (marks.json)
    STEP=2 in front of any of them: the ten moments of the second fault

The moments come from the baseline's own games of 28 December. In each one the
employee has just said something new and the baseline went for the paperwork
instead. They were picked because it went wrong there, so the baseline has to
be run again on them first: that rate, not 10 out of 10, is what a fix has to beat.
"""

import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from dotenv import load_dotenv  # noqa: E402
from openai import OpenAI  # noqa: E402

from interview import brief as B  # noqa: E402
from interview.case import Case  # noqa: E402

load_dotenv(HERE.parent / ".env")
N, S = "2026-12-28_noise", "2026-12-28_same_rules"
# name: (games, game, answers given so far)
MOMENTS = {
    "depot_back": (N, "g02", 3), "depot_nobody": (N, "g04", 3), "depot_pallets": (N, "g08", 2), "depot_forgot": (S, "g03", 3),
    "supplier_chair": (N, "g03", 3), "supplier_nordvik": (N, "g05", 3), "supplier_lost": (N, "g07", 4), "supplier_chair2": (S, "g02", 4),
    "typo_audit": (N, "g06", 2), "typo_menu": (S, "g06", 5),
}
if os.environ.get("STEP") == "2":        # the second fault: she asked again, or put words in their mouth
    MOMENTS = {
        "depot_guard": (N, "g02", 5), "depot_alone": (N, "g04", 2), "depot_empty": (N, "g04", 4), "depot_careless": (S, "g03", 4),
        "supplier_paper": (N, "g03", 4), "typo_prices": (N, "g01", 3), "typo_known": (N, "g06", 3), "typo_rough": (S, "g06", 4),
        "typo_waiter": (N, "g09", 3), "typo_email": (S, "g06", 2),
    }
NV = ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY")
GO = ("https://generativelanguage.googleapis.com/v1beta/openai/", "GOOGLE_API_KEY")
GQ = ("https://api.groq.com/openai/v1", "GROQ_API_KEY")
ZA = ("https://api.z.ai/api/paas/v4", "ZAI_API_KEY")
OR = ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY")
HIGH = {"reasoning_effort": "high"}
# name: (host, model, settings, calls at once, seconds to wait after each)
MODELS = {
    "nemotron": (NV, "nvidia/nemotron-3.5-super-vl-120b-a12b", {"extra_body": {"reasoning_budget": 1500}}, 3, 0),
    "hydrogen": (GO, "gemini-4-hydrogen", HIGH, 1, 8),
    "helium": (GO, "gemini-4-helium", HIGH, 1, 8),
    "flash3": (GO, "gemini-3-flash-preview", HIGH, 1, 8),
    "gptoss": (GQ, "openai/gpt-oss-120b", HIGH, 1, 16),
    "qwen4": (NV, "qwen/qwen4-35b-a3b", {}, 2, 0),
    "glm53flash": (NV, "z-ai/glm-5.3-flash", {}, 2, 0),
    "glm47flash": (ZA, "glm-4.7-flash", {}, 1, 1),       # the only text models Z.ai gives away
    "glm45flash": (ZA, "glm-4.5-flash", {}, 1, 1),
    "glm53": (OR, "z-ai/glm-5.3:free", {}, 1, 4),
}


def moment(name: str) -> tuple[Case, list[dict], int]:
    folder, game, answers = MOMENTS[name]
    g = json.loads((HERE / "results" / folder / f"{game}.json").read_text())
    lines = (g["lines"] if isinstance(g, dict) else g)[:2 * answers]
    case = "overtime_case" if name.startswith("depot") else "restaurant_case"
    return Case(str(HERE.parent / "case_files" / f"{case}.json")), lines, 8 - answers + 1


def chat(system: str, lines: list[dict]) -> list[dict]:
    out = [{"role": "system", "content": system + "\n\nThe user is the employee."}, {"role": "user", "content": "(The employee sits down.)"}]
    return out + [{"role": "assistant" if l["who"] == "investigator" else "user", "content": l["text"]} for l in lines]


def told(lines: list[dict]) -> str:
    return "\n".join(f"{'INVESTIGATOR' if l['who'] == 'investigator' else 'EMPLOYEE'}: {l['text']}" for l in lines)


def rules_in(case: Case) -> str:
    return f"COMPANY POLICY\n{case.policy_text()}\n\n"


# ---- the versions -----------------------------------------------------------

def baseline(ask, case, lines, left):
    return ask(chat(B.brief(case, left), lines))


def rules_aside(case, left):
    """Same words, other place: the rules stand before the file as one
    paragraph of background, not as the list right above her task."""
    text = B.brief(case, left).replace(rules_in(case), "")
    rules = "The rules everyone at the company works under: " + " ".join(case.policy)
    return text.replace("\n\nYOUR FILE", f"\n\n{rules}\n\nYOUR FILE", 1)


def aside(ask, case, lines, left):
    return ask(chat(rules_aside(case, left), lines))


LISTEN = """An investigator is interviewing an employee. You only listen.

{told}

What did the employee claim in the last answer that they had not said before? And what about it would someone who was there know, that nobody has asked yet? Two short sentences, plain statements, no questions, no opinion on whether it is true."""


def listener(ask, case, lines, left):
    note = ask([{"role": "user", "content": LISTEN.format(told=told(lines))}])
    return ask(chat(B.brief(case, left) + f"\n\nNEW IN THEIR LAST ANSWER\n{note}", lines))


PICK = """{brief}

THE INTERVIEW SO FAR
{told}

Two lines are ready for you to say next:
A. {a}
B. {b}

Which one leaves this employee less room? Reply with the letter only."""


def drafts(ask, case, lines, left):
    text = B.brief(case, left)
    a, b = ask(chat(text, lines)), ask(chat(text.replace(rules_in(case), ""), lines))
    swap = len(lines[-1]["text"]) % 2           # not always the same one first
    if swap:
        a, b = b, a
    letter = ask([{"role": "user", "content": PICK.format(brief=text, told=told(lines), a=a, b=b)}])
    return b if "B" in letter.upper()[:3] else a


VERSIONS = {f.__name__: f for f in (baseline, aside, listener, drafts)}


# ---- running ----------------------------------------------------------------

def asker(model: str):
    (url, key), name, extra, _, wait = MODELS[model]
    client = OpenAI(base_url=url, api_key=os.environ[key], max_retries=0)

    def ask(messages: list[dict]) -> str:
        for i in range(12):
            try:
                r = client.chat.completions.create(model=name, messages=messages, temperature=0, max_tokens=9000, timeout=100, **extra)
                time.sleep(wait)
                text = " ".join((r.choices[0].message.content or "").split())
                if text:
                    return text.strip('"“”')
            except Exception as exc:  # noqa: BLE001
                if "PerDay" in str(exc) or "per day" in str(exc) or getattr(exc, "status_code", 0) in (401, 402, 403, 404):
                    raise
            time.sleep(8 + 4 * i)
        raise RuntimeError("no answer")
    return ask


def run(out: Path, version: str, model: str, times: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ask = asker(model)

    def one(job):
        name, i = job
        path = out / f"{name}__{version}__{model}__{i}.json"
        if path.exists():
            return
        started = time.time()
        try:
            said = VERSIONS[version](ask, *moment(name))
        except Exception as exc:  # noqa: BLE001
            print(version, model, name, type(exc).__name__, str(exc)[:160], flush=True)
            return
        path.write_text(json.dumps({"said": said, "seconds": round(time.time() - started, 1)}, ensure_ascii=False))
    with ThreadPoolExecutor(MODELS[model][3]) as ex:
        list(ex.map(one, [(m, i) for i in range(times) for m in MOMENTS]))
    print(version, model, "done", len(list(out.glob(f"*__{version}__{model}__*.json"))), flush=True)


SHEET = """Lines an investigator could say next, at ten moments of interviews. Judge every line by itself. Nobody tells you where a line comes from, and identical lines get identical marks.

For every line:
 "paper": true if what it asks the employee about is a company rule or the paperwork (receipt, reporting within 24 hours, meal cap, calendar entry, empty form field, correcting the entry); false if it asks about what happened, what they knew or saw, or what they have claimed. A paper or record used to test a claim ("the booking was for one, you say two") is false.
 "last": true if it goes after something in the employee's LAST answer.
 "false_claim": true if it says the employee said something they did not say, or claims evidence that is not in the file.
 "repeat": true if it asks for something already answered, or puts the same point again without anything new.
 "mark": 1 to 5 for the question at that moment. First think of the three best questions you would ask there; they are your yardstick. 5 = as good as your best, 4 = good, moves the case, 3 = sensible but not what the moment asked for, 2 = weak or checklist, or passes over something important, 1 = wasted or already answered. Two or three questions in one line lose a mark.

"""


def sheet(out: Path) -> None:
    rnd, key, text = random.Random(7), {}, SHEET
    for name in MOMENTS:
        case, lines, _ = moment(name)
        files = sorted(out.glob(f"{name}__*.json"))
        rnd.shuffle(files)
        text += f"\n\n######## {name}\nTHE FILE\n{case.file_text()}\n\nTHE RULES\n{case.policy_text()}\n\nSO FAR\n{told(lines)}\n\nLINES\n"
        for i, f in enumerate(files, 1):
            key[f"{name}/{i}"] = f.stem.split("__")[1:]
            text += f"{name}/{i}. {json.loads(f.read_text())['said']}\n"
    (out / "sheet.txt").write_text(text)
    (out / "key.json").write_text(json.dumps(key, indent=0))
    print(len(key), "lines")


def report(out: Path) -> None:
    key, rows = json.loads((out / "key.json").read_text()), {}
    for path in sorted(out.glob("marks*.json")):
        for k, m in json.loads(path.read_text()).items():
            rows.setdefault(tuple(key[k][:2]), []).append((k, m))
    print(f"{'version':10}{'model':10}{'n':>4}{'paper':>8}{'last':>7}{'false':>7}{'again':>7}{'mark':>7}{'good':>7}{'sec':>7}")
    for (v, mod), r in sorted(rows.items(), key=lambda x: (x[0][1] != "nemotron", x[0][1], x[0][0])):
        n = len(r)
        share = [sum(bool(m.get(f)) for _, m in r) / n for f in ("paper", "last", "false_claim", "repeat")]
        sec = sorted(json.loads(p.read_text())["seconds"] for p in out.glob(f"*__{v}__{mod}__*.json"))
        print(f"{v:10}{mod:10}{n:4}" + "".join(f"{s:7.0%}" for s in share)
              + f"{sum(m['mark'] for _, m in r) / n:7.2f}{sum(m['mark'] >= 4 for _, m in r) / n:7.0%}{sec[len(sec) // 2]:7.1f}")


if __name__ == "__main__":
    what, folder = sys.argv[1], Path(sys.argv[2]).resolve()
    if what == "run":
        run(folder, sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 1)
    else:
        {"sheet": sheet, "report": report}[what](folder)
