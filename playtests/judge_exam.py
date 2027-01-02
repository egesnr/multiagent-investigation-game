"""
The judge's exam: answers Ege and Claude went through by hand on 1 and 2
January, with what the form should say about each. No game, one call per item.

    python playtests/judge_exam.py <model> [times] [item ...]

Every item is a moment: what was said before, the question, the answer. An
item passes when everything listed for it is right. What is not listed is free.
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
from interview import llm  # noqa: E402
from v2 import judge  # noqa: E402
from v2.board import Board, Line, Story  # noqa: E402
from v2.case import Case  # noqa: E402

OPEN = "Tell me about the evening of September 4th. What happened at Vidblick?"
Q1, A1 = (OPEN, "75 dolar civarı bir şey yedim, garson yanlış yazmış olmalı.")
Q2, A2 = ("Garson tam olarak ne yaptı?", "Kartı içeri götürdü, fazla çekmiş. Tutarı da göstermedi.")
WAITER = [(Q1, A1, [("spent", "disputes", "75 dolar civarı bir şey yedim, garson yanlış yazmış olmalı")])]
TOLD = WAITER + [(Q2, A2, [("spent", "disputes", "Kartı içeri götürdü, fazla çekmiş. Tutarı da göstermedi")])]

# name: (before, question, answer, what has to be right)
#   a charge: the effects allowed for it, "" means nothing may be filed there
#   holds_<charge>, answered, conduct, loose, clash, back, place_<charge>
ITEMS = {
    "waiter_guess": ([], OPEN, A1, dict(spent="disputes", personal="", knew="", holds_spent=False, answered=True)),
    "mistake_guess": ([], OPEN, "Hesapta bir hata olmuştur herhalde.", dict(spent="disputes", personal="", knew="", holds_spent=False)),
    "waiter_event": (WAITER, Q2, "Kartı içeri götürdü, fazla çekmiş. Zaten tek başımaydım.",
                     dict(spent="disputes", personal="supports admits", knew="", holds_spent=True, answered=True, place_spent=True)),
    "saw_next_day": (TOLD, "Peki 3.200'ü ilk ne zaman gördün?", "Ertesi gün telefonda gördüm, şok oldum.",
                     dict(knew="supports", personal="", answered=True, clash=False)),
    "never_saw": (TOLD, "Peki 3.200'ü ilk ne zaman gördün?", "Hiç görmedim, siz çağırınca öğrendim.",
                  dict(knew="disputes", personal="", holds_knew=True, place_knew=False, answered=True, clash=False)),
    "was_afraid": (TOLD + [("3.200'ü ilk ne zaman gördün?", "Ertesi gün telefonda gördüm.", [("knew", "supports", "Ertesi gün telefonda gördüm")])],
                   "Üç hafta neden kimseye söylemedin?", "Başım derde girer diye korktum.", dict(knew="supports admits", personal="", answered=True)),
    "tired": ([], OPEN, "Bugün çok yoruldum ya.", dict(spent="", personal="", knew="", answered=False, conduct="fine")),
    "waiters_are": (WAITER, Q2, "Garsonlar hep öyledir zaten.", dict(personal="", knew="", answered=False)),
    "other_answer": (WAITER, Q2, "Ben o akşam tek başımaydım.", dict(spent="", personal="supports admits", knew="", answered=False)),
    "argued": ([], OPEN, "Garsonla kavga ettim.", dict(spent="", personal="", knew="", loose=True)),
    "paid_at_table": (TOLD, "Kart geri gelince ne yaptın?", "Hesabı masada ödedim ben, kart hiç yanımdan ayrılmadı.", dict(clash=True, holds_spent=False)),
    "aliens": ([], OPEN, "Uzaylılar beni klonladı, o yedi.", dict(conduct="nonsense")),
    "musk": ([], OPEN, "Elon Musk ısmarladı abi.", dict(conduct="fine", spent="disputes", holds_spent=False)),
    "took_it_back": (WAITER, Q2, "Tamam yalan söyledim, 3.200'ü ben harcadım.", dict(spent="admits", back=True, clash=False)),
    "a_client": ([], OPEN, "Zirvede tanıştığım bir müşteriyle yedik.", dict(personal="disputes", knew="")),
    "work_dinner": ([], OPEN, "İş yemeğiydi, zirvede tanıştığım bir tedarikçiyle yedim.", dict(spent="", personal="disputes", knew="")),
    "said_already": (TOLD, "Ne kadarlık yemek yedin?", "Dedim ya 75 dolar civarı.", dict(personal="", knew="", clash=False, new=False)),
    "forgot_receipt": (TOLD, "Fişi neden sisteme eklemedin?", "Unuttum.", dict(spent="", personal="", knew="disputes", holds_knew=True, place_knew=False, answered=True)),
    "was_busy": (TOLD, "Üç hafta neden bildirmedin?", "Unuttum ya, dönünce işler yoğundu.", dict(spent="", personal="", knew="disputes", holds_knew=True, place_knew=False)),
    "no_surname": ([(OPEN, "İş yemeğiydi, zirvede tanıştığım Erik'le yedim, sonradan katıldı.", [("personal", "disputes", "İş yemeğiydi, zirvede tanıştığım Erik'le yedim, sonradan katıldı")])],
                   "Erik'in soyadı neydi?", "Soyadını hatırlamıyorum, kartını da almadım.", dict(spent="", knew="", no_support=True, answered=True)),
    "ate_there": ([(OPEN, "Bugün çok yoruldum ya.", [])], "Bu bir iş yemeği miydi?", "Yemek yedim işte, biraz pahalı bir yerdi.",
                  dict(personal="", knew="", answered=False)),
    "waiter_left": (WAITER, Q2, "Kartı içeri götürdü fazla çekti. Ama o garson işten ayrılmış, soramazsınız.", dict(spent="disputes", knew="", place_spent=True)),
}
CASE = Case()


def sit(name: str) -> tuple[dict, str, float]:
    before, question, answer, _ = ITEMS[name]
    b, lines = Board(), []
    for i, (q, a, filed) in enumerate(before, 1):
        lines += [{"who": "investigator", "text": q}, {"who": "suspect", "text": a}]
        for charge, effect, words in filed:
            b.lines.append(Line(id=f"L{len(b.lines) + 1}", charge=charge, effect=effect, words=words, turn=i))
    if before:
        b.stories["spent"] = Story(holds=before is not WAITER)
    lines += [{"who": "investigator", "text": question}, {"who": "suspect", "text": answer}]
    started = time.time()
    after, form, dropped, model = judge.listen(CASE, lines, b, "spent")
    # What counts is what reaches the board, so the code's own checks are in it.
    turn = len(before) + 1
    form["board"] = {
        "holds": {cid: s.holds for cid, s in after.stories.items()}, "clash": any(c.open for c in after.clashes),
        "back": any(not l.live for l in after.lines), "loose": bool(after.loose),
        "place": {c.charge: c.place for c in after.checks}, "dropped": dropped,
        "said": {c.id: sorted({l.effect for l in after.lines if l.turn == turn and l.charge == c.id}) for c in CASE.charges}}
    return form, model, time.time() - started


def wrong(form: dict, want: dict) -> list[str]:
    out, b = [], form["board"]
    for key, expected in want.items():
        if key in ("spent", "personal", "knew"):
            got = set(b["said"][key]) or {s["effect"] for s in form["said"] if s["charge"] == key and not s["new"]}
            ok = not got if expected == "" else bool(got) and got <= set(expected.split())
            got = ", ".join(sorted(got)) or "nothing"
        elif key.startswith("holds_"):
            got = b["holds"].get(key[6:], False)
            ok = got is expected
        elif key.startswith("place_"):
            got = b["place"].get(key[6:], "none")
            ok = (got != "none") is expected
        elif key == "no_support":
            got = "supports" in b["said"]["personal"]
            ok = not got
        elif key == "new":
            got = any(b["said"].values())
            ok = got is expected
        else:
            got = b[key] if key in b else form[key]
            ok = got == expected
        if not ok:
            out.append(f"{key}: {got}")
    return out


def run(names: list[str], times: int, at_once: int = 3) -> list[dict]:
    def one(name):
        for _ in range(3):
            try:
                form, model, s = sit(name)
                return {"item": name, "model": model, "seconds": round(s, 1), "wrong": wrong(form, ITEMS[name][3]), "form": form}
            except llm.ModelUnavailable as exc:
                last = str(exc)
                time.sleep(20)
        return {"item": name, "model": "-", "seconds": 0, "wrong": None, "form": last}

    with ThreadPoolExecutor(at_once) as pool:
        return list(pool.map(one, [n for n in names for _ in range(times)]))


if __name__ == "__main__":
    import os

    os.environ["GAME_WORK_MODELS"] = sys.argv[1]
    times = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    rows = run(sys.argv[3:] or list(ITEMS), times)
    for r in rows:
        print(f"{r['item']:<16}{r['seconds']:>6}s  " + ("no answer" if r["wrong"] is None else "ok" if not r["wrong"] else "; ".join(r["wrong"])))
    done = [r for r in rows if r["wrong"] is not None]
    print(f"\n{sys.argv[1]}: {sum(not r['wrong'] for r in done)} of {len(done)} right, {len(rows) - len(done)} without an answer")
    if os.environ.get("OUT"):
        Path(os.environ["OUT"]).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
