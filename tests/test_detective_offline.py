"""
Offline test of the detective engine's plumbing: no API calls.

A fake model answers every call with a plausible, hand-written reply so the
whole loop runs: plan, gate, mind, scoring, evidence ledger, speaker checks,
records check, ending. Run:  python -m pytest tests/test_detective_offline.py -q
"""

import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["DETECTIVE_LOG_DIR"] = tempfile.mkdtemp()

from detective import llm, scoring  # noqa: E402
from detective.case import Case  # noqa: E402
from detective.engine import Game  # noqa: E402


def _latest_answer(messages):
    user = messages[-1]["content"]
    m = re.search(r"THEIR LATEST ANSWER \(to your question \"(.*?)\"\):\n(.*?)\n\nQuestions left", user, re.S)
    return m.group(2).strip() if m else ""


def make_fake(script):
    """script: list of dicts, one per mind call, describing what the mind returns."""
    calls = {"mind": 0}

    def fake(label, messages, schema):
        if label == "planner":
            return {
                "hypotheses": [
                    {"id": "H1", "explanation": "Terminal error: the meal cost about $320", "status": "open"},
                    {"id": "H2", "explanation": "Knowing expensive solo dinner on the company card", "status": "open"},
                ],
                "elements": [
                    {"id": "E1", "description": "Paperwork breaches", "status": "proven_by_file"},
                    {"id": "E2", "description": "Knew the amount when paying", "status": "contested"},
                ],
                "topics": [
                    {"name": "the order", "goal": "what exactly was ordered"},
                    {"name": "the amount", "goal": "how they know what it should have been"},
                    {"name": "the payment", "goal": "what they saw when paying"},
                ],
                "evidence": [{"fact_id": "solo_dinner", "plan": "after they describe who was there"}],
                "strategy": "Get the order on record before showing anything.",
            }
        if label == "reality gate":
            user = messages[-1]["content"]
            answer = user.split("Suspect input:\n", 1)[1].strip()
            if answer.startswith("*hands over"):
                return {"analysis_text": "", "actions": [{"action": "hand over receipt", "allowed": False}],
                        "blocked_message": "There is no receipt in the room."}
            return {"analysis_text": answer, "actions": [], "blocked_message": None}
        if label == "mind":
            i = calls["mind"]
            calls["mind"] += 1
            step = script[min(i, len(script) - 1)]
            ans = _latest_answer(messages)
            reading = step["reading"](ans)
            return {
                "reading": reading,
                "hypotheses": [], "elements": [], "topics": [],
                "move": step["move"],
                "next_intention": "keep going",
            }
        if label in ("speaker", "speaker retry"):
            user = messages[-1]["content"]
            move = json.loads(user.split("THE MOVE:\n", 1)[1].split("\n\n", 1)[0])
            return {"line": move["content"]}
        if label == "records check":
            claims = json.loads(messages[-1]["content"].split("CLAIMS TO CHECK:\n", 1)[1].split("\n\nTRANSCRIPT", 1)[0])
            out = []
            for c in claims:
                if "320" in c["quote"]:
                    out.append({"commitment_id": c["commitment_id"], "status": "disproved",
                                "fact_ids": ["itemized_bill_content"], "reason": "bill sums to $3,200"})
                elif "one glass" in c["quote"]:
                    out.append({"commitment_id": c["commitment_id"], "status": "disproved",
                                "fact_ids": ["itemized_bill_content", "invented_fact"], "reason": "two bottles"})
                else:
                    out.append({"commitment_id": c["commitment_id"], "status": "disproved",
                                "fact_ids": [], "reason": "no record named"})
            return {"verifications": out}
        if label == "state of mind":
            return {"reason": "never conceded"}
        if label == "line review":
            return {"separate_questions": 1}
        if label == "aftermath":
            return {"confidence": "high", "reasoning": "r", "aftermath": "a"}
        raise AssertionError(f"unexpected call {label}")

    return fake


def test_full_game_typo_liar(tmp_path):
    case_src = ROOT / "case_files" / "restaurant_case.json"
    case_path = tmp_path / "case.json"
    case_path.write_text(case_src.read_text(encoding="utf-8"), encoding="utf-8")

    script = [
        # A1: the central defense, checkable by the itemized bill
        {"reading": lambda a: {"statements": [
            {"quote": "the bill was supposed to be around 320 dollars", "topic": "the amount",
             "role": "central_defense", "specific": True, "checkable_by": "restaurant_itemized_bill", "material": True},
            {"quote": "this was never said", "topic": "the amount", "role": "defense_detail",
             "specific": True, "checkable_by": "restaurant_itemized_bill", "material": True}]},
         "move": {"type": "lock", "topic": "the order", "intent": "get the order", "content": "What exactly did you order?"}},
        # A2: a checkable detail, plus a conflict with an earlier answer
        {"reading": lambda a: {"statements": [
            {"quote": "one glass of house red", "topic": "the order", "role": "defense_detail",
             "specific": True, "checkable_by": "restaurant_itemized_bill", "material": True}],
            "inconsistencies": [{"quote": "one glass of house red", "conflicts_with": "earlier:some wine",
                                 "material": False, "explanation": "minor"},
                                {"quote": "one glass of house red", "conflicts_with": "fact:not_a_fact",
                                 "material": True, "explanation": "ungrounded"}]},
         "move": {"type": "disclose", "topic": "who was there", "intent": "show the table", "disclose_fact_id": "solo_dinner",
                  "content": "The table was booked for one. Who else was with you?"}},
        # A3: refusal on a material subject
        {"reading": lambda a: {"answered_the_question": "no", "refusal": {"subject": "who was there", "material": True}},
         "move": {"type": "consequence", "topic": "who was there", "intent": "warn",
                  "content": "Refusing to answer about your own card counts against you. Who was with you?"}},
        # A4: refusal again after the warning
        {"reading": lambda a: {"answered_the_question": "no", "refusal": {"subject": "who was there", "material": True}},
         "move": {"type": "disclose", "topic": "who was there", "disclose_fact_id": "solo_dinner",
                  "intent": "already shown: must be downgraded", "content": "Tell me about the evening."}},
    ]
    llm.set_fake_responder(make_fake(script))
    try:
        game = Game(case_path=str(case_path), max_questions=4)
        assert Path(str(case_path).replace(".json", ".plan.json")).exists()
        q = game.opening()
        assert "3,200" in q

        blocked = game.turn("*hands over the receipt*")
        assert blocked["blocked"] and game.state.question_count == 0

        r1 = game.turn("I went for a steak and some wine, the bill was supposed to be around 320 dollars.")
        assert [f["tag"] for f in r1["findings"]] == ["TO BE CHECKED"]
        assert r1["findings"][0]["points"] == 24  # 40% of 60
        assert any(c.quote.startswith("the bill") for c in game.state.notebook.commitments)
        assert not any(c.quote == "this was never said" for c in game.state.notebook.commitments)

        r2 = game.turn("Just a steak and one glass of house red.")
        tags = sorted((f["tag"], f["points"]) for f in r2["findings"])
        assert tags == [("CONTRADICTION", 5), ("TO BE CHECKED", 12)], tags
        assert game.state.notebook.evidence[[e.fact_id for e in game.state.notebook.evidence].index("solo_dinner")].shown

        r3 = game.turn("I'm not answering that.")
        assert [(f["tag"], f["points"]) for f in r3["findings"]] == [("EVASION", 10)]
        assert "who was there" in game.state.notebook.warned_subjects

        r4 = game.turn("Still not answering.")
        assert [(f["tag"], f["points"]) for f in r4["findings"]] == [("EVASION", 15)]
        assert r4["ended"] and r4["next_line"].startswith("That concludes")

        verdict = game.resolve()
        # central disproved (60) + order detail disproved (30) + 5 + 10 + 15 = 120
        assert verdict["final_score"] == 120, verdict
        assert verdict["outcome"] == "CAUGHT"
        statuses = {v["claim"]: v["status"] for v in verdict["verifications"]}
        assert statuses["one glass of house red"] == "DISPROVED"
    finally:
        llm.set_fake_responder(None)


def test_quote_grounding():
    assert scoring.quote_in("i didnt check my statements", "I didn't check my statements, I was busy")
    assert scoring.quote_in("the bill was supposed to be around 320", "and the bill was supposed to be around 320 dollars.")
    assert not scoring.quote_in("I ordered two bottles", "I had a steak and some wine")
    # any length, any alphabet, whole words only
    assert scoring.quote_in("Yes.", "yes") and scoring.quote_in("Evet", "Evet, öyle oldu.")
    assert scoring.quote_in("şirket ödesin istedim", "Açıkçası şirket ödesin istedim")
    assert scoring.quote_in("я знал", "Да, я знал об этом")
    assert not scoring.quote_in("art", "the party was fun") and not scoring.quote_in("", "anything")


def test_outcomes():
    case = Case.load()
    assert scoring.outcome(case, 85, knowing_spend_admitted=False, central_disproved=False,
                           contradiction_stood=False, refused=False) == "CAUGHT"
    assert scoring.outcome(case, 10, knowing_spend_admitted=True, central_disproved=False,
                           contradiction_stood=False, refused=False) == "POLICY_VIOLATION_ONLY"
    assert scoring.outcome(case, 30, knowing_spend_admitted=False, central_disproved=False,
                           contradiction_stood=False, refused=False) == "NOT_PROVEN"



def test_conflict_explained_comes_back_off():
    from detective.state import GameState, Reading, InconsistencyOut, ConflictUpdate
    case = Case.load()
    st = GameState(case_path=case.path)
    st.transcript = [{"role": "investigator", "text": "q1"}, {"role": "suspect", "text": "I traveled alone"}]
    st.question_count = 1
    r = Reading(inconsistencies=[InconsistencyOut(quote="I traveled alone", conflicts_with="fact:colleague_on_trip",
                                                  material=True, explanation="a colleague was on the trip")])
    new, _ = scoring.apply_reading(st, case, r, "I traveled alone", None, None)
    assert [(f.tag, f.points) for f in new] == [("CONTRADICTION", 15)]
    st.transcript += [{"role": "investigator", "text": "q2"},
                      {"role": "suspect", "text": "I meant nobody travelled with me, others may have been there"}]
    st.question_count = 2
    r2 = Reading(conflict_updates=[ConflictUpdate(id="i1", outcome="explained")])
    scoring.apply_reading(st, case, r2, st.transcript[-1]["text"], "probe", None)
    assert scoring.score(st) == 0 and st.notebook.inconsistencies[0].status == "explained"


def _intent_game(som, second=True):
    """One turn in which the mind flags intent and the independent reader
    answers `som` (a dict, or an exception to raise)."""
    from detective.mind import confirm_intent
    from detective.state import GameState, MindOut, Reading
    answer = "alpha beta gamma delta"
    st = GameState(case_path="x", question_count=1, transcript=[
        {"role": "investigator", "text": "q"}, {"role": "suspect", "text": answer}])
    out = MindOut(reading=Reading(intent_admission=answer))

    def fake(label, messages, schema):
        if label == "second reading":
            return {"verdict": "conveyed" if second else "not_conveyed"}
        assert label == "state of mind"
        if isinstance(som, Exception):
            raise som
        return som

    llm.set_fake_responder(fake)
    try:
        case = Case.load()
        notes = confirm_intent(case, st, out)
        scoring.apply_reading(st, case, out.reading, answer, None, None)
    finally:
        llm.set_fake_responder(None)
    return scoring.score(st), notes


def test_intent_needs_the_independent_reading():
    quote = "alpha beta gamma"
    booked = scoring.INTENT_ADMISSION
    assert _intent_game({"who_was_to_bear_it": "the_company", "bear_quote": quote})[0] == booked
    assert _intent_game({"concealed_to_escape_it": "conceded", "concealed_quote": quote})[0] == booked
    assert _intent_game({"who_was_to_bear_it": "the_company", "bear_quote": quote}, second=False)[0] == 0
    for som in [
        {"who_was_to_bear_it": "themselves", "bear_quote": quote},
        {"who_was_to_bear_it": "undecided"},
        {"concealed_to_escape_it": "denied"},
        {"who_was_to_bear_it": "the_company", "bear_quote": "words they never said"},
        RuntimeError("model down"),
    ]:
        points, notes = _intent_game(som)
        assert points == 0 and notes, som


def test_final_review_settles_intent_both_ways():
    from detective.judge import settle_intent
    from detective.state import Finding, GameState
    st = GameState(case_path="x")
    booked = Finding(turn=1, tag="ADMISSION", text="t", points=80, subject="intent")
    assert settle_intent(st, [booked], "") == []
    assert settle_intent(st, [booked], "q") == [booked]
    assert [f.points for f in settle_intent(st, [], "q")] == [80]


def test_a_harmful_line_is_never_said():
    from detective import speaker
    from detective.state import GameState, Move
    case = Case.load()
    held = next(iter(case.investigator_fact_ids()))
    clean = {"separate_questions": 1}

    def run(reviews):
        lines, seq = iter(["first", "second", "third"]), iter(reviews)
        llm.set_fake_responder(lambda label, m, s: next(seq) if label == "line review" else {"line": next(lines)})
        try:
            return speaker.speak(case, GameState(case_path="x"), Move(type="probe", content="c"))
        finally:
            llm.set_fake_responder(None)

    leak, ends = {"reveals_fact_ids": [held]}, {"ends_the_interview": True}
    assert run([clean])[0] == "first"
    assert run([leak, clean])[0] == "second"
    line, problems = run([leak, ends, {"unsupported_assertion": "x"}])
    assert line is None and len(problems) == 3
    assert run([{"separate_questions": 2}, leak, leak])[0] == "first"


def test_withdrawn_explanations():
    from detective.state import Commitment, GameState, Verification
    st = GameState(case_path="x")
    c = lambda i, w: Commitment(id=f"c{i}", turn=i, quote=f"story {i}", topic="t",  # noqa: E731
                                role="central_defense", material=True, withdrawn=w)
    bad = [Verification(commitment_id=f"c{i}", status="disproved", fact_ids=["f"]) for i in range(1, 5)]
    st.notebook.commitments = [c(1, True)]
    assert sum(f.points for f in scoring.settle(st, bad)[0]) == 24  # came clean
    st.notebook.commitments = [c(1, True), c(2, False)]
    assert sum(f.points for f in scoring.settle(st, bad)[0]) == 84  # swapped one lie for another


def test_never_giving_an_account_is_caught(monkeypatch):
    from detective import judge
    from detective.state import GameState, NarrativeOut, StateOfMindOut
    case = Case.load()
    monkeypatch.setattr(judge.llm, "call_json", lambda *a, **k: NarrativeOut())
    for gave, asked, want in [(False, 8, "CAUGHT"), (True, 8, "NOT_PROVEN"), (False, 2, "NOT_PROVEN")]:
        monkeypatch.setattr(judge, "read_state_of_mind", lambda c, s, g=gave: StateOfMindOut(gave_an_account=g))
        assert judge.resolve(case, GameState(case_path="x", question_count=asked))["outcome"] == want


def test_final_account_decides_what_was_withdrawn():
    from detective import judge
    from detective.state import Commitment, GameState
    st = GameState(case_path="x")
    st.notebook.commitments = [Commitment(id="c1", turn=1, quote="q", topic="t", role="central_defense", material=True)]
    llm.set_fake_responder(lambda *a: {"verifications": [{"commitment_id": "c1", "status": "withdrawn"}]})
    try:
        checked = judge.check_records(Case.load(), st)
    finally:
        llm.set_fake_responder(None)
    findings, _ = scoring.settle(st, checked)
    assert [(f.tag, f.points) for f in findings] == [("WITHDRAWN", 24)]
