"""Offline tests of the baseline engine's rules: python -m pytest tests  (or run this file)."""

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from interview import llm
from interview.engine import Game
from interview.record import Record

EMPTY_MIND = {}


def play(answers, readings, checks=(), mind=None, case=None, fail=()):
    """A game with scripted model replies. readings[i] is what the record
    keeper returns for answer i+1; `fail` lists reads that find no model."""
    seen = {"reads": 0, "talk": []}

    def fake(label, prompt, shape):
        if label == "investigator":
            seen["talk"].append(prompt)
            return {"say": "Go on."}
        if label == "record":
            seen["reads"] += 1
            if seen["reads"] in fail:
                raise llm.ModelUnavailable("down")
            return readings[min(seen["reads"], len(readings)) - 1]
        if label == "raised":       # the reading for the turn she is asking in
            turn = int(re.search(r"says in D(\d+)", prompt)[1])
            return {"points": readings[min(turn, len(readings)) - 1].get("points", [])}
        if label == "records":
            return {"checks": list(checks)}
        if label == "taken back":
            return {"claims": [{"id": "C1", "says_it_was_not_so": True}]}
        if label == "proof":
            return {"proofs": [{"id": c["id"], "verdict": "cannot_both_be_so" if c.get("proof", True) else "only_a_detail_differs"} for c in checks]}
        if label == "admission":
            return {"says_it": (mind or {}).get("says_it", True)}
        if label == "state of mind":
            return mind or EMPTY_MIND
        return {"reasoning": "r", "aftermath": "a"}

    llm.set_fake(fake)
    game = Game(log=False, **({"case_path": case} if case else {}))
    game.opening()
    results = []
    for a in answers:
        results.append(game.turn(a))
        if results[-1]["ended"]:
            break
    return game, results, seen


CLAIM = {"claims": [{"line": "S1", "text": "The waiter typed it in wrong", "role": "central", "if_true": "clears_them"}]}
CLASH = {"side_by_side": [{"both_true": "no", "new": "S2", "beside": "S1", "why": "both cannot be", "weight": "heavy"}]}


def put(answer, words="Go on."):
    return {"points": [{"id": "X1", "raised": True, "words": words, "answer": answer}]}


def test_a_claim_is_yellow_and_leaves_no_mark_when_no_record_touches_it():
    game, res, _ = play(["a"] * 8, [CLAIM] + [{}] * 7, checks=[{"id": "C1", "result": "could_be_true"}])
    assert (res[0]["red"], res[0]["yellow"]) == (0, 24)
    v = game.resolve()
    assert v["outcome"] == "NOT_PROVEN" and v["final_score"] == 0


def test_a_claim_the_records_break_turns_red():
    game, _, _ = play(["a"] * 8, [CLAIM] + [{}] * 7, checks=[{"id": "C1", "result": "cannot_be_true", "records": ["R14"]}])
    v = game.resolve()
    assert v["final_score"] == 60 and v["outcome"] == "POLICY_VIOLATION_ONLY"


def test_false_without_a_record_is_not_false():
    game, _, _ = play(["a"] * 8, [CLAIM] + [{}] * 7, checks=[{"id": "C1", "result": "cannot_be_true", "records": []}])
    assert game.resolve()["final_score"] == 0


def test_a_lie_needs_a_record_that_proves_it():
    game, _, _ = play(["a"] * 8, [CLAIM] + [{}] * 7,
                      checks=[{"id": "C1", "result": "cannot_be_true", "records": ["R14"], "proof": False}])
    assert game.resolve()["final_score"] == 0


def test_wanting_to_put_it_right_rules_an_admission_out():
    words = "I kept quiet so nobody would see, I was going to pay it back"
    for never, points in (("", 0), ("I kept quiet", 80)):
        def fake(label, prompt, shape):
            return {"investigator": {"say": "Go on."}, "state of mind": {"closest_words": "I kept quiet so nobody would see"},
                    "admission": {"says_it": True, "wanted_to_put_it_right": "I was going to pay it back", "never_wanted_to": never},
                    }.get(label, {})
        llm.set_fake(fake)
        game = Game(log=False)
        game.opening()
        for _ in range(8):
            game.turn(words)
        assert game.resolve()["final_score"] == points


def test_two_sentences_quoted_together_are_still_their_words():
    from interview.verdict import _said
    lines = [{"who": "suspect", "text": "I meant to pay. Then the car broke."}, {"who": "suspect", "text": "I said October instead, then it went."},
             {"who": "investigator", "text": "You stole it."}]
    assert _said("I meant to pay. I said October instead", lines)
    assert not _said("I meant to pay. You stole it.", lines) and not _said("...", lines) and not _said("", lines)


def test_words_that_do_not_say_it_are_no_admission():
    mind = {"closest_words": "I let the place go wild", "says_it": False}
    game, _, _ = play(["I let the place go wild"] * 8, [{}], mind=mind)
    assert game.resolve()["final_score"] == 0


def test_a_contradiction_has_to_be_put_to_them_before_it_is_red():
    _, res, _ = play(["a"] * 3, [{}, CLASH, put("does_not_explain")])
    assert (res[1]["red"], res[1]["yellow"]) == (0, 12)
    assert (res[2]["red"], res[2]["yellow"]) == (30, 0)


def test_what_the_investigator_noticed_herself_counts_too():
    hers = {"side_by_side": [{"new": "S2", "beside": "S1", "both_true": "no", "why": "x", "she_said_it": True}]}
    _, res, _ = play(["a"] * 3, [{}, {}, {**hers, **put("does_not_explain")}])
    assert (res[2]["red"], res[2]["yellow"]) == (30, 0)
    hers["side_by_side"][0]["she_said_it"] = False
    _, res, _ = play(["a"] * 3, [{}, {}, {**hers, **put("does_not_explain")}])
    assert (res[2]["red"], res[2]["yellow"]) == (0, 0)


def test_an_earlier_answer_is_held_against_them_once():
    x = lambda i, new, old: {"id": i, "turn": 3, "between": [new, old], "why": "w", "weight": "heavy", "status": "stands"}
    assert Record.model_validate({"conflicts": [x("X1", "S2", "S1"), x("X2", "S3", "S1")]}).points(80) == (30, 0)
    assert Record.model_validate({"conflicts": [x("X1", "S2", "S1"), x("X2", "S3", "S2")]}).points(80) == (60, 0)


def test_an_explained_contradiction_goes_away():
    _, res, _ = play(["a"] * 3, [{}, CLASH, put("explains")])
    assert (res[2]["red"], res[2]["yellow"]) == (0, 0)


def test_a_contradiction_nobody_raised_goes_away_at_the_end():
    game, res, _ = play(["a"] * 8, [{}, CLASH] + [{}] * 6)
    assert res[-1]["yellow"] == 12
    assert game.resolve()["final_score"] == 0


def test_it_cannot_be_put_to_them_before_it_was_said():
    _, res, _ = play(["a"] * 3, [{}, {**CLASH, **put("does_not_explain")}, {}])
    assert res[2]["red"] == 0


def test_put_to_them_only_counts_with_words_she_really_said():
    _, res, _ = play(["a"] * 3, [{}, CLASH, put("does_not_explain", "You said two things")])
    assert (res[2]["red"], res[2]["yellow"]) == (0, 12)


def test_yellow_alone_never_ends_the_interview():
    many = {"side_by_side": [{"both_true": "no", "new": "S3", "beside": f"F{i}", "why": "x", "weight": "heavy"} for i in range(1, 11)]}
    _, res, _ = play(["a"] * 4, [CLAIM, {}, many, {}])
    assert res[2]["yellow"] > 80 and res[2]["red"] == 0 and not res[3]["ended"]


def test_refusing_grows_and_ends_it_but_the_first_time_is_free():
    game, res, _ = play(["no"] * 8, [{"no_account": [f"S{i}"]} for i in range(1, 9)])
    assert [r["red"] for r in res] == [0, 15, 40, 80] and res[-1]["decided_in_room"]
    v = game.resolve()
    assert v["outcome"] == "CAUGHT" and v["final_score"] == 80


def test_nobody_is_caught_before_the_third_answer():
    mind = {"closest_words": "I wanted them to pay"}
    _, res, _ = play(["I wanted them to pay, yes"] * 3, [{"intent": "I wanted them to pay"}, {}, {}], mind=mind)
    assert [r["ended"] for r in res] == [False, False, True]


def test_an_admission_needs_a_second_reading_and_their_own_words():
    _, res, _ = play(["fine"] * 3, [{"intent": "fine"}, {}, {}], mind={"says_it": False})
    assert res[-1]["red"] == 0
    _, res, _ = play(["fine"] * 3, [{"intent": "never said"}, {}, {}])
    assert res[-1]["red"] == 0


def test_knowing_but_meaning_to_pay_it_back_is_the_middle_ending():
    game, _, _ = play(["it was my own dinner"] * 8, [{}], mind={"knew": "conceded", "knew_words": "my own dinner"})
    assert game.resolve()["outcome"] == "POLICY_VIOLATION_ONLY"


def test_one_item_of_the_file_costs_once_however_the_story_changes():
    clash = lambda i: {"side_by_side": [{"both_true": "no", "new": f"S{i}", "beside": "F1", "why": "x", "weight": "heavy"}]}
    _, res, _ = play(["a"] * 3, [clash(1), clash(2), clash(3)])
    assert res[2]["yellow"] == 12


def test_an_admission_is_not_an_excuse_to_check():
    admits = {"claims": [{"line": "S1", "text": "It was a private dinner", "role": "central", "if_true": "against_them"}]}
    _, res, _ = play(["a"], [admits])
    assert res[0]["yellow"] == 0


def test_entries_pointing_nowhere_are_dropped():
    junk = {"claims": [{"line": "S9", "text": "x", "role": "detail"}],
            "side_by_side": [{"both_true": "no", "new": "S2", "beside": "S2", "why": "x"}, {"both_true": "no", "new": "S2", "beside": "F99", "why": "x"},
                          {"both_true": "no", "new": "F1", "beside": "F2", "why": "x"}], "taken_back": [{"id": "C7", "words": "a"}], "no_account": ["S1"]}
    game, res, _ = play(["a"] * 2, [{}, junk])
    assert res[1]["red"] == res[1]["yellow"] == 0 and not game.record.conflicts


def test_a_claim_is_only_taken_back_in_their_own_words():
    for words, left in (("it was not the waiter", 0), ("he is lying", 24)):
        back = {"taken_back": [{"id": "C1", "words": words}]}
        _, res, _ = play(["the waiter did it", "No, it was not the waiter."], [CLAIM, back])
        assert res[1]["yellow"] == left


def test_a_circumstance_is_never_the_central_claim():
    aside = {"claims": [{"line": "S1", "text": "It rained", "role": "central", "if_true": "helps_them"}]}
    _, res, _ = play(["a"], [aside])
    assert res[0]["yellow"] == 12


def test_an_old_line_is_not_a_new_claim():
    old = {"claims": [{"line": "S1", "text": "x", "role": "central", "if_true": "clears_them"}]}
    _, res, _ = play(["a"] * 2, [old, old])
    assert res[0]["yellow"] == res[1]["yellow"] == 24


def test_what_fits_on_a_second_look_never_reaches_the_board():
    labels = []

    def fake(label, prompt, shape):
        labels.append(label)
        if label == "investigator":
            return {"say": "Go on."}
        if label == "record":
            return {"side_by_side": [{"both_true": "no", "new": "S2", "beside": "S1", "why": "x"}]} if labels.count("record") == 2 else {}
        if label == "second look":
            return {"looks": [{"id": "X1", "how": "different days", "note": "misreads"}]}
        return {}

    llm.set_fake(fake)
    game = Game(log=False)
    game.opening()
    out = [game.turn("a") for _ in range(3)]
    assert all(r["red"] == r["yellow"] == 0 for r in out) and labels.count("second look") == 1


def test_a_note_that_was_struck_off_does_not_hide_a_later_real_one():
    def fake(label, prompt, shape):
        fake.n[label] = fake.n.get(label, 0) + 1
        if label == "investigator":
            return {"say": "Go on."}
        if label == "record":
            return {"side_by_side": [{"both_true": "no", "new": f"S{fake.n[label]}", "beside": "F1", "why": "x"}]}
        if label == "second look":
            return {"looks": [{"id": f"X{fake.n[label]}", "note": "misreads" if fake.n[label] == 1 else "right"}]}
        return {}

    fake.n = {}
    llm.set_fake(fake)
    game = Game(log=False)
    game.opening()
    assert [game.turn("a")["yellow"] for _ in range(2)] == [0, 12]


def test_when_the_record_keeper_is_down_the_interview_goes_on():
    game, res, seen = play(["a"] * 2, [{}, CLASH], fail=(1,))
    assert res[0]["next_line"] == "Go on." and game.record.read_up_to == 2


def test_when_the_investigator_is_down_the_answer_is_not_used_up():
    game, _, _ = play(["a"], [{}])

    def down(label, prompt, shape):
        if label == "investigator":
            raise llm.ModelUnavailable("down")
        return CLASH

    llm.set_fake(down)
    try:
        game.turn("b")
        raise AssertionError("should have raised")
    except llm.ModelUnavailable:
        pass
    assert game.answers == 1 and len(game.lines) == 3 and game.record.read_up_to == 1


def test_she_sees_the_whole_conversation_and_knows_her_last_line():
    _, res, seen = play([f"answer {i}" for i in range(1, 9)], [{}])
    assert "answer 1" in seen["talk"][-1] and "answer 8" in seen["talk"][-1]
    assert "last thing you say" in seen["talk"][-1] and "last thing you say" not in seen["talk"][-2]
    assert res[-1]["ended"] and res[-1]["next_line"] == "Go on."
    assert not any(w in seen["talk"][-1].lower() for w in ("score", "points", "threshold"))


def test_what_was_paid_as_a_contradiction_is_not_charged_again():
    r = Record.model_validate({
        "claims": [{"id": "C1", "turn": 2, "text": "t", "role": "detail", "status": "false"}],
        "conflicts": [{"id": "X1", "turn": 2, "between": ["S2", "F1"], "why": "w", "weight": "heavy",
                       "status": "stands", "settled_turn": 3}]})
    assert r.points(80) == (30, 0)


def test_both_case_files_load():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("restaurant_case", "overtime_case"):
        game, _, _ = play(["a"] * 8, [{}], case=os.path.join(here, "case_files", name + ".json"))
        assert game.resolve()["outcome"] == "NOT_PROVEN"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
