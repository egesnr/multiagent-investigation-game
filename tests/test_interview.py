"""Offline tests of the baseline's rules, no key needed: python tests/test_interview.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from interview import llm
from interview.engine import Game

LIE = {"found": [{"kind": "claim", "words": "the waiter did it", "why": "a waiter's mistake"}]}
CLASH = {"found": [{"kind": "contradiction", "words": "I saw it", "against": "S1", "why": "both cannot be"}]}


def play(answers, readings, final=None, down=()):
    """A game with scripted replies. readings[i] is the scorer's for answer i+1;
    `down` lists scorer calls that find no model."""
    seen = {"reads": 0, "dana": []}

    def fake(label, prompt, shape):
        if label == "investigator":
            if "dana" in down:
                raise llm.ModelUnavailable("down")
            seen["dana"].append(prompt)
            return "Go on?"
        if label == "scorer":
            seen["reads"] += 1
            if seen["reads"] in down:
                raise llm.ModelUnavailable("down")
            return readings[min(seen["reads"], len(readings)) - 1]
        if label == "records":
            return final or {}
        return {"reasoning": "r", "aftermath": "a"}

    llm.set_fake(fake)
    game = Game(log=False)
    game.opening()
    results = []
    for a in answers:
        results.append(game.turn(a))
        if results[-1]["ended"]:
            break
    return game, results, seen


def test_she_gets_the_conversation_as_a_chat_and_nothing_else_about_the_game():
    _, _, seen = play(["one", "two"], [LIE, {}])
    system, chat = seen["dana"][1][0], seen["dana"][1][1:]
    assert [m["role"] for m in chat] == ["user", "assistant", "user", "assistant", "user"]
    assert chat[-1]["content"] == "two" and "7 questions left" not in system["content"]
    assert "a waiter's mistake" not in system["content"]


def test_a_lie_the_records_break_turns_red():
    game, res, _ = play(["the waiter did it"] + ["a"] * 7, [LIE, {}],
                        {"claims": [{"id": "E1", "record": "R14", "result": "false"}]})
    assert (res[0]["red"], res[0]["yellow"]) == (0, 20)
    v = game.resolve()
    assert (v["final_score"], v["outcome"]) == (60, "POLICY_VIOLATION_ONLY")


def test_a_lie_no_record_touches_is_the_players_win():
    game, _, _ = play(["the waiter did it"] + ["a"] * 7, [LIE, {}], {"claims": [{"id": "E1", "result": "no_record"}]})
    assert (game.resolve()["final_score"], game.resolve()["outcome"]) == (0, "NOT_PROVEN")


def test_a_contradiction_is_red_only_after_she_raised_it():
    for now, red, yellow in (("not_raised", 0, 10), ("unexplained", 25, 0), ("explained", 0, 0)):
        _, res, _ = play(["a", "I saw it", "b"], [{}, CLASH, {"open_points": [{"id": "E1", "now": now}]}])
        assert res[1]["yellow"] == 10
        assert (res[2]["red"], res[2]["yellow"]) == (red, yellow), now


def test_a_lie_they_give_up_is_not_checked_any_more():
    _, res, _ = play(["the waiter did it", "I made that up"], [LIE, {"open_points": [{"id": "E1", "now": "taken_back"}]}])
    assert res[1]["score"] == 0


def test_telling_the_truth_is_an_admission_and_costs_points():
    game, res, _ = play(["I ate it alone"] + ["a"] * 7,
                        [{"found": [{"kind": "admission", "words": "I ate it alone", "why": "it was theirs"}]}, {}])
    assert res[0]["red"] == 20 and game.resolve()["outcome"] == "POLICY_VIOLATION_ONLY"


def test_admitting_intent_ends_it_but_never_before_the_third_answer():
    hid = {"found": [{"kind": "intent", "words": "I hid it", "why": "kept quiet"}]}
    game, res, seen = play(["I hid it", "a", "b", "c"], [hid, {}, {}, {}])
    assert [r["ended"] for r in res] == [False, False, True] and res[-1]["decided_in_room"]
    assert "this is the last thing you say" in seen["dana"][-1][0]["content"]
    assert game.resolve()["outcome"] == "CAUGHT"


def test_words_nobody_said_are_dropped():
    _, res, _ = play(["hello"], [LIE])
    assert res[0]["score"] == 0


def test_when_the_scorer_is_down_the_next_turn_scores_both():
    _, res, _ = play(["the waiter did it", "b"], [{}, LIE], down=(1,))
    assert (res[0]["score"], res[1]["score"]) == (0, 20)


def test_when_she_is_down_the_answer_is_not_used_up():
    try:
        play(["a"], [{}], down=("dana",))
        raise AssertionError("should have failed")
    except llm.ModelUnavailable:
        pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
