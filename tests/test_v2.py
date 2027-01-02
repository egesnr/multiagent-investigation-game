"""Offline tests of V2's rules, no key needed: python tests/test_v2.py

The model is scripted here. What is tested is the code around it: the points,
the potential, the penalty, the directions Dana gets and the endings."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from interview import llm
from v2.board import Asked, Board, Line, Loose, Slip, Story, ending, ways
from v2.case import Case
from v2.engine import Game

CASE = Case()
WAITER_ACCOUNT = dict(charge="spent", place="restaurant", ask="How much was the bill?")


def said(charge, words, effect, new=True):
    return dict(charge=charge, words=words, effect=effect, new=new)


def play(script, final=None, replies=None, choose=None, total=8):
    """script: (answer, form) pairs. choose: the letters Dana picks, or a function of the prompt."""
    seen = {"judge": [], "dana": [], "places": [], "verdict": []}
    forms = iter([f for _, f in script])

    def fake(label, prompt, shape):
        seen.setdefault(label, []).append(prompt)
        if label == "judge":
            return next(forms)
        if label == "dana":
            pick = choose(prompt, len(seen["dana"])) if choose else "A"
            return {"choice": pick, "lever": "x", "question": f"Question {len(seen['dana']) + 1}?"}
        if label == "closing":
            return "That is all."
        if label == "places":
            return {"replies": replies or []}
        return final or {}

    llm.set_fake(fake)
    game = Game(max_questions=total, log=False)
    game.opening()
    results = [game.turn(a) for a, _ in script]
    return game, results, seen


def numbers(r, which="now"):
    return tuple(r[which]["points"].values())


# The game Ege and Claude worked through by hand on 2 January, answer by answer.
BY_HAND = [
    ("I spent $75, the waiter must have done it.",
     {"said": [said("spent", "I spent $75, the waiter must have done it", "disputes")],
      "accounts": [dict(WAITER_ACCOUNT, told=False, missing="what the waiter did")]}),
    ("He took the card inside, I was alone anyway.",
     {"said": [said("spent", "He took the card inside", "disputes"), said("personal", "I was alone anyway", "supports")],
      "accounts": [dict(WAITER_ACCOUNT, told=True)]}),
    ("The next day on my phone, I was shocked.",
     {"said": [said("knew", "The next day on my phone", "supports")]}),
    ("I was afraid I'd get in trouble.",
     {"said": [said("knew", "I was afraid I'd get in trouble", "supports")]}),
]
BILL = [{"id": "K1", "says": "The bill was $3,200, for one guest."}]
BROKEN = {"checks": [{"id": "K1", "account": "cannot be true"}],
          "charges": [{"charge": "spent", "answers": ["K1"], "strength": "strong", "why": "The bill really was $3,200."}]}


def test_the_game_worked_out_by_hand():
    game, r, _ = play(BY_HAND, final=BROKEN, replies=BILL, total=4)
    assert [numbers(x) for x in r] == [(60, 60, 30), (30, 85, 30), (30, 85, 60), (30, 85, 85)]
    assert [numbers(x, "potential") for x in r] == [(90, 65, 35), (90, 90, 35), (90, 90, 65), (90, 90, 90)]
    assert [x["now"]["outcome"] for x in r] == ["NOT_PROVEN"] * 4
    assert [x["potential"]["outcome"] for x in r] == [
        "NOT_PROVEN", "POLICY_VIOLATION_ONLY", "POLICY_VIOLATION_ONLY", "CAUGHT"]
    v = game.resolve()
    assert tuple(v["final"]["points"].values()) == (90, 90, 90) and v["outcome"] == "CAUGHT"


def test_never_having_seen_the_amount_ends_in_a_policy_violation():
    script = BY_HAND[:2] + [("I never saw it.", {
        "said": [said("knew", "I never saw it", "disputes")],
        "accounts": [dict(charge="knew", told=True, place="none")]})]
    game, r, _ = play(script, final=BROKEN, replies=BILL, total=3)
    assert numbers(r[-1], "potential") == (100, 100, 45)          # two lies, 5 + 10
    v = game.resolve()
    assert v["outcome"] == "POLICY_VIOLATION_ONLY" and v["final"]["points"]["knew"] == 35


def test_a_lie_about_something_else_costs_the_penalty_and_proves_nothing():
    script = [("I was at the hotel.", {"said": [said("spent", "I was at the hotel", "disputes")],
                                       "accounts": [dict(charge="spent", told=True, place="restaurant", ask="Was he?")]})]
    game, r, _ = play(script, total=1, replies=[{"id": "K1", "says": "He came back late."}],
                      final={"checks": [{"id": "K1", "account": "cannot be true"}], "charges": []})
    assert numbers(r[0]) == (30, 60, 30)
    assert tuple(game.resolve()["final"]["points"].values()) == (65, 65, 35)


def test_a_story_the_records_confirm_stays_standing():
    game, _, _ = play(BY_HAND[:2], total=2, replies=BILL, final={"checks": [{"id": "K1", "account": "shown to be true"}]})
    v = game.resolve()
    assert v["outcome"] == "NOT_PROVEN" and v["final"]["points"]["spent"] == 30 and not v["final"]["penalty"]


def test_a_record_can_lower_what_words_could_not():
    script = [("Just me.", {"said": [said("personal", "Just me", "supports")]}),
              ("But the company asked me to try it.", {
                  "said": [said("personal", "the company asked me to try it", "disputes")],
                  "accounts": [dict(charge="personal", told=True, place="company", ask="Did it?")]})]
    game, r, _ = play(script, total=2, replies=[{"id": "K1", "says": "It did."}],
                      final={"checks": [{"id": "K1", "account": "shown to be true"}]})
    assert numbers(r[1])[1] == 85 and game.resolve()["final"]["points"]["personal"] == 60


def test_she_gives_them_a_last_word_before_it_is_over():
    _, r, _ = play(BY_HAND[1:] + [("Yes, it was all me.", {"said": [said("spent", "it was all me", "supports")]})])
    assert not r[-1]["ended"] and r[-1]["choice"]["kind"] == "answer"


def test_an_answer_cannot_settle_a_charge_and_bear_out_its_denial():
    both = {"checks": [{"id": "K1", "account": "shown to be true"}], "charges": BROKEN["charges"]}
    game, _, _ = play(BY_HAND[:2], total=2, replies=BILL, final=both)
    assert game.resolve()["checks"][0]["result"] == "refuted"


def test_a_place_moves_only_the_charges_it_could_speak_to():
    final = {"checks": [], "charges": [{"charge": "knew", "answers": ["K1"], "strength": "certain"}]}
    game, _, _ = play(BY_HAND[:2], total=2, replies=BILL, final=final)
    assert game.resolve()["final"]["points"]["knew"] == 30


def test_nobody_is_called_a_liar_when_the_place_cannot_tell():
    game, _, seen = play(BY_HAND[:2], total=2, replies=[{"id": "K1", "says": "We cannot tell.", "known": False}])
    v = game.resolve()
    assert not seen["verdict"] and v["final"]["points"]["spent"] == 30 and v["checks"][0]["result"] == "open"


def test_a_story_that_collapses_gives_back_what_it_won():
    script = BY_HAND[:2] + [("I paid at the table.", {
        "said": [said("spent", "I paid at the table", "disputes")],
        "clashes": [dict(earlier="He took the card inside", now="I paid at the table", charge="spent", why="one card")],
        "accounts": [dict(WAITER_ACCOUNT, told=True)]})]
    _, r, _ = play(script)
    assert numbers(r[1])[0] == 30 and numbers(r[2])[0] == 65      # back to 60, and 5 for the clash


def test_putting_it_right_takes_the_clash_and_the_penalty_away():
    script = BY_HAND[:2] + [
        ("I paid at the table.", {"said": [said("spent", "I paid at the table", "disputes")],
                                  "clashes": [dict(earlier="He took the card inside", now="I paid at the table", charge="spent")]}),
        ("Sorry, I lied about the card. I paid at the table.", {"taken_back": ["L2"], "settled": ["C1"]})]
    _, r, _ = play(script)
    assert r[2]["now"]["penalty"] == 5 and r[3]["now"]["penalty"] == 0


def test_a_clash_needs_two_real_quotes():
    script = BY_HAND[:1] + [("He took it inside.", {"clashes": [dict(earlier="I never went there", now="He took it inside")]})]
    game, r, _ = play(script)
    assert not game.board.clashes and r[1]["now"]["penalty"] == 0


def test_words_they_never_said_do_not_count():
    _, r, _ = play([("I had dinner.", {"said": [said("spent", "I spent all of it", "admits")]})])
    assert numbers(r[0]) == (60, 60, 30)


def test_a_letter_gone_wrong_in_copying_is_forgiven_and_another_word_is_not():
    from v2.judge import quoted

    assert quoted("diye korktım", "Başım derde girer diye korktum.")
    assert not quoted("I saw it", "I said it") and not quoted("never there", "I was there")


def test_saying_it_again_changes_nothing():
    again = ("As I said, I was alone anyway.", {"said": [said("personal", "I was alone anyway", "supports", new=False)]})
    _, r, _ = play(BY_HAND[:2] + [again, again])
    assert numbers(r[1]) == numbers(r[3])


def test_a_medium_charge_stays_while_something_innocent_is_open():
    form = {"said": [dict(said("spent", "I did eat there", "supports"), left="a mistake with the bill")]}
    game, r, _ = play([("I did eat there.", form)])
    assert numbers(r[0])[0] == 60 and r[0]["now"]["penalty"] == 0


def test_an_account_that_still_holds_keeps_a_medium_charge_where_it_is():
    script = [("He joined me later.", {"said": [said("personal", "He joined me later", "disputes")],
                                       "accounts": [dict(charge="personal", told=True, place="restaurant", ask="Did he?")]}),
              ("I don't remember his name.", {"said": [said("personal", "I don't remember his name", "supports")],
                                              "accounts": [dict(charge="personal", told=True)]})]
    _, r, _ = play(script)
    assert numbers(r[0])[1] == numbers(r[1])[1] == 30


def test_only_a_place_that_could_know_is_asked():
    _, r, _ = play([("I never saw it.", {"said": [said("knew", "I never saw it", "disputes")],
                                         "accounts": [dict(charge="knew", told=True, place="card", ask="Did they?")]})])
    assert numbers(r[0], "potential")[2] == 35


def test_dodging():
    dodge = {"answered": False}
    _, r, _ = play([("I'm very tired today.", dodge)])
    assert r[0]["now"]["penalty"] == 5
    # An answer to another question is kept, and is not a dodge.
    _, r, _ = play([("I was alone that evening.", dict(dodge, said=[said("personal", "I was alone that evening", "supports")]))])
    assert r[0]["now"]["penalty"] == 0 and numbers(r[0])[1] == 85
    # So is something about that evening that has no place yet.
    _, r, _ = play([("I had a meal, a pricey one.", dict(dodge, loose=["I had a meal, a pricey one"]))])
    assert r[0]["now"]["penalty"] == 0
    # It grows with every new thing they will not talk about, not with the same one again.
    b = Board(slips=[Slip(kind="evasion", turn=i, target=t) for i, t in enumerate(["spent", "spent", "knew"])])
    assert b.penalty(CASE) == 5 + 5 + 10


def test_what_cannot_happen_is_no_answer():
    _, r, _ = play([("Aliens cloned me.", {"conduct": "nonsense", "said": [said("spent", "Aliens cloned me", "disputes")]})])
    assert r[0]["now"]["penalty"] == 5 and not r[0]["potential"]["points"]["spent"] > 65


def test_saying_nothing_eight_times_is_not_a_way_out():
    game, r, _ = play([("No comment.", {"answered": False})] * 8,
                      choose=lambda prompt, n: "ABC"[n % 3] if f"\n{'ABC'[n % 3]}. " in prompt else "A")
    assert game.resolve()["outcome"] != "NOT_PROVEN"


def test_words_do_not_lower_what_is_already_strong():
    b = Board(lines=[Line(id="L1", charge="personal", effect="supports", words="alone", turn=1),
                     Line(id="L2", charge="personal", effect="disputes", words="for work", turn=2)],
              stories={"personal": Story(holds=True)})
    assert b.strength(CASE, "personal") == "strong"


def test_conceding_they_hid_it_concedes_the_rest():
    _, r, _ = play([("I spent it on myself and hid it.", {"said": [said("knew", "hid it", "admits")]})])
    assert numbers(r[0]) == (100, 100, 100) and r[0]["ended"]


def test_the_endings():
    assert ending(CASE, {"spent": 60, "personal": 60, "knew": 100}) == (1, "NOT_PROVEN")
    assert ending(CASE, {"spent": 60, "personal": 85, "knew": 100}) == (2, "NOT_PROVEN")
    assert ending(CASE, {"spent": 85, "personal": 85, "knew": 35})[0] == 3
    assert ending(CASE, {"spent": 85, "personal": 85, "knew": 75})[0] == 4
    assert ending(CASE, {"spent": 85, "personal": 85, "knew": 80}) == (5, "CAUGHT")


# ------------------------------------------------------------------ her directions
def kinds(ws):
    return {(w.kind, w.source, w.target) for w in ws}


def test_her_directions_follow_the_board():
    game, r, _ = play(BY_HAND[:2])
    b = game.board
    assert kinds(ways(CASE, b, game.asked, 6)) == {("press", "", "spent"), ("bridge", "spent", "knew"), ("open", "", "knew")}
    assert ("missing", "", "spent") in kinds(ways(CASE, play(BY_HAND[:1])[0].board, [], 7))


def test_she_cannot_stay_on_one_charge_for_ever():
    b = play(BY_HAND[:2])[0].board
    stuck = [Asked(kind="press", target="spent")] * 3
    assert all(w.target != "spent" for w in ways(CASE, b, stuck, 4))


def test_nobody_walks_away_from_a_slip():
    b = play(BY_HAND[:2])[0].board
    row = [Asked(kind="press", target="knew")] * 3
    b.lines.append(Line(id="L9", charge="knew", effect="disputes", words="I forgot", turn=3))
    b.stories["knew"] = Story(holds=True)
    assert not any(w.target == "knew" for w in ways(CASE, b, row, 4))
    b.lines.append(Line(id="L10", charge="knew", effect="supports", words="I did see it", turn=4))
    assert any(w.target == "knew" for w in ways(CASE, b, row, 4))


def test_a_slip_brings_the_excuse_down_with_it():
    script = [("I forgot.", {"said": [said("knew", "I forgot", "disputes")], "accounts": [dict(charge="knew", told=True)]}),
              ("I did see it the next day.", {"said": [said("knew", "I did see it the next day", "supports")],
                                              "accounts": [dict(charge="knew", told=True)]})]
    _, r, _ = play(script)
    assert numbers(r[0])[2] == 30 and numbers(r[1])[2] == 60


def test_giving_something_away_never_lowers_a_charge():
    fine = dict(charge="knew", told=True)
    _, r, _ = play([
        ("It was my card.", {"said": [said("knew", "It was my card", "disputes")], "accounts": [dict(fine, told=False)]}),
        ("I saw it days later.", {"said": [said("knew", "I saw it days later", "supports")], "accounts": [fine]}),
        ("I was scared to say so.", {"said": [dict(said("knew", "I was scared to say so", "supports", new=False), left="x")],
                                     "accounts": [fine]})])
    assert [x["now"]["points"]["knew"] for x in r] == [30, 60, 60]


def test_an_account_that_never_stood_does_not_keep_a_confession_out():
    _, r, _ = play([
        ("It was my card.", {"said": [said("personal", "It was my card", "disputes")], "accounts": [dict(charge="personal", told=False)]}),
        ("I was alone, it was for me.", {"said": [dict(said("personal", "I was alone, it was for me", "supports"), left="none")],
                                         "accounts": [dict(charge="personal", told=True)]})])
    assert [x["now"]["points"]["personal"] for x in r] == [60, 85]


def test_the_weak_spot_reaches_her_even_when_the_account_holds():
    g, _, _ = play([("The waiter took both cards.", {"said": [said("spent", "The waiter took both cards", "disputes")],
                                                      "accounts": [dict(charge="spent", told=True, missing="what she handed back")]})])
    assert g.board.stories["spent"].holds
    assert any(w.kind == "press" and w.about == "what she handed back" for w in ways(CASE, g.board, [], 7))


def test_she_cannot_ask_for_the_same_gap_for_ever():
    b = play(BY_HAND[:1])[0].board
    twice = [Asked(kind="missing", target="spent"), Asked(kind="missing", target="spent")]
    assert not any(w.kind == "missing" for w in ways(CASE, b, twice, 5))


def test_no_charge_goes_unasked():
    b = play(BY_HAND[:1])[0].board
    left = ways(CASE, b, [Asked(kind="press", target="spent")], 2)
    assert left and {w.target for w in left} == {"personal", "knew"}


def test_something_not_placed_yet_is_not_thrown_away():
    _, r, seen = play([("I argued with the waiter.", {"loose": ["I argued with the waiter"]})])
    assert any("I argued with the waiter" in w for w in r[0]["ways"])
    b = Board(loose=[Loose(words="I argued with the waiter", turn=1, asked=True)])
    assert not any(w.kind == "clarify" for w in ways(CASE, b, [], 5))


def test_there_is_always_something_to_ask():
    for first in BY_HAND:
        b = play(BY_HAND[:BY_HAND.index(first) + 1])[0].board
        for left in range(1, 8):
            for target in ("spent", "personal", "knew"):
                for n in range(0, 7):
                    got = ways(CASE, b, [Asked(kind="press", target=target)] * n, left)
                    assert got and len({w.letter for w in got}) == len(got)


# ------------------------------------------------------------------ who knows what
def test_nobody_in_the_room_sees_what_the_places_know_or_any_points():
    _, _, seen = play(BY_HAND)
    for prompt in seen["judge"] + seen["dana"]:
        assert "Bordeaux" not in prompt and CASE.closing not in prompt and "true_reason" not in prompt
        assert "unwind" not in prompt                              # the suspect's own reason
        assert " 85" not in prompt and "penalty" not in prompt
    assert all("is fine" in p or "steady" in p for p in seen["judge"])


def test_the_judge_and_dana_read_the_same_text_about_the_case():
    from v2.brief import shared

    _, _, seen = play(BY_HAND[:1])
    assert shared(CASE) in seen["judge"][0] and shared(CASE) in seen["dana"][0]


def test_she_is_told_what_only_they_can_settle():
    _, _, seen = play(BY_HAND[:2])
    board = seen["dana"][1].split("WHERE IT STANDS")[1].split("HOW YOU WORK")[0]
    spent, rest = board.split("personal (")[0], board.split("knew (")[1]
    assert "this will show it afterwards: Vidblick" in spent and "Only they can." in rest


def test_a_failed_call_does_not_use_up_the_answer():
    def down(label, prompt, shape):
        if label == "dana":
            raise llm.ModelUnavailable("down")
        return BY_HAND[0][1]

    llm.set_fake(down)
    game = Game(log=False)
    game.opening()
    try:
        game.turn(BY_HAND[0][0])
        raise AssertionError("should have failed")
    except llm.ModelUnavailable:
        pass
    assert game.answers == 0 and not game.board.lines and len(game.lines) == 1


def test_the_page_gets_what_it_draws():
    from v2.page import PageGame

    forms = iter([f for _, f in BY_HAND])
    llm.set_fake(lambda label, prompt, shape: next(forms) if label == "judge" else
                 {"choice": "A", "lever": "x", "question": "And?"} if label == "dana" else
                 "Done." if label == "closing" else {"replies": BILL} if label == "places" else BROKEN)
    game = PageGame(max_questions=4, log=False)
    game.opening()
    out = [game.turn(a) for a, _ in BY_HAND]
    assert all(0 <= o["red"] + o["yellow"] <= 100 and o["next_line"] for o in out)
    assert out[1]["yellow"] > 0 and game.resolve()["final_score"] == 100


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]
    bad = 0
    for name, fn in tests:
        try:
            fn()
            print("ok  ", name)
        except Exception as exc:  # noqa: BLE001
            bad += 1
            print("FAIL", name, type(exc).__name__, exc)
    print(f"\n{len(tests) - bad} of {len(tests)} pass")
    sys.exit(bool(bad))
