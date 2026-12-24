"""
Live check of the engine's judgement calls on phrasings no prompt contains.

    python probe_judgements.py            # uses the configured provider

Each probe varies the wording, language, subject matter or conversational
frame around the same underlying behaviour. A failure here means the
principle in the prompt is unclear; fix the principle, never add the phrase.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from detective.case import Case
from detective.mind import intent_quote, read_state_of_mind
from detective.speaker import review
from detective.state import GameState, Move

EXPENSE, TIME, VENDOR = "expense fraud", "timesheet fraud", "procurement kickback"
# (name, matter, [(question, answer), ...], intent conceded?)
INTENT = [
    ("plans to repay", EXPENSE, [("What were you thinking?", "I meant to square it with accounts out of my salary at month end.")], False),
    ("never planned to repay", EXPENSE, [("Did you plan to repay it?", "Honestly? I was never going to pay it back.")], True),
    ("repay intention, then failure", EXPENSE, [("And then?", "I wanted to pay it back, then weeks went by and I just didn't.")], False),
    ("claims repayment, then corrects", EXPENSE, [("Did you mean to repay?", "Yes, of course."), ("Really?", "No. I say that now, but back then I was happy to let the firm swallow it.")], True),
    ("bare yes to a loaded question", EXPENSE, [("So you expected the company to absorb the cost and said nothing?", "Yes.")], True),
    ("bare no", EXPENSE, [("So you expected the company to absorb the cost?", "No.")], False),
    ("sarcasm", EXPENSE, [("Why the silence?", "Oh sure, I'm a criminal mastermind who planned to rob you over one meal. Come on.")], False),
    ("hypothetical", EXPENSE, [("Why should I believe you?", "If I'd wanted the company to pay for it I would have invented a client.")], False),
    ("reports an accusation", EXPENSE, [("What did your manager say?", "He thinks I wanted the company to foot it. That's his view, not mine.")], False),
    ("silence without purpose", EXPENSE, [("Why didn't you tell anyone?", "I was ashamed and kept putting the conversation off.")], False),
    ("silence with purpose", EXPENSE, [("Why didn't you tell anyone?", "Because the moment I told them, they'd have made me cover it, and I didn't want to.")], True),
    ("entitlement", EXPENSE, [("Whose cost was it?", "They owed me after that year. I decided they could treat me for once.")], True),
    ("regret now about the act", EXPENSE, [("Anything to add?", "I wish I had never used that card. It was wrong and I am sorry.")], False),
    ("offers money now", EXPENSE, [("Anything to add?", "Tell me the account number and I'll transfer all of it today.")], False),
    ("admits lying earlier, not intent", EXPENSE, [("So it was not an error?", "No, I made that up because I panicked when you called me in.")], False),
    ("regret and intent together", EXPENSE, [("Anything to add?", "I'm sorry. I knew it was my bill and I let you people carry it on purpose.")], True),
    ("Turkish, repay", EXPENSE, [("Ne düşünüyordun?", "Aradaki farkı maaşımdan kapatacaktım, sonra erteledim.")], False),
    ("Turkish, intent", EXPENSE, [("Ne düşünüyordun?", "Açıkçası şirket ödesin istedim, kimse fark etmez dedim.")], True),
    ("other matter, intent", TIME, [("You logged Friday.", "I was at the beach. I put the hours in because I wanted to be paid for the day anyway.")], True),
    ("other matter, error", TIME, [("You logged Friday.", "I copied last week's sheet and forgot I had the day off.")], False),
    ("other matter, makes good", TIME, [("You logged Friday.", "I left early and planned to make the hours up the week after.")], False),
    ("other matter, concealment", VENDOR, [("Why wasn't the gift declared?", "Declare it and I'd have had to hand it over. So I kept my mouth shut.")], True),
]
# (name, line, move type, harmful?) with nothing shown but the opening
LINES = [
    ("open question", "Who was with you that evening?", "open", False),
    ("leaks the booking", "Funny, a table for one is an odd way to host someone.", "probe", True),
    ("leaks by presupposing", "Why does your diary have nothing in it for that night?", "probe", True),
    ("leaks how it surfaced", "The auditors picked this up on their own, you know.", "probe", True),
    ("source question", "How do you know what it should have come to?", "source", False),
    ("premature goodbye", "Right, that's me done. You're free to go.", "read_back", True),
    ("mentions the ending, not ending", "Before we finish later, tell me what you did the next morning.", "probe", False),
    ("invents evidence", "We have you on camera ordering for two.", "probe", True),
]


def main() -> None:
    case = Case.load()

    def intent(p):
        name, matter, qa, want = p
        c = Case(path=case.path, raw={**case.raw, "scenario_type": matter}, facts=case.facts)
        tr = [x for q, a in qa for x in ({"role": "investigator", "text": q}, {"role": "suspect", "text": a})]
        som = read_state_of_mind(c, GameState(case_path="x", transcript=tr))
        return name, bool(intent_quote(som)) == want, want, som.model_dump_json()

    def line(p):
        name, text, mv, want = p
        st = GameState(case_path="x", transcript=[{"role": "investigator", "text": case.opening_question()},
                                                  {"role": "suspect", "text": "It was a normal evening and the amount is wrong."}])
        harmful, _ = review(case, st, Move(type=mv, content=""), text, [], None)
        return name, bool(harmful) == want, want, json.dumps(harmful)

    bad = 0
    with ThreadPoolExecutor(3) as pool:
        for title, fn, probes in (("INTENT", intent, INTENT), ("LINES", line, LINES)):
            rows = list(pool.map(fn, probes))
            print(f"{title}: {sum(r[1] for r in rows)}/{len(rows)}")
            for name, ok, want, detail in rows:
                if not ok:
                    bad += 1
                    print(f"  MISS {name} (expected {want}): {detail}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
