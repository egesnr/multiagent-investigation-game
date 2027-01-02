"""
What the judge and Dana both read before the interview: the accusation, the
file, the charges and how strong each one is. One text, so that they weigh an
answer the same way. Words, not numbers: numbers stay in the code.
"""

from __future__ import annotations

from .case import Case

NEEDS = {
    "weak": "An ordinary reason is enough to answer it: \"I forgot\", \"I didn't look\".",
    "medium": "It takes an event to answer it: who did what. \"There must have been a mistake\" is not enough.",
    "strong": "Words are not enough any more. It takes something that can be checked.",
    "certain": "Nothing is left to answer.",
}


def charges_text(case: Case) -> str:
    out = []
    for c in case.charges:
        evidence = "\n".join(f"  - {e}" for e in c.evidence)
        out.append(f"{c.id}: {c.states} The question here: {c.question}\n{evidence}\n  Before the interview: {c.start}. {c.why} {NEEDS[c.start]}")
    return "\n\n".join(out)


def shared(case: Case) -> str:
    return f"""THE ACCUSATION
{case.accusation}

THE FILE
{case.file_text()}

THE THREE THINGS THAT HAVE TO BE SHOWN
{charges_text(case)}

COMPANY POLICY
{case.policy_text()}

WHO CAN BE ASKED ONCE THE INTERVIEW IS OVER
{case.places_text()}""".replace("THE THREE THINGS", "THE THINGS" if len(case.charges) != 3 else "THE THREE THINGS")
