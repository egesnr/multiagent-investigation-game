"""
The game's rules, applied in code to what the investigator's mind recorded.

The mind judges each answer (what was claimed, what conflicts with what, did
they refuse). This module only checks that its judgements are grounded in
words actually said, then turns them into board entries. The investigator
never sees these points; they drive the player's meter and the ending.

How the ending rules map to points (threshold: the case file):
  - Refusing to give an account on a material subject: 10, 20, 30, 40 for
    each new subject refused, +15 each time a subject is refused again after
    the investigator has said what refusing means (Duty to Cooperate).
  - A statement that conflicts with the file or with their own earlier words,
    quoted exactly: +15 (material) or +5 (minor). Put to them and not
    explained: +15 more. Explained: the first 15 comes back off.
  - A checkable defense (a claim a record can test): 40% of what it would
    cost if false is shown now as "to be checked" (the central explanation,
    plus at most two supporting details a case record covers). After the
    interview the records settle every material defense: disproved costs the
    full amount (central defense 60, a supporting detail 30), confirmed or
    not covered by any record costs 0.
  - An explicit admission of intent: +80.
  - Abuse or threats: +15 (conduct violation).
  - An explanation they take back themselves: the 40% already shown, once for
    each abandoned explanation. The records are not used against it.
  - No account of the matter at any point: the full threshold.
An unbroken lie that no record can check costs nothing. Whether the ending is
the player's win (NOT_PROVEN) or the middle one (POLICY_VIOLATION_ONLY) is
decided in outcome() below.
"""

from __future__ import annotations

import difflib
import re
from typing import Iterable

from .case import Case
from .state import (
    Commitment,
    Finding,
    GameState,
    Inconsistency,
    Reading,
    Refusal,
    Verification,
)

TIER_TABLE = [(0, 20, 1), (20, 40, 2), (40, 60, 3), (60, 80, 4), (80, 10**9, 5)]

DISPROVED_POINTS = {"central_defense": 60, "defense_detail": 30}
PROVISIONAL_SHARE = 0.4
MAX_DETAIL_CHECKS = 2
INCONSISTENCY_MATERIAL = 15
INCONSISTENCY_STANDS_EXTRA = 15
INCONSISTENCY_MINOR = 5
REFUSAL_CHARGES = [10, 20, 30, 40]
REFUSAL_AFTER_WARNING = 15
INTENT_ADMISSION = 80
CONDUCT = 15
CONDUCT_MAX_TIMES = 2

DEFENSE_ROLES = {"central_defense", "defense_detail"}


# ---------------------------------------------------------------- text checks
def normalize(text: str) -> str:
    text = (text or "").lower().replace("’", "'").replace("‘", "'")
    text = re.sub(r"[^\w$.,' ]+", " ", text)  # any alphabet
    return " ".join(text.split())


def quote_in(quote: str, haystack: str, threshold: float = 0.84) -> bool:
    """True when `quote` was actually said in `haystack`. Exact after
    normalisation, or close enough to survive the model tidying a typo
    ("i didnt" vs "I didn't"). A paraphrase does not pass."""
    words_q = [w.strip(".,'") for w in normalize(quote).split()]
    words_h = [w.strip(".,'") for w in normalize(haystack).split()]
    words_q = [w for w in words_q if w]
    words_h = [w for w in words_h if w]
    n = len(words_q)
    if n == 0 or not words_h:
        return False
    # Whole words in order, whatever the length: a one-word answer is an answer.
    if any(words_h[i : i + n] == words_q for i in range(len(words_h) - n + 1)):
        return True
    q = " ".join(words_q)
    if len(q) < 8:
        return False  # too short for "close enough" to mean anything
    best = 0.0
    for size in {max(1, n - 2), n, n + 2}:
        for i in range(0, max(1, len(words_h) - size + 1)):
            window = " ".join(words_h[i : i + size])
            r = difflib.SequenceMatcher(None, q, window).ratio()
            if r > best:
                best = r
                if best >= threshold:
                    return True
    return best >= threshold


def subject_key(text: str) -> str:
    return normalize(text).strip(" .,") or "unspecified"


def tier(score: int) -> int:
    for lo, hi, t in TIER_TABLE:
        if lo <= score < hi:
            return t
    return 5


def score(state: GameState) -> int:
    return sum(f.points for f in state.findings)


def locked_score(state: GameState) -> int:
    return sum(f.points for f in state.findings if f.locked)


def _suspect_answers(state: GameState) -> list[str]:
    return [t["text"] for t in state.transcript if t["role"] == "suspect"]


# ---------------------------------------------------------------- in the room
def apply_reading(
    state: GameState,
    case: Case,
    reading: Reading,
    answer: str,
    last_move_type: str | None,
    last_challenge_id: str | None,
) -> tuple[list[Finding], list[str]]:
    """Ground the mind's reading of one answer and turn it into board entries.
    Returns (new findings, notes on anything dropped as ungrounded)."""
    nb = state.notebook
    turn = state.question_count
    new: list[Finding] = []
    dropped: list[str] = []
    answers = _suspect_answers(state)
    earlier = answers[:-1]

    # 0. Statements they take back. Coming clean costs what the claim already
    # showed on the board, not what being caught out by the records would.
    for cid in reading.withdrawn_statement_ids:
        c = next((c for c in nb.commitments if c.id == cid and c.turn < turn), None)
        if c:
            c.withdrawn = True

    # 1. Statements: what they committed to, in their own words.
    for s in reading.statements:
        if not quote_in(s.quote, answer):
            dropped.append(f"statement not found in the answer: {s.quote!r}")
            continue
        cid = f"c{len(nb.commitments) + 1}"
        c = Commitment(
            id=cid, turn=turn, quote=s.quote.strip(), topic=s.topic.strip() or "general",
            role=s.role, specific=s.specific, checkable_by=(s.checkable_by or "none").strip(),
            material=s.material,
        )
        nb.commitments.append(c)
        if c.role in DEFENSE_ROLES and c.material and _shows_now(state, case, c):
            f = _provisional_for(state, c)
            if f:
                new.append(f)

    # 2. An admission of intent. The engine has already had it confirmed by a
    # separate reading of the whole conversation (mind.confirm_intent).
    if reading.intent_admission:
        if quote_in(reading.intent_admission, answer):
            if not nb.intent_admissions:
                new.append(Finding(
                    turn=turn, tag="ADMISSION", points=INTENT_ADMISSION, locked=True,
                    text=f"Admitted intent: \"{reading.intent_admission.strip()}\"",
                    subject="intent",
                ))
            nb.intent_admissions.append(reading.intent_admission.strip())
        else:
            dropped.append(f"intent admission not found in the answer: {reading.intent_admission!r}")

    # 3. Conflicts with the file or with their own earlier words.
    visible_ids = case.investigator_fact_ids()
    for inc in reading.inconsistencies:
        if not any(quote_in(inc.quote, a) for a in answers):
            dropped.append(f"inconsistency quote not said: {inc.quote!r}")
            continue
        ref = inc.conflicts_with.strip()
        ok = False
        if ref.lower().startswith("fact:"):
            ok = ref.split(":", 1)[1].strip() in visible_ids
        elif ref.lower().startswith("earlier:"):
            earlier_quote = ref.split(":", 1)[1].strip().strip('"')
            ok = any(quote_in(earlier_quote, a) for a in earlier) and not quote_in(earlier_quote, answer)
        if not ok:
            dropped.append(f"inconsistency reference not grounded: {ref!r}")
            continue
        key = subject_key(inc.quote) + "|" + subject_key(ref)
        if any(subject_key(i.quote) + "|" + subject_key(i.conflicts_with) == key for i in nb.inconsistencies):
            continue
        iid = f"i{len(nb.inconsistencies) + 1}"
        nb.inconsistencies.append(Inconsistency(
            id=iid, turn=turn, quote=inc.quote.strip(), conflicts_with=ref,
            material=inc.material, explanation=inc.explanation,
        ))
        pts = INCONSISTENCY_MATERIAL if inc.material else INCONSISTENCY_MINOR
        new.append(Finding(
            turn=turn, tag="CONTRADICTION", points=pts, locked=True,
            text=f"\"{inc.quote.strip()}\" conflicts with {ref}: {inc.explanation}".strip(),
            subject=f"inconsistency:{iid}", source_id=iid,
        ))

    # 4. An answer can settle an open conflict. Explained (asked or not): the
    # points come back off. Kept without an explanation, or the story changed,
    # after it was put to them: it stands and costs more.
    for upd in reading.conflict_updates:
        inc = next((i for i in nb.inconsistencies if i.id == upd.id), None)
        if inc is None or inc.status not in ("open", "challenged") or inc.turn == turn:
            continue
        put_to_them = inc.status == "challenged" or (
            last_move_type == "challenge" and last_challenge_id == inc.id
        )
        if upd.outcome == "explained":
            inc.status = "explained"
            state.findings = [f for f in state.findings if f.source_id != inc.id]
            new = [f for f in new if f.source_id != inc.id]
        elif put_to_them:
            inc.status = "stands"
            if inc.material:
                new.append(Finding(
                    turn=turn, tag="CONTRADICTION", points=INCONSISTENCY_STANDS_EXTRA, locked=True,
                    text=f"Put to them and not explained: \"{inc.quote}\"",
                    subject=f"inconsistency-stands:{inc.id}", source_id=inc.id + "+",
                ))

    # 5. Refusing to give an account.
    if reading.refusal and reading.refusal.material:
        subj = subject_key(reading.refusal.subject)
        warned = subj in {subject_key(s) for s in nb.warned_subjects}
        refused_before = {subject_key(r.subject) for r in nb.refusals}
        nb.refusals.append(Refusal(turn=turn, subject=reading.refusal.subject, material=True, after_warning=warned))
        if warned:
            new.append(Finding(
                turn=turn, tag="EVASION", points=REFUSAL_AFTER_WARNING, locked=True,
                text=f"Refused again after being told what refusing means: {reading.refusal.subject}",
                subject=f"refusal-warned:{subj}:{turn}",
            ))
        elif subj not in refused_before:
            k = len(refused_before)
            charge = REFUSAL_CHARGES[min(k, len(REFUSAL_CHARGES) - 1)]
            new.append(Finding(
                turn=turn, tag="EVASION", points=charge, locked=True,
                text=f"Refused to give an account: {reading.refusal.subject}",
                subject=f"refusal:{subj}",
            ))

    # 6. Abuse or threats: a conduct violation of its own.
    if reading.abusive:
        times = sum(1 for f in state.findings + new if f.tag == "CONDUCT")
        if times < CONDUCT_MAX_TIMES:
            nb.conduct_flags.append(reading.abusive_quote or answer[:120])
            new.append(Finding(
                turn=turn, tag="CONDUCT", points=CONDUCT, locked=True,
                text="Abusive or threatening toward the investigator",
                subject=f"conduct:{turn}",
            ))

    state.findings.extend(new)
    return new, dropped


def _shows_now(state: GameState, case: Case, c: Commitment) -> bool:
    """Which checkable defenses show part of their cost in the room. The
    central explanation always does when anything could check it; a
    supporting detail only when one of the case's own records covers it, and
    only up to MAX_DETAIL_CHECKS of them. Everything material is still
    checked after the interview either way; this only keeps the meter honest
    about what the records will actually test."""
    ref = c.checkable_by.strip().lower()
    if ref == "none" or not ref:
        return False
    if c.role == "central_defense":
        return True
    if not any(x.role == "central_defense" for x in state.notebook.commitments):
        return False
    return c.checkable_by.strip() in case.record_ids()


def _provisional_for(state: GameState, c: Commitment) -> Finding | None:
    """A checkable defense shows part of its cost now. One per topic: a second
    claim on the same subject only replaces the first if it is worth more."""
    full = DISPROVED_POINTS[c.role]
    pts = round(full * PROVISIONAL_SHARE)
    subj = "check:" + ("central" if c.role == "central_defense" else subject_key(c.topic))
    existing = next((f for f in state.findings if f.subject == subj), None)
    if existing:
        if existing.points >= pts:
            return None
        state.findings.remove(existing)
    elif c.role != "central_defense":
        details = [f for f in state.findings if f.tag == "TO BE CHECKED" and f.subject != "check:central"]
        if len(details) >= MAX_DETAIL_CHECKS:
            return None
    return Finding(
        turn=c.turn, tag="TO BE CHECKED", points=pts, locked=False,
        text=f"Checkable claim ({c.checkable_by}): \"{c.quote}\"",
        subject=subj, source_id=c.id,
    )


# ---------------------------------------------------------------- after the room
def settle(state: GameState, verifications: Iterable[Verification]) -> tuple[list[Finding], list[dict]]:
    """Replace every provisional entry with what the records showed.

    Returns (final findings, a per-claim summary for the verdict screen).
    One central defense counts once; supporting details count once per topic.
    """
    by_id = {v.commitment_id: v for v in verifications}
    commitments = {c.id: c for c in state.notebook.commitments}
    # A supporting detail only counts as a lie when there is an explanation it
    # supports. Someone who admits the charge and misremembers the menu is
    # not lying about anything.
    has_defense = any(c.role == "central_defense" and not c.withdrawn for c in commitments.values())
    final = [f for f in state.findings if f.locked]
    counted_subjects: set[str] = set()
    summary: list[dict] = []

    for cid, c in commitments.items():
        if c.role not in DEFENSE_ROLES or not c.material:
            continue
        if c.withdrawn:
            # Each abandoned explanation counts, so a new story every time
            # adds up; its details go with it.
            if c.role == "central_defense":
                pts = round(DISPROVED_POINTS[c.role] * PROVISIONAL_SHARE)
                final.append(Finding(
                    turn=c.turn, tag="WITHDRAWN", points=pts, locked=True,
                    text=f"Gave this explanation, then took it back: \"{c.quote}\"",
                    subject=f"withdrawn:{cid}", source_id=cid,
                ))
                summary.append({"claim": c.quote, "status": "WITHDRAWN", "basis": "-", "points": pts,
                                "reason": "They took it back themselves."})
            continue
        if c.role == "defense_detail" and not has_defense:
            continue
        v = by_id.get(cid)
        if v is None:
            continue
        subj = "central" if c.role == "central_defense" else subject_key(c.topic)
        points = 0
        if v.status == "disproved" and subj not in counted_subjects:
            points = DISPROVED_POINTS[c.role]
            counted_subjects.add(subj)
            final.append(Finding(
                turn=c.turn, tag="DISPROVED", points=points, locked=True,
                text=f"\"{c.quote}\" is contradicted by the records ({', '.join(v.fact_ids)})",
                subject="disproved:" + subj, source_id=cid,
            ))
        summary.append({
            "claim": c.quote, "status": v.status.upper(),
            "basis": ", ".join(v.fact_ids) or "-", "points": points, "reason": v.reason,
        })
    return final, summary


def outcome(
    case: Case,
    final_score: int,
    *,
    knowing_spend_admitted: bool,
    central_disproved: bool,
    contradiction_stood: bool,
    refused: bool,
) -> str:
    """The three endings, from worst to best for the player.

    CAUGHT: the case against them reached the threshold.
    POLICY_VIOLATION_ONLY: better than caught, not a win. The charge is shown
      to be a knowing personal expense (admitted, disproved explanation, or a
      material conflict that stood), or they refused to answer something.
    NOT_PROVEN: the win. Nothing above happened: their explanation survived
      the interview and the records, and they answered every question.
    """
    if final_score >= case.threshold:
        return "CAUGHT"
    if knowing_spend_admitted or central_disproved or contradiction_stood or refused:
        return "POLICY_VIOLATION_ONLY"
    return "NOT_PROVEN"
