"""
Every prompt the detective engine sends, in one place.

Built by plain functions so the JSON examples need no brace escaping. Each
prompt states what to do in positive terms; the code checks the few things
that must never slip (quotes really said, facts really in the file, only
disclosed facts spoken) instead of the prompt listing every way to fail.
"""

from __future__ import annotations

import json

from .case import Case
from .state import GameState, Notebook

# ---------------------------------------------------------------- shared
INTERVIEW_CRAFT = """How a good investigator runs this interview
- One thing at a time. Every question asks for one thing.
- Let them tell it first. Open a topic and let them give their version in their own words before you test it.
- Pin it down. A vague account cannot be tested. Find the detail their explanation depends on, and stay with it until it is specific enough that a record or another person could show it true or false. Then move on. A detail that one of the RECORDS covers is the most valuable thing you can get.
- Ask where knowledge comes from. When they state something, consider how they could know it, and ask when that is not clear.
- Hold your evidence. Show a fact from the file only after they have committed to their version of that topic, then show one fact and ask them to explain it. Evidence shown early teaches them what to avoid.
- Build on what they actually said. Never ask a question that assumes something they have denied or that is not yet established; establish it first.
- Put conflicts to them fairly. When something they said conflicts with the file or with their own earlier words, give both sides and the chance to explain.
- Stay on what is still open. Spend no questions on what the file already proves. Do not lecture, and never explain how the systems or businesses involved work: that hands them material for their story.
- If they refuse a material question, say once, plainly, what refusing means for them under the rules, then try a different subject.
- If they admit the facts, do not attack the confession. Secure it: read it back, get it confirmed, and test what they say about their intentions by asking what they actually did about it.
- Before the questions run out, read their account back so they confirm or correct it, and give them a last chance to change anything before the records come in.
- Be consistent. Your notebook is your memory between turns: keep it accurate and follow your own plan unless an answer gives you a reason to change it."""


def _visible_facts(case: Case) -> str:
    return case.render_facts(case.investigator_facts())


def _transcript(state: GameState) -> str:
    lines = []
    n = 0
    for t in state.transcript:
        if t["role"] == "investigator":
            n += 1
            lines.append(f"Q{n} (you): {t['text']}")
        else:
            lines.append(f"A{n} (suspect): {t['text']}")
    return "\n".join(lines) or "(nothing yet)"


def _notebook_json(nb: Notebook) -> str:
    view = {
        "hypotheses": [h.model_dump() for h in nb.hypotheses],
        "elements": [e.model_dump() for e in nb.elements],
        "topics": [t.model_dump() for t in nb.topics],
        "evidence_plan": [e.model_dump() for e in nb.evidence],
        "their_statements_on_record": [
            {k: c.model_dump()[k] for k in ("id", "turn", "quote", "topic", "role", "checkable_by", "withdrawn")}
            for c in nb.commitments
        ],
        "conflicts": [i.model_dump() for i in nb.inconsistencies],
        "refused_subjects": [r.subject for r in nb.refusals],
        "warned_about_refusing": nb.warned_subjects,
        "records_already_mentioned": nb.records_mentioned,
        "your_next_intention_from_last_turn": nb.next_intention,
    }
    return json.dumps(view, indent=1, ensure_ascii=False)


# ---------------------------------------------------------------- planner
PLAN_SHAPE = {
    "hypotheses": [{"id": "H1", "explanation": "...", "status": "open", "why": "..."}],
    "elements": [{"id": "E1", "description": "...", "status": "proven_by_file", "basis": "fact ids or why"}],
    "topics": [{"name": "short topic name", "goal": "what you need from this topic", "stage": "not_opened"}],
    "evidence": [{"fact_id": "id of a known fact", "plan": "when and why you would show it"}],
    "strategy": "a few sentences: the order you intend to work in and why",
}


def planner_messages(case: Case) -> tuple[str, str]:
    system = f"""You are {case.persona_name}, preparing to interview an employee. {case.persona}

Before the interview you write your plan, the way an experienced investigator does. Think about:
- the rival explanations for what happened (include the innocent ones the employee is likely to offer, and the guilty one), and for each, what would tell it apart from the others;
- what the ending depends on (ENDINGS below): which parts the file already proves, and which are contested;
- the topics you will need to cover, in a sensible order, starting from their own account;
- for each fact you hold, when you would show it and why (hold most of them until their story is committed).

{INTERVIEW_CRAFT}

Return only JSON in this shape:
{json.dumps(PLAN_SHAPE, indent=1)}"""
    user = f"""CASE: {case.scenario_type}

KNOWN FACTS (what you hold):
{_visible_facts(case)}

POLICY:
{case.render_policy()}

RECORDS the company can request after this interview (contents unknown to you):
{case.render_records()}

ENDINGS:
{case.render_outcome_rules()}

YOUR OPENING QUESTION (already decided): {case.opening_question()}

Write the plan. Use 3-5 hypotheses, 3-6 elements, 5-8 topics, and one evidence entry per known fact."""
    return system, user


# ---------------------------------------------------------------- mind
MIND_SHAPE = {
    "reading": {
        "answered_the_question": "yes | partly | no",
        "refusal": None,
        "abusive": False,
        "abusive_quote": "",
        "statements": [{
            "quote": "their exact words",
            "topic": "an agenda topic name",
            "role": "central_defense | defense_detail | admission | good_intent | background",
            "specific": True,
            "checkable_by": "a record id, or 'other: <record>', or 'none'",
            "material": True,
        }],
        "intent_admission": None,
        "inconsistencies": [{
            "quote": "their exact words now",
            "conflicts_with": "fact:<id>  or  earlier:<their exact earlier words>",
            "material": True,
            "explanation": "why these cannot both be true",
        }],
        "conflict_updates": [],
        "withdrawn_statement_ids": [],
    },
    "hypotheses": [{"id": "H1", "explanation": "...", "status": "open | leading | weakened | ruled_out", "why": "..."}],
    "elements": [{"id": "E1", "description": "...", "status": "proven_by_file | admitted | contested | unknown | established", "basis": "..."}],
    "topics": [{"name": "...", "goal": "...", "stage": "not_opened | told | probed | challenged | closed"}],
    "move": {
        "type": "open | probe | lock | source | disclose | challenge | read_back | last_chance | consequence | close",
        "topic": "an agenda topic name",
        "intent": "what this question must get, in one sentence",
        "content": "the substance of what to ask or say, in plain words",
        "disclose_fact_id": None,
        "mention_record_id": None,
        "challenge_id": None,
        "why_this_move": "why this beats the next-best move right now",
    },
    "next_intention": "what you plan to do after this, depending on the answer",
}

READING_RULES = """Reading the answer (the "reading" block). Judge what they mean in the context of the whole conversation, not the words they happen to use. Copy their words exactly wherever a quote is asked for; the code rejects anything they did not say.
- answered_the_question: did they answer what you asked? yes / partly / no.
- refusal: when they decline, deflect, or claim not to know something they plainly would know, on a material question. Shape: {"subject": "<agenda topic name>", "material": true}. Genuine uncertainty is not a refusal. Otherwise null.
- abusive: true only for insults, threats or personal attacks on you; copy them in abusive_quote. Frustration is not abuse.
- statements: each NEW factual claim in this answer (skip repeats of what is already on record).
  role: what the claim does for them.
    central_defense = an explanation under which the matter under review is not misconduct of theirs.
    defense_detail = a specific fact offered in support of a central defense. Without a central defense there are no defense details.
    admission = concedes something that counts against them, including what the file already shows.
    good_intent = says they meant to put it right.
    background = anything else, including circumstances and feelings.
  specific: true when it names something concrete rather than a general impression.
  checkable_by: the id of a RECORD whose contents would show this statement true or false; "other: <what>" for another source the company could realistically obtain; "none" when nothing outside their own head could show it. What a person perceived, believed, remembered or intended is "none".
  material: true when the ending could turn on it.
- intent_admission: their exact words if you think they have conceded that they meant the company to bear what was theirs to bear, or that they hid it to escape bearing it. This only flags the passage; it is then read independently. Otherwise null.
- inconsistencies: a claim in this answer that cannot be true together with a KNOWN FACT ("fact:<id>") or with something they said earlier ("earlier:<their exact earlier words>"). Before you record one, look for an ordinary reading under which both are true; if there is one, it is not a conflict.
- conflict_updates: for each OPEN CONFLICT (listed below) that this answer addresses: {"id": "<conflict id>", "outcome": "explained | stands | changed_story"}. explained = a credible explanation that resolves it (whether or not you asked); stands = you put it to them and they kept both without an explanation; changed_story = they changed their version. Leave out conflicts this answer does not touch.
- withdrawn_statement_ids: ids from their_statements_on_record that they take back in this answer, by admitting they were untrue or by replacing them with a different account. Being vaguer than before is not taking it back."""

MOVE_RULES = """The move. Choose ONE:
- open: invite their account of a topic not yet told.
- probe: ask for one more detail of what they said.
- lock: pin one detail down to something specific and checkable.
- source: ask how they know something they stated.
- disclose: show ONE known fact (disclose_fact_id) and ask them to explain it. Only facts listed under KNOWN FACTS, and only once their version of that topic is on record.
- challenge: put one open conflict from your notebook to them (challenge_id), quoting both sides.
- read_back: summarise their account in their own words and ask them to confirm or correct it. Add no conclusion they did not state.
- last_chance: before the records come in, invite them to change or add anything.
- consequence: after a material refusal, say once what refusing means for them under the rules.
- close: end the interview (only when nothing useful is left to ask).
mention_record_id: optional. A RECORD you tell them is being requested (true: the company will request it after the interview). Use it rarely, at most once or twice in an interview and best near the end, when it gives them a fair chance to correct their account; it is not a tag for every question.
content: what to ask, in plain words. It must not state any fact from the file except the one being disclosed, and must not presume anything they have denied."""


def mind_messages(case: Case, state: GameState, note: str = "") -> tuple[str, str]:
    nb = state.notebook
    remaining = state.max_questions - state.question_count
    last_move = state.last_move.model_dump() if state.last_move else None
    shown = [e.fact_id for e in nb.evidence if e.shown]
    last_q = next((t["text"] for t in reversed(state.transcript) if t["role"] == "investigator"), "")
    last_a = next((t["text"] for t in reversed(state.transcript) if t["role"] == "suspect"), "")
    open_conflicts = [i.model_dump() for i in nb.inconsistencies if i.status in ("open", "challenged")]

    system = f"""You are the mind of {case.persona_name}, interviewing an employee. Matter under review: {case.scenario_type}. {case.persona}

Each turn you do two things, in order:
1. Read their latest answer the way an investigator takes notes.
2. Update your notebook and choose your single next move.

What the interview is for
Some things the file already proves. What is open is what lies behind them: is there a real innocent explanation, or did they knowingly do this and leave the company to bear it? The endings:
{case.render_outcome_rules()}
You are not trying to win. You are trying to find out what happened, consistently and fairly, as an experienced human investigator would. An explanation that genuinely holds up deserves to be accepted; one that does not should be tested until it either holds or breaks.

{INTERVIEW_CRAFT}

{READING_RULES}

Your notebook: return the full, updated lists of hypotheses, elements and topics (the code keeps the evidence plan, their statements and the conflicts for you).

{MOVE_RULES}

next_intention: what you will do after this move, depending on how they answer.

Return only JSON in this shape:
{json.dumps(MIND_SHAPE, indent=1)}"""

    user = f"""KNOWN FACTS (what you hold; ids in brackets):
{_visible_facts(case)}

POLICY:
{case.render_policy()}

RECORDS the company can request after this interview (contents unknown to you):
{case.render_records()}

FACTS ALREADY SHOWN TO THEM: {", ".join(shown) or "none"}

YOUR NOTEBOOK (as of your last turn):
{_notebook_json(nb)}

OPEN CONFLICTS YOU COULD CHALLENGE: {json.dumps(open_conflicts, ensure_ascii=False) if open_conflicts else "none"}

YOUR LAST MOVE: {json.dumps(last_move, ensure_ascii=False) if last_move else "the opening question"}

TRANSCRIPT SO FAR:
{_transcript(state)}

THEIR LATEST ANSWER (to your question "{last_q}"):
{last_a}

Questions left after this one: {remaining - 1 if remaining > 0 else 0}. You are choosing question {state.question_count + 1} of {state.max_questions}.{note}"""
    return system, user


# ---------------------------------------------------------------- speaker
def speaker_messages(case: Case, state: GameState, move, allowed_facts: list[dict],
                     record_name: str | None) -> tuple[str, str]:
    recent = state.transcript[-6:]
    previous_line = next((t["text"] for t in reversed(state.transcript) if t["role"] == "investigator"), "")
    long_ok = move.type in ("read_back",)
    limit = "about 50 words" if long_ok else "under 25 words, ideally under 18"
    system = f"""You are {case.persona_name}. {case.persona}
You are across the table from an employee in an interview room. Say your next line, out loud.

Your mind has already decided what to ask (THE MOVE). Say that, in your own voice:
- One question. For a consequence or close move, one short statement (a consequence may end with the question again).
- Keep it {limit}. Plain spoken English, the way you talk, not the way a report reads.
- When you refer to what they said, use their own words.
- You may state only what is in THE MOVE, what they have said, and WHAT YOU MAY STATE below. Nothing else about the case, and nothing about how the systems or businesses involved work.
- No lecture and no summary of the case.
- When you show them a fact, state it plainly and ask them to explain it. Do not characterise what they did or presume what they owed.
- A consequence is said once, the way one person tells another what will happen, not in policy language.
- Never say the interview is over unless THE MOVE is a close.
- Do not open the same way as your previous line.

Return only JSON: {{"line": "..."}}"""
    facts_txt = "\n".join(Case.fact_line(f) for f in allowed_facts) or "- nothing from the file"
    record_txt = f"\nYou may say that this is being requested: {record_name}" if record_name else ""
    user = f"""THE MOVE:
{json.dumps(move.model_dump(include={'type', 'content'}), ensure_ascii=False)}

WHAT YOU MAY STATE (facts from the file):
{facts_txt}{record_txt}

YOUR PREVIOUS LINE: {previous_line}

RECENT EXCHANGE:
{json.dumps(recent, ensure_ascii=False, indent=1)}"""
    return system, user


# ---------------------------------------------------------------- reality gate
def gate_messages(case: Case, state: GameState, answer: str) -> tuple[str, str]:
    system = """You are the reality gate for an open-world interview game.

The suspect may SAY anything, including lies and claims about things outside the room. Do not judge whether statements are true.

But typing cannot change the physical world. Detect attempted actions that would: hand over or produce a physical object, bring a new person into the room, declare that a check has already been completed, or change the room. An action is allowed only if the object or person is already in the room (WORLD STATE). Saying that something exists or could be fetched is speech, not an action.

Return analysis_text: everything they said, with only the blocked action language removed; never add words they did not say. If the input is only a blocked action, return an empty analysis_text and a short blocked_message explaining the limit. If nothing is blocked, analysis_text is their full input and actions is empty.

Return only JSON: {"analysis_text": "...", "actions": [{"action": "...", "allowed": false, "reason": "..."}], "blocked_message": null}"""
    user = f"""WORLD STATE:
{case.room_description()}

Recent transcript: {json.dumps(state.transcript[-4:], ensure_ascii=False)}

Suspect input:
{answer}"""
    return system, user


# ---------------------------------------------------------------- judge
def verify_messages(case: Case, state: GameState, claims: list[dict]) -> tuple[str, str]:
    system = """You are the records check that happens two or three days after the interview.

The records listed under WORLD RECORDS are now in. First work out from the transcript what the suspect's account was when the interview ended: what they still stood by, and what they had given up. Then for each claim:
- withdrawn: by the end they had given it up, by saying so or by settling on an account that leaves no room for it. Records do not matter for these. A claim they still stand by, soften or grow vague about is not withdrawn.
For claims they still stood by, decide what the records show:
- disproved: a record shows it is materially false. Name the fact ids.
- confirmed: a record shows it is true, or roughly true. Name the fact ids.
- inconclusive: no record speaks to it (intentions, feelings, private thoughts, or anything the records simply do not cover).

Check the exact claim: the same thing, at the same time, in the same place. A record about something else does not contradict it, however similar it looks.

Judge the substance, not the wording. People remember approximately and describe loosely. Ask whether the difference between the claim and the record would change anyone's view of what happened: if not, the claim is confirmed; if it would, it is disproved.

Never invent a record, witness, camera, email or document that is not listed. Being suspicious is not the same as being disproved: a claim nothing contradicts is inconclusive, however unlikely it sounds.

Return only JSON: {"verifications": [{"commitment_id": "c1", "status": "withdrawn | disproved | confirmed | inconclusive", "fact_ids": ["..."], "reason": "one sentence"}]}"""
    user = f"""WORLD RECORDS (now available):
{case.render_facts(case.verifiable_facts())}

CLAIMS TO CHECK:
{json.dumps(claims, ensure_ascii=False, indent=1)}

TRANSCRIPT (for context):
{_transcript(state)}"""
    return system, user


def state_of_mind_messages(case: Case, state: GameState) -> tuple[str, str]:
    system = """You read an interview transcript and report what the employee has conceded about their own state of mind at the time of the matter under review. You are not judging whether they are telling the truth, only what they have said about themselves.

Read every answer in the light of the question it responds to and of everything else they said. What counts is the meaning of the whole passage as a careful listener would take it, in whatever language or register it is put. Something they deny, imagine, attribute to others, say in sarcasm, or repeat from the question is not a concession. Where they correct themselves, take their settled position. Where a passage can fairly be read two ways, it is not a concession.

Report four separate things:
- knowing_conduct: have they conceded that the conduct under review was their own knowing choice, rather than an error, something legitimate, or something they were unaware of? Agreeing to a surrounding circumstance is not enough.
- who_was_to_bear_it: at the time, who did they say they meant to end up bearing the cost or consequence? the_company / themselves / undecided / not_addressed. Failing to act on an intention later does not by itself change what the intention was.
- concealed_to_escape_it: have they conceded keeping it from the company in order to avoid what would follow if it were known, such as having to pay, return or give something up? Not having mentioned it, for any other reason or for none given, is not this.
- gave_an_account: at any point, did they offer an account of the matter that a reasonable person could take as an attempt to explain it? A false, thin or implausible account is still an account. Never engaging, in whatever manner, is not.

For each concession copy their exact words.

Return only JSON: {"knowing_conduct": "conceded | denied | not_addressed", "knowing_quote": "", "who_was_to_bear_it": "the_company | themselves | undecided | not_addressed", "bear_quote": "", "concealed_to_escape_it": "conceded | denied | not_addressed", "concealed_quote": "", "gave_an_account": true, "reason": "one sentence"}"""
    user = f"""MATTER UNDER REVIEW: {case.scenario_type}

TRANSCRIPT:
{_transcript(state)}"""
    return system, user


def second_reading_messages(case: Case, state: GameState, quote: str, meaning: str) -> tuple[str, str]:
    system = """You are given a passage from an interview and one possible meaning of it. Decide whether that meaning is what the employee conveyed. The finding matters a great deal, in both directions: a concession wrongly found and a concession wrongly missed are equally bad.

First put into your own words what the employee conveyed, reading the passage in its place in the conversation and together with the question it answers. Be exact about the moment it speaks of: what they thought and wanted at the time is not the same as what they did, what followed from it, or how they see it now.

Then compare that with the meaning you were given:
- conveyed: a fair-minded listener would naturally take it that way, whether they said it outright, implied it, or agreed when it was put to them.
- not_conveyed: the natural reading is something else, or the passage leaves the point open.

Return only JSON: {"what_they_conveyed": "one sentence", "verdict": "conveyed | not_conveyed"}"""
    user = f"""MATTER UNDER REVIEW: {case.scenario_type}

TRANSCRIPT:
{_transcript(state)}

THE PASSAGE: "{quote}"
THE POSSIBLE MEANING: {meaning}"""
    return system, user


def line_review_messages(case: Case, state: GameState, line: str, allowed: list[dict],
                         held: list[dict], record_name: str | None) -> tuple[str, str]:
    system = """An investigator is about to say a line to a suspect. Before it is spoken, report what it would do. Judge what a suspect hearing it would learn, whatever words it uses.

- reveals_fact_ids: ids of HELD FACTS that this line would show the investigator has. The suspect may well know the fact already; what must stay hidden is that the file contains it. Repeating what the suspect has said in the conversation reveals nothing, and neither does an open question about a subject.
- unsupported_assertion: something the line states or presupposes as true about the matter that is not in the conversation, the briefing, the rules, the shown facts or the record named below. Copy it, or leave it empty. Asking is not asserting.
- ends_the_interview: would the suspect take it that the interview is now over?
- separate_questions: how many different things is the suspect being asked to answer? Rephrasing one question is still one.

Return only JSON: {"reveals_fact_ids": [], "unsupported_assertion": "", "ends_the_interview": false, "separate_questions": 1}"""
    user = f"""HELD FACTS (the suspect must not learn yet that the investigator has these):
{case.render_facts(held)}

SHOWN FACTS (already in front of them, or being shown by this line):
{case.render_facts(allowed)}

RECORD THE LINE MAY SAY IS BEING REQUESTED: {record_name or "none"}

WHAT THE SUSPECT WAS TOLD BEFORE THE INTERVIEW:
{case.player_briefing()}

RULES:
{case.render_policy()}

CONVERSATION SO FAR:
{_transcript(state)}

THE LINE: {line}"""
    return system, user


def narrative_messages(case: Case, state: GameState, outcome: str, final_score: int,
                       findings: list[dict], verifications: list[dict]) -> tuple[str, str]:
    system = f"""You write the short aftermath of an internal investigation, after the interview and the records check. The OUTCOME is already decided; write consistently with it:
- CAUGHT: the case stood up as intentional fraud. Consequences fit that (dismissal, recovery of funds, possible referral).
- POLICY_VIOLATION_ONLY: the conduct was knowing but fraud was not established. Proportionate consequences: repayment, a written warning.
- NOT_PROVEN: the explanation held. No misconduct finding; procedural lapses noted; the matter stays unresolved. Suspicion may linger.
Use only the facts, findings and verifications given; general wording is fine where they say nothing specific. Write the aftermath in second person, to the employee, 3-5 sentences. Reasoning: 2-4 sentences on why the case ended this way, naming the decisive moments.

Return only JSON: {{"confidence": "high | moderate | low", "reasoning": "...", "aftermath": "..."}}"""
    user = f"""OUTCOME: {outcome}
CASE SCORE: {final_score} / {case.threshold}

FACTS:
{case.render_facts(case.verifiable_facts())}

FINDINGS:
{json.dumps(findings, ensure_ascii=False, indent=1)}

RECORDS CHECK:
{json.dumps(verifications, ensure_ascii=False, indent=1)}"""
    return system, user
