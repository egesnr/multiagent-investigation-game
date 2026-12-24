"""
State and model-output shapes for the detective engine.

Two kinds of thing live here:
  - the investigator's notebook, which the mind rewrites every turn and the
    code reads to score, to control evidence and to brief the speaker;
  - the JSON shapes each model call must return (validated in llm.call_json).

Every list field has a default so a model that leaves one out still parses;
the code then treats it as empty rather than failing the turn.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------- notebook
HypStatus = Literal["open", "leading", "weakened", "ruled_out"]
ElementStatus = Literal["proven_by_file", "admitted", "contested", "unknown", "established"]
TopicStage = Literal["not_opened", "told", "probed", "challenged", "closed"]
Role = Literal["central_defense", "defense_detail", "admission", "good_intent", "background"]
MoveType = Literal[
    "open", "probe", "lock", "source", "disclose", "challenge",
    "read_back", "last_chance", "consequence", "close",
]


class Hypothesis(BaseModel):
    id: str
    explanation: str
    status: HypStatus = "open"
    why: str = ""


class Element(BaseModel):
    id: str
    description: str
    status: ElementStatus = "unknown"
    basis: str = ""


class Topic(BaseModel):
    name: str
    goal: str = ""
    stage: TopicStage = "not_opened"


class EvidenceItem(BaseModel):
    fact_id: str
    plan: str = ""
    shown: bool = False
    shown_turn: Optional[int] = None


class Commitment(BaseModel):
    id: str
    turn: int
    quote: str
    topic: str
    role: Role
    specific: bool = False
    checkable_by: str = "none"
    material: bool = False
    withdrawn: bool = False


class Inconsistency(BaseModel):
    id: str
    turn: int
    quote: str
    conflicts_with: str
    material: bool = True
    explanation: str = ""
    status: Literal["open", "challenged", "stands", "explained"] = "open"


class Refusal(BaseModel):
    turn: int
    subject: str
    material: bool = True
    after_warning: bool = False


class Finding(BaseModel):
    """One entry on the board. Points are what the UI meter shows; `locked`
    findings cannot come back off, provisional ones are settled by the
    records check after the interview."""

    turn: int
    tag: str
    text: str
    points: int
    locked: bool = True
    subject: str = ""
    source_id: str = ""


class Notebook(BaseModel):
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    elements: list[Element] = Field(default_factory=list)
    topics: list[Topic] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    commitments: list[Commitment] = Field(default_factory=list)
    inconsistencies: list[Inconsistency] = Field(default_factory=list)
    refusals: list[Refusal] = Field(default_factory=list)
    warned_subjects: list[str] = Field(default_factory=list)
    intent_admissions: list[str] = Field(default_factory=list)
    conduct_flags: list[str] = Field(default_factory=list)
    records_mentioned: list[str] = Field(default_factory=list)
    next_intention: str = ""


class Move(BaseModel):
    type: MoveType = "probe"
    topic: str = ""
    intent: str = ""
    content: str = ""
    disclose_fact_id: Optional[str] = None
    mention_record_id: Optional[str] = None
    challenge_id: Optional[str] = None
    why_this_move: str = ""

    @field_validator("disclose_fact_id", "mention_record_id", "challenge_id", mode="before")
    @classmethod
    def _blank_to_none(cls, v):
        if v is None:
            return None
        v = str(v).strip()
        return v or None if v.lower() not in {"none", "null", "n/a"} else None


# ---------------------------------------------------------------- model outputs
class PlanOut(BaseModel):
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    elements: list[Element] = Field(default_factory=list)
    topics: list[Topic] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    strategy: str = ""


class StatementOut(BaseModel):
    quote: str
    topic: str = ""
    role: Role = "background"
    specific: bool = False
    checkable_by: str = "none"
    material: bool = False


class InconsistencyOut(BaseModel):
    quote: str
    conflicts_with: str
    material: bool = True
    explanation: str = ""


class RefusalOut(BaseModel):
    subject: str
    material: bool = True


class ConflictUpdate(BaseModel):
    id: str
    outcome: Literal["explained", "stands", "changed_story"]


class Reading(BaseModel):
    answered_the_question: Literal["yes", "partly", "no"] = "yes"
    refusal: Optional[RefusalOut] = None
    abusive: bool = False
    abusive_quote: str = ""
    statements: list[StatementOut] = Field(default_factory=list)
    intent_admission: Optional[str] = None
    inconsistencies: list[InconsistencyOut] = Field(default_factory=list)
    conflict_updates: list[ConflictUpdate] = Field(default_factory=list)
    withdrawn_statement_ids: list[str] = Field(default_factory=list)

    @field_validator("intent_admission", mode="before")
    @classmethod
    def _blank_admission(cls, v):
        if v is None:
            return None
        v = str(v).strip()
        return None if not v or v.lower() in {"none", "null", "n/a"} else v


class MindOut(BaseModel):
    reading: Reading = Field(default_factory=Reading)
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    elements: list[Element] = Field(default_factory=list)
    topics: list[Topic] = Field(default_factory=list)
    move: Move = Field(default_factory=Move)
    next_intention: str = ""


class SpeakerOut(BaseModel):
    line: str


class GateAction(BaseModel):
    action: str
    allowed: bool
    reason: str = ""


class GateOut(BaseModel):
    analysis_text: str = ""
    actions: list[GateAction] = Field(default_factory=list)
    blocked_message: Optional[str] = None

    @property
    def has_blocked_action(self) -> bool:
        return any(not a.allowed for a in self.actions)


class Verification(BaseModel):
    commitment_id: str
    status: Literal["disproved", "confirmed", "inconclusive", "withdrawn"]
    fact_ids: list[str] = Field(default_factory=list)
    reason: str = ""


class VerifyOut(BaseModel):
    verifications: list[Verification] = Field(default_factory=list)


class StateOfMindOut(BaseModel):
    """What the suspect has conceded about their own mind, read from the whole
    conversation. The parts are asked separately and combined in code, so no
    single yes/no label decides a game."""

    knowing_conduct: Literal["conceded", "denied", "not_addressed"] = "not_addressed"
    knowing_quote: str = ""
    who_was_to_bear_it: Literal["the_company", "themselves", "undecided", "not_addressed"] = "not_addressed"
    bear_quote: str = ""
    concealed_to_escape_it: Literal["conceded", "denied", "not_addressed"] = "not_addressed"
    concealed_quote: str = ""
    gave_an_account: bool = True
    reason: str = ""


class SecondReadingOut(BaseModel):
    what_they_conveyed: str = ""
    verdict: Literal["conveyed", "not_conveyed"] = "not_conveyed"


class LineReviewOut(BaseModel):
    """What one drafted investigator line would do if it were said aloud."""

    reveals_fact_ids: list[str] = Field(default_factory=list)
    unsupported_assertion: str = ""
    ends_the_interview: bool = False
    separate_questions: int = 1


class NarrativeOut(BaseModel):
    confidence: str = "moderate"
    reasoning: str = ""
    aftermath: str = ""


class SuspectOut(BaseModel):
    answer: str


# ---------------------------------------------------------------- game
class TurnLog(BaseModel):
    turn: int
    question: str
    answer: str
    reading: dict = Field(default_factory=dict)
    dropped: list[str] = Field(default_factory=list)
    move: dict = Field(default_factory=dict)
    line: str = ""
    new_findings: list[Finding] = Field(default_factory=list)
    timings: list[dict] = Field(default_factory=list)


class GameState(BaseModel):
    case_path: str
    notebook: Notebook = Field(default_factory=Notebook)
    transcript: list[dict] = Field(default_factory=list)
    question_count: int = 0
    max_questions: int = 8
    findings: list[Finding] = Field(default_factory=list)
    turns: list[TurnLog] = Field(default_factory=list)
    last_move: Optional[Move] = None
    last_line: str = ""
    last_world_notice: Optional[str] = None
    ended: bool = False
    decided_in_room: bool = False
