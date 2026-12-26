"""Shared LangGraph state and structured-output schemas.

One state dict flows through every node of the graph (see ``src/graph.py``).
Keeping the shape in one place is what lets a reviewer trace a run:
calling -> detail -> (rag | clarify | offer) -> decision | human_handoff.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel
from typing_extensions import TypedDict

# The only bookable slots in this mock world. The Detail Agent maps free
# text ("kal subah 9 se 11") onto exactly one of these, or None.
TIME_SLOTS = ["09:00-11:00", "11:00-13:00", "14:00-16:00", "16:00-18:00"]


class ExtractedDetails(BaseModel):
    """Structured JSON the Detail Agent must produce (assignment §2)."""

    problem: Optional[str] = None
    landmark: Optional[str] = None
    preferred_time_slot: Optional[str] = None
    language: str = "en"
    intent: str = "unclear"  # confirm|reschedule|cancel|unclear|urgent|opt_out|question
    confidence: float = 0.0
    needs_clarification: bool = False
    # Extra runtime fields (not in the fine-tuning samples):
    timing_vague: bool = False
    question_type: Optional[str] = None  # repair_cost|visit_fee|faq


class FAQAnswer(BaseModel):
    """Structured output contract for an LLM-backed RAG answer."""

    answer: str
    escalate_to_human: bool = False
    source: Optional[str] = None


class AgentState(TypedDict, total=False):
    # Visit being processed (populated from PostgreSQL/SQLite at run start)
    visit_id: int
    visit_date: str
    customer_name: str
    customer_id: int
    technician_id: int
    technician_name: str
    original_slot: str
    original_problem: Optional[str]
    original_landmark: Optional[str]

    # Simulated caller behaviour (telephony is replaced by these fields)
    answered: bool
    dtmf_key: Optional[str]
    second_key: Optional[str]
    utterances: list
    utterance_index: int

    # Agent working memory
    transcript: list  # [{speaker: "agent"|"customer", text: str}]
    call_outcome: str  # confirm|cancel|reschedule|no_answer|invalid
    extracted: Optional[dict]
    alternative: Optional[dict]  # {technician_id, technician_name, time_slot}
    slot_full: bool
    clarification_used: bool
    rag_answer: Optional[str]
    rag_escalate: bool
    rag_source: Optional[str]
    human_reason: Optional[str]
    priority: Optional[str]

    # Final result for this customer
    decision: Optional[dict]  # {outcome, reason, ...}
