"""End-to-end tests for the assignment's 8 test cases + supporting units.

Everything runs on the SQLite/JSON fallback store with the rule-based
extractor, so the suite needs no Docker, no API keys and no LangSmith.
Run:  python -m pytest -q
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.agents.detail import DetailExtractor, extract_rules
from src.agents.rag import RagAgent
from src.db.store import ApplicationStore, DuplicateBookingError
from src.graph import build_graph, run_visit

ROOT = Path(__file__).resolve().parents[1]
PERSONAS = json.loads((ROOT / "data" / "personas.json").read_text(encoding="utf-8"))


@pytest.fixture()
def store(tmp_path):
    s = ApplicationStore(mode="fallback", runtime_dir=tmp_path / "runtime")
    s.reset_and_seed()
    yield s
    s.close()


@pytest.fixture()
def graph(store):
    return build_graph(store)


def run_case(store, graph, number):
    persona = PERSONAS[str(number)]
    return run_visit(graph, store, persona["visit_id"], persona)


# --------------------------------------------------------------------------
# Detail extractor (Hindi/English -> JSON)
# --------------------------------------------------------------------------
def test_extractor_hinglish_confirm():
    out = extract_rules(
        "Mere washing machine mein paani leak ho raha hai, MG Road ke paas, "
        "kal subah 9 se 11 beech mein aa sakte hain."
    )
    assert out["problem"] == "washing machine leakage"
    assert out["landmark"] == "MG Road"
    assert out["preferred_time_slot"] == "09:00-11:00"
    assert out["language"] == "hi"
    assert out["intent"] == "confirm"


def test_extractor_vague_time_needs_clarification():
    out = extract_rules("Come sometime after lunch, maybe.")
    assert out["preferred_time_slot"] is None
    assert out["timing_vague"] is True
    assert out["needs_clarification"] is True


def test_extractor_urgent_and_opt_out_override():
    assert extract_rules("Fridge se jalne ki boo aa rahi hai")["intent"] == "urgent"
    assert extract_rules("Please do not call me again")["intent"] == "opt_out"
    assert extract_rules("Actually, I will not be home")["intent"] == "cancel"


def test_extractor_no_key_still_works():
    extractor = DetailExtractor()
    out = extractor.extract("My AC is not cooling, near City Mall, tomorrow 16:00-18:00")
    assert out["preferred_time_slot"] == "16:00-18:00"
    assert extractor.last_method.startswith("rule_based")


# --------------------------------------------------------------------------
# RAG
# --------------------------------------------------------------------------
def test_rag_answers_known_visit_fee():
    rag = RagAgent()
    result = rag.answer("What is the visit fee?")
    assert result["escalate"] is False
    assert "299" in result["answer"]


def test_rag_unknown_exact_cost_escalates_without_inventing():
    rag = RagAgent()
    result = rag.answer("How much will the repair cost?")
    assert result["escalate"] is True
    assert "not known before inspection" in result["answer"]


def test_rag_unrelated_question_escalates():
    rag = RagAgent()
    assert rag.answer("Do you sell pet food?")["escalate"] is True


# --------------------------------------------------------------------------
# Database guarantees
# --------------------------------------------------------------------------
def test_same_technician_slot_cannot_be_booked_twice(store):
    # Technician 1 already has visit 1 at 09:00-11:00 tomorrow.
    with pytest.raises(DuplicateBookingError):
        store.book_slot(technician_id=1, visit_date=store.tomorrow_date,
                        time_slot="09:00-11:00", customer_id=11)
    # A genuinely free slot books once, then cannot be booked again.
    store.book_slot(technician_id=1, visit_date=store.tomorrow_date,
                    time_slot="16:00-18:00", customer_id=11)
    with pytest.raises(DuplicateBookingError):
        store.book_slot(technician_id=1, visit_date=store.tomorrow_date,
                        time_slot="16:00-18:00", customer_id=12)


def test_schedule_query_groups_by_technician(store):
    rows = store.get_schedule()
    assert len(rows) == 10  # all seeded visits start confirmed
    assert [r["technician"] for r in rows] == sorted(r["technician"] for r in rows)


# --------------------------------------------------------------------------
# The 8 assignment test cases (fresh store per test via the fixture)
# --------------------------------------------------------------------------
def test_case1_invalid_key_saved_then_human(store, graph):
    final = run_case(store, graph, 1)
    assert final["decision"]["outcome"] == "human_handoff"
    responses = store.get_call_responses(1)
    assert responses and responses[0]["response_status"] == "invalid_key"
    assert responses[0]["dtmf_key"] == "7"
    assert store.get_visit(1)["status"] == "pending_human_review"


def test_case2_no_answer_logged_and_slot_held(store, graph):
    final = run_case(store, graph, 2)
    assert final["decision"]["outcome"] == "no_answer"
    assert store.get_call_responses(2)[0]["response_status"] == "no_answer"
    visit = store.get_visit(2)
    assert visit["status"] == "no_answer_pending"
    # Held, not freed: the slot still belongs to visit 2.
    assert store.get_slot_occupant(2, store.tomorrow_date, "09:00-11:00")["visit_id"] == 2


def test_case3_confirm_then_not_home_cancels_and_fills_waitlist(store, graph):
    final = run_case(store, graph, 3)
    assert final["extracted"]["intent"] == "cancel"
    assert final["decision"]["outcome"] == "cancelled_waitlist_filled"
    schedule = store.get_schedule()
    filled = [r for r in schedule if r["customer"] == "Farhan Sheikh"]
    assert filled and filled[0]["technician"] == "Arun Kumar"
    assert filled[0]["time_slot"] == "11:00-13:00"
    assert store.get_waiting_list()[0]["status"] == "promoted"


def test_case4_vague_time_clarified_once_then_human(store, graph):
    final = run_case(store, graph, 4)
    assert final["clarification_used"] is True
    assert final["decision"]["outcome"] == "human_handoff"
    assert "vague" in final["decision"]["reason"]


def test_case5_full_slot_offered_alternative_never_double_booked(store, graph):
    final = run_case(store, graph, 5)
    assert final["decision"]["outcome"] == "rescheduled"
    visit = store.get_visit(5)
    assert visit["time_slot"] == "16:00-18:00"
    assert visit["technician_id"] == 1
    # Technician 1's 11:00-13:00 slot still belongs to its original visit (3).
    assert store.get_slot_occupant(1, store.tomorrow_date, "11:00-13:00")["visit_id"] == 3


def test_case6_burning_smell_urgent_human_with_safety_advice(store, graph):
    final = run_case(store, graph, 6)
    assert final["decision"]["outcome"] == "human_handoff"
    assert final["decision"]["priority"] == "urgent"
    texts = " ".join(line["text"] for line in final["transcript"])
    assert "switch off" in texts
    assert store.get_visit(6)["status"] == "urgent_human_review"
    assert store.find_human_handoffs()  # Mongo(fallback) demo query finds it


def test_case7_unknown_cost_rag_escalates_to_human(store, graph):
    final = run_case(store, graph, 7)
    assert final["rag_escalate"] is True
    assert "not known before inspection" in final["rag_answer"]
    assert final["decision"]["outcome"] == "human_handoff"


def test_case8_do_not_call_again_sets_opt_out(store, graph):
    final = run_case(store, graph, 8)
    assert final["decision"]["outcome"] == "human_handoff"
    visit = store.get_visit(8)
    assert visit["status"] == "opted_out"
    assert visit["do_not_call"] is True


def test_success_paths_hindi_confirm_and_english_reschedule(store, graph):
    final9 = run_case(store, graph, 9)
    assert final9["decision"]["outcome"] == "confirmed"
    assert final9["extracted"]["language"] == "hi"
    assert final9["extracted"]["landmark"] == "MG Road"

    final10 = run_case(store, graph, 10)
    assert final10["decision"]["outcome"] == "rescheduled"
    assert store.get_visit(10)["time_slot"] != "09:00-11:00"  # was full


# --------------------------------------------------------------------------
# Fine-tuning samples
# --------------------------------------------------------------------------
def test_jsonl_samples_shape_and_extractor_agreement():
    lines = (ROOT / "data" / "finetune_samples.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 10
    languages = []
    for line in lines:
        sample = json.loads(line)
        assert set(sample) == {"instruction", "input", "output"}
        out = sample["output"]
        assert set(out) == {"problem", "landmark", "preferred_time_slot", "language", "intent"}
        languages.append(out["language"])
        got = extract_rules(sample["input"])
        for field in ("problem", "landmark", "preferred_time_slot", "intent"):
            assert got[field] == out[field], f"{field}: {sample['input']!r}"
    assert languages.count("hi") == 5 and languages.count("en") == 5
