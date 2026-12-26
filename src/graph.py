"""LangGraph wiring: Calling Agent -> Detail Agent -> Decision Agent,
with RAG, clarification/alternative sub-nodes and a human-handoff node.

Graph shape (conditional edges are the routing functions below):

    calling_agent ──no_answer──▶ record_no_answer ──────────────────────▶ END
        │  ├──invalid (after re-prompt)──▶ human_handoff ────────────────▶ END
        │  ├──cancel─────────────────────▶ decision_agent ───────────────▶ END
        │  └──confirm / reschedule──▶ detail_agent
        │                                ├──question──▶ rag_agent ──▶ decision / human
        │                                ├──urgent / opt_out──▶ human_handoff
        │                                ├──vague──▶ clarify_agent ──▶ slot_check / human
        │                                ├──cancel──▶ decision_agent
        │                                └──clean──▶ slot_check_agent
        │                                              ├──free──▶ decision_agent
        │                                              └──full──▶ offer_alternative ──▶ decision / human
        └──▶ decision_agent ──▶ END        human_handoff ──▶ END
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.agents.detail import DetailExtractor, is_acceptance
from src.agents.rag import RagAgent
from src.state import AgentState

OPENING = (
    "Hello, this is Shramii Home Appliance Repair calling to confirm your "
    "repair visit for tomorrow. Press 1 to confirm, 2 to cancel, or "
    "3 to reschedule."
)


def _said(state: dict, speaker: str, text: str) -> dict:
    """Return a new transcript list with one line appended (state is replaced, not mutated)."""
    return [*state.get("transcript", []), {"speaker": speaker, "text": text}]


def _next_utterance(state: dict):
    idx = state.get("utterance_index", 0)
    utterances = state.get("utterances", [])
    if idx >= len(utterances):
        return None, idx
    return utterances[idx], idx + 1


def build_graph(store, extractor: DetailExtractor | None = None, rag: RagAgent | None = None):
    extractor = extractor or DetailExtractor()
    rag = rag or RagAgent()

    # ------------------------------------------------------------------
    # helpers shared by nodes
    # ------------------------------------------------------------------
    def save_decision(state: dict, decision: dict) -> None:
        store.save_decision(
            {
                "visit_id": state.get("visit_id"),
                "customer_id": state.get("customer_id"),
                "customer_name": state.get("customer_name"),
                "visit_date": state.get("visit_date"),
                "extracted": state.get("extracted"),
                "decision": decision,
                "call_outcome": state.get("call_outcome"),
            }
        )

    def visit_row(state: dict) -> dict:
        return store.get_visit(state["visit_id"]) or {}

    # ------------------------------------------------------------------
    # 1) CALLING AGENT — DTMF prompt, replies, saves every response
    # ------------------------------------------------------------------
    def calling_agent(state: AgentState) -> dict:
        transcript = _said(state, "agent", OPENING)
        visit = {"visit_id": state["visit_id"], "visit_date": state["visit_date"],
                 "customer_id": state["customer_id"]}

        if not state.get("answered", True):
            store.save_call_response(visit, None, "no_answer", "No answer; retry queued")
            return {"transcript": transcript, "call_outcome": "no_answer"}

        key = state.get("dtmf_key")
        valid = {"1": "confirm", "2": "cancel", "3": "reschedule"}
        second = state.get("second_key")

        if key in valid:
            outcome = valid[key]
            store.save_call_response(visit, key, outcome)
            if outcome == "confirm":
                transcript = [*transcript, {"speaker": "agent", "text":
                    "Thank you. To confirm your visit, please tell me the appliance problem, "
                    "a nearby landmark, and your preferred time slot."}]
            elif outcome == "cancel":
                transcript = [*transcript, {"speaker": "agent", "text":
                    "Okay, your visit for tomorrow is cancelled. Thank you for letting us know."}]
            else:
                transcript = [*transcript, {"speaker": "agent", "text":
                    "Sure, we can reschedule. Please tell me the problem, a nearby landmark, "
                    "and the new time slot you prefer."}]
            return {"transcript": transcript, "call_outcome": outcome}

        # Wrong key (test case 1 presses 7): save it, re-prompt once.
        store.save_call_response(visit, key, "invalid_key", f"Wrong key '{key}' pressed")
        transcript = [*transcript, {"speaker": "agent", "text":
            "Sorry, I did not understand that key. Please press 1 to confirm, "
            "2 to cancel, or 3 to reschedule."}]
        if second in valid:
            store.save_call_response(visit, second, valid[second], "valid after re-prompt")
            return {"transcript": transcript, "call_outcome": valid[second]}
        if second is not None:
            store.save_call_response(visit, second, "invalid_key", "Wrong key after re-prompt")
        return {"transcript": transcript, "call_outcome": "invalid"}

    def route_after_calling(state: AgentState) -> str:
        return {
            "no_answer": "record_no_answer",
            "invalid": "human_handoff",
            "cancel": "decision_agent",
        }.get(state.get("call_outcome"), "detail_agent")

    def record_no_answer(state: AgentState) -> dict:
        decision = {
            "outcome": "no_answer",
            "reason": "Customer did not answer; one retry is queued and the slot is held pending the retry.",
            "action": "retry_once",
        }
        store.update_visit(state["visit_id"], status="no_answer_pending")
        save_decision(state, decision)
        return {"decision": decision}

    # ------------------------------------------------------------------
    # 2) DETAIL AGENT — Hindi/English reply -> structured JSON
    # ------------------------------------------------------------------
    def detail_agent(state: AgentState) -> dict:
        text, idx = _next_utterance(state)
        transcript = list(state.get("transcript", []))
        if text is None:
            extracted = {"problem": None, "landmark": None, "preferred_time_slot": None,
                         "language": "en", "intent": "unclear", "confidence": 0.2,
                         "needs_clarification": True, "timing_vague": True, "question_type": None}
        else:
            transcript.append({"speaker": "customer", "text": text})
            extracted = extractor.extract(
                text, is_reschedule_call=state.get("call_outcome") == "reschedule"
            )
        if extracted.get("intent") == "urgent":
            transcript.append({"speaker": "agent", "text":
                "For your safety, please switch off the appliance and its power supply if it is "
                "safe to do so, and do not use it. I am passing this to a human urgently."})
        elif extracted.get("intent") == "opt_out":
            transcript.append({"speaker": "agent", "text":
                "Understood. We will not call you again. I will pass this to our team to close your case."})
        elif extracted.get("intent") == "cancel":
            transcript.append({"speaker": "agent", "text":
                "Understood, thank you for telling me. I will cancel tomorrow's visit."})
        return {"transcript": transcript, "utterance_index": idx, "extracted": extracted}

    def route_after_detail(state: AgentState) -> str:
        ext = state.get("extracted") or {}
        intent = ext.get("intent")
        if intent == "question":
            return "rag_agent"
        if intent in ("urgent", "opt_out"):
            return "human_handoff"
        if ext.get("needs_clarification") or ext.get("timing_vague"):
            return "clarify_agent"
        if intent == "cancel":
            return "decision_agent"
        return "slot_check_agent"

    def clarify_agent(state: AgentState) -> dict:
        transcript = [*state.get("transcript", []), {"speaker": "agent", "text":
            "Just to fix a concrete time: would 14:00-16:00 or 16:00-18:00 tomorrow work?"}]
        text, idx = _next_utterance(state)
        merged = dict(state.get("extracted") or {})
        if text is not None:
            transcript.append({"speaker": "customer", "text": text})
            fresh = extractor.extract(
                text, is_reschedule_call=state.get("call_outcome") == "reschedule"
            )
            for field in ("problem", "landmark", "preferred_time_slot"):
                if fresh.get(field):
                    merged[field] = fresh[field]
            if fresh.get("intent") in ("urgent", "opt_out", "cancel", "question"):
                merged["intent"] = fresh["intent"]
                merged["question_type"] = fresh.get("question_type")
            merged["language"] = fresh.get("language", merged.get("language", "en"))
            merged["confidence"] = max(merged.get("confidence", 0), fresh.get("confidence", 0))
            merged["timing_vague"] = bool(fresh.get("timing_vague")) and not merged.get("preferred_time_slot")
        merged["needs_clarification"] = bool(
            merged.get("timing_vague")
            or (state.get("call_outcome") == "reschedule" and not merged.get("preferred_time_slot"))
            or merged.get("intent") == "unclear"
        )
        if not merged["needs_clarification"] and merged.get("intent") == "unclear":
            merged["intent"] = "confirm"
        return {"transcript": transcript, "utterance_index": idx,
                "extracted": merged, "clarification_used": True}

    def route_after_clarify(state: AgentState) -> str:
        ext = state.get("extracted") or {}
        if ext.get("intent") == "question":
            return "rag_agent"
        if ext.get("intent") in ("urgent", "opt_out"):
            return "human_handoff"
        if ext.get("intent") == "cancel":
            return "decision_agent"
        if ext.get("needs_clarification"):
            return "human_handoff"
        return "slot_check_agent"

    # ------------------------------------------------------------------
    # Slot availability + alternative offer (test case 5)
    # ------------------------------------------------------------------
    def slot_check_agent(state: AgentState) -> dict:
        ext = dict(state.get("extracted") or {})
        requested = ext.get("preferred_time_slot") or state.get("original_slot")
        ext["preferred_time_slot"] = requested
        occupant = store.get_slot_occupant(
            state["technician_id"], state["visit_date"], requested
        )
        full = bool(occupant and occupant["visit_id"] != state["visit_id"])
        return {"extracted": ext, "slot_full": full}

    def route_after_slot_check(state: AgentState) -> str:
        return "offer_alternative" if state.get("slot_full") else "decision_agent"

    def offer_alternative(state: AgentState) -> dict:
        ext = state.get("extracted") or {}
        requested = ext.get("preferred_time_slot")
        alt = store.find_alternative(
            state["technician_id"], state["visit_id"], state["visit_date"],
            requested, current_slot=state.get("original_slot"),
        )
        transcript = list(state.get("transcript", []))
        if alt is None:
            transcript.append({"speaker": "agent", "text":
                "That slot is full and no alternative slot is free tomorrow. "
                "I will pass this to a human."})
            return {"transcript": transcript, "human_reason": "Requested slot is full and no alternative is free."}
        transcript.append({"speaker": "agent", "text":
            f"That slot is already full. The next available slot is {alt['time_slot']} "
            f"with {alt['technician_name']}. Does that work for you?"})
        text, idx = _next_utterance(state)
        if text is None:
            return {"transcript": transcript, "utterance_index": idx,
                    "human_reason": "Requested slot is full; customer did not respond to the alternative offered."}
        transcript.append({"speaker": "customer", "text": text})
        if is_acceptance(text):
            return {"transcript": transcript, "utterance_index": idx, "alternative": alt}
        return {"transcript": transcript, "utterance_index": idx,
                "human_reason": "Requested slot is full and the customer declined the alternative offered."}

    def route_after_offer(state: AgentState) -> str:
        return "decision_agent" if state.get("alternative") else "human_handoff"

    # ------------------------------------------------------------------
    # RAG — answer from FAQ/price list or escalate (test case 7)
    # ------------------------------------------------------------------
    def rag_agent(state: AgentState) -> dict:
        query = ""
        for line in reversed(state.get("transcript", [])):
            if line["speaker"] == "customer":
                query = line["text"]
                break
        result = rag.answer(query)
        transcript = [*state.get("transcript", []),
                      {"speaker": "agent", "text": result["answer"]}]
        out = {
            "transcript": transcript,
            "rag_answer": result["answer"],
            "rag_escalate": result["escalate"],
            "rag_source": result["source"],
        }
        if result["escalate"]:
            out["human_reason"] = "Customer question could not be answered from the FAQ/price list."
        return out

    def route_after_rag(state: AgentState) -> str:
        return "human_handoff" if state.get("rag_escalate") else "decision_agent"

    # ------------------------------------------------------------------
    # 3) DECISION AGENT — schedule, free/fill slots, one-line reasons
    # ------------------------------------------------------------------
    def decision_agent(state: AgentState) -> dict:
        ext = state.get("extracted") or {}
        alt = state.get("alternative") or {}
        row = visit_row(state)

        # Defensive: safety/opt-out should have routed to human already.
        if ext.get("intent") in ("urgent", "opt_out"):
            return human_handoff(state)

        if state.get("call_outcome") == "cancel" or ext.get("intent") == "cancel":
            old_tech, old_slot = row.get("technician_id"), row.get("time_slot")
            store.update_visit(state["visit_id"], status="cancelled")
            filled = store.promote_waiting_for_slot(old_tech, state["visit_date"], old_slot)
            tech_name = row.get("technician_name", "")
            if filled:
                reason = (f"Visit cancelled, so the {old_slot} slot with {tech_name} was freed "
                          f"and filled from the waiting list by {filled['customer_name']}.")
                outcome = "cancelled_waitlist_filled"
            else:
                reason = (f"Visit cancelled, so the {old_slot} slot with {tech_name} was freed; "
                          "no waiting-list customer had requested that slot.")
                outcome = "cancelled"
            decision = {"outcome": outcome, "reason": reason,
                        "freed_slot": old_slot, "filled_by": filled}
            save_decision(state, decision)
            return {"decision": decision}

        technician_id = alt.get("technician_id", state["technician_id"])
        time_slot = alt.get("time_slot") or ext.get("preferred_time_slot") or state["original_slot"]
        problem = ext.get("problem") or state.get("original_problem")
        landmark = ext.get("landmark") or state.get("original_landmark")

        occupant = store.get_slot_occupant(technician_id, state["visit_date"], time_slot)
        if occupant and occupant["visit_id"] != state["visit_id"]:
            decision = {
                "outcome": "human_handoff",
                "reason": "Requested slot was filled just before booking; a human should rebook this customer.",
            }
            store.update_visit(state["visit_id"], status="pending_human_review")
            save_decision(state, decision)
            return {"decision": decision}

        moved = (
            technician_id != state["technician_id"]
            or time_slot != state["original_slot"]
            or state.get("call_outcome") == "reschedule"
        )
        status = "rescheduled" if moved else "confirmed"
        store.update_visit(state["visit_id"], technician_id=technician_id,
                           time_slot=time_slot, problem=problem,
                           landmark=landmark, status=status)
        tech_name = alt.get("technician_name", state.get("technician_name", ""))
        verb = "Rescheduled" if moved else "Confirmed"
        reason = (f"{verb} visit for {state.get('customer_name')} with {tech_name} at "
                  f"{time_slot} tomorrow; problem: {problem or 'as booked'}"
                  f"{'; landmark: ' + landmark if landmark else ''}.")
        if state.get("rag_answer") and not state.get("rag_escalate"):
            reason += f" Customer's FAQ question was answered from {state.get('rag_source') or 'the FAQ'}."
        decision = {"outcome": status, "reason": reason, "time_slot": time_slot,
                    "technician_id": technician_id, "technician_name": tech_name}
        save_decision(state, decision)
        return {"decision": decision}

    # ------------------------------------------------------------------
    # HUMAN HANDOFF — urgent / unclear / unknown / opt-out / invalid
    # ------------------------------------------------------------------
    def human_handoff(state: AgentState) -> dict:
        ext = state.get("extracted") or {}
        intent = ext.get("intent")
        reason = state.get("human_reason")
        action = "human_follow_up"
        if intent == "urgent":
            reason = reason or "Burning smell reported; urgent safety case handed to a human immediately."
            action = "urgent_human_follow_up"
            store.update_visit(state["visit_id"], status="urgent_human_review")
        elif intent == "opt_out":
            reason = reason or "Customer said 'do not call me again'; opt-out recorded so no further calls are made."
            action = "respect_opt_out_no_further_calls"
            store.set_do_not_call(state["customer_id"])
            store.update_visit(state["visit_id"], status="opted_out")
        elif state.get("call_outcome") == "invalid":
            reason = reason or "Customer pressed an invalid key even after a re-prompt; the response is unclear and needs a human."
            store.update_visit(state["visit_id"], status="pending_human_review")
        elif ext.get("needs_clarification") or ext.get("timing_vague"):
            reason = reason or "Preferred time is still vague after one clarification; a human should agree a concrete slot."
            store.update_visit(state["visit_id"], status="pending_human_review")
        else:
            # Generic handoffs (RAG escalation, declined alternative, ...)
            reason = reason or "Case needs human judgement; handed off with the full transcript and extracted details."
            store.update_visit(state["visit_id"], status="pending_human_review")

        decision = {"outcome": "human_handoff", "reason": reason, "action": action,
                    "intent": intent, "priority": "urgent" if intent == "urgent" else "normal"}
        save_decision(state, decision)
        transcript = list(state.get("transcript", []))
        if intent != "opt_out":
            transcript.append({"speaker": "agent", "text":
                "I am passing this to a human from our team, who will follow up with you."})
        return {"decision": decision, "transcript": transcript,
                "priority": "urgent" if intent == "urgent" else "normal"}

    # ------------------------------------------------------------------
    # Wire the graph
    # ------------------------------------------------------------------
    graph = StateGraph(AgentState)
    graph.add_node("calling_agent", calling_agent)
    graph.add_node("record_no_answer", record_no_answer)
    graph.add_node("detail_agent", detail_agent)
    graph.add_node("clarify_agent", clarify_agent)
    graph.add_node("slot_check_agent", slot_check_agent)
    graph.add_node("offer_alternative", offer_alternative)
    graph.add_node("rag_agent", rag_agent)
    graph.add_node("decision_agent", decision_agent)
    graph.add_node("human_handoff", human_handoff)

    graph.add_edge(START, "calling_agent")
    graph.add_conditional_edges("calling_agent", route_after_calling, {
        "record_no_answer": "record_no_answer",
        "human_handoff": "human_handoff",
        "decision_agent": "decision_agent",
        "detail_agent": "detail_agent",
    })
    graph.add_edge("record_no_answer", END)
    graph.add_conditional_edges("detail_agent", route_after_detail, {
        "rag_agent": "rag_agent",
        "human_handoff": "human_handoff",
        "clarify_agent": "clarify_agent",
        "decision_agent": "decision_agent",
        "slot_check_agent": "slot_check_agent",
    })
    graph.add_conditional_edges("clarify_agent", route_after_clarify, {
        "rag_agent": "rag_agent",
        "human_handoff": "human_handoff",
        "decision_agent": "decision_agent",
        "slot_check_agent": "slot_check_agent",
    })
    graph.add_conditional_edges("slot_check_agent", route_after_slot_check, {
        "decision_agent": "decision_agent",
        "offer_alternative": "offer_alternative",
    })
    graph.add_conditional_edges("offer_alternative", route_after_offer, {
        "decision_agent": "decision_agent",
        "human_handoff": "human_handoff",
    })
    graph.add_conditional_edges("rag_agent", route_after_rag, {
        "human_handoff": "human_handoff",
        "decision_agent": "decision_agent",
    })
    graph.add_edge("decision_agent", END)
    graph.add_edge("human_handoff", END)
    return graph.compile()


def initial_state_for(store, visit_id: int, persona: dict) -> dict:
    visit = store.get_visit(visit_id)
    if not visit:
        raise ValueError(f"No visit with id {visit_id} (did you seed the store?)")
    return {
        "visit_id": visit["visit_id"],
        "visit_date": visit["visit_date"],
        "customer_id": visit["customer_id"],
        "customer_name": visit["customer_name"],
        "technician_id": visit["technician_id"],
        "technician_name": visit["technician_name"],
        "original_slot": visit["time_slot"],
        "original_problem": visit.get("problem"),
        "original_landmark": visit.get("landmark"),
        "answered": persona.get("answered", True),
        "dtmf_key": persona.get("dtmf_key"),
        "second_key": persona.get("second_key"),
        "utterances": list(persona.get("utterances", [])),
        "utterance_index": 0,
        "transcript": [],
        "call_outcome": "",
        "extracted": None,
        "alternative": None,
        "slot_full": False,
        "clarification_used": False,
        "rag_answer": None,
        "rag_escalate": False,
        "rag_source": None,
        "human_reason": None,
        "priority": None,
        "decision": None,
    }


def run_visit(compiled_graph, store, visit_id: int, persona: dict) -> dict:
    """Run one customer through the graph and persist transcript/extraction docs."""
    state = initial_state_for(store, visit_id, persona)
    final = compiled_graph.invoke(state)
    store.save_transcript({
        "visit_id": final.get("visit_id"),
        "customer_id": final.get("customer_id"),
        "customer_name": final.get("customer_name"),
        "visit_date": final.get("visit_date"),
        "transcript": final.get("transcript", []),
        "call_outcome": final.get("call_outcome"),
        "decision": final.get("decision"),
    })
    if final.get("extracted"):
        store.save_extracted({
            "visit_id": final.get("visit_id"),
            "customer_id": final.get("customer_id"),
            "visit_date": final.get("visit_date"),
            "extracted": final.get("extracted"),
        })
    return final
