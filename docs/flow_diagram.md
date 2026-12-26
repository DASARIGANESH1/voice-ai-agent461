# Flow Diagram — Agent Graph

The LangGraph in `src/graph.py`. Every customer run walks this graph;
conditional edges choose the route from the shared state.

```mermaid
flowchart TD
    START([Visit + simulated DTMF persona]) --> CALL["Calling Agent<br/>Press 1 confirm · 2 cancel · 3 reschedule<br/>saves every response to PostgreSQL"]
    CALL -->|no answer| NOA["Record no_answer<br/>retry queued, slot held"]
    CALL -->|wrong key, e.g. 7| REP["Re-prompt once"]
    REP -->|still invalid| HUMAN
    CALL -->|2 cancel| DEC
    CALL -->|1 confirm / 3 reschedule| DET["Detail Agent<br/>Hindi/English text → JSON<br/>problem · landmark · slot · intent"]
    DET -->|asks a question| RAG["RAG Agent<br/>FAQ + price list (LangChain retriever)"]
    RAG -->|answer found| DEC
    RAG -->|not in FAQ / exact cost unknown| HUMAN
    DET -->|burning smell (urgent)| HUMAN
    DET -->|do not call again (opt-out)| HUMAN
    DET -->|vague time| CLAR["Clarify once<br/>offer concrete slots"]
    CLAR -->|still vague| HUMAN
    CLAR -->|concrete slot| SLOT
    DET -->|says will not be home = cancel| DEC
    DET -->|clean details| SLOT{"Requested slot<br/>for this technician free?"}
    SLOT -->|yes| DEC["Decision Agent<br/>confirm / reschedule / cancel<br/>free slot → fill from waiting list<br/>one-line reason per choice"]
    SLOT -->|full| OFFER["Offer next available slot<br/>(same technician, then any)"]
    OFFER -->|customer accepts| DEC
    OFFER -->|declines / no reply| HUMAN["Human handoff<br/>reason + transcript + extracted JSON<br/>logged to MongoDB"]
    DEC --> LOG[("MongoDB: transcripts,<br/>extracted JSON, decision logs")]
    HUMAN --> LOG
    NOA --> LOG
    LOG --> END([Tomorrow's schedule by technician])
```

## Sequence for one visit (success path)

```mermaid
sequenceDiagram
    participant C as Customer (simulated)
    participant G as LangGraph
    participant PG as PostgreSQL
    participant M as MongoDB
    G->>C: Press 1 to confirm, 2 to cancel, 3 to reschedule
    C->>G: 1
    G->>PG: save call_response (confirm)
    G->>C: Problem? Nearby landmark? Preferred slot?
    C->>G: (Hindi/English free text)
    G->>G: Detail Agent → structured JSON (LangChain or rule fallback)
    G->>PG: slot free? (unique index guards double-booking)
    G->>PG: update visit status/slot/problem/landmark
    G->>M: save transcript + extracted JSON + decision (one-line reason)
```
