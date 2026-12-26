# Shramii — Voice AI Agent (AI/ML Intern Assignment)

A small AI agent system that "calls" customers booked for tomorrow's home
appliance repairs, confirms/cancels/reschedules each visit by DTMF-style
choices, collects the problem, landmark and preferred slot from free-text
Hindi/English replies, answers FAQ/price questions from a small RAG corpus,
and builds the next day's technician schedule — filling freed slots from
the waiting list and handing anything unclear, urgent or unknown to a
human with a one-line reason.

**Text simulation, mock data only** (the assignment allows this:
*"a text simulation is enough"*). No real calls are made.

- **Agents:** LangGraph graph — Calling → Detail → Decision, with RAG,
  clarification/alternative sub-nodes and a dedicated human-handoff node.
- **LLM layer:** LangChain structured output (Groq/Gemini when a key is
  set) with a deterministic rule-based fallback, so the demo runs with
  **no API key at all**.
- **Databases:** PostgreSQL (bookings, schedule) + MongoDB (transcripts,
  extracted JSON, decision logs), with an SQLite/JSON fallback when
  Docker is unavailable.
- **Results:** all 8 assignment test cases pass — see
  [`RESULTS.md`](RESULTS.md) and run `python -m pytest -q` (**19 tests**).

## Quick start

### Option A — Docker databases (the submitted setup)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
docker compose up -d                 # PostgreSQL :5432 + MongoDB :27017
cp .env.example .env                 # DB_MODE=auto works out of the box
python -m src.cli run-all            # 8 assignment cases + 2 clean cases
python -m src.cli schedule           # tomorrow's schedule by technician
python -m src.cli handoffs           # MongoDB: cases sent to a human
```

### Option B — No Docker (identical demo, local fallback)

```bash
pip install -r requirements.txt
DB_MODE=fallback python -m src.cli run-all
python -m pytest -q
```

`DB_MODE=auto` (default) tries PostgreSQL+MongoDB first and falls back to
SQLite+JSON with a warning if Docker isn't running — the demo never dies
on infrastructure. **Warning:** every `run-*`/`seed` command re-seeds the
demo databases (tomorrow's 10 visits, 3 technicians, 4 waiting-list
customers) so runs are reproducible; don't point this at a real database.

Other commands: `run-case <1-10>` (one scripted persona, fresh seed),
`interactive` (type your own DTMF keys/replies), `seed`.

## Optional: real LLM extraction (Gemini / Groq)

Without a key, the Detail Agent uses the deterministic Hindi/English
parser in `src/agents/detail.py` (same JSON schema). To use an LLM:

```bash
pip install -r requirements-llm.txt
# in .env, set ONE of:
# GROQ_API_KEY=...            (uses langchain-groq, model GROQ_MODEL)
# GEMINI_API_KEY=...          (uses langchain-google-genai, model GEMINI_MODEL)
```

Extraction goes through LangChain's `with_structured_output(ExtractedDetails)`;
any LLM error falls back to the rule parser, and obvious urgent/opt-out
phrases override the model as a safety rail.

## LangSmith tracing — TODO (needs your free account)

The graph is LangSmith-ready but **no key was available during the build,
so trace links do not exist yet**. To capture the two required traces:
create a free LangSmith account, set `LANGCHAIN_TRACING_V2=true` and
`LANGCHAIN_API_KEY=...` in `.env`, then run case 9 (success) and case 7 or
6 (failed/escalated), open the traces in LangSmith, share them, and paste
the URLs into `RESULTS.md` → "LangSmith traces".

## How it works

```mermaid
flowchart TD
    A["Calling Agent<br/>1 confirm · 2 cancel · 3 reschedule<br/>saves every response"] --> B["Detail Agent<br/>problem · landmark · slot<br/>Hindi/English → JSON"]
    B -->|question| R["RAG Agent<br/>FAQ + price list"]
    B -->|vague time| C["Clarify once"]
    B -->|full slot| O["Offer next available"]
    B --> D["Decision Agent<br/>schedule + waitlist fill<br/>one-line reason each"]
    R --> D
    C --> D
    O --> D
    B -->|urgent / opt-out / unclear| H["Human handoff<br/>reason + transcript"]
    A -->|no answer / wrong key| H
    D --> S[("Final schedule<br/>by technician")]
    H --> L[("MongoDB audit logs")]
    D --> L
```

- **Calling Agent** (`calling_agent` node): plays the 1/2/3 prompt,
  replies per key, saves **every** response — including no-answer and
  wrong keys — to `call_responses`. A wrong key gets one re-prompt, then
  a human.
- **Detail Agent** (`detail_agent`): only after confirm/reschedule. Asks
  for problem, landmark, preferred slot; converts Hindi/English free text
  to the JSON schema in `src/state.py`. Safety overrides run first:
  burning smell → urgent, "will not be home" → cancel,
  "do not call me again" → opt-out.
- **RAG Agent** (`rag_agent`): LangChain retriever over a tiny TF-IDF
  vector store built from `docs/faq.md` + `docs/price_list.md`. Answers
  only from retrieved text; below threshold — or when the retrieved chunk
  says the exact repair cost is not known — it escalates to a human
  instead of inventing a price.
- **Decision Agent** (`decision_agent`): confirms/reschedules/cancels,
  frees cancelled slots and fills them from the waiting list, and records
  a **one-line reason** for every choice in MongoDB.
- **Human handoff** (`human_handoff` node): urgent / unclear / unknown /
  opt-out / invalid-key cases, always with the full transcript.

See [`docs/flow_diagram.md`](docs/flow_diagram.md) for the full graph.

## Databases — what goes where, and why

| PostgreSQL (relational truth) | MongoDB (documents/audit) |
|---|---|
| `customers`, `technicians`, `visits`, `waiting_list`, `call_responses`, `schedule_by_technician` view | `call_transcripts`, `extracted_details`, `agent_decision_logs` |

**Why PostgreSQL for bookings:** visits ↔ technicians ↔ slots are
relational and must stay consistent. The same technician slot **cannot be
booked twice** — enforced by a partial unique index
`(technician_id, visit_date, time_slot)` plus an occupant check on every
booking (holds in the SQLite fallback too).

**Why MongoDB for transcripts/logs:** transcripts and extracted JSON are
semi-structured, append-only and vary per run — documents fit naturally
and keep the relational store lean. Mongo is an audit trail, never the
source of truth for bookings.

Demo queries (schedule-by-technician SQL, human-handoff Mongo query):
[`docs/demo_queries.md`](docs/demo_queries.md).

## Test cases & samples

- The 8 assignment cases are scripted in `data/personas.json` and asserted
  end-to-end in `tests/test_cases.py` (plus RAG units, extractor units and
  the double-booking test). Expected vs. actual behaviour:
  [`RESULTS.md`](RESULTS.md).
- `data/finetune_samples.jsonl`: 10 instruction/input/output samples
  (5 Hindi/Hinglish, 5 English) mapping replies onto the Detail Agent's
  JSON schema. No model training is performed, per the assignment.

## Repository map

```
src/graph.py            LangGraph wiring (nodes, conditional edges, handoff)
src/state.py            shared state + ExtractedDetails schema + time slots
src/agents/detail.py    Hindi/English extraction (LLM structured + rule fallback)
src/agents/rag.py       TF-IDF embeddings + LangChain InMemoryVectorStore retriever
src/db/store.py         PostgreSQL/MongoDB store + SQLite/JSON fallback, seed data
src/cli.py              simulation commands (run-case / run-all / interactive)
data/                   seed visits, test-case personas, JSONL samples
docs/                   FAQ + price list (RAG corpus), flow diagram,
                        integration design, demo queries
tests/test_cases.py     19 tests: extractor, RAG, DB guarantees, cases 1-8
```

## Integration design

How this plugs into an existing booking platform (APIs, webhooks,
database mapping, failure handling, telephony swap-in):
[`docs/integration_design.md`](docs/integration_design.md).

## Review cheat-sheet (20-minute walkthrough)

1. **State** (`src/state.py`): one dict carries the visit, DTMF persona,
   transcript, extraction and decision through every node.
2. **Conditional edges** in `src/graph.py` encode the routing rules —
   e.g. vague time goes to `clarify_agent` exactly once, then human.
3. **Safety first**: urgent/opt-out/cancel intents are detected in the
   Detail Agent before any scheduling happens.
4. **No hallucinated prices**: RAG returns `escalate=True` when the
   retrieved chunk says the exact cost is unknown (case 7).
5. **Slots can't double-book**: occupant check + partial unique index;
   cancelled slots are filled from the waiting list inside a booking call.
6. **Fallbacks everywhere**: no Docker → SQLite/JSON; no LLM key → rule
   parser; no LangSmith key → runs untraced (traces are the one remaining
   manual step, see above).

## Limitations (honest scope)

Text simulation only (no Twilio/Exotel calls); TF-IDF retrieval is tuned
for this tiny hand-written corpus, not web-scale semantics; prices in
`docs/price_list.md` are mock illustrations; visit dates are generated as
tomorrow at seed time so the demo always works.
