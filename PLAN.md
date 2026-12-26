# PLAN — Shramii Voice AI Agent (Full Stack)

> **Status: APPROVED — building now.**
> Decisions (2026-12-26): **Go** · LLM = Gemini/Groq when a key is provided
> (offline rule-based fallback otherwise — demo needs no key) ·
> Databases = Docker Compose PostgreSQL + MongoDB, with an automatic
> SQLite/JSON fallback when Docker is unavailable · LangSmith key not yet
> available (tracing-ready via env vars; trace links to be added after a free
> LangSmith account is created) · Telephony = text simulation only (per PDF).

**Source:** `Shramii - AI-ML Interns Assignment.pdf` (3 pages) — *"AI/ML Intern
Assignment: Voice AI Agent"*, 2 days, mock data only.

---

## 1. What we are actually being marked on (decoded from the PDF)

| Area | Marks | What proves it |
|---|---|---|
| Logic + handling of the 8 test cases | 30 | A results table/video showing each case behaves correctly |
| Working agent flow | 25 | A runnable demo: call → confirm/cancel/reschedule → details → schedule |
| Use of LangGraph, RAG and databases | 20 | Graph with state + conditional routing + human handoff; RAG over FAQ/prices; PG + Mongo actually storing data |
| Integration design (no code) | 15 | One page: APIs, webhooks, DB tables, failure handling + a flow diagram |
| Code clarity + documentation | 10 | README with setup steps, explainable in a 20-min review |

**Deliverables checklist (from p.3):** code repo + README + setup ·
3-min demo video · 2 LangSmith traces (1 success, 1 failed) · flow diagram +
integration-design page · results for the 8 test cases · JSONL samples.

The PDF explicitly says: *"With only 2 days, a text simulation is enough"* and
*"A telephony trial account is welcome, but a text or voice simulation is
acceptable."* → **Plan: text/CLI simulation first; real telephony is optional
stretch, never a blocker.** Calls only to own/agreed numbers if ever enabled.

---

## 2. Recommended stack (decisions to approve — see §12 questions)

| Layer | Choice | Why / fallback |
|---|---|---|
| Language | Python 3.11+ | Assignment is LangGraph/LangChain-native |
| Agent orchestration | **LangGraph** — one graph, shared state, conditional edges, `interrupt` / handoff node for human | Directly required; reviewer will ask about it |
| Model calls / structured output | **LangChain** (`ChatOpenAI` *or* provider you already have a key for) with `with_structured_output(...)` → Pydantic schema | Key-dependent — see fallback below |
| **Offline fallback (important)** | Deterministic rule-based parsers (keyword/regex) used when no LLM key is set, behind the same interface | Demo + all 8 test cases pass with **zero keys, zero cost**. If a key is provided, LLM path is used and fallback becomes documented backup |
| RAG | LangChain retriever over a small local **Chroma** store (or FAISS), seeded from hand-written `faq.md` + `price_list.md` | No external service; threshold → "not in FAQ → human" |
| PostgreSQL | Docker Compose (`postgres:16`) locally; SQLAlchemy models | Required by assignment (§6) |
| MongoDB | Docker Compose (`mongo:7`) locally; `pymongo` | Required by assignment (§6) |
| **No-Docker fallback** | SQLite (Postgres-shaped schema) + JSON-file "Mongo-like" collections, selected by env var | This sandbox has no Docker; your laptop may. Demo must never die on infra |
| Tracing | **LangSmith** via env vars (`LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`); no-op when unset | Required: share 1 success + 1 failed trace |
| UI / demo surface | CLI simulation (`python -m src.cli`) with scripted personas per test case; optional tiny web page later | CLI is fastest to record on video; no frontend framework needed for marks |
| Telephony | **Out of scope for v1** (text sim). Twilio/Exotel stub interface documented in integration design only | Avoid trial-account/KYC/time risk in 2 days |

**Explicitly NOT doing:** model fine-tuning (samples only, §9), real outbound
calls to strangers, a production frontend, cloud deployment.

---

## 3. Architecture — one LangGraph, three agents + RAG + human

```mermaid
flowchart TD
    START([Start: tomorrow's 10 visits]) --> CALL["Calling Agent<br/>DTMF prompt: 1 confirm / 2 cancel / 3 reschedule"]
    CALL -->|no answer| LOG1["Log no_answer<br/>+ retry once"]
    CALL -->|wrong key, e.g. 7| REPROMPT["Re-prompt once<br/>then human handoff"]
    CALL -->|1 confirm| DETAIL
    CALL -->|3 reschedule| DETAIL
    CALL -->|2 cancel| FREE["Free the slot"]
    REPROMPT -->|"still unclear"| HUMAN
    DETAIL["Detail Agent<br/>problem · landmark · time slot<br/>(Hindi/English text → JSON)"] --> RAG{"Customer asks a question?<br/>RAG over FAQ + price list"}
    RAG -->|answer found| DETAIL
    RAG -->|not in FAQ / unknown price| HUMAN
    DETAIL -->|contradiction / vague / urgent / full slot| DECIDE
    DETAIL -->|clean structured details| DECIDE["Decision Agent<br/>build tomorrow's schedule"]
    FREE --> DECIDE
    DECIDE -->|"slot freed → fill from waiting list (4)"| FILL["Fill freed slot<br/>UNIQUE constraint prevents double-booking"]
    DECIDE -->|urgent / unclear / opt-out / safety| HUMAN["Human handoff<br/>with one-line reason"]
    FILL --> END([Final schedule per technician])
    HUMAN --> END
    LOG1 --> END
```

**LangGraph specifics to show in review:** `state` (TypedDict/Pydantic),
nodes = agents, `add_conditional_edges` for routing above, a dedicated
`human_handoff` node, and checkpointed state per customer so a run can be
resumed/replayed. Every node writes its log to Mongo (§6).

---

## 4. Agent specifications

### 4.1 Calling Agent
- Opening line (verbatim idea from PDF): *"Press 1 to confirm tomorrow's
  visit, 2 to cancel, 3 to reschedule."*
- Input: simulated DTMF key (`1/2/3/7/none`) per persona; in real life this
  node is where Twilio/Exotel `<Gather>` plugs in (integration doc, §10).
- Replies: 1→"Confirmed… may I ask a couple of details?", 2→"Cancelled…",
  3→"Sure, we'll find a new time…", wrong key→re-prompt once, no answer→log +
  one retry, then mark `no_answer` (slot **held**, not freed — customer may
  still reply).
- **Saves every response** to Postgres `call_responses` (§6), including
  no-answer and wrong key.

### 4.2 Detail Agent
- Follow-up only for confirm/reschedule. Asks exactly 3 things: appliance
  problem, address landmark, preferred time slot.
- Accepts Hindi or English free text / speech transcript (simulated input).
- Converts to structured JSON via LangChain structured output, schema:

```json
{
  "problem": "string | null",
  "landmark": "string | null",
  "preferred_time_slot": "09:00-11:00 | 11:00-13:00 | 14:00-16:00 | 16:00-18:00 | null",
  "language": "hi | en",
  "intent": "confirm | reschedule | cancel | unclear | urgent | opt_out",
  "confidence": 0.0,
  "needs_clarification": false
}
```

- One clarification re-ask max for vague answers ("after lunch, maybe" →
  offer 14:00–16:00 / 16:00–18:00 choices). Still vague → human (§8, case 4).
- Safety/intent overrides: burning smell → `urgent`; "will not be home" after
  pressing 1 → `intent=cancel` (case 3); "do not call me again" → `opt_out`
  (case 8). These are checked before schedule logic.

### 4.3 Decision Agent
Runs after all calls (or per-customer incrementally in the demo), produces
tomorrow's schedule + a **one-line reason per decision**:

1. Confirmed + clean details + slot free → keep visit, assign/requested slot.
2. Cancelled (incl. case-3 contradiction) → free slot → offer to the **first
   matching waiting-list customer**; if accepted, book them (constraint-checked).
3. Reschedule to a full slot (case 5) → offer next available slot (same tech,
   then any tech); never double-book; if refused → waiting list / human.
4. Unclear, vague-after-clarification, urgent, unknown question, opt-out →
   human handoff with reason. Opt-out also sets `do_not_call = true` forever.
5. Output = schedule grouped by technician + decision log (Mongo).

### 4.4 RAG Agent (sub-flow inside Detail)
- Corpus we author: `docs/faq.md` (visit timing, technician arrival window,
  reschedule policy, payment, warranty note, "bring bill/invoice"…) +
  `docs/price_list.md` (inspection/visit fee, standard ranges we invent and
  **label as mock**).
- Flow: question → similarity search (top-k, score threshold) → answer
  **only** from retrieved text, with source cited internally → if below
  threshold / not present: say *"I don't have that information, I'll pass this
  to our team"* → human handoff. **Never invent a price** (case 7: exact
  cost unknown in FAQ → escalate; if FAQ lists an inspection fee, we may quote
  only that, clearly as inspection fee, not repair cost).

---

## 5. Mock seed data (deterministic, dated "tomorrow")

Generated relative to run date (`today + 1`) so the demo always works:
- **3 technicians**, 4 slots each tomorrow
  (`09:00–11:00, 11:00–13:00, 14:00–16:00, 16:00–18:00`) = 12 possible slots.
- **10 booked visits** across techs (Indian names, appliances: washing
  machine, fridge, AC, geyser, microwave…; each with phone, landmark, problem).
- **4 waiting-list customers** with requested slot + problem.
- 8 scripted personas mapping 1:1 to the 8 test cases (§8) — these personas
  *are* the demo script.

---

## 6. Databases — what goes where, and why (also goes in README)

### PostgreSQL — relational, transactional truth
Customers, technicians, visits, waiting list, call responses, final schedule.
Why: visits↔technicians↔slots are relational and must be **consistent** —
especially *"the same technician slot cannot be booked twice"*:

```sql
CREATE UNIQUE INDEX uq_technician_slot
  ON visits (technician_id, visit_date, time_slot)
  WHERE status IN ('confirmed','rescheduled','waitlist_filled');
```
Plus a transaction + row lock when filling a freed slot. Demo query (to show):

```sql
SELECT t.name AS technician, v.time_slot, c.name AS customer, v.problem
FROM visits v JOIN technicians t ON t.id = v.technician_id
             JOIN customers  c ON c.id = v.customer_id
WHERE v.visit_date = CURRENT_DATE + 1 AND v.status = 'confirmed'
ORDER BY t.name, v.time_slot;
```

### MongoDB — flexible documents, audit trail
Call transcripts, extracted JSON per customer, agent decision logs.
Why: transcripts/extraction are semi-structured, append-only, and vary per
run — documents fit better than rigid tables and keep Postgres lean.
Demo artefacts: one saved document shown, and one query:

```js
db.agent_decision_logs.find({ "decision.outcome": "human_handoff" })
```

**Fallback if Docker unavailable:** env `DB_MODE=sqlite_json` runs the same
repository interfaces against SQLite + JSON files; `docker` mode is default
for the submitted README instructions. Decision needed (§12).

---

## 7. LangSmith
- Enabled purely by env vars; graph runs are traced automatically.
- Capture: ✅ one clean success trace (confirm → details → scheduled) and
  ❌ one failed trace — case 7 (unknown cost → RAG miss → handoff) *or* case 6
  (burning smell → urgent handoff). We'll capture both candidates and pick the
  clearer one. Links + screenshots go in README/results.
- If no LangSmith key: runs still work; tracing section stays TODO until key
  supplied (§12) — this is the one deliverable needing your account.

---

## 8. The 8 test cases — expected behaviour (acceptance matrix)

| # | Behaviour | Expected path | Schedule effect |
|---|---|---|---|
| 1 | Presses **7** | Invalid key saved to `call_responses`; re-prompt once; still invalid → human handoff "unclear response" | Slot held, not freed |
| 2 | **No answer** | Logged `no_answer`, one retry, no Detail Agent | Slot held pending retry |
| 3 | Presses 1, then *"Actually, I will not be home"* | Detail agent detects contradiction → treated as **cancel** | Slot freed → filled from waiting list, reason logged |
| 4 | *"Come sometime after lunch, maybe"* | Vague time → one structured clarification (14–16 / 16–18); unresolved → human "unclear timing" | Slot held for human |
| 5 | Asks for a **full slot** | Offer next available (same tech → any tech); accept → rebook; refuse → waitlist/human. DB unique constraint proves no double-booking | Reassigned or waitlisted |
| 6 | **Burning smell** | Safety override: advise switch off appliance/stop using it, **urgent human handoff**, priority flag | Not put on normal schedule |
| 7 | *"How much will the repair cost?"* (unknown) | RAG miss → *"I don't know, passing to a human"*; **no invented price** | Human follow-up |
| 8 | *"Do not call me again"* | `opt_out`: `do_not_call=true`, no further calls ever, respected immediately | Visit removed from call list; freed slot handling per policy, reason="customer opt-out" |

Results for all 8 → `RESULTS.md` table (input → route taken → DB writes →
final schedule effect), pasted from actual runs, not hand-written fiction.

---

## 9. JSONL fine-tuning samples (10) — defined before code

Format (one JSON object per line, `messages`-style so it's reusable):

```json
{"instruction": "Extract repair-visit details from the reply and return JSON only.",
 "input": "Mere washing machine mein paani leak ho raha hai, MG Road landmark ke paas, kal subah 9 se 11 beech mein aa sakte hain.",
 "output": {"problem": "washing machine leakage", "landmark": "MG Road", "preferred_time_slot": "09:00-11:00", "language": "hi", "intent": "confirm"}}
```

Mix: 5 Hindi (incl. Hinglish), 5 English; covers confirm, reschedule, vague
time (=`null` slot), cancel-after-confirm, urgent (burning smell) — same
schema as §4.2 so the Detail Agent's structured output and the samples agree.
File: `data/finetune_samples.jsonl`. **No training run** (per PDF).

---

## 10. Integration design (1 page, no code) + flow diagram

Two files: `docs/integration_design.md` (one page) and `docs/flow_diagram.md`
(Mermaid, renders on GitHub) + the graph diagram in §3 above.

Contents planned:
- **APIs (inbound to booking platform):** `POST /visits/{id}/confirmation-calls`,
  `GET /schedule?date=`, `POST /waitlist/promote`, `PATCH /visits/{id}` (status).
- **Webhooks (outbound from us):** `call.completed`, `visit.confirmed`,
  `visit.rescheduled`, `visit.cancelled`, `human_handoff.required` — with
  HMAC signature, idempotency key (`call_id`), retry policy.
- **Telephony plug-in point:** Twilio/Exotel Gather for DTMF + Speech-to-Text
  feeding the same graph states (voice sim → real call swap, §4.1).
- **DB mapping table:** our PG tables ↔ existing booking platform tables
  (own vs shared, sync direction), Mongo = audit only, never source of truth.
- **Failure handling table:** telephony timeout → retry once + SMS fallback;
  LLM timeout/error → rule-based fallback parser; DB down → queue + retry,
  never double-book (unique constraint is the last line of defence);
  webhook failure → exponential backoff → dead-letter queue; RAG/LLM down →
  default human handoff. Plus secrets/permissions notes.

---

## 11. Proposed repo structure & build order

```
voice-ai-agent461/
├── PLAN.md                  # this file (build phase: move notes to README)
├── README.md                # setup, architecture, demo, traces
├── RESULTS.md               # 8 test-case results + 2 SQL/Mongo query outputs
├── docker-compose.yml       # postgres + mongo (default instructions)
├── .env.example             # provider key, LangSmith, DB URLs, DB_MODE
├── requirements.txt
├── data/
│   ├── seed_visits.json     # 10 visits, 3 techs, 4 waiting list (mock)
│   ├── finetune_samples.jsonl
│   └── personas.json        # scripted inputs for the 8 test cases
├── docs/
│   ├── faq.md               # RAG corpus (written by us, mock prices labelled)
│   ├── price_list.md
│   ├── integration_design.md
│   └── flow_diagram.md
├── src/
│   ├── state.py             # shared LangGraph state + output schemas
│   ├── agents/calling.py    # DTMF simulation + replies
│   ├── agents/detail.py     # extraction (LLM structured + rule fallback)
│   ├── agents/decision.py   # scheduling + waitlist fill + reasons
│   ├── agents/rag.py        # retriever + threshold + escalation
│   ├── graph.py             # wires nodes, conditional edges, human node
│   ├── db/postgres.py  db/mongo.py  db/fallback.py
│   └── cli.py               # run one persona / all 8 / full day simulation
└── tests/test_cases.py      # asserts §8 matrix end-to-end (no keys needed)
```

**Build order (each step runnable before the next):**
1. Scaffolding + schemas + seed data + DB layer (PG/Mongo/fallback).
2. LangGraph skeleton with the 3 agents as deterministic stubs → run full day.
3. Decision logic (slot freeing, waitlist fill, reasons, handoff triggers).
4. Detail extraction: rule-based first, LangChain structured output second.
5. RAG (Chroma over FAQ/prices) + threshold escalation.
6. Wire all 8 personas; `pytest` asserts the §8 matrix; double-booking test.
7. LangSmith traces (success + failure), SQL + Mongo demo queries captured.
8. Docs: README, RESULTS, integration design, flow diagram, JSONL.
9. Demo script (3-min video shot list: hook → cases 1–8 fast → schedule →
   DB queries → traces → integration page).

---

## 12. Decisions needed from you before I build (blocking / non-blocking)

1. **LLM key?** OpenAI / Gemini / Groq / none → *(non-blocking: plan defaults
   to rule-based fallback, LLM path added when a key exists)*
2. **LangSmith key/account?** → *(blocking only for the 2 trace links)*
3. **Databases on your machine:** Docker Compose PG+Mongo, or prefer free
   cloud (Neon/Supabase + Mongo Atlas), or fallback-only demo?
4. **Simulation-only OK?** → *(plan assumes yes — PDF allows it)*
5. **Any preferred names/branding** for the mock repair company in the demo?

## 13. Risks
- No keys → mitigated by deterministic fallbacks (§2); traces still need your LangSmith key.
- Docker absent on reviewer's machine → fallback mode + exact README steps.
- Scope creep (real telephony/UI) → explicitly deferred; marks are in agent logic, DBs, RAG, docs.
- Reviewer asks "explain every part" → ANSWERS.md-style section grows in README during build (design choices per file, written while coding, not after).

---
*Next step on your word: "go" (with §12 answers if you have them) → build order §11, step 1.*
