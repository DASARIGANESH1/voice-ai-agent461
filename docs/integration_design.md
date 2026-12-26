# Integration Design — Plugging the Voice AI Agent into an Existing Booking Platform

*One-page design (no code). The agent system in this repo is a text
simulation of the "Calling Agent"; everything below is the seam where a
real telephony provider and the existing booking platform attach. Mock
data only in this submission.*

## 1. Where it sits

```
Booking platform (source of truth for bookings)
   │  REST: confirm tomorrow's visits        ┌─ Calling Agent (DTMF/voice)
   ├────────────────────────────────────────▶│  Detail Agent (problem/landmark/slot → JSON)
   │  webhooks back (see §3)                 │  Decision Agent (schedule + waitlist fill)
   ▼                                         └─ RAG over FAQ/price list
Agent service ──▶ PostgreSQL (bookings mirror, schedule)   MongoDB (transcripts/decisions = audit)
```

The agent service is **stateless per call** (LangGraph state is rebuilt
from the visit row) and **never writes bookings directly** — it proposes
outcomes through the platform APIs below, then mirrors them locally.

## 2. APIs the platform must expose (agent → platform)

| Endpoint | Used for | Idempotency |
|---|---|---|
| `GET /visits?date=tomorrow&status=booked` | Pull tomorrow's visits + customer phone (consent-checked) | Read-only |
| `POST /visits/{id}/confirmation-calls` | Start a call; returns `call_id`, drives the DTMF/voice prompt | `Idempotency-Key: {visit_id}-{date}` |
| `PATCH /visits/{id}` | Apply outcome: `confirmed` / `rescheduled(slot,tech)` / `cancelled` | versioned (`If-Match`) |
| `POST /waitlist/promote` | Fill a freed slot from the waiting list | unique constraint (§5) |
| `POST /customers/{id}/opt-out` | Record "do not call me again" — honoured before every future call | — |
| `GET /schedule?date=` | Read back the final per-technician schedule to verify | Read-only |

## 3. Webhooks the agent sends (platform subscribes)

Signature: `HMAC-SHA256` over the raw body with a shared secret; deliveries
retried with exponential backoff (1m → 5m → 30m → 2h), then moved to a
dead-letter queue with an alert. Every event carries `call_id` as the
idempotency key, so redelivery is safe.

| Event | When | Payload essentials |
|---|---|---|
| `call.completed` | Every call ends (incl. no-answer, wrong key) | `call_id, visit_id, response, duration` |
| `visit.confirmed` / `visit.rescheduled` | Detail Agent produced clean JSON | extracted problem/landmark/slot |
| `visit.cancelled` | Customer cancelled (incl. "will not be home") | freed slot, for waitlist fill |
| `human_handoff.required` | Urgent / unclear / unknown question / opt-out | reason, priority, transcript link |

## 4. Telephony plug-in point (Twilio / Exotel)

Only the Calling Agent's edges change; the graph is untouched:
**DTMF** — provider `<Gather numDigits=1>` (or Exotel applet) speaks the
1/2/3 prompt and returns the key into state; **speech** — provider
speech-to-text streams transcripts into the same `utterances` field the
Detail Agent already consumes. Calls go only to numbers with recorded
consent, and `do_not_call` customers are filtered out before dialling.

## 5. Database mapping

| Agent store | Platform equivalent | Direction |
|---|---|---|
| PG `customers, visits, technicians, waiting_list` | platform booking tables | platform → agent (read each morning); outcomes written back via §2 APIs; agent PG is the working mirror |
| PG `call_responses`, schedule view | platform audit/event tables | agent → platform via webhooks |
| Mongo `call_transcripts, extracted_details, agent_decision_logs` | — (agent-only audit) | never a source of truth; retained for QA/LangSmith-style review |

**No double-booking:** partial unique index
`UNIQUE(technician_id, visit_date, time_slot) WHERE status IN (booked…)` on
the visits mirror, plus the same check in the platform when `PATCH` is
applied — the database, not the agent, is the final arbiter.

## 6. Failure handling

| Failure | Behaviour |
|---|---|
| Customer doesn't answer / wrong key | Save response, one retry, then hold slot + human queue |
| Telephony provider down | Queue calls; SMS fallback with a confirm link; next retry window |
| LLM timeout / error | Deterministic rule-based extractor (already in this repo); if that is unsure → human |
| RAG store unavailable / no match | "I don't know" + human handoff; never invent prices |
| Platform API 5xx / webhook failure | Exponential-backoff retries → dead-letter queue + alert; idempotency keys make retries safe |
| Agent DB down | Pause scheduling (never guess a booking); resume from last mirrored state |
| Ambiguous/urgent case (burning smell, opt-out) | Immediate human handoff; opt-out also suppresses all future dialling |

## 7. Security & rollout

Secrets (provider keys, webhook HMAC, DB creds) via environment/secret
manager only; PII (phone, transcripts) encrypted at rest, transcripts
retention-limited, access logged. Rollout: (1) shadow mode on tomorrow's
bookings, (2) agent confirms but a human approves reschedules, (3) full
automation for confirm/cancel only, handoffs remaining human.
