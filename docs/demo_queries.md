# Demo Queries — Database Proof Points

Run these in the demo after `python -m src.cli run-all`.
(With Docker up these hit real PostgreSQL/MongoDB; in fallback mode the
identical queries run against SQLite/JSON — see README "Database modes".)

## PostgreSQL — tomorrow's schedule by technician

```sql
SELECT t.name AS technician, v.time_slot, c.name AS customer, v.problem
FROM visits v
JOIN technicians t ON t.id = v.technician_id
JOIN customers  c ON c.id = v.customer_id
WHERE v.visit_date = CURRENT_DATE + 1
  AND v.status IN ('confirmed', 'rescheduled', 'waitlist_filled')
ORDER BY t.name, v.time_slot;
```

The same query is also available as the `schedule_by_technician` view.

## PostgreSQL — every saved call response (incl. no-answer / wrong key)

```sql
SELECT visit_id, dtmf_key, response_status, detail
FROM call_responses
ORDER BY visit_id, id;
```

## PostgreSQL — double-booking guard

```sql
-- executed at schema creation; booking a taken slot violates this index
CREATE UNIQUE INDEX uq_technician_slot
  ON visits (technician_id, visit_date, time_slot)
  WHERE status IN ('confirmed', 'rescheduled', 'waitlist_filled');
```

## MongoDB — cases sent to a human

```js
db.agent_decision_logs.find({ "decision.outcome": "human_handoff" })
```

## MongoDB — one saved transcript document

```js
db.call_transcripts.findOne({ visit_id: 6 })
// → transcript includes the burning-smell report and the safety advice;
// matching decision log carries priority: "urgent".
```
