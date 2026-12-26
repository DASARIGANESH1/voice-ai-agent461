"""Command-line simulation of the voice-calling workflow.

Examples:
    python -m src.cli seed                 # reset + seed tomorrow's mock day
    python -m src.cli run-case 3           # one test case (fresh seed each time)
    python -m src.cli run-all              # all 8 assignment cases + 2 clean ones,
                                           # then print the final schedule
    python -m src.cli schedule             # tomorrow's schedule by technician (SQL demo)
    python -m src.cli handoffs             # Mongo demo: decision logs sent to a human
    DB_MODE=fallback python -m src.cli run-all

Telephony is simulated: a "call" is a persona (DTMF key + utterances)
from data/personas.json, or your own typed answers with `interactive`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PERSONAS_PATH = ROOT / "data" / "personas.json"


def load_personas() -> dict:
    return json.loads(PERSONAS_PATH.read_text(encoding="utf-8"))


def make_store(db_mode: str | None):
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except Exception:
        pass
    from src.db.store import create_store

    store = create_store(mode=db_mode or os.getenv("DB_MODE", "auto"))
    for warning in store.warnings:
        print(f"[db] {warning}", file=sys.stderr)
    print(f"[db] relational={store.relational_mode} documents={store.doc_store.mode} "
          f"date={store.tomorrow_date} (tomorrow)")
    return store


def print_transcript(final: dict) -> None:
    for line in final.get("transcript", []):
        who = "Agent" if line["speaker"] == "agent" else "Customer"
        print(f"  {who}: {line['text']}")


def print_case(number: str, persona: dict, final: dict, store) -> dict:
    decision = final.get("decision") or {}
    print(f"\n=== Case {number}: {persona.get('label', '')} ===")
    print_transcript(final)
    if final.get("extracted"):
        print(f"  Extracted JSON: {json.dumps(final['extracted'], ensure_ascii=False)}")
    print(f"  Decision [{decision.get('outcome')}]: {decision.get('reason')}")
    visit = store.get_visit(final["visit_id"]) or {}
    print(f"  Stored visit: status={visit.get('status')} slot={visit.get('time_slot')} "
          f"technician={visit.get('technician_name')}")
    return final


def print_schedule(store) -> None:
    print("\n=== Tomorrow's schedule by technician (PostgreSQL demo query) ===")
    rows = store.get_schedule()
    current = None
    for row in rows:
        if row["technician"] != current:
            current = row["technician"]
            print(f"\n{current}")
        print(f"  {row['time_slot']}  {row['customer']} — {row['problem']} [{row['status']}]")
    print("\nWaiting list:")
    for w in store.get_waiting_list():
        print(f"  #{w['waiting_id']} {w['customer_name']} requested {w['requested_slot']} "
              f"({w['problem']}) -> {w['status']}")
    handoffs = store.find_human_handoffs()
    print(f"\nHuman handoffs (MongoDB query): {len(handoffs)}")
    for h in handoffs:
        d = h.get("decision") or {}
        print(f"  visit {h.get('visit_id')}: {d.get('reason')}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Shramii voice AI agent simulation")
    parser.add_argument("--db-mode", choices=["auto", "fallback", "docker"], default=None,
                        help="auto/docker = PostgreSQL+MongoDB (falls back if unavailable); fallback = SQLite+JSON")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("seed", help="reset and seed tomorrow's mock visits")
    pc = sub.add_parser("run-case", help="run one scripted test case (1-10)")
    pc.add_argument("case", type=int)
    pc.add_argument("--no-reset", action="store_true", help="do not re-seed first")
    sub.add_parser("run-all", help="run all cases and print the final schedule")
    sub.add_parser("schedule", help="print tomorrow's schedule by technician")
    sub.add_parser("handoffs", help="print cases handed to a human (MongoDB demo query)")
    sub.add_parser("interactive", help="type your own answers for one visit")
    args = parser.parse_args(argv)
    command = args.command or "run-all"

    from src.graph import build_graph, run_visit

    store = make_store(args.db_mode)
    graph = build_graph(store)
    personas = load_personas()

    try:
        if command == "seed":
            store.reset_and_seed()
            print_schedule(store)
            return 0

        if command == "schedule":
            print_schedule(store)
            return 0

        if command == "handoffs":
            for h in store.find_human_handoffs():
                print(json.dumps(h, indent=2, ensure_ascii=False))
            return 0

        if command == "run-case":
            if not args.no_reset:
                store.reset_and_seed()
            key = str(args.case)
            persona = personas[key]
            final = run_visit(graph, store, persona["visit_id"], persona)
            print_case(key, persona, final, store)
            return 0

        if command == "interactive":
            store.reset_and_seed()
            visit_id = int(input("Visit id (1-10): ").strip() or "9")
            answered = input("Did the customer answer? [y/n] ").strip().lower() != "n"
            persona = {"answered": answered, "dtmf_key": None, "second_key": None, "utterances": []}
            if answered:
                persona["dtmf_key"] = input("Key pressed (1/2/3/7): ").strip()
                if persona["dtmf_key"] not in ("1", "2", "3"):
                    persona["second_key"] = input("Second key after re-prompt (blank = none): ").strip() or None
                if persona["dtmf_key"] in ("1", "3") or persona["second_key"] in ("1", "3"):
                    print("Type the customer's spoken replies, one per line; empty line to finish.")
                    while True:
                        line = input("> ").strip()
                        if not line:
                            break
                        persona["utterances"].append(line)
            final = run_visit(graph, store, visit_id, persona)
            print_case("interactive", {"label": f"visit {visit_id}"}, final, store)
            print_schedule(store)
            return 0

        # run-all (default)
        store.reset_and_seed()
        for key in sorted(personas, key=int):
            persona = personas[key]
            final = run_visit(graph, store, persona["visit_id"], persona)
            print_case(key, persona, final, store)
        print_schedule(store)
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
