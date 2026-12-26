"""One store interface, two backends.

PostgreSQL (Docker mode) is the relational source of truth: customers,
technicians, visits, waiting list, call responses and the final schedule
(a view/query over visits). MongoDB holds the documents: call transcripts,
extracted JSON and agent decision logs.

If Docker is unreachable (common on a reviewer laptop, and true in CI),
the *same* methods run against SQLite + JSON files. Nothing above this
layer knows which backend is active; ``DB_MODE=fallback`` forces local mode
and ``DB_MODE=auto`` (default) tries Docker first, then falls back with a
warning — so the demo never dies on infrastructure.

The anti-double-booking guarantee is a *partial unique index*:

    CREATE UNIQUE INDEX uq_technician_slot
      ON visits (technician_id, visit_date, time_slot)
      WHERE status IN ('confirmed','rescheduled','waitlist_filled')

plus an occupant check before every insert. SQLite supports the same
partial-index syntax, so the guarantee holds in both modes.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import date, timedelta
from pathlib import Path

from src.state import TIME_SLOTS

ROOT = Path(__file__).resolve().parents[2]
SEED_PATH = ROOT / "data" / "seed_visits.json"

ACTIVE_STATUSES = ("confirmed", "rescheduled", "waitlist_filled")


class DuplicateBookingError(Exception):
    """Raised when a technician slot is already booked."""


# --------------------------------------------------------------------------
# Document store (MongoDB, or JSON files in fallback mode)
# --------------------------------------------------------------------------
class JsonDocStore:
    """Mongo-shaped collections persisted as JSON lists on disk."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.mode = "json_fallback"

    def _path(self, collection: str) -> Path:
        return self.dir / f"{collection}.json"

    def _load(self, collection: str) -> list:
        p = self._path(collection)
        if not p.exists():
            return []
        return json.loads(p.read_text(encoding="utf-8") or "[]")

    def _save_all(self, collection: str, docs: list) -> None:
        self._path(collection).write_text(
            json.dumps(docs, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def insert(self, collection: str, doc: dict) -> dict:
        docs = self._load(collection)
        stored = dict(doc)
        stored.setdefault("_id", uuid.uuid4().hex[:16])
        docs.append(stored)
        self._save_all(collection, docs)
        return stored

    def all(self, collection: str) -> list:
        return self._load(collection)

    def find_human_handoffs(self) -> list:
        return [
            d
            for d in self._load("agent_decision_logs")
            if (d.get("decision") or {}).get("outcome") == "human_handoff"
        ]

    def reset(self) -> None:
        for p in self.dir.glob("*.json"):
            p.unlink()


class MongoDocStore:
    def __init__(self, uri: str, db_name: str):
        from pymongo import MongoClient

        self.client = MongoClient(uri, serverSelectionTimeoutMS=1500)
        self.client.admin.command("ping")  # raises if unreachable
        self.db = self.client[db_name]
        self.mode = "mongodb"

    def insert(self, collection: str, doc: dict) -> dict:
        stored = dict(doc)
        result = self.db[collection].insert_one(stored)
        stored["_id"] = str(result.inserted_id)
        return stored

    def all(self, collection: str) -> list:
        docs = []
        for d in self.db[collection].find():
            d = dict(d)
            d["_id"] = str(d.get("_id"))
            docs.append(d)
        return docs

    def find_human_handoffs(self) -> list:
        # The demo query from the assignment (MongoDB side).
        docs = []
        for d in self.db["agent_decision_logs"].find(
            {"decision.outcome": "human_handoff"}
        ):
            d = dict(d)
            d["_id"] = str(d.get("_id"))
            docs.append(d)
        return docs

    def reset(self) -> None:
        for name in ("call_transcripts", "extracted_details", "agent_decision_logs"):
            self.db[name].delete_many({})


# --------------------------------------------------------------------------
# Application store
# --------------------------------------------------------------------------
class ApplicationStore:
    def __init__(
        self,
        mode: str = "auto",
        runtime_dir: str | Path | None = None,
        postgres_dsn: str = "postgresql://shramii:shramii@localhost:5432/shramii",
        mongo_uri: str = "mongodb://localhost:27017",
        mongo_db: str = "shramii",
    ):
        self.mode = (mode or "auto").lower()
        self.runtime_dir = Path(runtime_dir) if runtime_dir else ROOT / "data" / "runtime"
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.warnings: list[str] = []
        self.tomorrow_date = (date.today() + timedelta(days=1)).isoformat()

        self.relational_mode = "sqlite"
        self._pg = None
        self._sqlite_path = self.runtime_dir / "app.sqlite3"
        self._sqlite = None

        if self.mode not in ("fallback", "sqlite", "sqlite_json"):
            try:
                import psycopg

                self._pg = psycopg.connect(postgres_dsn, connect_timeout=2)
                self._pg.autocommit = True
                self.relational_mode = "postgresql"
            except Exception as exc:  # Docker not up / no psycopg: demo must go on
                self._pg = None
                self.warnings.append(
                    f"PostgreSQL unreachable ({type(exc).__name__}); using SQLite fallback. "
                    "Run `docker compose up -d` for the real PostgreSQL."
                )
        if self.relational_mode == "sqlite":
            self._sqlite = sqlite3.connect(self._sqlite_path, check_same_thread=False)
            self._sqlite.row_factory = sqlite3.Row

        self.doc_store = self._make_doc_store(mongo_uri, mongo_db)

    # -- backend plumbing ---------------------------------------------------
    def _make_doc_store(self, mongo_uri: str, mongo_db: str):
        if self.mode not in ("fallback", "sqlite", "sqlite_json"):
            try:
                return MongoDocStore(mongo_uri, mongo_db)
            except Exception as exc:
                self.warnings.append(
                    f"MongoDB unreachable ({type(exc).__name__}); using JSON document fallback. "
                    "Run `docker compose up -d` for the real MongoDB."
                )
        return JsonDocStore(self.runtime_dir / "mongo_fallback")

    @property
    def ph(self) -> str:
        return "%s" if self.relational_mode == "postgresql" else "?"

    def _run(self, sql: str, params=(), fetch=None):
        sql = sql.replace("?", self.ph)
        if self.relational_mode == "postgresql":
            from psycopg.rows import dict_row

            cur = self._pg.cursor(row_factory=dict_row)
            try:
                cur.execute(sql, tuple(params))
                return self._fetch(cur, fetch, is_pg=True)
            finally:
                cur.close()
        cur = self._sqlite.cursor()
        try:
            cur.execute(sql, tuple(params))
            result = self._fetch(cur, fetch, is_pg=False)
            if fetch != "all":
                self._sqlite.commit()
            return result
        finally:
            cur.close()

    @staticmethod
    def _fetch(cur, fetch, is_pg: bool):
        if fetch == "all":
            rows = cur.fetchall()
            if is_pg:
                return [dict(r) for r in rows]
            return [dict(r) for r in rows]
        if fetch == "one":
            row = cur.fetchone()
            return dict(row) if row else None
        if fetch == "scalar":
            row = cur.fetchone()
            return row[0] if row and not is_pg else (list(row.values())[0] if row else None)
        if fetch == "id":
            if is_pg:
                row = cur.fetchone()
                return list(row.values())[0] if row else None
            return cur.lastrowid
        return None

    def close(self) -> None:
        try:
            if self._sqlite:
                self._sqlite.close()
        except Exception:
            pass
        try:
            if self._pg:
                self._pg.close()
        except Exception:
            pass

    # -- schema / seed --------------------------------------------------------
    def _schema_statements(self) -> list[str]:
        pg = self.relational_mode == "postgresql"
        bool_type = "BOOLEAN NOT NULL DEFAULT FALSE" if pg else "INTEGER NOT NULL DEFAULT 0"
        id_pk = "SERIAL PRIMARY KEY" if pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
        stmts = [
            f"""CREATE TABLE IF NOT EXISTS customers (
                    id INTEGER PRIMARY KEY, name TEXT NOT NULL, phone TEXT,
                    do_not_call {bool_type})""",
            """CREATE TABLE IF NOT EXISTS technicians (
                    id INTEGER PRIMARY KEY, name TEXT NOT NULL, skills TEXT)""",
            """CREATE TABLE IF NOT EXISTS visits (
                    id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL REFERENCES customers(id),
                    technician_id INTEGER NOT NULL REFERENCES technicians(id),
                    visit_date TEXT NOT NULL, time_slot TEXT NOT NULL,
                    problem TEXT, landmark TEXT, status TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'booked')""",
            """CREATE TABLE IF NOT EXISTS waiting_list (
                    id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL REFERENCES customers(id),
                    requested_slot TEXT NOT NULL, problem TEXT, landmark TEXT,
                    status TEXT NOT NULL DEFAULT 'waiting',
                    promoted_visit_id INTEGER)""",
            f"""CREATE TABLE IF NOT EXISTS call_responses (
                    id {id_pk}, visit_id INTEGER NOT NULL, visit_date TEXT,
                    customer_id INTEGER, dtmf_key TEXT, response_status TEXT NOT NULL,
                    detail TEXT)""",
            # The anti-double-booking guarantee.
            """CREATE UNIQUE INDEX IF NOT EXISTS uq_technician_slot
                  ON visits (technician_id, visit_date, time_slot)
                  WHERE status IN ('confirmed','rescheduled','waitlist_filled')""",
        ]
        # A view cannot take a query parameter, so it exposes every date;
        # get_schedule() adds the WHERE visit_date = ? filter.
        view = """CREATE VIEW schedule_by_technician AS
                  SELECT t.id AS technician_id, t.name AS technician,
                         v.visit_date, v.time_slot, v.id AS visit_id,
                         c.name AS customer, v.problem, v.status
                  FROM visits v
                  JOIN technicians t ON t.id = v.technician_id
                  JOIN customers c ON c.id = v.customer_id
                  WHERE v.status IN ('confirmed','rescheduled','waitlist_filled')"""
        if pg:
            stmts.append("DROP VIEW IF EXISTS schedule_by_technician")
            stmts.append(view)
        else:
            stmts.append(view.replace("CREATE VIEW", "CREATE VIEW IF NOT EXISTS", 1))
        return stmts

    def init_schema(self) -> None:
        for stmt in self._schema_statements():
            self._run(stmt)

    def reset(self) -> None:
        """Drop all demo data (Postgres tables / SQLite file / Mongo collections)."""
        if self.relational_mode == "postgresql":
            for tbl in ("call_responses", "visits", "waiting_list", "customers", "technicians"):
                self._run(f"DROP TABLE IF EXISTS {tbl} CASCADE")
            self._run("DROP VIEW IF EXISTS schedule_by_technician")
        else:
            if self._sqlite:
                self._sqlite.close()
            if self._sqlite_path.exists():
                self._sqlite_path.unlink()
            self._sqlite = sqlite3.connect(self._sqlite_path, check_same_thread=False)
            self._sqlite.row_factory = sqlite3.Row
        self.doc_store.reset()

    def reset_and_seed(self) -> dict:
        self.reset()
        self.init_schema()
        self.tomorrow_date = (date.today() + timedelta(days=1)).isoformat()
        seed = json.loads(SEED_PATH.read_text(encoding="utf-8"))
        for t in seed["technicians"]:
            self._run("INSERT INTO technicians (id, name, skills) VALUES (?, ?, ?)",
                      (t["id"], t["name"], t["skills"]))
        for c in seed["customers"]:
            self._run("INSERT INTO customers (id, name, phone, do_not_call) VALUES (?, ?, ?, ?)",
                      (c["id"], c["name"], c["phone"], False if self.relational_mode == "postgresql" else 0))
        for v in seed["visits"]:
            self._run(
                "INSERT INTO visits (id, customer_id, technician_id, visit_date, time_slot, problem, landmark, status, source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'confirmed', 'booked')",
                (v["id"], v["customer_id"], v["technician_id"], self.tomorrow_date,
                 v["time_slot"], v["problem"], v["landmark"]),
            )
        for w in seed["waiting_list"]:
            self._run(
                "INSERT INTO waiting_list (id, customer_id, requested_slot, problem, landmark, status) "
                "VALUES (?, ?, ?, ?, ?, 'waiting')",
                (w["id"], w["customer_id"], w["requested_slot"], w["problem"], w["landmark"]),
            )
        return seed

    # -- reads ----------------------------------------------------------------
    @staticmethod
    def _normalise(row):
        if row is None:
            return None
        if "do_not_call" in row:
            row["do_not_call"] = bool(row["do_not_call"])
        return row

    def get_visit(self, visit_id: int):
        row = self._run(
            """SELECT v.id AS visit_id, v.customer_id, c.name AS customer_name,
                      c.phone, c.do_not_call, v.technician_id,
                      t.name AS technician_name, v.visit_date, v.time_slot,
                      v.problem, v.landmark, v.status, v.source
               FROM visits v
               JOIN customers c ON c.id = v.customer_id
               JOIN technicians t ON t.id = v.technician_id
               WHERE v.id = ?""",
            (visit_id,), fetch="one",
        )
        return self._normalise(row)

    def list_visits(self, visit_date: str | None = None) -> list:
        rows = self._run(
            """SELECT v.id AS visit_id, v.customer_id, c.name AS customer_name,
                      c.do_not_call, v.technician_id, t.name AS technician_name,
                      v.visit_date, v.time_slot, v.problem, v.landmark, v.status, v.source
               FROM visits v
               JOIN customers c ON c.id = v.customer_id
               JOIN technicians t ON t.id = v.technician_id
               WHERE v.visit_date = ? ORDER BY v.id""",
            (visit_date or self.tomorrow_date,), fetch="all",
        )
        return [self._normalise(r) for r in rows]

    def get_slot_occupant(self, technician_id: int, visit_date: str, time_slot: str):
        """Who holds this slot? Holding is broader than 'in the final schedule':
        a no-answer or pending-human visit still *holds* its slot (it must not
        be offered to anyone else), while cancelled/opted-out visits free it.
        The partial UNIQUE index covers the booked statuses; this check
        covers the held ones, and the index catches any race among booked."""
        return self._run(
            "SELECT id AS visit_id, customer_id, status FROM visits "
            "WHERE technician_id = ? AND visit_date = ? AND time_slot = ? "
            "AND status IN ('confirmed','rescheduled','waitlist_filled',"
            "'no_answer_pending','pending_human_review','urgent_human_review')",
            (technician_id, visit_date, time_slot), fetch="one",
        )

    def get_schedule(self, visit_date: str | None = None) -> list:
        """Tomorrow's schedule by technician (the assignment's demo SQL)."""
        return self._run(
            """SELECT t.name AS technician, v.time_slot, c.name AS customer,
                      v.problem, v.status, v.id AS visit_id
               FROM visits v
               JOIN technicians t ON t.id = v.technician_id
               JOIN customers c ON c.id = v.customer_id
               WHERE v.visit_date = ?
                 AND v.status IN ('confirmed','rescheduled','waitlist_filled')
               ORDER BY t.name, v.time_slot""",
            (visit_date or self.tomorrow_date,), fetch="all",
        )

    def get_call_responses(self, visit_id: int) -> list:
        """Every saved response for a visit, including no-answer / wrong key."""
        return self._run(
            "SELECT dtmf_key, response_status, detail FROM call_responses "
            "WHERE visit_id = ? ORDER BY id",
            (visit_id,), fetch="all",
        )

    def get_waiting_list(self) -> list:
        return self._run(
            """SELECT w.id AS waiting_id, w.customer_id, c.name AS customer_name,
                      w.requested_slot, w.problem, w.landmark, w.status
               FROM waiting_list w JOIN customers c ON c.id = w.customer_id
               ORDER BY w.id""",
            fetch="all",
        )

    def find_human_handoffs(self) -> list:
        return self.doc_store.find_human_handoffs()

    # -- writes ---------------------------------------------------------------
    def save_call_response(self, visit: dict, dtmf_key, response_status: str, detail: str = "") -> int:
        return self._run(
            "INSERT INTO call_responses (visit_id, visit_date, customer_id, dtmf_key, response_status, detail) "
            "VALUES (?, ?, ?, ?, ?, ?)" + (" RETURNING id" if self.relational_mode == "postgresql" else ""),
            (visit["visit_id"], visit["visit_date"], visit["customer_id"],
             str(dtmf_key) if dtmf_key is not None else None, response_status, detail),
            fetch="id",
        )

    def update_visit(self, visit_id: int, **fields) -> None:
        allowed = {"technician_id", "time_slot", "problem", "landmark", "status"}
        fields = {k: v for k, v in fields.items() if k in allowed and v is not None}
        if not fields:
            return
        sets = ", ".join(f"{k} = ?" for k in fields)
        self._run(f"UPDATE visits SET {sets} WHERE id = ?", (*fields.values(), visit_id))

    def book_slot(self, *, technician_id: int, visit_date: str, time_slot: str,
                  customer_id: int, problem=None, landmark=None,
                  status: str = "confirmed", source: str = "booked", visit_id: int | None = None) -> int:
        occupant = self.get_slot_occupant(technician_id, visit_date, time_slot)
        if occupant:
            raise DuplicateBookingError(
                f"Technician {technician_id} already booked {visit_date} {time_slot} (visit {occupant['visit_id']})"
            )
        if visit_id is None:
            visit_id = self._run("SELECT COALESCE(MAX(id), 0) + 1 FROM visits", fetch="scalar")
        try:
            self._run(
                "INSERT INTO visits (id, customer_id, technician_id, visit_date, time_slot, problem, landmark, status, source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (visit_id, customer_id, technician_id, visit_date, time_slot,
                 problem, landmark, status, source),
            )
        except Exception as exc:  # unique index is the last line of defence
            if "unique" in str(exc).lower() or "duplicate" in str(exc).lower():
                raise DuplicateBookingError(str(exc)) from exc
            raise
        return int(visit_id)

    def find_alternative(self, current_technician_id: int, visit_id: int, visit_date: str,
                         requested_slot: str, current_slot: str | None = None):
        """Next free slot: same technician first (wrapping), then any technician.

        The customer's *current* slot is skipped: they asked to move away
        from it, so offering it back would be pointless.
        """
        techs = self._run("SELECT id, name FROM technicians ORDER BY id", fetch="all")
        order = TIME_SLOTS[TIME_SLOTS.index(requested_slot):] + TIME_SLOTS[:TIME_SLOTS.index(requested_slot)] \
            if requested_slot in TIME_SLOTS else list(TIME_SLOTS)
        ordered_techs = [t for t in techs if t["id"] == current_technician_id] + \
                        [t for t in techs if t["id"] != current_technician_id]
        for tech in ordered_techs:
            for slot in order:
                if tech["id"] == current_technician_id and slot == current_slot:
                    continue
                occupant = self.get_slot_occupant(tech["id"], visit_date, slot)
                if occupant is None:
                    return {"technician_id": tech["id"], "technician_name": tech["name"], "time_slot": slot}
        return None

    def promote_waiting_for_slot(self, technician_id: int, visit_date: str, time_slot: str):
        """Fill a freed slot with the first waiting customer who asked for it."""
        waiting = self._run(
            """SELECT w.id AS waiting_id, w.customer_id, c.name AS customer_name,
                      w.problem, w.landmark
               FROM waiting_list w JOIN customers c ON c.id = w.customer_id
               WHERE w.requested_slot = ? AND w.status = 'waiting' ORDER BY w.id LIMIT 1""",
            (time_slot,), fetch="one",
        )
        if not waiting:
            return None
        visit_id = self.book_slot(
            technician_id=technician_id, visit_date=visit_date, time_slot=time_slot,
            customer_id=waiting["customer_id"], problem=waiting.get("problem"),
            landmark=waiting.get("landmark"), status="waitlist_filled", source="waitlist",
        )
        self._run("UPDATE waiting_list SET status = 'promoted', promoted_visit_id = ? WHERE id = ?",
                  (visit_id, waiting["waiting_id"]))
        return {**waiting, "visit_id": visit_id}

    def set_do_not_call(self, customer_id: int) -> None:
        self._run("UPDATE customers SET do_not_call = ? WHERE id = ?",
                  (True if self.relational_mode == "postgresql" else 1, customer_id))

    # -- document writes --------------------------------------------------------
    def save_transcript(self, doc: dict) -> dict:
        return self.doc_store.insert("call_transcripts", doc)

    def save_extracted(self, doc: dict) -> dict:
        return self.doc_store.insert("extracted_details", doc)

    def save_decision(self, doc: dict) -> dict:
        return self.doc_store.insert("agent_decision_logs", doc)


def create_store(mode: str | None = None, **kwargs) -> ApplicationStore:
    import os

    return ApplicationStore(mode=mode or os.getenv("DB_MODE", "auto"), **kwargs)
