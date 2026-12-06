"""Silent-Loop Mini (Play A): execution-verified multi-step text-to-SQL on SQLite.

Everything here is standard library only, so it runs on a laptop, a login node or inside a GPU job.

Pieces:

* **Schema families.** Six business domains (subscriptions, invoicing, returns, staffing, fulfillment, support), each
  with six naming variants. Every family has the same four semantic roles -- an entity ``E`` (customers, clients,
  employees...), a dimension ``D`` (plans, products, projects...), a fact ``F`` that references both (subscriptions,
  invoices, assignments...) and an event ``G`` that references ``F`` (charges, payments, timesheets...) -- plus
  distractor columns and, in half the variants, a distractor table. Nullable columns: ``E.seg``, ``F.e_id`` (guest or
  unknown entity), ``F.amount``, ``G.f_id`` (unallocated event), ``G.amount`` and ``G.kind``.
* **Typed plans.** Seventeen plan templates across four tiers, each with composition knobs (which predicates, which
  aggregate, which grouping key, ordering...). A plan renders to gold SQL (on the family's real names), to any of its
  wrong-plan mutations, to an English question, and is answered by an independent Python evaluator over the
  semantic rows (never SQLite).
* **Fixtures.** Eight populated in-memory databases per item (base, NULL-heavy, duplicate-heavy, boundary dates and
  thresholds, ties, empty-match, dense, mixed). An item is accepted only when gold SQL equals the Python evaluator on
  every fixture, at least one fixture gives a nonempty result, and every applicable mutation differs from gold on at
  least one fixture.
* **Leakage-free splits.** Schema families, plan compositions and question-rendering families are partitioned between
  train / pilot / val / sealed *before* any item is generated, so the splits share none of the three.
* **Grader.** ``grade_sql``: read-only execution (``query_only``, an authorizer that refuses writes, ATTACH and
  PRAGMA), a wall-clock and SQLite VM-step budget, ``text_factory = bytes``, duplicate-preserving multiset comparison
  that becomes order-aware when the gold query's outermost SELECT has ``ORDER BY``. Malformed, timed-out or multi-
  statement predictions fail. ``extract_sql`` pulls the SQL out of raw model output.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import itertools
import json
import random
import re
import sqlite3
import time
from collections import Counter
from typing import Any, Callable, Iterable, Sequence

SPLITS = ("train", "pilot", "val", "sealed")
TIERS = (1, 2, 3, 4)
NUM_FIXTURES = 8
FIXTURE_KINDS = ("base", "nulls", "duplicates", "boundary", "ties", "empty_match", "dense", "mixed")
DATE_MIN = _dt.date(2023, 1, 1)
DATE_MAX = _dt.date(2024, 12, 31)


def sha(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:n]


def rng_for(*parts: Any) -> random.Random:
    """A ``random.Random`` seeded from a string (sha512 of it, independent of PYTHONHASHSEED)."""
    return random.Random(":".join(str(p) for p in parts))


# =====================================================================================================================
# grading


@dataclasses.dataclass
class ExecResult:
    rows: list[tuple] | None
    error: str | None = None
    status: str = "ok"  # ok | error | timeout | too_many_rows | multi_statement | empty
    steps: int = 0
    seconds: float = 0.0


@dataclasses.dataclass
class Grade:
    correct: bool
    status: str  # match | mismatch | pred_error | pred_timeout | gold_error | empty_pred
    detail: str = ""
    pred_steps: int = 0
    gold_steps: int = 0


_DENY_ACTIONS = {
    getattr(sqlite3, name)
    for name in (
        "SQLITE_INSERT", "SQLITE_UPDATE", "SQLITE_DELETE", "SQLITE_CREATE_TABLE", "SQLITE_CREATE_INDEX",
        "SQLITE_CREATE_TRIGGER", "SQLITE_CREATE_VIEW", "SQLITE_CREATE_TEMP_TABLE", "SQLITE_CREATE_TEMP_INDEX",
        "SQLITE_CREATE_TEMP_TRIGGER", "SQLITE_CREATE_TEMP_VIEW", "SQLITE_CREATE_VTABLE", "SQLITE_DROP_TABLE",
        "SQLITE_DROP_INDEX", "SQLITE_DROP_TRIGGER", "SQLITE_DROP_VIEW", "SQLITE_DROP_TEMP_TABLE",
        "SQLITE_DROP_TEMP_INDEX", "SQLITE_DROP_TEMP_TRIGGER", "SQLITE_DROP_TEMP_VIEW", "SQLITE_DROP_VTABLE",
        "SQLITE_ALTER_TABLE", "SQLITE_ATTACH", "SQLITE_DETACH", "SQLITE_PRAGMA", "SQLITE_TRANSACTION",
        "SQLITE_SAVEPOINT", "SQLITE_REINDEX", "SQLITE_ANALYZE",
    )
    if hasattr(sqlite3, name)
}


def _authorizer(action, *_):
    return sqlite3.SQLITE_DENY if action in _DENY_ACTIONS else sqlite3.SQLITE_OK


def open_readonly(path: str) -> sqlite3.Connection:
    """A read-only connection to a database file, returning TEXT as bytes (Spider's ``wta_1`` holds non-UTF-8)."""
    from urllib.parse import quote

    conn = sqlite3.connect(f"file:{quote(str(path))}?mode=ro&immutable=1", uri=True, check_same_thread=False)
    conn.text_factory = bytes
    return conn


def _harden(conn: sqlite3.Connection) -> None:
    conn.text_factory = bytes
    conn.set_authorizer(None)
    conn.execute("PRAGMA query_only = ON")
    conn.set_authorizer(_authorizer)


def split_statements(sql: str) -> list[str]:
    """Split on semicolons outside quotes and comments; drop empty pieces."""
    out, cur, i, n = [], [], 0, len(sql)
    quote = None
    while i < n:
        c = sql[i]
        if quote:
            cur.append(c)
            if c == quote:
                if i + 1 < n and sql[i + 1] == quote:
                    cur.append(sql[i + 1])
                    i += 1
                else:
                    quote = None
        elif c in "'\"`":
            quote = c
            cur.append(c)
        elif c == "[":
            j = sql.find("]", i)
            j = n - 1 if j < 0 else j
            cur.append(sql[i : j + 1])
            i = j
        elif sql.startswith("--", i):
            j = sql.find("\n", i)
            i = n if j < 0 else j
            continue
        elif sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        elif c == ";":
            out.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    out.append("".join(cur))
    return [s.strip() for s in out if s.strip()]


def execute_readonly(conn: sqlite3.Connection, sql: str, *, timeout_s: float = 2.0, max_steps: int = 5_000_000,
                     max_rows: int = 200_000, step_granularity: int = 1000) -> ExecResult:
    """Run one SELECT/WITH statement read-only under a wall-clock and VM-step budget."""
    stmts = split_statements(sql or "")
    if not stmts:
        return ExecResult(None, "empty SQL", "empty")
    if len(stmts) > 1:
        return ExecResult(None, f"{len(stmts)} statements", "multi_statement")
    _harden(conn)
    state = {"steps": 0, "why": None}
    deadline = time.perf_counter() + timeout_s

    def progress():
        state["steps"] += step_granularity
        if state["steps"] > max_steps:
            state["why"] = "steps"
            return 1
        if time.perf_counter() > deadline:
            state["why"] = "time"
            return 1
        return 0

    conn.set_progress_handler(progress, step_granularity)
    t0 = time.perf_counter()
    try:
        cur = conn.execute(stmts[0])
        rows = cur.fetchmany(max_rows + 1)
        if len(rows) > max_rows:
            return ExecResult(None, f"more than {max_rows} rows", "too_many_rows", state["steps"],
                              time.perf_counter() - t0)
        return ExecResult([tuple(r) for r in rows], None, "ok", state["steps"], time.perf_counter() - t0)
    except Exception as e:  # noqa: BLE001 -- any failure of the prediction is a failed prediction
        status = "timeout" if state["why"] else "error"
        return ExecResult(None, f"{type(e).__name__}: {e}", status, state["steps"], time.perf_counter() - t0)
    finally:
        conn.set_progress_handler(None, step_granularity)


def canon_value(v: Any) -> Any:
    if isinstance(v, (bytes, bytearray, memoryview)):
        return bytes(v).decode("utf-8", "surrogateescape")
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        if v != v:  # NaN
            return "NaN"
        if v.is_integer() and abs(v) < 2**53:
            return int(v)
        return round(v, 6)
    return v


def canon_rows(rows: Iterable[Sequence]) -> list[tuple]:
    return [tuple(canon_value(v) for v in r) for r in rows]


def _sort_key(row):
    return tuple((v is None, type(v).__name__, v) if not isinstance(v, (int, float)) else (False, "num", v) for v in row)


def results_equal(a: Sequence[Sequence], b: Sequence[Sequence], order_matters: bool) -> bool:
    ca, cb = canon_rows(a), canon_rows(b)
    if order_matters:
        return ca == cb
    return Counter(ca) == Counter(cb)


def _strip_sql_comments_and_strings(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    return re.sub(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"", "''", sql)


def has_top_level_order_by(sql: str) -> bool:
    """True when ORDER BY occurs at parenthesis depth 0 (the outermost SELECT orders its rows)."""
    s = _strip_sql_comments_and_strings(sql)
    depth = 0
    for m in re.finditer(r"\(|\)|\border\s+by\b", s, flags=re.I):
        tok = m.group(0)
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth -= 1
        elif depth == 0:
            return True
    return False


def grade_sql(pred_sql: str, gold_sql: str, db, *, order_matters: bool | None = None, timeout_s: float = 2.0,
              max_steps: int = 5_000_000, gold_rows: Sequence[Sequence] | None = None,
              relative_budget: float = 10.0) -> Grade:
    """Execution accuracy of ``pred_sql`` against ``gold_sql`` on one database.

    ``db`` is a path (opened read-only), an open ``sqlite3.Connection`` or a zero-argument callable returning one.
    ``gold_rows`` skips re-running gold. The prediction's budget is the larger of the flat one (``timeout_s``,
    ``max_steps``) and ``relative_budget`` times what gold itself took here, so big databases (Spider's ``wta_1``) do
    not fail correct queries while runaway predictions still stop. The comparison is a duplicate-preserving multiset, or an exact list when
    ``order_matters`` (default: the gold query has a top-level ORDER BY).
    """
    if order_matters is None:
        order_matters = has_top_level_order_by(gold_sql)
    close = False
    if isinstance(db, sqlite3.Connection):
        conn = db
    elif callable(db):
        conn, close = db(), True
    else:
        conn, close = open_readonly(db), True
    try:
        gsteps = 0
        if gold_rows is None:
            g = execute_readonly(conn, gold_sql, timeout_s=max(timeout_s, 30.0), max_steps=max(max_steps, 10**9))
            if g.status != "ok":
                return Grade(False, "gold_error", g.error or g.status, gold_steps=g.steps)
            gold_rows, gsteps = g.rows, g.steps
            timeout_s = max(timeout_s, relative_budget * g.seconds)
            max_steps = max(max_steps, int(relative_budget * g.steps))
        if not (pred_sql or "").strip():
            return Grade(False, "empty_pred", "no SQL", gold_steps=gsteps)
        p = execute_readonly(conn, pred_sql, timeout_s=timeout_s, max_steps=max_steps)
        if p.status == "timeout":
            return Grade(False, "pred_timeout", p.error or "", p.steps, gsteps)
        if p.status != "ok":
            return Grade(False, "pred_error", f"{p.status}: {p.error}", p.steps, gsteps)
        ok = results_equal(p.rows, gold_rows, order_matters)
        return Grade(ok, "match" if ok else "mismatch", "", p.steps, gsteps)
    finally:
        if close:
            conn.close()


_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)(?:```|$)", re.S)
_SPECIAL = re.compile(r"<\|[a-z_0-9]+\|>")
_SQL_START = re.compile(r"(?im)^\s*(with|select)\b")
_SQL_ANY = re.compile(r"(?i)\b(with|select)\b")


def extract_sql(text: str) -> str:
    """The first SQL statement in raw model output: the last ```sql (or bare ```) fence if any, else from the first
    line that starts with SELECT/WITH (else the first SELECT/WITH anywhere). Special tokens and trailing prose after
    the statement's semicolon are dropped."""
    if not text:
        return ""
    text = _SPECIAL.sub("\n", text)
    fences = _FENCE.findall(text)
    if fences:
        sql_fences = [body for lang, body in fences if lang.lower() in ("sql", "sqlite", "")]
        body = (sql_fences or [fences[-1][1]])[-1]
    else:
        m = _SQL_START.search(text) or _SQL_ANY.search(text)
        body = text[m.start():] if m else text
    stmts = split_statements(body)
    return stmts[0] if stmts else ""


# =====================================================================================================================
# domains and schema families

PEOPLE = [
    "Ava Patel", "Liam Chen", "Noah Garcia", "Mia Rossi", "Ethan Novak", "Zoe Dubois", "Lucas Silva", "Emma Kowalski",
    "Omar Haddad", "Ines Moreau", "Yuki Tanaka", "Sara Lindqvist", "Diego Alvarez", "Priya Nair", "Felix Wagner",
    "Hana Kim", "Mateo Costa", "Leah Cohen", "Ivan Petrov", "Nora Berg", "Kofi Mensah", "Elif Yilmaz", "Arjun Rao",
    "Clara Jensen", "Tomas Ruiz", "Aisha Bello", "Jonas Weber", "Maya Singh", "Pablo Ortiz", "Lena Fischer",
]
ORGS = [
    "Acme Labs", "Birch & Co", "Cobalt Systems", "Dune Retail", "Elm Partners", "Fjord Media", "Gale Freight",
    "Helio Health", "Indigo Foods", "Jade Capital", "Kite Logistics", "Lark Studios", "Moss Energy", "Nimbus Air",
    "Opal Textiles", "Pine Analytics", "Quill Legal", "Rook Robotics", "Sable Mining", "Tern Travel", "Umber Games",
    "Vale Pharma", "Wren Bank", "Xeno Bio", "Yarrow Farms", "Zinc Works", "Atlas Dental", "Basalt Build",
    "Cedar Schools", "Delta Optics",
]

# role -> dict(tables=[(table, singular)], name=[cols], <semantic>=([cols], phrase[, values]))
DOMAINS: dict[str, dict] = {
    "subscriptions": dict(
        team="growth",
        E=dict(tables=[("customers", "customer"), ("subscribers", "subscriber"), ("members", "member")],
               name=["name", "full_name", "display_name"], pool=PEOPLE,
               seg=(["region", "market", "sales_region"], "region", ["north", "south", "east", "west", "central"])),
        D=dict(tables=[("plans", "plan"), ("packages", "package"), ("offerings", "offering")],
               name=["name", "title", "label"],
               pool=["Starter", "Growth", "Scale", "Studio", "Nova", "Orbit", "Pulse", "Summit", "Harbor", "Vertex",
                     "Lumen", "Atlas"],
               cat=(["family", "product_line", "plan_family"], "product line", ["basic", "pro", "team", "enterprise"])),
        F=dict(tables=[("subscriptions", "subscription"), ("contracts", "contract"), ("enrollments", "enrollment")],
               date=(["start_date", "started_on", "activated_on"], "start date"),
               status=(["status", "state", "lifecycle"], "status", ["active", "cancelled", "paused", "trial"]),
               amount=(["monthly_fee", "mrr", "fee"], "monthly fee"),
               qty=(["seats", "licenses", "seat_count"], "number of seats")),
        G=dict(tables=[("billing_events", "billing_event"), ("charges", "charge"), ("ledger_entries", "ledger_entry")],
               date=(["billed_on", "event_date", "posted_on"], "posting date"),
               amount=(["amount", "charge_amount", "value"], "amount"),
               kind=(["event_type", "charge_type", "entry_kind"], "type", ["renewal", "upgrade", "refund", "credit"])),
        anti_kind="refund",
    ),
    "invoicing": dict(
        team="finance",
        E=dict(tables=[("clients", "client"), ("accounts", "account"), ("companies", "company")],
               name=["name", "legal_name", "company_name"], pool=ORGS,
               seg=(["country", "billing_country", "country_code"], "country", ["DE", "FR", "ES", "IT", "PL"])),
        D=dict(tables=[("services", "service"), ("products", "product"), ("catalog_items", "catalog_item")],
               name=["name", "title", "label"],
               pool=["Audit", "Migration", "Backup", "Onboarding", "Workshop", "Retainer", "Monitoring", "Licensing",
                     "Review", "Setup", "Analytics", "Design"],
               cat=(["category", "service_line", "practice"], "category",
                    ["consulting", "hosting", "support", "training"])),
        F=dict(tables=[("invoices", "invoice"), ("bills", "bill"), ("statements", "statement")],
               date=(["issued_on", "invoice_date", "issue_date"], "issue date"),
               status=(["status", "payment_status", "state"], "status", ["open", "paid", "overdue", "void"]),
               amount=(["total", "amount_due", "gross_amount"], "billed amount"),
               qty=(["line_count", "items", "quantity"], "number of line items")),
        G=dict(tables=[("payments", "payment"), ("remittances", "remittance"), ("receipts", "receipt")],
               date=(["paid_on", "received_on", "payment_date"], "payment date"),
               amount=(["amount", "paid_amount", "value"], "amount"),
               kind=(["method", "channel", "payment_method"], "method", ["card", "wire", "ach", "chargeback"])),
        anti_kind="chargeback",
    ),
    "returns": dict(
        team="retail",
        E=dict(tables=[("shoppers", "shopper"), ("buyers", "buyer"), ("customers", "customer")],
               name=["name", "full_name", "customer_name"], pool=PEOPLE,
               seg=(["city", "home_city", "metro"], "city", ["austin", "boston", "denver", "seattle", "miami"])),
        D=dict(tables=[("products", "product"), ("items", "item"), ("skus", "sku")],
               name=["name", "title", "product_name"],
               pool=["Lamp", "Kettle", "Jacket", "Drone", "Blender", "Sneaker", "Puzzle", "Headset", "Rug",
                     "Backpack", "Monitor", "Scarf"],
               cat=(["category", "department", "aisle"], "category", ["apparel", "electronics", "home", "toys"])),
        F=dict(tables=[("purchases", "purchase"), ("orders", "order"), ("sales", "sale")],
               date=(["purchased_on", "order_date", "sold_on"], "purchase date"),
               status=(["channel", "sales_channel", "source"], "channel", ["web", "store", "app", "phone"]),
               amount=(["amount", "price_paid", "total_paid"], "amount paid"),
               qty=(["quantity", "units", "qty"], "quantity")),
        G=dict(tables=[("returns", "return"), ("refund_requests", "refund_request"), ("rmas", "rma")],
               date=(["returned_on", "requested_on", "processed_on"], "return date"),
               amount=(["refund_amount", "credited", "refund_value"], "refund amount"),
               kind=(["reason", "reason_code", "return_reason"], "reason",
                     ["damaged", "wrong_size", "late", "changed_mind"])),
        anti_kind="damaged",
    ),
    "staffing": dict(
        team="people",
        E=dict(tables=[("employees", "employee"), ("staff", "staff_member"), ("workers", "worker")],
               name=["name", "full_name", "employee_name"], pool=PEOPLE,
               seg=(["department", "dept", "home_team"], "department",
                    ["engineering", "sales", "finance", "operations", "legal"])),
        D=dict(tables=[("projects", "project"), ("engagements", "engagement"), ("initiatives", "initiative")],
               name=["name", "code_name", "title"],
               pool=["Apollo", "Beacon", "Cobalt", "Delta", "Ember", "Falcon", "Granite", "Helix", "Iris", "Juniper",
                     "Keystone", "Lyra"],
               cat=(["division", "business_unit", "portfolio"], "division", ["retail", "health", "energy", "public"])),
        F=dict(tables=[("assignments", "assignment"), ("allocations", "allocation"), ("placements", "placement")],
               date=(["start_date", "assigned_on", "begins_on"], "start date"),
               status=(["role", "position", "function"], "role", ["lead", "developer", "analyst", "reviewer"]),
               amount=(["hourly_rate", "rate", "bill_rate"], "hourly rate"),
               qty=(["planned_hours", "hours_budget", "allocated_hours"], "planned hours")),
        G=dict(tables=[("timesheets", "timesheet"), ("time_entries", "time_entry"), ("worklogs", "worklog")],
               date=(["week_of", "logged_on", "entry_date"], "entry date"),
               amount=(["hours", "hours_logged", "duration_hours"], "hours"),
               kind=(["entry_type", "work_type", "kind"], "type", ["billable", "internal", "overtime", "rework"])),
        anti_kind="overtime",
    ),
    "fulfillment": dict(
        team="operations",
        E=dict(tables=[("customers", "customer"), ("retailers", "retailer"), ("stores", "store")],
               name=["name", "store_name", "trading_name"], pool=ORGS,
               seg=(["state", "ship_state", "province"], "state", ["CA", "NY", "TX", "WA", "FL"])),
        D=dict(tables=[("warehouses", "warehouse"), ("depots", "depot"), ("fulfillment_centers", "fulfillment_center")],
               name=["name", "site_name", "city"],
               pool=["Reno", "Joliet", "Memphis", "Ontario", "Allentown", "Dallas", "Tracy", "Savannah", "Kent",
                     "Phoenix", "Columbus", "Newark"],
               cat=(["zone", "network", "region_code"], "zone", ["west", "central", "east", "export"])),
        F=dict(tables=[("orders", "order"), ("consignments", "consignment"), ("fulfillment_orders", "fulfillment_order")],
               date=(["ordered_on", "order_date", "placed_on"], "order date"),
               status=(["status", "fulfillment_status", "stage"], "status", ["pending", "packed", "shipped", "cancelled"]),
               amount=(["order_value", "total", "value"], "order value"),
               qty=(["units", "item_count", "quantity"], "number of units")),
        G=dict(tables=[("shipments", "shipment"), ("parcels", "parcel"), ("deliveries", "delivery")],
               date=(["shipped_on", "dispatched_on", "handed_over_on"], "ship date"),
               amount=(["cost", "freight_cost", "postage"], "shipping cost"),
               kind=(["outcome", "delivery_status", "result"], "outcome", ["delivered", "delayed", "returned", "lost"])),
        anti_kind="lost",
    ),
    "support": dict(
        team="support",
        E=dict(tables=[("accounts", "account"), ("tenants", "tenant"), ("organizations", "organization")],
               name=["name", "org_name", "display_name"], pool=ORGS,
               seg=(["plan_tier", "tier", "segment"], "tier", ["free", "starter", "business", "enterprise"])),
        D=dict(tables=[("queues", "queue"), ("products", "product"), ("components", "component")],
               name=["name", "title", "label"],
               pool=["Login", "Payments", "Sync", "Export", "Search", "Alerts", "Reports", "Webhooks", "Inbox",
                     "Calendar", "Upload", "Admin"],
               cat=(["team", "owning_team", "squad"], "owning team", ["billing", "platform", "mobile", "integrations"])),
        F=dict(tables=[("tickets", "ticket"), ("cases", "case"), ("issues", "issue")],
               date=(["opened_on", "created_date", "reported_on"], "opened date"),
               status=(["priority", "severity", "urgency"], "priority", ["low", "normal", "high", "urgent"]),
               amount=(["resolution_hours", "handle_time", "time_to_close"], "resolution time in hours"),
               qty=(["reopen_count", "reopens", "touches"], "number of reopens")),
        G=dict(tables=[("escalations", "escalation"), ("followups", "followup"), ("interactions", "interaction")],
               date=(["escalated_on", "logged_on", "occurred_on"], "event date"),
               amount=(["minutes_spent", "effort_minutes", "duration_min"], "minutes spent"),
               kind=(["outcome", "event_kind", "kind"], "kind", ["reply", "escalation", "sla_breach", "survey"])),
        anti_kind="sla_breach",
    ),
}
DISTRACTOR_COLS = [("notes", "TEXT"), ("created_at", "TEXT"), ("updated_by", "TEXT"), ("external_ref", "TEXT"),
                   ("legacy_code", "TEXT"), ("sort_order", "INTEGER"), ("score", "REAL"), ("currency", "TEXT"),
                   ("is_archived", "INTEGER"), ("source_system", "TEXT")]
DISTRACTOR_TABLES = [
    ("audit_log", [("id", "INTEGER PRIMARY KEY"), ("entity", "TEXT"), ("row_ref", "INTEGER"), ("action", "TEXT"),
                   ("logged_at", "TEXT")]),
    ("tags", [("id", "INTEGER PRIMARY KEY"), ("label", "TEXT"), ("color", "TEXT")]),
    ("import_batches", [("id", "INTEGER PRIMARY KEY"), ("source", "TEXT"), ("imported_at", "TEXT"),
                        ("row_count", "INTEGER")]),
]
VARIANTS_PER_DOMAIN = 6
# variant index -> split; every split sees every domain, never the same family
VARIANT_SPLIT = {0: "train", 1: "train", 2: "train", 3: "pilot", 4: "val", 5: "sealed"}


@dataclasses.dataclass(frozen=True)
class Family:
    """One schema family: a domain under one naming variant."""

    domain: str
    variant: int
    tables: dict  # role -> table name
    singular: dict  # role -> singular noun (snake case)
    cols: dict  # (role, semantic) -> column name
    distractors: dict  # role -> [(col, type)]
    extra_table: tuple | None
    col_order: dict  # role -> [column names in DDL order]

    @property
    def name(self) -> str:
        return f"{self.domain}/v{self.variant}"

    @property
    def spec(self) -> dict:
        return DOMAINS[self.domain]

    def c(self, role: str, sem: str) -> str:
        return self.cols[(role, sem)]

    def noun(self, role: str, plural: bool = False) -> str:
        return (self.tables[role] if plural else self.singular[role]).replace("_", " ")

    def phrase(self, role: str, sem: str) -> str:
        return self.spec[role][sem][1]

    def values(self, role: str, sem: str) -> list:
        return self.spec[role][sem][2]

    def ddl(self) -> str:
        types = {"id": "INTEGER PRIMARY KEY", "name": "TEXT NOT NULL", "seg": "TEXT", "cat": "TEXT NOT NULL",
                 "e_id": "INTEGER", "d_id": "INTEGER NOT NULL", "date": "TEXT NOT NULL", "status": "TEXT NOT NULL",
                 "amount": "REAL", "qty": "INTEGER NOT NULL", "f_id": "INTEGER", "kind": "TEXT"}
        fks = {("F", "e_id"): "E", ("F", "d_id"): "D", ("G", "f_id"): "F"}
        out = []
        for role in ("E", "D", "F", "G"):
            sem_of = {v: k[1] for k, v in self.cols.items() if k[0] == role}
            dtype = dict(self.distractors[role])
            lines = []
            for col in self.col_order[role]:
                lines.append(f"  {col} {types[sem_of[col]] if col in sem_of else dtype[col]}")
            for (r, sem), target in fks.items():
                if r == role:
                    lines.append(f"  FOREIGN KEY ({self.c(role, sem)}) REFERENCES {self.tables[target]}(id)")
            out.append(f"CREATE TABLE {self.tables[role]} (\n" + ",\n".join(lines) + "\n);")
        if self.extra_table:
            tname, cols = self.extra_table
            out.append(f"CREATE TABLE {tname} (\n" + ",\n".join(f"  {c} {t}" for c, t in cols) + "\n);")
        return "\n\n".join(out)

    def schema_hash(self) -> str:
        return sha(normalize_schema(self.ddl()))


def normalize_schema(ddl: str) -> str:
    stmts = [re.sub(r"\s+", " ", s.strip().lower()) for s in ddl.split(";") if s.strip()]
    return ";".join(sorted(stmts))


ROLE_SEMS = {"E": ["name", "seg"], "D": ["name", "cat"], "F": ["e_id", "d_id", "date", "status", "amount", "qty"],
             "G": ["f_id", "date", "amount", "kind"]}


def make_family(domain: str, variant: int, seed: int = 0) -> Family:
    spec = DOMAINS[domain]
    r = rng_for("family", seed, domain, variant)
    # each variant takes a distinct combination of table names (variant index walks a seeded permutation)
    combos = list(itertools.product(range(3), repeat=4))
    rng_for("family-combos", seed, domain).shuffle(combos)
    pick = combos[variant]
    tables, singular = {}, {}
    for role, i in zip("EDFG", pick):
        tables[role], singular[role] = spec[role]["tables"][i]
    cols = {}
    for role in "EDFG":
        cols[(role, "id")] = "id"
        for sem in ROLE_SEMS[role]:
            if sem == "e_id":
                cols[(role, sem)] = f"{singular['E']}_id"
            elif sem == "d_id":
                cols[(role, sem)] = f"{singular['D']}_id"
            elif sem == "f_id":
                cols[(role, sem)] = f"{singular['F']}_id"
            elif sem == "name":
                cols[(role, sem)] = r.choice(spec[role]["name"])
            else:
                cols[(role, sem)] = r.choice(spec[role][sem][0])
    distractors, col_order = {}, {}
    for role in "EDFG":
        used = {v for k, v in cols.items() if k[0] == role}
        pool = [d for d in DISTRACTOR_COLS if d[0] not in used]
        distractors[role] = r.sample(pool, r.randint(1, 3))
        sem_cols = [cols[(role, s)] for s in ROLE_SEMS[role]]
        body = sem_cols + [d[0] for d in distractors[role]]
        r.shuffle(body)
        col_order[role] = ["id"] + body
    extra = r.choice(DISTRACTOR_TABLES) if r.random() < 0.5 else None
    if extra and extra[0] in tables.values():
        extra = None
    return Family(domain, variant, tables, singular, cols, distractors, extra, col_order)


def all_families(seed: int = 0) -> list[Family]:
    return [make_family(d, v, seed) for d in DOMAINS for v in range(VARIANTS_PER_DOMAIN)]


# =====================================================================================================================
# predicates over one fact row (aliases e, d, f) and over one event row (alias g)


def _d(x: _dt.date) -> str:
    return x.isoformat()


def _date(s: str) -> _dt.date:
    return _dt.date.fromisoformat(s)


@dataclasses.dataclass(frozen=True)
class Pred:
    key: str  # cat_eq | seg_eq | date_range | status_eq | status_ne | amount_gt | qty_ge | g_date_range | g_amount_gt
    p: tuple  # parameters

    def needs(self) -> str:
        return {"cat_eq": "d", "seg_eq": "e", "g_date_range": "g", "g_amount_gt": "g"}.get(self.key, "f")

    def sql(self, fam: Family, a: dict | None = None, mutate: str | None = None) -> str:
        a = a or {}
        e, d, f, g = a.get("e", "e"), a.get("d", "d"), a.get("f", "f"), a.get("g", "g")
        k, p = self.key, self.p
        if k == "cat_eq":
            return f"{d}.{fam.c('D', 'cat')} = '{p[0]}'"
        if k == "seg_eq":
            return f"{e}.{fam.c('E', 'seg')} = '{p[0]}'"
        if k in ("date_range", "g_date_range"):
            col = f"{f}.{fam.c('F', 'date')}" if k == "date_range" else f"{g}.{fam.c('G', 'date')}"
            if mutate == "boundary":
                return f"{col} >= '{p[0]}' AND {col} < '{p[1]}'"
            return f"{col} BETWEEN '{p[0]}' AND '{p[1]}'"
        if k == "status_eq":
            return f"{f}.{fam.c('F', 'status')} = '{p[0]}'"
        if k == "status_ne":
            return f"{f}.{fam.c('F', 'status')} <> '{p[0]}'"
        if k in ("amount_gt", "g_amount_gt"):
            col = f"{f}.{fam.c('F', 'amount')}" if k == "amount_gt" else f"{g}.{fam.c('G', 'amount')}"
            return f"{col} {'>=' if mutate == 'boundary' else '>'} {p[0]}"
        if k == "qty_ge":
            return f"{f}.{fam.c('F', 'qty')} {'>' if mutate == 'boundary' else '>='} {p[0]}"
        raise KeyError(k)

    def py(self, ctx: dict) -> bool:
        k, p = self.key, self.p
        if k == "cat_eq":
            return ctx["d"]["cat"] == p[0]
        if k == "seg_eq":
            return ctx["e"] is not None and ctx["e"]["seg"] == p[0]
        if k == "date_range":
            return p[0] <= ctx["f"]["date"] <= p[1]
        if k == "g_date_range":
            return p[0] <= ctx["g"]["date"] <= p[1]
        if k == "status_eq":
            return ctx["f"]["status"] == p[0]
        if k == "status_ne":
            return ctx["f"]["status"] != p[0]
        if k == "amount_gt":
            v = ctx["f"]["amount"]
            return v is not None and v > p[0]
        if k == "g_amount_gt":
            v = ctx["g"]["amount"]
            return v is not None and v > p[0]
        if k == "qty_ge":
            return ctx["f"]["qty"] >= p[0]
        raise KeyError(k)

    def phrase(self, fam: Family) -> str:
        k, p = self.key, self.p
        if k == "cat_eq":
            return f"for a {fam.noun('D')} in the '{p[0]}' {fam.phrase('D', 'cat')}"
        if k == "seg_eq":
            return f"from a {fam.noun('E')} whose {fam.phrase('E', 'seg')} is '{p[0]}'"
        if k == "date_range":
            return f"with a {fam.phrase('F', 'date')} between {p[0]} and {p[1]} (both inclusive)"
        if k == "g_date_range":
            return f"dated between {p[0]} and {p[1]} (both inclusive)"
        if k == "status_eq":
            return f"with {fam.phrase('F', 'status')} '{p[0]}'"
        if k == "status_ne":
            return f"whose {fam.phrase('F', 'status')} is not '{p[0]}'"
        if k == "amount_gt":
            return f"with a {fam.phrase('F', 'amount')} strictly greater than {p[0]}"
        if k == "g_amount_gt":
            return f"with an amount strictly greater than {p[0]}"
        if k == "qty_ge":
            return f"with a {fam.phrase('F', 'qty')} of at least {p[0]}"
        raise KeyError(k)

    def has_boundary(self) -> bool:
        return self.key in ("date_range", "g_date_range", "amount_gt", "g_amount_gt", "qty_ge")


def _join(phrases: list[str]) -> str:
    phrases = [p for p in phrases if p]
    if len(phrases) <= 1:
        return "".join(phrases)
    return ", ".join(phrases[:-1]) + " and " + phrases[-1]


def fix_articles(text: str) -> str:
    """'a order' -> 'an order', 'a hourly rate' -> 'an hourly rate'."""
    return re.sub(r"\b([Aa]) (?=[aeioAEIO]|hourly\b)", lambda m: m.group(1) + "n ", text)


def _where(conds: list[str]) -> str:
    conds = [c for c in conds if c]
    return (" WHERE " + " AND ".join(conds)) if conds else ""


def sample_pred(key: str, fam: Family, r: random.Random) -> Pred:
    if key == "cat_eq":
        return Pred(key, (r.choice(fam.values("D", "cat")),))
    if key == "seg_eq":
        return Pred(key, (r.choice(fam.values("E", "seg")),))
    if key in ("date_range", "g_date_range"):
        span = (DATE_MAX - DATE_MIN).days
        lo = DATE_MIN + _dt.timedelta(days=r.randrange(0, span - 200))
        hi = lo + _dt.timedelta(days=r.randrange(45, 200))
        return Pred(key, (_d(lo), _d(hi)))
    if key in ("status_eq", "status_ne"):
        return Pred(key, (r.choice(fam.values("F", "status")),))
    if key in ("amount_gt", "g_amount_gt"):
        return Pred(key, (r.choice([25, 40, 50, 60, 75, 90, 100, 120]),))
    if key == "qty_ge":
        return Pred(key, (r.randint(2, 6),))
    raise KeyError(key)


# =====================================================================================================================
# data access for the Python evaluator


class DB:
    """Semantic rows of one fixture: E, D, F, G lists of dicts keyed by semantic names."""

    def __init__(self, rows: dict):
        self.E, self.D, self.F, self.G = rows["E"], rows["D"], rows["F"], rows["G"]
        self.E_by = {x["id"]: x for x in self.E}
        self.D_by = {x["id"]: x for x in self.D}
        self.F_by = {x["id"]: x for x in self.F}

    def fact_ctx(self, f: dict) -> dict:
        return {"f": f, "e": self.E_by.get(f["e_id"]) if f["e_id"] is not None else None, "d": self.D_by[f["d_id"]]}

    def facts(self, preds: Sequence[Pred], need_e: bool = True) -> Iterable[dict]:
        """Contexts of the facts that pass every predicate (and join to an entity when ``need_e``)."""
        for f in self.F:
            ctx = self.fact_ctx(f)
            if need_e and ctx["e"] is None:
                continue
            if all(pr.py(ctx) for pr in preds):
                yield ctx


def _avg(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _sum(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) if xs else None


# =====================================================================================================================
# plan templates

FACT_PREDS = ["cat_eq", "seg_eq", "date_range", "status_eq", "amount_gt", "qty_ge"]


@dataclasses.dataclass
class Plan:
    template: str
    tier: int
    knobs: dict  # composition knobs (no concrete values)
    params: dict  # concrete values (preds, thresholds...)

    @property
    def composition(self) -> str:
        return self.template + "|" + "|".join(f"{k}={_knob_str(v)}" for k, v in sorted(self.knobs.items()))


def _knob_str(v):
    return "+".join(v) if isinstance(v, (list, tuple)) else str(v)


class Template:
    name: str
    tier: int

    def compositions(self) -> list[dict]:
        raise NotImplementedError

    def sample(self, knobs: dict, fam: Family, r: random.Random) -> Plan:
        raise NotImplementedError

    def sql(self, plan: Plan, fam: Family, mutation: str | None = None) -> str:
        raise NotImplementedError

    def mutations(self, plan: Plan) -> list[str]:
        raise NotImplementedError

    def py(self, plan: Plan, db: DB) -> list[tuple]:
        raise NotImplementedError

    def question(self, plan: Plan, fam: Family) -> str:
        raise NotImplementedError

    # helpers -------------------------------------------------------------------------------------------------------
    @staticmethod
    def preds(plan: Plan) -> list[Pred]:
        return [Pred(k, tuple(v)) for k, v in plan.params["preds"]]

    @staticmethod
    def _sample_preds(keys, fam, r):
        return [(k, list(sample_pred(k, fam, r).p)) for k in keys]

    @staticmethod
    def pred_sql(preds, fam, mutation, a=None):
        """Predicate SQL list, applying ``drop:<key>`` and ``boundary:<key>`` mutations."""
        out = []
        for pr in preds:
            if mutation == f"drop:{pr.key}":
                continue
            out.append(pr.sql(fam, a, "boundary" if mutation == f"boundary:{pr.key}" else None))
        return out

    @staticmethod
    def pred_mutations(preds) -> list[str]:
        ms = [f"drop:{p.key}" for p in preds]
        ms += [f"boundary:{p.key}" for p in preds if p.has_boundary()]
        return ms


def _who(fam: Family, preds: list[Pred]) -> tuple[str, str]:
    """Entity noun phrase carrying any segment filter, and the remaining fact predicates as a phrase."""
    seg = [p for p in preds if p.key == "seg_eq"]
    who = fam.noun("E", True) + (f" whose {fam.phrase('E', 'seg')} is '{seg[0].p[0]}'" if seg else "")
    return who, _join([p.phrase(fam) for p in preds if p.key != "seg_eq"])


def _subsets(items, sizes):
    return [list(c) for n in sizes for c in itertools.combinations(items, n)]


# ---------------------------------------------------------------------------------------------------------- tier 1
class T1EntityNames(Template):
    """Names of entities with at least one fact passing a compound filter (3-table join, DISTINCT)."""

    name, tier = "t1_entity_names", 1

    def compositions(self):
        return [dict(preds=ps, ordered=o) for ps in _subsets(FACT_PREDS, (2, 3)) for o in (0, 1)]

    def sample(self, knobs, fam, r):
        return Plan(self.name, self.tier, knobs, dict(preds=self._sample_preds(knobs["preds"], fam, r)))

    def sql(self, plan, fam, mutation=None):
        E, D, F = fam.tables["E"], fam.tables["D"], fam.tables["F"]
        c = fam.c
        join_e = f"e.id = f.{c('F', 'e_id')}" if mutation != "wrong_join" else f"e.id = f.{c('F', 'd_id')}"
        sel = "SELECT e.name" if mutation == "no_distinct" else "SELECT DISTINCT e.name"
        sel = sel.replace("e.name", f"e.{c('E', 'name')}")
        s = (f"{sel} FROM {F} f JOIN {E} e ON {join_e} JOIN {D} d ON d.id = f.{c('F', 'd_id')}"
             + _where(self.pred_sql(self.preds(plan), fam, mutation)))
        if plan.knobs["ordered"]:
            s += f" ORDER BY e.{c('E', 'name')}"
        return s

    def mutations(self, plan):
        return ["no_distinct", "wrong_join"] + self.pred_mutations(self.preds(plan))

    def py(self, plan, db):
        names = {ctx["e"]["name"] for ctx in db.facts(self.preds(plan))}
        return [(n,) for n in sorted(names)]

    def question(self, plan, fam):
        who, rest = _who(fam, self.preds(plan))
        q = f"List the names of {who} that have at least one {fam.noun('F')}" + (f" {rest}" if rest else "") + \
            ". Return each name once"
        return q + (", sorted alphabetically." if plan.knobs["ordered"] else ".")


class T1FactRows(Template):
    """Fact rows with their entity and dimension names; optionally keeping facts with no entity (LEFT JOIN)."""

    name, tier = "t1_fact_rows", 1
    PREDS = ["cat_eq", "date_range", "status_eq", "status_ne", "amount_gt", "qty_ge"]

    def compositions(self):
        out = []
        for ps in _subsets(self.PREDS, (1, 2)):
            if "status_eq" in ps and "status_ne" in ps:
                continue
            for left in (0, 1):
                out.append(dict(preds=ps, left=left))
        return out

    def sample(self, knobs, fam, r):
        preds = self._sample_preds(knobs["preds"], fam, r)
        return Plan(self.name, self.tier, knobs, dict(preds=preds))

    def sql(self, plan, fam, mutation=None):
        E, D, F = fam.tables["E"], fam.tables["D"], fam.tables["F"]
        c = fam.c
        left = plan.knobs["left"] and mutation != "inner_join"
        if not plan.knobs["left"] and mutation == "left_join":
            left = True
        jd = f"JOIN {D} d ON d.id = f.{c('F', 'd_id')}" if mutation != "wrong_join" else \
            f"JOIN {D} d ON d.id = f.{c('F', 'e_id')}"
        s = (f"SELECT f.id, e.{c('E', 'name')}, d.{c('D', 'name')}, f.{c('F', 'date')}, f.{c('F', 'amount')} "
             f"FROM {F} f {'LEFT JOIN' if left else 'JOIN'} {E} e ON e.id = f.{c('F', 'e_id')} {jd}"
             + _where(self.pred_sql(self.preds(plan), fam, mutation))
             + f" ORDER BY f.{c('F', 'date')}, f.id")
        return s

    def mutations(self, plan):
        return ["inner_join" if plan.knobs["left"] else "left_join", "wrong_join"] + \
            self.pred_mutations(self.preds(plan))

    def py(self, plan, db):
        rows = []
        for f in db.F:
            ctx = db.fact_ctx(f)
            if ctx["e"] is None and not plan.knobs["left"]:
                continue
            if all(p.py(ctx) for p in self.preds(plan)):
                rows.append((f["date"], f["id"], (f["id"], ctx["e"]["name"] if ctx["e"] else None, ctx["d"]["name"],
                                                  f["date"], f["amount"])))
        return [x[2] for x in sorted(rows, key=lambda x: (x[0], x[1]))]

    def question(self, plan, fam):
        F = fam.noun("F")
        q = (f"List every {F} {_join([p.phrase(fam) for p in self.preds(plan)])}. Return the {F} id, the "
             f"{fam.noun('E')} name, the {fam.noun('D')} name, the {fam.phrase('F', 'date')} and the "
             f"{fam.phrase('F', 'amount')}, ordered by {fam.phrase('F', 'date')} and then by {F} id.")
        if plan.knobs["left"]:
            q += f" Include {fam.noun('F', True)} that have no {fam.noun('E')}, with a NULL name."
        else:
            q += f" Skip {fam.noun('F', True)} that have no {fam.noun('E')}."
        return q


class T1EventEntities(Template):
    """Entities with an event of a given kind on one of their facts (G -> F -> E, 3-hop join)."""

    name, tier = "t1_event_entities", 1
    PREDS = ["status_eq", "date_range", "g_date_range", "g_amount_gt", "qty_ge"]

    def compositions(self):
        return [dict(preds=ps, ordered=o) for ps in _subsets(self.PREDS, (1, 2)) for o in (0, 1)]

    def sample(self, knobs, fam, r):
        return Plan(self.name, self.tier, knobs, dict(preds=self._sample_preds(knobs["preds"], fam, r),
                                                      kind=r.choice(fam.values("G", "kind"))))

    def sql(self, plan, fam, mutation=None):
        E, F, G = fam.tables["E"], fam.tables["F"], fam.tables["G"]
        c = fam.c
        jg = f"g.{c('G', 'f_id')} = f.id" if mutation != "wrong_join" else f"g.{c('G', 'f_id')} = e.id"
        conds = [] if mutation == "drop:kind" else [f"g.{c('G', 'kind')} = '{plan.params['kind']}'"]
        conds += self.pred_sql(self.preds(plan), fam, mutation)
        sel = "SELECT" if mutation == "no_distinct" else "SELECT DISTINCT"
        s = (f"{sel} e.{c('E', 'name')} FROM {E} e JOIN {F} f ON f.{c('F', 'e_id')} = e.id JOIN {G} g ON {jg}"
             + _where(conds))
        if plan.knobs["ordered"]:
            s += f" ORDER BY e.{c('E', 'name')}"
        return s

    def mutations(self, plan):
        return ["no_distinct", "wrong_join", "drop:kind"] + self.pred_mutations(self.preds(plan))

    def py(self, plan, db):
        names = set()
        for g in db.G:
            if g["kind"] != plan.params["kind"] or g["f_id"] not in db.F_by:
                continue
            ctx = db.fact_ctx(db.F_by[g["f_id"]])
            if ctx["e"] is None:
                continue
            ctx["g"] = g
            if all(p.py(ctx) for p in self.preds(plan)):
                names.add(ctx["e"]["name"])
        return [(n,) for n in sorted(names)]

    def question(self, plan, fam):
        fp = [p.phrase(fam) for p in self.preds(plan) if p.needs() != "g"]
        gp = [p.phrase(fam) for p in self.preds(plan) if p.needs() == "g"]
        q = (f"List the names of {fam.noun('E', True)} that have at least one {fam.noun('G')} with "
             f"{fam.phrase('G', 'kind')} '{plan.params['kind']}'" + (f" {_join(gp)}" if gp else "")
             + f", recorded against one of their {fam.noun('F', True)}" + (f" {_join(fp)}" if fp else "")
             + ". Return each name once")
        return q + (", sorted alphabetically." if plan.knobs["ordered"] else ".")


# ---------------------------------------------------------------------------------------------------------- tier 2
class T2DistinctPerGroup(Template):
    """Per group: number of distinct entities with a qualifying fact, HAVING a minimum."""

    name, tier = "t2_distinct_per_group", 2
    PREDS = ["date_range", "status_eq", "amount_gt", "qty_ge"]

    def compositions(self):
        return [dict(group=g, preds=ps) for g in ("cat", "seg") for ps in _subsets(self.PREDS, (1, 2))]

    def sample(self, knobs, fam, r):
        return Plan(self.name, self.tier, knobs, dict(preds=self._sample_preds(knobs["preds"], fam, r),
                                                      k=r.choice([2, 2, 3])))

    def sql(self, plan, fam, mutation=None):
        E, D, F = fam.tables["E"], fam.tables["D"], fam.tables["F"]
        c = fam.c
        k = plan.params["k"]
        conds = self.pred_sql(self.preds(plan), fam, mutation)
        if plan.knobs["group"] == "cat":
            key = f"d.{c('D', 'cat')}"
            cnt = f"COUNT(DISTINCT f.{c('F', 'e_id')})"
            frm = f"FROM {F} f JOIN {D} d ON d.id = f.{c('F', 'd_id')}"
        else:
            key = f"e.{c('E', 'seg')}"
            cnt = "COUNT(DISTINCT e.id)"
            frm = f"FROM {F} f JOIN {E} e ON e.id = f.{c('F', 'e_id')}"
            if mutation != "keep_null_group":
                conds = [f"{key} IS NOT NULL"] + conds
        if mutation == "count_star":
            cnt = "COUNT(*)"
        having = "" if mutation == "drop_having" else f" HAVING {cnt} >= {k}"
        return f"SELECT {key}, {cnt} {frm}{_where(conds)} GROUP BY {key}{having} ORDER BY {cnt} DESC, {key}"

    def mutations(self, plan):
        ms = ["count_star", "drop_having"] + self.pred_mutations(self.preds(plan))
        return ms + (["keep_null_group"] if plan.knobs["group"] == "seg" else [])

    def py(self, plan, db):
        groups: dict = {}
        for ctx in db.facts(self.preds(plan)):
            key = ctx["d"]["cat"] if plan.knobs["group"] == "cat" else ctx["e"]["seg"]
            if key is None:
                continue
            groups.setdefault(key, set()).add(ctx["e"]["id"])
        rows = [(k, len(v)) for k, v in groups.items() if len(v) >= plan.params["k"]]
        return sorted(rows, key=lambda x: (-x[1], x[0]))

    def question(self, plan, fam):
        E = fam.noun("E", True)
        if plan.knobs["group"] == "cat":
            g = f"{fam.noun('D')} {fam.phrase('D', 'cat')}"
            lead = f"For each {g}, count the distinct {E} that have at least one {fam.noun('F')} for a {fam.noun('D')} in it"
            skip = f" (ignore {fam.noun('F', True)} with no {fam.noun('E')})"
        else:
            g = f"{fam.noun('E')} {fam.phrase('E', 'seg')}"
            lead = f"For each {g}, count the distinct {E} in it that have at least one {fam.noun('F')}"
            skip = f" (skip {E} whose {fam.phrase('E', 'seg')} is missing)"
        return (f"{lead} {_join([p.phrase(fam) for p in self.preds(plan)])}{skip}. Keep only groups with at least "
                f"{plan.params['k']} such {E}. Return the {fam.phrase('D', 'cat') if plan.knobs['group'] == 'cat' else fam.phrase('E', 'seg')} "
                f"and the count, ordered by the count descending and then by the group value ascending.")


class T2EntityAggregate(Template):
    """Per-entity SUM/COUNT/AVG/MAX over qualifying facts with a HAVING threshold."""

    name, tier = "t2_entity_aggregate", 2
    PREDS = ["cat_eq", "date_range", "status_eq", "status_ne", "qty_ge"]

    def compositions(self):
        out = []
        for agg in ("sum", "count", "avg", "max"):
            for ps in _subsets(self.PREDS, (0, 1, 2)):
                if "status_eq" in ps and "status_ne" in ps:
                    continue
                out.append(dict(agg=agg, preds=ps))
        return out

    def sample(self, knobs, fam, r):
        t = {"sum": [100, 150, 200, 250, 300], "count": [2, 3], "avg": [50, 70, 90, 110],
             "max": [90, 120, 150, 170]}[knobs["agg"]]
        return Plan(self.name, self.tier, knobs, dict(preds=self._sample_preds(knobs["preds"], fam, r),
                                                      t=r.choice(t)))

    def _agg(self, plan, fam, mutation):
        a = f"f.{fam.c('F', 'amount')}"
        agg = plan.knobs["agg"]
        if agg == "sum":
            return f"SUM({a})"
        if agg == "count":
            return f"COUNT(DISTINCT f.{fam.c('F', 'd_id')})" if mutation == "count_distinct_dim" else "COUNT(*)"
        if agg == "avg":
            return f"AVG(COALESCE({a}, 0))" if mutation == "avg_coalesce" else f"AVG({a})"
        return f"MAX({a})"

    def sql(self, plan, fam, mutation=None):
        E, D, F = fam.tables["E"], fam.tables["D"], fam.tables["F"]
        c = fam.c
        agg = self._agg(plan, fam, mutation)
        cmp = ">=" if plan.knobs["agg"] == "count" else ">"
        conds = self.pred_sql(self.preds(plan), fam, mutation)
        having = f" HAVING {agg} {cmp} {plan.params['t']}"
        if mutation == "row_filter":
            conds.append(f"f.{c('F', 'amount')} > {plan.params['t']}")
            having = ""
        need_d = any(p.key == "cat_eq" for p in self.preds(plan))
        jd = f" JOIN {D} d ON d.id = f.{c('F', 'd_id')}" if need_d else ""
        return (f"SELECT e.{c('E', 'name')}, {agg} FROM {E} e JOIN {F} f ON f.{c('F', 'e_id')} = e.id{jd}"
                f"{_where(conds)} GROUP BY e.id, e.{c('E', 'name')}{having} ORDER BY {agg} DESC, e.{c('E', 'name')}")

    def mutations(self, plan):
        agg = plan.knobs["agg"]
        ms = self.pred_mutations(self.preds(plan))
        if agg in ("sum", "avg"):
            ms.append("row_filter")
        if agg == "avg":
            ms.append("avg_coalesce")
        if agg == "count":
            ms.append("count_distinct_dim")
        return ms

    def py(self, plan, db):
        groups: dict = {}
        for ctx in db.facts(self.preds(plan)):
            groups.setdefault(ctx["e"]["id"], []).append(ctx["f"]["amount"])
        rows = []
        for eid, amounts in groups.items():
            agg = plan.knobs["agg"]
            v = {"sum": _sum, "avg": _avg, "count": len,
                 "max": lambda xs: max([x for x in xs if x is not None], default=None)}[agg](amounts)
            if v is None:
                continue
            if (v >= plan.params["t"]) if agg == "count" else (v > plan.params["t"]):
                rows.append((db.E_by[eid]["name"], v))
        return sorted(rows, key=lambda x: (-x[1], x[0]))

    def question(self, plan, fam):
        Fp, amt = fam.noun("F", True), fam.phrase("F", "amount")
        agg = plan.knobs["agg"]
        what = {"sum": f"total {amt}", "count": "number", "avg": f"average {amt} (ignoring missing values)",
                "max": f"highest {amt}"}[agg]
        cmp = "at least" if agg == "count" else "strictly greater than"
        pp = _join([p.phrase(fam) for p in self.preds(plan)])
        return (f"For each {fam.noun('E')}, compute the {what} {'of' if agg == 'count' else 'over'} their {Fp}"
                + (f" {pp}" if pp else "")
                + f". Keep only {fam.noun('E', True)} for which this value is {cmp} {plan.params['t']}. Return the "
                f"{fam.noun('E')} name and the value, ordered by the value descending and then by name ascending.")


class T2Ratio(Template):
    """Per group: share of facts with a status (float ratio; integer division is the classic trap)."""

    name, tier = "t2_ratio", 2
    PREDS = ["date_range", "amount_gt", "qty_ge"]

    def compositions(self):
        return [dict(group=g, preds=ps, m=m) for g in ("cat", "seg") for ps in _subsets(self.PREDS, (0, 1, 2))
                for m in ("2", "4")]

    def sample(self, knobs, fam, r):
        return Plan(self.name, self.tier, knobs, dict(preds=self._sample_preds(knobs["preds"], fam, r),
                                                      status=r.choice(fam.values("F", "status")),
                                                      m=int(knobs["m"])))

    def sql(self, plan, fam, mutation=None):
        E, D, F = fam.tables["E"], fam.tables["D"], fam.tables["F"]
        c = fam.c
        conds = self.pred_sql(self.preds(plan), fam, mutation)
        if plan.knobs["group"] == "cat":
            key, frm = f"d.{c('D', 'cat')}", f"FROM {F} f JOIN {D} d ON d.id = f.{c('F', 'd_id')}"
        else:
            key, frm = f"e.{c('E', 'seg')}", f"FROM {F} f JOIN {E} e ON e.id = f.{c('F', 'e_id')}"
            if mutation != "keep_null_group":
                conds = [f"{key} IS NOT NULL"] + conds
        hit = f"SUM(CASE WHEN f.{c('F', 'status')} = '{plan.params['status']}' THEN 1 ELSE 0 END)"
        share = f"{hit} / COUNT(*)" if mutation == "int_div" else f"1.0 * {hit} / COUNT(*)"
        having = "" if mutation == "drop_having" else f" HAVING COUNT(*) >= {plan.params['m']}"
        return f"SELECT {key}, {share} {frm}{_where(conds)} GROUP BY {key}{having} ORDER BY {key}"

    def mutations(self, plan):
        ms = ["int_div", "drop_having"] + self.pred_mutations(self.preds(plan))
        return ms + (["keep_null_group"] if plan.knobs["group"] == "seg" else [])

    def py(self, plan, db):
        groups: dict = {}
        for ctx in db.facts(self.preds(plan), need_e=plan.knobs["group"] == "seg"):
            key = ctx["d"]["cat"] if plan.knobs["group"] == "cat" else ctx["e"]["seg"]
            if key is None:
                continue
            groups.setdefault(key, []).append(ctx["f"]["status"] == plan.params["status"])
        rows = [(k, sum(v) / len(v)) for k, v in groups.items() if len(v) >= plan.params["m"]]
        return sorted(rows)

    def question(self, plan, fam):
        Fp = fam.noun("F", True)
        pp = _join([p.phrase(fam) for p in self.preds(plan)])
        pp = f" {pp}" if pp else ""
        if plan.knobs["group"] == "cat":
            g, gname = f"{fam.noun('D')} {fam.phrase('D', 'cat')}", fam.phrase("D", "cat")
            scope = f"consider all {Fp}{pp} for {fam.noun('D', True)} in it"
        else:
            g, gname = f"{fam.noun('E')} {fam.phrase('E', 'seg')}", fam.phrase("E", "seg")
            scope = (f"consider the {Fp}{pp} that belong to {fam.noun('E', True)} in it (skip {fam.noun('E', True)} "
                     f"whose {gname} is missing)")
        return (f"For each {g}, {scope}, and compute the fraction (a number between 0 and 1) of them whose "
                f"{fam.phrase('F', 'status')} is '{plan.params['status']}'. Only include groups with at least "
                f"{plan.params['m']} such {Fp} in total. Return the {gname} and the fraction, ordered by {gname}.")


class T2DistinctDims(Template):
    """Per entity: number of distinct dimensions over qualifying facts (duplicates make COUNT(*) wrong)."""

    name, tier = "t2_distinct_dims", 2
    PREDS = ["date_range", "status_eq", "status_ne", "amount_gt", "qty_ge"]

    def compositions(self):
        return [dict(preds=ps) for ps in _subsets(self.PREDS, (0, 1, 2)) if not ("status_eq" in ps and "status_ne" in ps)]

    def sample(self, knobs, fam, r):
        return Plan(self.name, self.tier, knobs, dict(preds=self._sample_preds(knobs["preds"], fam, r),
                                                      k=r.choice([2, 2, 3])))

    def sql(self, plan, fam, mutation=None):
        E, F = fam.tables["E"], fam.tables["F"]
        c = fam.c
        cnt = "COUNT(*)" if mutation == "count_star" else f"COUNT(DISTINCT f.{c('F', 'd_id')})"
        having = "" if mutation == "drop_having" else f" HAVING {cnt} >= {plan.params['k']}"
        return (f"SELECT e.{c('E', 'name')}, {cnt} FROM {E} e JOIN {F} f ON f.{c('F', 'e_id')} = e.id"
                f"{_where(self.pred_sql(self.preds(plan), fam, mutation))} GROUP BY e.id, e.{c('E', 'name')}"
                f"{having} ORDER BY {cnt} DESC, e.{c('E', 'name')}")

    def mutations(self, plan):
        return ["count_star", "drop_having"] + self.pred_mutations(self.preds(plan))

    def py(self, plan, db):
        groups: dict = {}
        for ctx in db.facts(self.preds(plan)):
            groups.setdefault(ctx["e"]["id"], set()).add(ctx["d"]["id"])
        rows = [(db.E_by[k]["name"], len(v)) for k, v in groups.items() if len(v) >= plan.params["k"]]
        return sorted(rows, key=lambda x: (-x[1], x[0]))

    def question(self, plan, fam):
        pp = _join([p.phrase(fam) for p in self.preds(plan)])
        return (f"For each {fam.noun('E')}, count how many different {fam.noun('D', True)} appear in their "
                f"{fam.noun('F', True)}" + (f" {pp}" if pp else "") + f". Keep only {fam.noun('E', True)} with at "
                f"least {plan.params['k']} different {fam.noun('D', True)}. Return the {fam.noun('E')} name and the "
                f"count, ordered by the count descending and then by name ascending.")


# ---------------------------------------------------------------------------------------------------------- tier 3
class T3EntitiesWithout(Template):
    """Entities with no qualifying fact (NOT EXISTS; NOT IN breaks on NULL foreign keys)."""

    name, tier = "t3_entities_without", 3
    PREDS = ["cat_eq", "date_range", "status_eq", "amount_gt", "qty_ge"]

    def compositions(self):
        return [dict(preds=ps, seg=s) for ps in _subsets(self.PREDS, (1, 2)) for s in (0, 1)]

    def sample(self, knobs, fam, r):
        return Plan(self.name, self.tier, knobs, dict(preds=self._sample_preds(knobs["preds"], fam, r),
                                                      seg=r.choice(fam.values("E", "seg")) if knobs["seg"] else None))

    def sql(self, plan, fam, mutation=None):
        E, D, F = fam.tables["E"], fam.tables["D"], fam.tables["F"]
        c = fam.c
        preds = self.preds(plan)
        need_d = any(p.key == "cat_eq" for p in preds)
        inner = self.pred_sql(preds, fam, mutation if mutation and mutation.startswith("boundary") else None)
        outer = [f"e.{c('E', 'seg')} = '{plan.params['seg']}'"] if plan.knobs["seg"] else []
        name = f"e.{c('E', 'name')}"
        jd = f" JOIN {D} d ON d.id = f.{c('F', 'd_id')}" if need_d else ""
        if mutation == "not_in":
            sub = f"SELECT f.{c('F', 'e_id')} FROM {F} f{jd}{_where(inner)}"
            return f"SELECT {name} FROM {E} e{_where(outer + [f'e.id NOT IN ({sub})'])} ORDER BY {name}"
        if mutation == "left_join_where":
            ljd = f" LEFT JOIN {D} d ON d.id = f.{c('F', 'd_id')}" if need_d else ""
            return (f"SELECT {name} FROM {E} e LEFT JOIN {F} f ON f.{c('F', 'e_id')} = e.id{ljd}"
                    f"{_where(outer + inner + ['f.id IS NULL'])} ORDER BY {name}")
        if mutation == "positive_not":
            return (f"SELECT DISTINCT {name} FROM {E} e JOIN {F} f ON f.{c('F', 'e_id')} = e.id{jd}"
                    f"{_where(outer + ['NOT (' + ' AND '.join(inner) + ')'])} ORDER BY {name}")
        if mutation == "drop_inner":
            inner = []
        corr = f"f.{c('F', 'e_id')} = e.id"
        sub = f"SELECT 1 FROM {F} f{jd}{_where([corr] + inner)}"
        return f"SELECT {name} FROM {E} e{_where(outer + [f'NOT EXISTS ({sub})'])} ORDER BY {name}"

    def mutations(self, plan):
        return ["not_in", "left_join_where", "positive_not", "drop_inner"] + \
            [f"boundary:{p.key}" for p in self.preds(plan) if p.has_boundary()]

    def py(self, plan, db):
        has = {ctx["e"]["id"] for ctx in db.facts(self.preds(plan))}
        rows = [e["name"] for e in db.E if e["id"] not in has
                and (not plan.knobs["seg"] or e["seg"] == plan.params["seg"])]
        return [(n,) for n in sorted(rows)]

    def question(self, plan, fam):
        who = fam.noun("E", True)
        if plan.knobs["seg"]:
            who += f" whose {fam.phrase('E', 'seg')} is '{plan.params['seg']}'"
        return (f"List the names of {who} that have no {fam.noun('F')} "
                f"{_join([p.phrase(fam) for p in self.preds(plan)])}. Sort the names alphabetically.")


class T3DimsNeverSeg(Template):
    """Dimensions never used by an entity of a given segment (anti-join through two joins)."""

    name, tier = "t3_dims_never_seg", 3
    PREDS = ["date_range", "status_eq", "amount_gt", "qty_ge"]

    def compositions(self):
        return [dict(preds=ps, cat=x) for ps in _subsets(self.PREDS, (0, 1, 2)) for x in (0, 1)]

    def sample(self, knobs, fam, r):
        return Plan(self.name, self.tier, knobs, dict(preds=self._sample_preds(knobs["preds"], fam, r),
                                                      seg=r.choice(fam.values("E", "seg")),
                                                      cat=r.choice(fam.values("D", "cat")) if knobs["cat"] else None))

    def sql(self, plan, fam, mutation=None):
        E, D, F = fam.tables["E"], fam.tables["D"], fam.tables["F"]
        c = fam.c
        seg = f"e.{c('E', 'seg')} = '{plan.params['seg']}'"
        inner = self.pred_sql(self.preds(plan), fam, mutation if mutation and mutation.startswith("boundary") else None)
        outer = [f"d.{c('D', 'cat')} = '{plan.params['cat']}'"] if plan.knobs["cat"] and mutation != "drop_cat" else []
        name = f"d.{c('D', 'name')}"
        if mutation == "positive_other":
            return (f"SELECT DISTINCT {name} FROM {D} d JOIN {F} f ON f.{c('F', 'd_id')} = d.id JOIN {E} e ON "
                    f"e.id = f.{c('F', 'e_id')}{_where(outer + [seg.replace(' = ', ' <> ')] + inner)} ORDER BY {name}")
        if mutation == "left_join_where":
            return (f"SELECT {name} FROM {D} d LEFT JOIN {F} f ON f.{c('F', 'd_id')} = d.id LEFT JOIN {E} e ON "
                    f"e.id = f.{c('F', 'e_id')}{_where(outer + [seg] + inner + ['f.id IS NULL'])} ORDER BY {name}")
        conds = [f"f.{c('F', 'd_id')} = d.id"] + ([] if mutation == "drop_seg" else [seg]) + inner
        sub = f"SELECT 1 FROM {F} f JOIN {E} e ON e.id = f.{c('F', 'e_id')}{_where(conds)}"
        return f"SELECT {name} FROM {D} d{_where(outer + [f'NOT EXISTS ({sub})'])} ORDER BY {name}"

    def mutations(self, plan):
        return ["positive_other", "left_join_where", "drop_seg"] + (["drop_cat"] if plan.knobs["cat"] else []) + \
            [f"boundary:{p.key}" for p in self.preds(plan) if p.has_boundary()]

    def py(self, plan, db):
        used = {ctx["d"]["id"] for ctx in db.facts(self.preds(plan)) if ctx["e"]["seg"] == plan.params["seg"]}
        return [(n,) for n in sorted(d["name"] for d in db.D if d["id"] not in used
                                     and (not plan.knobs["cat"] or d["cat"] == plan.params["cat"]))]

    def question(self, plan, fam):
        pp = _join([p.phrase(fam) for p in self.preds(plan)])
        which = (f"{fam.noun('D', True)} in the '{plan.params['cat']}' {fam.phrase('D', 'cat')}" if plan.knobs["cat"]
                 else fam.noun("D", True))
        return (f"List the names of {which} that never appear in a {fam.noun('F')} of a "
                f"{fam.noun('E')} whose {fam.phrase('E', 'seg')} is '{plan.params['seg']}'"
                + (f" (only counting {fam.noun('F', True)} {pp})" if pp else "") + ". Sort the names alphabetically.")


class T3FactsWithoutEvent(Template):
    """Facts with no event of a given kind (NOT IN breaks on events with a NULL fact reference)."""

    name, tier = "t3_facts_without_event", 3
    PREDS = ["date_range", "status_eq", "cat_eq", "amount_gt"]

    def compositions(self):
        return [dict(preds=ps, gwin=w) for ps in _subsets(self.PREDS, (0, 1, 2)) for w in (0, 1)]

    def sample(self, knobs, fam, r):
        kind = fam.spec["anti_kind"] if r.random() < 0.5 else r.choice(fam.values("G", "kind"))
        gwin = list(sample_pred("g_date_range", fam, r).p) if knobs["gwin"] else None
        return Plan(self.name, self.tier, knobs, dict(preds=self._sample_preds(knobs["preds"], fam, r), kind=kind,
                                                      gwin=gwin))

    @staticmethod
    def _gwin(plan, fam, mutation=None):
        if not plan.knobs["gwin"] or mutation == "drop_gwin":
            return ""
        return " AND " + Pred("g_date_range", tuple(plan.params["gwin"])).sql(
            fam, mutate="boundary" if mutation == "boundary:gwin" else None)

    def sql(self, plan, fam, mutation=None):
        D, F, G = fam.tables["D"], fam.tables["F"], fam.tables["G"]
        c = fam.c
        need_d = any(p.key == "cat_eq" for p in self.preds(plan))
        jd = f" JOIN {D} d ON d.id = f.{c('F', 'd_id')}" if need_d else ""
        outer = self.pred_sql(self.preds(plan), fam, mutation)
        kind = f"g.{c('G', 'kind')} = '{plan.params['kind']}'" + self._gwin(plan, fam, mutation)
        sel = f"SELECT f.id, f.{c('F', 'date')} FROM {F} f{jd}"
        if mutation == "not_in":
            cond = f"f.id NOT IN (SELECT g.{c('G', 'f_id')} FROM {G} g WHERE {kind})"
        elif mutation == "exists_other":
            cond = f"EXISTS (SELECT 1 FROM {G} g WHERE g.{c('G', 'f_id')} = f.id AND {kind.replace(' = ', ' <> ', 1)})"
        elif mutation == "drop_kind":
            cond = f"NOT EXISTS (SELECT 1 FROM {G} g WHERE g.{c('G', 'f_id')} = f.id)"
        elif mutation == "left_join_where":
            sel = (f"SELECT f.id, f.{c('F', 'date')} FROM {F} f{jd} LEFT JOIN {G} g ON g.{c('G', 'f_id')} = f.id")
            cond = f"{kind} AND g.id IS NULL"
        else:
            cond = f"NOT EXISTS (SELECT 1 FROM {G} g WHERE g.{c('G', 'f_id')} = f.id AND {kind})"
        return f"{sel}{_where(outer + [cond])} ORDER BY f.id"

    def mutations(self, plan):
        ms = ["not_in", "exists_other", "drop_kind", "left_join_where"] + self.pred_mutations(self.preds(plan))
        return ms + (["drop_gwin", "boundary:gwin"] if plan.knobs["gwin"] else [])

    def py(self, plan, db):
        w = plan.params.get("gwin")
        hit = {g["f_id"] for g in db.G if g["kind"] == plan.params["kind"] and g["f_id"] is not None
               and (not w or w[0] <= g["date"] <= w[1])}
        rows = [(ctx["f"]["id"], ctx["f"]["date"]) for ctx in db.facts(self.preds(plan), need_e=False)
                if ctx["f"]["id"] not in hit]
        return sorted(rows)

    def question(self, plan, fam):
        pp = _join([p.phrase(fam) for p in self.preds(plan)])
        w = plan.params.get("gwin")
        when = f" dated between {w[0]} and {w[1]} (both inclusive)" if w else ""
        return (f"Find every {fam.noun('F')}" + (f" {pp}" if pp else "") + f" that has no {fam.noun('G')} with "
                f"{fam.phrase('G', 'kind')} '{plan.params['kind']}'{when}. Return the {fam.noun('F')} id and its "
                f"{fam.phrase('F', 'date')}, ordered by id.")


class T3ActiveWithoutEvent(Template):
    """Entities with a fact in a window but no event of a kind on ANY of their facts (correlation on the entity)."""

    name, tier = "t3_active_without_event", 3
    PREDS = ["date_range", "status_eq", "cat_eq", "qty_ge"]

    def compositions(self):
        return [dict(preds=ps, seg=x) for ps in _subsets(self.PREDS, (1, 2)) for x in (0, 1)]

    def sample(self, knobs, fam, r):
        kind = fam.spec["anti_kind"] if r.random() < 0.6 else r.choice(fam.values("G", "kind"))
        keys = knobs["preds"] + (["seg_eq"] if knobs["seg"] else [])
        return Plan(self.name, self.tier, knobs, dict(preds=self._sample_preds(keys, fam, r), kind=kind))

    def sql(self, plan, fam, mutation=None):
        E, D, F, G = fam.tables["E"], fam.tables["D"], fam.tables["F"], fam.tables["G"]
        c = fam.c
        need_d = any(p.key == "cat_eq" for p in self.preds(plan))
        jd = f" JOIN {D} d ON d.id = f.{c('F', 'd_id')}" if need_d else ""
        outer = self.pred_sql(self.preds(plan), fam, mutation)
        kind = f"g.{c('G', 'kind')} = '{plan.params['kind']}'"
        sub_from = f"{F} f2 JOIN {G} g ON g.{c('G', 'f_id')} = f2.id"
        if mutation == "wrong_correlation":
            anti = f"NOT EXISTS (SELECT 1 FROM {G} g WHERE g.{c('G', 'f_id')} = f.id AND {kind})"
        elif mutation == "not_in":
            anti = f"e.id NOT IN (SELECT f2.{c('F', 'e_id')} FROM {sub_from} WHERE {kind})"
        elif mutation == "drop_anti":
            anti = ""
        else:
            anti = f"NOT EXISTS (SELECT 1 FROM {sub_from} WHERE f2.{c('F', 'e_id')} = e.id AND {kind})"
        name = f"e.{c('E', 'name')}"
        return (f"SELECT DISTINCT {name} FROM {E} e JOIN {F} f ON f.{c('F', 'e_id')} = e.id{jd}"
                f"{_where(outer + [anti])} ORDER BY {name}")

    def mutations(self, plan):
        return ["wrong_correlation", "not_in", "drop_anti"] + self.pred_mutations(self.preds(plan))

    def py(self, plan, db):
        bad = set()
        for g in db.G:
            if g["kind"] == plan.params["kind"] and g["f_id"] in db.F_by and db.F_by[g["f_id"]]["e_id"] is not None:
                bad.add(db.F_by[g["f_id"]]["e_id"])
        names = {ctx["e"]["name"] for ctx in db.facts(self.preds(plan)) if ctx["e"]["id"] not in bad}
        return [(n,) for n in sorted(names)]

    def question(self, plan, fam):
        who, rest = _who(fam, self.preds(plan))
        return (f"List the names of {who} that have at least one {fam.noun('F')}" + (f" {rest}" if rest else "")
                + f", but have never had a {fam.noun('G')} with "
                f"{fam.phrase('G', 'kind')} '{plan.params['kind']}' on any of their {fam.noun('F', True)} (at any "
                f"time). Sort the names alphabetically.")


# ---------------------------------------------------------------------------------------------------------- tier 4
class T4TopKPerGroup(Template):
    """Top-k per group by a metric, ties broken by name (window / correlated ranking). Group by the dimension's category
    and rank entities, or by the entity's segment and rank dimensions."""

    name, tier = "t4_topk_per_group", 4
    METRICS = ("sum", "count", "avg", "max")

    def compositions(self):
        return [dict(group=g, metric=m, window=w, k=k) for g in ("cat", "seg") for m in self.METRICS
                for w in (0, 1) for k in ("1", "k")]

    def sample(self, knobs, fam, r):
        preds = self._sample_preds(["date_range"], fam, r) if knobs["window"] else []
        return Plan(self.name, self.tier, knobs, dict(preds=preds, k=1 if knobs["k"] == "1" else r.choice([2, 3])))

    def sql(self, plan, fam, mutation=None):
        E, D, F = fam.tables["E"], fam.tables["D"], fam.tables["F"]
        c = fam.c
        a = f"f.{c('F', 'amount')}"
        conds = self.pred_sql(self.preds(plan), fam, mutation)
        m = plan.knobs["metric"]
        if m != "count":
            conds = [f"{a} IS NOT NULL"] + conds
        metric = {"sum": f"SUM({a})", "count": "COUNT(*)", "avg": f"AVG({a})", "max": f"MAX({a})"}[m]
        if plan.knobs["group"] == "cat":
            grp, item, item_name = f"d.{c('D', 'cat')}", "e.id", f"e.{c('E', 'name')}"
        else:
            grp, item, item_name = f"e.{c('E', 'seg')}", "d.id", f"d.{c('D', 'name')}"
            conds = [f"{grp} IS NOT NULL"] + conds
        part = "" if mutation == "global_rank" else "PARTITION BY grp "
        order = "metric ASC, name" if mutation == "asc" else "metric DESC, name"
        fn = "RANK()" if mutation == "rank_no_tiebreak" else "ROW_NUMBER()"
        if mutation == "rank_no_tiebreak":
            order = "metric DESC"
        return (f"WITH totals AS (SELECT {grp} AS grp, {item_name} AS name, {metric} AS metric "
                f"FROM {F} f JOIN {E} e ON e.id = f.{c('F', 'e_id')} JOIN {D} d ON d.id = f.{c('F', 'd_id')}"
                f"{_where(conds)} GROUP BY {grp}, {item}, {item_name}), "
                f"ranked AS (SELECT grp, name, metric, {fn} OVER ({part}ORDER BY {order}) AS rn FROM totals) "
                f"SELECT grp, name, metric FROM ranked WHERE rn <= {plan.params['k']} ORDER BY grp, metric DESC, name")

    def mutations(self, plan):
        return ["global_rank", "asc", "rank_no_tiebreak"] + self.pred_mutations(self.preds(plan))

    def py(self, plan, db):
        m = plan.knobs["metric"]
        groups: dict = {}
        for ctx in db.facts(self.preds(plan)):
            if m != "count" and ctx["f"]["amount"] is None:
                continue
            if plan.knobs["group"] == "cat":
                key, name = (ctx["d"]["cat"], ctx["e"]["id"]), ctx["e"]["name"]
            else:
                if ctx["e"]["seg"] is None:
                    continue
                key, name = (ctx["e"]["seg"], ctx["d"]["id"]), ctx["d"]["name"]
            groups.setdefault(key, (name, []))[1].append(ctx["f"]["amount"])
        per: dict = {}
        for (grp, _), (name, xs) in groups.items():
            v = {"sum": sum, "count": len, "avg": lambda z: sum(z) / len(z), "max": max}[m](xs)
            per.setdefault(grp, []).append((name, v))
        rows = []
        for grp in sorted(per):
            ranked = sorted(per[grp], key=lambda x: (-x[1], x[0]))[: plan.params["k"]]
            rows += [(grp, n, v) for n, v in ranked]
        return rows

    def question(self, plan, fam):
        Fp, amt = fam.noun("F", True), fam.phrase("F", "amount")
        m = plan.knobs["metric"]
        metric = {"sum": f"total {amt}", "count": f"number of {Fp}", "avg": f"average {amt}",
                  "max": f"highest single {amt}"}[m]
        if m != "count":
            metric += f" (ignoring {Fp} with no {amt})"
        k = plan.params["k"]
        top = "the single top" if k == 1 else f"the top {k}"
        pp = _join([p.phrase(fam) for p in self.preds(plan)])
        if plan.knobs["group"] == "cat":
            gname = fam.phrase("D", "cat")
            g, item = f"{fam.noun('D')} {gname}", fam.noun("E", k != 1)
            scope = f"over {Fp} for {fam.noun('D', True)} in that {gname}"
            iname = fam.noun("E")
        else:
            gname = fam.phrase("E", "seg")
            g, item = f"{fam.noun('E')} {gname} (skip {fam.noun('E', True)} with no {gname})", fam.noun("D", k != 1)
            scope = f"over {Fp} placed by {fam.noun('E', True)} with that {gname}"
            iname = fam.noun("D")
        return (f"For each {g}, find {top} {item} by {metric} {scope}"
                + (f", counting only {Fp} {pp}" if pp else "")
                + f". Break ties by {iname} name (alphabetically first wins) and skip {Fp} with no "
                f"{fam.noun('E')}. Return the {gname}, the {iname} name and the value, "
                f"ordered by {gname}, then value descending, then name.")


class T4AboveGroupAvg(Template):
    """Facts whose amount exceeds the average amount of their group (correlated subquery / CTE)."""

    name, tier = "t4_above_group_avg", 4

    def compositions(self):
        return [dict(group=g, preds=ps, cmp=x) for g in ("cat", "seg") for x in ("above", "below")
                for ps in ([], ["status_eq"], ["qty_ge"], ["date_range"])]

    def sample(self, knobs, fam, r):
        return Plan(self.name, self.tier, knobs, dict(preds=self._sample_preds(knobs["preds"], fam, r)))

    def sql(self, plan, fam, mutation=None):
        E, D, F = fam.tables["E"], fam.tables["D"], fam.tables["F"]
        c = fam.c
        a = c("F", "amount")
        if plan.knobs["group"] == "cat":
            key, j1 = f"d.{c('D', 'cat')}", f"JOIN {D} d ON d.id = f.{c('F', 'd_id')}"
            j2, corr = f"JOIN {D} d2 ON d2.id = f2.{c('F', 'd_id')}", f"d2.{c('D', 'cat')} = d.{c('D', 'cat')}"
        else:
            key, j1 = f"e.{c('E', 'seg')}", f"JOIN {E} e ON e.id = f.{c('F', 'e_id')}"
            j2, corr = f"JOIN {E} e2 ON e2.id = f2.{c('F', 'e_id')}", f"e2.{c('E', 'seg')} = e.{c('E', 'seg')}"
        preds = self.preds(plan)
        outer = self.pred_sql(preds, fam, mutation)
        inner = [p.sql(fam, {"f": "f2"}) for p in preds if mutation != "avg_outer_only"]
        avg = f"AVG(COALESCE(f2.{a}, 0))" if mutation == "avg_coalesce" else f"AVG(f2.{a})"
        where_inner = inner if mutation == "global_avg" else [corr] + inner
        if mutation == "global_avg":
            j2 = ""
        cmp = (">" if plan.knobs["cmp"] == "above" else "<") + ("=" if mutation == "ge" else "")
        sub = f"SELECT {avg} FROM {F} f2 {j2}{_where(where_inner)}".replace("  ", " ")
        return (f"SELECT f.id, {key}, f.{a} FROM {F} f {j1}{_where(outer + [f'f.{a} {cmp} ({sub})'])} ORDER BY f.id")

    def mutations(self, plan):
        ms = ["global_avg", "avg_coalesce", "ge"]
        if plan.knobs["preds"]:
            ms.append("avg_outer_only")
        return ms

    def py(self, plan, db):
        key = (lambda ctx: ctx["d"]["cat"]) if plan.knobs["group"] == "cat" else \
            (lambda ctx: ctx["e"]["seg"] if ctx["e"] is not None else None)
        need_e = plan.knobs["group"] == "seg"
        ctxs = list(db.facts(self.preds(plan), need_e=need_e))
        avgs: dict = {}
        for ctx in ctxs:
            k = key(ctx)
            if k is not None:
                avgs.setdefault(k, []).append(ctx["f"]["amount"])
        rows = []
        for ctx in ctxs:
            k, v = key(ctx), ctx["f"]["amount"]
            if k is None or v is None:
                continue
            m = _avg(avgs[k])
            if m is not None and (v > m if plan.knobs["cmp"] == "above" else v < m):
                rows.append((ctx["f"]["id"], k, v))
        return sorted(rows)

    def question(self, plan, fam):
        F, Fp, amt = fam.noun("F"), fam.noun("F", True), fam.phrase("F", "amount")
        pp = _join([p.phrase(fam) for p in self.preds(plan)])
        scope = f"{Fp} {pp}" if pp else Fp
        if plan.knobs["group"] == "cat":
            g, gname = f"whose {fam.noun('D')} has the same {fam.phrase('D', 'cat')}", fam.phrase("D", "cat")
        else:
            g, gname = f"whose {fam.noun('E')} has the same {fam.phrase('E', 'seg')}", f"{fam.noun('E')} {fam.phrase('E', 'seg')}"
        rel = "greater" if plan.knobs["cmp"] == "above" else "less"
        return (f"Consider {scope}. Find each such {F} whose {amt} is strictly {rel} than the average {amt} of "
                f"the {scope} {g} (averages ignore missing values; skip {Fp} with no {gname}). Return the {F} id, "
                f"the {gname} and the {amt}, ordered by {F} id.")


class T4MultiMonthNoEvent(Template):
    """Entities active in >= m distinct months of a year with zero events of a kind (CTE-free HAVING + anti-join)."""

    name, tier = "t4_multi_month_no_event", 4

    def compositions(self):
        return [dict(extra=x, m=m, out=o) for x in ("none", "status_eq", "cat_eq", "qty_ge", "amount_gt")
                for m in ("2", "3") for o in ("names", "months")]

    def sample(self, knobs, fam, r):
        kind = fam.spec["anti_kind"] if r.random() < 0.7 else r.choice(fam.values("G", "kind"))
        extra = [] if knobs["extra"] == "none" else self._sample_preds([knobs["extra"]], fam, r)
        return Plan(self.name, self.tier, knobs, dict(preds=extra, kind=kind, year=r.choice([2023, 2024]),
                                                      m=int(knobs["m"])))

    def sql(self, plan, fam, mutation=None):
        E, D, F, G = fam.tables["E"], fam.tables["D"], fam.tables["F"], fam.tables["G"]
        c = fam.c
        y = plan.params["year"]
        dcol = f"f.{c('F', 'date')}"
        need_d = any(p.key == "cat_eq" for p in self.preds(plan))
        jd = f" JOIN {D} d ON d.id = f.{c('F', 'd_id')}" if need_d else ""
        conds = [] if mutation == "drop_year" else [f"{dcol} BETWEEN '{y}-01-01' AND '{y}-12-31'"]
        conds += self.pred_sql(self.preds(plan), fam, mutation)
        kind = f"g.{c('G', 'kind')} = '{plan.params['kind']}'"
        sub_from = f"{F} f2 JOIN {G} g ON g.{c('G', 'f_id')} = f2.id"
        if mutation == "not_in":
            conds.append(f"e.id NOT IN (SELECT f2.{c('F', 'e_id')} FROM {sub_from} WHERE {kind})")
        elif mutation != "drop_anti":
            conds.append(f"NOT EXISTS (SELECT 1 FROM {sub_from} WHERE f2.{c('F', 'e_id')} = e.id AND {kind})")
        months = "COUNT(*)" if mutation == "count_rows" else f"COUNT(DISTINCT substr({dcol}, 1, 7))"
        name = f"e.{c('E', 'name')}"
        sel = name if plan.knobs["out"] == "names" else f"{name}, {months}"
        return (f"SELECT {sel} FROM {E} e JOIN {F} f ON f.{c('F', 'e_id')} = e.id{jd}{_where(conds)} "
                f"GROUP BY e.id, {name} HAVING {months} >= {plan.params['m']} ORDER BY {name}")

    def mutations(self, plan):
        return ["drop_year", "not_in", "drop_anti", "count_rows"] + self.pred_mutations(self.preds(plan))

    def py(self, plan, db):
        y = str(plan.params["year"])
        bad = {db.F_by[g["f_id"]]["e_id"] for g in db.G if g["kind"] == plan.params["kind"] and g["f_id"] in db.F_by}
        months: dict = {}
        for ctx in db.facts(self.preds(plan)):
            if ctx["f"]["date"][:4] != y or ctx["e"]["id"] in bad:
                continue
            months.setdefault(ctx["e"]["id"], set()).add(ctx["f"]["date"][:7])
        rows = sorted((db.E_by[k]["name"], len(v)) for k, v in months.items() if len(v) >= plan.params["m"])
        return [r[:1] for r in rows] if plan.knobs["out"] == "names" else rows

    def question(self, plan, fam):
        pp = _join([p.phrase(fam) for p in self.preds(plan)])
        return (f"Find the {fam.noun('E', True)} that had {fam.noun('F', True)}" + (f" {pp}" if pp else "")
                + f" in at least {plan.params['m']} different calendar months of {plan.params['year']} (by "
                f"{fam.phrase('F', 'date')}) and have never had a {fam.noun('G')} with {fam.phrase('G', 'kind')} "
                f"'{plan.params['kind']}' on any of their {fam.noun('F', True)}. "
                + ("Return their names sorted alphabetically." if plan.knobs["out"] == "names" else
                   "Return each name and the number of such distinct months, sorted by name."))


class T4AboveAvgEntity(Template):
    """Entities whose per-entity total exceeds the average per-entity total (nested aggregation)."""

    name, tier = "t4_above_avg_entity", 4

    def compositions(self):
        return [dict(metric=m, preds=ps, cmp=x) for m in ("sum", "count") for x in ("above", "below")
                for ps in ([], ["status_eq"], ["cat_eq"], ["date_range"], ["qty_ge"], ["status_ne"])]

    def sample(self, knobs, fam, r):
        return Plan(self.name, self.tier, knobs, dict(preds=self._sample_preds(knobs["preds"], fam, r)))

    def sql(self, plan, fam, mutation=None):
        E, D, F = fam.tables["E"], fam.tables["D"], fam.tables["F"]
        c = fam.c
        a = f"f.{c('F', 'amount')}"
        need_d = any(p.key == "cat_eq" for p in self.preds(plan))
        jd = f" JOIN {D} d ON d.id = f.{c('F', 'd_id')}" if need_d else ""
        conds = self.pred_sql(self.preds(plan), fam, mutation)
        if plan.knobs["metric"] == "sum":
            conds = [f"{a} IS NOT NULL"] + conds
            metric = f"SUM({a})"
        else:
            metric = "COUNT(*)"
        cte = (f"WITH t AS (SELECT e.id, e.{c('E', 'name')} AS name, {metric} AS total FROM {E} e JOIN {F} f ON "
               f"f.{c('F', 'e_id')} = e.id{jd}{_where(conds)} GROUP BY e.id, e.{c('E', 'name')})")
        avg = "(SELECT AVG(total) FROM t)"
        if mutation == "avg_of_rows":
            avg = f"(SELECT AVG({a}) FROM {F} f{jd}{_where(conds)})"
        elif mutation == "include_zero":
            avg = f"(SELECT 1.0 * SUM(total) / (SELECT COUNT(*) FROM {E}) FROM t)"
        cmp = (">" if plan.knobs["cmp"] == "above" else "<") + ("=" if mutation == "ge" else "")
        return f"{cte} SELECT name, total FROM t WHERE total {cmp} {avg} ORDER BY total DESC, name"

    def mutations(self, plan):
        ms = ["include_zero", "ge"] + self.pred_mutations(self.preds(plan))
        return ms + (["avg_of_rows"] if plan.knobs["metric"] == "sum" else [])

    def py(self, plan, db):
        tot: dict = {}
        for ctx in db.facts(self.preds(plan)):
            v = ctx["f"]["amount"]
            if plan.knobs["metric"] == "sum":
                if v is None:
                    continue
                tot[ctx["e"]["id"]] = tot.get(ctx["e"]["id"], 0) + v
            else:
                tot[ctx["e"]["id"]] = tot.get(ctx["e"]["id"], 0) + 1
        if not tot:
            return []
        m = sum(tot.values()) / len(tot)
        rows = [(db.E_by[k]["name"], v) for k, v in tot.items() if (v > m if plan.knobs["cmp"] == "above" else v < m)]
        return sorted(rows, key=lambda x: (-x[1], x[0]))

    def question(self, plan, fam):
        Fp, amt = fam.noun("F", True), fam.phrase("F", "amount")
        pp = _join([p.phrase(fam) for p in self.preds(plan)])
        scope = f"their {Fp} {pp}" if pp else f"their {Fp}"
        metric = (f"total {amt} over {scope} (ignoring {Fp} with no {amt})" if plan.knobs["metric"] == "sum"
                  else f"number of {scope}")
        rel = "greater" if plan.knobs["cmp"] == "above" else "less"
        return (f"For each {fam.noun('E')}, compute the {metric}. Return the {fam.noun('E', True)} whose value is "
                f"strictly {rel} than the average of that value across all {fam.noun('E', True)} that have at least "
                f"one such {fam.noun('F')}. Return the name and the value, ordered by the value descending and then "
                f"by name.")


class T4MaxPerGroupTies(Template):
    """Per group, every entity tied for the maximum count (CTE + correlated MAX; LIMIT/ROW_NUMBER drops ties)."""

    name, tier = "t4_max_per_group_ties", 4

    def compositions(self):
        return [dict(group=g, metric=m, preds=ps, ext=x) for g in ("cat", "seg") for m in ("facts", "dims")
                for ps in ([], ["date_range"], ["status_eq"]) for x in ("max", "min")]

    def sample(self, knobs, fam, r):
        return Plan(self.name, self.tier, knobs, dict(preds=self._sample_preds(knobs["preds"], fam, r)))

    def sql(self, plan, fam, mutation=None):
        E, D, F = fam.tables["E"], fam.tables["D"], fam.tables["F"]
        c = fam.c
        key = f"d.{c('D', 'cat')}" if plan.knobs["group"] == "cat" else f"e.{c('E', 'seg')}"
        metric = "COUNT(*)" if plan.knobs["metric"] == "facts" else f"COUNT(DISTINCT f.{c('F', 'd_id')})"
        if mutation == "metric_swap":
            metric = f"COUNT(DISTINCT f.{c('F', 'd_id')})" if plan.knobs["metric"] == "facts" else "COUNT(*)"
        conds = ([f"{key} IS NOT NULL"] if plan.knobs["group"] == "seg" else []) + \
            self.pred_sql(self.preds(plan), fam, mutation)
        cte = (f"WITH c AS (SELECT {key} AS grp, e.{c('E', 'name')} AS name, {metric} AS n FROM {F} f JOIN {E} e ON "
               f"e.id = f.{c('F', 'e_id')} JOIN {D} d ON d.id = f.{c('F', 'd_id')}{_where(conds)} "
               f"GROUP BY {key}, e.id, e.{c('E', 'name')})")
        ext = plan.knobs["ext"]
        fn, direction = ("MAX", "DESC") if ext == "max" else ("MIN", "ASC")
        if mutation == "row_number":
            return (f"{cte}, r AS (SELECT grp, name, n, ROW_NUMBER() OVER (PARTITION BY grp ORDER BY n {direction}, "
                    f"name) AS rn FROM c) SELECT grp, name, n FROM r WHERE rn = 1 ORDER BY grp, name")
        if mutation == "global_max":
            return f"{cte} SELECT grp, name, n FROM c WHERE n = (SELECT {fn}(n) FROM c) ORDER BY grp, name"
        return (f"{cte} SELECT grp, name, n FROM c WHERE n = (SELECT {fn}(c2.n) FROM c c2 WHERE c2.grp = c.grp) "
                f"ORDER BY grp, name")

    def mutations(self, plan):
        return ["row_number", "global_max", "metric_swap"] + self.pred_mutations(self.preds(plan))

    def py(self, plan, db):
        per: dict = {}
        for ctx in db.facts(self.preds(plan)):
            g = ctx["d"]["cat"] if plan.knobs["group"] == "cat" else ctx["e"]["seg"]
            if g is None:
                continue
            per.setdefault(g, {}).setdefault(ctx["e"]["id"], []).append(ctx["d"]["id"])
        rows = []
        for g, ents in per.items():
            vals = {eid: (len(ds) if plan.knobs["metric"] == "facts" else len(set(ds))) for eid, ds in ents.items()}
            top = (max if plan.knobs["ext"] == "max" else min)(vals.values())
            rows += [(g, db.E_by[eid]["name"], v) for eid, v in vals.items() if v == top]
        return sorted(rows, key=lambda x: (x[0], x[1]))

    def question(self, plan, fam):
        if plan.knobs["group"] == "cat":
            g = f"{fam.noun('D')} {fam.phrase('D', 'cat')}"
            scope = f"{fam.noun('F', True)} for {fam.noun('D', True)} in that {fam.phrase('D', 'cat')}"
            gname = fam.phrase("D", "cat")
        else:
            g = f"{fam.noun('E')} {fam.phrase('E', 'seg')} (skip {fam.noun('E', True)} with no {fam.phrase('E', 'seg')})"
            scope = f"{fam.noun('F', True)}"
            gname = fam.phrase("E", "seg")
        pp = _join([p.phrase(fam) for p in self.preds(plan)])
        most = "most" if plan.knobs["ext"] == "max" else "fewest"
        metric = (f"the {most} {scope}" if plan.knobs["metric"] == "facts"
                  else f"the {most} different {fam.noun('D', True)} across their {scope}")
        if plan.knobs["ext"] == "min":
            metric += f" (among {fam.noun('E', True)} with at least one such {fam.noun('F')})"
        only = f" Count only {fam.noun('F', True)} {pp}." if pp else ""
        return (f"For each {g}, find the {fam.noun('E', True)} with {metric}.{only} Include every {fam.noun('E')} "
                f"tied for the {'maximum' if plan.knobs['ext'] == 'max' else 'minimum'}, and ignore {fam.noun('F', True)} with no {fam.noun('E')}. Return the {gname}, the "
                f"{fam.noun('E')} name and the count, ordered by {gname} and then by name.")


TEMPLATES: dict[str, Template] = {t.name: t for t in [
    T1EntityNames(), T1FactRows(), T1EventEntities(),
    T2DistinctPerGroup(), T2EntityAggregate(), T2Ratio(), T2DistinctDims(),
    T3EntitiesWithout(), T3DimsNeverSeg(), T3FactsWithoutEvent(), T3ActiveWithoutEvent(),
    T4TopKPerGroup(), T4AboveGroupAvg(), T4MultiMonthNoEvent(), T4AboveAvgEntity(), T4MaxPerGroupTies(),
]}
TEMPLATES_BY_TIER = {t: [x for x in TEMPLATES.values() if x.tier == t] for t in TIERS}


# =====================================================================================================================
# fixtures


def _hot(plan: Plan) -> dict:
    """Values the fixtures should hit (and sit next to): filter constants, window edges, thresholds."""
    h: dict = {"dates": [], "amounts": [], "qty": [], "cat": [], "seg": [], "status": [], "kind": [], "g_dates": []}
    for k, v in plan.params.get("preds", []):
        if k == "date_range":
            h["dates"] += v
        elif k == "g_date_range":
            h["g_dates"] += v
        elif k in ("amount_gt", "g_amount_gt"):
            h["amounts"].append(v[0])
        elif k == "qty_ge":
            h["qty"].append(v[0])
        elif k == "cat_eq":
            h["cat"].append(v[0])
        elif k == "seg_eq":
            h["seg"].append(v[0])
        elif k in ("status_eq", "status_ne"):
            h["status"].append(v[0])
    for key in ("seg", "status", "kind", "cat"):
        if plan.params.get(key):
            h[key].append(plan.params[key])
    if plan.params.get("gwin"):
        h["g_dates"] += plan.params["gwin"]
    if "t" in plan.params and plan.knobs.get("agg") in ("avg", "max", "sum"):
        h["amounts"].append(plan.params["t"])
    if "year" in plan.params:
        y = plan.params["year"]
        h["dates"] += [f"{y}-01-01", f"{y}-12-31"]
    return h


def _near(day: str, r: random.Random) -> str:
    return _d(_date(day) + _dt.timedelta(days=r.choice([-1, 0, 0, 1])))


def _distractor_value(col: str, typ: str, r: random.Random):
    if r.random() < 0.15:
        return None
    if typ == "INTEGER":
        return r.randint(0, 1) if col == "is_archived" else r.randint(1, 99)
    if typ == "REAL":
        return round(r.uniform(0, 10), 2)
    if col == "created_at":
        return _d(DATE_MIN + _dt.timedelta(days=r.randrange(0, 700)))
    if col == "currency":
        return r.choice(["EUR", "USD", "GBP"])
    return r.choice(["n/a", "legacy", "import", "manual", "sync", "ok", "check", "x1", "b7"])


def make_fixture(plan: Plan, fam: Family, kind: str, r: random.Random) -> dict:
    """Semantic rows for one fixture of the given kind."""
    hot = _hot(plan)
    dense = kind in ("dense", "duplicates")
    small = kind == "empty_match"
    n_e = r.randint(3, 5) if small else r.randint(8, 12) if dense or kind == "nulls" else r.randint(5, 10)
    n_d = r.randint(3, 4) if small else r.randint(4, 7)
    n_f = r.randint(4, 8) if small else r.randint(14, 30) if not dense else r.randint(28, 45)
    n_g = r.randint(2, 6) if small else r.randint(8, 22) if not dense else r.randint(18, 35)
    p_null = {"nulls": 0.3, "mixed": 0.15, "base": 0.06}.get(kind, 0.04)
    p_hot = 0.0 if small else {"boundary": 0.7, "ties": 0.5}.get(kind, 0.45)
    tie = kind in ("ties", "mixed")

    def pick(sem_values, hot_values, null_ok=False):
        if null_ok and r.random() < p_null:
            return None
        if hot_values and r.random() < p_hot:
            return r.choice(hot_values)
        vals = sem_values
        if small:  # empty-match: avoid the filter constants entirely
            vals = [v for v in sem_values if v not in hot_values] or sem_values
        return r.choice(vals)

    def date(hot_dates):
        if hot_dates and r.random() < p_hot:
            return _near(r.choice(hot_dates), r) if kind == "boundary" or r.random() < 0.5 else \
                _d(_date(min(hot_dates)) + _dt.timedelta(days=r.randrange(0, max(1, (_date(max(hot_dates)) - _date(min(hot_dates))).days + 1))))
        return _d(DATE_MIN + _dt.timedelta(days=r.randrange(0, (DATE_MAX - DATE_MIN).days + 1)))

    def amount():
        if r.random() < p_null:
            return None
        if hot["amounts"] and r.random() < (0.35 if kind == "boundary" else 0.12):
            return float(r.choice(hot["amounts"]))
        if tie:
            return float(r.choice([20, 40, 60, 80, 100, 120, 150]))
        return round(r.uniform(5, 200), 2)

    pool = fam.spec["E"]["pool"]
    names = r.sample(pool, min(n_e, len(pool)))
    E = [{"id": i + 1, "name": n, "seg": pick(fam.values("E", "seg"), hot["seg"], null_ok=True)}
         for i, n in enumerate(names)]
    dnames = r.sample(fam.spec["D"]["pool"], min(n_d, len(fam.spec["D"]["pool"])))
    D = [{"id": i + 1, "name": n, "cat": pick(fam.values("D", "cat"), hot["cat"])} for i, n in enumerate(dnames)]
    if not small and hot["cat"] and not any(d["cat"] in hot["cat"] for d in D):
        D[0]["cat"] = hot["cat"][0]
    F = []
    for i in range(n_f):
        e_id = None if r.random() < p_null else r.choice(E)["id"]
        F.append({"id": 100 + i, "e_id": e_id, "d_id": r.choice(D)["id"], "date": date(hot["dates"]),
                  "status": pick(fam.values("F", "status"), hot["status"]), "amount": amount(),
                  "qty": (r.choice(hot["qty"]) + r.choice([-1, 0, 0, 1])) if hot["qty"] and r.random() < 0.4
                  else r.randint(1, 8)})
    G = []
    for i in range(n_g):
        f_id = None if r.random() < p_null else r.choice(F)["id"]
        G.append({"id": 500 + i, "f_id": f_id, "date": date(hot["g_dates"] or hot["dates"]), "amount": amount(),
                  "kind": pick(fam.values("G", "kind"), hot["kind"], null_ok=True)})
    if kind in ("nulls", "mixed") and hot["kind"] and not small:
        # a NULL-reference event of the hot kind (the NOT IN trap) and a guest fact
        G.append({"id": 500 + len(G), "f_id": None, "date": date(hot["dates"]), "amount": amount(),
                  "kind": hot["kind"][0]})
    if kind in ("nulls", "mixed") and not small:
        src = r.choice(F)
        F.append(dict(src, id=100 + len(F), e_id=None))
        gsrc = r.choice(G) if G else None
        if gsrc is not None and hot["kind"]:
            G.append(dict(gsrc, id=500 + len(G), f_id=F[-1]["id"], kind=hot["kind"][0]))
    if kind in ("duplicates", "mixed", "dense"):
        for _ in range(max(2, n_f // 4)):
            src = r.choice(F)
            F.append(dict(src, id=100 + len(F)))
        for _ in range(max(1, n_g // 5)):
            if G:
                src = r.choice(G)
                G.append(dict(src, id=500 + len(G)))
    # distractor columns
    rows = {"E": E, "D": D, "F": F, "G": G}
    for role, rs in rows.items():
        for row in rs:
            for col, typ in fam.distractors[role]:
                row["_" + col] = _distractor_value(col, typ, r)
    rows["X"] = []
    if fam.extra_table:
        tname, cols = fam.extra_table
        for i in range(r.randint(1, 4)):
            rows["X"].append([i + 1] + [_distractor_value(c, t.split()[0], r) for c, t in cols[1:]])
    return rows


def fixture_tables(rows: dict, fam: Family) -> dict:
    """Semantic rows -> {table: {"columns": [...], "rows": [[...]]}} on the family's real names."""
    out = {}
    for role in "EDFG":
        sem_of = {v: k[1] for k, v in fam.cols.items() if k[0] == role}
        cols = fam.col_order[role]
        data = []
        for row in rows[role]:
            data.append([row[sem_of[c]] if c in sem_of else row.get("_" + c) for c in cols])
        out[fam.tables[role]] = {"columns": cols, "rows": data}
    if fam.extra_table:
        tname, cols = fam.extra_table
        out[tname] = {"columns": [c for c, _ in cols], "rows": rows["X"]}
    return out


def build_db(schema_sql: str, tables: dict) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.executescript(schema_sql)
    for t, spec in tables.items():
        if spec["rows"]:
            ph = ",".join("?" * len(spec["columns"]))
            conn.executemany(f"INSERT INTO {t} ({','.join(spec['columns'])}) VALUES ({ph})", spec["rows"])
    conn.commit()
    return conn


# =====================================================================================================================
# items, verification and splits

WRAPPERS = [
    "{q}",
    "Request: {q}",
    "Question: {q}",
    "An analyst asks: {q}",
    "{q} Use only the tables you need.",
    "Report needed. {q}",  # pilot
    "Please help with this data question. {q}",  # val
    "Ticket from the {team} team: {q}",  # sealed
]
WRAPPER_SPLIT = {0: "train", 1: "train", 2: "train", 3: "train", 4: "train", 5: "pilot", 6: "val", 7: "sealed"}

PROMPT_TEMPLATE = (
    "Database schema (SQLite):\n\n{schema}\n\n{question}\n\n"
    "Write one SQLite query that answers the request. Reply with the SQL only."
)


def render_prompt(schema_sql: str, question: str) -> str:
    return PROMPT_TEMPLATE.format(schema=schema_sql.strip(), question=question.strip())


@dataclasses.dataclass
class SplitPlan:
    families: dict  # split -> [Family]
    compositions: dict  # split -> template -> [knobs]
    wrappers: dict  # split -> [wrapper id]


def make_split_plan(seed: int = 0) -> SplitPlan:
    """Partition schema families, plan compositions and rendering families between the splits before generating."""
    fams = {s: [] for s in SPLITS}
    for fam in all_families(seed):
        fams[VARIANT_SPLIT[fam.variant]].append(fam)
    comps = {s: {} for s in SPLITS}
    for t in TEMPLATES.values():
        cs = t.compositions()
        rng_for("compositions", seed, t.name).shuffle(cs)
        n = len(cs)
        # at least one composition per eval split; the rest ~70% train
        n_eval = max(2, round(n * 0.1))
        if n < 3 * n_eval + 4:
            raise ValueError(f"{t.name}: {n} compositions, too few to split")
        comps["pilot"][t.name] = cs[:n_eval]
        comps["val"][t.name] = cs[n_eval:2 * n_eval]
        comps["sealed"][t.name] = cs[2 * n_eval:3 * n_eval]
        comps["train"][t.name] = cs[3 * n_eval:]
    wraps = {s: [w for w, ws in WRAPPER_SPLIT.items() if ws == s] for s in SPLITS}
    return SplitPlan(fams, comps, wraps)


def _plan_to_json(plan: Plan) -> str:
    return json.dumps({"template": plan.template, "knobs": plan.knobs, "params": plan.params}, sort_keys=True)


def plan_from_json(s: str) -> Plan:
    d = json.loads(s)
    t = TEMPLATES[d["template"]]
    return Plan(t.name, t.tier, d["knobs"], d["params"])


def family_by_name(name: str, seed: int = 0) -> Family:
    domain, v = name.split("/v")
    return make_family(domain, int(v), seed)


def fixtures_for(plan: Plan, fam: Family, fixture_seed: str) -> list[dict]:
    out = []
    for i, kind in enumerate(FIXTURE_KINDS[:NUM_FIXTURES]):
        rows = make_fixture(plan, fam, kind, rng_for("fixture", fixture_seed, i))
        out.append({"kind": kind, "semantic": rows, "tables": fixture_tables(rows, fam)})
    return out


@dataclasses.dataclass
class Verdict:
    ok: bool
    reason: str = ""
    surviving: list = dataclasses.field(default_factory=list)
    killed: list = dataclasses.field(default_factory=list)
    nonempty: int = 0
    gold_rows: list = dataclasses.field(default_factory=list)


def verify(plan: Plan, fam: Family, fixtures: list[dict]) -> Verdict:
    """Gold == Python evaluator on every fixture, >= 1 nonempty result, every mutation killed on some fixture."""
    t = TEMPLATES[plan.template]
    gold = t.sql(plan, fam)
    order = has_top_level_order_by(gold)
    schema = fam.ddl()
    muts = {m: t.sql(plan, fam, m) for m in t.mutations(plan)}
    for m, s in muts.items():
        if s == gold:
            return Verdict(False, f"mutation {m} renders the gold SQL")
    alive = set(muts)
    nonempty = 0
    gold_rows = []
    for fx in fixtures:
        conn = build_db(schema, fx["tables"])
        try:
            g = execute_readonly(conn, gold)
            if g.status != "ok":
                return Verdict(False, f"gold failed on {fx['kind']}: {g.error}")
            ref = t.py(plan, DB(fx["semantic"]))
            if not results_equal(g.rows, ref, order):
                return Verdict(False, f"gold != python on {fx['kind']}: {canon_rows(g.rows)[:5]} vs "
                                      f"{canon_rows(ref)[:5]}")
            nonempty += bool(g.rows)
            gold_rows.append(canon_rows(g.rows))
            for m in list(alive):
                res = execute_readonly(conn, muts[m])
                if res.status != "ok" or not results_equal(res.rows, g.rows, order):
                    alive.discard(m)
        finally:
            conn.close()
    if nonempty == 0:
        return Verdict(False, "all fixtures empty", nonempty=0)
    if alive:
        return Verdict(False, "mutations survive", sorted(alive), sorted(set(muts) - alive), nonempty)
    return Verdict(True, "", [], sorted(muts), nonempty, gold_rows)


@dataclasses.dataclass
class Item:
    id: str
    split: str
    tier: int
    template: str
    domain: str
    schema_family: str
    schema_hash: str
    composition: str
    plan_hash: str
    render_family: str
    split_key: str
    schema_sql: str
    question: str
    prompt: str
    gold_sql: str
    order_matters: bool
    plan_json: str
    fixture_seed: str
    mutations_killed: list
    nonempty_fixtures: int
    fixtures: list | None = None  # [{"kind", "tables"}] (eval splits)

    def to_json(self, with_fixtures: bool) -> dict:
        d = dataclasses.asdict(self)
        if not with_fixtures:
            d.pop("fixtures")
        return d


def generate_items(split: str, per_tier: int, plan: SplitPlan, seed: int = 0, *, max_fixture_tries: int = 3,
                   stats: dict | None = None, exclude_questions: set | None = None) -> list[Item]:
    """Generate ``per_tier`` verified items per tier for ``split``, round-robin over each tier's templates."""
    stats = stats if stats is not None else {}
    items: list[Item] = []
    seen = set(exclude_questions or ())
    for tier in TIERS:
        temps = TEMPLATES_BY_TIER[tier]
        counts = {t.name: 0 for t in temps}
        quota = {t.name: per_tier // len(temps) + (1 if i < per_tier % len(temps) else 0) for i, t in enumerate(temps)}
        for t in temps:
            attempt = 0
            while counts[t.name] < quota[t.name]:
                attempt += 1
                if attempt > 400 * max(1, quota[t.name]):
                    raise RuntimeError(f"{split}/{t.name}: cannot reach quota, stats {stats.get(t.name)}")
                r = rng_for("item", seed, split, t.name, attempt)
                knobs = r.choice(plan.compositions[split][t.name])
                fam = r.choice(plan.families[split])
                wrap = r.choice(plan.wrappers[split])
                p = t.sample(knobs, fam, r)
                st = stats.setdefault(t.name, Counter())
                st["sampled"] += 1
                verdict, fseed = None, None
                for ft in range(max_fixture_tries):
                    fseed = f"{seed}:{split}:{t.name}:{attempt}:{ft}"
                    verdict = verify(p, fam, fixtures_for(p, fam, fseed))
                    if verdict.ok or not verdict.reason.startswith(("mutations survive", "all fixtures empty")):
                        break
                if not verdict.ok:
                    st["reject:" + verdict.reason.split(" on ")[0].split(":")[0]] += 1
                    for m in verdict.surviving:
                        st["survivor:" + m] += 1
                    if verdict.reason.startswith(("gold", "mutation ")):
                        st["bug:" + verdict.reason[:160]] += 1
                    continue
                core = fix_articles(t.question(p, fam))
                question = WRAPPERS[wrap].format(q=core, team=fam.spec["team"])
                key = (fam.name, question)
                if key in seen:
                    st["dup_question"] += 1
                    continue
                seen.add(key)
                st["accepted"] += 1
                gold = t.sql(p, fam)
                schema = fam.ddl()
                comp = p.composition
                rf = f"w{wrap}"
                it = Item(
                    id=f"ssql-{split}-{len(items):05d}", split=split, tier=tier, template=t.name, domain=fam.domain,
                    schema_family=fam.name, schema_hash=fam.schema_hash(), composition=comp, plan_hash=sha(comp),
                    render_family=rf, split_key=sha(f"{fam.name}|{comp}|{rf}"), schema_sql=schema, question=question,
                    prompt=render_prompt(schema, question), gold_sql=gold, order_matters=has_top_level_order_by(gold),
                    plan_json=_plan_to_json(p), fixture_seed=fseed, mutations_killed=verdict.killed,
                    nonempty_fixtures=verdict.nonempty,
                )
                items.append(it)
                counts[t.name] += 1
    return items


def item_fixtures(item: Item | dict) -> list[dict]:
    """The item's fixtures: stored ones when present, else regenerated from its plan and seed."""
    d = item if isinstance(item, dict) else dataclasses.asdict(item)
    if d.get("fixtures"):
        return d["fixtures"]
    plan = plan_from_json(d["plan_json"])
    fam = family_by_name(d["schema_family"])
    return [{"kind": f["kind"], "tables": f["tables"]} for f in fixtures_for(plan, fam, d["fixture_seed"])]


def grade_item(pred_sql: str, item: Item | dict, *, timeout_s: float = 2.0, max_steps: int = 5_000_000) -> dict:
    """Verified execution accuracy on one synthetic item: correct only if the prediction matches gold on every
    fixture."""
    d = item if isinstance(item, dict) else dataclasses.asdict(item)
    statuses = []
    for fx in item_fixtures(d):
        conn = build_db(d["schema_sql"], fx["tables"])
        try:
            g = grade_sql(pred_sql, d["gold_sql"], conn, order_matters=d["order_matters"], timeout_s=timeout_s,
                          max_steps=max_steps)
        finally:
            conn.close()
        statuses.append(g.status)
        if not g.correct:
            return {"correct": False, "status": g.status, "fixture": fx["kind"], "detail": g.detail,
                    "statuses": statuses}
    return {"correct": True, "status": "match", "statuses": statuses}


def overlap_report(splits: dict) -> dict:
    """Pairwise overlaps of schema hashes, schema families, plan hashes, render families, split keys, questions and
    gold SQL between splits (all must be zero)."""
    fields = ["schema_hash", "schema_family", "plan_hash", "composition", "render_family", "split_key", "question",
              "gold_sql", "prompt"]
    out = {}
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for f in fields:
                sa = {x[f] if isinstance(x, dict) else getattr(x, f) for x in splits[a]}
                sb = {x[f] if isinstance(x, dict) else getattr(x, f) for x in splits[b]}
                out[f"{a}|{b}|{f}"] = len(sa & sb)
    return out


def to_train_row(item: Item) -> dict:
    """Halo SFT row: one user turn (schema + question) and one assistant turn (canonical SQL), no reasoning."""
    d = item.to_json(with_fixtures=False)
    d["messages"] = [{"role": "user", "content": item.prompt}, {"role": "assistant", "content": item.gold_sql}]
    d["reasoning_effort"] = "none"
    d["mutations_killed"] = json.dumps(d["mutations_killed"])
    return d


def to_eval_row(item: Item) -> dict:
    d = item.to_json(with_fixtures=False)
    d["fixtures"] = [{"kind": f["kind"], "tables": f["tables"]} for f in
                     fixtures_for(plan_from_json(item.plan_json), family_by_name(item.schema_family), item.fixture_seed)]
    d["messages"] = [{"role": "user", "content": item.prompt}]
    return d
