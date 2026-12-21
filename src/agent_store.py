"""Class-notes extension: the agent's runtime store (SQLite) for raised tickets and the agent-only interaction log.

- tickets    : every ticket the agent raises (ID, session, order, category, priority, status, reason)
- agent_log  : one row per agent turn (message, category, confidence, rule, tools, answer, tokens)

The log is written and read only through this module by the agent and by src/learn_from_log.py; the API never
exposes it. The runtime database lives in data/runtime/ (git-ignored, created on first use); the path can be
overridden with the SCC_RUNTIME_DB environment variable (the report scripts use a temporary file).
"""
import json
import os
import sqlite3
from datetime import datetime, timezone

DEFAULT_RUNTIME_DB = os.path.join("data", "runtime", "care_runtime.db")
SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY, created_at TEXT, session_id TEXT, order_id TEXT, category TEXT,
    priority TEXT, status TEXT, reason TEXT, message TEXT, corrected_category TEXT);
CREATE TABLE IF NOT EXISTS agent_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, session_id TEXT, turn INTEGER, message TEXT,
    category TEXT, confidence REAL, rule TEXT, tools TEXT, answer TEXT, ticket_id TEXT,
    turn_tokens INTEGER, tokens_used INTEGER);
"""


def db_path():
    return os.environ.get("SCC_RUNTIME_DB", DEFAULT_RUNTIME_DB)


def _connect():
    path = db_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def raise_ticket(session_id, category, message, order_id=None, priority="normal", reason=""):
    """Agent tool: open a care ticket and return its record (ticket_id like TKT-000001)."""
    con = _connect()
    n = con.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] + 1
    tid = f"TKT-{n:06d}"
    con.execute("INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?,NULL)",
                (tid, _now(), session_id, order_id, category, priority, "open", reason, message))
    con.commit()
    con.close()
    return {"ticket_id": tid, "order_id": order_id, "category": category, "priority": priority, "status": "open",
            "reason": reason}


def list_tickets(session_id=None):
    con = _connect()
    q = "SELECT ticket_id, created_at, session_id, order_id, category, priority, status, reason FROM tickets"
    rows = con.execute(q + (" WHERE session_id = ?" if session_id else "") + " ORDER BY ticket_id",
                       (session_id,) if session_id else ()).fetchall()
    con.close()
    return [dict(r) for r in rows]


def correct_ticket(ticket_id, category):
    """A care executive confirms or corrects a ticket's category; corrected labels are used for retraining."""
    con = _connect()
    con.execute("UPDATE tickets SET corrected_category = ? WHERE ticket_id = ?", (category, ticket_id))
    con.commit()
    con.close()


def log_interaction(**row):
    """Agent-only: append one turn to agent_log."""
    con = _connect()
    con.execute("""INSERT INTO agent_log (created_at, session_id, turn, message, category, confidence, rule, tools,
                   answer, ticket_id, turn_tokens, tokens_used) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (_now(), row["session_id"], row["turn"], row["message"], row["category"], row["confidence"],
                 row["rule"], json.dumps(row["tools"]), row["answer"], row.get("ticket_id"), row["turn_tokens"],
                 row["tokens_used"]))
    con.commit()
    con.close()


def read_log():
    """Agent-only: every logged turn, oldest first, joined with any ticket correction."""
    con = _connect()
    rows = con.execute("""SELECT l.*, t.corrected_category FROM agent_log l
                          LEFT JOIN tickets t ON t.ticket_id = l.ticket_id ORDER BY l.id""").fetchall()
    con.close()
    return [dict(r) for r in rows]
