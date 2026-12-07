"""Disk-backed facts for the native GDN. Predictions never enter this journal."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3
import uuid


@dataclass(frozen=True)
class Event:
    seq: int
    identity: str
    kind: str
    endpoint: str
    content: str
    action: str | None = None
    context: str = ""


class History:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS journal (identity TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS event (
                seq INTEGER PRIMARY KEY,
                identity TEXT NOT NULL UNIQUE,
                kind TEXT NOT NULL CHECK (kind IN ('observe','sent','reply')),
                endpoint TEXT NOT NULL,
                content TEXT NOT NULL,
                action TEXT REFERENCES event(identity),
                context TEXT NOT NULL,
                CHECK ((kind = 'reply') = (action IS NOT NULL)),
                CHECK (kind = 'sent' OR context = '')
            );
            CREATE INDEX IF NOT EXISTS event_action ON event(action, seq);
            CREATE TABLE IF NOT EXISTS proposed_contact (
                identity TEXT PRIMARY KEY,
                endpoint TEXT NOT NULL,
                content TEXT NOT NULL,
                context TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS contact_use (
                witness TEXT PRIMARY KEY REFERENCES event(identity),
                receipt TEXT NOT NULL UNIQUE REFERENCES event(identity),
                baseline TEXT REFERENCES event(identity)
            );
        """)
        with self.db:
            self.db.execute("INSERT INTO journal SELECT ? WHERE NOT EXISTS (SELECT 1 FROM journal)",
                            (uuid.uuid4().hex,))
        self.identity, = self.db.execute("SELECT identity FROM journal").fetchone()

    def close(self):
        self.db.close()

    @property
    def tail(self) -> int:
        return self.db.execute("SELECT COALESCE(MAX(seq),0) FROM event").fetchone()[0]

    def get(self, identity: str) -> Event:
        row = self.db.execute("SELECT * FROM event WHERE identity=?", (identity,)).fetchone()
        if row is None:
            raise KeyError(identity)
        return Event(*row)

    def since(self, seq: int):
        return (Event(*row) for row in self.db.execute(
            "SELECT * FROM event WHERE seq>? ORDER BY seq", (seq,)))

    def recent(self):
        return (Event(*row) for row in self.db.execute("SELECT * FROM event ORDER BY seq DESC"))

    def observations(self, limit: int) -> tuple[Event, ...]:
        rows = self.db.execute(
            "SELECT * FROM event WHERE kind='observe' ORDER BY seq DESC LIMIT ?", (limit,))
        return tuple(Event(*row) for row in rows)

    def contact_use(self, identity: str) -> tuple[Event, Event | None] | None:
        row = self.db.execute("SELECT receipt,baseline FROM contact_use WHERE witness=?",
                              (identity,)).fetchone()
        if row is None:
            return None
        return self.get(row[0]), self.get(row[1]) if row[1] is not None else None

    def offer(self, identity: str, endpoint: str, content: str, context: str) -> None:
        """Keep the shadow action separate from facts, including across restarts."""
        if not identity or not endpoint or not content:
            raise ValueError("identity, endpoint and content are required")
        with self.db:
            if self.db.execute("SELECT 1 FROM event WHERE identity=?", (identity,)).fetchone():
                raise ValueError("contact identity is already an actual event")
            self.db.execute("INSERT INTO proposed_contact VALUES (?,?,?,?)",
                            (identity, endpoint, content, context))

    def confirm(self, identity: str) -> Event:
        row = self.db.execute(
            "SELECT endpoint,content,context FROM proposed_contact WHERE identity=?",
            (identity,)).fetchone()
        if row is None:
            raise KeyError(identity)
        endpoint, content, context = row
        return self.append(identity, "sent", endpoint, content, context=context)

    def append(self, identity: str, kind: str, endpoint: str, content: str, *,
               action: str | None = None, context: str = "",
               receipt_used: str | None = None, baseline: str | None = None) -> Event:
        if not identity or not endpoint or not content:
            raise ValueError("identity, endpoint and content are required")
        record = (identity, kind, endpoint, content, action, context)
        with self.db:
            if baseline is not None and receipt_used is None:
                raise ValueError("a comparison requires an attributed receipt")
            offered = self.db.execute(
                "SELECT endpoint,content,context FROM proposed_contact WHERE identity=?",
                (identity,)).fetchone()
            if offered is not None and (kind != "sent" or offered != (endpoint, content, context)):
                raise ValueError("actual contact differs from its generated endpoint, expression or context")
            if action is not None:
                issued = self.get(action)
                if issued.kind != "sent" or issued.endpoint != endpoint:
                    raise ValueError("reply source differs from the executed action's recipient")
            inserted = self.db.execute("""
                INSERT INTO event(identity,kind,endpoint,content,action,context)
                VALUES (?,?,?,?,?,?) ON CONFLICT(identity) DO NOTHING
            """, record).rowcount
            event = self.get(identity)
            if (event.identity, event.kind, event.endpoint, event.content,
                    event.action, event.context) != record:
                raise ValueError("event identity was already used for a different fact")
            existing_use = self.contact_use(identity)
            if existing_use is not None and receipt_used is None:
                return event
            if receipt_used is not None:
                if not inserted and existing_use is None:
                    raise ValueError("attribute use when the witness first enters the journal")
                receipt = self.get(receipt_used)
                if (kind != "observe" or receipt.kind != "reply" or receipt.seq >= event.seq
                        or receipt.endpoint == event.endpoint):
                    raise ValueError("use needs a later observation from an independent endpoint")
                if baseline is not None:
                    other = self.get(baseline)
                    if (other.kind != "reply" or other.endpoint != receipt.endpoint
                            or other.seq >= receipt.seq or other.action == receipt.action):
                        raise ValueError("comparison needs an earlier receipt from a different action")
                self.db.execute("INSERT INTO contact_use VALUES (?,?,?) ON CONFLICT DO NOTHING",
                                (identity, receipt_used, baseline))
                if self.db.execute("SELECT receipt,baseline FROM contact_use WHERE witness=?",
                                   (identity,)).fetchone() != (receipt_used, baseline):
                    raise ValueError("witness or receipt already belongs to a different use")
        return event
