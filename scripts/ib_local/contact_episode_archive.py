"""Bounded raw evidence behind the body's existing experience workset."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import sqlite3


CONTACT_ID_BASE = 1 << 40
MAX_RECEIPT_BYTES = 8192
CONTACT_PIN_BYTES = 1 << 20


@dataclass(frozen=True)
class ContactEpisode:
    action_id: str
    event_id: str
    port: str
    context: bytes
    expression: bytes
    receipt: bytes

    def values(self):
        return (self.action_id, self.event_id, self.port, self.context, self.expression, self.receipt)


class ContactEpisodeArchive:
    """One finalized event per address; no historical network state on disk."""

    def __init__(self, path, source_digest, *, capacity=4096):
        if capacity < 1:
            raise ValueError("contact archive capacity must be positive")
        self.path = path
        self.capacity = capacity
        with closing(self._connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS contract (
                    singleton INTEGER PRIMARY KEY CHECK (singleton=1),
                    source TEXT NOT NULL, capacity INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS contacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    action_id TEXT NOT NULL, event_id TEXT NOT NULL, port TEXT NOT NULL,
                    context BLOB NOT NULL, expression BLOB NOT NULL, receipt BLOB NOT NULL,
                    UNIQUE(action_id, event_id));
                CREATE TABLE IF NOT EXISTS in_flight (
                    id INTEGER PRIMARY KEY REFERENCES contacts(id) ON DELETE CASCADE,
                    read_until INTEGER NOT NULL);
                """)
            db.execute("INSERT OR IGNORE INTO contract VALUES (1, ?, ?)", (source_digest, capacity))
            if db.execute("SELECT source, capacity FROM contract").fetchone() != (source_digest, capacity):
                raise ValueError("archive belongs to a different source body or capacity")

    def _connect(self):
        db = sqlite3.connect(self.path)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def get(self, identity):
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT action_id, event_id, port, context, expression, receipt FROM contacts WHERE id=?",
                (int(identity) - CONTACT_ID_BASE,)).fetchone()
        return ContactEpisode(*row) if row else None

    def recent(self, limit):
        with closing(self._connect()) as db:
            rows = db.execute("SELECT id FROM contacts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return tuple(CONTACT_ID_BASE + row[0] for row in rows)

    def pin(self, identities, read_until):
        with closing(self._connect()) as db, db:
            db.executemany("""
                INSERT INTO in_flight(id, read_until) VALUES (?, ?)
                ON CONFLICT (id) DO UPDATE SET read_until=max(read_until, excluded.read_until)
                """, ((int(identity) - CONTACT_ID_BASE, read_until)
                      for identity in identities if identity >= CONTACT_ID_BASE))

    def remember(self, episode, *, now):
        """Replayed evidence is idempotent; eviction never aliases a live address."""
        if (not 0 < len(episode.context) <= 160 or not 0 < len(episode.expression) <= 160
                or not 0 < len(episode.receipt) <= MAX_RECEIPT_BYTES):
            raise ValueError("contact evidence exceeds the bounded replay span")
        expected = episode.values()
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""
                SELECT id, action_id, event_id, port, context, expression, receipt
                FROM contacts WHERE action_id=? AND event_id=?
                """, expected[:2]).fetchone()
            if row:
                if tuple(row[1:]) != expected:
                    raise ValueError("finalized contact payload changed")
                return CONTACT_ID_BASE + row[0]
            db.execute("DELETE FROM in_flight WHERE read_until<=?", (now,))
            if db.execute("SELECT count(*) FROM contacts").fetchone()[0] >= self.capacity:
                evicted = db.execute("""
                    DELETE FROM contacts WHERE id=(
                        SELECT id FROM contacts
                        WHERE id NOT IN (SELECT id FROM in_flight) ORDER BY id LIMIT 1)
                    """)
                if not evicted.rowcount:
                    return None
            inserted = db.execute("""
                INSERT INTO contacts(action_id, event_id, port, context, expression, receipt)
                VALUES (?, ?, ?, ?, ?, ?)
                """, expected)
            return CONTACT_ID_BASE + inserted.lastrowid
