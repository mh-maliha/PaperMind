"""SQLite connection and schema management."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE IF NOT EXISTS papers (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    title         TEXT NOT NULL,
    authors       TEXT DEFAULT '[]',
    year          INTEGER,
    doi           TEXT,
    arxiv_id      TEXT,
    venue         TEXT,
    abstract      TEXT DEFAULT '',
    keywords      TEXT DEFAULT '[]',
    filename      TEXT,
    file_hash     TEXT UNIQUE,
    file_path     TEXT,
    n_pages       INTEGER DEFAULT 0,
    word_count    INTEGER DEFAULT 0,
    n_references  INTEGER DEFAULT 0,
    notes         TEXT DEFAULT '',
    added_at      TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS analyses (
    paper_id    INTEGER PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
    summary     TEXT DEFAULT '{}',
    insights    TEXT DEFAULT '{}',
    limitations TEXT DEFAULT '{}',
    llm         TEXT DEFAULT '{}',
    info        TEXT DEFAULT '{}',
    updated_at  TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS pages (
    paper_id    INTEGER REFERENCES papers(id) ON DELETE CASCADE,
    page_number INTEGER,
    text        TEXT,
    ocr         INTEGER DEFAULT 0,
    PRIMARY KEY (paper_id, page_number)
);

CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id    INTEGER REFERENCES papers(id) ON DELETE CASCADE,
    chunk_index INTEGER,
    page        INTEGER,
    page_end    INTEGER,
    section     TEXT,
    text        TEXT
);
CREATE INDEX IF NOT EXISTS idx_chunks_paper ON chunks(paper_id);

CREATE TABLE IF NOT EXISTS categories (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT UNIQUE NOT NULL,
    description TEXT DEFAULT '',
    keywords    TEXT DEFAULT '[]',
    is_custom   INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS paper_categories (
    paper_id    INTEGER REFERENCES papers(id) ON DELETE CASCADE,
    category_id INTEGER REFERENCES categories(id) ON DELETE CASCADE,
    score       REAL DEFAULT 0,
    source      TEXT DEFAULT 'auto',
    PRIMARY KEY (paper_id, category_id)
);

CREATE TABLE IF NOT EXISTS collections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT UNIQUE NOT NULL,
    description TEXT DEFAULT '',
    created_at  TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS collection_papers (
    collection_id INTEGER REFERENCES collections(id) ON DELETE CASCADE,
    paper_id      INTEGER REFERENCES papers(id) ON DELETE CASCADE,
    PRIMARY KEY (collection_id, paper_id)
);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
    conn.commit()


@contextmanager
def transaction(conn: sqlite3.Connection):
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
