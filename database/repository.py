"""Data-access layer. All SQL lives here."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .db import connect, init_db, transaction
from .models import Analysis, Category, Collection, Paper


class Repository:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        self.conn: sqlite3.Connection = connect(db_path)
        init_db(self.conn)

    # ------------------------------------------------------------------ papers
    def find_by_hash(self, file_hash: str) -> Paper | None:
        row = self.conn.execute("SELECT * FROM papers WHERE file_hash = ?", (file_hash,)).fetchone()
        return self._hydrate(Paper.from_row(row)) if row else None

    def find_by_title(self, title: str) -> Paper | None:
        """Match on a normalised title (catches the same paper saved as a different file)."""
        import re
        norm = re.sub(r"[^a-z0-9]", "", title.lower())
        if len(norm) < 15:
            return None
        for row in self.conn.execute("SELECT id, title FROM papers"):
            if re.sub(r"[^a-z0-9]", "", row["title"].lower()) == norm:
                return self.get_paper(row["id"])
        return None

    def add_paper(self, meta: dict, filename: str, file_hash: str, file_path: str) -> int:
        with transaction(self.conn):
            cur = self.conn.execute(
                """INSERT INTO papers(title, authors, year, doi, arxiv_id, venue, abstract, keywords,
                                      filename, file_hash, file_path, n_pages, word_count, n_references)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (meta.get("title") or filename, json.dumps(meta.get("authors", [])), meta.get("year"),
                 meta.get("doi"), meta.get("arxiv_id"), meta.get("venue"), meta.get("abstract", ""),
                 json.dumps(meta.get("keywords", [])), filename, file_hash, file_path,
                 meta.get("n_pages", 0), meta.get("word_count", 0), meta.get("n_references", 0)),
            )
            return int(cur.lastrowid)

    def update_paper(self, paper_id: int, **fields) -> None:
        allowed = {"title", "authors", "year", "doi", "arxiv_id", "venue", "abstract", "keywords", "notes"}
        sets, vals = [], []
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k in ("authors", "keywords"):
                v = json.dumps(v)
            sets.append(f"{k} = ?")
            vals.append(v)
        if sets:
            with transaction(self.conn):
                self.conn.execute(f"UPDATE papers SET {', '.join(sets)} WHERE id = ?", (*vals, paper_id))

    def delete_paper(self, paper_id: int) -> None:
        with transaction(self.conn):
            self.conn.execute("DELETE FROM papers WHERE id = ?", (paper_id,))

    def get_paper(self, paper_id: int) -> Paper | None:
        row = self.conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
        return self._hydrate(Paper.from_row(row)) if row else None

    def list_papers(self, query: str = "", category: str | None = None, collection_id: int | None = None,
                    year_range: tuple[int, int] | None = None, order: str = "added_at DESC") -> list[Paper]:
        sql = "SELECT DISTINCT p.* FROM papers p"
        where, args = [], []
        if category:
            sql += " JOIN paper_categories pc ON pc.paper_id = p.id JOIN categories c ON c.id = pc.category_id"
            where.append("c.name = ?")
            args.append(category)
        if collection_id:
            sql += " JOIN collection_papers cp ON cp.paper_id = p.id"
            where.append("cp.collection_id = ?")
            args.append(collection_id)
        if query:
            q = f"%{query.lower()}%"
            where.append("(lower(p.title) LIKE ? OR lower(p.abstract) LIKE ? OR lower(p.authors) LIKE ? OR lower(p.keywords) LIKE ?)")
            args += [q, q, q, q]
        if year_range:
            where.append("(p.year IS NULL OR p.year BETWEEN ? AND ?)")
            args += list(year_range)
        if where:
            sql += " WHERE " + " AND ".join(where)
        safe_order = order if order in {"added_at DESC", "added_at ASC", "year DESC", "year ASC", "title ASC"} else "added_at DESC"
        sql += f" ORDER BY p.{safe_order}"
        return [self._hydrate(Paper.from_row(r)) for r in self.conn.execute(sql, args).fetchall()]

    def count_papers(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]

    def _hydrate(self, p: Paper) -> Paper:
        p.categories = [(r["name"], r["score"], r["source"]) for r in self.conn.execute(
            """SELECT c.name, pc.score, pc.source FROM paper_categories pc JOIN categories c ON c.id = pc.category_id
               WHERE pc.paper_id = ? ORDER BY pc.score DESC""", (p.id,))]
        p.collections = [r["name"] for r in self.conn.execute(
            """SELECT c.name FROM collection_papers cp JOIN collections c ON c.id = cp.collection_id
               WHERE cp.paper_id = ? ORDER BY c.name""", (p.id,))]
        return p

    # ---------------------------------------------------------------- analyses
    def save_analysis(self, paper_id: int, **parts) -> None:
        cols = [k for k in ("summary", "insights", "limitations", "llm", "info") if k in parts]
        if not cols:
            return
        existing = self.conn.execute("SELECT 1 FROM analyses WHERE paper_id = ?", (paper_id,)).fetchone()
        with transaction(self.conn):
            if existing:
                sets = ", ".join(f"{c} = ?" for c in cols)
                self.conn.execute(f"UPDATE analyses SET {sets}, updated_at = datetime('now') WHERE paper_id = ?",
                                  (*[json.dumps(parts[c]) for c in cols], paper_id))
            else:
                self.conn.execute(f"INSERT INTO analyses(paper_id, {', '.join(cols)}) VALUES (?{', ?' * len(cols)})",
                                  (paper_id, *[json.dumps(parts[c]) for c in cols]))

    def get_analysis(self, paper_id: int) -> Analysis | None:
        row = self.conn.execute("SELECT * FROM analyses WHERE paper_id = ?", (paper_id,)).fetchone()
        return Analysis.from_row(row) if row else None

    # ------------------------------------------------------------ pages/chunks
    def save_pages(self, paper_id: int, pages: list[tuple[int, str, bool]]) -> None:
        with transaction(self.conn):
            self.conn.execute("DELETE FROM pages WHERE paper_id = ?", (paper_id,))
            self.conn.executemany("INSERT INTO pages(paper_id, page_number, text, ocr) VALUES (?,?,?,?)",
                                  [(paper_id, n, t, int(o)) for n, t, o in pages])

    def get_pages(self, paper_id: int) -> list[tuple[int, str]]:
        return [(r["page_number"], r["text"]) for r in self.conn.execute(
            "SELECT page_number, text FROM pages WHERE paper_id = ? ORDER BY page_number", (paper_id,))]

    def save_chunks(self, paper_id: int, chunks: list[dict]) -> None:
        with transaction(self.conn):
            self.conn.execute("DELETE FROM chunks WHERE paper_id = ?", (paper_id,))
            self.conn.executemany(
                "INSERT INTO chunks(paper_id, chunk_index, page, page_end, section, text) VALUES (?,?,?,?,?,?)",
                [(paper_id, c["chunk_index"], c["page"], c.get("page_end") or c["page"], c["section"], c["text"]) for c in chunks])

    def get_chunks(self, paper_ids: list[int] | None = None) -> list[dict]:
        sql = "SELECT * FROM chunks"
        args: list = []
        if paper_ids:
            sql += f" WHERE paper_id IN ({','.join('?' * len(paper_ids))})"
            args = list(paper_ids)
        return [dict(r) for r in self.conn.execute(sql + " ORDER BY paper_id, chunk_index", args)]

    # -------------------------------------------------------------- categories
    def seed_categories(self, defs: list[dict]) -> None:
        with transaction(self.conn):
            for d in defs:
                self.conn.execute(
                    "INSERT OR IGNORE INTO categories(name, description, keywords, is_custom) VALUES (?,?,?,0)",
                    (d["name"], d.get("description", ""), json.dumps(d.get("keywords", []))))

    def list_categories(self) -> list[Category]:
        return [Category.from_row(r) for r in self.conn.execute("SELECT * FROM categories ORDER BY is_custom, name")]

    def add_category(self, name: str, description: str = "", keywords: list[str] | None = None) -> int:
        with transaction(self.conn):
            cur = self.conn.execute("INSERT INTO categories(name, description, keywords, is_custom) VALUES (?,?,?,1)",
                                    (name.strip(), description, json.dumps(keywords or [])))
            return int(cur.lastrowid)

    def delete_category(self, category_id: int) -> None:
        with transaction(self.conn):
            self.conn.execute("DELETE FROM categories WHERE id = ? AND is_custom = 1", (category_id,))

    def set_paper_categories(self, paper_id: int, scores: list[tuple[str, float]], source: str = "auto") -> None:
        ids = {c.name: c.id for c in self.list_categories()}
        with transaction(self.conn):
            if source == "auto":
                self.conn.execute("DELETE FROM paper_categories WHERE paper_id = ? AND source = 'auto'", (paper_id,))
            for name, score in scores:
                if name in ids:
                    self.conn.execute(
                        """INSERT INTO paper_categories(paper_id, category_id, score, source) VALUES (?,?,?,?)
                           ON CONFLICT(paper_id, category_id) DO UPDATE SET score = excluded.score,
                           source = CASE WHEN paper_categories.source = 'manual' THEN 'manual' ELSE excluded.source END""",
                        (paper_id, ids[name], float(score), source))

    def remove_paper_category(self, paper_id: int, category_name: str) -> None:
        with transaction(self.conn):
            self.conn.execute("""DELETE FROM paper_categories WHERE paper_id = ? AND category_id =
                                 (SELECT id FROM categories WHERE name = ?)""", (paper_id, category_name))

    def category_counts(self) -> dict[str, int]:
        return {r["name"]: r["n"] for r in self.conn.execute(
            """SELECT c.name, COUNT(pc.paper_id) n FROM categories c
               LEFT JOIN paper_categories pc ON pc.category_id = c.id GROUP BY c.id ORDER BY n DESC""")}

    # ------------------------------------------------------------- collections
    def create_collection(self, name: str, description: str = "") -> int:
        with transaction(self.conn):
            cur = self.conn.execute("INSERT INTO collections(name, description) VALUES (?,?)", (name.strip(), description))
            return int(cur.lastrowid)

    def list_collections(self) -> list[Collection]:
        out = []
        for r in self.conn.execute("SELECT * FROM collections ORDER BY name"):
            ids = [x[0] for x in self.conn.execute("SELECT paper_id FROM collection_papers WHERE collection_id = ?", (r["id"],))]
            out.append(Collection(r["id"], r["name"], r["description"] or "", r["created_at"], ids))
        return out

    def delete_collection(self, collection_id: int) -> None:
        with transaction(self.conn):
            self.conn.execute("DELETE FROM collections WHERE id = ?", (collection_id,))

    def add_to_collection(self, collection_id: int, paper_ids: list[int]) -> None:
        with transaction(self.conn):
            self.conn.executemany("INSERT OR IGNORE INTO collection_papers(collection_id, paper_id) VALUES (?,?)",
                                  [(collection_id, pid) for pid in paper_ids])

    def remove_from_collection(self, collection_id: int, paper_id: int) -> None:
        with transaction(self.conn):
            self.conn.execute("DELETE FROM collection_papers WHERE collection_id = ? AND paper_id = ?",
                              (collection_id, paper_id))

    def close(self) -> None:
        self.conn.close()


def get_repository(db_path: str | Path | None = None) -> Repository:
    """Create a repository and make sure built-in categories exist."""
    if db_path is None:
        from config import DB_PATH
        db_path = DB_PATH
    repo = Repository(db_path)
    from ai_engine.research_classifier import BUILTIN_CATEGORIES
    repo.seed_categories(BUILTIN_CATEGORIES)
    return repo
