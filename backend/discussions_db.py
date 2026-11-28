"""
SQLite persistence layer for Paper Discussion & Peer Comments.
Lightweight embedded storage enabling collaborative academic comments and upvotes.
"""

import os
import sqlite3
from datetime import datetime, timezone
from typing import List, Dict, Any


def get_default_db_path() -> str:
    return os.getenv("DISCUSSIONS_DB_PATH") or os.path.join("data", "processed", "discussions.db")


class DiscussionStore:
    """Manages persistent peer discussions and upvotes per paper."""

    def __init__(self, db_path: str = None):
        self.db_path = db_path or get_default_db_path()
        parent = os.path.dirname(self.db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_comments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_id TEXT NOT NULL,
                    author_name TEXT NOT NULL,
                    author_role TEXT NOT NULL DEFAULT 'Researcher',
                    content TEXT NOT NULL,
                    upvotes INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_comments_paper_id ON paper_comments(paper_id)"
            )
            conn.commit()

    def seed_starter_discussions(self, titles_lookup: Dict[str, str]) -> None:
        """Populates initial starter threads on popular demo papers if the DB is empty."""
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM paper_comments").fetchone()[0]
            if count > 0:
                return

            starter_map = {
                "how powerful are graph neural networks?": [
                    (
                        "Aarav Sharma",
                        "3rd Year CS",
                        "Key takeaway: SUM aggregation beats MEAN/MAX for distinguishing graph structures (GIN matches 1-WL isomorphism test).",
                        5,
                    ),
                    (
                        "Prof. Mentor",
                        "Faculty Reviewer",
                        "Great theoretical anchor before reading GraphSAGE or GAT. Pay attention to Section 3 on injective multiset functions.",
                        3,
                    ),
                ],
                "inductive representation learning on large graphs": [
                    (
                        "Neha Verma",
                        "ML Study Group",
                        "GraphSAGE solves transductive GCN's limitation by sampling fixed-size neighborhoods — essential for unseen nodes in production.",
                        4,
                    )
                ],
                "semi-supervised classification with graph convolutional networks": [
                    (
                        "Rohan Kulkarni",
                        "Research Intern",
                        "This is our primary baseline in Ch. 3. Notice the symmetric normalization D^(-1/2) A D^(-1/2) keeps gradients stable across 2 layers.",
                        6,
                    )
                ],
            }

            now = datetime.now(timezone.utc).isoformat()
            rows_to_insert = []
            for title_key, entries in starter_map.items():
                pid = titles_lookup.get(title_key)
                if pid:
                    for author, role, text, ups in entries:
                        rows_to_insert.append((pid, author, role, text, ups, now))

            if rows_to_insert:
                conn.executemany(
                    """
                    INSERT INTO paper_comments (paper_id, author_name, author_role, content, upvotes, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    rows_to_insert,
                )
                conn.commit()

    def get_comments(self, paper_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, paper_id, author_name, author_role, content, upvotes, created_at
                FROM paper_comments
                WHERE paper_id = ?
                ORDER BY upvotes DESC, id DESC
                """,
                (paper_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_counts(self, paper_ids: List[str]) -> Dict[str, int]:
        if not paper_ids:
            return {}
        placeholders = ",".join("?" for _ in paper_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT paper_id, COUNT(*) AS cnt FROM paper_comments WHERE paper_id IN ({placeholders}) GROUP BY paper_id",
                tuple(paper_ids),
            ).fetchall()
            return {r["paper_id"]: int(r["cnt"]) for r in rows}

    def add_comment(
        self, paper_id: str, author_name: str, content: str, author_role: str = "Student Researcher"
    ) -> Dict[str, Any]:
        clean_author = (author_name or "Anonymous Researcher").strip()[:50]
        clean_role = (author_role or "Student Researcher").strip()[:40]
        clean_content = content.strip()[:1200]
        if not clean_content:
            raise ValueError("Comment content cannot be empty.")

        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO paper_comments (paper_id, author_name, author_role, content, upvotes, created_at)
                VALUES (?, ?, ?, ?, 0, ?)
                """,
                (paper_id, clean_author, clean_role, clean_content, now),
            )
            conn.commit()
            row = conn.execute(
                "SELECT id, paper_id, author_name, author_role, content, upvotes, created_at FROM paper_comments WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return dict(row)

    def upvote_comment(self, comment_id: int) -> Dict[str, Any]:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE paper_comments SET upvotes = upvotes + 1 WHERE id = ?",
                (comment_id,),
            )
            conn.commit()
            if cur.rowcount == 0:
                raise KeyError("Comment not found.")
            row = conn.execute(
                "SELECT id, paper_id, author_name, author_role, content, upvotes, created_at FROM paper_comments WHERE id = ?",
                (comment_id,),
            ).fetchone()
            return dict(row)
