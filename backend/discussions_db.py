"""
Persistence layer for ScholarGraph: Peer Discussions, Users, and Synced Reading Libraries.
Uses Neon Lakebase Postgres (direct unpooled DDL + PgBouncer pooled runtime queries) when
DATABASE_URL is configured, falling back automatically to local SQLite offline.
"""

import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from backend.auth import hash_password, verify_password

load_dotenv()

COMMENT_COLUMNS = "id, paper_id, author_name, author_role, content, upvotes, created_at"
USER_PUBLIC_COLUMNS = "id, full_name, email, role, created_at"
VALID_STATUSES = {"to_read", "reading", "completed"}

STARTER_THREADS: Dict[str, List[Tuple[str, str, str, int]]] = {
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


def get_default_db_path() -> str:
    return os.getenv("DISCUSSIONS_DB_PATH") or os.path.join("data", "processed", "discussions.db")


def _is_postgres_url(url: Optional[str]) -> bool:
    clean = (url or "").strip()
    return clean.startswith(("postgres://", "postgresql://")) and "your_" not in clean


def _sanitize_comment_fields(author_name: str, content: str, author_role: str) -> Tuple[str, str, str]:
    clean_author = (author_name or "Anonymous Researcher").strip()[:50]
    clean_role = (author_role or "Student Researcher").strip()[:40]
    clean_content = (content or "").strip()[:1200]
    if not clean_content:
        raise ValueError("Comment content cannot be empty.")
    return clean_author, clean_role, clean_content


def _normalize_email(email: str) -> str:
    clean = (email or "").strip().lower()
    if "@" not in clean or "." not in clean.split("@", 1)[-1] or len(clean) < 5:
        raise ValueError("Please enter a valid email address.")
    return clean[:120]


def _normalize_library_payload(item: Dict[str, Any]) -> Tuple[str, str, str, str]:
    paper_id = str(item.get("paperId") or item.get("paper_id") or "").strip()[:80]
    if not paper_id:
        raise ValueError("Missing paperId for library item.")
    status = str(item.get("status") or "to_read").strip().lower()
    if status not in VALID_STATUSES:
        status = "to_read"
    note = str(item.get("note") or "").strip()[:2000]
    snapshot = {
        "paperId": paper_id,
        "title": str(item.get("title") or "Untitled")[:400],
        "year": item.get("year"),
        "citationCount": int(item.get("citationCount") or 0),
        "authors": list(item.get("authors") or [])[:15],
        "venue": str(item.get("venue") or "")[:200],
        "abstract": str(item.get("abstract") or "")[:2000],
    }
    return paper_id, json.dumps(snapshot, ensure_ascii=False), status, note


class DiscussionStore:
    """Manages persistent discussions, researcher accounts, and synced reading libraries."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        database_url: Optional[str] = None,
        unpooled_url: Optional[str] = None,
    ):
        env_pg_url = (database_url or os.getenv("DATABASE_URL") or "").strip()
        # Honor explicit db_path overrides (e.g., isolated SQLite tests) before env DATABASE_URL
        self.use_postgres = bool(db_path is None and _is_postgres_url(env_pg_url))
        self.backend_name = "neon-postgres" if self.use_postgres else "sqlite"

        self._pg_pool = None
        self.db_path = db_path or get_default_db_path()
        self.database_url = env_pg_url if self.use_postgres else None
        self.direct_url = (
            (unpooled_url or os.getenv("DATABASE_URL_UNPOOLED") or self.database_url or "").strip()
            if self.use_postgres
            else None
        )

        if self.use_postgres:
            self._init_pg_schema()
            self._init_pg_pool()
        else:
            parent = os.path.dirname(self.db_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            self._init_sqlite_schema()

    def _schema_ddl(self, pk_column: str) -> List[str]:
        return [
            f"""
            CREATE TABLE IF NOT EXISTS paper_comments (
                id {pk_column},
                paper_id TEXT NOT NULL,
                author_name TEXT NOT NULL,
                author_role TEXT NOT NULL DEFAULT 'Researcher',
                content TEXT NOT NULL,
                upvotes INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_comments_paper_id ON paper_comments(paper_id)",
            f"""
            CREATE TABLE IF NOT EXISTS users (
                id {pk_column},
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                role TEXT NOT NULL DEFAULT 'CS Undergraduate',
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_users_email ON users(email)",
            f"""
            CREATE TABLE IF NOT EXISTS user_library (
                id {pk_column},
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                paper_id TEXT NOT NULL,
                paper_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'to_read',
                note TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                UNIQUE(user_id, paper_id)
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_library_user_id ON user_library(user_id)",
        ]

    def _init_pg_schema(self) -> None:
        """Runs idempotent DDL over Neon's direct (unpooled) endpoint."""
        import psycopg

        with psycopg.connect(self.direct_url, connect_timeout=15) as conn:
            for stmt in self._schema_ddl("INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY"):
                conn.execute(stmt)
            conn.commit()

    def _init_pg_pool(self) -> None:
        """Creates a pooled PgBouncer connection pool with scale-to-zero health checks."""
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        self._pg_pool = ConnectionPool(
            conninfo=self.database_url,
            min_size=1,
            max_size=8,
            timeout=15.0,
            check=ConnectionPool.check_connection,
            kwargs={"row_factory": dict_row},
            open=True,
        )

    @contextmanager
    def _connect_sqlite(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
        finally:
            conn.close()

    def _init_sqlite_schema(self) -> None:
        with self._connect_sqlite() as conn:
            for stmt in self._schema_ddl("INTEGER PRIMARY KEY AUTOINCREMENT"):
                conn.execute(stmt)
            conn.commit()

    def _adapt(self, sql: str) -> str:
        return sql if self.use_postgres else sql.replace("%s", "?")

    def _fetch_one(self, sql: str, params: Tuple[Any, ...] = ()) -> Optional[Dict[str, Any]]:
        adapted = self._adapt(sql)
        if self.use_postgres:
            with self._pg_pool.connection() as conn:
                row = conn.execute(adapted, params).fetchone()
                return dict(row) if row else None
        with self._connect_sqlite() as conn:
            row = conn.execute(adapted, params).fetchone()
            return dict(row) if row else None

    def _fetch_all(self, sql: str, params: Tuple[Any, ...] = ()) -> List[Dict[str, Any]]:
        adapted = self._adapt(sql)
        if self.use_postgres:
            with self._pg_pool.connection() as conn:
                rows = conn.execute(adapted, params).fetchall()
                return [dict(r) for r in rows]
        with self._connect_sqlite() as conn:
            rows = conn.execute(adapted, params).fetchall()
            return [dict(r) for r in rows]

    def _execute_write(self, sql: str, params: Tuple[Any, ...] = ()) -> int:
        adapted = self._adapt(sql)
        if self.use_postgres:
            with self._pg_pool.connection() as conn:
                cur = conn.execute(adapted, params)
                conn.commit()
                return cur.rowcount
        with self._connect_sqlite() as conn:
            cur = conn.execute(adapted, params)
            conn.commit()
            return cur.rowcount

    # ==========================================
    # DISCUSSIONS / PEER COMMENTS
    # ==========================================

    def seed_starter_discussions(self, titles_lookup: Dict[str, str]) -> None:
        """Populates initial starter threads on popular demo papers if the DB is empty."""
        cnt_row = self._fetch_one("SELECT COUNT(*) AS cnt FROM paper_comments")
        if cnt_row and int(cnt_row["cnt"]) > 0:
            return

        now = datetime.now(timezone.utc).isoformat()
        rows_to_insert = []
        for title_key, entries in STARTER_THREADS.items():
            pid = titles_lookup.get(title_key)
            if pid:
                for author, role, text, ups in entries:
                    rows_to_insert.append((pid, author, role, text, ups, now))
        if not rows_to_insert:
            return

        sql = self._adapt(
            """
            INSERT INTO paper_comments (paper_id, author_name, author_role, content, upvotes, created_at)
            VALUES (%s, %s, %s, %s, %s, %s)
            """
        )
        if self.use_postgres:
            with self._pg_pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.executemany(sql, rows_to_insert)
                conn.commit()
        else:
            with self._connect_sqlite() as conn:
                conn.executemany(sql, rows_to_insert)
                conn.commit()

    def get_comments(self, paper_id: str) -> List[Dict[str, Any]]:
        return self._fetch_all(
            f"""
            SELECT {COMMENT_COLUMNS}
            FROM paper_comments
            WHERE paper_id = %s
            ORDER BY upvotes DESC, id DESC
            """,
            (paper_id,),
        )

    def get_counts(self, paper_ids: List[str]) -> Dict[str, int]:
        if not paper_ids:
            return {}
        if self.use_postgres:
            rows = self._fetch_all(
                "SELECT paper_id, COUNT(*) AS cnt FROM paper_comments WHERE paper_id = ANY(%s) GROUP BY paper_id",
                (list(paper_ids),),
            )
            return {r["paper_id"]: int(r["cnt"]) for r in rows}

        placeholders = ",".join("?" for _ in paper_ids)
        with self._connect_sqlite() as conn:
            rows = conn.execute(
                f"SELECT paper_id, COUNT(*) AS cnt FROM paper_comments WHERE paper_id IN ({placeholders}) GROUP BY paper_id",
                tuple(paper_ids),
            ).fetchall()
            return {r["paper_id"]: int(r["cnt"]) for r in rows}

    def add_comment(
        self, paper_id: str, author_name: str, content: str, author_role: str = "Student Researcher"
    ) -> Dict[str, Any]:
        clean_author, clean_role, clean_content = _sanitize_comment_fields(
            author_name, content, author_role
        )
        now = datetime.now(timezone.utc).isoformat()
        params = (paper_id, clean_author, clean_role, clean_content, now)

        if self.use_postgres:
            row = self._fetch_one(
                f"""
                INSERT INTO paper_comments (paper_id, author_name, author_role, content, upvotes, created_at)
                VALUES (%s, %s, %s, %s, 0, %s)
                RETURNING {COMMENT_COLUMNS}
                """,
                params,
            )
            return row

        with self._connect_sqlite() as conn:
            cur = conn.execute(
                """
                INSERT INTO paper_comments (paper_id, author_name, author_role, content, upvotes, created_at)
                VALUES (?, ?, ?, ?, 0, ?)
                """,
                params,
            )
            conn.commit()
            row = conn.execute(
                f"SELECT {COMMENT_COLUMNS} FROM paper_comments WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return dict(row)

    def upvote_comment(self, comment_id: int) -> Dict[str, Any]:
        if self.use_postgres:
            with self._pg_pool.connection() as conn:
                row = conn.execute(
                    f"""
                    UPDATE paper_comments
                    SET upvotes = upvotes + 1
                    WHERE id = %s
                    RETURNING {COMMENT_COLUMNS}
                    """,
                    (comment_id,),
                ).fetchone()
                conn.commit()
                if not row:
                    raise KeyError("Comment not found.")
                return dict(row)

        with self._connect_sqlite() as conn:
            cur = conn.execute(
                "UPDATE paper_comments SET upvotes = upvotes + 1 WHERE id = ?",
                (comment_id,),
            )
            conn.commit()
            if cur.rowcount == 0:
                raise KeyError("Comment not found.")
            row = conn.execute(
                f"SELECT {COMMENT_COLUMNS} FROM paper_comments WHERE id = ?",
                (comment_id,),
            ).fetchone()
            return dict(row)

    def delete_comment(self, comment_id: int) -> bool:
        return self._execute_write("DELETE FROM paper_comments WHERE id = %s", (comment_id,)) > 0

    # ==========================================
    # RESEARCHER ACCOUNTS & LIBRARY SYNC
    # ==========================================

    def create_user(
        self, full_name: str, email: str, password: str, role: str = "CS Undergraduate"
    ) -> Dict[str, Any]:
        clean_name = (full_name or "").strip()[:60]
        if len(clean_name) < 2:
            raise ValueError("Full name must be at least 2 characters.")
        clean_email = _normalize_email(email)
        clean_role = (role or "CS Undergraduate").strip()[:40]
        pw_hash = hash_password(password)
        now = datetime.now(timezone.utc).isoformat()
        params = (clean_name, clean_email, clean_role, pw_hash, now)

        try:
            if self.use_postgres:
                with self._pg_pool.connection() as conn:
                    row = conn.execute(
                        f"""
                        INSERT INTO users (full_name, email, role, password_hash, created_at)
                        VALUES (%s, %s, %s, %s, %s)
                        RETURNING {USER_PUBLIC_COLUMNS}
                        """,
                        params,
                    ).fetchone()
                    conn.commit()
                    return dict(row)

            with self._connect_sqlite() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO users (full_name, email, role, password_hash, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    params,
                )
                conn.commit()
                row = conn.execute(
                    f"SELECT {USER_PUBLIC_COLUMNS} FROM users WHERE id = ?",
                    (cur.lastrowid,),
                ).fetchone()
                return dict(row)
        except Exception as e:
            msg = str(e).lower()
            if "unique" in msg or "duplicate" in msg or isinstance(e, sqlite3.IntegrityError):
                raise ValueError("An account with this email already exists.") from e
            raise

    def authenticate_user(self, email: str, password: str) -> Optional[Dict[str, Any]]:
        clean_email = (email or "").strip().lower()
        if not clean_email or not password:
            return None
        row = self._fetch_one(
            f"SELECT {USER_PUBLIC_COLUMNS}, password_hash FROM users WHERE email = %s",
            (clean_email,),
        )
        if not row or not verify_password(password, row["password_hash"]):
            return None
        row.pop("password_hash", None)
        return row

    def get_user_by_id(self, user_id: int) -> Optional[Dict[str, Any]]:
        return self._fetch_one(
            f"SELECT {USER_PUBLIC_COLUMNS} FROM users WHERE id = %s",
            (int(user_id),),
        )

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        clean_email = (email or "").strip().lower()
        if not clean_email:
            return None
        return self._fetch_one(
            f"SELECT {USER_PUBLIC_COLUMNS} FROM users WHERE email = %s",
            (clean_email,),
        )

    def get_or_create_oauth_user(
        self, full_name: str, email: str, role: str = "Google Scholar"
    ) -> Dict[str, Any]:
        """Links an OAuth-verified email to an existing Neon user or creates one cleanly."""
        clean_email = _normalize_email(email)
        existing = self.get_user_by_email(clean_email)
        if existing:
            return existing
        display_name = (full_name or clean_email.split("@")[0]).strip()[:60]
        if len(display_name) < 2:
            display_name = "Researcher"
        try:
            return self.create_user(
                full_name=display_name,
                email=clean_email,
                password=secrets.token_urlsafe(24),
                role=role,
            )
        except ValueError:
            existing_after = self.get_user_by_email(clean_email)
            if existing_after:
                return existing_after
            raise

    def delete_user(self, user_id: int) -> bool:
        return self._execute_write("DELETE FROM users WHERE id = %s", (int(user_id),)) > 0

    def get_user_library(self, user_id: int) -> List[Dict[str, Any]]:
        rows = self._fetch_all(
            """
            SELECT paper_id, paper_json, status, note, updated_at
            FROM user_library
            WHERE user_id = %s
            ORDER BY id ASC
            """,
            (int(user_id),),
        )
        items: List[Dict[str, Any]] = []
        for r in rows:
            snap = json.loads(r["paper_json"])
            snap["paperId"] = r["paper_id"]
            snap["status"] = r["status"]
            snap["note"] = r["note"]
            items.append(snap)
        return items

    def upsert_library_item(self, user_id: int, item: Dict[str, Any]) -> Dict[str, Any]:
        paper_id, paper_json, status, note = _normalize_library_payload(item)
        now = datetime.now(timezone.utc).isoformat()
        self._execute_write(
            """
            INSERT INTO user_library (user_id, paper_id, paper_json, status, note, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT(user_id, paper_id) DO UPDATE SET
                paper_json = excluded.paper_json,
                status = excluded.status,
                note = excluded.note,
                updated_at = excluded.updated_at
            """,
            (int(user_id), paper_id, paper_json, status, note, now),
        )
        snap = json.loads(paper_json)
        snap["status"] = status
        snap["note"] = note
        return snap

    def sync_guest_library(self, user_id: int, items: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """Merges guest localStorage items into synced DB without overwriting existing items."""
        if items:
            now = datetime.now(timezone.utc).isoformat()
            sql = self._adapt(
                """
                INSERT INTO user_library (user_id, paper_id, paper_json, status, note, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT(user_id, paper_id) DO NOTHING
                """
            )
            valid_rows = []
            for item in items[:50]:
                try:
                    pid, pjson, status, note = _normalize_library_payload(item)
                    valid_rows.append((int(user_id), pid, pjson, status, note, now))
                except ValueError:
                    continue
            if valid_rows:
                if self.use_postgres:
                    with self._pg_pool.connection() as conn:
                        with conn.cursor() as cur:
                            cur.executemany(sql, valid_rows)
                        conn.commit()
                else:
                    with self._connect_sqlite() as conn:
                        conn.executemany(sql, valid_rows)
                        conn.commit()
        return self.get_user_library(user_id)

    def delete_library_item(self, user_id: int, paper_id: str) -> bool:
        return (
            self._execute_write(
                "DELETE FROM user_library WHERE user_id = %s AND paper_id = %s",
                (int(user_id), str(paper_id)),
            )
            > 0
        )

    def clear_user_library(self, user_id: int) -> int:
        return self._execute_write("DELETE FROM user_library WHERE user_id = %s", (int(user_id),))

    # ==========================================
    # DIAGNOSTICS & LIFECYCLE
    # ==========================================

    def ping(self) -> Dict[str, Any]:
        """Executes a live SELECT check against the active database backend."""
        self._fetch_one("SELECT 1 AS alive")
        cnt_row = self._fetch_one("SELECT COUNT(*) AS cnt FROM paper_comments")
        usr_row = self._fetch_one("SELECT COUNT(*) AS cnt FROM users")
        return {
            "backend": self.backend_name,
            "ok": True,
            "comment_count": int(cnt_row["cnt"]) if cnt_row else 0,
            "user_count": int(usr_row["cnt"]) if usr_row else 0,
        }

    def close(self) -> None:
        """Closes pooled database connections gracefully on server shutdown."""
        if self._pg_pool is not None:
            self._pg_pool.close()
            self._pg_pool = None
