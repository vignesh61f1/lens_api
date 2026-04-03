import sqlite3
import uuid
from datetime import datetime
import os

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "collections.db")


def _conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _conn() as conn:
        # Create table if not exists
        conn.execute("""
            CREATE TABLE IF NOT EXISTS collections (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                path TEXT NOT NULL,
                created_at TEXT NOT NULL,
                processed INTEGER DEFAULT 0,
                image_count INTEGER DEFAULT 0,
                thumbnail_file TEXT
            )
        """)
        
        # Self-healing: Check for missing columns in existing table (Migration)
        try:
            conn.execute("ALTER TABLE collections ADD COLUMN thumbnail_file TEXT")
        except sqlite3.OperationalError:
            pass  # Already exists


def create_collection(name: str, path: str) -> dict:
    cid = str(uuid.uuid4())
    created_at = datetime.utcnow().isoformat()
    with _conn() as conn:
        conn.execute(
            "INSERT INTO collections (id, name, path, created_at) VALUES (?, ?, ?, ?)",
            (cid, name, path, created_at),
        )
    return get_collection(cid)


def list_collections() -> list:
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM collections ORDER BY created_at DESC").fetchall()
    return [dict(r) for r in rows]


def get_collection(cid: str):
    with _conn() as conn:
        row = conn.execute("SELECT * FROM collections WHERE id = ?", (cid,)).fetchone()
    return dict(row) if row else None


def update_collection(cid: str, **kwargs):
    sets = ", ".join(f"{k} = ?" for k in kwargs)
    vals = list(kwargs.values()) + [cid]
    with _conn() as conn:
        conn.execute(f"UPDATE collections SET {sets} WHERE id = ?", vals)


def delete_collection(cid: str):
    with _conn() as conn:
        conn.execute("DELETE FROM collections WHERE id = ?", (cid,))
