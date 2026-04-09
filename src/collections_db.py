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
        
        # Self-healing migrations
        for col_sql in [
            "ALTER TABLE collections ADD COLUMN thumbnail_file TEXT",
            "ALTER TABLE collections ADD COLUMN progress_status TEXT DEFAULT 'idle'",
            "ALTER TABLE collections ADD COLUMN progress_current INTEGER DEFAULT 0",
            "ALTER TABLE collections ADD COLUMN progress_total INTEGER DEFAULT 0",
        ]:
            try:
                conn.execute(col_sql)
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


def update_progress(cid: str, status: str, current: int = 0, total: int = 0):
    with _conn() as conn:
        conn.execute(
            "UPDATE collections SET progress_status=?, progress_current=?, progress_total=? WHERE id=?",
            (status, current, total, cid),
        )


def get_progress_from_db(cid: str) -> dict:
    with _conn() as conn:
        row = conn.execute(
            "SELECT progress_status, progress_current, progress_total FROM collections WHERE id=?", (cid,)
        ).fetchone()
    if not row:
        return {"status": "idle", "percent": 0, "message": ""}
    status = row["progress_status"] or "idle"
    current = row["progress_current"] or 0
    total = row["progress_total"] or 0
    percent = int(current / total * 100) if total > 0 else (100 if status == "done" else 0)
    return {"status": status, "percent": percent, "message": f"{current}/{total} images" if total > 0 else ""}
