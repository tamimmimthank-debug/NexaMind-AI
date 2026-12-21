
import sqlite3
from pathlib import Path
from datetime import datetime
import json

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "nexamind.db"


class NexaMindDatabase:
    def __init__(self, db_path=None):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path) if db_path else DB_PATH
        self.create_tables()

    def connect(self):
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def create_tables(self):
        with self.connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT,
                    created_at TEXT NOT NULL
                )
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS idx_records_category
                ON records(category)
            """)

    def add_record(self, category, content, metadata=None):
        if not category or not content:
            raise ValueError("category এবং content খালি রাখা যাবে না")

        metadata_text = json.dumps(
            metadata or {}, ensure_ascii=False
        )
        created_at = datetime.now().isoformat(timespec="seconds")

        with self.connect() as db:
            cursor = db.execute(
                "INSERT INTO records (category, content, metadata, created_at) VALUES (?, ?, ?, ?)",
                (category, content, metadata_text, created_at)
            )
            return cursor.lastrowid

    def get_records(self, category=None, limit=100):
        limit = max(1, min(int(limit), 1000))

        with self.connect() as db:
            if category:
                rows = db.execute(
                    "SELECT * FROM records WHERE category = ? ORDER BY id DESC LIMIT ?",
                    (category, limit)
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM records ORDER BY id DESC LIMIT ?",
                    (limit,)
                ).fetchall()

        return [self._row_to_dict(row) for row in rows]

    def search_records(self, keyword, category=None, limit=100):
        if not keyword:
            return []

        limit = max(1, min(int(limit), 1000))
        pattern = f"%{keyword}%"

        with self.connect() as db:
            if category:
                rows = db.execute(
                    "SELECT * FROM records WHERE content LIKE ? AND category = ? ORDER BY id DESC LIMIT ?",
                    (pattern, category, limit)
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM records WHERE content LIKE ? ORDER BY id DESC LIMIT ?",
                    (pattern, limit)
                ).fetchall()

        return [self._row_to_dict(row) for row in rows]

    def delete_record(self, record_id):
        with self.connect() as db:
            cursor = db.execute(
                "DELETE FROM records WHERE id = ?", (int(record_id),)
            )
            return cursor.rowcount > 0

    def count_records(self, category=None):
        with self.connect() as db:
            if category:
                row = db.execute(
                    "SELECT COUNT(*) AS total FROM records WHERE category = ?",
                    (category,)
                ).fetchone()
            else:
                row = db.execute(
                    "SELECT COUNT(*) AS total FROM records"
                ).fetchone()
        return row["total"]

    @staticmethod
    def _row_to_dict(row):
        item = dict(row)
        try:
            item["metadata"] = json.loads(item["metadata"] or "{}")
        except json.JSONDecodeError:
            item["metadata"] = {}
        return item
