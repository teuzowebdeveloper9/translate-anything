"""Cache de traduções e checkpoints em SQLite (WAL): sobrevive a quedas e a novas sessões."""
from __future__ import annotations

import json
import sqlite3
import zlib
from pathlib import Path

import numpy as np


class Checkpoint:
    def __init__(self, path: Path) -> None:
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS translations(
                key TEXT PRIMARY KEY, source TEXT, tokens TEXT, score REAL, rows INT, cols INT, attention BLOB);
            CREATE TABLE IF NOT EXISTS pages(number INT PRIMARY KEY, status TEXT);
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
        """)

    def get(self, key: str):
        r = self.db.execute("SELECT tokens, score, rows, cols, attention FROM translations WHERE key=?", (key,)).fetchone()
        if not r:
            return None
        att = np.frombuffer(zlib.decompress(r[4]), np.uint8).reshape(r[2], r[3]) / 255.0
        return json.loads(r[0]), r[1], att

    def put_many(self, rows) -> None:
        """rows: (key, texto, tokens, score, atenção)."""
        with self.db:
            for key, src, tokens, score, att in rows:
                q = np.clip(np.asarray(att) * 255, 0, 255).astype(np.uint8)
                self.db.execute("INSERT OR REPLACE INTO translations VALUES(?,?,?,?,?,?,?)",
                                (key, src, json.dumps(tokens, ensure_ascii=False), score, *q.shape, zlib.compress(q.tobytes())))

    def mark_pages(self, numbers, status: str) -> None:
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO pages VALUES(?,?)", [(n, status) for n in numbers])

    def count(self) -> int:
        return self.db.execute("SELECT count(*) FROM translations").fetchone()[0]

    def close(self) -> None:
        self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.db.close()
