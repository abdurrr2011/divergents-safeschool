"""
SafeSchool — database.py
=========================
Логирование событий в SQLite.

Author: Abdurakhman
"""

import os
import sqlite3
from datetime import datetime


class Database:

    def __init__(self, db_path="data/safeschool.db"):
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self.connection = sqlite3.connect(db_path)
        self.connection.row_factory = sqlite3.Row
        self._create_tables()
        print(f"[OK] База данных: {db_path}")

    def _create_tables(self):
        c = self.connection.cursor()

        c.execute('''
            CREATE TABLE IF NOT EXISTS access_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_name TEXT,
                is_known INTEGER DEFAULT 0,
                confidence REAL,
                timestamp TEXT DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        self.connection.commit()

    def log_detection(self, name, is_known, confidence):
        """Записать факт распознавания."""
        self.connection.cursor().execute(
            'INSERT INTO access_log (person_name, is_known, confidence) VALUES (?, ?, ?)',
            (name, int(is_known), round(confidence, 4))
        )
        self.connection.commit()

    def get_recent(self, limit=20):
        """Последние записи."""
        rows = self.connection.cursor().execute(
            'SELECT * FROM access_log ORDER BY id DESC LIMIT ?', (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def count_today(self):
        """Сколько распознаваний сегодня."""
        today = datetime.now().strftime("%Y-%m-%d")
        row = self.connection.cursor().execute(
            'SELECT COUNT(*) FROM access_log WHERE DATE(timestamp) = ?', (today,)
        ).fetchone()
        return row[0]

    def close(self):
        if self.connection:
            self.connection.close()
            self.connection = None
