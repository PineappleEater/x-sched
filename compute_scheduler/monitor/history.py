"""Timestamped telemetry with bounded retention and explicit missing coverage."""
import json
from pathlib import Path
import sqlite3
import time


class History:
    def __init__(self, path, retention_days=7):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path, self.retention = str(path), retention_days * 86400
        with sqlite3.connect(self.path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS samples (ts REAL PRIMARY KEY, payload TEXT NOT NULL)')

    def add(self, snapshot):
        with sqlite3.connect(self.path) as db:
            db.execute('INSERT OR REPLACE INTO samples VALUES (?, ?)', (snapshot['ts'], json.dumps(snapshot, allow_nan=False)))
            db.execute('DELETE FROM samples WHERE ts < ?', (snapshot['ts'] - self.retention,))

    def read(self, start=None):
        with sqlite3.connect(self.path) as db:
            return [json.loads(row[0]) for row in db.execute('SELECT payload FROM samples WHERE ts >= ? ORDER BY ts',
                                                            (start or time.time() - self.retention,))]
