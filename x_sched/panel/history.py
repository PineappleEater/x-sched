"""What the dashboard remembers: two hours in memory, a sample every ten seconds, and thirty days in SQLite, one a minute."""
import collections
import json
import sqlite3
import threading
import time

KEEP_S = 30 * 86400


class History:
    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.executescript('''PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS frame(host TEXT, t INTEGER, data TEXT, PRIMARY KEY(host, t)) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS kpi(t INTEGER PRIMARY KEY, data TEXT);
            CREATE TABLE IF NOT EXISTS job(id TEXT PRIMARY KEY, host TEXT, gpu TEXT, start REAL, end REAL, data TEXT);''')
        self.ring = collections.defaultdict(lambda: collections.deque(maxlen=720))       # 10s samples per host (2h)
        self.acc, self.minute, self.last10, self.cache = {}, None, 0.0, {}
        self._hydrate_ring(time.time())

    def _hydrate_ring(self, now):
        """Preload the last 2h of minute rows from SQLite into the 10s ring so restarts keep short-window trends."""
        rows = self.db.execute('SELECT host, t, data FROM frame WHERE t >= ? ORDER BY t', (int(now) - 7200,)).fetchall()
        max_ts = 0.0
        for h, t, d in rows:
            fr = json.loads(d)
            for off in (0, 10, 20, 30, 40, 50):
                ts = t + off
                if ts <= now:
                    self.ring[h].append(dict(fr, ts=ts))
                    if ts > max_ts:
                        max_ts = ts
        if max_ts and now - max_ts <= 90:
            self.last10 = now                                       # avoid recording a 0-host startup dip right after hydration

    def observe(self, frames, kpi, live, now):
        if now - self.last10 < 10:
            return
        self.last10 = now
        for h, f in frames.items():
            self.ring[h].append(dict(f, ts=now))
        m = int(now // 60) * 60
        if self.minute is not None and m != self.minute:
            self.flush()
        self.minute = m
        self.acc = {'frames': frames, 'kpi': kpi}                 # Keep latest sample per minute (telemetry is already smoothed)
        with self.lock:
            for h, row in live.items():
                for j in row.get('jobs') or []:
                    gpus = str(j['gpu']).split(',') if j.get('gpu') is not None else [None]
                    for k, g in enumerate(gpus):
                        jid = j['attempt'] if k == 0 else f"{j['attempt']}#{g}"
                        jdoc = j if k == 0 and len(gpus) == 1 else dict(j, gpu=g)
                        self.db.execute('INSERT INTO job VALUES (?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET end=excluded.end, data=excluded.data',
                                        (jid, h, g, j['t0'] or now, now, json.dumps(jdoc, ensure_ascii=False)))

    def flush(self):
        with self.lock:
            for h, f in (self.acc.get('frames') or {}).items():
                self.db.execute('INSERT OR REPLACE INTO frame VALUES (?,?,?)', (h, self.minute, json.dumps(f, ensure_ascii=False)))
            if self.acc.get('kpi'):
                self.db.execute('INSERT OR REPLACE INTO kpi VALUES (?,?)', (self.minute, json.dumps(self.acc['kpi'])))
            if self.minute % 3600 == 0:
                cut = self.minute - KEEP_S
                for tb, col in (('frame', 't'), ('kpi', 't'), ('job', 'end')):
                    self.db.execute(f'DELETE FROM {tb} WHERE {col} < ?', (cut,))
            self.db.commit()
        self.cache = {}

    def frames(self, span, now, host=None):
        """Return `{host: [frame...]}`: uses the 10s ring for <= 2h spans and the minute table beyond."""
        if span <= 7200:
            return {h: [f for f in d if f['ts'] >= now - span] for h, d in list(self.ring.items()) if host in (None, h)}
        out = collections.defaultdict(list)
        with self.lock:
            q = 'SELECT host, t, data FROM frame WHERE t >= ?' + (' AND host = ?' if host else '') + ' ORDER BY t'
            for h, t, d in self.db.execute(q, (now - span, host) if host else (now - span,)):
                out[h].append(dict(json.loads(d), ts=t))
        return out

    def kpis(self, span, now):
        with self.lock:
            return [(t, json.loads(d)) for t, d in self.db.execute('SELECT t, data FROM kpi WHERE t >= ? ORDER BY t', (now - span,))]

    def jobs(self, t0, t1):
        with self.lock:
            return [(h, g, s, e, json.loads(d)) for h, g, s, e, d in
                    self.db.execute('SELECT host, gpu, start, end, data FROM job WHERE end >= ? AND start <= ?', (t0, t1))]
