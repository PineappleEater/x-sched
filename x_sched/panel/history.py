"""What the dashboard remembers: two hours in memory, a sample every ten seconds, and thirty days in SQLite, one a minute."""
import collections
import json
import sqlite3
import threading
import time

KEEP_S = 30 * 86400
RECENT_S, RECENT_STEP_S, STEP_S = 7200, 10, 60
SCHEMA = '''PRAGMA journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS frame(host TEXT, t INTEGER, data TEXT, PRIMARY KEY(host, t)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS kpi(t INTEGER PRIMARY KEY, data TEXT);
    CREATE TABLE IF NOT EXISTS job(id TEXT PRIMARY KEY, host TEXT, gpu TEXT, start REAL, end REAL, data TEXT);'''


def sample(machine, now):
    """What is kept of a machine at one moment. The fields of a GPU and of a machine are older than most of the code:
    databases of earlier versions have them too."""
    gpus = [{k: g.get(k) for k in ('i', 'total', 'used', 'own', 'other', 'own_by_line', 'util', 'idle')} for g in machine['gpus']]
    utils, total, used = [g['util'] for g in gpus if g['util'] is not None], sum(g['total'] for g in gpus), sum(g['used'] for g in gpus)
    return {'ts': now, 'gpus': gpus, 'n': len(gpus), 'gib': round(total, 2),
            'gpu': round(sum(utils) / len(utils), 2) if utils else None, 'mem': round(100 * used / total, 2) if total else None,
            'own': round(sum(g['own'] for g in gpus), 2), 'running': len(machine['jobs']), 'idle': sum(bool(g['idle']) for g in gpus),
            'cpu': machine.get('cpu_busy_pct'), 'cores': machine.get('cpu_cores'), 'cpu_own': machine.get('cpu_own_cores')}


class History:
    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.executescript(SCHEMA)
        self.recent = collections.defaultdict(lambda: collections.deque(maxlen=RECENT_S // RECENT_STEP_S))
        self.seen, self.latest = 0.0, None
        self.load_recent(time.time())

    def load_recent(self, now):
        """Fill the samples in memory from those of each minute, so that a restart does not empty the charts."""
        for host, minute, data in self.db.execute('SELECT host, t, data FROM frame WHERE t >= ? ORDER BY t', (int(now) - RECENT_S,)).fetchall():
            for ts in range(minute, min(minute + STEP_S, int(now) + 1), RECENT_STEP_S):
                self.recent[host].append(dict(json.loads(data), ts=ts))

    def observe(self, machines, kpi, now):
        samples = {name: sample(machine, now) for name, machine in machines.items() if machine['ok']}
        if not samples or now // RECENT_STEP_S == self.seen // RECENT_STEP_S:
            return
        with self.lock:
            for name, row in samples.items():
                self.recent[name].append(row)
        if self.latest and now // STEP_S != self.seen // STEP_S:
            self.flush()
        self.seen, self.latest = now, (int(now // STEP_S) * STEP_S, samples, kpi)
        with self.lock:
            for name, machine in machines.items():
                for job in machine['jobs']:
                    for n, gpu in enumerate((job['gpu'] or '').split(',')):
                        self.db.execute('INSERT INTO job VALUES (?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET end=excluded.end, data=excluded.data',
                                        (f"{job['attempt']}#{gpu}" if n else job['attempt'], name, gpu or None, job['t0'] or now, now,
                                         json.dumps(job, ensure_ascii=False)))

    def flush(self):
        """Keep the last sample of a minute, and once an hour forget what is too old."""
        minute, samples, kpi = self.latest
        with self.lock:
            self.db.executemany('INSERT OR REPLACE INTO frame VALUES (?,?,?)', [(h, minute, json.dumps(row, ensure_ascii=False)) for h, row in samples.items()])
            self.db.execute('INSERT OR REPLACE INTO kpi VALUES (?,?)', (minute, json.dumps(kpi)))
            if minute % 3600 == 0:
                for table, column in (('frame', 't'), ('kpi', 't'), ('job', 'end')):
                    self.db.execute(f'DELETE FROM {table} WHERE {column} < ?', (minute - KEEP_S,))
            self.db.commit()

    def step(self, begin):
        """The seconds between two samples since `begin`."""
        return RECENT_STEP_S if begin >= time.time() - RECENT_S else STEP_S

    def frames(self, begin, end):
        """The samples of each machine between two moments, the oldest first: {machine: [sample]}."""
        out = collections.defaultdict(list)
        with self.lock:
            if self.step(begin) == RECENT_STEP_S:
                return {h: [row for row in rows if begin <= row['ts'] <= end] for h, rows in self.recent.items()}
            for h, t, data in self.db.execute('SELECT host, t, data FROM frame WHERE t BETWEEN ? AND ? ORDER BY t', (begin, end)):
                out[h].append(dict(json.loads(data), ts=t))
        return out

    def idle_hours(self, begin, end):
        """How long GPUs were idle between two moments, as far as the machines were watched: {machine: GPU hours}."""
        return {h: round(sum(row.get('idle') or 0 for row in rows) * self.step(begin) / 3600, 2) for h, rows in self.frames(begin, end).items()}

    def kpis(self, begin):
        with self.lock:
            return [(t, json.loads(data)) for t, data in self.db.execute('SELECT t, data FROM kpi WHERE t >= ? ORDER BY t', (begin,))]

    def jobs(self, begin, end):
        """The jobs that ran at some time between two moments, once for each of their GPUs: [(machine, GPU, start, end, job)]."""
        with self.lock:
            return [(h, gpu, start, stop, json.loads(data)) for h, gpu, start, stop, data in
                    self.db.execute('SELECT host, gpu, start, end, data FROM job WHERE end >= ? AND start <= ?', (begin, end))]
