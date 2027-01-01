"""The latest answers of the Hub, and what the dashboard derives from them."""
import json
import threading
import time
import urllib.error

from ..gates.goodput import midnight
from ..kernel.agent import Client
from .adapter import alert_rows, queue_rows


class Hub(Client):
    """Hub client for the panel. Only replies signed with the panel's key are shown."""

    def __init__(self, url, who, key):
        super().__init__(url, who, key or b'')
        self.url = self.hub

    def get(self, path, timeout=20.0):
        return self.call('GET', path, timeout=timeout)

    def post(self, path, obj):
        try:
            return 200, self.call('POST', path, obj, timeout=20.0)
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b'{}')
            except ValueError:
                return e.code, {'error': f'HTTP {e.code}'}


def tiles(machines, alerts):
    """The numbers at the top of the overview. The history has them under these names."""
    gpus = [g for row in machines.values() if row['ok'] for g in row['gpus']]
    utils = [g['util'] for g in gpus if g['util'] is not None]
    return {'own_gib': round(sum(g['own'] for g in gpus), 2), 'pool_util': round(sum(utils) / len(utils), 2) if utils else None,
            'idle_cards': sum(g['idle'] for g in gpus), 'total_cards': len(gpus), 'running': sum(len(row['jobs']) for row in machines.values()), 'alerts': alerts}


class State:
    def __init__(self, hub, history, adapter):
        self.hub, self.hist, self.ad = hub, history, adapter
        self.snap, self.telemetry, self.policy = {}, {}, {}
        self.error, self.last_ok, self.version = 'no answer yet', time.time(), 0        # a new version tells the page to ask again
        self.lock, self._view, self._idle = threading.RLock(), None, (0, 0.0)

    def set(self, snap=None, telemetry=None, error=''):
        now = time.time()
        with self.lock:
            if bool(error) != bool(self.error):
                self.version += 1
            self.error, self._view = error, None
            if error:
                return
            self.last_ok = now
            if snap is not None:
                self.snap, self.version = snap, self.version + 1
            if telemetry is not None:
                self.telemetry = telemetry
            view = self.view()
        self.hist.observe(view['machines'], view['kpi'], now)

    def view(self):
        """The rows of the machines, the queue and the alerts, and the numbers of the tiles. Made once for each answer of the Hub."""
        with self.lock:
            if self._view is None:
                machines = self.ad.machines(self.snap, self.telemetry, self.policy, time.time())
                queue, alerts = queue_rows(self.snap, machines, self.ad), alert_rows(self.snap, self.ad)
                if self.error:
                    alerts.insert(0, {'key': 'hub', 'text': f'The Hub at {self.hub.url} does not answer: {self.error}', 'since': self.last_ok, 'level': 'crit',
                                      'line': '', 'machine': ''})
                self._view = {'machines': machines, 'queue': queue, 'alerts': alerts, 'kpi': tiles(machines, len(alerts))}
            return self._view

    def gpus(self):
        """The machines that the dashboard shows, with the numbers of their GPUs: {machine: {number}}."""
        return {**{name: set() for name in self.ad.cfg.get('order') or []}, **{name: {g['i'] for g in row['gpus']} for name, row in self.view()['machines'].items()}}

    def idle_today(self):
        """The hours that GPUs were idle since midnight, all together. Counted again every minute."""
        now = time.time()
        if now // 60 != self._idle[0]:
            self._idle = now // 60, round(sum(self.hist.idle_hours(midnight(now), now).values()), 2)
        return self._idle[1]

    def refresh_policy(self):
        policy = self.hub.get('/v1/policy', timeout=10)
        with self.lock:
            if policy.get('revision', 0) >= self.policy.get('revision', 0):        # a write may have been faster than this answer
                self.policy, self._view = policy, None

    def refresh(self, all=True):
        """Ask the Hub. The numbers of the machines change all the time, the jobs and the policy less often."""
        snap = self.hub.get('/v1/snapshot') if all else None
        if all:
            self.refresh_policy()
        self.set(snap, self.hub.get('/v1/telemetry')['hosts'])

    def poll(self, every=5.0):
        asked = 0.0
        while True:
            try:
                begin = time.time()
                due = begin - asked >= every
                self.refresh(due)
                asked = begin if due else asked          # only now: as long as the Hub has no snapshot for us, each round asks for it
            except Exception as e:  # noqa: BLE001 - whatever went wrong, the page says so and the next round tries again
                self.set(error=f'{type(e).__name__}: {e}'[:300])
            time.sleep(2.0)
