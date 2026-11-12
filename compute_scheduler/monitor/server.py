"""Loopback dashboard with single-use policy tokens and same-origin enforcement."""
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import urlsplit
from compute_scheduler.adapters import collect_all
from compute_scheduler.policy.core import PolicyStore, Rejected, diff, effective, runtime_edit, require
from compute_scheduler.storage import read
from . import demo
from .history import History
from .timeline import build
from .statistics import annotate


class App:
    def __init__(self, policy, state, is_demo=False):
        self.store, self.state, self.demo = PolicyStore(policy), Path(state), is_demo
        self.policy = demo.policy() if is_demo else self.store.load()
        self.previous = None
        self.tokens, self.lock = {}, threading.RLock()
        self.history = None if is_demo else History(self.state / 'history.sqlite3')
        self.cached, self.cached_at = None, 0

    def snapshot(self):
        with self.lock:
            if self.demo:
                self.cached = annotate(self.policy, demo.snapshot(self.policy), self.cached)
                return self.cached
            if time.time() - self.cached_at < 10 and self.cached:
                return self.cached
            self.policy = self.store.load()
            jobs = read(self.state / 'queue.json', {})
            for j in jobs.values():
                if j['state'] in ('running', 'placed'):
                    j['progress'] = read(self.state / 'progress' / (j['name'] + '.json'), j.get('progress', {}))
                    j['metrics'] = read(self.state / 'metrics' / (j['name'] + '.json'), j.get('metrics', {}))
            snap = dict(ts=time.time(), demo=False, machines=collect_all(self.policy), jobs=jobs)
            leases = read(self.state / 'keepers.json', {})
            for n, lease in leases.items():
                if n in snap['machines']:
                    snap['machines'][n].update(lease)
            annotate(self.policy, snap, self.cached)
            self.history.add(snap)
            snap['timeline'], snap['unscheduled'] = build(self.policy, jobs, self.history.read(), snap['ts'])
            self.cached, self.cached_at = snap, time.time()
            return snap

    def view(self):
        p = self.policy if self.demo else self.store.load()
        return dict(policy=p, effective={n: effective(p, n) for n in p['machines']}, demo=self.demo)

    def token(self):
        with self.lock:
            self.tokens = {t: ts for t, ts in self.tokens.items() if time.time()-ts < 120}
            token = secrets.token_urlsafe(32); self.tokens[token] = time.time()
            return token

    def edit(self, token, proposed=None, rollback=False):
        with self.lock:
            age = time.time()-self.tokens.pop(token, 0)
            require(age < 120, 'invalid or expired token', 'reload the policy panel')
            if not self.demo:
                self.policy = self.store.apply(proposed, rollback=rollback)
                self.cached_at = 0
                return self.view()
            if rollback:
                require(self.previous is not None, 'no previous policy', 'apply an edit first')
                proposed = copy.deepcopy(self.previous)
                proposed['revision'] = self.policy['revision']
            runtime_edit(self.policy, proposed)
            require(proposed['revision'] == self.policy['revision'], 'stale revision', 'reload policy')
            self.previous = self.policy
            self.policy = copy.deepcopy(proposed); self.policy['revision'] += 1
            return self.view()


def handler(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def allowed(self):
            expected = f'{self.server.server_address[0]}:{self.server.server_address[1]}'
            require(self.headers.get('Host') == expected, 'untrusted Host', 'open the loopback address printed by the server')
            origin = self.headers.get('Origin')
            if origin:
                require(origin == 'http://' + expected, 'cross-origin request', 'use the dashboard origin')
            require(self.client_address[0] in ('127.0.0.1', '::1'), 'remote writes disabled', 'use an SSH tunnel')

        def send(self, status, value, mime='application/json'):
            body = value.encode() if isinstance(value, str) else json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type', mime + '; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            try:
                self.allowed()
                path = urlsplit(self.path).path
                if path == '/': return self.send(200, Path(__file__).with_name('index.html').read_text(), 'text/html')
                if path == '/api/snapshot': return self.send(200, app.snapshot())
                if path == '/api/policy': return self.send(200, app.view())
                if path == '/api/token': return self.send(200, {'token': app.token()})
                if path == '/api/history': return self.send(200, [] if app.demo else app.history.read())
                return self.send(404, {'error': 'unknown endpoint'})
            except (Rejected, ValueError, OSError) as exc:
                self.send(400, {'error': str(exc)})

        def do_POST(self):
            try:
                self.allowed()
                require(self.headers.get('Origin') is not None, 'Origin required', 'use the dashboard')
                require(self.headers.get('Content-Type', '').split(';')[0] == 'application/json', 'JSON required', 'send application/json')
                length = int(self.headers.get('Content-Length', 0))
                require(0 < length <= 65536, 'invalid request size', 'send a bounded policy document')
                value = json.loads(self.rfile.read(length))
                require(isinstance(value, dict), 'invalid request document', 'send a JSON object')
                path = urlsplit(self.path).path
                require(path in ('/api/policy/apply','/api/policy/rollback'), 'unknown write endpoint', 'use policy apply or rollback')
                return self.send(200, app.edit(self.headers.get('X-Compute-Scheduler-Token', ''), value.get('policy'), path.endswith('rollback')))
            except (Rejected, ValueError, OSError, KeyError, TypeError) as exc:
                self.send(400, {'error': str(exc)})
    return Handler


def make_server(policy, state, is_demo=False, port=8787, bind='127.0.0.1'):
    require(bind == '127.0.0.1', 'non-loopback bind disabled', 'use an authenticated SSH tunnel')
    app = App(policy, state, is_demo)
    return ThreadingHTTPServer((bind, port), handler(app))


def serve(args):
    server = make_server(args.policy, args.state, args.demo, args.port, args.bind)
    print(f'Compute Scheduler: http://{args.bind}:{server.server_port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
