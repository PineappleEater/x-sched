"""The Hub over HTTP: who may ask what, and who answers it. docs/api.md describes the requests."""
from __future__ import annotations

import collections
import dataclasses
import functools
import json
import os
import re
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from . import hub_why
from .agent import sign_reply
from .schema import ALIVE


@dataclasses.dataclass
class Request:
    """What a caller with a key asks for."""
    who: str
    method: str
    parts: list                          # of the address: ['v1', 'task', NAME]
    query: dict                          # {name: [values]}
    data: dict                           # the JSON of the body
    now: float

    def option(self, name):
        """What the address says about `name` behind its question mark, or ''."""
        return self.query.get(name, [''])[0]


def _health(hub):
    """Whether the main loop of the Hub is still going round, and how many jobs each node runs. A watchdog asks this."""
    age, max_age = round(max(0.0, time.time() - hub.last_loop_ts), 2), max(30.0, 5.0 * float(hub.cfg.get('round_s', 2.0)))
    running = collections.Counter(a.host for a in list(hub.attempts.values()) if a.state in ALIVE)
    return 200 if age <= max_age else 503, dict(ok=age <= max_age, loop_age_s=age, max_age_s=max_age, pid=os.getpid(), agent_sha=hub.agent_sha,
                                                hosts=len(hub.hosts), running_total=running.total(), running_by_host=running)


def _answer_without_key(hub, method, path):
    """(status, body) for the two things that a program on the Hub's own machine may read without a key, else None."""
    path = path.split('?', 1)[0]
    if method == 'GET' and path == '/v1/health':
        return _health(hub)
    if method == 'GET' and path.rstrip('/') == '/v1/drive/leases':
        return 200, hub.call(hub.drive.snapshot, time.time())
    return None


def _poll(hub, r):
    """A node reports and gets its commands. With `wait`, the answer is held back until there is one, for at most 25 s."""
    if r.who != (host := r.data['host']) and r.who not in hub.admins:
        return 403, dict(error=f'{r.who} may not poll as {host}')
    news = hub.wake.setdefault(host, threading.Event())
    news.clear()
    cmds = hub.call(hub.op_poll, r.data, r.now)
    wait = min(float(r.data.get('wait', 0)), 25.0)
    if not cmds and wait > 0 and news.wait(wait):
        cmds = hub.pending_cmds(host)
    return 200, dict(cmds=cmds, agent_sha=hub.agent_sha, policy_overrides=hub.agent_policy_overrides(host), now=time.time())


def _keep_telemetry(hub, r):
    if r.who != (host := r.data.get('host')) and r.who not in hub.admins:
        return 403, dict(error=f'{r.who} may not report telemetry as {host}')
    hub.tele[host] = {**r.data, 'recv': r.now}
    return 200, dict(ok=True)


def _attempts(hub, since):
    """The attempts that are alive, and those that have ended since then."""
    return [dict(id=a.id, task=a.task, host=a.host, slot=a.slot, state=a.state, started_ts=a.started_ts,
                 dispatched_ts=a.dispatched_ts, finished_ts=a.finished_ts, rc=a.rc, reason=a.reason)
            for a in list(hub.attempts.values()) if a.state in ALIVE or (a.finished_ts or 0) >= since]


def _code(hub, sha):
    """The code that was packed for a job. Nothing but a SHA-256 is a name for it, so that no name leads to another file."""
    if not re.fullmatch(r'[0-9a-f]{64}', sha) or not os.path.exists(hub.code_path(sha)):
        return 404, dict(error='no such code snapshot')
    with open(hub.code_path(sha), 'rb') as fh:
        return 200, None, fh.read()


def _task(hub, name):
    if name not in hub.tasks:
        return 404, dict(error='no such task: ' + name)
    return 200, hub.call(lambda: hub_why.show(hub, name))


def _answer(hub, r):
    """The answer to a caller with a key: (status, body), or (status, None, bytes) for a file."""
    match r.method, r.parts:                             # the user and every node may ask this, but a node reports and polls only for itself
        case 'POST', ['v1', 'poll']:
            return _poll(hub, r)
        case 'POST', ['v1', 'telemetry']:
            return _keep_telemetry(hub, r)
        case 'GET', ['v1', 'items', job]:
            return 200, hub.call(hub.op_lease, job, r.option('worker'), r.now)
        case 'POST', ['v1', 'items', job, index]:
            return 200, hub.call(hub.op_item, job, int(index), r.data['worker'], r.data.get('rc'), r.now, r.data.get('elapsed'))
        case 'GET', ['v1', 'attempts']:
            return 200, dict(now=r.now, attempts=_attempts(hub, float(r.option('since') or 0)))
        case 'GET', ['v1', 'telemetry']:
            return 200, dict(now=r.now, hosts=hub.tele)
        case 'GET', ['v1', 'agent']:
            return 200, None, hub.agent_code
        case 'GET', ['v1', 'code', sha]:
            return _code(hub, sha)
        case 'GET', ['v1', 'snapshot']:
            return 200, hub.view
        case 'GET', ['v1', 'policy']:
            return 200, hub.call(hub.get_policy)
        case 'GET', ['v1', 'task', *name] if name:
            return _task(hub, '/'.join(name))
        case 'GET', ['v1', 'why', *name] if name:
            return 200, hub_why.why(hub, '/'.join(name), unpin=r.option('unpin') == '1')
        case 'GET', ['v1', 'eta']:
            return 200, {family: eta for family, eta in (hub.view.get('fam_eta') or {}).items() if family.startswith(r.option('family'))}
        case 'GET', ['v1', 'advice']:
            return 200, hub.call(hub.advice)
        case 'GET', ['v1', 'metrics']:
            return 200, hub.call(hub.metrics_snapshot, r.now)
        case 'GET', ['v1', 'drive', 'leases']:
            return 200, hub.call(hub.drive.snapshot, r.now)
        case 'POST', ['v1', 'drive', 'lease']:
            return 200, hub.call(hub.drive.op_lease, {**r.data, 'host': r.data.get('host') or r.who}, r.now)
    if r.who not in hub.admins:
        return 403, dict(error=f'{r.who} is not an admin principal')
    match r.method, r.parts:                             # and this is only for the user
        case 'POST', ['v1', 'code']:
            return 200, hub.put_code(r.data['sha'], r.data['data'])
        case 'POST', ['v1', name] if name in CHANGES:
            return 200, hub.call(hub.as_actor, f"{r.who}:{r.data.get('actor') or '-'}", name, functools.partial(CHANGES[name], hub, r.data, r.now))
    return 404, dict(error='no such endpoint')


# POST v1/<name>. Each of these runs in the Hub's main loop, and the log says who asked for it.
CHANGES = {
    'submit': lambda hub, data, now: hub.op_submit(data['tasks'], now),
    'cancel': lambda hub, data, now: hub.op_cancel(data['task'], now),
    'retry': lambda hub, data, now: hub.op_retry(data['task'], now),
    'update': lambda hub, data, now: hub.op_update(data['task'], data['fields']),
    'family': lambda hub, data, now: hub.op_family(data.get('family', ''), data.get('action', 'list'), data.get('reason'), data.get('kind'), expected=data.get('expected')),
    'stage': lambda hub, data, now: hub.op_stage(data, now),
    'policy': lambda hub, data, now: hub.op_policy(data),
    'portable': lambda hub, data, now: hub.op_portable(data, now),
}


def make_handler(hub):
    """The class that answers the HTTP requests for `hub`."""
    class H(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        reply_key = None                                 # key of the authenticated caller; set per request

        def log_message(self, *a):
            pass

        def reply(self, code, obj, raw=None):
            # Names of files and arguments of commands may hold bytes that are not UTF-8. Without `backslashreplace`, one job with such a
            # name would keep its node from getting any command.
            data = raw if raw is not None else json.dumps(obj, ensure_ascii=False, default=str).encode('utf-8', 'backslashreplace')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json' if raw is None else 'text/x-python')
            self.send_header('Content-Length', str(len(data)))
            if self.reply_key:                           # proves to the caller that this is its own Hub
                self.send_header('X-XK-Reply-Sig', sign_reply(self.reply_key, self.headers.get('X-XK-Sig', ''), code, data))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.route('GET')

        def do_POST(self):
            self.route('POST')

        def route(self, method):
            n = int(self.headers.get('Content-Length') or 0)
            body = self.rfile.read(n) if n else b''
            who = hub.auth(method, self.path, body, self.headers)
            self.reply_key = hub.keys[who] if who else None
            peer_ip = (self.client_address[0] if self.client_address else '')
            if peer_ip in ('127.0.0.1', '::1') and (answer := _answer_without_key(hub, method, self.path)):
                return self.reply(*answer)
            if not who:
                return self.reply(401, dict(error='authentication failed'))
            u = urlparse(self.path)
            parts, query = [unquote(x) for x in u.path.strip('/').split('/')], parse_qs(u.query)
            try:
                if not isinstance(data := json.loads(body or '{}'), dict):
                    raise TypeError('the body has to be a JSON object')
                return self.reply(*_answer(hub, Request(who, method, parts, query, data, time.time())))
            except (KeyError, ValueError, TypeError) as e:
                return self.reply(400, dict(error=f'{type(e).__name__}: {e}'))
    return H


class Server(ThreadingHTTPServer):
    allow_reuse_address = True

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)     # HTTPServer also looks up the host name, which takes seconds with a slow DNS
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


def listen(hub, address):
    """Answer requests at `host:port` from now on."""
    host, _, port = address.rpartition(':')
    server = Server((host, int(port)), make_handler(hub))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(json.dumps(dict(event='hub_listening', addr=f'{host}:{server.server_port}', agent_sha=hub.agent_sha)), flush=True)
