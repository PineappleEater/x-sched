"""The web server of the dashboard.

It serves the page in `static/` and answers its requests from what the Hub has said last. `x-sched up` starts it for a
cluster. `x-sched panel` runs it by hand, and `x-sched demo` with an invented cluster.
"""
import argparse
import gzip
import hashlib
import ipaddress
import json
import mimetypes
import os
import signal
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlparse

from .. import __version__
from . import auth as _auth
from . import line_palette as _line_palette
from . import personal as _personal
from .adapter import Adapter, quota_view, rj, SHAPES
from .history import History
from .policy_write import Writes
from .state import Hub, State
from .views import (
    core_payload, FIELDS, history_payload, idle_payload, kpi_history, live, live_gpu, machine_history, public_snapshot, SPANS, timeline, trends,
)

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, 'static')
TYPES = {'.js': 'text/javascript', '.css': 'text/css', '.woff2': 'font/woff2'}
NOT_SIGNED_IN = 'Not signed in. Open the link that `x-sched up` prints.'


class FastThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    request_queue_size = 128
    daemon_threads = True

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)     # HTTPServer also looks up the host name, which takes seconds with a slow DNS
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    """Answers one request. `make_handler` adds what all requests share."""
    protocol_version = 'HTTP/1.1'
    st = writes = dash_cfg = public_dash = personal_cfg = login = None
    origins = ()

    def log_message(self, *a):
        pass

    def send(self, code, data, ctype='application/json; charset=utf-8', cache='no-store', etag=None, extra_headers=None):
        if etag and etag in (self.headers.get('If-None-Match') or ''):
            return self.head(304, {'ETag': etag, 'Cache-Control': cache, 'Vary': 'Accept-Encoding', 'Content-Length': '0'})
        gz = 'gzip' in (self.headers.get('Accept-Encoding') or '') and len(data) > 1400
        data = gzip.compress(data, 5) if gz else data
        self.head(code, {'Content-Type': ctype, 'Content-Length': str(len(data)), 'Cache-Control': cache, 'Vary': 'Accept-Encoding',
                         **({'ETag': etag} if etag else {}), **({'Content-Encoding': 'gzip'} if gz else {}), **(extra_headers or {})})
        self.wfile.write(data)

    def head(self, code, hdr):
        self.send_response(code)
        for k, v in hdr.items():
            self.send_header(k, v)
        self.end_headers()

    def js(self, obj, code=200, *, cache='no-store', extra_headers=None):
        self.send(code, json.dumps(obj, ensure_ascii=False, separators=(',', ':'), default=str).encode('utf-8', 'backslashreplace'),
                  cache=cache, extra_headers=extra_headers)

    def do_GET(self):
        try:
            self.route()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except ValueError as e:                      # a number in the address that is none
            self.js({'error': str(e)}, 400)

    def route(self):
        u = urlparse(self.path)
        p, q = u.path, {k: v[0] for k, v in parse_qs(u.query).items()}
        page = p in ('/', '/index.html')
        if p == '/api/ping':
            return self.js(self.login.ping(q.get('nonce', '')))
        if page and 'token' in q and (self.login.accepts(q['token']) or self.login.allowed(self.headers)):
            rest = urlencode({k: v for k, v in q.items() if k != 'token'})          # keep the token out of the address bar
            return self.head(303, {'Location': '/' + ('?' + rest if rest else ''), 'Set-Cookie': self.login.set_cookie(),
                                   'Cache-Control': 'no-store', 'Content-Length': '0'})
        icon = p in ('/favicon.svg', '/favicon.ico')
        public = icon or p.startswith('/static/') and not p.endswith('.html')
        if not public and not self.login.allowed(self.headers):
            if page:
                text = self.login.page(self.dash_cfg.get('i18n') or {}, self.headers.get('Accept-Language') or '', rejected='token' in q)
                return self.send(401, text, 'text/html; charset=utf-8')
            return self.js({'error': NOT_SIGNED_IN}, 401)
        if page:
            return self.page()
        if icon:
            return self.file('favicon.svg', 'image/svg+xml')
        if p.startswith('/static/'):
            return self.file(p[len('/static/'):])
        if p.startswith('/api/'):
            return self.api(p, q)
        self.js({'error': 'Not found'}, 404)

    def api(self, p, q):
        st, rng = self.st, q.get('range', '30m')
        if p == '/api/personal':
            return self.personal()
        if p == '/api/config.js':
            return self.send(200, f'window.__DASH_CONFIG={self.config()};'.encode(), 'text/javascript; charset=utf-8')
        if p == '/api/dashboard-events':
            return self.events()
        if rng not in SPANS and p != '/api/timeline':
            return self.js({'error': 'Invalid range'}, 400)
        if p == '/api/trends' and q.get('asset') in ('trend-chart.js', 'trend-chart.css'):
            return self.file(q['asset'])
        if p == '/api/trends' and q.get('metric', 'gpu') not in FIELDS:
            return self.js({'error': 'Invalid metric'}, 400)
        answers = {
            '/api/live': lambda: live(st),
            '/api/live-gpu': lambda: live_gpu(st),
            '/api/snapshot': lambda: public_snapshot(st, max(0, int(q.get('offset') or 0)), q.get('machine', 'all'), q.get('category', 'all')),
            '/api/policy': st.policy_payload,
            '/api/kpi-history': lambda: kpi_history(st, rng),
            '/api/trends': lambda: trends(st, rng, q.get('metric', 'gpu'), int(q.get('width') or 1000)),
            '/api/history': lambda: history_payload(st, rng),
            '/api/dashboard-idle': lambda: idle_payload(st, rng),
            '/api/machine-history': lambda: machine_history(st, q.get('host', ''), q.get('range', '1h')),
            '/api/timeline': lambda: timeline(st, q.get('range', '24h'), q.get('begin'), q.get('end'), q.get('res')),
            '/api/card': lambda: dict(SHAPES['card'], name=q.get('name', '')),
            '/api/disk-usage': lambda: {'ts': time.time(), 'hosts': {}},
            '/api/colab-history': lambda: {'sessions': [], 'total': 0},
            '/api/colab-quota': lambda: quota_view((st.policy or {}).get('paid', {}).get('balance_cu')),
            '/api/colab-quota/history': lambda: {'points': []},
            '/api/write-token': lambda: {'token': self.writes.mint()},
        }
        if p in answers:
            return self.js(answers[p]())
        if p.startswith('/api/core'):
            return self.js(core_payload(st))
        if p.startswith('/api/write-tasks/'):
            return self.js(self.writes.tasks.get(p.rsplit('/', 1)[1]) or {'status': 'failed', 'error': 'Task not found'})
        self.js({'error': 'Not found'}, 404)

    def personal(self):
        cfg = self.personal_cfg
        if not cfg.enabled:
            return self.js({'error': 'Not found'}, 404)
        if not cfg.allow_remote and not self.peer().is_loopback:
            return self.js({'error': 'Personal panel restricted to loopback'}, 403)
        try:
            payload = _personal.load_personal_payload(cfg, forbidden_roots=(STATIC, os.path.realpath(os.path.join(HERE, '..', '..'))))
        except _personal.PersonalPrivacyError as exc:
            return self.js({'error': f'personal_payload_rejected_by_privacy_gate: {exc}'}, 503)
        self.js(payload, cache='no-store, private', extra_headers={'X-Content-Type-Options': 'nosniff'})

    def peer(self):
        return ipaddress.ip_address(self.client_address[0].split('%')[0])

    def config(self):
        """What the page knows about the cluster from the start, as JSON that may stand in a script."""
        return json.dumps(dict(self.public_dash, lines=self.st.export_lines()), ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')

    def page(self):
        with open(os.path.join(STATIC, 'index.html'), encoding='utf-8') as f:
            text = f.read()
        boot = f'window.__DASH_CONFIG={self.config()};' + (_auth.RELOAD_ON_401_JS if self.login.required else '')
        text = text.replace('<script src="/api/config.js"></script>', f'<script>{boot}</script>', 1)
        if 'trend-chart.css' not in text and '</head>' in text:
            tc_p = os.path.join(STATIC, 'trend-chart.css')
            tc_v = format(os.stat(tc_p).st_mtime_ns ^ os.stat(tc_p).st_size, 'x')[-10:] if os.path.exists(tc_p) else '1'
            text = text.replace('</head>', f'<link rel="stylesheet" href="/api/trends?asset=trend-chart.css&v={tc_v}"></head>', 1)
        data = text.encode('utf-8')
        self.send(200, data, 'text/html; charset=utf-8', 'no-cache', etag='"' + hashlib.sha256(data).hexdigest()[:16] + '"')

    def file(self, rel, ctype=None):
        f = os.path.realpath(os.path.join(STATIC, rel))
        if os.path.basename(rel) in _personal.BLOCKED_PUBLIC_STATIC_NAMES or not f.startswith(os.path.realpath(STATIC) + os.sep) or not os.path.isfile(f):
            return self.js({'error': 'File not found'}, 404)
        if rel == 'index.html':
            return self.page()
        info, versioned = os.stat(f), 'v' in parse_qs(urlparse(self.path).query)
        cache = 'public, max-age=31536000, immutable' if versioned or f.endswith('.woff2') else 'no-cache'
        ctype = ctype or TYPES.get(os.path.splitext(f)[1]) or mimetypes.guess_type(f)[0] or 'application/octet-stream'
        if not ctype.startswith(('font', 'image')):
            ctype += '; charset=utf-8'
        with open(f, 'rb') as fh:
            self.send(200, fh.read(), ctype, cache, etag='"' + format(info.st_mtime_ns ^ info.st_size, 'x')[-12:] + '"')

    def events(self):
        """SSE change stream: baselines on current snapshot version, pushes `event: changed` on updates, closes after 60s."""
        self.head(200, {'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', 'Connection': 'close'})
        self.close_connection, seen = True, self.st.snap_ver
        try:
            self.wfile.write(b'retry: 1000\n\n')
            self.wfile.flush()
            for _ in range(60):
                time.sleep(1)
                if self.st.snap_ver != seen:                 # Notify only on snapshot changes (skip 1s telemetry ticks)
                    self.wfile.write(b'event: changed\ndata: {}\n\n')
                    self.wfile.flush()
                    seen = self.st.snap_ver
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def do_POST(self):
        p = urlparse(self.path).path
        if not self.login.allowed(self.headers):
            self.close_connection = True             # the body stays unread
            return self.js({'error': NOT_SIGNED_IN}, 401)
        if p == '/api/demo/action' and self.dash_cfg.get('demo') and hasattr(self.st.hub, 'trigger'):
            try:
                n = int(self.headers.get('Content-Length') or 0)
                body = json.loads(self.rfile.read(n)) if 0 < n < 16384 else {}
                return self.js(self.st.hub.trigger(str(body.get('action') or 'reset'), self.st))
            except Exception as e:  # noqa: BLE001
                return self.js({'error': str(e)}, 400)
        try:
            self.check_origin()
            n = int(self.headers.get('Content-Length') or 0)
            if not 0 < n < 32768:
                raise ValueError('Invalid request size')
            body = json.loads(self.rfile.read(n))
            if not isinstance(body, dict):
                raise ValueError('Request body must be a JSON object')
            self.writes.check(self.headers.get('X-Policy-Token', ''))
            out = self.writes.handle(p, body)
            out['token'] = self.writes.mint()
            self.js(out)
        except PermissionError as e:
            self.js({'error': str(e), 'token': ''}, 403)
        except (ValueError, KeyError, TypeError, OSError) as e:
            self.js({'error': str(e), 'token': self.writes.mint()}, 409)

    def check_origin(self):
        """Only the dashboard itself may write, also through a reverse proxy on this machine whose origin is configured."""
        ref = urlparse(self.headers.get('Referer') or '')
        origin = self.headers.get('Origin') or (f'{ref.scheme}://{ref.netloc}' if ref.netloc else '')
        host = self.headers.get('Host', '')
        if origin not in (f'http://{host}', f'https://{host}') and not (self.peer().is_loopback and origin in self.origins):
            raise PermissionError('Origin mismatch')
        if (self.headers.get('Content-Type') or '').split(';')[0] != 'application/json':
            raise PermissionError('JSON content type required')


def make_handler(st, writes, dash_cfg, origins=(), personal_cfg=None, login=None):
    personal_cfg = personal_cfg if personal_cfg is not None else _personal.PersonalPanelConfig(enabled=False)
    shared = dict(st=st, writes=writes, dash_cfg=dash_cfg, public_dash={**dash_cfg, 'personal_panel': personal_cfg.public_client_flags()},
                  origins=origins, personal_cfg=personal_cfg, login=login or _auth.Login(None))
    return type('PanelHandler', (Handler,), shared)


def _default_i18n():
    return rj(os.path.join(HERE, 'i18n.json'), {'zh': {}, 'en': {}})


def _default_dash():
    return {'version': 2, 'machines': {}, 'order': [], 'roles': {}, 'lines': [], 'i18n': _default_i18n()}


def _options(argv):
    ap = argparse.ArgumentParser(prog='x-sched demo' if '--demo' in (argv or ()) else 'x-sched panel', description='x-sched Web Panel (Hub-direct UI + synthetic --demo mode)')
    ap.add_argument('--demo', action='store_true', help='Run with a synthetic 4-node lab cluster (zero hardware/SSH required)')
    ap.add_argument('--hub', default=os.environ.get('XK_HUB', 'http://127.0.0.1:18800'))
    ap.add_argument('--id', default=os.environ.get('XK_ID', 'panel'))
    ap.add_argument('--key-file', default=os.environ.get('XK_KEY_FILE', '~/.xkernel/keys/panel.key'))
    ap.add_argument('--bind', default='127.0.0.1')
    ap.add_argument('--no-login', action='store_true',
                    help='Serve without sign-in. Anyone who can reach the port can then lend GPUs and change policy')
    ap.add_argument('--port', type=int, default=8787)
    ap.add_argument('--db', default=os.path.expanduser('~/.xkernel/panel-history.sqlite'))
    ap.add_argument('--dash-config', default=os.environ.get('CS_DASH_CONFIG', ''),
                    help='Optional JSON defining machine labels, ordering, and line colors')
    ap.add_argument('--policy-template', default='')
    ap.add_argument('--host-alias', action='append', default=[], metavar='HUB=PANEL')
    ap.add_argument('--snap-every', type=float, default=5.0)
    ap.add_argument('--public-origin', action='append', default=[], help='Allowed reverse-proxy Origin URLs for write POSTs')
    ap.add_argument('--enable-personal-panel', action='store_true',
                    help='Opt-in: enable read-only /api/personal backed by private out-of-repo snapshots (default OFF)')
    ap.add_argument('--personal-snapshot', default='', help='Private path to sanitized personal snapshot JSON (outside repo)')
    ap.add_argument('--personal-gcp-config', default='', help='Private path to ~/.xkernel/gcp-accounts.json for read-only GCP summary')
    ap.add_argument('--allow-remote-personal', action='store_true', help='Allow non-loopback clients to read /api/personal')
    return ap.parse_args(argv)


def _demo_state():
    from . import demo
    dash = demo.demo_dash_config(_default_i18n())
    st = State(demo.DemoHub(), History(':memory:'), Adapter(dash, {}), demo.demo_policy_template(dash))
    demo.seed_demo_history(st, minutes=360)
    return st, dash


def _cluster_state(a, key):
    if a.db != ':memory:':
        os.makedirs(os.path.dirname(os.path.abspath(a.db)), exist_ok=True)
    own = os.path.expanduser('~/.xkernel/dashboard.config.json')
    path = a.dash_config or (own if os.path.isfile(own) else '')
    dash = {**_default_dash(), **(rj(path, {}) if path else {})}
    colors = None if a.db == ':memory:' else os.path.join(os.path.dirname(os.path.abspath(a.db)), 'line-colors.json')
    return State(Hub(a.hub, a.id, key), History(a.db), Adapter(dash, dict(x.split('=', 1) for x in a.host_alias if '=' in x)),
                 rj(a.policy_template, {'policy': {}}) if a.policy_template else {'policy': {}},
                 palette=_line_palette.LinePaletteRegistry(path=colors, seeds=dash.get('lines'))), dash


def _read_key(path):
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return f.read().strip() or None


def make_server(argv=None):
    a = _options(argv)
    key = None if a.demo else _read_key(a.key_file)
    st, dash = _demo_state() if a.demo else _cluster_state(a, key)
    threading.Thread(target=st.poll_loop, args=(2.0 if a.demo else a.snap_every,), daemon=True).start()
    dash.setdefault('app_version', __version__)
    personal_cfg = _personal.PersonalPanelConfig.from_sources(
        dash,
        cli_enabled=a.enable_personal_panel,
        cli_snapshot=a.personal_snapshot,
        cli_gcp_config=a.personal_gcp_config,
        cli_allow_remote=a.allow_remote_personal,
        demo=a.demo,
    )
    login = _auth.Login(key, required=not (a.demo or a.no_login))
    srv = FastThreadingHTTPServer(
        (a.bind, a.port),
        make_handler(st, Writes(st), dash, tuple(a.public_origin), personal_cfg=personal_cfg, login=login),
    )
    srv.state = st
    mode = 'DEMO (synthetic 4-node lab)' if a.demo else f'hub={a.hub} db={a.db}'
    query = f'?token={login.token}' if login.required else ''
    print(f'x-sched Panel: http://{a.bind}:{srv.server_port}/{query}  [{mode}]', flush=True)
    return srv


def main(argv=None):
    srv = make_server(argv)

    def _stop(_signum, _frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    try:
        signal.signal(signal.SIGTERM, _stop)
    except (ValueError, OSError):
        pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == '__main__':
    main()
