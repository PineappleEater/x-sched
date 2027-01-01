"""The web server of the dashboard.

It serves the page in `static/` and answers its requests from what the Hub has said last. `x-sched up` starts it for a
cluster. `x-sched panel` runs it by hand, and `x-sched demo` with an invented cluster.
"""
import argparse
import contextlib
import gzip
import hashlib
import ipaddress
import json
import mimetypes
import os
import re
import signal
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlparse

from .. import __version__
from ..client import hub_api
from ..cluster import cluster_json
from . import auth as _auth, personal as _personal
from .adapter import Adapter
from .history import KEEP_S, History
from .line_palette import LinePaletteRegistry
from .rules import Writes, rules
from .state import Hub, State
from .views import METRICS, gpu_history, kpi_history, live, snapshot, timeline, trends

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, 'static')
TYPES = {'.js': 'text/javascript', '.css': 'text/css', '.woff2': 'font/woff2'}
ASSET = re.compile(r'(?<=")/static/[^"?]+(?=")')
MAX_POINTS, MAX_BODY = 5000, 32768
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
        for k, v in {**hdr, **({'Connection': 'close'} if self.close_connection else {})}.items():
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
                return self.send(401, self.login.page(*translation(self.headers.get('Accept-Language') or ''), rejected='token' in q), 'text/html; charset=utf-8')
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
        st = self.st
        answers = {
            '/api/live': lambda: live(st),
            '/api/snapshot': lambda: snapshot(st, q.get('category', 'resource'), q.get('machine', 'all'), max(0, int(q.get('offset', 0)))),
            '/api/policy': lambda: rules(st),
            '/api/kpi-history': lambda: kpi_history(st),
            '/api/gpu-history': lambda: gpu_history(st),
            '/api/trends': lambda: self.trends(q),
            '/api/timeline': lambda: timeline(st, *self.window(q)),
            '/api/write-token': lambda: {'token': self.writes.mint()},
        }
        if p in answers:
            return self.js(answers[p]())
        if p == '/api/events':
            return self.events()
        if p == '/api/personal':
            return self.personal()
        self.js({'error': 'Not found'}, 404)

    @staticmethod
    def window(q):
        """The two moments that a chart is about. Without them it is the last day."""
        end = float(q.get('end', time.time()))
        begin = float(q.get('begin', end - 86400))
        if not 0 < end - begin <= 2 * KEEP_S:
            raise ValueError('Invalid time window')
        return begin, end

    def trends(self, q):
        metric, (begin, end), step = q.get('metric', 'gpu'), self.window(q), int(q.get('step', 300))
        if metric not in METRICS or step < 1 or (end - begin) / step > MAX_POINTS:
            raise ValueError('Invalid metric or step')
        return trends(self.st, metric, begin, end, step)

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

    def page(self):
        """The page with the configuration in it, and with addresses for its files that change with their content."""
        names = [os.path.relpath(os.path.join(folder, name), STATIC) for folder, _, files in os.walk(os.path.join(STATIC, 'js')) for name in sorted(files)]
        scripts = {url: self.address(url) for url in (f'/static/{name}' for name in names)}
        head = (f'<script id="config" type="application/json">{in_script(self.public_dash)}</script>'
                f'<script type="importmap">{in_script({"imports": scripts})}</script>'
                + ''.join(f'<link rel="modulepreload" href="{url}">' for url in scripts.values())
                + (f'<script>{_auth.RELOAD_ON_401_JS}</script>' if self.login.required else ''))
        with open(os.path.join(STATIC, 'index.html'), encoding='utf-8') as f:
            text = ASSET.sub(lambda m: self.address(m[0]), f.read()).replace('</head>', head + '</head>', 1)
        data = text.encode('utf-8')
        self.send(200, data, 'text/html; charset=utf-8', 'no-cache', etag='"' + hashlib.sha256(data).hexdigest()[:16] + '"')

    @staticmethod
    def address(url):
        """The address of a static file with its version, so that browsers can keep the file for good."""
        info = os.stat(os.path.join(STATIC, url.removeprefix('/static/')))
        return f'{url}?v={info.st_mtime_ns ^ info.st_size:x}'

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
            self.send(200, fh.read(), ctype, cache, etag=f'"{info.st_mtime_ns ^ info.st_size:x}"')

    def events(self):
        """Tell the page for a minute when there is a new snapshot. Then it asks again."""
        self.close_connection, seen = True, self.st.version
        self.head(200, {'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache'})
        try:
            self.wfile.write(b'retry: 1000\n\n')
            self.wfile.flush()
            for _ in range(60):
                time.sleep(1)
                if self.st.version != seen:
                    self.wfile.write(b'event: changed\ndata: {}\n\n')
                    self.wfile.flush()
                    seen = self.st.version
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def do_POST(self):
        p, text = urlparse(self.path).path, self.body()
        if not self.login.allowed(self.headers):
            return self.js({'error': NOT_SIGNED_IN}, 401)
        try:
            self.check_origin()
            if not text:
                raise ValueError('Invalid request size')
            body = json.loads(text)
            if not isinstance(body, dict):
                raise ValueError('Request body must be a JSON object')
            self.writes.check(self.headers.get('X-Policy-Token', ''))
            if p == '/api/policy':
                answer = self.writes.apply(body)
            elif p == '/api/demo' and self.dash_cfg.get('demo'):
                answer = self.st.hub.play(body['action'])
                self.st.refresh()
            else:
                raise ValueError('Not found')
            self.js({**answer, 'token': self.writes.mint()})
        except PermissionError as e:
            self.js({'error': str(e), 'token': ''}, 403)
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as e:
            self.js({'error': str(e), 'token': self.writes.mint()}, 409)

    def body(self):
        """What was sent. One that is too long stays unread, and the connection is closed so that it is not taken for the next request."""
        size = self.headers.get('Content-Length') or ''
        if re.fullmatch('[0-9]{1,5}', size) and int(size) <= MAX_BODY:
            return self.rfile.read(int(size))
        self.close_connection = True
        return b''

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


def translation(accepted):
    """The language that a browser asks for first, and its texts. English needs none."""
    lang = re.match('[a-z]*', accepted.strip().lower())[0]
    try:
        with open(os.path.join(STATIC, 'i18n', f'{lang}.json'), encoding='utf-8') as f:
            return lang, json.load(f)
    except OSError:
        return 'en', {}


def in_script(data):
    """JSON that may stand between the tags of a script."""
    return json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')


def _options(argv):
    ap = argparse.ArgumentParser(prog='x-sched demo' if '--demo' in (argv or ()) else 'x-sched panel', description='x-sched Web Panel (Hub-direct UI + synthetic --demo mode)')
    ap.add_argument('--demo', action='store_true', help='Run with a synthetic 4-node lab cluster (zero hardware/SSH required)')
    ap.add_argument('--hub', default=hub_api.resolve_client_config()[0])
    ap.add_argument('--id', default=os.environ.get('XK_ID', 'panel'))
    ap.add_argument('--key-file', default=os.environ.get('XK_KEY_FILE') or os.path.join(cluster_json.state_dir(), 'keys', 'panel.key'))
    ap.add_argument('--bind', default='127.0.0.1')
    ap.add_argument('--no-login', action='store_true',
                    help='Serve without sign-in. Anyone who can reach the port can then lend GPUs and change policy')
    ap.add_argument('--port', type=int, default=8787)
    ap.add_argument('--db', default=os.path.join(cluster_json.state_dir(), 'panel-history.sqlite'))
    ap.add_argument('--dash-config', default=os.environ.get('CS_DASH_CONFIG', ''),
                    help='Optional JSON defining machine labels, ordering, and line colors')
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
    st = State(demo.DemoHub(), History(':memory:'), Adapter(demo.DASHBOARD, {}))
    demo.seed_history(st)
    return st


def _cluster_state(a, key):
    if a.db != ':memory:':
        os.makedirs(os.path.dirname(os.path.abspath(a.db)), exist_ok=True)
    path, dash = a.dash_config or os.path.join(cluster_json.state_dir(), 'dashboard.config.json'), {}
    if a.dash_config or os.path.isfile(path):
        with open(path, encoding='utf-8') as f:
            dash = json.load(f)
    dash = {'machines': {}, 'order': [], 'roles': {}, 'lines': [], **dash}
    colors = None if a.db == ':memory:' else os.path.join(os.path.dirname(os.path.abspath(a.db)), 'line-colors.json')
    alias = dict(x.split('=', 1) for x in a.host_alias if '=' in x)
    return State(Hub(a.hub, a.id, key), History(a.db), Adapter(dash, alias, LinePaletteRegistry(path=colors, seeds=dash['lines'])))


def _read_key(path):
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return f.read().strip() or None


def make_server(argv=None):
    a = _options(argv)
    key = None if a.demo else _read_key(a.key_file)
    st = _demo_state() if a.demo else _cluster_state(a, key)
    threading.Thread(target=st.poll, args=(2.0 if a.demo else a.snap_every,), daemon=True).start()
    dash = {'app_version': __version__, **st.ad.cfg}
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
    try:
        with make_server(argv) as srv:
            with contextlib.suppress(ValueError, OSError):
                signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=srv.shutdown, daemon=True).start())
            srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == '__main__':
    main()
