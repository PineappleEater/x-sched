#!/usr/bin/env python3
"""x-sched Web Panel server — HTTP adapter over hub `/v1/snapshot`, `/v1/telemetry`, and `/v1/policy`.

Serves the static UI (`static/index.html`) backed by hub state and a local SQLite ring/minute history DB:
- Preview live machine profiles, sharing, card access and weights before writing a revision-checked patch.
- Optional `--host-alias HUB=PANEL` maps internal hostnames to display names (and reverses on writes).

Usage: python3 server.py --hub http://127.0.0.1:18800 --port 8787 [--id panel --key-file KEY] [--dash-config dashboard.json]
"""
import argparse, gzip, hashlib, ipaddress, json, mimetypes, os, signal, socketserver, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import auth as _auth
from . import line_palette as _line_palette
from . import personal as _personal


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
from urllib.parse import parse_qs, urlparse, urlencode
from .adapter import Adapter, HERE, quota_view, rj, SHAPES
from .history import History
from .policy_write import Writes
from .state import Hub, State
from .views import core_payload, FIELDS, history_payload, idle_payload, kpi_history, machine_history, public_snapshot, SPANS, timeline, trends

STATIC = os.path.join(HERE, 'static')


def make_handler(st, wr, dash_cfg, origins=(), personal_cfg=None, login=None):
    login = login or _auth.Login(None)
    personal_cfg = personal_cfg if personal_cfg is not None else _personal.PersonalPanelConfig(enabled=False)
    repo_root = os.path.realpath(os.path.join(HERE, '..', '..'))
    public_dash = {k: v for k, v in dash_cfg.items() if k != 'personal_panel'}
    public_dash['personal_panel'] = personal_cfg.public_client_flags()

    class H(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *a):
            pass

        def send(self, code, data, ctype='application/json; charset=utf-8', cache='no-store', etag=None, extra_headers=None):
            if etag and etag in (self.headers.get('If-None-Match') or ''):
                return self.head(304, {'ETag': etag, 'Cache-Control': cache, 'Vary': 'Accept-Encoding', 'Content-Length': '0'})
            gz = 'gzip' in (self.headers.get('Accept-Encoding') or '') and len(data) > 1400
            data = gzip.compress(data, 5) if gz else data
            hdr = {'Content-Type': ctype, 'Content-Length': str(len(data)), 'Cache-Control': cache, 'Vary': 'Accept-Encoding',
                   **({'ETag': etag} if etag else {}), **({'Content-Encoding': 'gzip'} if gz else {})}
            if extra_headers:
                hdr.update(extra_headers)
            self.head(code, hdr)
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

        def route(self):
            u = urlparse(self.path)
            p, q = u.path, {k: v[0] for k, v in parse_qs(u.query).items()}
            rng = q.get('range', '30m')
            if p == '/api/ping':
                return self.js(login.ping(q.get('nonce', '')))
            if p in ('/', '/index.html') and 'token' in q and (login.accepts(q['token']) or login.allowed(self.headers)):
                rest = urlencode({k: v for k, v in q.items() if k != 'token'})          # keep the token out of the address bar
                return self.head(303, {'Location': '/' + ('?' + rest if rest else ''), 'Set-Cookie': login.set_cookie(),
                                       'Cache-Control': 'no-store', 'Content-Length': '0'})
            public = p in ('/favicon.svg', '/favicon.ico') or p.startswith('/static/') and not p.endswith('.html')
            if not public and not login.allowed(self.headers):
                if p in ('/', '/index.html'):
                    page = login.page(dash_cfg.get('i18n') or {}, self.headers.get('Accept-Language') or '', rejected='token' in q)
                    return self.send(401, page, 'text/html; charset=utf-8')
                return self.js({'error': 'Not signed in. Open the link that `x-sched up` prints.'}, 401)
            if p.startswith('/api/') and p not in ('/api/config.js', '/api/dashboard-events', '/api/personal') and rng not in SPANS and p != '/api/timeline':
                return self.js({'error': 'Invalid range'}, 400)
            if p == '/api/personal':
                if not personal_cfg.enabled:
                    return self.js({'error': 'Not found'}, 404)
                peer = ipaddress.ip_address(self.client_address[0].split('%')[0])
                if not personal_cfg.allow_remote and not peer.is_loopback:
                    return self.js({'error': 'Personal panel restricted to loopback'}, 403)
                try:
                    payload = _personal.load_personal_payload(
                        personal_cfg,
                        forbidden_roots=(STATIC, repo_root),
                    )
                except _personal.PersonalPrivacyError as exc:
                    return self.js({'error': f'personal_payload_rejected_by_privacy_gate: {exc}'}, 503)
                return self.js(
                    payload,
                    200,
                    cache='no-store, private',
                    extra_headers={'X-Content-Type-Options': 'nosniff'},
                )
            if p == '/api/config.js':
                cfg = json.dumps(dict(public_dash, lines=st.export_lines()), ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
                return self.send(200, f'window.__DASH_CONFIG={cfg};'.encode(), 'text/javascript; charset=utf-8')
            if p == '/api/trends' and q.get('asset') in ('trend-chart.js', 'trend-chart.css'):
                return self.file(q['asset'])
            if p == '/api/trends' and q.get('metric', 'gpu') not in FIELDS:
                return self.js({'error': 'Invalid metric'}, 400)
            if p == '/api/dashboard-events':
                return self.events()
            v = st.view() if p in ('/api/live', '/api/live-gpu') else None
            api = {'/api/live': lambda: (st.register_lines(v['live'], v['queue']), {'ts': v['now'], 'machines': v['live'], 'mute': st.mute, 'version': v['version'], 'full': True, 'line_palette': st.export_lines()})[1],
                   '/api/live-gpu': lambda: {'ts': v['now'], 'machines': v['frames'], 'source': 'xcluster',
                                             'streams': {h: {'source': 'xcluster'} for h in v['frames']}},
                   '/api/snapshot': lambda: public_snapshot(st, max(0, int(q.get('offset') or 0)), q.get('machine', 'all'), q.get('category', 'all')),
                   '/api/policy': st.policy_payload, '/api/kpi-history': lambda: kpi_history(st, rng),
                   '/api/trends': lambda: trends(st, rng, q.get('metric', 'gpu'), int(q.get('width') or 1000)),
                   '/api/history': lambda: history_payload(st, rng), '/api/dashboard-idle': lambda: idle_payload(st, rng),
                   '/api/machine-history': lambda: machine_history(st, q.get('host', ''), q.get('range', '1h')),
                   '/api/timeline': lambda: timeline(st, q.get('range', '24h'), q.get('begin'), q.get('end'), q.get('res')),
                   '/api/card': lambda: dict(SHAPES['card'], name=q.get('name', '')), '/api/disk-usage': lambda: {'ts': time.time(), 'hosts': {}},
                   '/api/colab-history': lambda: {'sessions': [], 'total': 0}, '/api/colab-quota/history': lambda: {'points': []},
                   '/api/colab-quota': lambda: quota_view((st.policy or {}).get('paid', {}).get('balance_cu')),
                   '/api/write-token': lambda: {'token': wr.mint()}}
            if p in api or p.startswith('/api/core'):
                return self.js(api[p]() if p in api else core_payload(st))
            if p.startswith('/api/write-tasks/'):
                return self.js(wr.tasks.get(p.rsplit('/', 1)[1]) or {'status': 'failed', 'error': 'Task not found'})
            if p in ('/', '/index.html'):
                return self.file('index.html', 'text/html; charset=utf-8')
            if p in ('/favicon.svg', '/favicon.ico'):
                return self.file('favicon.svg', 'image/svg+xml')
            if p.startswith('/static/'):
                return self.file(p[len('/static/'):])
            self.js({'error': 'Not found'}, 404)

        def file(self, rel, ctype=None):
            if os.path.basename(rel) in _personal.BLOCKED_PUBLIC_STATIC_NAMES:
                return self.js({'error': 'File not found'}, 404)
            f = os.path.realpath(os.path.join(STATIC, rel))
            if not f.startswith(os.path.realpath(STATIC) + os.sep) or not os.path.isfile(f):
                return self.js({'error': 'File not found'}, 404)
            st_ = os.stat(f)
            qs = parse_qs(urlparse(self.path).query)
            is_imm = bool(qs.get('v')) or f.endswith('.woff2')
            cache = 'public, max-age=31536000, immutable' if is_imm else 'no-cache'
            ctype = ctype or {'.js': 'text/javascript', '.css': 'text/css', '.woff2': 'font/woff2'}.get(os.path.splitext(f)[1]) \
                or mimetypes.guess_type(f)[0] or 'application/octet-stream'
            full_ct = ctype if ctype.startswith(('font', 'image')) else ctype.split(';')[0] + '; charset=utf-8'
            if rel == 'index.html':
                with open(f, 'r', encoding='utf-8') as fh:
                    html_txt = fh.read()
                cfg_s = json.dumps(dict(public_dash, lines=st.export_lines()), ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
                boot = f'window.__DASH_CONFIG={cfg_s};' + (_auth.RELOAD_ON_401_JS if login.required else '')
                html_txt = html_txt.replace('<script src="/api/config.js"></script>', f'<script>{boot}</script>', 1)
                if 'trend-chart.css' not in html_txt and '</head>' in html_txt:
                    tc_p = os.path.join(STATIC, 'trend-chart.css')
                    tc_v = format(os.stat(tc_p).st_mtime_ns ^ os.stat(tc_p).st_size, 'x')[-10:] if os.path.exists(tc_p) else '1'
                    html_txt = html_txt.replace('</head>', f'<link rel="stylesheet" href="/api/trends?asset=trend-chart.css&v={tc_v}"></head>', 1)
                raw = html_txt.encode('utf-8')
                etag = '"' + hashlib.sha256(raw).hexdigest()[:16] + '"'
                return self.send(200, raw, full_ct, cache, etag=etag)
            etag = '"' + format(st_.st_mtime_ns ^ st_.st_size, 'x')[-12:] + '"'
            if etag in (self.headers.get('If-None-Match') or ''):
                return self.head(304, {'ETag': etag, 'Cache-Control': cache, 'Vary': 'Accept-Encoding', 'Content-Length': '0'})
            with open(f, 'rb') as fh:
                self.send(200, fh.read(), full_ct, cache, etag=etag)

        def events(self):
            """SSE change stream: baselines on current snapshot version, pushes `event: changed` on updates, closes after 60s."""
            self.head(200, {'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', 'Connection': 'close'})
            self.close_connection, seen = True, st.snap_ver
            try:
                self.wfile.write(b'retry: 1000\n\n')
                self.wfile.flush()
                for _ in range(60):
                    time.sleep(1)
                    if st.snap_ver != seen:                      # Notify only on snapshot changes (skip 1s telemetry ticks)
                        self.wfile.write(b'event: changed\ndata: {}\n\n')
                        self.wfile.flush()
                        seen = st.snap_ver
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def do_POST(self):
            p = urlparse(self.path).path
            if not login.allowed(self.headers):
                self.close_connection = True             # the body stays unread
                return self.js({'error': 'Not signed in. Open the link that `x-sched up` prints.'}, 401)
            if p == '/api/demo/action' and dash_cfg.get('demo') and hasattr(st.hub, 'trigger'):
                try:
                    n = int(self.headers.get('Content-Length') or 0)
                    body = json.loads(self.rfile.read(n)) if 0 < n < 16384 else {}
                    return self.js(st.hub.trigger(str(body.get('action') or 'reset'), st))
                except Exception as e:  # noqa: BLE001
                    return self.js({'error': str(e)}, 400)
            try:
                ref = urlparse(self.headers.get('Referer') or '')        # Allow same-origin or configured loopback reverse-proxy origins
                origin = self.headers.get('Origin') or (f'{ref.scheme}://{ref.netloc}' if ref.netloc else '')
                host, peer = self.headers.get('Host', ''), ipaddress.ip_address(self.client_address[0].split('%')[0])
                if origin not in (f'http://{host}', f'https://{host}') and not (peer.is_loopback and origin in origins):
                    raise PermissionError('Origin mismatch')
                if (self.headers.get('Content-Type') or '').split(';')[0] != 'application/json':
                    raise PermissionError('JSON content type required')
                n = int(self.headers.get('Content-Length') or 0)
                if not 0 < n < 32768:
                    raise ValueError('Invalid request size')
                body = json.loads(self.rfile.read(n))
                if not isinstance(body, dict):
                    raise ValueError('Request body must be a JSON object')
                wr.check(self.headers.get('X-Policy-Token', ''))
                out = wr.handle(p, body)
                out['token'] = wr.mint()
                self.js(out)
            except PermissionError as e:
                self.js({'error': str(e), 'token': ''}, 403)
            except (ValueError, KeyError, TypeError, OSError) as e:
                self.js({'error': str(e), 'token': wr.mint()}, 409)
    return H


def _default_i18n():
    return rj(os.path.join(HERE, 'i18n.json'), {'zh': {}, 'en': {}})


def _default_dash(snap=None):
    return {'version': 2, 'machines': {}, 'order': [], 'roles': {}, 'lines': [], 'i18n': _default_i18n()}


def make_server(argv=None):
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
    a = ap.parse_args(argv)
    i18n = _default_i18n()

    key = None
    if a.demo:
        from . import demo as _demo
        dash = _demo.demo_dash_config(i18n)
        tmpl = _demo.demo_policy_template(dash)
        hub_client = _demo.DemoHub()
        hist = History(':memory:')
        st = State(hub_client, hist, Adapter(dash, {}), tmpl)
        _demo.seed_demo_history(st, minutes=360)
        threading.Thread(target=st.poll_loop, args=(2.0,), daemon=True).start()
    else:
        kf = os.path.expanduser(a.key_file)
        with open(kf, 'rb') if os.path.exists(kf) else open(os.devnull, 'rb') as f:
            key = f.read().strip() or None
        if a.db != ':memory:':
            os.makedirs(os.path.dirname(os.path.abspath(a.db)), exist_ok=True)
        dash_cfg_path = a.dash_config
        if not dash_cfg_path:
            default_user_cfg = os.path.expanduser('~/.xkernel/dashboard.config.json')
            if os.path.isfile(default_user_cfg):
                dash_cfg_path = default_user_cfg
        dash = {**_default_dash(), **rj(dash_cfg_path, {})} if dash_cfg_path else _default_dash()
        dash.setdefault('i18n', i18n)
        tmpl = rj(a.policy_template, {'policy': {}}) if a.policy_template else {'policy': {}}
        pal_path = None if a.db == ':memory:' else os.path.join(os.path.dirname(os.path.abspath(a.db)), 'line-colors.json')
        pal = _line_palette.LinePaletteRegistry(path=pal_path, seeds=dash.get('lines'))
        st = State(Hub(a.hub, a.id, key), History(a.db), Adapter(dash, dict(x.split('=', 1) for x in a.host_alias if '=' in x)), tmpl, palette=pal)
        threading.Thread(target=st.poll_loop, args=(a.snap_every,), daemon=True).start()

    from .. import __version__ as _xs_version
    dash.setdefault('app_version', _xs_version)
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
    srv.daemon_threads = True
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
