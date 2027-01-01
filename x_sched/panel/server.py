#!/usr/bin/env python3
"""x-sched Web Panel server — HTTP adapter over hub `/v1/snapshot`, `/v1/telemetry`, and `/v1/policy`.

Serves the static UI (`static/index.html`) backed by hub state and a local SQLite ring/minute history DB:
- Preview live machine profiles, sharing, card access and weights before writing a revision-checked patch.
- Optional `--host-alias HUB=PANEL` maps internal hostnames to display names (and reverses on writes).

Usage: python3 server.py --hub http://127.0.0.1:18800 --port 8787 [--id panel --key-file KEY] [--dash-config dashboard.json]
"""
import argparse, collections, copy, gzip, hashlib, hmac, ipaddress, json, mimetypes, os, secrets, signal, socketserver, sqlite3, sys, threading, time
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ..kernel import machine_policy
from ..kernel.agent import Client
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

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, 'static')
SPANS = {'30m': 1800, '1h': 3600, '3h': 10800, '6h': 21600, '24h': 86400, '7d': 604800, '30d': 2592000}
FIELDS = ('gpu', 'mem', 'own', 'cpu', 'running', 'idle', 'memory', 'own_cards', 'other')
KPI = ('alerts', 'available_cards', 'available_gib', 'backfill', 'colab_total_gib', 'colab_used_gib', 'coverage', 'idle_cards', 'notified',
       'own_cards', 'own_gib', 'placeable_gib', 'pool_mem_pct', 'pool_util', 'queued', 'running', 'total_cards', 'waiting_dep')
KEEP_S = 30 * 86400
ALIVE = ('starting', 'running')
TERMINAL = ('done', 'failed', 'cancelled')
ALERT_CAT = {'family_breaker': 'FB', 'single_thread_gpu': 'ST', 'stale_host': 'OFF', 'probe_failed': 'ENV', 'legacy_pin': 'PIN',
             'cooldown': 'CD', 'acquire_failed': 'ACQ', 'stage_failed': 'STG', 'egress_saturated': 'NET', 'paid_budget': 'CU'}


def rj(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding='utf-8') as f:
        return json.load(f)


SHAPES = rj(os.path.join(HERE, 'shapes.json'))   # Default empty/constant fields for panel API shapes
r1 = lambda v, n=3: None if v is None else round(float(v), n)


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


# ---------------------------------------------------------------- Hub snapshot -> panel live format
class Adapter:
    def __init__(self, cfg, alias):
        self.cfg, self.alias = cfg, alias                      # alias: hub hostname -> panel display name
        self.back = {v: k for k, v in alias.items()}

    def name(self, h):
        return self.alias.get(h, h)

    def machines(self, snap, tele, policy, now):
        """Return `{panel_host: live_row}` and `{panel_host: live_gpu_frame}` in a single pass."""
        snap, tele, policy = snap or {}, tele or {}, policy or {}
        tasks, slots = snap.get('tasks') or {}, snap.get('slots') or {}
        by_host = collections.defaultdict(list)
        for aid, a in (snap.get('attempts') or {}).items():
            if a.get('state') in ALIVE:
                by_host[a.get('host')].append((aid, a))
        live, frame = {}, {}
        for h, hv in (snap.get('hosts') or {}).items():
            t = dict(hv.get('tele') or {})
            st = tele.get(h) or {}
            if st.get('gpus') is not None or st.get('ts'):
                t.update({k: v for k, v in st.items() if k not in ('cards', 'last')})
            hs = {str(s['index']): dict(s, id=sid) for sid, s in slots.items() if s.get('host') == h and s.get('index') is not None}
            m = self.name(h)
            if 'colab' in (hv.get('caps') or []) or not t.get('gpus') and hs and all(s.get('tier') in ('l4', 'a100', 'g4', 't4') for s in hs.values()):
                live[m], frame[m] = self.colab(m, hv, hs, by_host[h], tasks, policy, now)
            else:
                live[m], frame[m] = self.machine(h, m, hv, t, hs, by_host[h], tasks, policy, now)
        return live, frame

    def access(self, policy, h, i):
        c = ((policy.get('cards') or {}).get(f'{h}/{i}') or
             ((policy.get('gpu_access') or {}).get(self.name(h)) or {}).get(str(i)) or
             ((policy.get('gpu_access') or {}).get(h) or {}).get(str(i)) or {})
        return {'state': machine_policy.gpu_state(c), 'note': c.get('note', ''), 'since': c.get('since'), 'by': c.get('by') or 'hub'}

    def job(self, aid, a, t, tl, slot, now, slots=None):
        b, ms, r = a.get('booked') or {}, a.get('measured') or {}, a.get('receipt') or {}
        p = (tl.get('progress') or {}).get(a.get('task')) or {}
        rate = ms.get('rate_per_s') or r.get('rate_per_s')
        prog = None
        if p.get('total'):
            done, tot = float(p.get('done') or 0), float(p['total'])
            rate = rate or (done / max(1.0, (p.get('ts') or now) - (p.get('t0') or now)) if p.get('t0') else None)
            prog = {'done': p.get('done'), 'total': p['total'], 'pct': round(100 * done / tot, 1), 'stage': p.get('stage', ''), 'src': 'job',
                    'eta_s': r1((tot - done) / rate, 1) if rate else None, 'rate_h': r1(rate * 3600, 2) if rate else None,
                    'stale_s': r1(now - p.get('ts', now), 1), 'ts': p.get('ts'), 't0': p.get('t0'), 'metrics': p.get('metrics') or {}}
        ram = ms.get('ram') or r.get('host_pss_peak_gib')
        over = a.get('ram_over') or (round(ram / t['ram_gib'], 2) if ram and t.get('ram_gib') and ram / t['ram_gib'] > 1.5 else None)
        # Multi-GPU gang jobs occupy every slot in `a['slots']`, reported comma-separated (`"0,1"`) to match panel JS
        idxs = [str((slots or {}).get(sid, {}).get('index')) for sid in (a.get('slots') or []) if (slots or {}).get(sid, {}).get('index') is not None]
        if not idxs and slot.get('index') is not None:
            idxs = [str(slot['index'])]
        gpu_str = ','.join(idxs) if idxs else None
        return {'name': a.get('task'), 'attempt': aid, 'gpu': gpu_str,
                'gib': r1(b.get('vram', t.get('gpu_gib') or 0), 2), 'gpu_gib': r1(b.get('vram', t.get('gpu_gib') or 0), 2),
                'gpu_gib_declared': t.get('gpu_gib'), 'cpu': b.get('cpu', t.get('cpu')), 'line': t.get('line'), 'card': t.get('card', ''),
                't0': a.get('started_ts') or a.get('dispatched_ts'), 'est_h': r1((t.get('est_s') or 0) / 3600, 2) or None,
                'draining': bool(a.get('draining')), 'source': 'xcluster', 'ram_over': over,
                'cpu_measured': ms.get('cpu') if ms.get('cpu') is not None else (tl.get('cpu_by_job') or {}).get(a.get('task')),
                'prog': prog, 'goodput_ratio': None, '_rate': rate, '_family': t.get('family'),       # Hub goodput efficiency fields (x_sched/gates/goodput.py)
                **{k: t[k] for k in ('issuer_session', 'issuer_label', 'submitted_via') if t.get(k)},
                **{k: (a.get('goodput') or {}).get(x) for k, x in (('eff', 'eff'), ('eff_card', 'card_eff'), ('eff_tier', 'ref_tier'), ('stack_eff', 'stack_eff'), ('mfu', 'mfu'), ('eff_n', 'n'))}}

    def machine(self, h, m, hv, t, hs, runs, tasks, policy, now):
        slots = {s['id']: s for s in hs.values()}
        jobs = [self.job(aid, a, tasks.get(a.get('task')) or {}, t, slots.get(a.get('slot')) or {}, now, slots) for aid, a in runs]
        gp, whole = t.get('gproc') or {}, bool(t.get('own_whole'))
        rows = {str(g.get('i')): g for g in t.get('gpus') or []}
        for i, s in hs.items():                                   # Include GPUs without telemetry (offline/booked slots)
            rows.setdefault(i, {'i': i, 'name': 'GPU', 'used': 0.0, 'total': float(s.get('vram') or 0) * 1024, 'util': None, 'temp': None})
        gpus, fg, avail, res, lres = [], [], {}, {}, {}
        for i in sorted(rows, key=lambda x: (len(x), x)):
            g, s = rows[i], hs.get(i, {})
            gj = [j for j in jobs if j.get('gpu') is not None and i in str(j['gpu']).split(',')]
            booked = sum(j['gib'] or 0 for j in gj)
            used, tot = float(g.get('used') or 0) / 1024, float(g.get('total') or 0) / 1024
            if (gp.get(i) or {}).get('exact'):
                own, att = float(gp[i].get('own_mib') or 0) / 1024, 'proc'
            elif whole:
                own, att = (used if gj else 0.0), 'whole'
            else:
                own, att = min(used, booked) if used else booked, 'booked'
            by_line = collections.Counter()
            for j in gj:
                by_line[j['line'] or 'other'] += own * (j['gib'] or 0) / booked if booked else own / len(gj)
            obl = {k: round(v, 3) for k, v in by_line.items()}
            acc = self.access(policy, h, i)
            idle = not gj and (g.get('util') or 0) < 10
            gpus.append(dict(SHAPES['gpu'], i=i, name=g.get('name', 'GPU'), used=g.get('used'), total=g.get('total'), util=g.get('util'),
                             temp=g.get('temp'), own_gib=round(own, 3), attribution=att, own_by_line=obl, idle=idle, slot_state=s.get('state'),
                             access=acc['state']))
            fg.append({'i': i, 'used': used, 'total': tot, 'own': round(own, 3), 'own_by_line': obl, 'other': round(max(0.0, used - own), 3),
                       'util': g.get('util'), 'idle': idle, 'attribution': att})
            cap = float(s.get('vram_cap') or s.get('vram') or tot)
            avail[i] = {'placeable': s.get('state') == 'up' and acc['state'] == 'use' and cap - booked > 0.5,
                        'free_gib': round(max(0.0, cap - booked), 2), 'xk_state': s.get('state')}
            if gj:
                res[i] = round(booked, 2)
                lres[i] = dict(collections.Counter({j['line'] or 'other': j['gib'] or 0 for j in gj}))
        stale = bool(hv.get('stale'))
        last = t.pop('_rx', None) or hv.get('last') or now                # Panel receive timestamp for telemetry freshness (1s SSE)
        thru = [{'name': j['name'], 'gpu': j['gpu'], 'family': j['_family'], 'rate_per_s': r1(j['_rate'], 6),
                 'total': (j['prog'] or {}).get('total')} for j in jobs if j['_rate']]
        for j in jobs:
            j.pop('_rate'), j.pop('_family')
        mt, ma = t.get('mem_total_gb'), t.get('mem_avail_gb')
        age = r1(now - last, 1)
        row = dict(SHAPES['machine'], fast_age_s=age, gpu_age_s=age, stale_s=age, ts=last, jobs=jobs, ok=not stale, err='Host unreachable' if stale else None,
                   display_stale=stale, mem_total_gb=mt, mem_avail_gb=ma, gpus=gpus, gpu_availability=avail, running_count=len(jobs), thru_jobs=thru,
                   cpu_telemetry={k: t.get(k) or {} for k in ('cpu_by_job', 'cpu_grant_by_job')}, gproc=gp, xk_paused=bool(hv.get('paused')),
                   our_gpus=[i for i in rows if self.access(policy, h, i)['state'] == 'use'], own_whole=whole, disks=t.get('disks') or [],
                   label=self.label(m), cpu_quota=t.get('cpu_cores'),          # Extra machine fields for /api/snapshot
                   **{k: t.get(k) for k in ('cpu_busy_pct', 'cpu_cores', 'load1', 'cpu_own_cores', 'mem_own_gb', 'nproc')})
        n = len(fg)
        utils = [g['util'] for g in fg if g['util'] is not None]
        frame = {'ts': now, 'source': 'xcluster', 'resolution_s': 1, 'gpus': fg, 'gpu': r1(sum(utils) / len(utils), 2) if utils else None,
                 'mem': r1(100 * sum(g['used'] for g in fg) / max(1e-9, sum(g['total'] for g in fg)), 3) if n else None,
                 'own': r1(sum(g['own'] for g in fg)), 'other': r1(sum(g['other'] for g in fg)), 'own_cards': sum(g['own'] > 0.05 for g in fg),
                 'cpu': t.get('cpu_busy_pct'), 'memory': r1(100 * (mt - ma) / mt, 3) if mt and ma is not None else None, 'running': len(jobs),
                 'idle': sum(g['idle'] for g in fg), 'n': n, 'gib': r1(sum(g['total'] for g in fg)), 'reasons': {}, 'stream_ts': last,
                 'source_ts': last, 'cores': t.get('cpu_cores'), 'memory_used_gib': r1(mt - ma) if mt and ma is not None else None,
                 'memory_total_gib': mt, 'job_source_known': True, 'job_line_reservations': lres, 'job_reservations': res, 'cpu_own': t.get('cpu_own_cores'),
                 'allowed_gpus': row['our_gpus']}
        return row, frame

    def label(self, m):
        return ((self.cfg.get('machines') or {}).get(m) or {}).get('label', m)

    def colab(self, m, hv, hs, runs, tasks, policy, now):
        """Ephemeral cloud pool: up/booting slots appear as active sessions; all-stopped slots show as on-demand (not offline)."""
        sessions, cost = [], ((policy.get('hosts') or {}).get(self.back.get(m, m)) or {}).get('acquire_cost')
        for i, s in sorted(hs.items()):
            if s.get('state') not in ('up', 'booting'):
                continue
            mine = [a for _, a in runs if a.get('slot') == s['id']]
            names, hw = [a.get('task') for a in mine], str(s.get('tier') or '').upper()
            line, job = ((tasks.get(names[0]) or {}).get('line'), names[0]) if names else (None, None)
            start = min([a.get('started_ts') or a.get('dispatched_ts') or now for a in mine], default=s.get('idle_since') or now)
            util = None if s.get('util') is None else 100 * float(s['util'])
            claim = {'endpoint': s['id'], 'session': s['id'], 'line': line, 'job': job, 'jobs': names, 'contact': 'x-sched', 'start': start,
                     'source': 'xcluster', 'gpu': hw} if names else None
            sessions.append(dict(SHAPES['session'], id=s['id'], name=s['id'], hardware=hw, util_pct=util, memory_used_gib=s.get('used_gib'),
                                 cu_per_hour=cost, start=start, claim=claim, jobs=names, observed_ts=now, telemetry_missing=util is None, job=job,
                                 line=line, claimed=bool(names), used_gib=s.get('used_gib') or 0.0, total_gib=s.get('vram'), telemetry_ts=hv.get('last'),
                                 age_s=r1(now - (hv.get('last') or now), 1), idle_s=None if names else r1(now - (s.get('idle_since') or now), 0)))
        bal = (policy.get('paid') or {}).get('balance_cu')
        cb = dict(SHAPES['colab'], ts=now, sessions=sessions, display_sessions=sessions, balances={'balance_cu': bal, 'rate_cu_h': None},
                  watchdog_ts=now, quota=quota_view(bal), account={'ts': now, 'balance_cu': bal, 'rate_cu_per_h': None, 'active_assignments': len(sessions)})
        row = dict(SHAPES['colab_row'], sessions=sessions, colab=cb, ts=now, label=self.label(m))
        fg = [{'i': str(k), 'endpoint': x['id'], 'used': x['used_gib'], 'total': x['total_gib'], 'own': x['used_gib'] if x['jobs'] else 0.0,
               'own_by_line': {x['line'] or 'other': x['used_gib']} if x['jobs'] else {}, 'other': 0.0, 'util': x['util_pct'],
               'idle': not x['jobs']} for k, x in enumerate(sessions)]
        frame = dict(SHAPES['colab_frame'], ts=now, gpus=fg, gpu=r1(sum(g['util'] or 0 for g in fg) / len(fg), 2) if fg else None,
                     own=r1(sum(g['own'] or 0 for g in fg)), own_cards=sum(bool(g['own']) for g in fg), running=sum(len(x['jobs']) for x in sessions),
                     idle=sum(g['idle'] for g in fg), n=len(fg), gib=r1(sum(g['total'] or 0 for g in fg)), sessions=sessions, source_ts=now, stream_ts=now)
        return row, frame


def _profiles(mapping):
    """Normalize UI labels and stored aliases to stable profile keys."""
    if not isinstance(mapping, dict):
        raise ValueError('Expected a profile map')
    result = {}
    for key, row in mapping.items():
        mode = machine_policy.normalize_mode(key)
        if not mode or mode in result or not isinstance(row, dict):
            raise ValueError(f'Invalid or duplicate profile: {key}')
        result[mode] = row
    return result


def quota_view(bal):
    """Cloud balance view: reflects policy balance when present, empty shape otherwise."""
    return dict(copy.deepcopy(SHAPES['quota']), balance_cu=bal, total_remaining_cu=bal, collection_ok=bal is not None,
                collection_error=None if bal is not None else 'No data', stale=bal is None)


# ---------------------------------------------------------------- Queue & alerts (/api/snapshot)
def queue_rows(snap, live, adapter, now):
    tasks, out = snap.get('tasks') or {}, []
    qr = {q.get('task'): q for q in snap.get('queue') or []}
    for m, row in live.items():
        for j in row.get('jobs') or []:
            out.append(dict(j, status='running', machine=m, candidates=[m], reason_human=''))
        for x in row.get('sessions') or []:
            for n in x['jobs']:
                t = tasks.get(n) or {}
                out.append({'name': n, 'status': 'running', 'source': 'xcluster', 'machine': m, 'gpu': None, 'gpu_gib': t.get('gpu_gib'),
                            'gib': t.get('gpu_gib'), 'cpu': t.get('cpu'), 'line': t.get('line'), 'card': t.get('card', ''), 't0': x['start'],
                            'prog': None, 'candidates': [m], 'reason_human': '',
                            **{k: t[k] for k in ('issuer_session', 'issuer_label', 'submitted_via') if t.get(k)}})
    running = {r['name'] for r in out}
    pools = collections.defaultdict(list)
    for h, hv in (snap.get('hosts') or {}).items():
        for p in hv.get('pools') or [hv.get('pool')]:
            pools[p].append(adapter.name(h))
    for name, t in tasks.items():
        if t.get('state') in TERMINAL or name in running or t.get('state') == 'running':
            continue
        after = [p for p in t.get('after') or [] if (tasks.get(p) or {}).get('state') != 'done']
        why = (qr.get(name) or {}).get('reason') or t.get('why') or ''
        dep = bool(after) or why.lower().startswith(('waiting for parent', 'waiting on parent', 'waiting upstream'))
        cands = sorted({h for p in t.get('prefer') or t.get('pins') or [] for h in pools.get(p, [])})
        reason = 'Waiting upstream: ' + ','.join(after) if dep and after else why or 'Waiting for resources'
        out.append({'name': name, 'state': 'pending', 'status': 'waiting_dep' if dep else 'waiting_resource', 'source': 'xcluster',
                    'gpu_gib': str(t.get('gpu_gib') or 0), 'cpu': str(t.get('cpu') or 1), 'line': t.get('line'), 'card': t.get('card', ''),
                    'after': ','.join(after), 'ready': not dep, 'candidates': cands,
                    'reasons': [{'machine': c, 'reason': reason} for c in cands] or [{'machine': '', 'reason': reason}],
                    'age_min': r1((now - (t.get('submit_ts') or now)) / 60, 1), 'priority': str(t.get('priority', '')), 'machines': ','.join(cands),
                    'reason_human': reason,
                    **{k: t[k] for k in ('issuer_session', 'issuer_label', 'submitted_via') if t.get(k)}})
    return out


def alert_rows(snap, adapter):
    return [dict(SHAPES['alert'], key=a.get('id'), cat=ALERT_CAT.get(a.get('kind'), str(a.get('kind') or '?')[:4].upper()), line=a.get('line'),
                 machine=adapter.name(a['host']) if a.get('host') else 'all', text=a.get('msg', ''), since=a.get('ts'), event_type=a.get('id'),
                 level=a.get('level')) for a in snap.get('alerts') or []]


def public_snapshot(st, offset, machine, category):
    v = st.view()
    q = v['queue']
    cat = lambda j: 'dependency' if j['status'] == 'waiting_dep' else 'running' if j['status'] == 'running' else 'resource'
    sel = [j for j in q if (machine == 'all' or machine in (j.get('candidates') or []) or j.get('machine') == machine)
           and (category == 'all' or cat(j) == category)]
    counts, mcounts, deps = collections.Counter(j['status'] for j in q), {}, collections.Counter()
    for j in q:
        for h in set(j.get('candidates') or [j.get('machine')]) - {None}:
            mcounts.setdefault(h, collections.Counter())[j['status']] += 1
    for j in sel:
        if j['status'] == 'waiting_dep':
            deps[f"{j.get('card') or j.get('line') or 'other'}|{j.get('after', '')}"] += 1
    return {'ts': v['now'], 'cards': [], 'alerts': v['alerts'], 'errors': [] if st.ok else [f'Hub unreachable: {st.err}'], 'optimization': [],
            'daily': dict(SHAPES['daily'], date=time.strftime('%F')),
            'mac': {}, 'machines': {m: dict(r, gpu_availability=r.get('gpu_availability') or {}) for m, r in v['live'].items()},
            'queue_v8': sel[offset:offset + 50], 'gpu_access': st.gpu_access(),
            'queue_page': {'offset': offset, 'limit': 50, 'total': len(sel), 'ungrouped_total': len(sel),
                           'global_total': sum(j['status'] != 'running' for j in q), 'machine': machine, 'counts': dict(counts),
                           'machine_counts': {h: dict(c) for h, c in mcounts.items()}, 'category': category, 'dependency_counts': dict(deps)},
            'xpool': {'runnable_count': counts.get('waiting_resource', 0)}, 'mute': st.mute, 'waste': (st.snap or {}).get('waste'),
            'line_palette': st.export_lines()}


# ---------------------------------------------------------------- History: 10s in-memory ring + 30d SQLite minute tables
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


def series(pts, step, begin, end):
    """Bucket `[(ts, v)]` into step averages for trend charts; empty buckets are recorded as gaps."""
    b = collections.defaultdict(list)
    for t, v in pts:
        if v is not None:
            b[int((t - begin) // step)].append(v)
    ts, vals, gaps, n = [], [], [], int((end - begin) // step) + 1
    for k in range(n):
        if b.get(k):
            ts.append(round(begin + k * step, 1))
            vals.append(round(sum(b[k]) / len(b[k]), 3))
        elif not gaps or gaps[-1][1] < begin + k * step - step / 2:
            gaps.append([begin + k * step, begin + (k + 1) * step, 'Collection gap'])
        else:
            gaps[-1][1] = begin + (k + 1) * step
    cov = round(100 * len(ts) / max(1, n), 3)
    return {'ts': ts, 'values': vals, 'gaps': gaps, 'coverage_pct': cov, 'observed_pct': cov, 'short_gap_s': 0, 'source_points': len(pts),
            'avg10': [None] * len(ts), 'min': [None] * len(ts), 'max': [None] * len(ts), 'envelope_window_s': 10}


# ---------------------------------------------------------------- State: hub cache + derived view
class State:
    def __init__(self, hub, hist, adapter, template, palette=None):
        self.hub, self.hist, self.ad, self.template = hub, hist, adapter, template
        self.palette = palette or _line_palette.LinePaletteRegistry(seeds=(getattr(adapter, 'cfg', None) or {}).get('lines'))
        self.snap = self.tele = self.policy = None
        self.ok, self.err, self.last_ok, self.version, self.snap_ver = False, 'Hub not yet connected', 0.0, 0, 0
        self.cv = threading.Condition()
        self._view = None
        self.no_tele = False
        self.mute = {'muted': False, 'until': 0.0, 'remaining_s': 0.0, 'minutes': 0, 'reason': '', 'by': '', 'ts': 0.0}

    def export_lines(self):
        return self.palette.export_lines()

    def register_lines(self, live=None, queue=None):
        for m in (live or {}).values():
            if not isinstance(m, dict):
                continue
            for j in m.get('jobs') or ():
                if isinstance(j, dict):
                    self.palette.resolve_and_register(j.get('line'), name=j.get('name') or '')
            for g in m.get('gpus') or ():
                if isinstance(g, dict):
                    for k, val in (g.get('own_by_line') or {}).items():
                        if k and k != 'other' and (val or 0) > 0.05:
                            self.palette.resolve_and_register(k)
        for j in queue or ():
            if isinstance(j, dict):
                self.palette.resolve_and_register(j.get('line'), name=j.get('name') or '')

    def set(self, snap=None, tele=None, err=None):
        now = time.time()
        with self.cv:
            if err:
                self.ok, self.err = False, err
            else:
                self.ok, self.err, self.last_ok = True, '', now
                self.snap, self.snap_ver = (snap, self.snap_ver + 1) if snap is not None else (self.snap, self.snap_ver)
                if tele is not None:                     # Track per-host arrival time for UI freshness indicators
                    self.tele = dict(self.tele or {}, **{h: dict(d or {}, _rx=now) for h, d in tele.items()})
            self._view = None
            self.version += 1
            self.cv.notify_all()
        if not err:
            v = self.view()
            self.hist.observe(v['frames'], v['kpi'], v['live'], now)

    def view(self):
        """Derived view (computed once per version): live machines, GPU frames, queue, alerts, KPI."""
        with self.cv:
            if self._view is not None:
                return self._view
            now, snap = time.time(), self.snap or {}
            live, frames = self.ad.machines(snap, self.tele, self.policy, now)
            q = queue_rows(snap, live, self.ad, now)
            al = alert_rows(snap, self.ad)
            if not self.ok:
                al = [dict(SHAPES['alert'], key='hub_down', cat='HUB', machine='all', line=None, level='crit', since=self.last_ok, event_type='hub_down',
                           text=f'Hub unreachable ({self.hub.url}): {self.err}; showing data from {int(now - self.last_ok)}s ago')] + al
            # Exclude retired offline hosts (stale with no usable GPUs) so phantom idle cards do not skew cluster KPIs
            active_m = {m for m, r in live.items() if not (r.get('display_stale') and not (r.get('our_gpus') or []))}
            cards = [(m, g) for m, f in frames.items() if m in active_m for g in f['gpus']]
            avail = [(m, i, a) for m, r in live.items() if m in active_m for i, a in (r.get('gpu_availability') or {}).items()]
            kpi = {'alerts': len(al), 'available_cards': sum(a['xk_state'] == 'up' for _, _, a in avail),
                   'available_gib': r1(sum(g['total'] or 0 for _, g in cards), 2), 'backfill': 0,
                   'colab_total_gib': r1(sum(g['total'] or 0 for m, g in cards if 'endpoint' in g), 2),
                   'colab_used_gib': r1(sum(g['used'] or 0 for m, g in cards if 'endpoint' in g), 2), 'coverage': len(frames),
                   'idle_cards': sum(bool(g['idle']) for _, g in cards), 'notified': 0, 'own_cards': sum((g['own'] or 0) > 0.05 for _, g in cards),
                   'own_gib': r1(sum(g['own'] or 0 for _, g in cards), 2), 'placeable_gib': r1(sum(a['free_gib'] for _, _, a in avail if a['placeable']), 2),
                   'pool_mem_pct': r1(100 * sum(g['used'] or 0 for _, g in cards) / max(1e-9, sum(g['total'] or 0 for _, g in cards)), 2),
                   'pool_util': r1(sum(g['util'] or 0 for _, g in cards) / max(1, len(cards)), 2),
                   'queued': sum(j['status'] != 'running' for j in q), 'running': sum(j['status'] == 'running' for j in q), 'total_cards': len(cards),
                   'waiting_dep': sum(j['status'] == 'waiting_dep' for j in q)}
            self._view = {'now': now, 'live': live, 'frames': frames, 'queue': q, 'alerts': al, 'kpi': kpi, 'version': f'xc{self.version}'}
            return self._view

    def gpu_access(self):
        out = {}
        for sid, s in ((self.snap or {}).get('slots') or {}).items():
            if s.get('index') is not None:
                out.setdefault(self.ad.name(s['host']), {})[str(s['index'])] = self.ad.access(self.policy or {}, s['host'], str(s['index']))
        return out

    def policy_payload(self):
        v = copy.deepcopy(self.template)
        p, xp = v.setdefault('policy', {}), self.policy or {}
        ga = self.gpu_access()
        p.update(revision=xp.get('revision', 0), updated=xp.get('updated', ''), gpu_access=ga)
        lw_src = xp.get('line_weights') or {k: (v.get('weight', 1.0) if isinstance(v, dict) else float(v)) for k, v in (xp.get('lines') or {}).items()}
        p['line_weights'] = {l: lw_src.get(l, (p.get('line_weights') or {}).get(l, 1.0)) for l in set(p.get('line_weights') or {}) | set(lw_src)}
        self._fill_policy_model(v, p, xp, ga)
        v.update(gpu_access_view=ga, gpu_access_supported=True, rollback=False, combined_rollback=False, gpu_access_rollback=False,
                 read_only_preview=False, effective={m: {'revision': p['revision'], 'state': 'active'} for m in ga}, hub_url=self.hub.url)
        return v

    def _fill_policy_model(self, v, p, xp, ga):
        dash = self.ad.cfg or {}
        dm = dash.get('machines') or {}
        slots = (self.snap or {}).get('slots') or {}
        cap = {}
        for s in slots.values():
            if s.get('index') is not None and s.get('host'):
                cap[s['host']] = max(cap.get(s['host'], 0.0), float(s.get('vram') or 0.0))
        hosts = [self.ad.name(h) for h in (dash.get('order') or [])] or sorted(set(dm) | set(ga) | set(xp.get('machines') or {}))
        pm, params, presets, effective = {}, {}, {}, {}
        p['mode_parameters'], p['machine_limits'] = {}, {}
        for m in hosts:
            h = self.ad.back.get(m, m)
            mc = dm.get(m) or dm.get(h) or {}
            xm = (xp.get('machines') or {}).get(h) or (xp.get('machines') or {}).get(m) or {}
            n = int(mc.get('gpu_count') or len(ga.get(m) or {}))
            prio = {str(i): (xm.get('gpu_priority') or {}).get(str(i), 5) for i in range(n)}
            mode = machine_policy.normalize_mode(xm.get('mode')) or 'balanced'
            cpu = int(mc.get('cpu_total') or 32)
            note = xm.get('note', mc.get('subtitle') or '')
            pm[m] = dict(mode=mode, gpu_priority=prio, max_cards=xm.get('max_cards'), note=note,
                         base_cards=xm.get('base_cards', n), yield_mem_frac=xm.get('yield_mem_frac'),
                         label=xm.get('label') or mc.get('label') or m)
            limits = xp.get('machine_limits') or {}
            hard = (limits.get(h) or limits.get(m) or {}).get('gpu_gib')
            if hard is not None:
                p['machine_limits'][m] = {'gpu_gib': hard}
            presets[m], effective[m], p['mode_parameters'][m] = {}, {}, {}
            for key, preset in machine_policy.MODE_TABLE.items():
                settings = machine_policy.mode_settings(xp, h, key, m)
                default_cap = round(cap.get(h, 0.0), 2) or None
                presets[m][key] = dict(preset, gpu_cap_gib=default_cap, cpu_hard_max=cpu, cpu_margin=2)
                effective[m][key] = {**presets[m][key], **settings}
                p['mode_parameters'][m][key] = {'share_util_pct': settings['share_util_pct']}
                tune = machine_policy.lookup_mode_map(xm.get('tune'), key)
                visible = {k: tune[k] for k in ('gpu_cap_gib', 'gpu_margin_gib') if k in tune}
                if visible:
                    pm[m].setdefault('tune', {})[key] = visible
            params[m] = dict((v.get('parameters') or {}).get(m) or {})
            params[m].update(role=params[m].get('role', 'local' if mc.get('own_whole') else 'shared_queue'),
                             near_empty=True, idle_mem_gib=2, idle_util_pct=10, idle_seconds=600,
                             cpu_cap=cpu, cpu_base=min(16, cpu), cpu_absolute_cap=cpu, start_gap_s=3,
                             stack_max=0, excess_resumable_only=True, stack_ours=True, gpu_access=ga.get(m) or {},
                             exclusive_allowed=True, **pm[m])
            params[m].update(effective[m][mode])
        p['machines'] = pm
        v.update(parameters=params, presets=presets, mode_effective=effective, enabled=True,
                 booking=v.get('booking') or {'account_cards': 0, 'max_hours': 8},
                 locked=v.get('locked') or [{'label': 'Host OOM guard', 'value': 'sacrifices CPU-only jobs before GPU runs'}],
                 sources=v.get('sources') or [{'label': 'Live policy', 'path': 'hub:/v1/policy'}])

    # ---------------- Hub polling & SSE
    def poll_loop(self, every=5.0):
        last = 0.0
        while True:
            try:
                snap = None
                if time.time() - last >= every or self.snap is None:
                    snap, last = self.hub.get('/v1/snapshot'), time.time()
                    self.refresh_policy(False)
                tele = None if self.no_tele else self.tele_once()
                if snap is not None or tele is not None:
                    self.set(snap, tele)
            except Exception as e:  # noqa: BLE001
                self.set(err=f'{type(e).__name__}: {e}'[:300])
            time.sleep(2.0)

    def refresh_policy(self, bump=True):
        try:
            policy = self.hub.get('/v1/policy', timeout=10)
        except Exception:  # noqa: BLE001 - older hubs without /v1/policy default GPU access to 'use'
            return False
        with self.cv:
            if policy.get('revision', 0) >= (self.policy or {}).get('revision', 0):
                self.policy = policy
        if bump:
            self.set()
        return True

    def tele_once(self):
        try:
            return self.hub.get('/v1/telemetry').get('hosts')
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            self.no_tele = True


# ---------------------------------------------------------------- History endpoints
def trends(st, rng, metric, width):
    now, span = time.time(), SPANS[rng]
    step = max(10 if span <= 7200 else 60, span // max(100, width))
    fr = st.hist.frames(span, now)
    hosts, pool = {}, collections.defaultdict(list)
    for h, rows in fr.items():
        pts = [(f['ts'], f.get(metric)) for f in rows]
        for t, v in pts:
            if v is not None:
                pool[int(t // step)].append((t, v))
        idle_h = sum(f.get('idle') or 0 for f in rows) * (10 if span <= 7200 else 60) / 3600
        hosts[h] = {'series': {metric: series(pts, step, now - span, now)}, 'coverage_h': r1(len(rows) * (10 if span <= 7200 else 60) / 3600, 2),
                    'idle_h': r1(idle_h, 2)}
    agg = 'sum' if metric in ('own', 'running', 'idle', 'own_cards', 'other') else 'mean'
    pp = [(min(t for t, _ in xs), sum(v for _, v in xs) / (1 if agg == 'sum' else len(xs))) for xs in pool.values()]
    hosts['pool'] = {'series': {metric: series(sorted(pp), step, now - span, now)}, 'idle_h': None, 'coverage_h': None}
    cur = {m: {k: f.get(k) for k in FIELDS} for m, f in st.view()['frames'].items()}
    return {'ts': now, 'begin': now - span, 'end': now, 'range': rng, 'step': step, 'hosts': hosts, 'current': cur,
            'summary': {'today_idle_h': {h: v['idle_h'] for h, v in hosts.items() if h != 'pool'}, 'completed_1h': {}, 'by_line': {},
                        'throughput_per_s': {}, 'eta_s': None},
            'server_ms': 0.0, 'note': 'x-sched panel: local 10s/1m history; unknown intervals left blank.', 'prepared_at': now, 'fields': [metric]}


def kpi_history(st, rng):
    now, span = time.time(), SPANS[rng]
    rows = st.hist.kpis(span, now) or [(int(now), st.view()['kpi'])]
    cols = {'ts': [t for t, _ in rows], 'resolution_s': [60] * len(rows)}
    for k in KPI:
        cols[k] = [d.get(k) for _, d in rows]
    ser = {k: series([(t, d.get(k)) for t, d in rows], 60, now - span, now) for k in KPI}
    return {'format': 'columns-v1', 'range': rng, 'columns': cols, 'series': ser, 'gaps': {k: v['gaps'] for k, v in ser.items()},
            'note': 'Historical queue, alerts, and access policy left blank when unavailable.'}


def history_payload(st, rng):
    now, span = time.time(), SPANS.get(rng, 1800)
    out = {}
    for h, rows in st.hist.frames(span, now).items():
        out[h] = [[f['ts'], f.get('cpu'), f.get('memory'), [g.get('util') for g in f['gpus']], [g.get('used') for g in f['gpus']],
                   [g.get('total') for g in f['gpus']]] for f in rows]
    return {'range': rng, 'fast_s': 10, 'hosts': out}


def machine_history(st, host, rng):
    now, span = time.time(), SPANS.get(rng, 3600)
    def _fmt(rows):
        return [{'ts': f['ts'], 'gpu': f.get('gpu'), 'own': f.get('own'), 'other': f.get('other'),
                 'gib': f.get('gib'), 'gpus': f['gpus'], 'resolution_s': f.get('resolution_s', 10)} for f in rows]
    if host == 'all':
        by_host = st.hist.frames(span, now)
        return {'ts': now, 'host': 'all', 'range': rng, 'hosts': {h: _fmt(rows) for h, rows in by_host.items()}}
    rows = st.hist.frames(span, now, host).get(host, [])
    return {'ts': now, 'host': host, 'range': rng, 'rows': _fmt(rows)}


def idle_payload(st, rng):
    now, span = time.time(), SPANS[rng]
    day0 = time.mktime(time.localtime(now)[:3] + (0, 0, 0, 0, 0, -1))
    hosts = {}
    for h, rows in st.hist.frames(span, now).items():
        dt = 10 if span <= 7200 else 60
        hosts[h] = {'idle_h': r1(sum(f.get('idle') or 0 for f in rows) * dt / 3600, 2),
                    'today_idle_h': r1(sum(f.get('idle') or 0 for f in rows if f['ts'] >= day0) * dt / 3600, 2), 'coverage_s': len(rows) * dt}
    return {'ts': now, 'range': rng, 'begin': now - span, 'hosts': hosts, 'definition': 'x-sched: GPU with no own jobs and utilization <10% counts as idle',
            'incremental': False}


def timeline(st, rng, begin, end, res):
    now = time.time()
    end = float(end) if end else now
    begin = float(begin) if begin else end - SPANS.get(rng, 86400)
    v, ga, dt = st.view(), st.gpu_access(), 10 if end - begin <= 7200 else 60
    jobs, frames, lanes = collections.defaultdict(list), st.hist.frames(end - begin, end), []
    keys = ('name', 'line', 'card', 'gib', 'gpu_gib', 'gpu_gib_declared', 'cpu', 'cpu_measured', 'est_h', 'prog', 'ram_over', 'attempt', 'draining')
    for h, g, s, e, d in st.hist.jobs(begin, end):
        jobs[(h, g or 'CPU')].append((s, e, d))
    for m, f in v['frames'].items():
        for i in [str(g['i']) for g in f['gpus']] + (['CPU'] if f.get('cores') else []):
            js = sorted(jobs.get((m, i), []), key=lambda x: x[0])
            rows = [dict(SHAPES['tl_job'], **{k: d.get(k) for k in keys}, start=s, end=e, t0=s, seen=e, machine=m, gpu=i,
                         state='running' if now - e < 120 else 'done', resource='cpu' if i == 'CPU' else 'gpu') for s, e, d in js]
            ends, offs = [], []
            for s, e, _ in js:                                     # Co-located jobs: place in first non-overlapping track
                k = next((n for n, x in enumerate(ends) if x <= s), len(ends))
                ends[k:k + 1] = [e]
                offs.append(k)
            bands = {'start': [s for s, _, _ in js], 'end': [e for _, e, _ in js], 'offset': offs, 'job': list(range(len(js)))}
            samp, known, own_s = {'approximate': [], 'end': [], 'start': [], 'state': []}, 0, 0
            for fr in frames.get(m, []) if i != 'CPU' else []:     # GPU occupancy state (own/other/idle), merging adjacent identical runs
                gg = next((x for x in fr['gpus'] if str(x['i']) == i), None)
                if gg:
                    stt = 'own' if (gg.get('own') or 0) > 0.05 else 'other' if (gg.get('other') or 0) > 1 else 'idle'
                    known, own_s = known + dt, own_s + dt * (stt == 'own')
                    if samp['state'] and samp['state'][-1] == stt and fr['ts'] - samp['end'][-1] <= 2 * dt:
                        samp['end'][-1] = fr['ts'] + dt
                    else:
                        for k, x in (('approximate', False), ('start', fr['ts']), ('end', fr['ts'] + dt), ('state', stt)):
                            samp[k].append(x)
            lane = {'machine': m, 'gpu': i, 'idle_h': r1((known - own_s) / 3600, 2), 'own_pct': r1(100 * own_s / known, 1) if known else None,
                    'known_h': r1(known / 3600, 2), 'bands': bands, 'bands_own': bands, 'jobs': {k: [r[k] for r in rows] for k in (rows[0] if rows else {})}}
            if i == 'CPU':                                         # CPU lane: core count, idle core-hours, per-point breakdown
                fs = [x for x in frames.get(m, []) if x.get('cores') and x.get('cpu') is not None]
                busy = [x['cores'] * x['cpu'] / 100 for x in fs]
                own = [min(b, x.get('cpu_own') or 0) for b, x in zip(busy, fs)]
                cp = {'ts': [x['ts'] for x in fs], 'end': [x['ts'] + dt for x in fs], 'own': own, 'other': [b - o for b, o in zip(busy, own)], 'free': [x['cores'] - b for b, x in zip(busy, fs)],
                      'booked': own, 'total': [x['cores'] for x in fs], 'coverage': [1] * len(fs)}
                lane.update(resource='cpu', total=f.get('cores'), idle_core_h=r1(sum(cp['free']) * dt / 3600, 2), cpu_points=cp, samples={},
                            known_h=r1(len(fs) * dt / 3600, 2), own_pct=r1(100 * sum(own) / max(1e-9, sum(busy)), 1) if fs else None, idle_h=0)
            else:
                lane.update(total=next((g['total'] for g in f['gpus'] if str(g['i']) == i), None), locked=False, cpu_points={}, samples=samp,
                            access=(ga.get(m) or {}).get(i, st.ad.access({}, m, i)))
            lanes.append(lane)
    summ = {m: {'idle_h': r1(sum(x['idle_h'] or 0 for x in lanes if x['machine'] == m), 2), 'own_h': None, 'lines': {},
                'known_h': r1(sum(x['known_h'] or 0 for x in lanes if x['machine'] == m), 2)} for m in v['frames']}
    unsched = [{'name': j['name'], 'reason': j['reason_human'] or 'Waiting for resources', 'line': j.get('line')} for j in v['queue'] if j['status'] != 'running']
    return dict(SHAPES['timeline'], ts=now, range=rng, begin=begin, end=end, summary=summ, unscheduled=unsched[:800], res=int(res or 60), lanes=lanes, line_palette=st.export_lines())


def core_payload(st):
    snap, now, v = st.snap or {}, time.time(), copy.deepcopy(SHAPES['core'])
    v['router_health'].update(ok=st.ok, age_s=r1(now - st.last_ok, 1), source=f'xcluster hub {st.hub.url}', solve_ms=snap.get('solve_ms'),
                              pending=sum(t.get('state') == 'pending' for t in (snap.get('tasks') or {}).values()),
                              placed=sum(a.get('state') in ALIVE for a in (snap.get('attempts') or {}).values()), error='' if st.ok else st.err,
                              hosts_stale=[st.ad.name(h) for h, x in (snap.get('hosts') or {}).items() if x.get('stale') and not x.get('virtual')])
    v['schedule_plan'].update(ts=snap.get('ts'))
    v['schedule_plan']['solver']['ts'] = snap.get('ts')
    return dict(v, ts=now, mute=st.mute)


# ---------------------------------------------------------------- Write operations -> hub policy patches
class Writes:
    def __init__(self, st):
        self.st, self.tokens, self.tasks = st, {}, {}
        self.preview_key = secrets.token_bytes(32)

    def mint(self):                                   # Single-use write token (valid 30m, rotated on every write)
        now, tok = time.time(), secrets.token_urlsafe(24)
        self.tokens = dict({k: v for k, v in self.tokens.items() if now - v < 1800}, **{tok: now})
        return tok

    def check(self, tok):
        if self.tokens.pop(tok, None) is None:
            raise PermissionError('Write token expired; reload and retry')

    def cards_patch(self, req):
        if not isinstance(req, dict) or set(req) - {'changes', 'max_cards'}:
            raise ValueError('Unknown patch fields')
        if req.get('max_cards'):
            raise ValueError('x-sched policy does not support max_cards; use line weights or mark GPUs as lend/off')
        patch = {}
        if not isinstance(req.get('changes', []), list) or not isinstance(req.get('max_cards', []), list):
            raise ValueError('Invalid card request')
        for r in req.get('changes', []):
            if not isinstance(r, dict) or set(r) - {'machine', 'gpu', 'state', 'note', 'evict'}:
                raise ValueError('Unknown card fields')
            if str(r.get('gpu')) not in self.st.gpu_access().get(r.get('machine'), {}):
                raise ValueError('Unknown GPU')
            st = {'lent': 'lend'}.get(r.get('state'), r.get('state'))
            if st not in ('use', 'lend', 'off'):
                raise ValueError('Invalid GPU state: ' + str(r.get('state')))
            c = {'state': st, 'note': str(r.get('note') or '')[:200], 'evict': None, 'confirmed': None}
            if r.get('evict') == 'now':
                c.update(evict='now', confirmed=True)
            patch[f"{self.st.ad.back.get(r.get('machine'), r.get('machine'))}/{r.get('gpu')}"] = c
        return patch

    @staticmethod
    def _changes(before, after, allowed):
        if not isinstance(after, dict) or set(after) - allowed:
            raise ValueError(f'Unknown settings. Expected {sorted(allowed)}')
        # Clearing an input deletes its key from the browser draft.
        return {k: after.get(k) for k in before.keys() | after.keys()
                if before.get(k) != after.get(k) or type(after.get(k)) is bool}

    @classmethod
    def _profile_changes(cls, before, after, fields):
        after = _profiles(after)
        changes = {}
        for mode in before.keys() | after.keys():
            delta = cls._changes(before.get(mode, {}), after.get(mode, {}), fields)
            if delta:
                changes[mode] = delta
        return changes

    def _plan(self, body):
        allowed = {'revision', 'combined', 'rollback', 'dry_run', 'preview_id', 'policy', 'gpu_access_request', 'async', 'force'}
        if set(body) - allowed or body.get('rollback') or type(body.get('dry_run', False)) is not bool or type(body.get('force', False)) is not bool:
            raise ValueError('Invalid policy request or unsupported rollback')
        force = bool(body.get('force'))
        cur = self.st.policy_payload()['policy']
        rev, draft = cur['revision'], body.get('policy', {})
        if not isinstance(draft, dict) or set(draft) - set(cur):
            raise ValueError('Unknown policy fields')
        if not force:
            if 'policy' in body and 'revision' not in body and 'revision' not in draft:
                raise ValueError('Missing policy revision')
            for obj in (body, draft):
                if 'revision' in obj:
                    machine_policy.check_policy_revision(obj['revision'], rev)
        cards = self.cards_patch(body.get('gpu_access_request', {}))
        patch = {'cards': cards} if cards else {}
        editable = {'machines', 'mode_parameters', 'machine_limits', 'line_weights'}
        for key, rows in draft.items():
            if key == 'gpu_access':
                # The UI mirrors pending card edits here. Only the explicit request writes cards.
                if not isinstance(rows, dict):
                    raise ValueError('Invalid GPU access draft')
                for m, entries in rows.items():
                    if m not in cur[key] or not isinstance(entries, dict):
                        raise ValueError('Invalid GPU access machine')
                    for idx, value in entries.items():
                        old = cur[key][m].get(idx)
                        if not old or not isinstance(value, dict) or set(value) - set(old) - {'evict'}:
                            raise ValueError('Invalid GPU access draft')
                        if value != old and f"{self.st.ad.back.get(m, m)}/{idx}" not in cards:
                            raise ValueError('Missing card change')
                continue
            if key not in editable:
                if force and key in ('revision', 'updated'):
                    continue
                if rows != cur[key]:
                    raise ValueError(f'Read-only policy field: {key}')
                continue
            if not isinstance(rows, dict):
                raise ValueError(f'Invalid {key}')
            if key == 'line_weights':
                weights = {l: {'weight': w} for l, w in rows.items() if type(w) is bool or w != cur[key].get(l)}
                if weights:
                    patch['lines'] = weights
                continue
            # Clearing a host-wide limit removes the host from machine_limits.
            hosts = rows.keys() | cur[key].keys() if key == 'machine_limits' else rows.keys()
            for m in hosts:
                if m not in cur['machines'] or not isinstance(rows.get(m, {}), dict):
                    raise ValueError(f'Unknown or invalid machine: {m}')
                old, new = cur[key].get(m, {}), rows.get(m, {})
                if key == 'machines':
                    fields = {'mode', 'base_cards', 'yield_mem_frac', 'tune'}
                    for k in new.keys() - fields:
                        if k not in old or new[k] != old[k]:
                            raise ValueError(f'Unsupported machine setting: {k}')
                    delta = {}
                    for k in new.keys() & (fields - {'tune'}):
                        val = machine_policy.normalize_mode(new[k]) if k == 'mode' else new[k]
                        if val != old.get(k) or type(val) is bool or (k == 'base_cards' and type(val) is not int):
                            delta[k] = val
                    tune = self._profile_changes(old.get('tune', {}), new.get('tune', {}), {'gpu_cap_gib', 'gpu_margin_gib'})
                    if tune:
                        delta['tune'] = tune
                elif key == 'mode_parameters':
                    delta = self._profile_changes(old, new, {'share_util_pct'})
                else:
                    delta = self._changes(old, new, {'gpu_gib'})
                if delta:
                    patch.setdefault(key, {})[self.st.ad.back.get(m, m)] = delta
        if patch:
            counts = {self.st.ad.back.get(m, m): len(row['gpu_priority']) for m, row in cur['machines'].items()}
            machine_policy.apply_policy_patch({}, patch, aliases={}, counts=counts, actor='panel:user')
        return rev, patch

    def plan(self, body):
        """Keep the legacy cards, lines and additional section names interface."""
        _, patch = self._plan(body)
        return patch.pop('cards', {}), patch.pop('lines', {}), sorted(patch)

    def apply(self, path, body):
        if path == '/api/policy/rollback':
            raise ValueError('Full policy rollback is unavailable')
        force = bool(body.get('force'))
        with self.st.cv:
            rev, patch = self._plan(body)
        if not patch:
            raise ValueError('No applicable changes')
        diff = [f'{section}.{name} → {json.dumps(change, sort_keys=True)}'
                for section, rows in patch.items() for name, change in rows.items()]
        message = json.dumps(['force' if force else rev, patch], sort_keys=True).encode()
        preview = hmac.new(self.preview_key, message, 'sha256').hexdigest()
        if body.get('dry_run'):
            return {'dry_run': True, 'preview_id': preview, 'revision': rev,
                    'changes': body.get('gpu_access_request') or {'changes': [], 'max_cards': []},
                    'impacts': [], 'policy_diff': diff, 'affected_jobs': [], 'rollback': False,
                    'whatif': {'available': False, 'reason': 'Waiting for scheduler fields'}}
        if not force and 'preview_id' in body and body['preview_id'] != preview:
            raise ValueError('Preview expired or changed. Reload and preview again.')
        hub_body = {'patch': patch, 'actor': 'panel:user',
                    'note': 'panel: ' + '; '.join(diff)[:300]}
        if not force:
            hub_body['expect_revision'] = rev
        code, out = self.st.hub.post('/v1/policy', hub_body)
        if code != 200:
            self.st.refresh_policy()
            raise ValueError(f"Hub rejected ({code}): {out.get('error', '')}"[:500])
        if not self.st.refresh_policy() or self.st.policy.get('revision', 0) < out['revision']:
            raise ValueError('Hub accepted the policy but refresh failed. Reload before editing.')
        policy = self.st.policy_payload()['policy']
        return {'dry_run': False, 'revision': out['revision'], 'updated': policy['updated'], 'rollback': False,
                'results': [{'change': d, 'result': 'ok'} for d in diff], 'policy': policy, 'sync': 'Written to x-sched hub'}

    def handle(self, path, body):
        if path in ('/api/policy/apply', '/api/policy/rollback') and body.get('async') is True:
            tid = secrets.token_urlsafe(16)
            b = {k: v for k, v in body.items() if k != 'async'}
            try:
                self.tasks[tid] = {'status': 'done', 'result': self.apply(path, b)}
            except (ValueError, KeyError, TypeError, OSError) as e:
                self.tasks[tid] = {'status': 'failed', 'error': str(e)}
            return {'queued': True, 'task_id': tid}
        if path in ('/api/policy/apply', '/api/policy/rollback'):
            return self.apply(path, body)
        if path == '/api/core/mute':                  # Local panel alert mute only (does not alter hub state)
            m, now = int(body.get('minutes') or 0), time.time()
            self.st.mute = {'muted': m > 0, 'until': now + 60 * m if m > 0 else 0.0, 'remaining_s': 60.0 * m, 'minutes': m,
                            'reason': str(body.get('reason') or ''), 'by': 'panel:user', 'ts': now}
            return {'mute': self.st.mute}
        raise ValueError('Unsupported write endpoint: ' + path)


# ---------------------------------------------------------------- HTTP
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
