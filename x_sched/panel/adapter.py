"""Turn the Hub's snapshot and telemetry into the rows that the dashboard shows."""
import collections
import copy
import json
import os

from ..kernel import machine_policy
from ..kernel.schema import ALIVE

HERE = os.path.dirname(os.path.abspath(__file__))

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


def quota_view(bal):
    """Cloud balance view: reflects policy balance when present, empty shape otherwise."""
    return dict(copy.deepcopy(SHAPES['quota']), balance_cu=bal, total_remaining_cu=bal, collection_ok=bal is not None,
                collection_error=None if bal is not None else 'No data', stale=bal is None)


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
