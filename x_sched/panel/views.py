"""The answers to the GET requests of the dashboard."""
import collections
import copy
import time

from ..kernel.schema import ALIVE
from .adapter import r1, SHAPES

SPANS = {'30m': 1800, '1h': 3600, '3h': 10800, '6h': 21600, '24h': 86400, '7d': 604800, '30d': 2592000}
FIELDS = ('gpu', 'mem', 'own', 'cpu', 'running', 'idle', 'memory', 'own_cards', 'other')
KPI = ('alerts', 'available_cards', 'available_gib', 'backfill', 'colab_total_gib', 'colab_used_gib', 'coverage', 'idle_cards', 'notified',
       'own_cards', 'own_gib', 'placeable_gib', 'pool_mem_pct', 'pool_util', 'queued', 'running', 'total_cards', 'waiting_dep')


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


def live(st):
    v = st.view()
    st.register_lines(v['live'], v['queue'])
    return {'ts': v['now'], 'machines': v['live'], 'mute': st.mute, 'version': v['version'], 'full': True, 'line_palette': st.export_lines()}


def live_gpu(st):
    v = st.view()
    return {'ts': v['now'], 'machines': v['frames'], 'source': 'xcluster', 'streams': {h: {'source': 'xcluster'} for h in v['frames']}}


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
