"""The answers to the GET requests of the dashboard."""
import collections
import time

from .adapter import in_order

METRICS = ('gpu', 'mem', 'own', 'cpu', 'running', 'idle')
WEIGHTS = {'gpu': 'n', 'mem': 'gib', 'cpu': 'cores'}         # what the mean over all machines is weighted by. Other numbers add up.
PAGE = 50
TIMELINE_STEPS = 1200


def live(st):
    """`ts` is when the Hub answered last, and `now` what the clock of this machine says."""
    machines = st.view()['machines']
    return {'now': time.time(), 'ts': st.last_ok, 'machines': machines, 'lines': st.ad.palette.export_lines()}


def snapshot(st, category, machine, offset):
    """The alerts, what was wasted today, and a page of the jobs of one category that run or may run on a machine."""
    view = st.view()
    rows = [j for j in view['queue'] if machine in ('all', j.get('machine')) or 'candidates' in j and machine in (j['candidates'] or [machine])]
    shown = [j for j in rows if j['status'] == category]
    groups = collections.Counter(f"{j['card'] or j['line']}|{','.join(j['after'])}" for j in shown if category == 'dependency')
    offset = min(offset, max(0, len(shown) - 1) // PAGE * PAGE)          # the list may have become shorter
    return {'alerts': view['alerts'], 'waste': st.snap.get('waste'), 'idle_today_h': st.idle_today(), 'throughput': st.snap.get('throughput') or [],
            'waiting': collections.Counter(j['status'] for j in view['queue'] if j['status'] != 'running'),
            'queue': {'rows': shown[offset:offset + PAGE], 'offset': offset, 'total': len(shown), 'groups': groups,
                      'counts': collections.Counter(j['status'] for j in rows)}}


def kpi_history(st):
    """What the tiles have shown in the last half hour, minute by minute."""
    now = time.time()
    rows = st.hist.kpis(now - 1800) or [(now, st.view()['kpi'])]
    return {'ts': [t for t, _ in rows], **{k: [kpi.get(k) for _, kpi in rows] for k in st.view()['kpi']}}


def gpu_history(st):
    """The last hour of each GPU: {machine: [{ts, gpus: [{i, total, own, other, util}]}]}."""
    now, keys = time.time(), ('i', 'total', 'own', 'other', 'util')
    return {name: [{'ts': row['ts'], 'gpus': [{k: g.get(k) for k in keys} for g in row['gpus']]} for row in rows]
            for name, rows in st.hist.frames(now - 3600, now).items()}


def means(points, begin, end, step):
    """The means of [(time, value)] over steps of equal length, or None where nothing is known."""
    first = int(begin // step)
    sums = [[0.0, 0] for _ in range(int(end // step) - first + 1)]
    for t, value in points:
        if value is not None:
            sums[int(t // step) - first][0] += value
            sums[int(t // step) - first][1] += 1
    return [round(total / n, 3) if n else None for total, n in sums]


def trends(st, metric, begin, end, step):
    """How a number went between two moments, for each machine and for all of them together ('all')."""
    step, weight = max(step, st.hist.step(begin)), WEIGHTS.get(metric)
    values, weights = {}, {}
    for name, rows in st.hist.frames(begin, end).items():
        values[name] = means([(row['ts'], row.get(metric)) for row in rows], begin, end, step)
        weights[name] = means([(row['ts'], row.get(weight) or 1) for row in rows], begin, end, step)
    together = []
    for k in range(int(end // step) - int(begin // step) + 1):
        known = [(values[name][k], weights[name][k]) for name in values if values[name][k] is not None]
        total = sum(v * w for v, w in known) / sum(w for _, w in known) if weight and known else sum(v for v, _ in known)
        together.append(round(total, 3) if known else None)
    idle = st.hist.idle_hours(begin, end)
    return {'begin': begin // step * step, 'step': step, 'values': {'all': together, **values}, 'idle_h': {'all': round(sum(idle.values()), 2), **idle}}


def rows_of(jobs):
    """The jobs by their start. Each gets the first row that is free, so that jobs which ran at the same time are drawn above each other."""
    ends, out = [], []
    for job in sorted(jobs, key=lambda j: (j['start'], -j['end'])):
        row = next((n for n, end in enumerate(ends) if end <= job['start'] + 30), len(ends))
        ends[row:row + 1] = [job['end']]
        out.append(dict(job, row=row))
    return out


def timeline(st, begin, end):
    """What ran on each GPU, and on the CPU, of each machine between two moments. `ours`, `others` and `idle` are shares of the time
    (of a GPU), `ours` and `others` also those of the cores that were in use, over steps of equal length."""
    now, machines = time.time(), st.view()['machines']
    step = max(st.hist.step(begin), (end - begin) // TIMELINE_STEPS)
    running = {job['attempt'] for row in machines.values() for job in row['jobs']}
    frames, jobs = st.hist.frames(begin, min(end, now)), collections.defaultdict(list)
    for name, gpu, start, stop, job in st.hist.jobs(begin, end):
        kept = {k: job.get(k) for k in ('name', 'attempt', 'card', 'gib', 'cpu', 'prog')}
        jobs[name, gpu].append(dict(kept, line=st.ad.palette.resolve(job.get('line'), job.get('name')), start=start, end=stop, running=kept['attempt'] in running))

    def lane(name, gpu, total, use):
        """`use` gives the shares in one sample."""
        points = [(row['ts'], use(row) or {}) for row in frames.get(name, [])]
        shares = {k: means([(t, used.get(k)) for t, used in points], begin, min(end, now), step) for k in ('ours', 'others', *(['idle'] if gpu else []))}
        return {'gpu': gpu, 'total': total, **shares, 'jobs': rows_of(jobs[name, gpu])}

    def gpu_use(i):
        def use(row):
            g = next((g for g in row['gpus'] if g['i'] == i), None)
            ours = g and (g.get('own') or 0) > 0.05
            return g and {'ours': int(ours), 'others': int(not ours and (g.get('other') or 0) > 1), 'idle': int(bool(g.get('idle')))}
        return use

    def cpu_use(row):
        if row.get('cores') and row.get('cpu') is not None:
            busy = row['cpu'] / 100
            ours = min(busy, (row.get('cpu_own') or 0) / row['cores'])
            return {'ours': ours, 'others': busy - ours}

    out = []
    for name, row in machines.items():
        totals = {g['i']: g['total'] for g in row['gpus']}
        gpus = in_order({*totals, *(gpu for machine, gpu in jobs if machine == name and gpu)})
        lanes = [lane(name, i, totals.get(i), gpu_use(i)) for i in gpus]
        if row.get('cpu_cores') or jobs.get((name, None)):
            lanes.append(lane(name, None, row.get('cpu_cores'), cpu_use))
        out.append({'name': name, 'lanes': lanes})
    return {'ts': now, 'begin': begin // step * step, 'end': end, 'step': step, 'machines': out}
