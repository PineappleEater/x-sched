"""Turn the Hub's snapshot and telemetry into the rows that the dashboard shows. Memory is in GiB."""
import collections
import math

from ..kernel import machine_policy
from ..kernel.schema import ALIVE, TERMINAL
from .line_palette import LinePaletteRegistry

CLOUD_TIERS = {'t4', 'l4', 'g4', 'a100', 'h100'}
ISSUER = ('issuer_session', 'issuer_label', 'submitted_via')
IDLE_UTIL_PCT, IDLE_FREE_GIB = 15, 8


def number(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def text(value):
    return value if isinstance(value, str) else ''


# The telemetry of a machine, as far as the dashboard reads it. Whoever has the key of an agent can send what they like.
REPORT = dict(
    dict.fromkeys(('recv', 'cpu_busy_pct', 'cpu_cores', 'cpu_own_cores', 'load1', 'mem_total_gb', 'mem_avail_gb', 'mem_own_gb'), number), own_whole=bool,
    gpus=[dict(i=str, name=text, used=number, total=number, util=number, temp=number)],
    gproc={str: dict(exact=bool, own_mib=number, other_procs=[dict(user=text, comm=text, mib=number)])},
    disks=[dict(path=text, total_gb=number, free_gb=number)], cpu_by_job={str: number},
    progress={str: dict(done=number, total=number, stage=text, ts=number, t0=number)})
OLD_PROCESSES = [dict(pid=number, cmd=text, comm=text, kind=text, age_s=number, cpu_pct=number, d_duration_s=number)]


def checked(value, shape):
    """What there is of `value` in the right shape. A key `str` stands for any key."""
    if isinstance(shape, list):
        return [checked(v, shape[0]) for v in value] if isinstance(value, list) else []
    if not isinstance(shape, dict):
        return shape(value)
    value = value if isinstance(value, dict) else {}
    return {k: checked(v, shape[str]) for k, v in value.items()} if str in shape else {k: checked(value.get(k), s) for k, s in shape.items()}


def in_order(indexes):
    """GPU numbers as text, from 0 to 10."""
    return sorted(indexes, key=lambda i: (len(i), i))


def by_line(jobs, gib):
    """Share the memory that our jobs use on a GPU among their lines, in proportion to what they have booked."""
    booked, lines = sum(j['gib'] for j in jobs), collections.Counter()
    for j in jobs:
        lines[j['line']] += gib * j['gib'] / booked if booked else gib / len(jobs)
    return {line: round(v, 3) for line, v in lines.items()}


def gpu_row(i, name, total, used, own, jobs, util, **more):
    """`own` is what our jobs use of the memory and `other` what other people use."""
    own = min(used, own)
    return dict(i=i, name=name, total=round(total, 3), used=round(used, 3), own=round(own, 3), other=round(used - own, 3),
                own_by_line=by_line(jobs, own), util=util, **more)


class Adapter:
    """Builds the rows. Machines and lines get the names here that the dashboard knows them by."""

    def __init__(self, cfg, alias, palette=None):
        self.cfg, self.alias = cfg, alias                         # alias: the Hub's name of a machine -> its name in the dashboard
        self.back = {name: host for host, name in alias.items()}
        self.palette = palette or LinePaletteRegistry(seeds=cfg.get('lines'))

    def name(self, host):
        return self.alias.get(host, host)

    def line(self, name, task):
        """The id of a job's business line. A line that is new gets its color here."""
        return self.palette.resolve_and_register(task.get('line'), name=name or '')

    def access(self, policy, host, i):
        """Whether x-sched may use a GPU, and why not."""
        cards = policy.get('gpu_access') or {}
        setting = (cards.get(self.name(host)) or cards.get(host) or {}).get(i) or {}
        return {'access': machine_policy.gpu_state(setting), 'note': setting.get('note') or ''}

    def machines(self, snap, telemetry, policy, now):
        """A row for each machine that the Hub knows: {name: row}."""
        tasks, runs, slots = snap.get('tasks') or {}, collections.defaultdict(list), collections.defaultdict(dict)
        for sid, slot in (snap.get('slots') or {}).items():
            if str(slot.get('index')).isdigit():                    # the others are for jobs without a GPU
                slots[slot['host']][sid] = dict(slot, index=str(slot['index']))
        for aid, attempt in (snap.get('attempts') or {}).items():
            if attempt.get('state') in ALIVE:
                runs[attempt['host']].append((aid, attempt))
        rows = {}
        for host, known in (snap.get('hosts') or {}).items():
            facts = checked(telemetry.get(host), REPORT)
            jobs = [self.job(aid, attempt, tasks.get(attempt.get('task')) or {}, facts, slots[host]) for aid, attempt in runs[host]]
            row = {'ok': not known.get('stale'), 'ts': max(known.get('last') or 0, facts['recv'] or 0) or now, 'jobs': jobs,
                   'old_processes': [p for p in checked(known.get('d_zombies'), OLD_PROCESSES) if p['pid']]}
            gpus = {slot['index']: slot for slot in slots[host].values()}
            if 'colab' in (known.get('caps') or []) or gpus and not facts['gpus'] and CLOUD_TIERS.issuperset(s.get('tier') for s in gpus.values()):
                rows[self.name(host)] = self.cloud(row, gpus, facts, policy, now)
            else:
                rows[self.name(host)] = self.own(row, host, gpus, facts, policy)
        return rows

    def own(self, row, host, slots, facts, policy):
        """A machine of ours or one that we share, with the GPUs it reports and those the scheduler knows."""
        reported = {g['i']: g for g in facts['gpus'] if g['i'].isdigit()}
        gpus = []
        for i in in_order({*reported, *slots}):
            g, slot, processes = reported.get(i) or {}, slots.get(i) or {}, facts['gproc'].get(i) or {}
            jobs, access = jobs_on(row['jobs'], i), self.access(policy, host, i)
            booked = sum(j['gib'] for j in jobs)
            total = (g.get('total') or 0) / 1024 or slot.get('vram') or 0.0
            used = (g.get('used') or 0) / 1024 if g else booked
            if processes.get('exact'):
                own = (processes.get('own_mib') or 0) / 1024
            elif facts['own_whole']:
                own = used if jobs else 0.0
            else:
                own = booked
            idle = (row['ok'] and slot.get('state') == 'up' and access['access'] == 'use' and not jobs and own < 0.5
                    and g.get('util') is not None and g['util'] < IDLE_UTIL_PCT and total - used >= min(IDLE_FREE_GIB, total / 2))
            gpus.append(gpu_row(i, g.get('name') or 'GPU', total, used, own, jobs, g.get('util'), temp=g.get('temp'), tier=slot.get('tier'), idle=idle,
                                exact=processes.get('exact') or facts['own_whole'], processes=processes.get('other_procs') or [], **access))
        numbers = ('cpu_busy_pct', 'cpu_cores', 'cpu_own_cores', 'load1', 'mem_total_gb', 'mem_avail_gb', 'mem_own_gb')
        return dict(row, gpus=gpus, disks=[d for d in facts['disks'] if d['total_gb'] and d['free_gb'] is not None], **{k: facts[k] for k in numbers})

    def cloud(self, row, slots, facts, policy, now):
        """A pool of GPUs that are rented when a job needs one. `gpus` has the rented ones, and `stopped` the others."""
        gpus, stopped, reported = [], [], {g['i']: g for g in facts['gpus']}
        for i in in_order(slots):
            slot, jobs, g = slots[i], jobs_on(row['jobs'], i), reported.get(i) or {}
            name, total = str(slot.get('tier') or 'GPU').upper(), slot.get('vram') or 0.0
            if slot.get('state') not in ('up', 'booting'):
                stopped.append({'i': i, 'name': name, 'total': total})
                continue
            measured = g.get('used') is not None
            used = g['used'] / 1024 if measured else sum(j['gib'] for j in jobs)
            gpus.append(gpu_row(i, name, total, used, used if jobs else 0.0, jobs, g.get('util'), tier=slot.get('tier'), idle=False,
                                exact=measured, processes=[], access='use', note='', booting=slot['state'] == 'booting',
                                since=min((j['t0'] for j in jobs if j['t0']), default=slot.get('idle_since') or now)))
        return dict(row, cloud=True, gpus=gpus, stopped=stopped, balance_cu=(policy.get('paid') or {}).get('balance_cu'))

    def job(self, aid, attempt, task, facts, slots):
        """An attempt that is running. A job on several GPUs names them all, as in "0,1"."""
        name, booked, good = attempt.get('task'), attempt.get('booked') or {}, attempt.get('goodput') or {}
        gpus = [slots[sid]['index'] for sid in attempt.get('slots') or [attempt.get('slot')] if sid in slots]
        rate, progress, seen = number((attempt.get('receipt') or {}).get('rate_per_s')), None, facts['progress'].get(name) or {}
        if seen.get('total'):
            done, total = float(seen['done'] or 0), float(seen['total'])
            if not rate and seen['t0'] and seen['ts']:
                rate = done / max(1.0, seen['ts'] - seen['t0'])
            progress = {'done': done, 'total': total, 'pct': round(100 * done / total, 1), 'stage': seen['stage'], 'ts': seen['ts'],
                        'eta_s': round((total - done) / rate, 1) if rate else None}
        return {'name': name, 'attempt': aid, 'family': task.get('family') or '', 'line': self.line(name, task), 'card': task.get('card') or '',
                'gpu': ','.join(gpus) or None, 'gib': round(float(booked.get('vram', task.get('gpu_gib')) or 0), 2),
                'gib_asked': float(task.get('gpu_gib') or 0), 'cpu': booked.get('cpu', task.get('cpu')), 'cpu_used': facts['cpu_by_job'].get(name),
                'ram_over': attempt.get('ram_over'), 't0': attempt.get('started_ts') or attempt.get('dispatched_ts'), 'prog': progress, 'rate': rate,
                'eff': good.get('eff'), 'eff_tier': good.get('ref_tier'), 'eff_gpu': good.get('card_eff'), 'eff_n': good.get('n'), 'mfu': good.get('mfu'),
                **{k: task[k] for k in ISSUER if task.get(k)}}


def jobs_on(jobs, i):
    return [j for j in jobs if j['gpu'] and i in j['gpu'].split(',')]


def queue_rows(snap, machines, adapter):
    """The jobs that run (`running`), and those that wait for a machine (`resource`) or for another job (`dependency`)."""
    tasks, asked = snap.get('tasks') or {}, {q.get('task'): q for q in snap.get('queue') or []}
    rows = [dict(job, status='running', machine=m) for m, row in machines.items() for job in row['jobs']]
    running, pools = {r['name'] for r in rows}, collections.defaultdict(list)
    for host, known in (snap.get('hosts') or {}).items():
        for pool in known.get('pools') or [known.get('pool')]:
            pools[pool].append(adapter.name(host))
    for name, t in tasks.items():
        if t.get('state') in (*TERMINAL, 'running', 'verifying_outputs') or name in running:
            continue
        after = [p for p in t.get('after') or [] if (tasks.get(p) or {}).get('state') != 'done']
        why = (asked.get(name) or {}).get('reason') or t.get('why') or ''
        waits = after or why.lower().startswith(('waiting for parent', 'waiting on parent', 'waiting upstream'))
        rows.append({'name': name, 'status': 'dependency' if waits else 'resource', 'line': adapter.line(name, t), 'card': t.get('card') or '',
                     'gib': float(t.get('gpu_gib') or 0), 'cpu': t.get('cpu') or 1, 'after': after, 'reason': why, 'submitted': t.get('submit_ts'),
                     'candidates': sorted({m for pool in t.get('prefer') or t.get('pins') or [] for m in pools[pool]}),
                     **{k: t[k] for k in ISSUER if t.get(k)}})
    return rows


def alert_rows(snap, adapter):
    return [{'key': a.get('id'), 'text': a.get('msg') or '', 'since': a.get('ts'), 'level': a.get('level') or 'warn', 'line': a.get('line') or '',
             'machine': adapter.name(a.get('host') or '')} for a in snap.get('alerts') or []]
