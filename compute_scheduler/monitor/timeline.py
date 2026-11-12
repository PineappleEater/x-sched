"""History and conservative queue plans. Unknown samples are never called idle."""
import copy
from compute_scheduler.policy.core import Rejected
from compute_scheduler.pool.admission import candidates, placement, validate_job
from .statistics import finite, throughput


def details(job):
    return dict(throughput=throughput(job), cpu=job.get('allocated_cpu', job.get('cpu')),
                cpu_measured=job.get('cpu_measured'), progress=job.get('progress', {}))


def build(p, jobs, samples, now):
    result, unscheduled = [], []
    for first, second in zip(samples, samples[1:]):
        if second['ts'] - first['ts'] > p['gates']['telemetry_max_age_s']:
            kind = 'unknown'
        else:
            kind = None
        for name, snap in first['machines'].items():
            if finite(snap.get('cpu_busy_cores')) and finite(snap.get('cpu_owned_cores')) and snap.get('cpu_total', 0) > 0:
                booked = sum(j.get('allocated_cpu', j.get('cpu', 0)) for j in first['jobs'].values()
                             if j.get('machine') == name and j['state'] in ('placed', 'running'))
                result.append(dict(machine=name, gpu='cpu', start=first['ts'], end=second['ts'],
                                   kind=kind or 'cpu', name='CPU', total_gib=snap['cpu_total'], memory_gib=0,
                                   owned=snap['cpu_owned_cores'], external=max(0, snap['cpu_busy_cores']-snap['cpu_owned_cores']),
                                   booked=booked, estimated=False))
            for g, row in snap.get('gpus', {}).items():
                active = [j for j in first['jobs'].values() if j.get('machine') == name and j.get('gpu') == g and j['state'] in ('placed','running')]
                for j in active or [None]:
                    result.append(dict(machine=name, gpu=g, start=first['ts'], end=second['ts'],
                                       kind=kind or ('job' if j else 'external' if row['used_gib'] > p['modes']['normal']['idle_mem_gib'] else 'idle'),
                                       name=j['name'] if j else 'Unknown' if kind else 'External' if row['used_gib'] > 1 else 'Idle',
                                       team=j.get('team', 'jobs') if j else '', memory_gib=j['gpu_gib'] if j else row['total_gib'],
                                       total_gib=row['total_gib'], estimated=False, **(details(j) if j else {})))
    latest = samples[-1]['machines'] if samples else {}
    virtual = copy.deepcopy(jobs)
    finishes = {}
    for n, j in virtual.items():
        if j['state'] in ('running', 'placed'):
            remaining = max(60, j['est_h']*3600 - (now-j.get('started', now)))
            progress = j.get('progress', {})
            if progress.get('done', 0) > 0 and progress.get('total', 0) > progress['done']:
                remaining = (now-j['started']) * (progress['total']-progress['done']) / progress['done']
            finishes[n] = now + remaining
            if j.get('gpu') is not None:
                result.append(dict(machine=j['machine'], gpu=j['gpu'], start=now, end=finishes[n], kind='job',
                                   name=n, team=j.get('team', 'jobs'), memory_gib=j['gpu_gib'],
                                   total_gib=p['machines'][j['machine']]['gpus'][j['gpu']], estimated=True, **details(j)))
    cursor = now
    pending = [j for j in virtual.values() if j['state'] in ('pending', 'backlog')]
    for _ in range(len(pending) + len(finishes) + 1):
        changed = False
        for n, end in list(finishes.items()):
            if end <= cursor:
                virtual[n]['state'] = 'done'; del finishes[n]
        for j in list(pending):
            if any(virtual[d]['state'] != 'done' for d in j['after']):
                continue
            if not j['est_h']:
                unscheduled.append(dict(name=j['name'], reason='no duration estimate')); pending.remove(j); continue
            names = candidates(p, j)
            if not j['anywhere']:
                pinned = {virtual[d]['machine'] for d in j['after'] if virtual[d].get('machine')}
                if pinned:
                    names = [n for n in names if pinned == {n}]
            for name in sorted(names, key=lambda n: p['machines'][n]['priority']):
                snap = copy.deepcopy(latest.get(name, {}))
                if not snap.get('ok'):
                    continue
                snap['ts'] = cursor
                # Reserve actual observed use: no invented future release of external users.
                try:
                    validate_job(p, j, virtual, cursor)
                    chosen = placement(p, j, name, snap, virtual, cursor)
                except Rejected:
                    continue
                j.update(chosen, state='placed', started=cursor)
                end = cursor + j['est_h']*3600; finishes[j['name']] = end
                if j['gpu'] is not None:
                    result.append(dict(machine=name, gpu=j['gpu'], start=cursor, end=end, kind='plan', name=j['name'],
                                       team=j.get('team', 'jobs'), memory_gib=j['gpu_gib'], total_gib=p['machines'][name]['gpus'][j['gpu']], estimated=True, **details(j)))
                pending.remove(j); changed = True; break
        if not pending or not finishes:
            break
        cursor = min(finishes.values())
    unscheduled.extend(dict(name=j['name'], reason=j.get('reason', 'resources or dependencies')) for j in pending)
    return result, unscheduled
