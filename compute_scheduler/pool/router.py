"""One controller, independent supervisors, hot policy reload, no implicit retries."""
import json
from pathlib import Path
import subprocess
import sys
import time
from compute_scheduler.adapters import collect_all
from compute_scheduler.adapters.shared_keeper import decide
from compute_scheduler.policy.core import Rejected, effective
from compute_scheduler.storage import atomic, locked, read
from .admission import candidates, cpu_budget, family, placement, validate_job
from .queue import ACTIVE, process_identity, signal_owned


def tick(queue, snapshots=None, launch=True):
    p = queue.policy.load()
    snapshots = collect_all(p) if snapshots is None else snapshots
    now = time.time()
    with locked(queue.lock):
        jobs = queue.load()
        for j in jobs.values():
            if j['state'] in ACTIVE:
                j['metrics'] = read(queue.root / 'metrics' / (j['name'] + '.json'), j.get('metrics', {}))
                j['progress'] = read(queue.root / 'progress' / (j['name'] + '.json'), j.get('progress', {}))
        keeper_path = queue.root / 'keepers.json'
        keepers = read(keeper_path, {})
        for name, m in p['machines'].items():
            snap = snapshots.get(name, {})
            if not snap.get('ok'):
                continue
            prior = keepers.get(name, {})
            reserved_cpu = sum(j['allocated_cpu'] for j in jobs.values() if j['state'] in ACTIVE and j.get('machine') == name)
            measured_cpu = snap.get('cpu_owned_cores')
            low = (type(measured_cpu) in (int, float) and measured_cpu >= 0 and reserved_cpu > 0
                   and measured_cpu < p['gates']['cpu_underuse_frac'] * reserved_cpu)
            since = prior.get('cpu_underuse_since', snap['ts']) if low else None
            if low and since is None:
                since = snap['ts']
            if low and snap['ts'] - prior.get('sample_ts', snap['ts']) > p['gates']['telemetry_max_age_s']:
                since = snap['ts']
            if m['shared']:
                for g, row in snap.get('gpus', {}).items():
                    # Unknown attribution cannot justify an external-owner yield.
                    row['owned_jobs'] = sum(j['state'] in ACTIVE and j.get('machine') == name and j.get('gpu') == g for j in jobs.values())
                demand = [j for j in jobs.values() if j['state'] in ('pending', 'backlog') and name in candidates(p, j)]
                keepers[name] = decide(m, effective(p, name), snap.get('gpus', {}), keepers.get(name, {}), bool(demand),
                                       any(j['resumable'] for j in demand), snap['ts'], p['gates'])
                snap.update(keepers[name])
                for g in snap['yield_gpus']:
                    active = [j for j in jobs.values() if j['state'] in ACTIVE and j.get('machine') == name
                              and j.get('gpu') == g and j['resumable']]
                    if any(j.get('yield_requested') for j in active) or snap['ts'] <= keepers[name]['last_yield'].get(g, 0):
                        continue
                    if active and launch:
                        j = max(active, key=lambda item: item.get('started', 0))
                        j['yield_requested'] = True
                        # Persist the incomplete marker before signalling a checkpoint exit.
                        atomic(queue.path, jobs)
                        signal_owned(j)
                        keepers[name]['last_yield'][g] = snap['ts']
            keepers.setdefault(name, {})
            keepers[name].update(cpu_underuse_since=since, sample_ts=snap['ts'])
            snap['cpu_underuse_since'] = since
            active = [j for j in jobs.values() if j['state'] in ACTIVE and j.get('machine') == name]
            snap['cpu_budget'] = cpu_budget(m, effective(p, name), snap, active, p, now)
        for j in jobs.values():
            if j['state'] in ACTIVE and j.get('pid') and not process_identity(j['pid']):
                j.update(state='cancelled' if j.get('cancel_requested') else 'failed', ended=now, error='supervisor exited without a completion record')
        for name, j in sorted(jobs.items(), key=lambda item: (item[1]['state'] == 'backlog', item[1]['priority'], item[1]['submitted'])):
            if j['state'] not in ('pending', 'backlog', 'held'):
                continue
            deps = [jobs[d] for d in j['after']]
            if any(d['state'] in ('failed', 'cancelled', 'held') for d in deps):
                j.update(state='held', reason='dependency failed or cancelled; explicit retry required')
                continue
            if any(d['state'] != 'done' for d in deps):
                j['reason'] = 'waiting for dependencies'
                continue
            # Held state is sticky until an explicit retry --cascade.
            if j['state'] == 'held':
                continue
            try:
                validate_job(p, j, jobs, now)
            except Rejected as exc:
                j['reason'] = str(exc)
                continue
            # Reuse completed same-signature peak evidence without rewriting original requests.
            if j['gpu_gib'] and j.get('entrypoint'):
                prior = sorted((r for r in jobs.values() if r['state'] == 'done'
                                and family(r['name']) == family(j['name']) and r.get('entrypoint') == j['entrypoint']
                                and r.get('model') == j.get('model') and r.get('metrics', {}).get('peak_gib', 0) > 0),
                               key=lambda r: r.get('ended', 0), reverse=True)[:5]
                if prior:
                    j['peak_bound_gib'] = max(r['metrics']['peak_gib'] for r in prior)
                    j['peak_evidence'] = [r['name'] for r in prior]
            names = candidates(p, j)
            if not j['anywhere']:
                pinned = {d['machine'] for d in deps if d.get('machine')}
                if len(pinned) > 1:
                    j['reason'] = 'dependencies span machines; use --anywhere only if outputs are accessible'
                    continue
                if pinned:
                    names = [n for n in names if n in pinned]
            reasons, chosen = [], None
            for machine in sorted(names, key=lambda n: p['machines'][n]['priority']):
                try:
                    chosen = placement(p, j, machine, snapshots.get(machine, {}), jobs, now)
                    break
                except Rejected as exc:
                    reasons.append(f'{machine}: {exc}')
            if chosen is None:
                j['reason'] = ' | '.join(reasons) or 'dependency machine not permitted; fix: verify data placement'
                continue
            if not launch:
                j['plan'] = chosen
                continue
            j.update(chosen, state='placed', started=now, attempts=j['attempts'] + 1)
            j.pop('reason', None)
            atomic(queue.path, jobs)
            logs = queue.root / 'logs'; logs.mkdir(exist_ok=True)
            with (logs / (name + '.log')).open('a') as log:
                proc = subprocess.Popen([sys.executable, '-m', 'compute_scheduler.pool.worker', '--state', str(queue.root),
                                         '--policy', str(queue.policy.path.resolve()), '--job', name],
                                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True, stdin=subprocess.DEVNULL)
            j.update(pid=proc.pid, pid_start=process_identity(proc.pid))
            # Keep a Popen handle long enough to reap on a later tick (router lifetime).
            CHILDREN.append(proc)
            atomic(queue.path, jobs)
        CHILDREN[:] = [proc for proc in CHILDREN if proc.poll() is None]
        atomic(queue.path, jobs)
        atomic(keeper_path, keepers)
        atomic(queue.root / 'telemetry.json', snapshots)
        return jobs


CHILDREN = []


def run(queue, once=False, interval=5):
    with locked(queue.root / 'router.lock'):
        while True:
            try:
                tick(queue)
                atomic(queue.root / 'router-health.json', dict(ok=True, ts=time.time()))
            except (Rejected, OSError, ValueError) as exc:
                # A malformed or temporarily unavailable deployment policy grants
                # no placements. Keep the daemon alive so a repaired policy loads.
                atomic(queue.root / 'router-health.json', dict(ok=False, ts=time.time(), error=str(exc)))
                if once:
                    raise
            if once:
                return
            time.sleep(interval)
