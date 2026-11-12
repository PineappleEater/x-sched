"""Durable queue with script snapshots and explicit recovery."""
import copy
import os
from pathlib import Path
import signal
import time
from compute_scheduler.storage import atomic, locked, read
from compute_scheduler.policy.core import PolicyStore, effective, require
from .admission import validate_job

ACTIVE = ('placed', 'running')


def process_identity(pid):
    try:
        text = Path(f'/proc/{pid}/stat').read_text()
        fields = text[text.rfind(')') + 2:].split()
        return None if fields[0] == 'Z' else fields[19]
    except (OSError, IndexError):
        return None


def signal_owned(record, sig=signal.SIGTERM):
    pid = record.get('pid')
    if pid and record.get('pid_start') and process_identity(pid) == record['pid_start']:
        os.kill(pid, sig)
        return True
    return False


class Queue:
    def __init__(self, root, policy):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.policy = PolicyStore(policy)
        self.path = self.root / 'queue.json'
        self.lock = self.root / 'queue.lock'

    def load(self):
        return read(self.path, {})

    def submit(self, name, script, **kwargs):
        defaults = dict(gpu_gib=0, cpu=1, cpu_max=0, processes=1, memory_gib=0, needs=[],
                        machines=[], after=[], anywhere=False, resumable=False, priority=5, est_h=0,
                        probe='', is_probe=False, util_waiver='', entrypoint='', model='', backlog=False)
        defaults.update(kwargs)
        job = dict(defaults, name=name, script=script, state='backlog' if defaults['backlog'] else 'pending',
                   submitted=time.time(), attempts=0, metrics={})
        with locked(self.lock):
            jobs = self.load()
            require(name not in jobs, 'job already exists', 'use retry for a failed job or choose a new name')
            validate_job(self.policy.load(), job, jobs)
            jobs[name] = job
            atomic(self.path, jobs)
        return job

    def cancel(self, name):
        with locked(self.lock):
            jobs = self.load()
            require(name in jobs, 'unknown job', 'use pool status')
            job = jobs[name]
            if job['state'] in ('done', 'failed', 'cancelled'):
                return job
            job['cancel_requested'] = True
            if job['state'] in ACTIVE:
                signal_owned(job)
            else:
                job.update(state='cancelled', ended=time.time())
            atomic(self.path, jobs)
            return copy.deepcopy(job)

    def retry(self, name, cascade=False):
        with locked(self.lock):
            jobs = self.load()
            require(name in jobs and jobs[name]['state'] == 'failed', 'job is not failed', 'retry only failed jobs; cancellation is final')
            selected = {name}
            if cascade:
                changed = True
                while changed:
                    added = {n for n, j in jobs.items() if j['state'] in ('held', 'failed') and selected.intersection(j['after'])} - selected
                    changed = bool(added)
                    selected |= added
            for n in selected:
                job = jobs[n]
                job.setdefault('history', []).append({k: job[k] for k in ('state', 'attempts', 'ended', 'rc', 'error', 'metrics', 'progress') if k in job})
                for key in ('pid', 'pid_start', 'cancel_requested', 'machine', 'gpu', 'started', 'ended', 'rc', 'error', 'yield_requested'):
                    job.pop(key, None)
                job.update(state='pending', metrics={}, progress={})
                for category in ('metrics', 'progress'):
                    atomic(self.root / category / (n + '.json'), {})
            atomic(self.path, jobs)
            return sorted(selected)

    def set_cpu(self, name, cpu):
        with locked(self.lock):
            jobs = self.load()
            require(name in jobs, 'unknown job', 'use pool status')
            job = jobs[name]
            require(job['state'] not in ('done', 'failed', 'cancelled'), 'job is terminal', 'change a pending or active job')
            proposed = copy.deepcopy(job)
            proposed['cpu'] = cpu
            policy = self.policy.load()
            validate_job(policy, proposed, jobs)
            if job['state'] in ACTIVE:
                others = sum(j.get('allocated_cpu', j['cpu']) for n, j in jobs.items()
                             if n != name and j['state'] in ACTIVE and j.get('machine') == job['machine'])
                require(others + cpu <= effective(policy, job['machine'])['cpu_hard_max'],
                        'CPU update exceeds machine ceiling', 'reduce per-job allocation or wait')
            job['cpu'] = cpu
            if job['state'] in ACTIVE:
                # Accounting update only; the running process environment is immutable.
                job['allocated_cpu'] = cpu
            atomic(self.path, jobs)
            return job
