"""Independent supervisors and remote node guard. Scripts are trusted user code."""
import argparse
import json
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import sys
import time
from compute_scheduler.adapters.local import collect
from compute_scheduler.adapters.ssh_nvidia import command
from compute_scheduler.policy.core import Rejected, require, validate
from compute_scheduler.storage import atomic, locked, read
from .admission import placement, validate_job
from .queue import Queue


def stop_group(proc, grace=5):
    if proc and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        except ProcessLookupError:
            pass


def environment(p, job):
    machine = p['machines'][job['machine']]
    env = dict(os.environ, XP_WORK=str(Path(machine['work']).resolve()), XP_PY=machine['python'],
               XP_CPU=str(job['allocated_cpu']), XP_GPU_FRACTION=str(job['gpu_fraction']),
               OMP_NUM_THREADS=str(job['allocated_cpu']), MKL_NUM_THREADS=str(job['allocated_cpu']),
               OPENBLAS_NUM_THREADS=str(job['allocated_cpu']), COMPUTE_SCHEDULER_JOB=job['name'],
               CUDA_VISIBLE_DEVICES=job['gpu'] if job['gpu'] is not None else '')
    for label in job['needs']:
        key = 'XP_DATA_' + re.sub(r'[^A-Z0-9_]', '_', label.upper())
        env[key] = str(Path(machine['data'][label]).resolve())
    return env


def guard(p, job, jobs, permissions=None):
    validate(p)
    validate_job(p, job, jobs)
    machine = p['machines'][job['machine']]
    snap = collect(machine)
    if permissions and 'cpu_underuse_since' in permissions:
        require(0 <= time.time() - permissions.get('ts', 0) <= p['gates']['telemetry_max_age_s'],
                'CPU evidence expired', 'refresh controller telemetry')
        snap['cpu_underuse_since'] = permissions['cpu_underuse_since']
    if machine['shared']:
        # The controller-issued lease is short lived and still checked against fresh memory.
        lease = permissions or {}
        require(0 <= time.time() - lease.get('ts', 0) <= p['gates']['telemetry_max_age_s'],
                'shared-card lease expired', 'refresh keeper telemetry')
        snap.update(base=lease.get('base', []), excess=lease.get('excess', []))
    selected = placement(p, job, job['machine'], snap, jobs)
    require(selected['gpu'] == job['gpu'] and selected['allocated_cpu'] >= job['allocated_cpu'],
            'node placement changed', 'refresh telemetry and retry')
    return selected


def remote_main():
    payload = json.loads(sys.stdin.readline())
    p, job, jobs = payload['policy'], payload['job'], payload['jobs']
    guard(p, job, jobs, payload.get('permissions'))
    m = p['machines'][job['machine']]
    work = Path(m['work']).resolve()
    progress = work / '.compute_scheduler-progress' / (job['name'] + '.json')
    progress.parent.mkdir(exist_ok=True)
    env = environment(p, job)
    env['JOB_PROGRESS'] = str(progress)
    metrics_path = progress.with_suffix('.metrics.json')
    env['JOB_METRICS'] = str(metrics_path)
    # Fresh attempt evidence must never inherit a prior attempt's metrics.
    atomic(progress, {})
    atomic(metrics_path, {})
    last_event = {}
    def emit():
        event = dict(progress=read(progress, {}), metrics=read(metrics_path, {}))
        if event != last_event:
            print('COMPUTE_SCHEDULER_EVENT:' + json.dumps(event), flush=True)
            last_event.clear(); last_event.update(event)
    proc = None
    cancelled = [False]
    def cancel(*_):
        cancelled[0] = True
    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    selector = selectors.DefaultSelector()
    selector.register(sys.stdin, selectors.EVENT_READ)
    try:
        proc = subprocess.Popen(['bash', '-c', job['script']], cwd=work, env=env,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        while proc.poll() is None:
            emit()
            ready = selector.select(timeout=.2)
            if cancelled[0] or ready:
                # EOF or an explicit cancel message means the controller is gone.
                message = sys.stdin.readline() if ready else ''
                yielding = bool(message and json.loads(message).get('action') == 'yield')
                stop_group(proc, p['gates']['yield_grace_s'] if yielding else 5)
                return 143
        emit()
        return proc.returncode
    finally:
        stop_group(proc)
        # Descendants can outlive a successful shell; the unique group belongs to this job.
        if proc:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        selector.close()


def supervise(queue, name):
    proc = None
    cancelled = [False]
    def cancel(*_):
        cancelled[0] = True
    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    rc, error = 1, ''
    try:
        with locked(queue.lock):
            jobs = queue.load()
            job = jobs[name]
            require(not job.get('cancel_requested'), 'cancelled before launch', 'submit a new job if needed')
            p = queue.policy.load()
            job['state'] = 'running'
            atomic(queue.path, jobs)
        machine = p['machines'][job['machine']]
        snap = read(queue.root / 'telemetry.json', {}).get(job['machine'], {})
        payload = dict(policy=p, job=job, jobs=jobs, permissions=snap)
        argv = command(machine, 'compute_scheduler.pool.remote_worker') if machine['adapter'] == 'ssh_nvidia' else [sys.executable, '-m', 'compute_scheduler.pool.remote_worker']
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True, text=True)
        os.set_blocking(proc.stdout.fileno(), False)
        proc.stdin.write(json.dumps(payload) + '\n'); proc.stdin.flush()
        buffer = b''
        def receive():
            nonlocal buffer
            try:
                data = os.read(proc.stdout.fileno(), 65536)
            except BlockingIOError:
                return
            buffer += data
            if len(buffer) > 2**20 and b'\n' not in buffer:
                print(buffer.decode(errors='replace'), flush=True); buffer = b''
            while b'\n' in buffer:
                line, buffer = buffer.split(b'\n', 1)
                if line.startswith(b'COMPUTE_SCHEDULER_EVENT:'):
                    try:
                        event = json.loads(line[len(b'COMPUTE_SCHEDULER_EVENT:'):])
                        for key in ('progress', 'metrics'):
                            atomic(queue.root / key / (name + '.json'), event.get(key, {}))
                    except ValueError:
                        print(line.decode(errors='replace'), flush=True)
                else:
                    print(line.decode(errors='replace'), flush=True)
        while proc.poll() is None:
            receive()
            if cancelled[0]:
                yielding = queue.load()[name].get('yield_requested', False)
                if yielding:
                    proc.stdin.write(json.dumps({'action': 'yield'}) + '\n'); proc.stdin.flush()
                else:
                    proc.stdin.close()  # remote guard sees EOF and cleans its owned process group
                deadline = time.monotonic() + (p['gates']['yield_grace_s'] + 3 if yielding else 8)
                while proc.poll() is None and time.monotonic() < deadline:
                    receive()  # Checkpoint logging must not block on a full SSH pipe.
                    time.sleep(.05)
                if proc.poll() is None:
                    stop_group(proc)
                break
            time.sleep(.1)
        receive()
        if buffer:
            print(buffer.decode(errors='replace'), flush=True)
        rc = proc.returncode
    except (OSError, ValueError, KeyError) as exc:
        error = str(exc)
    finally:
        stop_group(proc)
        if proc and proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        with locked(queue.lock):
            jobs = queue.load()
            job = jobs[name]
            progress = read(queue.root / 'progress' / (name + '.json'), {})
            metrics = read(queue.root / 'metrics' / (name + '.json'), {})
            # A cooperative checkpoint may exit zero after a yield signal. It
            # has not finished its work: never release dependent consumers.
            if job.get('yield_requested'):
                error = 'yielded before completion; resumable job returned to queue'
            job.update(state='cancelled' if job.get('cancel_requested') else
                       'failed' if job.get('yield_requested') else 'done' if rc == 0 else 'failed',
                       ended=time.time(), rc=rc, error=error, metrics=metrics, progress=progress)
            if job.get('yield_requested') and not job.get('cancel_requested'):
                job.setdefault('history', []).append(dict(state='yielded', attempts=job['attempts'],
                    ended=job['ended'], rc=rc, error=error, metrics=metrics, progress=progress))
                for key in ('pid', 'pid_start', 'machine', 'gpu', 'started', 'ended', 'rc', 'error', 'yield_requested'):
                    job.pop(key, None)
                job.update(state='pending', metrics={}, progress={}, reason='yielded; waiting for a permitted placement')
                atomic(queue.root / 'metrics' / (name + '.json'), {})
                atomic(queue.root / 'progress' / (name + '.json'), {})
            atomic(queue.path, jobs)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--state', required=True); ap.add_argument('--policy', required=True); ap.add_argument('--job', required=True)
    args = ap.parse_args()
    supervise(Queue(args.state, args.policy), args.job)
