#!/usr/bin/env python3
"""Looks after jobs that waste a GPU. `x-sched up` lets it run once a minute, and `x-sched guard` lets it run now.

waste_rules.py says what counts as a waste. For what it finds in the Hub's snapshot, the guard
1. marks the families whose jobs leave their GPU idle. With the strict profile, these need a new performance receipt (receipt_rules.py).
2. alerts the line of a job, at most once an hour about the same thing. If a person started it, the alert has the stacks of the job (py-spy).
3. puts the waiting jobs of a family on hold if at least two of its jobs waste their GPU.
4. takes back the mark and the hold as soon as a job of the family uses its GPU well.
It never stops a running job, and it leaves jobs alone that wait for storage.

Usage: x-sched guard [tick|list|clear <family>] [--dry-run]
"""
import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext, suppress

from ..client import hub_api
from ..cluster import cluster_json
from ..kernel import hooks, remote_exec, runstats
from .directives import fam_root
from .waste_rules import GOOD_BUSY, IO_STALL_D_STREAK_S, IO_STALL_PROGRESS_MIN, OVER_FRAC, Usage, short_idle_batches, startup_s

ALERT_COOLDOWN_MIN = 60
HOLD_MIN_JOBS = 2
IO_STALL_ROUNDS = 2                      # so many times in a row, or it is not worth an alert
PYSPY_CANDIDATES = ('py-spy', '$HOME/.local/bin/py-spy', '$HOME/miniconda3/bin/py-spy')


# ---------------------------------------------------------------- What it remembers
def state_path(ws=None, name='idle_families'):
    return os.path.join(ws or cluster_json.state_dir(), 'guard', name + '.json')


def take_over_old_files(ws):
    """Up to 3.4 they were in _xpool/perf. Without them, the guard would not end the holds that it has begun."""
    folder = os.path.dirname(state_path(ws))
    with suppress(OSError):
        if not os.path.exists(folder):
            os.rename(os.path.join(ws or cluster_json.state_dir(), '_xpool', 'perf'), folder)
            os.rmdir(os.path.join(ws or cluster_json.state_dir(), '_xpool'))


def load(ws=None):
    """The marked families: {root: {'line', 'card', 'family', 'first_ts', 'last_seen_ts', 'last_alert_ts', 'evidence'}}."""
    return _read(state_path(ws))


def save(marks, ws=None):
    _write(state_path(ws), marks)


@contextmanager
def _writer(ws):
    """Lets only one guard at a time change the files and the holds: True, or False if another one is at work."""
    take_over_old_files(ws)
    path = state_path(ws, 'guard')[:-len('json')] + 'lock'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def _read(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _write(path, doc):
    if _read(path) == doc:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'w') as f:
        json.dump(doc, f, ensure_ascii=False)
    os.replace(path + '.tmp', path)


# ---------------------------------------------------------------- What it asks for and tells
def pyspy_dump(slot, task, timeout=40):
    """What the busiest process of a job is doing: up to 20 lines of py-spy, or '' if that is not possible."""
    host = (slot or '').split('/')[0]
    ssh = cluster_json.ssh_aliases().get(host, host)
    remote = (f'P=""; best=-1; for p in $(ls /proc | grep -E "^[0-9]+$"); do '
              f'grep -Fqxz -- {shlex.quote(f"XK_TASK={task}")} /proc/$p/environ 2>/dev/null || continue; '
              f'c=$(ps -o pcpu= -p $p 2>/dev/null | tr -d " " | cut -d. -f1); [ -n "$c" ] && [ "$c" -gt "$best" ] && best=$c && P=$p; done; '
              f'[ -z "$P" ] && exit 0; for s in {" ".join(PYSPY_CANDIDATES)}; do s=$(eval echo $s); x=$(command -v $s 2>/dev/null || ([ -x "$s" ] && echo $s)); '
              f'[ -n "$x" ] && {{ timeout 20 $x dump --pid $P 2>&1 | head -25; exit 0; }}; done')
    command = ['bash', '-c', remote] if ssh is None else remote_exec.ssh_argv(ssh, remote, max(1, timeout - 8), options=('-n',))
    try:
        said = subprocess.run(command, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ''
    return '\n'.join([line for line in said.strip().splitlines() if line.strip() and not line.startswith(('Process ', 'Python v'))][:20])


def _log_op(text):
    hooks.audit_log('gpu_idle_guard', text)


def _post(line, text, kind='job', **meta):
    return hooks.notify(kind, text, line=line, **meta)


def _hub_family(family, action, reason=None, kind=None):
    """Hold or resume a family, but leave the holds of the user and of the Hub alone. None: the hold is not the guard's any more."""
    try:
        current = hub_api.post('/v1/family', {'action': 'list'}, actor='gpu_idle_guard')['holds'].get(family)
        if action == 'hold' and current is not None:
            return False
        if action == 'resume' and (not current or current.get('kind') != 'perf' or not str(current.get('reason')).startswith('gpu_idle_guard:')):
            return None
        more = {key: value for key, value in (('reason', reason), ('kind', kind)) if value}
        answer = hub_api.post('/v1/family', dict(family=family, action=action, expected={'hold': current}, **more), actor='gpu_idle_guard')
        return bool(answer.get('held' if action == 'hold' else 'resumed'))
    except Exception:                            # noqa: BLE001
        return False


# ---------------------------------------------------------------- One round
def tick(snap=None, ws=None, now=None, post=None, dump=pyspy_dump, dry=False, hold_fn=None, startup_stats=None):
    """Look at all jobs once. Returns what it did, or would do if `dry`, as lists of families."""
    out = dict(marked=[], cleared=[], alerted=[], over=[], cpu_bound=[], cuda_bloat=[], short_idle=[], held=[], resumed=[], io_stall=[])
    with (nullcontext(True) if dry else _writer(ws)) as acquired:
        if not acquired:
            return dict(out, skipped='guard busy')
        now = now or time.time()
        if snap is None:
            snap = hub_api.get('/v1/snapshot')
        if startup_stats is None:
            try:
                startup_stats = runstats.load_stats(remote='local')
            except (ImportError, OSError, ValueError):
                startup_stats = {}
        guard = _Round(out, snap, ws, now, post or _post, dump, dry, hold_fn or _hub_family, startup_stats)
        guard.look_at_running_jobs()
        guard.mark_idle_families()
        guard.mark_idle_batches()
        guard.hold_waiting_jobs()
        guard.clear_healthy_families()
        if not dry:
            guard.save()
        return out


class _Round:
    """One look at all jobs: what the snapshot says, what earlier rounds have left in the files, and what this one finds."""

    def __init__(self, out, snap, ws, now, post, dump, dry, hold_fn, startup_stats):
        self.out, self.ws, self.now = out, ws, now
        self.post, self.dump, self.dry, self.hold_fn, self.startup_stats = post, dump, dry, hold_fn, startup_stats
        self.tasks, self.attempts, self.hosts = snap.get('tasks') or {}, snap.get('attempts') or {}, snap.get('hosts')
        recall = lambda name: _read(state_path(ws, name))
        self.marks = recall('idle_families')
        self.stalled_before, self.stalled = recall('io_prev_samples'), {}            # {job: for how many rounds in a row}
        self.over_seen, self.bound_seen = recall('cpu_over_alerts'), recall('cpu_bound_alerts')          # {what it was about: time of the last alert}
        self.bloat_seen, self.stall_seen = recall('cuda_bloat_alerts'), recall('io_stall_alerts')
        self.holds = recall('perf_auto_holds')   # {root: {'families', 'lines', 'reasons', 'since'}}
        self.healthy = {}                        # {root: {(family, line): (job, how busy, window)}}
        self.idle = []                           # [(root, usage, line)]
        self.wasteful = {}                       # {(root, family, line): {'tasks', 'reasons'}}

    def save(self):
        save(self.marks, self.ws)
        for name, seen in (('cpu_over_alerts', self.over_seen), ('cpu_bound_alerts', self.bound_seen), ('cuda_bloat_alerts', self.bloat_seen), ('io_stall_alerts', self.stall_seen)):
            _write(state_path(self.ws, name), {key: at for key, at in seen.items() if self.now - float(at) <= 7 * 86400})
        _write(state_path(self.ws, 'io_prev_samples'), self.stalled)
        _write(state_path(self.ws, 'perf_auto_holds'), self.holds)

    def _alert(self, seen, key, line, dedup, text):
        """Tell a line of work, at most once an hour about the same thing: `seen[key]` is when it was told last. Returns whether it was time to do so."""
        if self.now - float(seen.get(key) or 0) < ALERT_COOLDOWN_MIN * 60:
            return False
        seen[key] = round(self.now)
        if not self.dry:
            self.post(line, text(), dedup=dedup, cooldown_min=ALERT_COOLDOWN_MIN, kind='job')
        return True

    def _stacks(self, attempt):
        stack = self.dump(attempt.get('slot'), attempt.get('task'))
        return f'\npy-spy (highest-CPU process):\n{stack}' if stack else ''

    def _note_waste(self, root, task, reason, line):
        family = self.tasks[task].get('family') or root
        found = self.wasteful.setdefault((root, family, line or ''), dict(tasks=set(), reasons=set()))
        found['tasks'].add(task)
        found['reasons'].add(reason)

    # ---- running jobs
    def look_at_running_jobs(self):
        """Alert about what a single job shows, and sort those with a GPU into healthy and idle ones."""
        broken = {a.get('task') for a in self.attempts.values()
                  if a.get('state') == 'failed' and str(a.get('reason') or '').startswith(('IMPORT_ERR', 'CODE_MISSING_FILE'))}
        for a in self.attempts.values():
            host, name = a.get('host') or str(a.get('slot') or '').split('/')[0], a.get('task')
            about_host = (self.hosts or {}).get(host) or {}
            if a.get('state') != 'running' or not isinstance(a.get('receipt'), dict) or a.get('draining') or a.get('stopping'):
                continue
            if self.hosts is not None and host not in self.hosts or about_host.get('stale'):
                continue
            task = self.tasks.get(name) or {}
            line = task.get('line') or a.get('line')
            stats = (self.startup_stats.get('families') or {}).get(runstats.fam_key_of(dict(task, id=task.get('id') or name))) or {}
            use = Usage(a, task, self.now, startup_s(stats))
            self._check_cores(use, line)
            if task.get('gpu_gib') and name not in broken:
                stall = use.waits_for_storage(host, about_host)
                self._check_cpu_bound(use, line, stall)
                self._check_processes(use, line, stall)
                if stall:
                    self._check_storage(use, line, stall)
                elif verdict := use.verdict():
                    self._sort(use, line, verdict)

    def _who(self, use):
        return f'{use.attempt.get("task")} ({use.attempt.get("slot")}, running {round(use.age / 60)}m)'

    def _check_cores(self, use, line):
        root = fam_root(use.attempt.get('task'))
        if line and use.too_many_cores() and self._alert(self.over_seen, root, line, f'cpu-over:{root}', lambda: (
                f'[CPU_OVER_CORES] {self._who(use)}: '
                f'avg {use.cores:.1f} cores vs granted {use.granted:g} (>{OVER_FRAC:g}x). Excess threads starve co-located jobs; '
                f'common causes are setting OMP/MKL env vars after importing torch/numpy, ProcessPool workers spawning full thread pools, or libgomp spin-wait. '
                f'Fix: set OMP_NUM_THREADS/MKL_NUM_THREADS before imports, call torch.set_num_threads(1) in workers, '
                f'optionally set OMP_WAIT_POLICY=PASSIVE, or request accurate --cpu.' + self._stacks(use.attempt))):
            self.out['over'].append(root)

    def _check_cpu_bound(self, use, line, stall):
        found, root = use.waits_for_cpu(), fam_root(use.attempt.get('task'))
        if not found or not line:
            return
        if use.load and not stall:
            self._note_waste(root, use.attempt.get('task'), f'cpu_bound({found["util"]:.0%})', line)
        busy = (f'card busy avg {found["util"]:.1%} ({found["card_jobs"]} jobs on card, per-job upper bound <={found["util"]:.1%})'
                if found['stacked'] else f'GPU busy {found["util"]:.1%}')
        if self._alert(self.bound_seen, root, line, f'cpu-bound:{root}', lambda: (
                f'[GPU_WAITING_ON_CPU] {self._who(use)}: '
                f'{busy}, while CPU averages {use.cores:.1f}/{use.granted:g} cores (window {found["window_s"]}s). '
                f'High-CPU / low-GPU jobs waste GPU capacity and starve sibling cards. '
                f'Fix: (1) move heavy decoding/preprocessing (e.g. PNG/video) to a CPU-only pre-decode stage or GPU hardware decode; '
                f'(2) for LLM+sandbox workloads, increase inference concurrency or decouple sandbox execution onto CPU slots / shared vLLM.'
                + self._stacks(use.attempt))):
            self.out['cpu_bound'].append(root)

    def _check_processes(self, use, line, stall):
        found, task, slot = use.many_cuda_processes(), use.attempt.get('task'), use.attempt.get('slot')
        if not found or not line:
            return
        root = fam_root(task)
        if not stall and use.processes_slow_it_down(found):
            self._note_waste(root, task, f'cuda_bloat({found["procs"]})', line)
        key = root if found['scope'] == 'job' else f'{slot}:{root}'
        what = (f'job spawned {found["procs"]} CUDA processes (expected <={found["limit"]} for single-GPU job)' if found['scope'] == 'job' else
                f'card {slot} has {found["procs"]} CUDA processes across {found["card_jobs"]} managed jobs (expected <={found["limit"]})')
        if self._alert(self.bloat_seen, key, line, f'cuda-bloat:{key}', lambda: (
                f'[CUDA_CTX_BLOAT] {task} ({slot}): {what}. '
                f'Each extra process consumes 0.5-1 GiB VRAM and causes heavy context contention. '
                f'Common bug: DataLoader workers touching CUDA (initializing CUDA before fork or calling .cuda() in Dataset.__getitem__). '
                f'Fix: keep workers strictly CPU-only (use pin_memory=True and move tensors to GPU in the main process) and avoid CUDA init before fork.')):
            self.out['cuda_bloat'].append(root)

    def _check_storage(self, use, line, stall):
        task, root = str(use.attempt.get('task')), fam_root(use.attempt.get('task'))
        if use.has_news():
            return
        self.stalled[task] = int(self.stalled_before.get(task) or 0) + 1
        if self.stalled[task] < IO_STALL_ROUNDS:
            return
        self.out['io_stall'].append(root)
        why = []
        if stall['d_state_streak_s'] >= IO_STALL_D_STREAK_S:
            why.append(f'process stuck in kernel D-state for {round(stall["d_state_streak_s"] / 60, 1)}m' + (f' (wchan={stall["wchan"]})' if stall['wchan'] else ''))
        if stall['host_io_stalled']:
            why.append(f'host {stall["host"]} shared-storage probe unhealthy ({stall["io_path"] or "NAS"}: {stall["io_mb_s"]} MB/s{", " + stall["io_err"] if stall["io_err"] else ""})')
        why, key = '; '.join(why) or 'kernel IO wait', f'{stall["host"]}:{root}'
        if line and self._alert(self.stall_seen, key, line, f'io-stall:{key}', lambda: (
                f'[IO_STALL] {self._who(use)}: '
                f'{why}. GPU 0% is caused by storage/NAS IO blocking; NOT marked as code idle, '
                f'no perf_receipt gate added for {root}, and pending siblings NOT held. '
                f'No log/progress movement in the last {int(IO_STALL_PROGRESS_MIN)}m; inspect logs before deciding whether to migrate.')) and not self.dry:
            _log_op(f'IO stall excluded from idle mark for {root}: {task} @{use.attempt.get("slot")} ({why})')

    def _sort(self, use, line, verdict):
        root = fam_root(use.attempt.get('task'))
        if verdict == 'good':
            self.healthy.setdefault(root, {})[use.task.get('family') or root, line or ''] = use.attempt['task'], use.good_load(), use.load[1]
        else:
            self.idle.append((root, use, line))

    # ---- marks
    def _mark(self, root, evidence, line, card, family, why):
        """Mark a family, or add to what is known about it."""
        if not (mark := self.marks.get(root)):
            mark = self.marks[root] = dict(line=line, card=card, family=family, first_ts=round(self.now), last_alert_ts=0, evidence=[])
            self.out['marked'].append(root)
            if not self.dry:
                _log_op(why)
        mark['evidence'] = ([x for x in mark.get('evidence', []) if x.get('task') != evidence['task']] + [evidence])[-5:]
        mark['last_seen_ts'] = round(self.now)
        return mark

    def mark_idle_families(self):
        for root, use, line in self.idle:
            if root in self.healthy:             # a job of the family shows that it can do better
                continue
            a, task, r, (busy, window) = use.attempt, use.task, use.receipt, use.load
            self._note_waste(root, a.get('task'), f'idle({busy:.0%})', line)
            seen = dict(task=a.get('task'), slot=a.get('slot'), gpu_busy=busy, cores=use.cores, granted=r.get('cpu_granted'), window_s=window, ts=round(self.now))
            mark = self._mark(root, seen, task.get('line') or '', task.get('card') or '', a.get('family') or task.get('family') or '',
                              f'Marked GPU family idle {root}: {seen["task"]} @{seen["slot"]} gpu_busy={busy}, cpu={seen["cores"]}/{seen["granted"]}')
            if mark.get('line') and self._alert(mark, 'last_alert_ts', mark['line'], f'gpu-idle:{root}', lambda: (
                    f'[GPU_IDLE] {self._who(use)}: '
                    f'GPU busy {busy:.1%}, avg {seen["cores"]}/{seen["granted"]} cores (window {int(window)}s). '
                    f'The idle mark for {root} clears when a running job reaches {GOOD_BUSY:.0%} GPU busy. '
                    f'Common causes: single-threaded decode/preprocessing, unvectorized numpy loops, DataLoader num_workers=0, or serial inference requests.'
                    + self._stacks(a))):
                self.out['alerted'].append(root)

    def mark_idle_batches(self):
        for root, batch in short_idle_batches(self.attempts, self.tasks, self.now).items():
            if root in self.healthy:
                continue
            self.out['short_idle'].append(root)
            rows, last, n, average = batch['rows'], batch['rows'][-1], batch['n'], batch['avg_busy']
            for row in rows:
                self._note_waste(root, row['task'], f'short_idle(avg={average:.0%},n={n})', row['line'])
            seen = dict(task=last['task'], slot=last['slot'], gpu_busy=round(average, 4), cores=last['cores'], granted=last['granted'], window_s=last['window_s'], ts=round(self.now), batch_n=n)
            mark = self._mark(root, seen, last['line'], last['card'], last['family'],
                              f'Marked short-batch GPU family idle {root}: {n} jobs in 1h averaged {average:.1%} busy (e.g. {last["task"]})')
            if mark.get('line') and self._alert(mark, 'last_alert_ts', mark['line'], f'gpu-short-idle:{root}', lambda: (
                    f'[SHORT_BATCH_GPU_IDLE] family {root}: {n} completed GPU jobs in the last hour averaged {average:.1%} GPU busy '
                    f'(e.g. {", ".join(row["task"] for row in rows[-3:])}). Individual runs finished too quickly for live checks, but the batch underutilized GPUs. '
                    f'Marked family idle; pack multiple small runs per process (`# packed=8-16`) or preload/share data before resubmitting.')):
                self.out['alerted'].append(root)

    # ---- holds
    def hold_waiting_jobs(self):
        """Hold the waiting jobs of a family if several of its jobs waste their GPU, and nothing else waits under its name."""
        waiting = {}
        for name, task in self.tasks.items():
            if task.get('state') == 'pending':
                root = fam_root(name)
                waiting.setdefault(task.get('family') or root, set()).add((root, task.get('line') or '') if float(task.get('gpu_gib') or 0) > 0 else None)
        for (root, family, line), found in self.wasteful.items():
            if (root not in self.healthy and len(found['tasks']) >= HOLD_MIN_JOBS and waiting.get(family) == {(root, line)}
                    and family not in self.holds.get(root, {}).get('families', [])):
                self._hold(root, family, line, found)

    def _hold(self, root, family, line, found):
        causes = ', '.join(sorted(found['reasons']))
        reason = f'gpu_idle_guard: {causes} ({len(found["tasks"])} tasks in {root})'
        if not self.dry and not self.hold_fn(family, 'hold', reason=reason, kind='perf'):
            return
        self.out['held'].append(family)
        if self.dry:
            return
        held = self.holds.setdefault(root, dict(families=[], reasons=[]))
        held['families'].append(family)
        held.setdefault('lines', {})[family] = line
        held.update(reasons=sorted({*(held.get('reasons') or []), *found['reasons']}), since=round(self.now))
        _log_op(f'Auto-held pending siblings for {root} -> family hold {family} ({reason}; running jobs untouched)')
        if line:
            self.post(line, f'[AUTO_HOLD] family {root} has {len(found["tasks"])} distinct severely inefficient GPU jobs ({causes}). '
                            f'Held pending siblings in {family}. Running jobs are unchanged. '
                            f'Fix the pipeline then run `xctl family resume <family>`, or submit a fixed job achieving GPU busy >= {GOOD_BUSY:.0%} to auto-resume.',
                      dedup=f'perf-hold:{root}', cooldown_min=ALERT_COOLDOWN_MIN, kind='job')

    def clear_healthy_families(self):
        """A family with a job that uses its GPU well loses its mark and the holds of the guard."""
        for root, healthy in self.healthy.items():
            task, busy, window = next(iter(healthy.values()))
            if (mark := self.marks.pop(root, None)) is not None:
                self.out['cleared'].append(root)
                if not self.dry:
                    since = time.strftime('%m-%d %H:%M', time.localtime(mark.get('first_ts') or self.now))
                    _log_op(f'Cleared idle GPU mark for {root}: {task} measured gpu_busy={busy:.1%} (window {int(window)}s) >= {GOOD_BUSY:.0%}; marked since {since}')
            if root in self.holds:
                self._resume(root, healthy)

    def _resume(self, root, healthy):
        held, still = self.holds[root], []
        for family in held.get('families') or []:
            line = held.get('lines', {}).get(family)             # the guard of version 3.3 did not note it
            good = next((job for (name, its_line), job in healthy.items() if name == family and line in (None, its_line)), None)
            if line is not None and not good:
                still.append(family)
                continue
            task, busy, _ = good or next(iter(healthy.values()))
            resumed = self.dry or self.hold_fn(family, 'resume')
            if resumed:
                self.out['resumed'].append(family)
                if not self.dry:
                    _log_op(f'Auto-resumed {family} ({task} busy {busy:.1%})')
            elif resumed is False:               # None: somebody else has taken over the hold
                still.append(family)
        if still:
            held['families'] = still
        else:
            self.holds.pop(root)


def main(argv):
    args = [arg for arg in argv[1:] if arg != '--dry-run']
    dry = len(args) < len(argv) - 1
    if args[:1] == ['list']:
        print(json.dumps(load(), ensure_ascii=False, indent=1))
    elif args[:1] == ['clear'] and len(args) > 1:
        if dry:
            print('would clear' if args[1] in load() else 'not marked')
            return 0
        with _writer(None) as acquired:
            if not acquired:
                print('guard busy', file=sys.stderr)
                return 1
            marks = load()
            print('cleared' if marks.pop(args[1], None) else 'not marked')
            save(marks)
            _log_op(f'Manually cleared idle GPU mark for {args[1]}')
    else:
        print(json.dumps(tick(dry=dry), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
