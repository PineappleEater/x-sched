"""What /proc says about processes: which job they belong to, how much memory and CPU they use, and how to stop them."""
from __future__ import annotations

import os
import signal
import subprocess
import time
from typing import NamedTuple

MEM_FILE_FRAC = float(os.environ.get('XK_MEM_FILE_FRAC', '0.3'))


def _read_proc(path: str, default: str = '') -> str:
    """Best-effort text read for /proc or /sys pseudo-files."""
    try:
        with open(path, encoding='utf-8', errors='replace') as fh:
            return fh.read()
    except OSError:
        return default


class ProcessStat(NamedTuple):
    """What x-sched needs from the `stat` of a process or thread."""
    name: str
    state: str              # D: hangs in the kernel. Z: has ended
    ppid: int
    pgrp: int
    sid: int
    cpu_ticks: int
    children_ticks: int     # CPU time of its children that have ended
    start_ticks: int        # when it started. Another process can get the same PID later, but not with the same start


def _stat_in(folder):
    """The stat of the process or thread that has this directory in /proc. None if it is gone."""
    text = _read_proc(os.path.join(folder, 'stat'))
    try:
        name, rest = text[text.index('(') + 1:].rsplit(')', 1)
        f = rest.split()
        return ProcessStat(name, f[0], int(f[1]), int(f[2]), int(f[3]), int(f[11]) + int(f[12]), int(f[13]) + int(f[14]), int(f[19]))
    except (ValueError, IndexError):
        return None


def process_stat(pid, proc='/proc'):
    return _stat_in(os.path.join(proc, str(pid)))


def _proc_uid(pid, proc='/proc'):
    try:
        return os.stat(os.path.join(proc, str(pid))).st_uid
    except OSError:
        return None


def stat_if_same(pid, start_ticks, proc='/proc'):
    """The stat of a PID if it still is the process of this user that started at `start_ticks`, otherwise None."""
    stat = process_stat(pid, proc)
    return stat if stat and stat.start_ticks == start_ticks and _proc_uid(pid, proc) == os.getuid() else None


def environ_value(environ, name):
    """The value of a variable in the contents of /proc/<pid>/environ, or None."""
    start = name.encode() + b'='
    return next((entry[len(start):].decode(errors='replace') for entry in environ.split(b'\0') if entry.startswith(start)), None)


def attempt_of(pid, owner, proc='/proc'):
    """XK_ATTEMPT of a process of this user, or None. Whatever a job starts has it, also outside of the job's process group and session.
    `owner`: the directory for the checkpoints of this agent, by which it knows its jobs from those of another agent on the same node."""
    if _proc_uid(pid, proc) != os.getuid():
        return None
    try:
        with open(os.path.join(proc, str(pid), 'environ'), 'rb') as fh:
            environ = fh.read()
    except OSError:
        return None
    return environ_value(environ, 'XK_ATTEMPT') if (environ_value(environ, 'XK_CHECKPOINT_FILE') or '').startswith(owner) else None


def leader_of(pid, leaders, stat_of):
    """Which of `leaders` a process belongs to: it is that process, is in its group or session, or an ancestor of it is. None if there is none."""
    if pid in leaders:
        return pid
    passed, stat = set(), stat_of(pid)
    while stat and pid not in passed:
        for each in (pid, stat.pgrp, stat.sid):
            if each in leaders:
                return each
        passed.add(pid)
        parent = stat_of(stat.ppid)
        if parent and parent.start_ticks > stat.start_ticks:
            break                   # it is not the parent, but has got its PID
        pid, stat = stat.ppid, parent
    return None


def job_group(pid, leaders, proc='/proc'):
    """Which of `leaders`, the first processes of jobs, a process belongs to. None if it belongs to none, or is gone."""
    if os.path.isdir(proc):
        return leader_of(pid, leaders, lambda each: process_stat(each, proc))
    try:                            # a Mac
        return next((each for each in (pid, os.getpgid(pid), os.getsid(pid)) if each in leaders), None)
    except OSError:
        return None


def job_processes(leader, start_ticks=None, known=None, others=(), proc='/proc'):
    """{PID: stat} of the processes of a job: the first one, and all that it and these have started, also in other groups and sessions and if their
    parent has ended. Only processes of this user, and none of the agent's own.
    `start_ticks`: of the first one. `known`: {PID: start_ticks} of some that were seen earlier. `others`: the first processes of other jobs."""
    try:
        pids = [int(name) for name in os.listdir(proc) if name.isdigit()]
    except OSError:
        return {}
    uid, agent, skip = os.getuid(), os.getpgrp(), {1, os.getpid(), *others}
    mine = {pid: stat for pid in pids if pid not in skip and _proc_uid(pid, proc) == uid and (stat := process_stat(pid, proc)) and stat.pgrp != agent}
    seen = {int(pid): ticks for pid, ticks in {**(known or {}), leader: start_ticks}.items()}
    found = {pid: mine[pid] for pid, ticks in seen.items() if pid in mine and ticks in (None, mine[pid].start_ticks)}
    groups = set(found)             # the process groups and sessions of the job have the PIDs of those that have started them
    if leader not in mine and leader not in (agent, *skip) and start_ticks is not None:
        groups.add(leader)          # it has ended, maybe before others in its group
    grows = True
    while grows:
        grows = False
        for pid, stat in mine.items():
            parent = found.get(stat.ppid)
            if pid not in found and stat.start_ticks >= (start_ticks or 0) and (
                    stat.pgrp in groups or stat.sid in groups or parent and parent.start_ticks <= stat.start_ticks):
                found[pid] = stat
                groups.add(pid)
                grows = True
    return found


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def attempt_procs(owner, proc='/proc'):
    """{PID: (attempt, age in seconds, start_ticks)} of all processes that `attempt_of` knows. Empty on a Mac, which has no /proc."""
    try:
        names = os.listdir(proc)
        uptime_s = float(_read_proc(os.path.join(proc, 'uptime')).split()[0])
        ticks_per_s = os.sysconf('SC_CLK_TCK')
    except (OSError, ValueError, IndexError):
        return {}
    out = {}
    for pid in (int(name) for name in names if name.isdigit()):
        if pid != os.getpid() and (attempt := attempt_of(pid, owner, proc)) and (stat := process_stat(pid, proc)):
            out[pid] = attempt, uptime_s - stat.start_ticks / ticks_per_s, stat.start_ticks
    return out


def kill_strays(processes, grace, proc='/proc'):
    """Ask processes, given as {PID: start_ticks}, to end, and after `grace` seconds kill those that are still there."""
    def there(pid):
        stat = stat_if_same(pid, processes[pid], proc)
        return stat is not None and stat.state != 'Z'

    def send(sig):
        for pid in filter(there, processes):
            try:
                os.kill(pid, sig)
            except OSError:
                pass

    send(signal.SIGTERM)
    end = time.time() + grace
    while time.time() < end and any(map(there, processes)):
        time.sleep(0.5)
    send(signal.SIGKILL)


class JobUse:
    """What the processes of a job use together."""

    def __init__(self, gib=0.0, ticks=None):
        self.gib, self.ticks = gib, ticks       # memory, and CPU time since the job started (None on a Mac)
        self.hanging, self.wchan = [], ''       # PIDs of processes in state D, and the kernel function in which one of them waits


def _pss_charge_kb(path):
    """Host memory charge (KiB) for one process: Pss_Anon + Pss_Shmem + MEM_FILE_FRAC * Pss_File (default 0.3).
    Discounting reclaimable file-backed page cache avoids overcharging mmap-heavy workloads; real memory pressure is guarded by MemAvailable (mem_floor_gib).
    Falls back to full Pss when the kernel does not report Pss_Anon."""
    v = {}
    with open(path) as f:
        for l in f:
            k = l.split(':', 1)[0]
            if k in ('Pss', 'Pss_Anon', 'Pss_File', 'Pss_Shmem'):
                v[k] = int(l.split()[1])
    if 'Pss_Anon' not in v:
        return v.get('Pss', 0)
    return v['Pss_Anon'] + v.get('Pss_Shmem', 0) + MEM_FILE_FRAC * v.get('Pss_File', 0)


def measure_jobs(leaders, proc='/proc'):
    """{first process of a job: JobUse}. Reads /proc/<pid>/smaps_rollup, or asks `ps` on a Mac."""
    if not leaders:
        return {}
    if not os.path.isdir(os.path.join(proc, 'self')):
        return _measure_with_ps(leaders)
    use = {pid: JobUse(ticks=0) for pid in leaders}
    stats = {int(name): stat for name in os.listdir(proc) if name.isdigit() and (stat := process_stat(name, proc))}
    for pid, stat in stats.items():
        job = use.get(leader_of(pid, use, stats.get))
        if job is None:
            continue
        job.ticks += stat.cpu_ticks + stat.children_ticks
        folder = os.path.join(proc, str(pid))
        if stat.state == 'D':       # whoever asks for its memory could hang too, as with files on NFS
            job.hanging.append(pid)
            wchan = _read_proc(os.path.join(folder, 'wchan')).strip()[:80]
            if not job.wchan and wchan != '0':
                job.wchan = wchan
            continue
        try:
            job.gib += _pss_charge_kb(os.path.join(folder, 'smaps_rollup')) / 2**20
        except OSError:
            pass
    return use


def _measure_with_ps(leaders):
    use = {pid: JobUse() for pid in leaders}
    for line in subprocess.run(['ps', '-axo', 'pgid=,sess=,rss='], capture_output=True, text=True).stdout.splitlines():
        try:
            group, *session, rss = line.split()
            job = use.get(int(group)) or (use.get(int(session[0])) if session and session[0].isdigit() else None)     # a Mac prints a pointer for the session
            if job:
                job.gib += int(rss) / 2**20
        except ValueError:
            pass
    return use
