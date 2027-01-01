"""Old processes of this user that hang in the kernel, or that keep computing after their session has ended. They are reported, not stopped."""
from __future__ import annotations

import os
import time

from .files import _safe_log
from .processes import _proc_uid, _read_proc, _stat_in, environ_value, leader_of, process_stat


class _OwnProcesses:
    """What /proc says about the processes of one user, during one scan. A file is read when a question first needs it, and only once."""

    def __init__(self, proc, uid, me, jobs):
        self.proc, self.uid = proc, uid
        self.me, self.jobs = me, jobs           # PID of the agent, and {first process of a job: (job, project)}
        self.stats = {}                         # {PID: stat} of the user's processes
        self._other_stats = {}                  # the same for ancestors that are not among them, None if unreadable
        self._hanging = {}
        self._files = {}

    def find(self, names):
        """Fill `stats` with the processes of the user among `names`, the entries of /proc."""
        for pid in (int(name) for name in names if name.isdigit()):
            if _proc_uid(pid, self.proc) == self.uid and (stat := process_stat(pid, self.proc)):
                self.stats[pid] = stat

    def _has_hanging_thread(self, pid):
        if pid not in self._hanging:
            folder = os.path.join(self.proc, str(pid), 'task')
            try:
                threads = os.listdir(folder)
            except OSError:
                threads = ()
            stats = [self.stats[pid], *(_stat_in(os.path.join(folder, thread)) for thread in threads)]
            self._hanging[pid] = any(stat and stat.state == 'D' for stat in stats)
        return self._hanging[pid]

    def _read_unless_hanging(self, pid, name, size):
        """The start of /proc/<pid>/<name>. Empty if a thread of the process is in state D: Linux can let the reader wait for it."""
        if (pid, name) not in self._files:
            self._files[pid, name] = b''
            if not self._has_hanging_thread(pid):
                try:
                    with open(os.path.join(self.proc, str(pid), name), 'rb') as file:
                        self._files[pid, name] = file.read(size)
                except OSError:
                    pass
        return self._files[pid, name]

    def cmdline(self, pid):
        return self._read_unless_hanging(pid, 'cmdline', 512).replace(b'\x00', b' ').decode(errors='replace').strip()

    def variable(self, pid, name):
        """A variable in the environment of the process, or None."""
        return environ_value(self._read_unless_hanging(pid, 'environ', 16384), name)

    def wchan(self, pid):
        """The kernel function in which the process waits."""
        return _read_proc(os.path.join(self.proc, str(pid), 'wchan')).strip()[:64]

    def job_of(self, pid):
        """(job, project), or ('', '')."""
        return self.jobs.get(leader_of(pid, self.jobs, self.stats.get), ('', ''))

    def descends_from_agent_or_job(self, pid):
        return leader_of(pid, {self.me, *self.jobs}, self.stats.get) is not None

    def _ancestors(self, pid):
        """(PID, stat) of its parent, of the parent of that, and so on. They can belong to other users. The stat is None if it cannot be read."""
        passed, stat = {pid}, self.stats[pid]
        while stat and stat.ppid > 0 and stat.ppid not in passed:
            pid = stat.ppid
            passed.add(pid)
            if pid not in self.stats and pid not in self._other_stats:
                self._other_stats[pid] = process_stat(pid, self.proc)
            stat = self.stats.get(pid) or self._other_stats.get(pid)
            yield pid, stat

    def left_by_session(self, pid):
        """Whether init or systemd has adopted it or one of its ancestors, with no login, terminal, editor or the agent in between."""
        if self.stats[pid].ppid <= 1:
            return True
        for ancestor, stat in self._ancestors(pid):
            if ancestor == self.me or stat is None:
                return False
            name = stat.name.lower()
            if name.startswith(('sshd', 'tmux', 'screen', 'code', 'cursor')):
                return False
            if name in ('systemd', 'init', 'tini', 'dumb-init', 'docker-init') or stat.ppid <= 1:
                return True
        return False

    def runs_any_of(self, pid, words):
        """Whether it is the agent or started by it, or the command line of it or of an ancestor contains one of `words`."""
        for each in (pid, *(ancestor for ancestor, _ in self._ancestors(pid))):
            if each == self.me:
                return True
            if each not in self.stats:
                return False
            command = self.cmdline(each).lower()
            if any(word in command for word in words):
                return True
        return False


# Parts of the command lines of Python programs that are meant to run on without a session.
_DAEMONS = ('agent.py', 'mem_guard.py', 'gpu_idle_guard.py', 'hub.py', 'colab.py', '-m x_sched', 'bin/x-sched', 'jupyter', 'ipykernel', 'vscode', 'tensorboard')


class _StaleScan:
    """Judges the processes one by one, and compares them with what the scan before has seen."""

    # a process in state D that waits for one of these, or has one of these names, gets more time if it belongs to no job
    _TRANSIENT_D_WCHANS = frozenset(('folio_wait_bit_common', 'wait_on_page_bit_common', 'wait_on_page_bit', 'io_schedule', 'blk_mq_get_tag'))
    _NON_JOB_DAEMON_COMMS = frozenset(('node', 'sshd', 'tailscaled', 'dockerd', 'containerd', 'rclone', 'code', 'cursor', 'syncthing'))

    def __init__(self, agent, uptime_s, ticks_per_s):
        cfg = agent.cfg
        self.uptime_s, self.ticks_per_s = uptime_s, ticks_per_s
        self.min_age_s = float(cfg.get('d_zombie_min_age_s', 86400.0))
        self.min_cpu = float(cfg.get('orphan_py_min_cpu', 0.30))
        protected = cfg.get('protected_processes') or ()
        if isinstance(protected, str):
            protected = protected.split(',')
        self.protected = tuple(word for each in protected if (word := str(each).strip().lower()))
        self.live_attempts = {*agent.jobs, *agent.waiting}
        self.min_samples = max(1, int(cfg.get('d_zombie_min_samples', 3)))
        self.min_span_s = float(cfg.get('d_zombie_min_span_s', 60.0))
        self.daemon_min_span_s = float(cfg.get('d_zombie_daemon_min_span_s', 1800.0))
        self.cpu_before = agent._proc_cpu_hist          # {PID: (uptime, CPU seconds, start, busy scans in a row)}
        self.hanging_before = agent._d_state_hist       # {PID: (start, first seen in D, scans in a row)}
        self.cpu_seen, self.hanging_seen = {}, {}       # the same, for the next scan

    def reports(self, processes):
        """One row for each of `processes` that is stale, in the order of the PIDs. The agent itself is left out."""
        rows = (self._report(processes, pid) for pid in sorted(processes.stats) if pid != processes.me)
        return [row for row in rows if row]

    def _report(self, processes, pid):
        """The row for one process, or None. It also notes what the next scan compares with, whatever the answer is."""
        stat = processes.stats[pid]
        age_s = self.uptime_s - stat.start_ticks / self.ticks_per_s
        busy, cores = False, 0.0
        if stat.name == 'python' or stat.name.startswith(('python3', 'python2')):
            busy, cores = self._cpu_use(pid, stat, age_s)
        if age_s < self.min_age_s:
            return None
        if stat.state == 'D':
            return self._hanging_report(processes, pid, stat, age_s)
        if busy:
            return self._orphan_report(processes, pid, stat, age_s, cores)
        return None

    def _cpu_use(self, pid, stat, age_s):
        """(whether it has been computing for a while, how many cores it uses now)"""
        used_s = stat.cpu_ticks / self.ticks_per_s
        average = used_s / max(1.0, age_s)
        before = self.cpu_before.get(pid)
        cores = average
        if before is None or before[2] != stat.start_ticks:
            sample = (self.uptime_s, used_s, stat.start_ticks, 1 if average >= self.min_cpu else 0)
        elif self.uptime_s - before[0] >= 5.0:
            cores = max(0.0, (used_s - before[1]) / (self.uptime_s - before[0]))
            sample = (self.uptime_s, used_s, stat.start_ticks, before[3] + 1 if cores >= self.min_cpu else 0)
        else:
            sample = before        # too soon after the last scan to measure again
        self.cpu_seen[pid] = sample
        busy_scans = sample[3]
        return busy_scans >= 2 or (busy_scans >= 1 and average >= self.min_cpu), cores

    def _hanging_report(self, processes, pid, stat, age_s):
        """For a process in state D, once enough scans in a row have seen it there for long enough."""
        # as root, as in a container, other people's processes have the same uid
        if processes.uid == 0 and not processes.descends_from_agent_or_job(pid):
            return None
        job, project = processes.job_of(pid)
        if not job and any(word in stat.name.lower() for word in self.protected):        # its command line must not be read
            return None
        wchan = processes.wchan(pid)
        if wchan.startswith('_ZN'):        # a C++ name: one thread waits for another
            return None
        before = self.hanging_before.get(pid)
        if before is not None and before[0] == stat.start_ticks:
            first_seen, scans = before[1], before[2] + 1
        else:
            first_seen, scans = self.uptime_s, 1
        duration_s = max(0.0, self.uptime_s - first_seen)
        self.hanging_seen[pid] = (stat.start_ticks, first_seen, scans)
        slow_daemon = not job and (stat.name.lower() in self._NON_JOB_DAEMON_COMMS or wchan in self._TRANSIENT_D_WCHANS)
        needed_s = max(self.min_span_s, self.daemon_min_span_s) if slow_daemon else self.min_span_s
        if scans < self.min_samples or duration_s < needed_s:
            return None
        return dict(pid=pid, comm=stat.name, kind='d_state', state='D',
                    age_s=round(age_s), d_duration_s=round(duration_s), d_samples=scans,
                    wchan=wchan, job=job, line=project)

    def _orphan_report(self, processes, pid, stat, age_s, cores):
        """For a busy Python process that belongs to no job and no session, and is not one to keep."""
        if processes.uid == 0 and not (processes.descends_from_agent_or_job(pid)
                                       or any(processes.variable(pid, name) is not None for name in ('XK_ATTEMPT', 'XK_RTOK', 'XP_WORK'))):
            return None
        job, _ = processes.job_of(pid)
        if job or processes.variable(pid, 'XK_ATTEMPT') in self.live_attempts:
            return None
        if not processes.left_by_session(pid) or processes.runs_any_of(pid, _DAEMONS + self.protected):
            return None
        wchan = processes.wchan(pid)
        return dict(pid=pid, comm=stat.name, kind='orphan_py', state=stat.state,
                    age_s=round(age_s), cpu_pct=round(cores * 100.0, 1),
                    wchan=wchan, cmd=processes.cmdline(pid)[:120], job='', line='scheduler')


class StaleProcessMixin:
    def find_stale_processes(self, jobs):
        """Old processes of this user that hang in the kernel (kind 'd_state'), or compute after their session has ended (kind 'orphan_py').
        `jobs`: {first process of a job: (job, project)}. Returns at most 20 rows, the oldest process first. Called every few minutes: what is
        busy or hangs is compared with the time before."""
        try:
            with open(os.path.join(self.proc, 'uptime')) as file:
                uptime_s = float(file.read().split()[0])
            names = os.listdir(self.proc)
        except (OSError, ValueError, IndexError):       # a Mac has no /proc
            return []
        scan = _StaleScan(self, uptime_s, os.sysconf('SC_CLK_TCK'))
        processes = _OwnProcesses(self.proc, os.getuid(), os.getpid(), jobs)
        processes.find(names)
        found = scan.reports(processes)
        self._proc_cpu_hist, self._d_state_hist = scan.cpu_seen, scan.hanging_seen
        return sorted(found, key=lambda row: (-row['age_s'], row['pid']))[:20]

    def update_stale_processes(self, jobs):
        """Look for them again. What is known from before stays if that hangs."""
        def look():
            try:
                self.d_zombies = self.find_stale_processes(jobs)
            except Exception as exc:  # noqa: BLE001
                _safe_log(dict(ts=time.time(), event='D_ZOMBIE_SCAN_ERR', error=repr(exc)[:200]))

        timeout_s, hung = float(self.cfg.get('d_zombie_scan_timeout_s', 10.0)), self._scan_hangs
        self._scan_hangs = not self._scan_thread.run(look, timeout_s)
        if self._scan_hangs and not hung:
            self.emit('d_zombie_scan_stalled', timeout_s=timeout_s)
            _safe_log(dict(ts=time.time(), event='D_ZOMBIE_SCAN_STALLED', timeout_s=timeout_s))
        elif hung and not self._scan_hangs:
            _safe_log(dict(ts=time.time(), event='D_ZOMBIE_SCAN_RECOVERED'))
