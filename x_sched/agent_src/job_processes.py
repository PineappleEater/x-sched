"""Which processes belong to the jobs of this agent, and how it stops them. A signal never goes to a PID that another process has got since."""
from __future__ import annotations

import os
import threading
import time

from .files import _safe_log
from .processes import attempt_of, attempt_procs, job_group, job_processes, kill_strays, process_stat, stat_if_same


class JobProcessMixin:
    def _other_leaders(self, j=None):
        """The first processes of all other jobs. No signal for this job may reach them."""
        return {other['pid'] for other in self.jobs.values() if other is not j and other.get('pid')}

    def _record_job_start_ticks(self, j, pid):
        stat = process_stat(pid, self.proc)
        if stat:
            j['pid_start_ticks'] = stat.start_ticks

    @staticmethod
    def _remember_process(j, pid, start_ticks):
        """Note a process of a job. Once its parent has ended, nothing else may tell where it comes from."""
        known = j.setdefault('desc_pids', {})
        if pid not in (j.get('pid'), os.getpid()) and (len(known) < 256 or str(pid) in known):
            known[str(pid)] = start_ticks

    def _owner(self):
        """What XK_CHECKPOINT_FILE of a job begins with if this agent has started it."""
        return self.path('checkpoints') + os.sep

    def _processes_of(self, j):
        return job_processes(j['pid'], j.get('pid_start_ticks'), j.get('desc_pids'), self._other_leaders(j), self.proc)

    def _resolve_job_pid(self, pid, leaders):
        """Which of `leaders`, the first processes of jobs, a process belongs to. None if it belongs to none."""
        leader, stat = job_group(pid, leaders, self.proc), process_stat(pid, self.proc)
        if leader is not None:
            job = next((j for j in self.jobs.values() if j.get('pid') == leader), None)
            if job and stat and stat.pgrp != leader:
                self._remember_process(job, pid, stat.start_ticks)
            return leader
        if stat is None:
            return None
        jobs = {aid: j for aid, j in self.jobs.items() if j.get('pid') and j['pid'] in leaders}
        for j in jobs.values():
            if (j.get('desc_pids') or {}).get(str(pid)) == stat.start_ticks:
                return j['pid']
        job = jobs.get(attempt_of(pid, self._owner(), self.proc))
        if job and stat.start_ticks >= (job.get('pid_start_ticks') or 0):
            self._remember_process(job, pid, stat.start_ticks)
            return job['pid']
        return None

    def _signal_job(self, j, sig):
        """Send a signal to all processes of a job: to the group of the first one, and to each that has left this group."""
        leader, others = j.get('pid'), self._other_leaders(j)
        if not leader or leader in (1, os.getpid(), os.getpgrp(), *others):
            return
        found = self._processes_of(j)
        for pid, stat in found.items():
            self._remember_process(j, pid, stat.start_ticks)

        def send(kill, pid):
            try:
                kill(pid, sig)
            except OSError:         # it has ended meanwhile
                pass

        # The first process can have ended before others in its group. If its PID means another process now, the group is gone.
        if leader in found or not os.path.isdir(self.proc) or process_stat(leader, self.proc) is None and any(stat.pgrp == leader for stat in found.values()):
            send(os.killpg, leader)
        for pid, stat in found.items():
            if stat.pgrp != leader and stat_if_same(pid, stat.start_ticks, self.proc):
                send(os.kill, pid)
                if stat.pgrp == pid:
                    send(os.killpg, pid)

    def stop_what_is_left(self, j):
        """When a job has ended: stop what it has started and not waited for."""
        if self._leaves_strays_alone():
            return
        rest = self._processes_of(j) if j.get('pid') else {}
        found = {pid: (j['attempt'], stat.start_ticks) for pid, stat in rest.items() if pid != j['pid']}
        self._stop_strays(found, lambda attempt, age_s: attempt == j['attempt'], self._other_leaders(j))

    def stop_strays(self, min_age_s):
        """Stop processes of jobs that are not here any more, for example because they ended while the agent was down."""
        if not self._leaves_strays_alone():
            here = {*self.jobs, *self.waiting}
            self._stop_strays({}, lambda attempt, age_s: attempt not in here and age_s >= min_age_s, self._other_leaders())

    def _leaves_strays_alone(self):
        return self.cfg.get('exec_wrapper') or self.cfg.get('reap_strays') is False

    def _stop_strays(self, found, is_stray, leaders):
        """Stop the processes in `found`, {PID: (attempt, start_ticks)}, and those whose XK_ATTEMPT says that they are strays."""
        for pid, (attempt, age_s, start_ticks) in attempt_procs(self._owner(), self.proc).items():
            if is_stray(attempt, age_s) and pid not in leaders:
                found[pid] = attempt, start_ticks
        if not found:
            return
        processes = {pid: start_ticks for pid, (_, start_ticks) in sorted(found.items())}
        threading.Thread(target=kill_strays, args=(processes, 10.0, self.proc), daemon=True).start()
        for attempt in sorted({attempt for attempt, _ in found.values()}):
            pids = sorted(pid for pid, (of, _) in found.items() if of == attempt)
            self.emit('strays', attempt=attempt, pids=pids[:20], n=len(pids))
            _safe_log(dict(ts=time.time(), event='STRAYS_KILLED', attempt=attempt, pids=pids[:20]))
