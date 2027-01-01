"""Processes on a node that belong to no job any more, and which ones the agent may stop."""
import os
import shutil
import signal
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from support.agents import bare_agent
from support.home import new_folder
from support.proc import Machine, write_process

from x_sched.kernel import agent as A

DISK, NFS = 'folio_wait_bit_common', 'rpc_wait_bit_killable'        # what a process waits for in the kernel


class MachineCase(unittest.TestCase):
    def setUp(self):
        self.machine = Machine(new_folder(self))

    def scan(self, agent, jobs=None, **more):
        """{PID: what the agent reports about it}. `jobs`: {process group: (job, project)}."""
        return {row['pid']: row for row in agent.scan_d_zombies(jobs or {}, proc=self.machine.proc, **{'agent_pid': 999999, **more})}


class OrphanTests(MachineCase):
    def test_python_that_nobody_waits_for_any_more(self):
        on = self.machine.process
        on(1001, 'python3 - /work/probe.npz', cores=0.75, wchan=NFS)
        on(500, comm='systemd', state='S')
        on(1002, 'python3.11 measure.py', comm='python3.11', ppid=500, cores=0.65)        # the systemd of the user has adopted it
        # Not these: somebody is logged in and runs it, a daemon of x-sched, a job, a process that a job has started in a group of its own, and one that is idle.
        on(600, comm='sshd', state='S')
        on(601, comm='bash', state='S', ppid=600)
        on(1003, 'python3 analysis.py', ppid=601, cores=0.8)
        on(1004, 'python3 /opt/xsched/mem_guard.py', state='S', cores=0.45)
        on(1005, 'python3 train.py', pgrp=700, cores=0.9)
        on(1006, 'python3 vllm_worker.py', cores=0.9, environ=b'PATH=/usr/bin\0XK_ATTEMPT=serve~1\0')
        on(1007, 'python3 idle.py', state='S', cores=0.05)
        found = self.scan(bare_agent(cfg={}, jobs={'serve~1': {}}, waiting={}), {700: ('train', 'vision')})
        self.assertEqual([(pid, row['kind'], row['cpu_pct'], row['cmd']) for pid, row in sorted(found.items())],
                         [(1001, 'orphan_py', 75.0, 'python3 - /work/probe.npz'), (1002, 'orphan_py', 65.0, 'python3.11 measure.py')])

    def test_what_it_does_now_counts(self):
        agent, seen = bare_agent(cfg={}), []
        for cpu_s in (1800, 1850, 1900, 1900):        # it slept for two days, computes for two minutes, and stops
            self.machine.process(2001, 'python3 late.py', cpu_s=cpu_s)
            seen.append(list(self.scan(agent)))
            self.machine.wait(60)
        self.assertEqual(seen, [[], [], [2001], []])

    def test_a_process_that_ends_while_the_agent_looks(self):
        for pid, gone in ((3001, 'cmdline'), (3002, 'environ'), (3003, 'wchan'), (3004, 'stat')):
            os.remove(os.path.join(self.machine.process(pid, 'python3 run.py', cores=0.9), gone))
        found = self.scan(bare_agent(cfg={}, jobs={'job~1': {}}, waiting={}))
        self.assertEqual({pid: row['cmd'] for pid, row in found.items()}, {3001: '', 3002: 'python3 run.py', 3003: 'python3 run.py'})
        shutil.rmtree(self.machine.proc)        # a Mac has no /proc
        self.assertEqual(self.scan(bare_agent(cfg={})), {})

    def test_processes_that_the_user_wants_to_keep(self):
        self.machine.process(5001, 'python3 /opt/services/watcher.py --serve', cores=0.65)
        self.machine.process(5002, 'python3 /tmp/runaway.py', cores=0.7)
        for protected, found in ((None, {5001, 5002}), (['watcher.py'], {5002}), ('watcher.py, other.py', {5002})):
            with self.subTest(protected=protected):
                self.assertEqual(set(self.scan(bare_agent(cfg={'protected_processes': protected}))), found)


class HangingTests(MachineCase):
    def test_a_job_that_hangs_and_a_daemon_that_reads_from_the_disk_now_and_then(self):
        agent, seen = bare_agent(cfg={}), []
        self.machine.process(7001, comm='python3', state='D', wchan=NFS)
        for state in 'DSD':
            self.machine.process(7002, comm='syncthing', state=state, wchan=DISK)
            seen.append(self.scan(agent, {7001: ('train', 'vision')}))
            self.machine.wait(35)
        self.assertEqual([sorted(found) for found in seen], [[], [], [7001]])
        row = seen[-1][7001]
        self.assertEqual((row['kind'], row['job'], row['line'], row['wchan'], row['d_duration_s']), ('d_state', 'train', 'vision', NFS, 70))

    def test_in_a_container_only_what_x_sched_has_started(self):
        """Everything there runs as root. 50 is the agent, and 300 a job."""
        on = self.machine.process
        on(300, comm='bash', state='S', ppid=50)
        on(301, comm='service_worker', state='D', ppid=300, wchan='_ZN6ThCond12internalWaitEv')        # it waits for another thread
        on(302, state='D', ppid=300, wchan=NFS)
        on(303, 'python3 - /work/measure.npz', cores=0.7, environ=b'XK_RTOK=xkr-112233\0')             # left over from a copy between nodes
        on(10, comm='supervisord', state='S')
        on(200, comm='platform', state='D', ppid=10, wchan=NFS)
        on(201, 'python3 /opt/platform/monitor.py', ppid=10, cores=0.8)
        once, jobs, stat = dict(d_zombie_min_samples=1, d_zombie_min_span_s=0), {300: ('train', 'vision')}, os.stat
        with mock.patch.object(A.os, 'stat', side_effect=lambda *args, **kw: SimpleNamespace(st_uid=0, st_mode=stat(*args, **kw).st_mode)):
            self.assertEqual(sorted(self.scan(bare_agent(cfg=once), jobs, uid=0, agent_pid=50)), [302, 303])
        self.assertEqual(sorted(self.scan(bare_agent(cfg=once), jobs, agent_pid=50)), [200, 201, 302, 303], "without a container every process of the user counts")

    def test_nothing_is_read_that_would_hang_too(self):
        """Linux lets a reader of the command line wait for a thread that hangs."""
        folder = self.machine.process(4001, 'python3 run.py', cores=0.6)
        write_process(Path(folder, 'task'), 4002, state='D', pgrp=4001, sid=4001)
        self.assertEqual({pid: row['cmd'] for pid, row in self.scan(bare_agent(cfg={})).items()}, {4001: ''})

    def test_a_scan_that_hangs(self):
        """The agent goes on with what it knew, says so once, and does not start another scan meanwhile."""
        before, after = [dict(pid=888)], [dict(pid=999)]
        agent = bare_agent(cfg={'d_zombie_scan_timeout_s': 0.1}, d_zombies=before, outbox=[], emit=mock.Mock())
        go_on, started = threading.Event(), []
        def scan(jobs):
            started.append(jobs)
            go_on.wait(5)
            return after
        begin = time.monotonic()
        self.assertEqual([agent.run_d_zombie_scan({}, scan_fn=scan) for _ in range(2)], [before, before])
        self.assertLess(time.monotonic() - begin, 2)
        self.assertEqual(started, [{}])
        agent.emit.assert_called_once_with('d_zombie_scan_stalled', timeout_s=0.1)
        go_on.set()
        agent._dz_thread.join(5)
        self.assertEqual(agent.d_zombies, after)


class SignalTests(unittest.TestCase):
    """A PID may belong to another process by now. The agent knows its own by when they started and whose they are."""

    def setUp(self):
        self.proc = new_folder(self)
        self.agent = bare_agent(jobs={}, root=self.proc)

    def signalled(self, pid, owner=None):
        """Process groups that get a signal if the agent stops a job whose process `pid` started at 1000."""
        job = self.agent.jobs['job~1'] = dict(attempt='job~1', name='job', pid=pid, pid_start_ticks=1000, desc_pids={})
        with mock.patch.object(A, '_proc_uid', return_value=os.getuid() if owner is None else owner), mock.patch('os.killpg') as killpg, mock.patch('os.kill'):
            self.agent._signal_job(job, signal.SIGTERM, proc=self.proc)
        return [call.args[0] for call in killpg.call_args_list]

    def test_children_that_have_left_the_group(self):
        """Each has started the next one, and they are listed in any order. The agent itself is never one of them."""
        for pid, parent in ((50000, 1), (50001, 50000), (50002, 50001), (50003, 50002), (os.getpid(), 50000)):
            write_process(self.proc, pid, ppid=parent, start_ticks=1000)
        self.assertEqual(A.job_group(50003, {50000}, proc=self.proc, uid=os.getuid()), 50000)
        names = os.listdir(self.proc)
        for reverse in (False, True):
            with self.subTest(reverse=reverse), mock.patch.object(A.os, 'listdir', return_value=sorted(names, reverse=reverse)):
                found = A.collect_job_descendants(50000, proc=self.proc, uid=os.getuid(), root_start_ticks=1000)
                self.assertEqual(sorted(found), [50000, 50001, 50002, 50003])

    def test_only_the_process_of_the_job(self):
        write_process(self.proc, 60000, start_ticks=1000)
        self.assertEqual(self.signalled(60000), [60000])
        self.assertEqual(self.signalled(60000, owner=os.getuid() + 1000), [], "it belongs to somebody else")
        write_process(self.proc, 60000, start_ticks=9999)
        self.assertEqual(self.signalled(60000), [], "another process has this PID now")
        write_process(self.proc, os.getpgrp(), start_ticks=1000)
        self.assertEqual(self.signalled(os.getpgrp()), [], "the agent would stop itself")

    def test_a_process_about_which_nothing_is_known(self):
        with mock.patch('os.kill') as kill, mock.patch.object(A, '_alive', return_value=True):
            A.kill_strays([777001], grace=0.0, expected_ticks={}, proc=self.proc, uid=os.getuid())
        kill.assert_not_called()
