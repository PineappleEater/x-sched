"""Old processes that hang in the kernel, or compute after everybody has gone. The agent reports them and does not stop them."""
import os
import shutil
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from support.agents import bare_agent
from support.home import new_folder
from support.proc import Machine, write_process

from x_sched.kernel import agent as A

AGENT = 999999
ME, SOMEBODY, ROOT = 1000, 1001, 0      # users
DISK, NFS = 'folio_wait_bit_common', 'rpc_wait_bit_killable'        # what a process waits for in the kernel


class MachineCase(unittest.TestCase):
    def setUp(self):
        self.machine, self.users = Machine(new_folder(self)), {}
        patch = mock.patch.object(A, '_proc_uid', lambda pid, proc: self.users.get(int(pid), ME) if os.path.isdir(os.path.join(proc, str(pid))) else None)
        patch.start()
        self.addCleanup(patch.stop)

    def on(self, pid, *args, user=None, **more):
        """One more process, of this user if `user` does not say otherwise. Returns its directory in /proc."""
        if user is not None:
            self.users[pid] = user
        return self.machine.process(pid, *args, **more)

    def agent(self, jobs=(), **config):
        return bare_agent(cfg=config, proc=self.machine.proc, jobs=dict.fromkeys(jobs, {}), waiting={'soon~1': {}}, _proc_cpu_hist={}, _d_state_hist={})

    def scan(self, agent, jobs=None, pid=AGENT):
        """{PID: what the agent reports about it}. `jobs`: {first process of a job: (job, project)}. `pid`: of the agent."""
        with mock.patch.multiple(A.os, getpid=lambda: pid, getuid=lambda: ME):
            return {row['pid']: row for row in agent.find_stale_processes(jobs or {})}


class OrphanTests(MachineCase):
    def test_python_that_nobody_waits_for_any_more(self):
        on = self.on
        on(1001, 'python3 - /work/probe.npz', cores=0.75, wchan=NFS)
        on(500, comm='systemd', state='S', ppid=40)
        on(1002, 'python3.11 measure.py', comm='python3.11', ppid=500, cores=0.65)        # the systemd of the user has adopted it
        on(1003, 'python old.py', comm='python', cores=0.31, days=1.01)
        on(510, comm='docker-init', state='S', ppid=40, user=ROOT)
        on(511, comm='sh', state='S', ppid=510)
        on(1004, 'python3 left.py', ppid=511, cores=0.5)
        # Not these: somebody is logged in and runs it, a daemon of x-sched, a job, a process that a job has started in a group of its own, and one that is idle.
        on(600, comm='sshd', state='S', user=ROOT)
        on(601, comm='bash', state='S', ppid=600)
        on(1101, 'python3 analysis.py', ppid=601, cores=0.8)
        on(1102, 'python3 /opt/xsched/gpu_idle_guard.py', state='S', cores=0.45)
        on(1103, 'python3 train.py', pgrp=700, cores=0.9)
        on(1104, 'python3 vllm_worker.py', cores=0.9, environ=b'PATH=/usr/bin\0XK_ATTEMPT=serve~1\0')
        on(1105, 'python3 vllm_worker.py', cores=0.9, environ=b'XK_ATTEMPT=soon~1\0')
        on(1106, 'python3 idle.py', state='S', cores=0.29)
        # Nor these: started less than a day ago, of somebody else, no Python, a helper of the agent, one whose parent cannot be read, and two that are each other's parent.
        on(1107, 'python3 new.py', cores=0.9, days=0.99)
        on(1108, 'python3 other.py', cores=0.9, user=SOMEBODY)
        on(1109, 'ffmpeg', comm='ffmpeg', cores=0.9)
        on(AGENT, 'python3 agent.py', ppid=500, cores=0.9)
        on(1110, 'python3 helper.py', ppid=AGENT, cores=0.9)
        on(1111, 'python3 lost.py', ppid=4444, cores=0.9)
        on(1112, 'python3 loop.py', ppid=1113, cores=0.9)
        on(1113, 'python3 loop.py', ppid=1112, cores=0.9)
        found = self.scan(self.agent(jobs=['serve~1']), {700: ('train', 'vision')})
        self.assertEqual([(pid, row['kind'], row['cpu_pct'], row['cmd'], row['wchan']) for pid, row in found.items()],
                         [(1001, 'orphan_py', 75.0, 'python3 - /work/probe.npz', NFS), (1002, 'orphan_py', 65.0, 'python3.11 measure.py', '0'), (1004, 'orphan_py', 50.0, 'python3 left.py', '0'), (1003, 'orphan_py', 31.0, 'python old.py', '0')])

    def test_what_it_does_now_counts(self):
        agent, seen = self.agent(), []
        for late_s, done_s in ((1800, 90000), (1850, 90000), (1900, 90000), (1900, 90000)):
            self.on(2001, 'python3 late.py', cpu_s=late_s)        # it slept for two days, computes for two minutes, and stops
            self.on(2002, 'python3 done.py', cpu_s=done_s)        # it has computed for a day, and waits now
            seen.append(list(self.scan(agent)))
            self.machine.wait(60)
        self.assertEqual(seen, [[2002], [], [2001], []])

    def test_two_scans_shortly_after_each_other(self):
        """That is too short to tell what it does now."""
        agent = self.agent()
        self.on(2001, 'python3 run.py', cores=0.5)
        for seconds, expected in ((4, 50.0), (1, 50.0), (60, 0.0)):
            self.assertEqual([row['cpu_pct'] for row in self.scan(agent).values()], [expected] if expected else [])
            self.machine.wait(seconds)
        self.assertEqual(self.scan(agent), {})
        self.on(2001, 'python3 run.py', cores=0.5, days=1.5)
        self.assertEqual(list(self.scan(agent)), [2001], 'another process has its PID')

    def test_a_process_that_ends_while_the_agent_looks(self):
        for pid, gone in ((3001, 'cmdline'), (3002, 'environ'), (3003, 'wchan'), (3004, 'stat')):
            os.remove(os.path.join(self.on(pid, 'python3 run.py', cores=0.9), gone))
        os.mkdir(os.path.join(self.on(3005, 'python3 run.py', cores=0.9), 'task'))
        os.mkdir(os.path.join(self.machine.proc, '3005/task/3006'))        # a thread that is gone
        found = self.scan(self.agent(jobs=['job~1']))
        self.assertEqual({pid: row['cmd'] for pid, row in found.items()}, {3001: '', 3002: 'python3 run.py', 3003: 'python3 run.py', 3005: 'python3 run.py'})
        shutil.rmtree(self.machine.proc)        # a Mac has no /proc
        self.assertEqual(self.scan(self.agent()), {})

    def test_processes_that_the_user_wants_to_keep(self):
        self.on(5001, 'python3 /opt/services/Watcher.py --serve', cores=0.65)
        self.on(5002, 'python3 /tmp/runaway.py', cores=0.7)
        self.on(5003, 'python3 child.py', ppid=5001, cores=0.7)
        for protected, found in ((None, {5001, 5002, 5003}), (['watcher.py'], {5002}), ('watcher.py, other.py,', {5002})):
            with self.subTest(protected=protected):
                self.assertEqual(set(self.scan(self.agent(protected_processes=protected))), found)

    def test_the_oldest_of_many(self):
        for pid in range(6000, 6030):
            self.on(pid, 'python3 ' + 'x' * 200, cores=0.9, days=2 + pid % 3)
        found = self.scan(self.agent())
        self.assertEqual(list(found), [*range(6002, 6030, 3), *range(6001, 6030, 3)][:20])
        self.assertEqual({len(row['cmd']) for row in found.values()}, {120})


class HangingTests(MachineCase):
    def test_a_job_that_hangs_and_a_daemon_that_reads_from_the_disk_now_and_then(self):
        agent, seen = self.agent(), []
        self.on(7001, comm='python3', state='D', wchan=DISK)
        for state in 'DSD':
            self.on(7002, comm='syncthing', state=state, wchan=DISK)
            seen.append(self.scan(agent, {7001: ('train', 'vision')}))
            self.machine.wait(30)
        self.assertEqual([sorted(found) for found in seen], [[], [], [7001]])
        row = seen[-1][7001]
        self.assertEqual((row['kind'], row['job'], row['line'], row['wchan'], row['d_duration_s'], row['d_samples']), ('d_state', 'train', 'vision', DISK, 60, 3))

    def test_programs_that_use_the_disk_a_lot_get_more_time(self):
        """Of no job: one that waits for the disk, one that is known for it, and neither."""
        agent = self.agent()
        self.on(7002, comm='indexer', state='D', wchan=DISK)
        self.on(7003, comm='Rclone', state='D', wchan=NFS)
        self.on(7004, comm='indexer', state='D', wchan=NFS)
        for seconds, expected in ((59, []), (1, []), (1739, [7004]), (1, [7004]), (1, [7002, 7003, 7004])):
            self.assertEqual(sorted(self.scan(agent)), expected)
            self.machine.wait(seconds)

    def test_only_after_three_scans_in_a_row(self):
        agent = self.agent()
        self.on(7004, state='D', wchan=NFS)
        for expected in ([], [], [7004]):
            self.assertEqual(list(self.scan(agent)), expected)
            self.machine.wait(3000)
        self.on(7004, state='D', wchan=NFS, days=1.5)
        self.assertEqual(self.scan(agent), {}, 'another process has its PID')

    def test_in_a_container_only_what_x_sched_has_started(self):
        """Everything there runs as root. 50 is the agent, and 300 a job."""
        on = self.on
        on(50, 'python3 agent.py', ppid=10)
        on(300, comm='bash', state='S', ppid=50)
        on(301, comm='service_worker', state='D', ppid=300, wchan='_ZN6ThCond12internalWaitEv')        # it waits for another thread
        on(302, state='D', ppid=300, wchan=NFS)
        on(303, 'python3 - /work/measure.npz', cores=0.7, environ=b'XK_RTOK=xkr-112233\0')             # left over from a copy between nodes
        on(304, 'python3 probe.py', cores=0.7, pgrp=50, sid=50)                                        # its parent, a helper of the agent, has ended
        on(10, comm='supervisord', state='S')
        on(200, comm='platform', state='D', ppid=10, wchan=NFS)
        on(201, 'python3 /opt/platform/monitor.py', ppid=10, cores=0.8)
        once, jobs = dict(d_zombie_min_samples=1, d_zombie_min_span_s=0), {300: ('train', 'vision')}
        with mock.patch.dict(globals(), ME=ROOT):
            self.assertEqual(sorted(self.scan(self.agent(**once), jobs, pid=50)), [302, 303, 304])
        self.assertEqual(sorted(self.scan(self.agent(**once), jobs, pid=50)), [200, 201, 302, 303, 304], "without a container every process of the user counts")

    def test_programs_of_the_user(self):
        """Their command line cannot be read while they hang, so only the name counts."""
        once = dict(d_zombie_min_samples=1, d_zombie_min_span_s=0)
        self.on(7003, 'python3 backupd.py', comm='python3', state='D', wchan=NFS)
        self.on(7004, comm='Backupd', state='D', wchan=NFS)
        for protected, found in (([], {7003, 7004}), (['backupd'], {7003}), (['other'], {7003, 7004})):
            self.assertEqual(set(self.scan(self.agent(**once, protected_processes=protected))), found)
        self.assertEqual(set(self.scan(self.agent(**once, protected_processes=['python3', 'backupd']), {7003: ('train', 'vision')})), {7003}, 'what a job does is always of interest')

    def test_nothing_is_read_that_would_hang_too(self):
        """Linux lets a reader of the command line wait for a thread that hangs."""
        folder = self.on(4001, 'python3 run.py', cores=0.6)
        write_process(Path(folder, 'task'), 4002, state='D', pgrp=4001, sid=4001)
        self.assertEqual({pid: row['cmd'] for pid, row in self.scan(self.agent()).items()}, {4001: ''})


class BackgroundTests(unittest.TestCase):
    def setUp(self):
        self.agent = bare_agent(cfg={'d_zombie_scan_timeout_s': 0.1}, d_zombies=['before'], emit=mock.Mock(), _scan_thread=A.MayHang(), _scan_hangs=False)
        self.logged = []
        patch = mock.patch.object(A, '_safe_log', lambda event: self.logged.append(event['event']))
        patch.start()
        self.addCleanup(patch.stop)

    def test_a_scan_that_hangs(self):
        """The agent goes on with what it knew, says so once, and does not start another scan meanwhile."""
        go_on, started = threading.Event(), []

        def scan(jobs):
            started.append(jobs)
            go_on.wait(20)
            return ['after']
        self.agent.find_stale_processes = scan
        begin = time.monotonic()
        for _ in range(2):
            self.agent.update_stale_processes({7001: ('train', 'vision')})
            self.assertEqual((self.agent.d_zombies, self.logged), (['before'], ['D_ZOMBIE_SCAN_STALLED']))
        self.assertLess(time.monotonic() - begin, 10)
        self.assertEqual(started, [{7001: ('train', 'vision')}])
        self.agent.emit.assert_called_once_with('d_zombie_scan_stalled', timeout_s=0.1)
        go_on.set()
        self.agent._scan_thread.thread.join(20)
        self.assertEqual(self.agent.d_zombies, ['after'])
        self.agent.cfg = {}
        for _ in range(2):
            self.agent.update_stale_processes({})
            self.assertEqual(self.logged, ['D_ZOMBIE_SCAN_STALLED', 'D_ZOMBIE_SCAN_RECOVERED'])
        self.assertEqual(len(started), 3)

    def test_a_scan_that_fails(self):
        self.agent.cfg = {}
        self.agent.find_stale_processes = mock.Mock(side_effect=ValueError('not expected'))
        self.agent.update_stale_processes({})
        self.assertEqual((self.agent.d_zombies, self.logged), (['before'], ['D_ZOMBIE_SCAN_ERR']))
