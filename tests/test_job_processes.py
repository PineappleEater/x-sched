"""Which processes belong to a job, what they use together, and which ones the agent stops. All of them are made up."""
import os
import shutil
import signal
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from support.agents import bare_agent
from support.home import new_folder
from support.proc import HZ, Machine, write_process

from x_sched.kernel import agent as A

ME, SOMEBODY, ROOT = 1000, 1001, 0      # users
START = 1000                    # when the job has started. Its children follow at 2000


class NodeCase(unittest.TestCase):
    """A node with the job `job~1`, whose first process is 500. `on` starts one more process there."""

    def setUp(self):
        self.root = Path(new_folder(self))
        self.machine = Machine(self.root / 'proc')
        self.proc, self.users = self.machine.proc, {}
        self.job = dict(attempt='job~1', name='job', pid=500, pid_start_ticks=START)
        self.agent = bare_agent(cfg={}, root=str(self.root), proc=self.proc, jobs={'job~1': self.job}, waiting={}, emit=mock.Mock())
        self.on(500, start_ticks=START)
        self.patch(os, 'getuid', lambda: ME)
        self.patch(A, '_proc_uid', lambda pid, proc: self.users.get(int(pid), ME) if os.path.isdir(os.path.join(proc, str(pid))) else None)

    def patch(self, where, name, new):
        patch = mock.patch.object(where, name, new)
        patch.start()
        self.addCleanup(patch.stop)

    def on(self, pid, ppid=1, user=None, start_ticks=2 * START, mib=None, attempt=None, by='checkpoints', **more):
        """`user`: whose it is, if not ours. `mib`: its memory. `attempt`, `by`: what the environment says about its job and the agent of that."""
        if user is not None:
            self.users[pid] = user
        if attempt:
            more['environ'] = f'OLD_XK_ATTEMPT=other\0XK_ATTEMPT={attempt}\0XK_CHECKPOINT_FILE={self.root / by}/job.json\0PATH=/bin\0'.encode()
        folder = write_process(self.proc, pid, ppid=ppid, start_ticks=start_ticks, **more)
        if mib is not None:
            Path(folder, 'smaps_rollup').write_text(f'5c00-7ffe ---p 0 00:00 0  [rollup]\nRss: 1 kB\nPss: {mib * 1024} kB\nPss_Anon: {mib * 1024} kB\n')

    def end(self, pid):
        shutil.rmtree(Path(self.proc, str(pid)))


class OwnerTests(NodeCase):
    def setUp(self):
        super().setUp()
        self.agent.jobs['older~1'] = dict(attempt='older~1', pid=600)        # from a version that did not note when it started
        self.on(600)

    def owners(self, *pids):
        return {pid: self.agent._resolve_job_pid(pid, {500, 600}) for pid in pids}

    def test_by_group_by_session_and_by_parents(self):
        self.on(501, ppid=500, pgrp=500, sid=500)
        self.on(502, ppid=501)                           # it has left the group and the session
        self.on(503, ppid=502)
        self.on(504, pgrp=510, sid=500)                  # its parent has ended
        self.on(505)
        self.on(506, ppid=507)                           # two that are each other's parent: no such thing, unless one ends while the agent reads
        self.on(507, ppid=506)
        self.on(508, ppid=500, start_ticks=START - 1)    # older than what has the PID of its parent now
        self.assertEqual(self.owners(*range(500, 510)),
                         {500: 500, 501: 500, 502: 500, 503: 500, 504: 500, 505: None, 506: None, 507: None, 508: None, 509: None})
        self.assertEqual(self.job['desc_pids'], {'502': 2000, '503': 2000, '504': 2000}, 'those that could lose their parent')
        self.end(500)
        self.assertEqual(self.owners(500, 501), {500: 500, 501: 500}, 'nvidia-smi can list a process that has just ended')

    def test_started_with_sudo(self):
        self.on(501, ppid=500, user=ROOT)
        self.on(502, user=ROOT, attempt='job~1')
        self.assertEqual(self.owners(501, 502), {501: 500, 502: None}, 'what another user says about a process does not count')

    def test_after_its_parents_have_ended(self):
        self.on(502, ppid=500)
        self.owners(502)
        self.on(502)                                     # it was seen before
        self.on(503, attempt='job~1')
        self.on(504, attempt='job~1', by='agent-of-another/checkpoints')
        self.on(505, attempt='old~1')
        self.on(506, attempt='job~1', start_ticks=START - 1)
        self.on(507, environ=b'XK_ATTEMPT=\0')
        self.on(508, attempt='job~1', start_ticks=START)
        self.on(608, attempt='older~1')
        self.assertEqual(self.owners(*range(502, 509), 608), {502: 500, 503: 500, 504: None, 505: None, 506: None, 507: None, 508: 500, 608: 600})
        self.assertEqual((self.job['desc_pids'], self.agent.jobs['older~1']['desc_pids']), ({'502': 2000, '503': 2000, '508': START}, {'608': 2000}))
        self.on(502, start_ticks=3000)
        self.assertEqual(self.owners(502), {502: None}, 'another process has got its PID')

    def test_only_so_many_are_remembered(self):
        """The note is part of every state file of the job."""
        self.job['desc_pids'] = {str(pid): 2000 for pid in range(1000, 1256)}
        self.on(1000, ppid=500, start_ticks=3000)
        self.on(1999, ppid=500)
        self.owners(1000, 1999)
        self.assertEqual((len(self.job['desc_pids']), self.job['desc_pids']['1000']), (256, 3000))

    def test_when_a_job_has_started(self):
        job = {}
        for pid, expected in ((500, START), (777, START)):
            self.agent._record_job_start_ticks(job, pid)
            self.assertEqual(job, dict(pid_start_ticks=expected))

    def test_on_a_mac(self):
        """It has no /proc, but says to which group and session a process belongs."""
        self.agent.proc = str(self.root / 'nowhere')
        child = subprocess.Popen(['sleep', '60'], start_new_session=True)
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        self.assertEqual(self.agent._resolve_job_pid(child.pid, {child.pid}), child.pid)
        self.assertEqual(A.job_group(os.getpid(), {os.getpgrp()}, self.agent.proc), os.getpgrp())
        self.assertIsNone(self.agent._resolve_job_pid(child.pid, {os.getpgrp()}))
        self.assertIsNone(self.agent._resolve_job_pid(2 ** 22 + 1, {500}), 'there is no such process')
        self.assertTrue(A.group_alive(child.pid))
        child.kill()
        child.wait()
        self.assertFalse(A.group_alive(child.pid))


class SignalTests(NodeCase):
    """A PID can belong to another process by now. The agent knows its own by when they started and whose they are."""

    def setUp(self):
        super().setUp()
        self.signals = []
        self.patch(os, 'kill', lambda pid, sig: self.signals.append((pid, sig)))
        self.patch(os, 'killpg', lambda pid, sig: self.signals.append((-pid, sig)))

    def stop(self, sig=signal.SIGTERM):
        """Which processes and, with a minus sign, which groups get the signal."""
        self.signals.clear()
        self.agent._signal_job(self.job, sig)
        self.assertEqual({each for _, each in self.signals}, {sig} if self.signals else set())
        return sorted(pid for pid, _ in self.signals)

    def test_whoever_the_job_has_started_and_nobody_else(self):
        self.on(501, ppid=500, pgrp=500)
        self.on(502, ppid=501)                           # the first of a group of its own
        self.on(503, ppid=502, pgrp=502)
        self.on(504, pgrp=502)                           # its parent has ended
        self.on(505, pgrp=590, sid=500)
        self.on(506)                                     # seen before
        self.on(507)                                     # a PID that was seen before, but of another process
        self.on(1, ppid=0)                               # in a container it is ours
        self.job['desc_pids'] = {'506': 2000, '507': 1500, '508': 2000, '1': 2000}
        self.on(510, ppid=500, user=ROOT)                # started with sudo
        self.on(511, ppid=510)
        self.on(512, ppid=500, start_ticks=START - 1)    # the PID of its parent is that of the job now
        self.on(513, ppid=503, start_ticks=2 * START - 1)
        self.on(514, sid=500, start_ticks=START - 1)
        self.on(600, ppid=500)                           # the first process of another job
        self.on(601, ppid=600, pgrp=600)
        self.agent.jobs['other~1'] = dict(attempt='other~1', pid=600)
        self.on(700, ppid=500, pgrp=os.getpgrp())        # as the agent itself
        self.assertEqual(self.stop(), [-506, -502, -500, 502, 503, 504, 505, 506])
        self.assertEqual(sorted(self.job['desc_pids']), ['1', '501', '502', '503', '504', '505', '506', '507', '508'])

    def test_children_in_any_order(self):
        """Each has started the next one and has left its group. /proc can list them in any order."""
        for pid in range(501, 504):
            self.on(pid, ppid=pid - 1)
        names, before = os.listdir(self.proc), {500, 501, 502, 503}
        for reverse in (False, True):
            with self.subTest(reverse=reverse), mock.patch.object(A.os, 'listdir', return_value=sorted(names, reverse=reverse)):
                self.assertEqual(set(A.job_processes(500, START, proc=self.proc)), before)

    def test_the_first_process_has_ended(self):
        self.on(501, pgrp=500)
        self.on(502)
        self.job['desc_pids'] = {'502': 2000}
        self.end(500)
        self.assertEqual(self.stop(), [-502, -500, 502])
        self.end(501)
        self.assertEqual(self.stop(), [-502, 502], 'its group is empty')
        self.on(500, start_ticks=9000)
        self.on(503, pgrp=500)                           # seen before. So this is an old group, or the agent has read something halfway
        self.job['desc_pids']['503'] = 2000
        self.assertEqual(self.stop(), [-502, 502], 'another process has its PID now')
        self.end(503)
        del self.job['desc_pids']['503']
        self.job['pid_start_ticks'] = None
        self.end(500)
        self.on(503, pgrp=500)
        self.assertEqual(self.stop(), [-502, 502], 'a job of a version that did not note when it started')

    def test_not_the_process_of_somebody_else(self):
        self.users[500] = SOMEBODY
        self.assertEqual(self.stop(), [])

    def test_not_the_agent(self):
        for pid in (None, 0, 1, os.getpid(), os.getpgrp(), 600):
            with self.subTest(pid=pid):
                self.agent.jobs['other~1'] = dict(attempt='other~1', pid=600)
                self.job.update(pid=pid, desc_pids={})
                if pid:
                    self.on(pid, start_ticks=START)
                for self.agent.proc in (self.proc, str(self.root / 'nowhere')):        # a Mac has no /proc
                    self.assertEqual(self.stop(), [])

    def test_one_that_ends_while_the_agent_looks(self):
        self.on(501, ppid=500)
        self.on(502, ppid=500)
        find, gone = A.job_processes, mock.Mock(side_effect=ProcessLookupError)

        def found(*args):
            out = find(*args)
            self.on(501, start_ticks=9000)
            return out
        with mock.patch.object(A, 'job_processes', found):
            self.assertEqual(self.stop(), [-502, -500, 502])
        with mock.patch.multiple(os, kill=gone, killpg=gone):
            self.agent._signal_job(self.job, signal.SIGTERM)
        self.assertGreater(gone.call_count, 2)

    def test_on_a_mac(self):
        self.agent.proc = str(self.root / 'nowhere')
        self.assertEqual(self.stop(), [-500])

    def test_a_job_that_does_not_end(self):
        """It is killed 20 seconds after it was asked to end, once."""
        self.job['term_at'] = 100
        self.agent.jobs['new~1'] = dict(attempt='new~1', term_at=100)        # it has not started yet
        with mock.patch.object(A, 'group_alive', return_value=True) as alive:
            for now, expected in ((119, []), (120, [(-500, signal.SIGKILL)]), (125, [])):
                self.signals.clear()
                self.agent.kill_after_grace(now)
                self.assertEqual(self.signals, expected)
            del self.job['kill_at']
            alive.return_value = False
            self.agent.kill_after_grace(130)
        self.assertEqual(self.signals, [])


class StrayTests(NodeCase):
    """What jobs have left behind: processes that run on after the job has ended."""

    def setUp(self):
        super().setUp()
        self.killed = []
        # No thread, and no signal
        self.patch(A.threading, 'Thread', lambda target, args, daemon: SimpleNamespace(start=lambda: target(*args)))
        self.patch(A, 'kill_strays', lambda processes, grace, proc: self.killed.append(processes))
        self.patch(A, '_safe_log', lambda event: self.assertEqual(event['event'], 'STRAYS_KILLED'))

    def age(self, seconds):
        """When a process has started that is this old."""
        return int((self.machine.up - seconds) * HZ)

    def killed_by(self, method, *args):
        self.killed.clear()
        self.agent.emit.reset_mock()
        method(*args)
        return [sorted(processes.items()) for processes in self.killed]

    def test_after_a_job(self):
        self.on(501, ppid=500, pgrp=500)
        self.on(502, attempt='job~1')
        self.on(503, attempt='other~1')
        self.on(504, attempt='job~1', by='agent-of-another/checkpoints')
        self.on(505, attempt='job~1', user=SOMEBODY)
        self.on(os.getpid(), attempt='job~1')            # a job has started the agent
        self.on(600, attempt='job~1')                    # the first process of a job that this one has submitted
        self.agent.jobs['other~1'] = dict(attempt='other~1', pid=600)
        self.assertEqual(self.killed_by(self.agent.stop_what_is_left, self.job), [[(501, 2000), (502, 2000)]])
        self.agent.emit.assert_called_once_with('strays', attempt='job~1', pids=[501, 502], n=2)
        self.job['pid'] = None                           # the worker of an array between two items
        self.assertEqual(self.killed_by(self.agent.stop_what_is_left, self.job), [[(502, 2000)]])
        self.end(502)
        self.assertEqual(self.killed_by(self.agent.stop_what_is_left, self.job), [])
        self.agent.emit.assert_not_called()
        self.job['pid'] = 600                            # the other job has got its PID
        self.on(601, ppid=600, pgrp=600)
        self.assertEqual(self.killed_by(self.agent.stop_what_is_left, self.job), [])

    def test_of_jobs_from_before(self):
        self.agent.waiting['soon~1'] = {}
        for pid, attempt, seconds in ((501, 'job~1', 9000), (502, 'soon~1', 9000), (503, 'old~1', 601), (504, 'old~1', 599), (505, 'past~2', 9000)):
            self.on(pid, attempt=attempt, start_ticks=self.age(seconds))
        for pid in range(1000, 1030):
            self.on(pid, attempt='many~1', start_ticks=self.age(9000))
        self.on(500, attempt='old~1', start_ticks=self.age(9000))        # started by a job of the same agent
        killed = self.killed_by(self.agent.stop_strays, 600)
        self.assertEqual([[pid for pid, _ in each] for each in killed], [[503, 505, *range(1000, 1030)]])
        self.assertEqual([call.kwargs for call in self.agent.emit.call_args_list],
                         [dict(attempt='many~1', pids=list(range(1000, 1020)), n=30), dict(attempt='old~1', pids=[503], n=1), dict(attempt='past~2', pids=[505], n=1)])

    def test_if_the_agent_should_leave_them_alone(self):
        self.on(501, ppid=500, attempt='old~1', start_ticks=self.age(9000))
        for config, expected in (({}, 1), (dict(reap_strays=True), 1), (dict(reap_strays=False), 0), (dict(exec_wrapper='ssh box'), 0)):
            with self.subTest(config=config):
                self.agent.cfg = config
                self.assertEqual(len(self.killed_by(self.agent.stop_strays, 600)), expected)
                self.assertEqual(len(self.killed_by(self.agent.stop_what_is_left, self.job)), expected)

    def test_on_a_mac(self):
        self.agent.proc = str(self.root / 'nowhere')
        self.assertEqual(self.killed_by(self.agent.stop_strays, 0), [])


class KillTests(NodeCase):
    def test_those_that_do_not_end_when_they_are_asked_to(self):
        for pid, ticks in ((1, START), (2, START), (3, 9000), (4, START)):        # of 3, the PID has gone to another process since
            self.on(pid, start_ticks=ticks)
        self.on(5, start_ticks=START, state='Z')                                  # it has ended, and its parent has not asked how
        self.on(6, start_ticks=START, user=SOMEBODY)
        signals, clock = [], [0.0]

        def kill(pid, sig):
            signals.append((clock[0], pid, sig))
            if pid == 1:
                self.end(1)
                raise ProcessLookupError

        def sleep(seconds):
            clock[0] += seconds
            if clock[0] == 3:
                self.end(4)
        with mock.patch.object(os, 'kill', kill), mock.patch.multiple(A.time, sleep=sleep, time=lambda: clock[0]):
            A.kill_strays(dict.fromkeys(range(1, 8), START), 10.0, self.proc)
            self.assertEqual(signals, [(0, 1, signal.SIGTERM), (0, 2, signal.SIGTERM), (0, 4, signal.SIGTERM), (10, 2, signal.SIGKILL)])
            signals.clear()
            clock[0] = 0.0
            self.on(4, start_ticks=START)
            A.kill_strays({4: START}, 10.0, self.proc)
        self.assertEqual((signals, clock), ([(0, 4, signal.SIGTERM)], [3]), 'it does not wait any longer than they need')


class UseTests(NodeCase):
    def use(self, *leaders):
        return {pid: (round(use.gib, 3), use.ticks, use.hanging, use.wchan) for pid, use in A.measure_jobs(leaders, self.proc).items()}

    def setUp(self):
        super().setUp()
        os.symlink('500', Path(self.proc, 'self'))
        names = os.listdir
        self.patch(os, 'listdir', lambda path: sorted(names(path)))

    def test_all_processes_of_a_job_together(self):
        self.on(500, start_ticks=START, utime_ticks=100, stime_ticks=20, mib=512)
        self.on(501, ppid=500, utime_ticks=3, mib=1024)
        self.on(502, sid=500, utime_ticks=4, mib=256, user=ROOT)
        self.on(503, utime_ticks=1000, mib=8192)                          # of nobody
        self.on(600, mib=128)
        self.on(601, ppid=600)                                            # its memory cannot be read
        stat = Path(self.proc, '501/stat')
        stat.write_text(stat.read_text().replace(' 3 0 0 0 ', ' 3 0 7 5 '))         # its children that have ended needed 12
        self.assertEqual(self.use(500, 600, 700), {500: (1.75, 139, [], ''), 600: (0.125, 0, [], ''), 700: (0.0, 0, [], '')})
        self.assertEqual(self.use(), {})

    def test_one_that_hangs_in_the_kernel(self):
        """Linux could let whoever reads its memory wait too."""
        self.on(501, ppid=500, state='D', mib=512, wchan='0')
        self.on(502, ppid=500, state='D', mib=512, wchan='rpc_wait_bit_killable')
        self.on(503, ppid=500, state='D', mib=512, wchan='io_schedule')
        self.on(504, ppid=500, mib=1024)
        self.assertEqual(self.use(500), {500: (1.0, 0, [501, 502, 503], 'rpc_wait_bit_killable')})

    def test_memory_that_linux_can_take_back(self):
        """Pages of files count for less: a job that maps a large dataset does not need all of it in memory."""
        file = self.root / 'smaps_rollup'
        for text, kib in (('Pss: 900 kB\nPss_Anon: 100 kB\nPss_File: 400 kB\nPss_Shmem: 30 kB\n', 100 + 30 + 0.3 * 400), ('Rss: 950 kB\nPss: 900 kB\n', 900), ('Rss: 950 kB\n', 0)):
            file.write_text(text)
            self.assertAlmostEqual(A._pss_charge_kb(file), kib)

    def test_on_a_mac(self):
        """`ps` knows the memory, and prints an address in place of the session."""
        answer = '  500 0 1048576\n  500 ffe01 1048576\n  600 524288\n  700 500 262144\n  800 ffe02 99\n  801 99\nnonsense\n  600 0 x\n'
        self.agent.proc = self.proc = str(self.root / 'nowhere')
        with mock.patch.object(A.subprocess, 'run', return_value=SimpleNamespace(stdout=answer)):
            self.assertEqual(self.use(500, 600), {500: (2.25, None, [], ''), 600: (0.5, None, [], '')})
        with mock.patch.object(A.subprocess, 'run', side_effect=AssertionError('there is no job to ask about')):
            self.assertEqual(self.use(), {})


class StatTests(NodeCase):
    def test_a_name_can_contain_anything(self):
        self.on(501, ppid=500, comm='a) R 1 (b', state='S', utime_ticks=5, stime_ticks=6)
        self.assertEqual(A.process_stat(501, self.proc), A.ProcessStat('a) R 1 (b', 'S', 500, 501, 501, 11, 0, 2000))
        Path(self.proc, '501/stat').write_text('501 (cut off')
        self.assertIsNone(A.process_stat(501, self.proc))
        self.assertIsNone(A.process_stat(777, self.proc))
