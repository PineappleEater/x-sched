"""Shared storage that is slow or hangs: when a node stops to start jobs, and what its neighbours do."""
import errno
import json
import os
import threading
import unittest
from pathlib import Path
from unittest import mock

from support.agents import new_agent
from support.home import new_folder
from support.hubs import new_hub

from x_sched.kernel import agent as A

NOW = 1_800_000_000.0


class FindTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(new_folder(self)).resolve()
        for name in ('nas/work', 'nas/data', 'ssd/work', 'a b/work', 'later'):
            (self.folder / name).mkdir(parents=True)
        mounts = [('/dev/nvme0', '/', 'ext4'), ('/dev/nvme1', self.folder / 'ssd', 'ext4'), ('nas:/x', self.folder / 'nas', 'nfs'), ('systemd-1', self.folder / 'nas', 'autofs'),
                  ('systemd-1', self.folder / 'later', 'autofs'), ('fs', str(self.folder / 'a b').replace(' ', '\\040'), 'lustre')]
        self.mounts = self.folder / 'mounts'
        self.mounts.write_text(''.join(f'{device} {where} {kind} rw 0 0\n' for device, where, kind in mounts) + '\nnonsense\n')

    def paths(self, *names):
        found = A.network_paths([str(self.folder / name) for name in names], self.mounts)
        return [str(Path(path).relative_to(self.folder)) for path in found]

    def test_what_is_on_network_storage(self):
        self.assertEqual(self.paths('ssd/work', 'nas/work', 'nas/data', 'a b/work', 'later', 'nowhere'), ['nas/work', 'a b/work'], 'one directory for each mount')
        self.assertEqual(self.paths('nas'), ['nas'])
        self.mounts.write_text('server:/home / nfs4 rw 0 0\n')
        self.assertEqual(self.paths('ssd/work'), ['ssd/work'], 'a node that has nothing of its own')
        self.assertEqual(A.network_paths([None, ''], self.mounts), [])
        self.assertEqual(A.network_paths([self.folder], self.folder / 'no-such-file'), [], 'a Mac has no /proc/mounts')

    def test_what_a_node_measures(self):
        agent, find = new_agent(self.folder / 'agent', work=str(self.folder / 'nas/work')), A.network_paths
        with mock.patch.object(A, 'network_paths', lambda paths: find(paths, self.mounts)), mock.patch.dict(os.environ, DATA=str(self.folder)):
            for config, names in (({}, ['nas/work']), (dict(env=dict(XP_DATA='$DATA/a b/work')), ['nas/work', 'a b/work']), (dict(io_probe=True), ['nas/work']),
                                  (dict(io_probe=[str(self.folder / 'ssd')]), ['ssd']), (dict(io_probe=dict(paths=['$x', '', '$x'], path='/y')), ['$x', '/y']),
                                  (dict(io_probe=dict(timeout_s=9)), ['nas/work'])):
                with self.subTest(config=config):
                    agent.cfg = config
                    self.assertEqual(agent._storage_paths(), [name if name[0] in '$/' else str(self.folder / name) for name in names])
            agent.cfg, stat = {}, os.stat
            for broken in (errno.ESTALE, errno.EIO, errno.ENOTCONN, errno.EACCES):
                def no_answer(path, *args, **more):
                    if str(path).startswith(agent.work):
                        raise OSError(broken, os.strerror(broken), path)
                    return stat(path, *args, **more)
                with self.subTest(errno.errorcode[broken]), mock.patch.object(os, 'stat', no_answer), mock.patch.object(A, 'print', create=True):
                    agent.probe_storage(NOW)
                    self.assertEqual((agent.io_health['path'], agent.io_health['paused']), (agent.work, True))
                agent.io_health = None
            agent.work = str(self.folder / 'nas/gone')
            self.assertEqual(agent._storage_paths(), [], 'a job makes the workspace again')


class MeasureTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(new_folder(self))
        self.read, opened = [], os.open         # the names of the files that it reads
        patch = mock.patch.object(os, 'open', lambda path, *args, **more: self.read.append(Path(path).name) or opened(path, *args, **more))
        patch.start()
        self.addCleanup(patch.stop)

    def test_with_files_of_its_own(self):
        for _ in range(2):
            self.assertGreater(A.read_mb_s(self.folder, 'node a/1', 2**20 + 5), 0)
            self.assertGreaterEqual(A.small_files_ms(self.folder, 'n1', 5), 0)
        self.assertEqual(self.read, ['.xk_io_probe.node_a_1.bin', *(f'f0{i}.bin' for i in range(5))] * 2)
        sizes = {str(file.relative_to(self.folder)): file.stat().st_size for file in self.folder.rglob('*') if file.is_file()}
        self.assertEqual(sizes, {'.xk_io_probe.node_a_1.bin': 2**20 + 5, **{f'.xk_io_meta.n1/f0{i}.bin': 4096 for i in range(5)}})

    def test_where_it_may_not_write(self):
        """It reads what is there. Without a file of a MiB it cannot tell how fast that is."""
        (self.folder / 'small').write_bytes(b'x')
        with mock.patch.object(A, 'open', side_effect=PermissionError('read only'), create=True):
            with self.assertRaises(PermissionError):
                A.read_mb_s(self.folder, 'n1', 2**21)
            A.small_files_ms(self.folder, 'n1', 16)
            (self.folder / 'large').write_bytes(bytes(2**20))
            self.assertGreater(A.read_mb_s(self.folder, 'n1', 2**21), 0)
        self.assertEqual(self.read, ['small', 'large'])
        with self.assertRaises(FileNotFoundError):
            A.read_mb_s(self.folder / 'nowhere', 'n1', 2**20)


class PauseTests(unittest.TestCase):
    """When a node starts no more jobs. The speeds are made up: MB/s, and ms for a few small files."""

    def setUp(self):
        self.agent = new_agent(new_folder(self), io_probe=['/nas'])
        self.events = []
        for name, new in (('print', lambda text, **more: self.events.append(json.loads(text))), ('read_mb_s', lambda path, host, size: self.speed(path)), ('small_files_ms', lambda path, host, count: self.ms(path))):
            patch = mock.patch.object(A, name, new, create=True)
            patch.start()
            self.addCleanup(patch.stop)

    def measure(self, mb_s, ms=50.0):
        """Each can be a number, an error, or {path: number}."""
        def answer(value, path):
            value = value[path] if isinstance(value, dict) else value
            if isinstance(value, Exception):
                raise value
            return value
        self.speed, self.ms = (lambda path: answer(mb_s, path)), (lambda path: answer(ms, path))
        self.agent.probe_storage(NOW)
        return self.agent.io_health

    def states(self, *measurements):
        return [self.measure(*(each if isinstance(each, tuple) else (each,)))['status'] for each in measurements]

    def test_slow_twice_in_a_row(self):
        self.assertEqual(self.states(11.9, 12.0, 30.0, 11.9, 11.9), ['degraded', 'ok', 'ok', 'degraded', 'IO_DEGRADED'])
        self.assertEqual(self.agent.pause_reason(), 'slow_storage:/nas is on shared storage that is too slow at the moment (read 11.9 MB/s < 12 MB/s)')
        self.assertEqual(self.states(30.0), ['IO_DEGRADED'])
        self.assertIn('until now', self.agent.pause_reason())
        self.assertEqual(self.states(11.9, 12.0, 14.0), ['IO_DEGRADED', 'IO_DEGRADED', 'ok'], 'and good again twice in a row')
        self.assertEqual(self.agent.pause_reason(), '')
        self.assertEqual([event['event'] for event in self.events], ['NAS_IO_STALL', 'NAS_IO_RECOVERED'])

    def test_up_and_down(self):
        """19.9 MB/s is not slow, but not good enough to forget that it was slow before."""
        self.assertEqual(self.states(11.0, 19.9, 11.0), ['degraded', 'ok', 'IO_DEGRADED'])

    def test_it_hardly_works(self):
        for measurement, why in ((1.9, 'read 1.9 MB/s < 12 MB/s'), ((50.0, 2000.0), 'meta 2000.0 ms > 800 ms'), ((50.0, OSError('gone')), 'OSError: gone'), ((5.0, 900.0), None)):
            with self.subTest(measurement=measurement):
                self.agent.io_health = None
                found = self.measure(*(measurement if isinstance(measurement, tuple) else (measurement,)))
                self.assertEqual((found['paused'], found['stalled']), (why is not None,) * 2)
                self.assertEqual(found['err'], why or 'read 5.0 MB/s < 12 MB/s; meta 900.0 ms > 800 ms')

    def test_small_files_have_to_get_fast_again(self):
        self.assertEqual(self.states((50.0, 2400.0), (60.0, 401.0), (60.0, 400.0), (60.0, 90.0)), ['IO_DEGRADED', 'IO_DEGRADED', 'IO_DEGRADED', 'ok'])
        self.assertEqual(self.states((60.0, 801.0), (60.0, 500.0), (60.0, 801.0)), ['degraded', 'ok', 'IO_DEGRADED'])

    def test_own_limits(self):
        self.agent.cfg['io_probe'] = dict(paths=['/nas'], min_mb_s=100, stall_mb_s=50, resume_mb_s=101, pause_rounds=1, resume_rounds=1, meta_files=0)
        self.assertEqual(self.states(99.0, 100.0), ['IO_DEGRADED', 'ok'])
        self.assertIsNone(self.agent.io_health['meta_ms'])
        self.assertTrue(self.measure(49.0)['stalled'])

    def test_the_slowest_of_several_directories(self):
        self.agent.cfg['io_probe'] = ['/a', '/b', '/c']
        for mb_s, ms, expected in (({'/a': 50, '/b': 20, '/c': 30}, {'/a': 1, '/b': 2, '/c': 1}, ('/b', 20, 2)), ({'/a': 50, '/b': 60, '/c': 30}, {'/a': 1, '/b': 900, '/c': 1}, ('/c', 30, 900)),
                                   ({'/a': 50, '/b': 50, '/c': 50}, {'/a': 1, '/b': 900, '/c': 2}, ('/b', 50, 900)), ({'/a': 50, '/b': OSError('x'), '/c': 1}, 3, ('/b', 0.0, 3)),
                                   ({'/a': 5, '/b': 50, '/c': 50}, {'/a': 1, '/b': 900, '/c': 2}, ('/a', 5, 900))):
            found = self.measure(mb_s, ms)
            self.assertEqual((found['path'], found['mb_s'], found['meta_ms']), expected)

    def test_it_hangs(self):
        """The agent waits for it only so long, and says where it is."""
        self.agent.cfg['io_probe'] = dict(paths=['/a', '/b'], timeout_s=0.1)
        go_on, asked = threading.Event(), []

        def hang(path):
            asked.append(path)
            if path == '/b':
                go_on.wait(20)
            return 50.0
        self.speed, self.ms = hang, lambda path: 1.0
        for _ in range(2):
            self.agent.probe_storage(NOW)
            found = self.agent.io_health
            self.assertEqual((found['paused'], found['path'], found['mb_s'], found['err']), (True, '/b', 0.0, 'no answer within 0.1 s'))
        self.assertEqual(asked, ['/a', '/b'], 'no second one while the first hangs')
        go_on.set()
        self.agent._probe_thread.thread.join(20)
        self.assertEqual(self.states(50.0, 50.0), ['IO_DEGRADED', 'ok'])

    def test_nothing_to_measure(self):
        for config in (False, dict(enabled=False, paths=['/nas'])):
            self.agent.cfg['io_probe'] = config
            self.assertIsNone(self.measure(1.0))
        self.agent.cfg['io_probe'] = None
        with mock.patch.object(A, 'network_paths', return_value=[]):
            self.assertIsNone(self.measure(1.0))


class NeighbourTests(unittest.TestCase):
    def test_nodes_with_the_same_storage_pause_too(self):
        hub = new_hub(new_folder(self), pools_of_host={})
        alerts = []
        hub.alert_line = lambda line, text, **more: alerts.append(text)

        def report(node, shared, **more):
            beat = dict(pool='pool:' + node, shared_pools=shared, cpu=16, ram_gib=128, paused=False, cards={'0': dict(tier='80g', limit_gib=78.0, state='up')})
            hub.op_poll({'host': node, 'hb': {**beat, **more}}, NOW)
        slow = dict(ok=False, paused=True, stalled=True, mb_s=0.3, meta_ms=2965.0, min_mb_s=12.0, resume_mb_s=20.0, meta_resume_ms=400.0, resume_rounds=2, path='/nas', err='timeout', ts=NOW)
        report('a', ['pool:nas'], paused=True, io_health=slow)
        report('b', ['pool:nas'])
        report('c', [])
        self.assertEqual({name: node.paused for name, node in hub.build_snapshot(NOW).hosts.items()}, {'a': True, 'b': True, 'c': False})
        text, = alerts
        self.assertIn('2 consecutive rounds >= 12 MB/s and meta <= 400ms', text)
        report('a', ['pool:nas'], io_health=dict(slow, ok=True, paused=False))
        self.assertEqual({name: node.paused for name, node in hub.build_snapshot(NOW).hosts.items()}, {'a': False, 'b': False, 'c': False})
