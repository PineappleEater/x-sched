"""Copies between nodes that were interrupted go on where they stopped."""
import gzip
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from support.home import new_folder
from support.relay import FakeSSH

from x_sched.kernel import relay_drive, resumable_transfer
from x_sched.kernel.relay import Relay


class Base(unittest.TestCase):
    def setUp(self):
        td = new_folder(self)
        self.td = td
        self.dirs = {}
        for node in ('a', 'b'):
            work = Path(self.td) / node / 'work'
            work.mkdir(parents=True)
            self.dirs['pool:' + node] = {'work': str(work)}

    def make(self, direct=None, **kwargs):
        direct = {'pool:a->pool:b': dict(client='dst', target='fixture@node-a', key='fixture-key')} if direct is None else direct
        rc = dict(inline=True, pool_dirs=self.dirs, direct=direct, **kwargs)
        cfg = dict(pools={p: dict(ssh=p[5:]) for p in self.dirs}, relay=rc)
        return Relay(cfg, runner=FakeSSH())

    def sha(self, pool, rels):
        return self.rl.measure(pool, [('k', 'work', rels)])['k']['sha']

    def job(self, src, dst, rels, sha, **kwargs):
        return dict(kind='copy', key=('copy', rels[0], dst), aid=rels[0], src=src, dst=dst,
                    root='work', rels=rels, sha=sha, **kwargs)


class LinkedProject(Base):
    def test_results_reach_a_project_behind_a_link(self):
        """On the machine that submits a job, its directory in the workspace is a link to the project. macOS tar does not follow it."""
        source, target = (Path(self.dirs['pool:' + node]['work']) for node in 'ab')
        project = Path(self.td, 'project')
        (project / 'out').mkdir(parents=True)
        (project / 'out' / 'old.txt').write_text('mine')
        (target / 'p').mkdir()
        (target / 'p' / 'a').symlink_to(str(project) + '/.')
        rels = ['p/a/out/x', 'p/a/log.txt']
        for add_only, size in ((False, 0), (True, 0), (False, 2 ** 20)):
            for name, text in (('p/a/out/x/1.txt', f'{add_only}{size}' + 'x' * size), ('p/a/log.txt', f'{size}')):
                (source / name).parent.mkdir(parents=True, exist_ok=True)
                (source / name).write_text(text)
            for direct in (None, {}):
                with self.subTest(add_only=add_only, size=size, direct=direct):
                    self.rl = self.make(direct)
                    got = self.rl.do_copy(self.job('pool:a', 'pool:b', rels, self.sha('pool:a', rels), add_only=add_only, bytes=size))
                    self.assertTrue(got['ok'], got)
                    self.assertEqual((project / 'out' / 'x' / '1.txt').read_text(), (source / rels[0] / '1.txt').read_text())
                    shutil.rmtree(project / 'out' / 'x')
                    (project / 'log.txt').unlink()
        self.assertEqual((project / 'out' / 'old.txt').read_text(), 'mine')
        self.assertTrue((target / 'p' / 'a').is_symlink())
        self.assertEqual(sorted(p.name for p in target.iterdir()), ['p'])


class CutOnceRunner(FakeSSH):
    def __init__(self, cut_command):
        super().__init__()
        self.cut_command = cut_command
        self.streams = []

    def pipe(self, src_argv, dst_argv, bps, timeout, src_input=None, dst_input_prefix=None, env=None):
        source = subprocess.run(['bash', '-c', src_argv[2]], input=src_input.encode() if src_input else None,
                                capture_output=True, timeout=timeout)
        if source.returncode:
            return source.returncode, 0, 0, source.stderr.decode()
        data = source.stdout
        cut = self.cut_command in src_argv[2] and not self.streams
        if self.cut_command in src_argv[2]:
            self.streams.append((src_argv[2], len(data)))
        if cut:
            data = data[:len(data) // 2]
        sink = subprocess.run(['bash', '-c', dst_argv[2]], input=data, capture_output=True, timeout=timeout)
        return sink.returncode or (1 if cut else 0), len(data), 0, 'simulated disconnect' if cut else sink.stderr.decode()


class ResumableRelay(Base):
    def test_disconnect_resumes_from_destination_offset(self):
        self.rl = self.make(direct={})
        runner = self.rl.runner = CutOnceRunner('tail -c +')
        rel = 'binary-fixture'
        payload = os.urandom((2 ** 20) + 17)
        (Path(self.dirs['pool:a']['work']) / rel).write_bytes(payload)
        target = Path(self.dirs['pool:b']['work']) / rel
        sha = self.sha('pool:a', [rel])
        job = self.job('pool:a', 'pool:b', [rel], sha, bytes=len(payload))
        first = self.rl.do_copy(job)
        self.assertIn('simulated disconnect', first['err'])
        self.assertFalse(target.exists())
        second = self.rl.do_copy(job)
        self.assertTrue(second['ok'], second)
        self.assertEqual(target.read_bytes(), payload)
        self.assertIn(f'tail -c +{first["bytes"] + 1} ', runner.streams[1][0])
        self.assertEqual(first['bytes'] + second['bytes'], runner.streams[0][1])
        self.assertTrue(self.rl.do_copy(job)['skipped'])

    def test_measured_host_link_overrides_pool_and_keeps_private_copy_direct(self):
        stats = Path(self.td) / 'stats.json'
        stats.write_text(json.dumps({'links': {'a->b': {'mb_per_s_p50': .2, 'n_done': 5},
                                               'pool:a->pool:b': {'mb_per_s_p50': 80, 'n_done': 5}}}))
        self.rl = self.make(runstats_file=str(stats))
        job = self.job('pool:a', 'pool:b', ['result'], '', bytes=2 ** 20)
        self.rl.drive_hub = True
        with patch.object(self.rl, 'drive_cfg', return_value={'local': True}):
            self.assertIsNone(self.rl.job_route(job))
            for other in (dict(no_drive=True), dict(bytes=2 ** 20 - 1)):
                self.assertEqual(self.rl.job_route(dict(job, **other))[0], 'direct', other)
            stats.write_text(json.dumps({'links': {'a->b': {'mb_per_s_p50': 80, 'n_done': 5}}}))
            read = self.rl._link_stats[0]
            for later, direct in ((59, False), (60, True)):
                with patch.object(self.rl, 'clock', return_value=read + later):
                    self.assertEqual(self.rl.job_route(job) is not None, direct, 'the file is read once a minute')

    def test_what_counts_as_a_slow_link(self):
        for slow, row in ((True, dict(mb_per_s_p50=.49)), (False, dict(mb_per_s_p50=.5)),
                          (True, dict(mb_per_s_p50=80, timeout_mb_per_s_max=.1)), (False, dict(mb_per_s_p50=80, relay_ewma_mb_per_s=.1)), (True, dict(relay_ewma_mb_per_s=.1)),
                          (True, dict(mb_per_s_p50=80, n_done=1, n_failed=2, fail_rate=.5)), (False, dict(mb_per_s_p50=80, n_done=2, n_failed=2, fail_rate=.49)),
                          (False, dict(mb_per_s_p50=80, n_failed=2, fail_rate=1)), (True, dict(n_failed=3, fail_rate=1)), (False, dict(n_done=3))):
            with self.subTest(row):
                self.assertEqual(resumable_transfer.slow_link({'a->b': row}, 'a->b'), slow)
        few, slow = dict(n_failed=2, fail_rate=1), dict(mb_per_s_p50=.1)
        links = {'a->b': few, 'pool:a->pool:b': slow, 'fast': dict(n_done=3)}
        self.assertEqual([resumable_transfer.slow_link(links, *names) for names in (('a->b', 'pool:a->pool:b'), ('fast', 'pool:a->pool:b'), ('new',))], [True, False, False])

    @unittest.skipUnless(shutil.which('rclone'), 'rclone is required for the local Drive backend')
    def test_drive_download_resumes_without_reupload(self):
        self.rl = self.make(direct={})
        runner = self.rl.runner = CutOnceRunner('cat --offset')
        self._local_drive()
        payload = b'data fixture' * 10017
        packed, part = Path(self.td) / 'packed', Path(self.td) / 'download.part'
        packed.write_bytes(payload)
        args = ('pool:a', 'pool:b', 'a', 'b', shlex.quote(str(packed)), shlex.quote(str(part)),
                hashlib.sha256(payload).hexdigest(), len(payload))
        with patch.object(relay_drive, 'DRIVE_SEGMENT_BYTES', 32768):
            rc, n, _, err = self.rl._resume_via_drive(*args)
            self.assertEqual(rc, 1, err)
            packed.unlink()  # no second upload can succeed after the source is gone
            rc2, n2, _, err = self.rl._resume_via_drive(*args)
        self.assertEqual(rc2, 0, err)
        self.assertEqual(n + n2, len(payload))
        self.assertEqual(part.read_bytes(), payload)
        self.assertIn(f'--offset {n % 32768}', runner.streams[1][0])
        self.assertIn('/000001', runner.streams[1][0])

    @unittest.skipUnless(shutil.which('rclone'), 'rclone is required for the local Drive backend')
    def test_unhealthy_destination_drive_resumes_through_hub(self):
        self.rl = self.make(direct={})
        self._local_drive()
        payload = b'a synthetic fixture' * 1000
        packed, part = Path(self.td) / 'packed', Path(self.td) / 'download.part'
        packed.write_bytes(payload)
        self.rl.drive['dst']['pool:b'] = dict(rclone='fake-rclone', conf='unused')
        self.rl.runner = runner = CutOnceRunner('no intentional interruption')
        original_run = runner.run

        def run(argv, **kwargs):
            if argv[1] == 'b' and 'fake-rclone' in argv[2]:
                part.write_bytes(payload[:127])
                return 1, '', 'oauth2: token expired'
            return original_run(argv, **kwargs)

        with patch.object(runner, 'run', side_effect=run):
            rc, n, _, err = self.rl._resume_via_drive(
                'pool:a', 'pool:b', 'a', 'b', shlex.quote(str(packed)), shlex.quote(str(part)),
                hashlib.sha256(payload).hexdigest(), len(payload),
            )
        self.assertEqual(rc, 0, err)
        self.assertFalse(self.rl._remote_drive_healthy('pool:b'))
        self.assertEqual(n, len(payload) - 127)
        self.assertEqual(part.read_bytes(), payload)

    @unittest.skipUnless(shutil.which('rclone'), 'rclone is required for the local Drive backend')
    def test_drive_archive_matches_content_across_gzip_header_timestamps(self):
        self.rl = self.make(direct={})
        self._local_drive()
        payload = b'deterministic data'
        rel = 'result.dat'
        (Path(self.dirs['pool:a']['work']) / rel).write_bytes(payload)
        sha = self.sha('pool:a', [rel])
        job = dict(src='pool:a', rels=[rel], drive_dir='lab/synthetic/run', sha=sha, bytes=len(payload))
        with patch.object(self.rl, 'codec_of', return_value='gzip'):
            original = self.rl.do_drive_push(job)
        self.assertTrue(original['ok'], original)
        remote = Path(self.td) / original['path']
        unpacked = gzip.decompress(remote.read_bytes())
        recompressed = gzip.compress(unpacked, mtime=1700000000)
        self.assertNotEqual(remote.read_bytes(), recompressed)
        remote.write_bytes(recompressed)
        repeated = self.rl.do_drive_push(job)
        self.assertTrue(repeated.get('skipped'), repeated)
        self.assertEqual(remote.read_bytes(), recompressed)

    def _local_drive(self):
        config = Path(self.td) / 'rclone.conf'
        config.write_text('[fixture]\ntype = alias\nremote = ' + self.td + '\n')
        self.rl.drive.update(remote='fixture', folder='lab', rclone=shutil.which('rclone'), conf=str(config))
