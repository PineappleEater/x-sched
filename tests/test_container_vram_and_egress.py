"""Regression tests for container GPU busy sampling, shared-card VRAM attribution,
measured_estimates_exempt propagation, and large-file remote upload routing."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'x_sched', 'kernel'))
sys.path.insert(0, os.path.join(ROOT, 'x_sched', 'gates'))

import agent as A  # noqa: E402
import gpu_idle_guard as G  # noqa: E402
import hub as H  # noqa: E402
import relay as R  # noqa: E402
import runstats as RS  # noqa: E402
import schema  # noqa: E402


class ContainerVramAndEgressTests(unittest.TestCase):
    def test_stale_pre_cuda_solo_window_emits_unknown_not_zero(self):
        ag = A.Agent.__new__(A.Agent)
        j = {
            'cpu_granted': 16.0,
            'cuda_procs': 1,
            'rcpt': {
                'pids_foreign': True,
                'n': 200, 'busy_sum': 0.0, 'first': 1000.0, 'last': 2038.0,
                'sample_gap_s': 5.0, 'min': (3, 120),
                'busy_tail': [0.0] * 60,
                'cuda_active_ts': 2100.0,
                'card_n': 4800, 'card_util_sum': 4377.6, 'card_first': 1000.0, 'card_last': 25026.0,
                'card_jobs': 3, 'card_tail': [1.0] * 60,
                'vram_peak': 16.2,
                'cpu_n': 4800, 'cpu_sum': 5328.0, 'cpu_first': 1000.0, 'cpu_last': 25026.0,
            },
        }
        rcpt = ag.receipt(j, final=True)
        self.assertNotIn('gpu_busy_ratio', rcpt)
        self.assertNotIn('recent_gpu_busy_p50', rcpt)
        self.assertEqual(rcpt['gpu_busy_status'], 'unknown_foreign_pid')
        a = {'state': 'running', 'task': 'train-s3-f0', 'started_ts': 1000.0, 'receipt': rcpt}
        t = {'id': 'train-s3-f0', 'gpu_gib': 16.0, 'line': 'line-a'}
        self.assertIsNone(G.classify(a, t, 25026.0))

    def test_shared_container_ext_known_and_torch_mem_attribution(self):
        with tempfile.TemporaryDirectory() as td:
            ag = A.Agent.__new__(A.Agent)
            ag.cfg = {'device_pids_foreign': True, 'slot_mode': 'shared', 'root': td, 'receipt_warmup_s': 0}
            ag.lock = mock.MagicMock()
            ag.path = lambda *parts: os.path.join(td, *parts)
            for sub in ('peaks', 'progress', 'logs', 'memory'):
                os.makedirs(os.path.join(td, sub), exist_ok=True)
            ag.jobs = {'j1': {'name': 'model-32b', 'pid': 12345, 'gpu': '0', 't0': 100.0, 'rcpt': {}, 'cpu_granted': 8.0}}
            ag.gpu_state = lambda: {'0': {'used': 58.0, 'util': 95.0, 'temp': 60.0, 'ext': None,
                                          'ext_known': 37.0, 'pids_foreign': True, 'card_own_procs': 1}}
            ag._refresh_vram_caps = lambda: None
            ag._share_util_mean = lambda *a, **kw: None
            ag._share_ext_peak = lambda *a, **kw: None
            ag._sample_startup_activity = lambda *a, **kw: None
            ag.sample_rate = lambda *a, **kw: None
            ag.checkpoint_ts = lambda *a, **kw: None
            ag.torch_mem = lambda name, now: (None, None)
            ag._torch_cuda_procs = lambda name, now: None
            with mock.patch.object(A, 'group_mem_gib', return_value={12345: 2.0}):
                ag.sample(200.0)
            r = ag.jobs['j1']['rcpt']
            self.assertIsNone(r.get('vram_peak'))
            self.assertTrue(r.get('vram_unattributed'))
            self.assertEqual(r.get('n', 0), 0)

            ag.torch_mem = lambda name, now: (20.5, 20.8)
            with mock.patch.object(A, 'group_mem_gib', return_value={12345: 2.0}):
                ag.sample(210.0)
            self.assertAlmostEqual(r['vram_peak'], 20.8, places=2)
            self.assertNotIn('vram_unattributed', r)

    def test_measured_estimates_exempt_and_coarse_vram_guards(self):
        script = "#!/usr/bin/env bash\n# gpu_gib=22\n# measured_estimates_exempt=1\necho ok\n"
        t = schema.task_from_header('bench-32b-rep2', script, schema.header(script), 1000.0)
        self.assertEqual(t.hdr.get('measured_estimates_exempt'), '1')
        hub = H.Hub.__new__(H.Hub)
        hub.log = mock.Mock()
        hub.cfg = {}
        entry = {'dur_s': {'p50': 3600}, 'vram_gib': {'p95': 37.0, 'n': 9}}
        t.hdr['_measured_vram'] = True
        self.assertEqual(hub._measured_estimates(t, t.req, entry, adjust_vram=True)[1].vram, 22.0)

        t2 = schema.Task(id='bench-32b-rep3', line='l', script='', family='bench-32b',
                         est_s=3600, req=schema.Req(22.0), hdr={'_measured_vram': True})
        self.assertEqual(hub._measured_estimates(t2, t2.req, entry, adjust_vram=True)[1].vram, 22.0)

        t3 = schema.Task(id='bench-32b-rep4', line='l', script='', family='bench-32b',
                         est_s=3600, req=schema.Req(18.0), hdr={'_measured_vram': True})
        self.assertEqual(hub._measured_estimates(t3, t3.req, entry, adjust_vram=True, from_coarse=True)[1].vram, 18.0)
        self.assertAlmostEqual(hub._measured_estimates(t3, t3.req, entry, adjust_vram=True, from_coarse=False)[1].vram, 44.4, places=1)

        att = RS.compact_attempt({'id': 'a~1', 'task': 'bench-32b', 'state': 'done', 'started_ts': 100.0, 'finished_ts': 200.0,
                                  'receipt': {'vram_peak_gib': 58.0, 'vram_unattributed': True, 'n_avg': 3.2}})
        self.assertIsNone(att['vram'])
        self.assertAlmostEqual(att['n_avg'], 3.2, places=2)

    def test_relay_direct_upload_max_bytes_falls_back_to_hub_pipe(self):
        rcfg = {'drive_hub': True, 'drive_ephemeral': {'pool:edge': {'rclone': 'rclone', 'conf': '/tmp/eph.conf', 'direct_upload_max_bytes': 2 * 1024 ** 3}}}
        rel = R.Relay.__new__(R.Relay)
        rel.rc = rcfg
        rel.eph = rcfg['drive_ephemeral']
        rel.drive_hub = True
        rel.drive = {'rclone': 'rclone', 'conf': '/tmp/local.conf', 'remote': 'remote'}
        rel.pools = {'pool:edge': {'ssh': 'edge'}}
        rel.local_pools = set()
        rel._drive_disabled_until = {}
        rel.clock = lambda: 1000.0
        rel.timeout_s = 600
        rel.on_drive_rate_limit = None
        rel.codec_of = lambda p: 'zstd'
        rel._local_drive_env = lambda: {}
        rel.reachable = lambda p: True
        rel._remote_drive_healthy = lambda p: True
        rel._eph_push = mock.Mock(return_value=True)
        rel.runner = mock.MagicMock()
        rel.runner.argv = lambda alias, cmd='': [alias or 'local', cmd]
        rel.runner.run.return_value = (0, '', '')
        rel.runner.pipe.return_value = (0, 1024, 1.0, '')

        self.assertTrue(rel._allow_remote_drive_upload('pool:edge', 512 * 1024 ** 2))
        self.assertFalse(rel._allow_remote_drive_upload('pool:edge', 5 * 1024 ** 3))
        res = rel.do_drive_push({'src': 'pool:edge', 'src_base': '/data', 'rels': ['big.bin'],
                                 'drive_dir': 'phd-data/line-a/runs/2026-12-09/big', 'bytes': 5 * 1024 ** 3})
        self.assertTrue(res['ok'], res)
        rel.runner.pipe.assert_called_once()
        rel._eph_push.assert_not_called()


if __name__ == '__main__':
    unittest.main()
