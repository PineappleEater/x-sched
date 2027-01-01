"""What a node measures while a job runs."""
import os
import unittest
from unittest import mock

from support.agents import bare_agent
from support.home import new_folder

from x_sched.gates.waste_rules import Usage
from x_sched.kernel import agent as A


class ReceiptTests(unittest.TestCase):
    def test_short_job_70s_emits_gpu_busy_and_cpu_receipt(self):
        ag = bare_agent(cfg={}, lock=__import__('threading').RLock(), cpu_view=(20.0, 64.0), root=new_folder(self))
        for d in ('peaks', 'progress', 'memory', 'checkpoints'):
            os.makedirs(os.path.join(ag.root, d), exist_ok=True)
        ag.gpu_state = lambda: {'0': dict(used=8.0, util=22.0, temp=50.0, ext=0.0, own={201: 8.0}, own_procs={201: 1}, card_own_procs=1)}
        t0 = 2000.0
        j = dict(attempt='short~1', name='short-eval', pid=201, t0=t0, gpu='0', gpu_gib=8, cpu=4, cpu_granted=4, cpu_cores=1.4, rcpt={})
        ag.jobs = {'short~1': j}
        with mock.patch.object(A, 'measure_jobs', return_value={201: A.JobUse(2.0)}):
            for dt in range(5, 75, 5):
                ag.sample(t0 + dt)
        rc = ag.receipt(j, final=True)
        self.assertAlmostEqual(rc['gpu_busy_ratio'], 0.22, places=3)
        self.assertAlmostEqual(rc['card_util_avg'], 0.22, places=3)
        self.assertAlmostEqual(rc['cpu_cores_avg'], 1.4, places=2)

    def test_stale_pre_cuda_solo_window_emits_unknown_not_zero(self):
        ag = bare_agent()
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
        self.assertIsNone(Usage(a, t, 25026.0).verdict())

    def test_how_busy_the_gpu_was_since_the_job_has_used_it_and_lately(self):
        rcpt = bare_agent().receipt({
            'cpu_granted': 8.0,
            'rcpt': {
                'n': 10, 'busy_sum': 1.2, 'first': 100.0, 'last': 400.0, 'min': (3, 120),
                'cuda_active_ts': 250.0, 'ss_n': 5, 'ss_busy_sum': 3.0, 'ss_first': 250.0, 'ss_last': 400.0,
                'busy_tail': [0.0, 0.0, 0.0, 0.0, 0.58, 0.60, 0.61, 0.62],
                'card_tail': [0.0, 0.0, 0.0, 0.0, 0.59, 0.61, 0.62, 0.63],
                'vram_peak': 12.0,
            },
        })
        expected = dict(cuda_active_ts=250.0, steady_gpu_busy_ratio=0.6, steady_window_s=150, recent_gpu_busy_p50=0.61, recent_card_util_p50=0.62)
        self.assertEqual({key: rcpt[key] for key in expected}, expected)

    def test_shared_container_ext_known_and_torch_mem_attribution(self):
        td = new_folder(self)
        ag = bare_agent(
            cfg={'device_pids_foreign': True, 'slot_mode': 'shared', 'root': td, 'receipt_warmup_s': 0}, lock=mock.MagicMock(),
            path=lambda *parts: os.path.join(td, *parts),
        )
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
        with mock.patch.object(A, 'measure_jobs', return_value={12345: A.JobUse(2.0)}):
            ag.sample(200.0)
        r = ag.jobs['j1']['rcpt']
        self.assertIsNone(r.get('vram_peak'))
        self.assertTrue(r.get('vram_unattributed'))
        self.assertEqual(r.get('n', 0), 0)

        ag.torch_mem = lambda name, now: (20.5, 20.8)
        with mock.patch.object(A, 'measure_jobs', return_value={12345: A.JobUse(2.0)}):
            ag.sample(210.0)
        self.assertAlmostEqual(r['vram_peak'], 20.8, places=2)
        self.assertNotIn('vram_unattributed', r)
