"""Elastic CPU grants: declared value is the floor, half of free cores granted up to cap 16, minus recent bursts."""
import os
import sys
import threading
import time
import unittest
import unittest.mock

from x_sched.kernel import agent as A  # noqa: E402


def mk(busy, cores, cfg=None, jobs=None):
    a = A.Agent.__new__(A.Agent)
    a.cfg, a.lock, a.jobs = dict(cfg or {}), threading.RLock(), dict(jobs or {})
    a.cpu_view = (busy, cores)
    return a


class CpuGrant(unittest.TestCase):
    def test_idle_host_gives_half_of_free_capped(self):
        self.assertEqual(mk(10, 64).cpu_grant(dict(cpu=2)), 16.0)          # ~53 free cores -> half 26 -> capped at 16
        self.assertEqual(mk(80, 64).cpu_grant(dict(cpu=2)), 4.0)           # 12.8 - 4 free -> half 4
        self.assertEqual(mk(99, 64).cpu_grant(dict(cpu=6)), 6.0)           # Saturated: never below declared

    def test_recent_grants_are_reserved_and_switch_off(self):
        j = dict(t0=time.time(), cpu_extra=40)
        self.assertEqual(mk(10, 64, jobs={'x': j}).cpu_grant(dict(cpu=2)), 6.0)   # 57.6 - 4 - 40 = 13.6 -> half 6
        self.assertEqual(mk(10, 64, cfg=dict(cpu_burst=False)).cpu_grant(dict(cpu=2)), 2.0)
        self.assertEqual(mk(None, None).cpu_grant(dict(cpu=3)), 3.0)

    def test_stacked_gpu_splits_per_card_burst_cap_and_load_brake(self):
        # 8-GPU host shape: 128 cores / 8 cards -> 16/card; 2 stacked cap 8, 3 cap 5, 4 floor 4
        gpus = {str(i): dict(total_gib=80, limit_gib=79.5, tier='80g') for i in range(8)}
        a = mk(10, 128)
        a.gpus = gpus
        self.assertEqual(a.cpu_grant(dict(cpu=4, gpu='0', gpu_gib=12)), 16.0)
        a.jobs['j1'] = dict(t0=0, gpu='0', cpu=4, cpu_extra=0)
        self.assertEqual(a.cpu_grant(dict(cpu=4, gpu='0', gpu_gib=12)), 8.0)
        a.jobs['j2'] = dict(t0=0, gpu='0', cpu=4, cpu_extra=0)
        self.assertEqual(a.cpu_grant(dict(cpu=4, gpu='0', gpu_gib=12)), 5.0)
        a.jobs['j3'] = dict(t0=0, gpu='0', cpu=4, cpu_extra=0)
        self.assertEqual(a.cpu_grant(dict(cpu=4, gpu='0', gpu_gib=12)), 4.0)
        # Explicit --cpu 16 is never silently lowered
        self.assertEqual(a.cpu_grant(dict(cpu=16, gpu='0', gpu_gib=12)), 16.0)
        # 1-min load >= 0.75 * 128 (96) trips elastic burst back to declared value
        a_hi = mk(10, 128)
        a_hi.gpus = gpus
        a_hi.host_load1m = 100.0
        self.assertEqual(a_hi.cpu_grant(dict(cpu=4, gpu='1', gpu_gib=12)), 4.0)

    def test_cpu_cap_overload_soft_brake(self):
        a = mk(50, 128, cfg=dict(cpu=218, cpu_auto=False),
               jobs={'j1': dict(cpu=16, cpu_cores=13.0), 'j2': dict(cpu=16, cpu_cores=20.0)})
        a.host_load1m = 120.0                                              # < 1.35 * 128 (172.8): keep 218
        self.assertEqual(a.cpu_cap(), 218.0)
        a.host_load1m = 193.0                                              # >= 172.8: brake to running cores 16 + 20 = 36
        self.assertEqual(a.cpu_cap(), 36.0)

    def test_stacked_receipt_records_card_util_and_cuda_procs(self):
        import tempfile
        a = mk(20, 128)
        a.root = tempfile.mkdtemp()
        for d in ('peaks', 'progress', 'memory', 'checkpoints'):
            os.makedirs(os.path.join(a.root, d), exist_ok=True)
        a.gpu_state = lambda: {'0': dict(used=40.0, util=14.0, temp=55.0, ext=0.0, own={101: 12.0, 102: 12.0},
                                         own_procs={101: 16, 102: 1}, card_own_procs=17)}
        t0 = 1000.0
        j1 = dict(attempt='a1', name='rawpng-f0', pid=101, t0=t0, gpu='0', gpu_gib=12, cpu=16, cpu_granted=16, rcpt={})
        j2 = dict(attempt='a2', name='rawpng-f1', pid=102, t0=t0, gpu='0', gpu_gib=12, cpu=16, cpu_granted=16, rcpt={})
        a.jobs = {'a1': j1, 'a2': j2}
        with unittest.mock.patch.object(A, 'group_mem_gib', return_value={101: 10.0, 102: 10.0}):
            for k in range(7):
                a.sample(t0 + 200 + k * 60)
        rc = a.receipt(j1)
        self.assertNotIn('gpu_busy_ratio', rc, 'do not fabricate exclusive gpu_busy_ratio when card is stacked')
        self.assertAlmostEqual(rc['card_util_avg'], 0.14, places=3)
        self.assertEqual(rc['card_jobs'], 2)
        self.assertEqual(rc['cuda_procs'], 16)
        self.assertEqual(rc['cuda_procs_peak'], 16)
        self.assertEqual(rc['card_own_procs'], 17)


if __name__ == '__main__':
    unittest.main()
