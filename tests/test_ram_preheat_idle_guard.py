"""Regression tests for SF-20261204-2014-ac6b:
gpu_idle_guard + agent steady-state CUDA sampling after one-shot RAM preheat.
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.isfile(os.path.join(os.path.dirname(HERE), 'hub.py')):
    sys.path.insert(0, os.path.dirname(HERE))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'scripts'))
    import agent as A  # noqa: E402
    import gpu_idle_guard as G  # noqa: E402
else:
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'x_sched', 'kernel'))
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'x_sched', 'gates'))
    import agent as A  # noqa: E402
    import gpu_idle_guard as G  # noqa: E402


class RamPreheatIdleGuardTests(unittest.TestCase):
    def test_ram_preheat_and_steady_post_cuda_not_misflagged_idle(self):
        now = 10000.0
        t = {'gpu_gib': 16.0, 'line': 'line-a'}

        # 1) 4.5min into CPU RAM preheat (vram_peak < 1.5G) -> must NOT flag idle or cpu_bound
        a_pre = {
            'state': 'running', 'task': 'preheat-s0', 'started_ts': now - 270.0,
            'receipt': {'window_s': 240, 'gpu_busy_ratio': 0.0, 'vram_peak_gib': 0.5,
                        'cpu_cores_avg': 8.0, 'cpu_granted': 8.0},
        }
        self.assertIsNone(G.classify(a_pre, t, now))
        self.assertIsNone(G.cpu_bound_gpu(a_pre, t, now))

        # 2) Just allocated CUDA 60s ago (< MIN_WINDOW_S=180s) -> wait for steady window
        a_trans = {
            'state': 'running', 'task': 'preheat-s0', 'started_ts': now - 330.0,
            'receipt': {'window_s': 300, 'gpu_busy_ratio': 0.08, 'vram_peak_gib': 12.0,
                        'cuda_active_ts': now - 60.0, 'cpu_cores_avg': 1.2, 'cpu_granted': 8.0},
        }
        self.assertIsNone(G.classify(a_trans, t, now))

        # 3) At 10min: whole-run avg is 0.11 (<0.15), but steady post-CUDA busy is 0.60 -> 'good' (never idle/cpu_bound)
        a_ss = {
            'state': 'running', 'task': 'preheat-s0', 'started_ts': now - 600.0,
            'receipt': {'window_s': 570, 'gpu_busy_ratio': 0.11, 'steady_window_s': 300,
                        'steady_gpu_busy_ratio': 0.60, 'recent_gpu_busy_p50': 0.61,
                        'vram_peak_gib': 12.0, 'cuda_active_ts': now - 330.0,
                        'cpu_cores_avg': 6.5, 'cpu_granted': 8.0},
        }
        self.assertEqual(G.classify(a_ss, t, now), 'good')
        self.assertIsNone(G.cpu_bound_gpu(a_ss, t, now))

        # 4) Even without steady_gpu_busy_ratio (old agent), recent_gpu_busy_p50 / samples.sm protects healthy steady state
        a_old = {
            'state': 'running', 'task': 'preheat-s0', 'started_ts': now - 600.0,
            'receipt': {'window_s': 570, 'gpu_busy_ratio': 0.10, 'vram_peak_gib': 12.0,
                        'cpu_cores_avg': 1.0, 'cpu_granted': 8.0},
            'samples': {'sm': [0.0, 0.0, 0.0, 0.0, 0.58, 0.60, 0.61, 0.62]},
        }
        self.assertEqual(G.classify(a_old, t, now), 'good')

        # 5) Genuine post-CUDA idle job STILL caught cleanly
        a_real_idle = {
            'state': 'running', 'task': 'truly-idle', 'started_ts': now - 600.0,
            'receipt': {'window_s': 570, 'gpu_busy_ratio': 0.04, 'steady_window_s': 300,
                        'steady_gpu_busy_ratio': 0.03, 'recent_gpu_busy_p50': 0.02,
                        'vram_peak_gib': 8.0, 'cuda_active_ts': now - 330.0,
                        'cpu_cores_avg': 0.8, 'cpu_granted': 8.0},
        }
        self.assertEqual(G.classify(a_real_idle, t, now), 'idle')

    def test_agent_receipt_emits_steady_and_recent_p50(self):
        ag = A.Agent.__new__(A.Agent)
        j = {
            'cpu_granted': 8.0,
            'rcpt': {
                'n': 10, 'busy_sum': 1.2, 'first': 100.0, 'last': 400.0, 'min': (3, 120),
                'cuda_active_ts': 250.0, 'ss_n': 5, 'ss_busy_sum': 3.0, 'ss_first': 250.0, 'ss_last': 400.0,
                'busy_tail': [0.0, 0.0, 0.0, 0.0, 0.58, 0.60, 0.61, 0.62],
                'card_tail': [0.0, 0.0, 0.0, 0.0, 0.59, 0.61, 0.62, 0.63],
                'vram_peak': 12.0,
            },
        }
        rcpt = ag.receipt(j)
        self.assertEqual(rcpt['cuda_active_ts'], 250.0)
        self.assertAlmostEqual(rcpt['steady_gpu_busy_ratio'], 0.6)
        self.assertEqual(rcpt['steady_window_s'], 150)
        self.assertAlmostEqual(rcpt['recent_gpu_busy_p50'], 0.61)
        self.assertAlmostEqual(rcpt['recent_card_util_p50'], 0.62)


if __name__ == '__main__':
    unittest.main()
