#!/usr/bin/env python3
"""Measured-estimates regression tests (perf receipt vs. declared ETA).

Verifies receipt step_s x total_steps (scaled by packed) cross-check against
declared est_h in both perf_gate.check() and xctl.check_plan_eta_scale().
"""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from x_sched.gates import perf_gate as PG
from x_sched.kernel import schema as S
from x_sched.kernel import xctl as XC


def _full_receipt_text(step_line: str, extra_lines: str = '') -> str:
    opt = '\n'.join(f'{k}: on' for k in PG.OPT_KEYS)
    return (
        'gpu_busy: 0.91\n'
        'cpu_util: 0.85\n'
        'vram_peak: 15.4/24 GiB\n'
        f'{step_line}\n'
        'n1_step_s: 0.22 step/s (K=10) @ node/gpu\n'
        'top_ops: mm 60%; cpu_gap 5%\n'
        'fusion: no — cuBLAS bound\n'
        'equiv_test: tests/equiv.py max_diff=1e-5 PASS\n'
        f'{opt}\n'
        f'{extra_lines}\n'
    )


class ReceiptEtaCrossCheckTests(unittest.TestCase):
    def test_parse_receipt_timing_formats(self):
        t = PG.parse_receipt_timing(
            'step_s: 4.454 s/step (K=10 with ckpt; production splits 4 GPUs x K=5 without recompute)\n'
        )
        self.assertIsNotNone(t)
        self.assertAlmostEqual(t['sec_per_unit'], 4.454, places=3)
        self.assertEqual(t['unit'], 'step')
        self.assertEqual(t['receipt_packed'], 10)
        self.assertEqual(t['source'], 'step_s')

        t_ms = PG.parse_receipt_timing('step_s: 450 ms/step (packed=8)\n')
        self.assertAlmostEqual(t_ms['sec_per_unit'], 0.45, places=3)
        self.assertEqual(t_ms['receipt_packed'], 8)

        t_n1 = PG.parse_receipt_timing('n1_step_s: 0.22 step/s (K=10) @ gpu\n')
        self.assertAlmostEqual(t_n1['sec_per_unit'], 1.0 / 0.22, places=3)
        self.assertEqual(t_n1['receipt_packed'], 10)

        t_n1_single = PG.parse_receipt_timing('n1_step_s: 2.0 step/s @ gpu\n')
        self.assertAlmostEqual(t_n1_single['sec_per_unit'], 0.5, places=3)
        self.assertEqual(t_n1_single['receipt_packed'], 1)

        self.assertEqual(PG.parse_receipt_timing('step_s: 538.5 s/run (elapsed)\n')['unit'], 'run')
        self.assertEqual(PG.parse_receipt_timing('step_s: 2.8 s/clip (batch=32)\n')['unit'], 'clip')
        self.assertIsNone(PG.parse_receipt_timing('step_s: 12 ms/frame\n'))

    def test_extract_job_steps_and_ignore_intervals(self):
        self.assertEqual(PG.extract_job_steps('', h={'max_steps': 1600}), 1600)
        self.assertEqual(PG.extract_job_steps('# max_steps=1800\npython run.py\n'), 1800)
        self.assertEqual(
            PG.extract_job_steps(
                'python train.py --eval-steps 200 --save-steps 400 --warmup-steps 50 --max-steps 2000\n'
            ),
            2000,
        )
        self.assertIsNone(
            PG.extract_job_steps('python train.py --eval-steps 200 --save-steps 400 --warmup-steps 50\n')
        )
        self.assertEqual(
            PG.extract_job_steps('', h={'why': 'Arm0 fine-tune (speed_prob=0.0, 1600 steps, K=5 packed)'}),
            1600,
        )
        self.assertIsNone(PG.extract_job_steps('', h={'why': 'eval every 200 steps, 50 steps/epoch'}))

    def test_plan_validate_and_perf_gate_catch_2x_receipt_eta_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            rec_rel = 'receipt.txt'
            rec_abs = os.path.join(td, rec_rel)
            with open(rec_abs, 'w', encoding='utf-8') as f:
                f.write(_full_receipt_text('step_s: 4.454 s/step (K=10 with ckpt; production splits 4 GPUs x K=5)'))

            mk_script = lambda rec=rec_rel, extra='': (
                '#!/usr/bin/env bash\n'
                '# kind=train-small\n'
                '# packed=5\n'
                '# pack_rng=per-run\n'
                f'# perf_receipt={rec}\n'
                f'{extra}'
                'python train.py\n'
            )
            specs = [
                {
                    'name': 'demo-a0-under',
                    'script': mk_script(),
                    'header': {'gpu_gib': 16.0, 'est_h': 0.38, 'why': 'arm0 (1600 steps, K=5 packed)'},
                },
                {
                    'name': 'demo-a3-under',
                    'script': mk_script(extra='python train.py --steps 2000\n'),
                    'header': {'gpu_gib': 16.0, 'est_h': 0.48, 'why': 'arm3'},
                },
                {
                    'name': 'demo-aligned',
                    'script': mk_script(),
                    'header': {'gpu_gib': 16.0, 'est_h': 1.05, 'why': 'aligned (1600 steps, K=5 packed)'},
                },
                {
                    'name': 'demo-over',
                    'script': mk_script(),
                    'header': {'gpu_gib': 16.0, 'est_h': 3.0, 'why': 'over (1600 steps, K=5 packed)'},
                },
                {
                    'name': 'demo-warmup-buf',
                    'script': mk_script(),
                    'header': {'gpu_gib': 16.0, 'est_h': 0.15, 'why': 'short check (50 steps, K=5 packed)'},
                },
                {
                    'name': 'demo-eval-no-steps',
                    'script': f'#!/usr/bin/env bash\n# kind=eval\n# ckpts=8\n# perf_receipt={rec_rel}\npython eval.py\n',
                    'header': {'gpu_gib': 16.0, 'est_h': 0.15, 'why': 'eval cohort'},
                },
            ]

            warns = XC.check_plan_eta_scale(specs, raw={}, root=td)
            by_job = {w['job']: w for w in warns if w.get('kind') == 'receipt_eta_mismatch'}
            self.assertEqual(sorted(by_job.keys()), ['demo-a0-under', 'demo-a3-under', 'demo-over'])
            self.assertEqual(by_job['demo-a0-under']['direction'], 'underestimate')
            self.assertAlmostEqual(by_job['demo-a0-under']['receipt_est_h'], 0.99, places=2)
            self.assertGreater(by_job['demo-a0-under']['ratio'], 2.5)
            self.assertAlmostEqual(by_job['demo-a3-under']['receipt_est_h'], 1.237, places=2)
            self.assertEqual(by_job['demo-over']['direction'], 'overestimate')

            with mock.patch.dict(os.environ, {'XSCHED_ALLOW_LEGACY_RECEIPT': '1'}):
                res = PG.check(specs, S.header, td)
            self.assertEqual(res['problems'], [])
            mm_warns = [w for w in res['warnings'] if 'ETA_RECEIPT_MISMATCH' in w]
            self.assertEqual(len(mm_warns), 3)
            self.assertTrue(any('demo-a0-under' in w for w in mm_warns))
            self.assertTrue(any('demo-a3-under' in w for w in mm_warns))
            self.assertTrue(any('demo-over' in w for w in mm_warns))
            self.assertFalse(any('demo-aligned' in w for w in mm_warns))
            self.assertFalse(any('demo-warmup-buf' in w for w in mm_warns))
            self.assertFalse(any('demo-eval-no-steps' in w for w in mm_warns))

    def test_s_per_run_and_s_per_clip_do_not_false_trigger_on_steps(self):
        with tempfile.TemporaryDirectory() as td:
            rec_run = os.path.join(td, 'run_rec.txt')
            with open(rec_run, 'w', encoding='utf-8') as f:
                f.write(_full_receipt_text('step_s: 538.5 s/run (elapsed)'))
            self.assertIsNone(PG.receipt_eta_mismatch('j-run-ok', 1.0, 'run_rec.txt', td, steps=1600))
            mm = PG.receipt_eta_mismatch('j-run-under', 0.05, 'run_rec.txt', td, steps=1600)
            self.assertIsNotNone(mm)
            self.assertEqual(mm['direction'], 'underestimate')

            rec_clip = os.path.join(td, 'clip_rec.txt')
            with open(rec_clip, 'w', encoding='utf-8') as f:
                f.write(_full_receipt_text('step_s: 2.8 s/clip (batch=32)'))
            self.assertIsNone(PG.receipt_eta_mismatch('j-clip-no-clips', 0.2, 'clip_rec.txt', td, steps=1600))
            mm_c = PG.receipt_eta_mismatch('j-clip-under', 0.4, 'clip_rec.txt', td, clips=2000)
            self.assertIsNotNone(mm_c)
            self.assertAlmostEqual(mm_c['receipt_est_h'], 1.556, places=2)


if __name__ == '__main__':
    unittest.main()
