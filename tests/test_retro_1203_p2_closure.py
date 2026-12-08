"""Regression tests for outputs=none, home sync paths, shared-NAS journal resume, whole-tree PSS,
HOST_OOM infra retry, version-preserving calib_key, plan ETA scale check, and perf_kit operators."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
import importlib.util
_HAS_NUMPY = importlib.util.find_spec("numpy") is not None

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
XK = os.path.join(ROOT, 'x_sched', 'kernel')
for p in (XK, HERE, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import agent as A  # noqa: E402
import hub as H  # noqa: E402
import relay as R  # noqa: E402
import xctl as XC  # noqa: E402
from test_calib_pin import add_host, mk_hub, run_att, submit  # noqa: E402
from x_sched.perf_kit import (  # noqa: E402
    append_prediction_journal,
    clustered_auroc_ci,
    load_resumed_predictions,
    probe_fused_step_vram_gib,
    recommend_backward_chunk,
)


class Retro1203ClosureTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.now = time.time()
        self.hub = mk_hub(self._td.name)
        self.hub.cfg['line_home'] = {'line-a': 'pool:a'}
        add_host(self.hub, 'a', 'pool:a', self.now, cards={'0': 24.0})
        add_host(self.hub, 'b', 'pool:b', self.now, cards={'0': 80.0})

    def tearDown(self):
        self._td.cleanup()

    def test_outputs_none_and_line_home_prefix_and_show_locations(self):
        res = self.hub.op_submit([{
            'name': 'job-none-out',
            'script': '#!/bin/bash\n# line=line-a\n# gpu_gib=8\n# outputs=none\npython3 run.py --out-dir "$XP_WORK/x"\n',
        }], self.now)
        self.assertEqual(res['accepted'], ['job-none-out'])
        t = self.hub.tasks['job-none-out']
        self.assertEqual(t.hdr['outputs'], [])
        self.assertTrue(t.hdr.get('outputs_none'))
        self.assertEqual(R.outputs_of('python3 run.py --out-dir "$XP_WORK/x"', ['none']), [])

        self.assertEqual(self.hub.line_home('line-a'), 'pool:a')
        self.hub.cfg['line_home'] = {'proj': 'pool:a'}
        self.assertEqual(self.hub.line_home('proj-sub'), 'pool:a')
        t2 = submit(self.hub, 'proj-d1', self.now, line='proj-sub', gpu_gib=12.0, outputs=['runs/d1/m.json'])
        t2.hdr['sync'] = dict(state='synced', pool='pool:a', work_dir='/work/a', paths=['/work/a/runs/d1/m.json'])
        sh = H.show(self.hub, 'proj-d1')
        self.assertEqual(sh['output_locations']['paths'], ['/work/a/runs/d1/m.json'])

    def test_sibling_journal_resume_merges_and_backfills(self):
        nas = os.path.join(self._td.name, 'shared_nas')
        j_old = os.path.join(nas, 'xk_work-node1', 'runs', 'exp1', 'predictions.journal.jsonl')
        j_new = os.path.join(nas, 'xk_work-node2', 'runs', 'exp1', 'predictions.journal.jsonl')
        append_prediction_journal(j_old, {'id': 'q1', 'ans': 'A'}, fsync=False)
        append_prediction_journal(j_old, {'id': 'q2', 'ans': 'old'}, fsync=False)
        append_prediction_journal(j_new, {'id': 'q2', 'ans': 'new'}, fsync=False)
        merged, st = load_resumed_predictions(j_new, key_field='id', backfill=True)
        self.assertEqual(sorted(merged.keys()), ['q1', 'q2'])
        self.assertEqual(merged['q2']['ans'], 'new')
        self.assertEqual(st['backfilled'], 1)

    def test_whole_tree_pss_and_host_oom_infra_and_calib_version(self):
        fake_proc = os.path.join(self._td.name, 'proc')
        os.makedirs(os.path.join(fake_proc, 'self'), exist_ok=True)
        for pid, ppid, pgid, sid, kb in ((1000, 1, 1000, 1000, 512 * 1024), (1001, 1000, 1001, 1001, 20 * 1024 * 1024)):
            d = os.path.join(fake_proc, str(pid))
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, 'stat'), 'w').write(f'{pid} (py) S {ppid} {pgid} {sid} 0 0 0 0 0 0 0 1 1 0 0 20 0 1 0 100\n')
            open(os.path.join(d, 'smaps_rollup'), 'w').write(f'Pss_Anon: {kb} kB\nPss_Shmem: 0 kB\nPss_File: 0 kB\n')
        mem = A.group_mem_gib([1000], proc=fake_proc)
        self.assertGreater(mem[1000], 20.0)

        t = submit(self.hub, 'srv-oom-test', self.now, gpu_gib=16.0)
        for i in range(4):
            a = run_att(self.hub, t, 'b/0', self.now - 100 + i)
            self.hub.end_attempt(a, 143, self.now + i, 'HOST_OOM_PREVENTED')
            self.assertEqual((a.receipt or {}).get('failure_class'), 'infra')
        self.assertNotIn(t.family, self.hub.fam_hold)

        self.assertNotEqual(H.calib_key('exp-p3r3-d2'), H.calib_key('exp-p3r2-d2'))
        t_old = submit(self.hub, 'exp-v-s0', self.now, gpu_gib=14.0, code_sha='aaa')
        t_same = submit(self.hub, 'exp-v-s1', self.now, gpu_gib=14.0, code_sha='aaa')
        t_new = submit(self.hub, 'exp-v-s2', self.now, gpu_gib=14.0, code_sha='bbb')
        a = run_att(self.hub, t_old, 'a/0', self.now - 300, receipt=dict(vram_peak_gib=22.0))
        self.hub.end_attempt(a, 1, self.now, 'GPU_OOM: CUDA out of memory')
        self.assertGreater(t_same.req.vram, 14.0)
        self.assertEqual(t_new.req.vram, 14.0)

    @unittest.skipUnless(_HAS_NUMPY, "numpy is optional; clustered AUROC helper needs it")
    def test_plan_eta_scale_and_perf_kit_operators(self):
        rec_p = os.path.join(self._td.name, 'rc.md')
        open(rec_p, 'w').write('clips: 95\n')
        warns = XC.check_plan_eta_scale([{'name': 'eval-s2', 'header': {'est_h': 0.25, 'perf_receipt': rec_p}}], {'manifest_clips': 171})
        self.assertEqual(len(warns), 1)
        self.assertAlmostEqual(warns[0]['recommended_est_h'], 0.45, places=2)

        rec = recommend_backward_chunk(512, 1920, channels=64, n_models=30, vram_budget_gib=14.0)
        self.assertEqual(rec['backward_chunk'], 1)

        import numpy as np
        rng = np.random.default_rng(7)
        y = (rng.random(300) > 0.5).astype(np.float64)
        subj = [f'S{i // 10}' for i in range(300)]
        sg = np.round(y * 0.8 + rng.normal(0, 0.35, 300), 1)
        sb = np.round(rng.normal(0, 1.0, 300), 1)
        out = clustered_auroc_ci({'g': sg, 'b': sb}, y, subj, pair_against={'g': 'b'}, n_boot=150, seed=42)
        self.assertTrue(out['g']['delta_auroc_sig'])

        import contextlib, math, types
        from unittest import mock
        from x_sched.perf_kit.torch_fast import fused_multi_arm_step, probe_fused_step_vram_gib
        bwd_chunks = []
        class _T:
            def __init__(self, v, c=1):
                self.v, self.c, self.device = float(v), c, types.SimpleNamespace(type='cuda')
            def detach(self): return self
            def item(self): return self.v
            def any(self): return math.isnan(self.v)
            def sum(self): return self
            def backward(self): bwd_chunks.append(self.c)
        class _M:
            def __init__(self): self._p = _T(1.0)
            def parameters(self): return iter([self._p])
        class _O:
            def zero_grad(self, set_to_none=True): pass
            def step(self): pass
        ft = types.ModuleType('torch')
        ft.bfloat16, ft.float16 = 'bf16', 'fp16'
        ft.cuda = types.SimpleNamespace(
            is_available=lambda: True, is_bf16_supported=lambda: True,
            reset_peak_memory_stats=lambda: None,
            max_memory_allocated=lambda: int(2 * 1024**3), max_memory_reserved=lambda: int(2.5 * 1024**3),
        )
        ft.amp = types.SimpleNamespace(autocast=lambda device_type, dtype: contextlib.nullcontext())
        ft.isnan = lambda t: _T(float('nan') if math.isnan(t.v) else 0.0)
        ft.stack = lambda xs: _T(sum(x.v for x in xs), c=len(xs))
        ft.nn = types.SimpleNamespace(utils=types.SimpleNamespace(clip_grad_norm_=lambda p, n: None))
        with mock.patch.dict(sys.modules, {'torch': ft}):
            r = fused_multi_arm_step([_M() for _ in range(3)], lambda i, _m: _T(i + 1), _O(), backward_chunk=2)
            self.assertEqual((r['n_models'], bwd_chunks), (3, [2, 1]))
            pr = probe_fused_step_vram_gib([_M() for _ in range(2)], lambda i, _m: _T(i + 1), _O(), backward_chunk=2)
            self.assertEqual(pr['recommended_gpu_gib'], 3.5)


if __name__ == '__main__':
    unittest.main()
