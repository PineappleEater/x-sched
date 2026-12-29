"""Regression tests for zero-valley mechanical constraints in perf_gate.py:
(1) per-item nn.Module or torch.fft.* loops/comprehensions;
(2) unfused >=2 standalone backbone forward+backward passes per step outside micro-batch loop;
(3) inner-step .item()/.tolist() CUDA sync calls (waived by receipt token ZERO_SYNC_GUARD_OK);
(4) single-slot perf_probe underpacking (vram_peak < 0.80*slot_gib AND gpu_busy < 0.65 unless waived).
"""
import os
import tempfile
import unittest

from x_sched.gates import perf_gate as pg


class TestZeroValleyMechanicalChecks(unittest.TestCase):
    def _run_lint(self, py_code, *, extra_header='', receipt_text=None):
        with tempfile.TemporaryDirectory() as td:
            py_path = os.path.join(td, 'train_step.py')
            with open(py_path, 'w', encoding='utf-8') as f:
                f.write(py_code)
            rec_line = ''
            if receipt_text is not None:
                rec_path = os.path.join(td, 'probe.perf.txt')
                with open(rec_path, 'w', encoding='utf-8') as f:
                    f.write(receipt_text)
                rec_line = '# perf_receipt=probe.perf.txt\n'
            script = (
                '#!/bin/bash\n'
                '# kind=train-large\n'
                '# gpu_gib=40\n'
                f'{rec_line}'
                f'{extra_header}'
                'python3 train_step.py\n'
            )
            d = pg.job_directives(script)
            h = {'gpu_gib': 40.0, 'kind': 'train-large'}
            if receipt_text is not None:
                h['perf_receipt'] = 'probe.perf.txt'
            return pg.static_antipattern_problems('job-zv', script, d, td, h=h)

    def test_1_rejects_per_item_module_and_fft_comprehensions_and_forward_loops(self):
        bad_comp_fft = (
            'import torch\n'
            'def encode(xs):\n'
            '    return [torch.fft.rfft(x) for x in xs]\n'
        )
        probs, _ = self._run_lint(bad_comp_fft)
        self.assertTrue(any('per_item_module_or_fft_loop' in p for p in probs), probs)

        bad_comp_mod = (
            'class M:\n'
            '    def forward(self, xs):\n'
            '        return [self.bridge(x) for x in xs]\n'
        )
        probs, _ = self._run_lint(bad_comp_mod)
        self.assertTrue(any('per_item_module_or_fft_loop' in p for p in probs), probs)

        bad_fwd_loop = (
            'class M:\n'
            '    def forward(self, xs):\n'
            '        outs = []\n'
            '        for i in range(len(xs)):\n'
            '            outs.append(self.bridge(xs[i]))\n'
            '        return outs\n'
        )
        probs, _ = self._run_lint(bad_fwd_loop)
        self.assertTrue(any('per_item_module_or_fft_loop' in p for p in probs), probs)

        # Clean batched forward_batch + nested epoch/batch loop passes cleanly.
        clean_batched = (
            'import torch\n'
            'def train(loader, model, opt):\n'
            '    for epoch in range(3):\n'
            '        for batch in loader:\n'
            '            spec = torch.fft.rfft(batch)\n'
            '            loss = model(spec).mean()\n'
            '            loss.backward()\n'
            '            opt.step()\n'
        )
        probs, _ = self._run_lint(clean_batched)
        self.assertEqual(probs, [], probs)

    def test_2_rejects_unfused_multi_backbone_backward_outside_microbatch_loop(self):
        bad_unfused = (
            'def train(loader, model, opt):\n'
            '    for batch in loader:\n'
            '        opt.zero_grad()\n'
            '        loss_main = model(batch).mean()\n'
            '        loss_main.backward()\n'
            '        loss_kl = model(batch).sum()\n'
            '        loss_kl.backward()\n'
            '        opt.step()\n'
        )
        probs, _ = self._run_lint(bad_unfused)
        self.assertTrue(any('unfused_multi_backbone_backward' in p for p in probs), probs)

        # Micro-batch gradient accumulation loop is allowed.
        clean_mbs = (
            'def train(loader, model, opt):\n'
            '    for step, chunks in enumerate(loader):\n'
            '        opt.zero_grad()\n'
            '        for mb in chunks:\n'
            '            loss = model(mb).mean()\n'
            '            loss.backward()\n'
            '        opt.step()\n'
        )
        probs, _ = self._run_lint(clean_mbs)
        self.assertEqual(probs, [], probs)

        # Mutually exclusive if/else backward branches count as 1, not 2.
        clean_branch = (
            'def train(loader, model, opt, scaler=None):\n'
            '    for batch in loader:\n'
            '        loss = model(batch).mean()\n'
            '        if scaler is not None:\n'
            '            scaler.scale(loss).backward()\n'
            '        else:\n'
            '            loss.backward()\n'
            '        opt.step()\n'
        )
        probs, _ = self._run_lint(clean_branch)
        self.assertEqual(probs, [], probs)

    def test_3_rejects_inner_step_sync_unless_zero_sync_guard_ok_in_receipt(self):
        bad_sync = (
            'def train(loader, model, opt):\n'
            '    for step, batch in enumerate(loader):\n'
            '        loss = model(batch).mean()\n'
            '        loss.backward()\n'
            '        val = loss.item()\n'
            '        opt.step()\n'
        )
        probs, _ = self._run_lint(bad_sync)
        self.assertTrue(any('inner_step_gpu_sync' in p for p in probs), probs)

        # Periodic logging branch outside micro-batch loop is allowed.
        clean_periodic = (
            'def train(loader, model, opt):\n'
            '    for step, batch in enumerate(loader):\n'
            '        loss = model(batch).mean()\n'
            '        loss.backward()\n'
            '        opt.step()\n'
            '        if step % 50 == 0:\n'
            '            print(loss.item())\n'
        )
        probs, _ = self._run_lint(clean_periodic)
        self.assertEqual(probs, [], probs)

        # Runtime verified ZERO_SYNC_GUARD_OK receipt token satisfies check 3.
        probs_ok, _ = self._run_lint(bad_sync, receipt_text='sync_guard: ZERO_SYNC_GUARD_OK\n')
        self.assertEqual(probs_ok, [], probs_ok)

        # Explicit perf_lint_exempt logs exemption.
        probs_ex, exempts = self._run_lint(bad_sync, extra_header='# perf_lint_exempt=debug scalar check\n')
        self.assertEqual(probs_ex, [], probs_ex)
        self.assertTrue(any('inner_step_gpu_sync' in k for k, _ in exempts), exempts)

    def test_4_single_slot_underpacked_probe_fails_unless_waived_or_packed(self):
        with tempfile.TemporaryDirectory() as td:
            bad_rec = os.path.join(td, 'under.perf.txt')
            with open(bad_rec, 'w', encoding='utf-8') as f:
                f.write('vram_peak: 32.0/80 GiB\ngpu_busy: 0.48\n')
            res = pg.validate_probe_receipt_zero_valley('under.perf.txt', td, name='probe-a')
            self.assertFalse(res['ok'])
            self.assertTrue(any('UNDERPACKED_SINGLE_SLOT_PROBE' in p for p in res['problems']), res)

            # High VRAM (>=80%) passes even if busy < 0.65.
            hi_vram = os.path.join(td, 'hi_vram.perf.txt')
            with open(hi_vram, 'w', encoding='utf-8') as f:
                f.write('vram_peak: 68.0/80 GiB\ngpu_busy: 0.55\n')
            self.assertTrue(pg.validate_probe_receipt_zero_valley('hi_vram.perf.txt', td)['ok'])

            # High busy (>=0.65) passes even if VRAM < 80%.
            hi_busy = os.path.join(td, 'hi_busy.perf.txt')
            with open(hi_busy, 'w', encoding='utf-8') as f:
                f.write('vram_peak: 32.0/80 GiB\ngpu_busy: 0.72\n')
            self.assertTrue(pg.validate_probe_receipt_zero_valley('hi_busy.perf.txt', td)['ok'])

            # Explicit waiver passes and logs exemption.
            res_w = pg.validate_probe_receipt_zero_valley(
                'under.perf.txt', td, waiver='fixed small eval dataset size', name='probe-a',
            )
            self.assertTrue(res_w['ok'])
            self.assertEqual(res_w['exempts'][0][0], 'underpacked_waiver')

            # End-to-end perf_gate.check on a single-slot perf_probe with underpacked receipt fails.
            script = '#!/bin/bash\n# kind=train-large\n# perf_probe=1\n# gpu_gib=72\n# est_h=0.1\n# perf_receipt=under.perf.txt\necho ok\n'
            spec = {'name': 'probe-a-smoke', 'script': script}
            out = pg.check([spec], lambda s: {'kind': 'train-large', 'gpu_gib': 72.0, 'est_h': 0.1, 'perf_receipt': 'under.perf.txt'}, td)
            self.assertTrue(any('UNDERPACKED_SINGLE_SLOT_PROBE' in p for p in out['problems']), out)

            # Adding # underpacked_waiver= clears the blocker.
            script_w = script + '# underpacked_waiver=max batch limited by sequence cap\n'
            out_w = pg.check([{'name': 'probe-a-smoke', 'script': script_w}], lambda s: {'kind': 'train-large', 'gpu_gib': 72.0, 'est_h': 0.1, 'perf_receipt': 'under.perf.txt'}, td)
            self.assertFalse(any('UNDERPACKED_SINGLE_SLOT_PROBE' in p for p in out_w['problems']), out_w)


if __name__ == '__main__':
    unittest.main()
