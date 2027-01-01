"""Mistakes in a job script that waste a GPU."""
import os
import pathlib
import tempfile
import unittest
from types import SimpleNamespace

from support.agents import bare_agent
from support.home import new_folder
from support.hubs import HubCase
from support.relay import RelayCase

from x_sched.gates import perf_gate
from x_sched.kernel import hub_snapshot, schema
from x_sched.kernel.solver_plugins import HostCapsFilter


class SlowInputTests(unittest.TestCase):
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
            d = perf_gate.job_directives(script)
            h = {'gpu_gib': 40.0, 'kind': 'train-large'}
            if receipt_text is not None:
                h['perf_receipt'] = 'probe.perf.txt'
            return perf_gate.static_antipattern_problems('job-zv', script, d, td, h=h)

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
        td = new_folder(self)
        bad_rec = os.path.join(td, 'under.perf.txt')
        with open(bad_rec, 'w', encoding='utf-8') as f:
            f.write('vram_peak: 32.0/80 GiB\ngpu_busy: 0.48\n')
        res = perf_gate.validate_probe_receipt_zero_valley('under.perf.txt', td, name='probe-a')
        self.assertFalse(res['ok'])
        self.assertTrue(any('UNDERPACKED_SINGLE_SLOT_PROBE' in p for p in res['problems']), res)

        # High VRAM (>=80%) passes even if busy < 0.65.
        hi_vram = os.path.join(td, 'hi_vram.perf.txt')
        with open(hi_vram, 'w', encoding='utf-8') as f:
            f.write('vram_peak: 68.0/80 GiB\ngpu_busy: 0.55\n')
        self.assertTrue(perf_gate.validate_probe_receipt_zero_valley('hi_vram.perf.txt', td)['ok'])

        # High busy (>=0.65) passes even if VRAM < 80%.
        hi_busy = os.path.join(td, 'hi_busy.perf.txt')
        with open(hi_busy, 'w', encoding='utf-8') as f:
            f.write('vram_peak: 32.0/80 GiB\ngpu_busy: 0.72\n')
        self.assertTrue(perf_gate.validate_probe_receipt_zero_valley('hi_busy.perf.txt', td)['ok'])

        # Explicit waiver passes and logs exemption.
        res_w = perf_gate.validate_probe_receipt_zero_valley(
            'under.perf.txt', td, waiver='fixed small eval dataset size', name='probe-a',
        )
        self.assertTrue(res_w['ok'])
        self.assertEqual(res_w['exempts'][0][0], 'underpacked_waiver')

        # End-to-end perf_gate.check on a single-slot perf_probe with underpacked receipt fails.
        script = '#!/bin/bash\n# kind=train-large\n# perf_probe=1\n# gpu_gib=72\n# est_h=0.1\n# perf_receipt=under.perf.txt\necho ok\n'
        spec = {'name': 'probe-a-smoke', 'script': script}
        out = perf_gate.check([spec], lambda s: {'kind': 'train-large', 'gpu_gib': 72.0, 'est_h': 0.1, 'perf_receipt': 'under.perf.txt'}, td)
        self.assertTrue(any('UNDERPACKED_SINGLE_SLOT_PROBE' in p for p in out['problems']), out)

        # Adding # underpacked_waiver= clears the blocker.
        script_w = script + '# underpacked_waiver=max batch limited by sequence cap\n'
        out_w = perf_gate.check([{'name': 'probe-a-smoke', 'script': script_w}], lambda s: {'kind': 'train-large', 'gpu_gib': 72.0, 'est_h': 0.1, 'perf_receipt': 'under.perf.txt'}, td)
        self.assertFalse(any('UNDERPACKED_SINGLE_SLOT_PROBE' in p for p in out_w['problems']), out_w)


class SynchronizationTests(unittest.TestCase):
    def rules(self, source):
        return {p[0] for p in perf_gate._zero_valley_ast_problems(source)}

    def test_epoch_batch_periodic_logging_is_allowed(self):
        source = '''def train(loader, model, opt):
    for epoch in range(3):
        for step, batch in enumerate(loader):
            loss = model(batch).mean()
            loss.backward()
            opt.step()
            if step % 50 == 0:
                print(loss.item())
'''
        self.assertNotIn('inner_step_gpu_sync', self.rules(source))

    def test_nonlogging_else_branch_is_checked(self):
        source = '''def train(loader, model, opt):
    for step, batch in enumerate(loader):
        loss = model(batch).mean()
        loss.backward()
        if step % 50 == 0:
            print(loss.detach())
        else:
            val = loss.item()
        opt.step()
'''
        self.assertIn('inner_step_gpu_sync', self.rules(source))

    def test_microbatch_periodic_logging_remains_a_blocker(self):
        source = '''def train(loader, model, opt):
    for step, chunks in enumerate(loader):
        for mb in chunks:
            loss = model(mb).mean()
            loss.backward()
            if step % 50 == 0:
                print(loss.item())
        opt.step()
'''
        self.assertIn('inner_step_gpu_sync', self.rules(source))

    def test_nonlogging_modulo_condition_is_not_an_exemption(self):
        source = '''def train(loader, model, opt):
    for step, batch in enumerate(loader):
        loss = model(batch).mean()
        loss.backward()
        if step % 2:
            val = loss.item()
        opt.step()
'''
        self.assertIn('inner_step_gpu_sync', self.rules(source))

    def test_sync_in_branch_condition_is_checked(self):
        source = '''def train(loader, model, opt):
    for batch in loader:
        loss = model(batch).mean()
        loss.backward()
        if loss.item() > 0:
            pass
        opt.step()
'''
        self.assertIn('inner_step_gpu_sync', self.rules(source))

    def test_sync_and_multiple_backward_in_exception_handler_are_checked(self):
        source = '''def train(loader, model, opt):
    for batch in loader:
        try:
            loss = model(batch).mean()
        except ValueError:
            fallback = model(batch).sum()
            fallback.backward()
            another = model(batch).mean()
            another.backward()
            print(fallback.item())
        opt.step()
'''
        rules = self.rules(source)
        self.assertIn('inner_step_gpu_sync', rules)
        self.assertIn('unfused_multi_backbone_backward', rules)

    def test_receipt_requires_affirmative_token_record(self):
        invalid = [
            '# ZERO_SYNC_GUARD_OK\nsync_guard: false\n',
            'sync_guard: ZERO_SYNC_GUARD_OK=false\n',
            'notes: ZERO_SYNC_GUARD_OK not measured\n',
            'example: sync_guard: ZERO_SYNC_GUARD_OK\n',
        ]
        valid = ['sync_guard: ZERO_SYNC_GUARD_OK\n', 'ZERO_SYNC_GUARD_OK\n']
        td = new_folder(self)
        receipt = pathlib.Path(td, 'probe.txt')
        for text in invalid + valid:
            with self.subTest(text=text):
                receipt.write_text(text)
                self.assertEqual(perf_gate.receipt_has_zero_sync_guard('probe.txt', td), text in valid)

    def test_formal_lint_does_not_waive_sync_for_a_commented_token(self):
        td = new_folder(self)
        pathlib.Path(td, 'train.py').write_text('''def train(loader, model, opt):
    for batch in loader:
        loss = model(batch).mean()
        loss.backward()
        val = loss.item()
        opt.step()
''')
        pathlib.Path(td, 'probe.txt').write_text('# ZERO_SYNC_GUARD_OK\nsync_guard: false\n')
        script = '# kind=train-large\n# perf_receipt=probe.txt\npython3 train.py\n'
        problems, _ = perf_gate.static_antipattern_problems(
            'train-job', script, perf_gate.job_directives(script), td, h={'gpu_gib': 40})
        self.assertTrue(any('inner_step_gpu_sync' in p for p in problems), problems)


class ScriptTests(HubCase):
    def test_perf_gate_static_antipattern_lint_and_exempt(self):
        bad_py = os.path.join(self.td, 'preprocess_slow.py')
        with open(bad_py, 'w', encoding='utf-8') as fh:
            fh.write(
                'stream.thread_type = "AUTO"\n'
                'arr = frame.to_ndarray(format="rgb48le")\n'
                'arr = np.rot90(arr, k=1)\n'
            )

        # 1. Script with PYTHONDONTWRITEBYTECODE=1 + referencing slow python file catches all 3 rules
        script_bad = '# kind=cpu\n# workers=4\nPYTHONDONTWRITEBYTECODE=1 python3 preprocess_slow.py\n'
        specs = [dict(name='cpu-pre', script=script_bad, header=dict(gpu_gib=0, cpu=4))]
        res = perf_gate.check(specs, lambda _s: {}, self.td)
        joined = '\n'.join(res['problems'])
        self.assertIn('[no_bytecode]', joined)
        self.assertIn('[video_auto_threads]', joined)
        self.assertIn('[fullframe_rgb48_rot90]', joined)

        # 2. Commented-out lines do NOT false-trigger
        script_clean = (
            '# kind=cpu\n# workers=4\n'
            '# PYTHONDONTWRITEBYTECODE=1\n'
            'python3 -c "print(1)"\n'
        )
        res_clean = perf_gate.check([dict(name='cpu-ok', script=script_clean, header=dict(gpu_gib=0, cpu=4))], lambda _s: {}, self.td)
        self.assertEqual(res_clean['problems'], [])

        # 3. # perf_lint_exempt=<reason >=4 chars> clears problems and records audit exempts
        script_ex = '# kind=cpu\n# workers=4\n# perf_lint_exempt=legacy repro check\nPYTHONDONTWRITEBYTECODE=1 python3 preprocess_slow.py\n'
        res_ex = perf_gate.check([dict(name='cpu-ex', script=script_ex, header=dict(gpu_gib=0, cpu=4))], lambda _s: {}, self.td)
        self.assertEqual(res_ex['problems'], [])
        ex_keys = {k for k, _ in res_ex['exempts']}
        self.assertIn('perf_lint_exempt(no_bytecode)', ex_keys)
        self.assertIn('perf_lint_exempt(video_auto_threads)', ex_keys)
        self.assertIn('perf_lint_exempt(fullframe_rgb48_rot90)', ex_keys)

        # 4. PyAV thread_type = "FRAME" (Python 3.12 early-close GIL deadlock) is also caught
        bad_frame = os.path.join(self.td, 'pyav_frame_deadlock.py')
        with open(bad_frame, 'w', encoding='utf-8') as fh:
            fh.write('video_stream.thread_type = "FRAME"\n')
        res_frame = perf_gate.check([dict(name='cpu-frame', script='# kind=cpu\n# workers=2\npython3 pyav_frame_deadlock.py\n',
                                   header=dict(gpu_gib=0, cpu=2))], lambda _s: {}, self.td)
        self.assertIn('[video_auto_threads]', '\n'.join(res_frame['problems']))


class CopyTests(RelayCase):
    line = 'sm'

    def test_a_tree_is_not_copied_from_network_storage_file_by_file(self):
        script = '#!/usr/bin/env bash\n# kind=eval\n# ckpts=4\n# gpu_gib=8\n# est_h=0.2\n# perf_probe=1\ncp -a /storage/data/toolbox /tmp/tb\n'
        problems = perf_gate.check([dict(name='copies', script=script, header={})], schema.header, self.td)['problems']
        self.assertTrue(any('nas_cp_tree' in p and 'stage_bundle_to_local_tmp' in p for p in problems), problems)

    def test_a_real_job_is_not_pinned_for_debugging(self):
        script = '#!/usr/bin/env bash\n# kind=eval\n# ckpts=4\n# gpu_gib=12\n# est_h=0.8\n# perf_exempt=validated short eval\n# pools=pool:a\n# pin_reason=debug_single_host: leftover\necho ok\n'
        problems = perf_gate.check([dict(name='main-14b-s2', script=script, header={})], schema.header, self.td)['problems']
        self.assertTrue(any('debug_single_host' in p and 'hw_timing_fairness' in p for p in problems), problems)


class LoopbackTests(unittest.TestCase):
    def test_unpinned_llm_serve_with_127_0_0_1_is_flagged(self):
        t = SimpleNamespace(
            hdr={'kind': 'llm-serve'},
            pools=None,
            script='#!/bin/bash\nvllm serve --host 127.0.0.1 --port 19584\n',
        )
        self.assertTrue(hub_snapshot._llm_serve_hardcodes_127_0_0_1(t))

    def test_llm_serve_using_xp_local_host_or_127_0_0_2_is_allowed(self):
        for body in (
            'vllm serve --host "${XP_LOCAL_HOST:-127.0.0.1}" --port 19584\n',
            'vllm serve --host 127.0.0.2 --port 19584\n',
        ):
            t = SimpleNamespace(hdr={'kind': 'llm-serve'}, pools=None, script=body)
            self.assertFalse(hub_snapshot._llm_serve_hardcodes_127_0_0_1(t))

    def test_non_llm_serve_or_explicitly_pinned_is_not_flagged(self):
        t_train = SimpleNamespace(hdr={'kind': 'train-small'}, pools=None, script='curl http://127.0.0.1:8000\n')
        t_pinned = SimpleNamespace(hdr={'kind': 'llm-serve'}, pools=['pool:gpu-node-a'], script='vllm serve --host 127.0.0.1\n')
        self.assertFalse(hub_snapshot._llm_serve_hardcodes_127_0_0_1(t_train))
        self.assertFalse(hub_snapshot._llm_serve_hardcodes_127_0_0_1(t_pinned))

    def test_host_caps_filter_blocks_wsl_mirrored_only_and_allows_normal_linux(self):
        f = HostCapsFilter('host_caps')
        task = SimpleNamespace(requires_cap=frozenset({'loopback_127_0_0_1'}))
        wsl_ctx = SimpleNamespace(host=SimpleNamespace(caps=frozenset({'wsl_mirrored_loopback'})))
        lin_ctx = SimpleNamespace(host=SimpleNamespace(caps=frozenset()))
        reason = f.check(None, task, wsl_ctx)
        self.assertIsNotNone(reason)
        self.assertIn('127.0.0.2', reason)
        self.assertIsNone(f.check(None, task, lin_ctx))

    def test_exec_wrapper_proxy_never_tagged_wsl_mirrored_loopback(self):
        a = bare_agent(cfg={'exec_wrapper': ['python3', 'colab.py']})
        self.assertFalse(a._is_wsl_mirrored_loopback('/proc/version', '/'))


class AlwaysActiveTests(unittest.TestCase):
    def test_perf_gate_active_without_rollout_timestamps(self):
        # No hardcoded rollout/grace timestamp constants remain in perf_gate.
        for attr in ('GRACE_UNTIL', 'ROLLOUT_TS', 'ENFORCE_AFTER', 'ALL_GPU_START'):
            self.assertFalse(hasattr(perf_gate, attr), f'unexpected hardcoded timestamp attr {attr}')

        td = new_folder(self)
        spec_no_kind = [{
            'name': 'train-missing-kind',
            'script': '#!/bin/bash\npython3 train.py\n',
            'header': {'gpu_gib': 16.0, 'est_h': 2.0},
        }]
        spec_no_receipt = [{
            'name': 'train-big-no-receipt',
            'script': '#!/bin/bash\n# kind=train-large\npython3 train.py\n',
            'header': {'gpu_gib': 40.0, 'est_h': 20.0},
        }]
        # Enforcement holds identically across arbitrary historical and future timestamps.
        for ts in (1_500_000_000.0, 1_800_000_000.0, 2_000_000_000.0):
            r_kind = perf_gate.check(spec_no_kind, schema.header, td, now=ts)
            self.assertTrue(r_kind['problems'], f'expected kind rejection at ts={ts}')
            r_rec = perf_gate.check(spec_no_receipt, schema.header, td, now=ts)
            self.assertTrue(r_rec['problems'], f'expected receipt rejection at ts={ts}')
            self.assertTrue(any('perf_receipt' in p for p in r_rec['problems']), r_rec['problems'])
