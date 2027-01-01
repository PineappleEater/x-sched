"""The short measurement that the strict profile asks for before a long job."""
import copy
import json
import os
import time
import unittest
from pathlib import Path
from unittest import mock

from support.home import new_folder
from support.hubs import add_host, new_hub
from support.relay import RelayCase, write

from x_sched.client import checks
from x_sched.gates import perf_gate
from x_sched.kernel import schema, solver, xctl
from x_sched.kernel.schema import Attempt, header


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = new_folder(self)
        self.root = self.tmp

    def spec(self, script, **fields):
        return {'name': 'preview-main', 'script': script,
                'header': {'gpu_gib': 16, 'est_h': 1, **fields}}

    def receipt(self, busy='0.9'):
        text = (f'gpu_busy: {busy}\ncpu_util: 0.9\nvram_peak: 14 GiB\nstep_s: 0.1\n'
                + '\n'.join(f'{key}: on' for key in perf_gate.OPT_KEYS) + '\n')
        Path(self.root, 'receipt.txt').write_text(text)

    def preview(self, specs, **kw):
        return perf_gate.check_perf_receipt_readonly(specs, header, self.root, ws=self.root, **kw)

    def test_cpu_contract_does_not_write_or_mutate(self):
        specs = [self.spec('# kind=cpu\n# workers=2\necho ok\n', gpu_gib=0, cpu=2)]
        before = copy.deepcopy(specs)
        with mock.patch.object(perf_gate.hooks, 'notify', side_effect=AssertionError('notify')), \
                mock.patch.object(perf_gate, 'record_exempt', side_effect=AssertionError('record')), \
                mock.patch.object(perf_gate, 'stamp_spec_metadata', side_effect=AssertionError('stamp')), \
                mock.patch.object(perf_gate, 'enforce', side_effect=AssertionError('enforce')):
            result = self.preview(specs)
        self.assertTrue(result['ok'], result)
        self.assertEqual(result['blockers'], [])
        self.assertEqual(result['gpu_h'], 0)
        self.assertEqual(specs, before)
        self.assertEqual(list(Path(self.root).iterdir()), [])
        required = {'ok', 'blockers', 'warnings', 'exempts', 'hints', 'pin_soften_blockers',
                    'pin_soften_warnings', 'pin_soften_diagnostics', 'missing_receipt_jobs',
                    'perf_exempt_without_receipt_jobs', 'cuda_timeline_hint_triggered', 'gpu_h'}
        self.assertTrue(required.issubset(result))
        json.dumps(result)

    def test_missing_receipt_is_not_silently_allowed_by_adapter(self):
        specs = [self.spec('# kind=eval\n# ckpts=4\n# perf_exempt=serial evaluation\necho ok\n')]
        result = self.preview(specs)
        self.assertFalse(result['ok'])
        self.assertEqual(result['missing_receipt_jobs'], ['preview-main'])
        self.assertEqual(result['perf_exempt_without_receipt_jobs'], ['preview-main'])
        self.assertTrue(result['cuda_timeline_hint_triggered'])
        self.assertEqual(result['blockers'], perf_gate.check(specs, header, self.root, ws=self.root)['problems'])

    def test_cumulative_gpu_hours_reuse_formal_receipt_checks(self):
        self.receipt()
        specs = [self.spec('# kind=eval\n# ckpts=4\n# perf_receipt=receipt.txt\necho ok\n')]
        with mock.patch.dict('os.environ', {'XSCHED_ALLOW_LEGACY_RECEIPT': '1'}):
            self.assertTrue(self.preview(specs)['ok'])
            result = self.preview(specs, prior_gpu_h=14)
            self.assertFalse(result['ok'])
            self.assertEqual(result['blockers'], perf_gate.check(
                specs, header, self.root, prior_gpu_h=14, ws=self.root)['problems'])
        self.assertIn('GPU-h >= 15', '\n'.join(result['blockers']))

    def test_hard_pin_diagnostics_keep_job_and_level(self):
        specs = [self.spec('# kind=eval\n# ckpts=4\n# perf_probe=1\necho ok\n',
                           pools=['pool:example'], pin_reason='debug_single_host: replay', est_h=1.1)]
        result = self.preview(specs)
        self.assertFalse(result['ok'])
        self.assertEqual(len(result['pin_soften_blockers']), 1)
        self.assertIn(result['pin_soften_blockers'][0], result['blockers'])
        self.assertEqual(result['pin_soften_diagnostics'][0]['job'], 'preview-main')
        self.assertEqual(result['pin_soften_diagnostics'][0]['level'], 'blocker')

    def test_soft_pin_warning_remains_a_warning(self):
        specs = [self.spec('# kind=eval\n# ckpts=4\n# perf_probe=1\necho ok\n',
                           pools=['pool:example'], pin_reason='vram_physical_min: small model', est_h=0.01)]
        result = self.preview(specs)
        self.assertTrue(result['ok'], result)
        self.assertEqual(result['pin_soften_blockers'], [])
        self.assertEqual(len(result['pin_soften_warnings']), 1)
        self.assertIn(result['pin_soften_warnings'][0], result['warnings'])

    def test_unattributable_receipt_preserves_timeline_hint(self):
        self.receipt('unobserved unknown_foreign_pid')
        specs = [self.spec('# kind=eval\n# ckpts=4\n# perf_receipt=receipt.txt\necho ok\n')]
        with mock.patch.dict('os.environ', {'XSCHED_ALLOW_LEGACY_RECEIPT': '1'}):
            result = self.preview(specs)
            self.assertTrue(result['cuda_timeline_hint_triggered'])
            self.assertIn('per-process CUDA timeline', result['hints'][0])
            self.assertEqual(result['blockers'], perf_gate.check(specs, header, self.root, ws=self.root)['problems'])

    def test_live_probe_quota_is_forwarded(self):
        spec = self.spec('# kind=eval\n# ckpts=4\n# perf_probe=1\necho ok\n',
                         gpu_gib=3, est_h=0.1, card='card-a')
        spec['name'] = 'receipt-smoke-s42'
        tasks = {f'receipt-smoke-s{seed}': {'card': 'card-a', 'state': 'running',
                                         'perf_probe': 1, 'submit_ts': 950}
                 for seed in (102, 202)}
        result = self.preview([spec], tasks=tasks, now=1000)
        self.assertFalse(result['ok'])
        self.assertIn('perf probes', '\n'.join(result['blockers']))

    def test_empty_batch_is_valid_and_json_serializable(self):
        result = self.preview([])
        self.assertTrue(result['ok'])
        self.assertEqual(result['gpu_h'], 0)
        self.assertEqual(result['hints'], [])
        json.dumps(result)


def _full_receipt_text(step_line: str, extra_lines: str = '') -> str:
    opt = '\n'.join(f'{k}: on' for k in perf_gate.OPT_KEYS)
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


class DurationTests(unittest.TestCase):
    def test_parse_receipt_timing_formats(self):
        t = perf_gate.parse_receipt_timing(
            'step_s: 4.454 s/step (K=10 with ckpt; production splits 4 GPUs x K=5 without recompute)\n'
        )
        self.assertIsNotNone(t)
        self.assertAlmostEqual(t['sec_per_unit'], 4.454, places=3)
        self.assertEqual(t['unit'], 'step')
        self.assertEqual(t['receipt_packed'], 10)
        self.assertEqual(t['source'], 'step_s')

        t_ms = perf_gate.parse_receipt_timing('step_s: 450 ms/step (packed=8)\n')
        self.assertAlmostEqual(t_ms['sec_per_unit'], 0.45, places=3)
        self.assertEqual(t_ms['receipt_packed'], 8)

        t_n1 = perf_gate.parse_receipt_timing('n1_step_s: 0.22 step/s (K=10) @ gpu\n')
        self.assertAlmostEqual(t_n1['sec_per_unit'], 1.0 / 0.22, places=3)
        self.assertEqual(t_n1['receipt_packed'], 10)

        t_n1_single = perf_gate.parse_receipt_timing('n1_step_s: 2.0 step/s @ gpu\n')
        self.assertAlmostEqual(t_n1_single['sec_per_unit'], 0.5, places=3)
        self.assertEqual(t_n1_single['receipt_packed'], 1)

        self.assertEqual(perf_gate.parse_receipt_timing('step_s: 538.5 s/run (elapsed)\n')['unit'], 'run')
        self.assertEqual(perf_gate.parse_receipt_timing('step_s: 2.8 s/clip (batch=32)\n')['unit'], 'clip')
        self.assertIsNone(perf_gate.parse_receipt_timing('step_s: 12 ms/frame\n'))

    def test_extract_job_steps_and_ignore_intervals(self):
        self.assertEqual(perf_gate.extract_job_steps('', h={'max_steps': 1600}), 1600)
        self.assertEqual(perf_gate.extract_job_steps('# max_steps=1800\npython run.py\n'), 1800)
        self.assertEqual(
            perf_gate.extract_job_steps(
                'python train.py --eval-steps 200 --save-steps 400 --warmup-steps 50 --max-steps 2000\n'
            ),
            2000,
        )
        self.assertIsNone(
            perf_gate.extract_job_steps('python train.py --eval-steps 200 --save-steps 400 --warmup-steps 50\n')
        )
        self.assertEqual(
            perf_gate.extract_job_steps('', h={'why': 'Arm0 fine-tune (speed_prob=0.0, 1600 steps, K=5 packed)'}),
            1600,
        )
        self.assertIsNone(perf_gate.extract_job_steps('', h={'why': 'eval every 200 steps, 50 steps/epoch'}))

    def test_plan_validate_and_perf_gate_catch_2x_receipt_eta_mismatch(self):
        td = new_folder(self)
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

        warns = checks.check_plan_eta_scale(specs, raw={}, root=td)
        by_job = {w['job']: w for w in warns if w.get('kind') == 'receipt_eta_mismatch'}
        self.assertEqual(sorted(by_job.keys()), ['demo-a0-under', 'demo-a3-under', 'demo-over'])
        self.assertEqual(by_job['demo-a0-under']['direction'], 'underestimate')
        self.assertAlmostEqual(by_job['demo-a0-under']['receipt_est_h'], 0.99, places=2)
        self.assertGreater(by_job['demo-a0-under']['ratio'], 2.5)
        self.assertAlmostEqual(by_job['demo-a3-under']['receipt_est_h'], 1.237, places=2)
        self.assertEqual(by_job['demo-over']['direction'], 'overestimate')

        with mock.patch.dict(os.environ, {'XSCHED_ALLOW_LEGACY_RECEIPT': '1'}):
            res = perf_gate.check(specs, schema.header, td)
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
        td = new_folder(self)
        rec_run = os.path.join(td, 'run_rec.txt')
        with open(rec_run, 'w', encoding='utf-8') as f:
            f.write(_full_receipt_text('step_s: 538.5 s/run (elapsed)'))
        self.assertIsNone(perf_gate.receipt_eta_mismatch('j-run-ok', 1.0, 'run_rec.txt', td, steps=1600))
        mm = perf_gate.receipt_eta_mismatch('j-run-under', 0.05, 'run_rec.txt', td, steps=1600)
        self.assertIsNotNone(mm)
        self.assertEqual(mm['direction'], 'underestimate')

        rec_clip = os.path.join(td, 'clip_rec.txt')
        with open(rec_clip, 'w', encoding='utf-8') as f:
            f.write(_full_receipt_text('step_s: 2.8 s/clip (batch=32)'))
        self.assertIsNone(perf_gate.receipt_eta_mismatch('j-clip-no-clips', 0.2, 'clip_rec.txt', td, steps=1600))
        mm_c = perf_gate.receipt_eta_mismatch('j-clip-under', 0.4, 'clip_rec.txt', td, clips=2000)
        self.assertIsNotNone(mm_c)
        self.assertAlmostEqual(mm_c['receipt_est_h'], 1.556, places=2)


class LongerListTests(unittest.TestCase):
    def setUp(self):
        self.td = new_folder(self)

    def test_a_longer_list_takes_longer_than_the_receipt_says(self):
        receipt = os.path.join(self.td, 'rc.md')
        Path(receipt).write_text('clips: 95\n')
        warning, = checks.check_plan_eta_scale([{'name': 'eval-s2', 'header': {'est_h': 0.25, 'perf_receipt': receipt}}], {'manifest_clips': 171})
        self.assertAlmostEqual(warning['recommended_est_h'], 0.45, places=2)


class MemoryPlanTests(unittest.TestCase):
    def test_recommend_vram_plan_clamps_within_tier_without_weights_conflict(self):
        plan = perf_gate.recommend_vram_plan(20.0, weights_gib=8.0)
        self.assertTrue(plan["tier_clamped"])
        self.assertEqual(plan["recommended_gib"], 22.0)
        self.assertEqual(plan["admitted_tier_label"], "22G")
        self.assertEqual(perf_gate.recommend_vram_gib(20.0, weights_gib=8.0), 22.0)
        advice = perf_gate.format_vram_tier_advice(plan)
        self.assertIn("22G", advice)
        self.assertIn("20 GiB", advice)

    def test_recommend_vram_plan_respects_weights_gib_floor(self):
        # When weights_gib >= card tier cap (22G), clamping to 22G is disallowed
        # and recommended_gib must stay above weights_gib.
        plan = perf_gate.recommend_vram_plan(20.0, weights_gib=22.0)
        self.assertFalse(plan["tier_clamped"])
        self.assertGreater(plan["recommended_gib"], 22.0)
        self.assertEqual(plan["admitted_tier_label"], "40G")
        self.assertEqual(perf_gate.recommend_vram_gib(20.0, weights_gib=22.0), plan["recommended_gib"])

    def test_recommend_vram_plan_llm_serve_small_weights(self):
        # Typical 4B llm-serve receipt: weights_gib=8.2, vram_peak=14.5 -> ceil(14.5*1.15)=17G in 22G tier.
        plan = perf_gate.recommend_vram_plan(14.5, weights_gib=8.2)
        self.assertFalse(plan["tier_clamped"])
        self.assertEqual(plan["recommended_gib"], 17.0)
        self.assertEqual(plan["admitted_tier_label"], "22G")
        advice = perf_gate.format_vram_tier_advice(plan)
        self.assertIn("17", advice)

    def test_receipt_effective_busy_and_readonly_preview(self):
        td = new_folder(self)
        rec_path = os.path.join(td, "smoke.perf.txt")
        with open(rec_path, "w", encoding="utf-8") as f:
            f.write(
                "n1_step_s: 12.0 @ node0/gpu0, bf16=on, compile=on, vram=14.5/24GB\n"
                    "step_s: 12.0\n"
                    "vram_peak: 14.5 GiB\n"
                    "weights_gib: 8.2 GiB\n"
                    "gpu_busy: 0.78\n"
                    "cpu_util: 13.1/16\n"
                    "amp: on\n"
                    "tf32: on\n"
                    "num_workers: on\n"
                    "pin_memory: on\n"
                    "prefetch: on\n"
                    "batch_fill: on\n"
                    "compile: off -- vllm stock serving\n"
                    "no_thread_pin: yes\n"
                    "preprocess_parallel: on\n"
                    "request_concurrency: on\n"
                    "concurrency: 16\n"
                    "prefix_cache: on\n"
                    "tp_instances: 1\n"
                    "top_ops: gemm 80%; cpu_gap 5%\n"
                    "fusion: no -- cuBLAS bound\n"
                    "equiv_test: n/a -- stock serving runtime\n"
            )
        self.assertAlmostEqual(perf_gate.receipt_effective_busy("smoke.perf.txt", td), 0.78, places=2)
        peak, weights, _, mismatch = perf_gate.receipt_vram_profile_for("smoke.perf.txt", td, name="serve-4b")
        self.assertAlmostEqual(peak, 14.5, places=2)
        self.assertAlmostEqual(weights, 8.2, places=2)
        self.assertEqual(mismatch, "")
        with mock.patch.dict(os.environ, {"XSCHED_ALLOW_LEGACY_RECEIPT": "1"}):
            res = perf_gate.check_perf_receipt_readonly(
                [{"name": "serve-4b", "script": "#!/bin/bash\n# kind=llm-serve\n# concurrency=16\n# gpu_gib=17\n# est_h=1\n# perf_receipt=smoke.perf.txt\n"}],
                lambda s: {"kind": "llm-serve", "gpu_gib": 17, "est_h": 1, "perf_receipt": "smoke.perf.txt"},
                td,
            )
        self.assertTrue(res["ok"])
        self.assertIn("pin_soften_diagnostics", res)


class SettingsTests(RelayCase):
    gib, relay = 48.0, dict(verify_timeout_s=60.0)

    def test_a_receipt_with_several_settings(self):
        write(os.path.join(self.td, 'perf-multi.md'), """
    model: model-14b-awq
    dtype: awq
    gpu_busy: 0.85
    vram_peak: 18.45/48 GiB
    vram_peak[phi4/bf16/8192]: 33.12/48 GiB
    weights_gib[phi4/bf16/8192]: 27.31 GiB
    step_s: 0.5 s/step
    cpu_util: 0.80
    amp: on
    tf32: on
    num_workers: on
    pin_memory: on
    prefetch: on
    batch_fill: on
    compile: n/a — eager
    no_thread_pin: on
    preprocess_parallel: n/a — text
    request_concurrency: on
    """)
        header = {'gpu_gib': 22, 'kind': 'eval', 'perf_receipt': 'perf-multi.md'}
        job = dict(name='bench-phi4', script='export DTYPE=bf16 MAX_LEN=8192\npython3 run.py\n', header=header)
        with mock.patch.dict(os.environ, {'XSCHED_ALLOW_LEGACY_RECEIPT': '1'}):
            problems, _, _ = perf_gate.all_gpu_problems([job], [header], [{'perf_receipt': 'perf-multi.md', 'kind': 'eval'}], self.td, now=self.now)
        self.assertTrue(any('model weights exceed request' in x for x in problems), problems)


def _slots_of(ds):
    return {d.task: d.slot for d in ds if d.kind == 'run'}


def _write_receipt(root, rel, gpu_busy_line='0.92 (K=5 chunk=240)'):
    full = os.path.join(root, rel)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, 'w', encoding='utf-8') as f:
        f.write('\n'.join([
            f'gpu_busy: {gpu_busy_line}',
            'vram_peak: 10.2/78 GiB',
            'step_s: 1.8 s/clip',
            'cpu_util: 0.78',
            'n1_step_s: 0.55 clip/s @ gpu-shared/A800-80G',
            'top_ops: aten::mm 52%, cudnn_conv 31%; cpu_gap 6%',
            'fusion: no — cuBLAS/cuDNN 83%, cpu_gap 6%',
            'equiv_test: n/a -- no custom kernels',
            'amp: on',
            'tf32: on',
            'num_workers: on',
            'pin_memory: on',
            'prefetch: on',
            'batch_fill: on',
            'compile: off -- dynamic variable-length clips',
            'no_thread_pin: on',
            'preprocess_parallel: on',
            'request_concurrency: n/a -- local inference, not API',
        ]) + '\n')
    return full


class BusyTests(unittest.TestCase):
    def setUp(self):
        self.td = new_folder(self)
        self.now = time.time()
        self.hub = new_hub(self.td, workspace=self.td, relay=dict(enabled=False), pools_of_host={'gpu-shared': 'pool:shared'}, solver=dict(host_baseline={'gpu-shared': 2}, tier_over=3.0))
        add_host(self.hub, 'gpu-shared', 'pool:shared', self.now, dict.fromkeys('0123', 78.0), tier='80g', cpu=128.0, ram=1024.0)
        self._old_grace = perf_gate.GRACE_DIGEST
        perf_gate.GRACE_DIGEST = False

    def tearDown(self):
        perf_gate.GRACE_DIGEST = self._old_grace
        self.hub.db.con.close()

    @mock.patch.dict(os.environ, {'XSCHED_ALLOW_LEGACY_RECEIPT': '1'})
    def test_perf_gate_and_hub_propagate_receipt_gpu_busy_to_solver(self):
        rec_rel = 'receipts/eval_perf_receipt.txt'
        _write_receipt(self.td, rec_rel, gpu_busy_line='0.92 (K=5 chunk=240 simultaneous forward pass)')
        script = '\n'.join([
            '#!/usr/bin/env bash',
            '# line=line-b',
            '# kind=eval',
            '# gpu_gib=12',
            '# cpu=8',
            '# est_h=2.0',
            '# ckpts=4',
            f'# perf_receipt={rec_rel}',
            '# pools=pool:shared',
            '# pin_reason=shared_fs_pool',
            'echo ok',
        ]) + '\n'
        specs = [dict(name='eval-fam-p2', script=script, header={})]
        verdict = perf_gate.enforce(specs, header, self.td, dry=True)
        self.assertEqual(verdict, 'ok')
        self.assertAlmostEqual(specs[0]['header']['receipt_gpu_busy'], 0.92, places=3)

        res = self.hub.op_submit(specs, self.now)
        self.assertEqual(res['accepted'], ['eval-fam-p2'])
        t = self.hub.tasks['eval-fam-p2']
        self.assertAlmostEqual(t.hdr['receipt_gpu_busy'], 0.92, places=3)

        snap = self.hub.build_snapshot(self.now)
        self.assertAlmostEqual(snap.fam_sm.get('eval-fam'), 0.92, places=3)
        self.hub.publish(self.now, 0.0, 0)
        self.assertAlmostEqual(self.hub.view['tasks']['eval-fam-p2']['receipt_gpu_busy'], 0.92, places=3)

        self.hub.card_util['gpu-shared/0'] = [(self.now - 5, 0.50)]
        self.hub.card_util['gpu-shared/1'] = [(self.now - 5, 0.50)]
        for i in (0, 1):
            tr_id = f'existing-tr-{i}'
            self.hub.op_submit([dict(
                name=tr_id,
                script='#!/bin/bash\n# kind=train-small\n# gpu_gib=20\n# cpu=4\n# pools=pool:shared\n# pin_reason=shared_fs_pool\nsleep 1\n',
            )], self.now - 900)
            tt = self.hub.tasks[tr_id]
            tt.state = 'running'
            att = Attempt(f'{tr_id}~1', tr_id, 'gpu-shared', f'gpu-shared/{i}', str(i), tt.req, 'running', self.now - 900, self.now - 900)
            self.hub.attempts[att.id] = att
        snap2 = self.hub.build_snapshot(self.now)
        decs = _slots_of(solver.solve(snap2, self.now))
        self.assertIn(decs['eval-fam-p2'], ('gpu-shared/2', 'gpu-shared/3'))

    def test_hub_fallback_reads_receipt_and_runtime_overrides_and_low_receipt_stays_conservative(self):
        hi_rel = 'receipts/hi_eval.txt'
        _write_receipt(self.td, hi_rel, gpu_busy_line='83% @ gpu-shared')
        res = self.hub.op_submit([dict(
            name='direct-eval-p1',
            script=f'#!/bin/bash\n# kind=eval\n# gpu_gib=12\n# perf_receipt={hi_rel}\necho hi\n',
        )], self.now)
        self.assertEqual(res['accepted'], ['direct-eval-p1'])
        self.assertAlmostEqual(self.hub.family_sm([]).get('direct-eval'), 0.83, places=3)

        self.hub.fam[('direct-eval', '80g')] = {'sm': [0.15, 0.18]}
        self.assertAlmostEqual(self.hub.family_sm([]).get('direct-eval'), 0.165, places=3)

        self.hub.fam[('one-hi', '80g')] = {'sm': [0.83]}
        self.hub.fam[('one-lo', '80g')] = {'sm': [0.10]}
        fsm = self.hub.family_sm([])
        self.assertAlmostEqual(fsm.get('one-hi'), 0.83, places=3)
        self.assertNotIn('one-lo', fsm)

        lo_rel = 'receipts/lo_eval.txt'
        _write_receipt(self.td, lo_rel, gpu_busy_line='0.12')
        self.hub.op_submit([dict(
            name='lo-rec-eval-p1',
            script=f'#!/bin/bash\n# kind=eval\n# gpu_gib=8\n# perf_receipt={lo_rel}\necho lo\n',
        )], self.now)
        self.assertNotIn('lo-rec-eval', self.hub.family_sm([]))

    def test_xctl_attach_receipt_busy_helper(self):
        rec_rel = 'receipts/xctl_rec.txt'
        _write_receipt(self.td, rec_rel, gpu_busy_line='0.87')
        specs = [dict(name='ev-xctl-p1', script=f'#!/bin/bash\n# kind=eval\n# perf_receipt={rec_rel}\necho ok\n', header={})]
        hs = perf_gate.merged_headers(specs, header)
        checks._attach_receipt_busy(specs, hs, self.td)
        self.assertAlmostEqual(specs[0]['header']['receipt_gpu_busy'], 0.87, places=3)


class BuilderTests(unittest.TestCase):
    def test_a_receipt_from_a_job_that_has_run(self):
        receipt = dict(gpu_busy_ratio=0.812, window_s=240, cpu_cores_avg=6.4, cpu_granted=8.0, rate_per_s=2.5)
        attempt = dict(id='probe~1', slot='gpu-node-a/0', state='done', started_ts=1000.0, finished_ts=1300.0, samples=dict(vram=[12.4, 14.2]), receipt=receipt)
        text, facts = xctl.build_receipt_text(dict(task=dict(id='probe', req=dict(vram=16.0, cpu=8.0)), attempts=[attempt]))
        self.assertEqual(facts['recommended_gpu_gib'], 17.0)
        for line in ('gpu_busy: 0.812', 'vram_peak: 14.20 GiB', 'cpu_util: 6.40/8', 'tf32: on'):
            self.assertIn(line, text)
