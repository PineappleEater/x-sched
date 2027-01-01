"""What is in a performance receipt: how busy the GPU was, how much memory the run needed, and how long a job is going to take."""
import json
import unittest
from pathlib import Path
from unittest import mock

from support.home import new_folder

from x_sched.client import checks
from x_sched.gates import receipt_eta
from x_sched.gates.directives import jobs_of
from x_sched.gates.receipts import Receipt
from x_sched.gates.vram_plan import recommend_vram_gib, size_label
from x_sched.kernel import xctl


class ReceiptCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(new_folder(self))

    def receipt(self, text):
        (self.root / 'r.md').write_text(text, encoding='utf-8')
        return Receipt('r.md', str(self.root))

    def job(self, script='', name='j', **h):
        return jobs_of([dict(name=name, script=script, header=h)], lambda text: {}, str(self.root))[0]


class ReadingTests(ReceiptCase):
    def test_lines(self):
        found = self.receipt('# gpu_busy: 0.1\nGPU_Busy\uff1a 83% @ gpu-node-a\ntp/instances: 4\nvram_peak[a/b]: 7 GiB\nno colon\nmodel: <name>\nwhy: see: below\n')
        self.assertEqual(found.values, {'gpu_busy': '83% @ gpu-node-a', 'tp_instances': '4', 'vram_peak[a/b]': '7 GiB', 'model': '<name>', 'why': 'see: below'})
        self.assertEqual((found.busy, found.get('why'), found.get('model'), found.get('other')), (0.83, 'see: below', '', ''))
        for value in ('<on|off>', 'TODO', 'tbd', '??', '-', '', '...'):
            self.assertEqual(self.receipt(f'model: {value}').get('model'), '', value)
        self.assertEqual([self.receipt(f'why: {value}').explains('why') for value in ('12345678', '1234567', '<12345678>')], [True, False, False])
        gone = Receipt('gone.md', str(self.root))
        self.assertEqual((gone.values, gone.text, gone.busy), ({}, '', None))

    def test_what_a_value_looks_like(self):
        good = {'n1_step_s': '2 step/s @ gpu-node-a', 'top_ops': 'mm 60%; cpu_gap 5%', 'fusion': 'No -- cuBLAS', 'equiv_test': 'tests/x.py max_diff=1e-5 PASS', 'bf16': 'off', 'concurrency': '64', 'prefix_cache': 'on',
                'tp_instances': 'tp=1', 'gpu_busy': '0.9', 'vram_peak': '20 GiB', 'step_s': '0.5 s', 'amp': 'on', 'compile': 'n/a -- eager', 'tf32': 'off: old GPU', 'other': 'anything'}
        bad = {'n1_step_s': 'fast', 'top_ops': 'mm', 'fusion': 'maybe', 'equiv_test': 'tests/x.py FAIL, then PASS', 'bf16': 'sometimes', 'concurrency': 'many', 'prefix_cache': 'maybe', 'tp_instances': 'one',
               'gpu_busy': '120', 'vram_peak': 'all', 'step_s': 'fast', 'amp': 'off', 'compile': 'n/a', 'tf32': 'off - x'}
        write = lambda values: self.receipt(''.join(f'{key}: {value}\n' for key, value in values.items()))
        self.assertEqual(write(good).problems(tuple(good)), [])
        found = write(bad).problems(tuple(bad))
        self.assertEqual([text.split()[1] for text in found], list(bad))
        self.assertTrue(all(' must ' in text for text in found), found)
        self.assertEqual(len(write({'equiv_test': 'tests/x.py max_diff=1e-5'}).problems(('equiv_test',))), 1)
        self.assertEqual(write({'amp': 'TODO'}).problems(('amp', 'tf32')), ['r.md: amp missing or still a placeholder', 'r.md: tf32 missing or still a placeholder'])
        self.assertIn('receipt file gone.md does not exist', Receipt('gone.md', str(self.root)).problems(('amp',))[0])

    def test_shares(self):
        for text, busy in (('0.83', 0.83), ('83%', 0.83), ('83', 0.83), ('1', 1), ('0', 0), ('0.5%', 0.005), ('101%', None), ('high', None), ('0.91 (K=5)', 0.91)):
            with self.subTest(text):
                self.assertEqual(self.receipt(f'gpu_busy: {text}').busy, busy)
        for text, used in (('12/16', 0.75), ('0.82', 0.82), ('82%', 0.82), ('20/16', 1), ('1/0', 1), ('<0.8>', None)):
            with self.subTest(text):
                self.assertEqual(self.receipt(f'cpu_util: {text}').cpu_util, used)

    def test_memory(self):
        for text, gib in (('29.5/40 GiB', 29.5), ('14336 MiB', 14), ('14.5G', 14.5), ('512M', 0.5), ('20', 20), ('0 GiB', None), ('257 GiB', None), ('all', None), ('<20> GiB', None)):
            with self.subTest(text):
                self.assertEqual(self.receipt(f'vram_peak: {text}').vram_peak, gib)
        for text, gib in (('slot_gib: 40\nvram_peak: 1/24 GiB', 40), ('vram_peak: 1/24 GiB', 24), ('vram_peak: 1 / 24GB', 24), ('n1_step_s: 2 @ a, bf16=on, vram=18/80GB', 80), ('vram_peak: 20 GiB', None),
                          ('slot_gib: 0\nvram_peak: 1/24 GiB', 24), ('slot_gib: 1025', None), ('n1_step_s: 2', None)):
            with self.subTest(text):
                self.assertEqual(self.receipt(text).slot_gib, gib)

    def test_a_run_without_waiting_for_the_gpu(self):
        for text, ok in (('sync_guard: ZERO_SYNC_GUARD_OK', True), ('zero_sync_guard= ZERO_SYNC_GUARD_OK', True), ('a: 1\n  ZERO_SYNC_GUARD_OK  \nb: 2', True), ('# ZERO_SYNC_GUARD_OK\nsync_guard: false', False),
                         ('sync_guard: ZERO_SYNC_GUARD_OK=false', False), ('notes: ZERO_SYNC_GUARD_OK not measured', False), ('example: sync_guard: ZERO_SYNC_GUARD_OK', False)):
            with self.subTest(text):
                self.assertEqual(self.receipt(text).has_zero_sync_guard, ok)


class MemoryTests(ReceiptCase):
    def test_what_to_ask_for(self):
        for peak, gib, size in ((0, 0, '22G'), (0.4, 1, '22G'), (10, 12, '22G'), (14.5, 17, '22G'), (19, 22, '22G'), (20, 22, '22G'), (21, 25, '40G'), (22, 26, '40G'), (34, 40, '40G'), (37, 40, '40G'), (38, 44, '78G'), (200, 230, '>130G')):
            with self.subTest(peak):
                self.assertEqual((recommend_vram_gib(peak), size_label(recommend_vram_gib(peak))), (gib, size))

    def test_the_settings_of_the_job_count(self):
        text = 'vram_peak: 18 GiB\nvram_peak[phi4]: 30 GiB\nvram_peak[phi4/bf16]: 33 GiB\nvram_peak[phi4/awq]: <34> GiB\nvram_peak[phi4/gptq]: much\nvram_peak[-]: 5 GiB\nweights_gib[phi4/bf16]: 27 GiB\nvram_weights: 9 GiB\n'
        for script, expected in (('run phi4 bf16', (33, 27, 'phi4/bf16', '')), ('run phi4 fp16', (30, 9, 'phi4', '')), ('run phi4 awq gptq', (30, 9, 'phi4', '')), ('run other', (18, 9, '', ''))):
            with self.subTest(script):
                self.assertEqual(self.receipt(text).memory_for(self.job(script)), expected)
        self.assertEqual(self.receipt(text).memory_for(self.job(name='eval-phi4', needs=['bf16'])), (33, 27, 'phi4/bf16', ''))
        self.assertEqual(self.receipt(text).memory_for(self.job(needs='phi4')), (30, 9, 'phi4', ''))

    def test_a_receipt_of_something_else(self):
        for text, script, unlike in (('dtype: bf16', 'run fp16', 'dtype mismatch (receipt bf16 vs job fp16)'), ('dtype: bf16', 'run bfloat16', ''), ('dtype: bf16', 'run', ''), ('why: fast', 'run fp16', ''), ('model: o1', 'run qwen', 'model mismatch (receipt model=o1)'), ('precision: float16', 'run awq', 'dtype mismatch (receipt fp16 vs job quant)'),
                                     ('quant: awq', 'run gptq', ''), ('quant: fp8', 'run bf16', 'dtype mismatch (receipt fp8 vs job bf16)'), ('model: phi4', 'run qwen', 'model mismatch (receipt model=phi4)'), ('model: phi4-14b', 'run 14b', ''),
                                     ('model: <name>', 'run qwen', ''), ('model: a', 'run qwen', ''), ('model: phi4\ndtype: bf16', 'run fp16', 'dtype mismatch (receipt bf16 vs job fp16); model mismatch (receipt model=phi4)')):
            with self.subTest(text, script=script):
                self.assertEqual(self.receipt('vram_peak: 18 GiB\n' + text).memory_for(self.job(script)), (18, None, '', unlike))
        self.assertEqual(self.receipt('vram_peak: 18 GiB\ndtype: bf16').memory_for(self.job(vram_exempt='fp16 needs the same'))[3], 'dtype mismatch (receipt bf16 vs job fp16)')


class TimeTests(ReceiptCase):
    def test_the_time_per_step(self):
        for text, seconds, unit, packed in (
                ('step_s: 4.454 s/step (K=10 with ckpt; 4 GPUs x K=5 later)', 4.454, 'step', 10), ('step_s: 450 ms/step (packed=8)', 0.45, 'step', 8), ('step_s: 2 min/epoch', 120, 'epoch', None), ('step_s: 1.5 h/run', 5400, 'run', None),
                ('step_s: 2.8 s/clip (batch=32)', 2.8, 'clip', None), ('step_s: 0.5 s/it', 0.5, 'step', None), ('step_s: 12.0', 12, 'step', None), ('step_s: 12 ms', 0.012, 'step', None), ('step_s: 0.3 @ gpu-node-a', 0.3, 'step', None),
                ('step_s: 4 step/s', 0.25, 'step', None), ('step_s: 4 its/s, 9 s/step', 0.25, 'step', None), ('step_s: 9 s/step, 4 it/s', 9, 'step', None), ('step_s: 2 s/video', 2, 'clip', None), ('step_s: 3 trials/min', 20, 'trial', None),
                ('n1_step_s: 0.22 step/s (K=10) @ a', 1 / 0.22, 'step', 10), ('n1_step_s: 2.0 step/s @ a', 0.5, 'step', 1), ('n1_step_s: 2.0', 0.5, 'step', 1), ('n1_step_s: 12 ms', 0.012, 'step', 1), ('n1_step_s: 2.0\npacked: 4', 0.5, 'step', 4), ('step_s: 2 s/step\npacked: 4', 2, 'step', 4),
                ('step_s: 2 s/step (packed=0)\npacked: 4', 2, 'step', 4), ('step_s: <s/step>\nn1_step_s: 2', 0.5, 'step', 1), ('step_s: 12 ms/frame\nn1_step_s: 2', 0.5, 'step', 1)):
            with self.subTest(text):
                found = receipt_eta.time_per_unit(self.receipt(text))
                self.assertAlmostEqual(found['sec_per_unit'], seconds)
                self.assertEqual((found['unit'], found['receipt_packed']), (unit, packed))
        for text in ('step_s: 12 ms/frame', 'step_s: 0 s/step', 'step_s: 0 step/s', 'step_s: 0', 'n1_step_s: 0', 'step_s: fast', '', 'step_s: TODO'):
            with self.subTest(text):
                self.assertIsNone(receipt_eta.time_per_unit(self.receipt(text)))

    def test_how_many_steps_a_job_does(self):
        for script, h, steps in (('', {'max_steps': 1600}, 1600), ('', {'steps': '0', 'n_steps': '7'}, 7), ('# max_steps=1800\nrun --steps 9', {}, 1800), ('run --max-steps=2000', {}, 2000), ('run --num_steps 2000', {}, 2000), ('run --iters 2000', {}, 2000),
                                 ('run --eval-steps 200 --save-steps 400 --warmup-steps 50 --max-steps 2000', {}, 2000), ('run --eval-steps 200 --save-steps 400', {}, None), ('# run --steps 9', {}, None), ('run --steps 9', {'why': '1600 steps'}, 9),
                                 ('', {'why': 'fine-tune (1600 steps, K=5 packed)'}, 1600), ('', {'why': 'eval every 200 steps, 50 steps/epoch'}, None), ('', {'why': 'warmup 50 steps, then 300 steps'}, 300), ('', {'why': '5 steps'}, None)):
            with self.subTest(script, **h):
                self.assertEqual(receipt_eta.steps_of(self.job(script, **h)), steps)
        self.assertEqual(receipt_eta.steps_of(self.job(max_steps=9), {'steps': 7, 'why': '300 steps'}), 7)
        self.assertEqual(receipt_eta.steps_of(self.job(why='9999 steps'), {'why': '300 steps'}), 300)

    def test_how_many_models_it_trains_at_once(self):
        for script, h, packed in (('# packed=5', {}, 5), ('# packed=5', {'packed': 4}, 4), ('', {'why': 'K=5 packed'}, 5), ('', {'why': 'packed: 6'}, 6), ('', {'why': 'K=5'}, None), ('# packed=0', {'why': 'K=5 packed'}, 5)):
            with self.subTest(script, **h):
                self.assertEqual(receipt_eta.packed_of(self.job(script, **h)), packed)
        self.assertEqual(receipt_eta.packed_of(self.job('# packed=5'), {'packed': 3}), 3)
        self.assertEqual(receipt_eta.packed_of(self.job(why='K=5 packed'), {'why': 'K=3 packed'}), 3)

    def mismatch(self, text, hours, **more):
        found = receipt_eta.receipt_eta_mismatch('j', hours, self.receipt(text), **more)
        return found and (found['direction'], found['receipt_est_h'], found['ratio'])

    def test_a_job_that_expects_something_else(self):
        step = 'step_s: 3.6 s/step (packed=2)'
        for text, hours, more, expected in (
                (step, 1, dict(steps=1000), None), (step, 0.5, dict(steps=1000), None), (step, 0.49, dict(steps=1000), ('underestimate', 1, 2.04)), (step, 2, dict(steps=1000), None), (step, 2.1, dict(steps=1000), ('overestimate', 1, 2.1)),
                (step, 1, dict(steps=1000, packed=4), None), (step, 0.9, dict(steps=1000, packed=4), ('underestimate', 2, 2.22)), (step, 1, dict(), None), (step, 0, dict(steps=1000), None), (step, None, dict(steps=1000), None),
                (step, 0.04, dict(steps=99), None), (step, 0.04, dict(steps=100), ('underestimate', 0.1, 2.5)), (step, 0.25, dict(steps=10), None), (step, 0.26, dict(steps=10), ('overestimate', 0.01, 26)),
                ('step_s: 3.6 s/step', 0.9, dict(steps=1000, packed=4, base_packed=2), ('underestimate', 2, 2.22)), ('step_s: 3.6 s/step', 0.9, dict(steps=1000, packed=4), None),
                ('step_s: 540 s/run', 1, dict(steps=1600), None), ('step_s: 540 s/run', 0.05, dict(), ('underestimate', 0.15, 3)), ('step_s: 3.6 s/clip', 0.4, dict(clips=1000), ('underestimate', 1, 2.5)), ('step_s: 3.6 s/clip', 0.4, dict(steps=1000), None),
                ('step_s: 1 h/epoch', 1, dict(epochs=3), ('underestimate', 3, 3)), ('step_s: 1 h/trial', 1, dict(epochs=3), None)):
            with self.subTest(text, hours=hours, **more):
                self.assertEqual(self.mismatch(text, hours, **more), expected)
        found = receipt_eta.receipt_eta_mismatch('j', 0.9, self.receipt(step), steps=1000, packed=4)
        self.assertEqual(found['hint'], 'j [ETA_RECEIPT_MISMATCH]: declared est_h=0.9h differs by 2.2x (underestimate) from receipt r.md estimate 2.00h '
                         '(receipt step_s=3.6 s/step x packed 4/2 x 1000 steps = 2.00h); verify and update est_h')
        self.assertEqual(receipt_eta.receipt_eta_mismatch('j', 0.05, self.receipt('n1_step_s: 1 run/h'))['basis'], 'receipt n1_step_s=3600 s/run = 1.00h')
        self.assertEqual({key: found[key] for key in ('job', 'kind', 'declared_est_h', 'recommended_est_h', 'scale_factor', 'receipt')},
                         dict(job='j', kind='receipt_eta_mismatch', declared_est_h=0.9, recommended_est_h=2, scale_factor=2.22, receipt='r.md'))


class PlanTests(ReceiptCase):
    def setUp(self):
        super().setUp()
        patch = mock.patch.dict(checks.os.environ, {'XK_CODE_ROOT': str(self.root)})
        patch.start()
        self.addCleanup(patch.stop)

    def scale(self, plan, script='# perf_receipt=r.md\nrun', **h):
        """(kind, hours) of each hint for a plan with the job `j`."""
        plan = {'jobs': [dict(name='j', **plan.pop('job', {}))], **plan}
        return [(hint.get('kind', 'scale'), hint['recommended_est_h']) for hint in checks.check_plan_eta_scale([dict(name='j', script=script, header={'est_h': 1, **h})], plan)]

    def test_more_work_than_the_run_that_was_measured(self):
        self.receipt('clips: 100')
        for plan, expected in (({}, []), ({'manifest_clips': 120}, []), ({'manifest_clips': 130}, [('scale', 1.3)]), ({'clips': 200}, [('scale', 2)]), ({'clips': 200, 'receipt_clips': 200}, []), ({'job': {'clips': 300}, 'clips': 100}, [('scale', 3)]),
                               ({'packed': 8, 'base_packed': 4}, [('scale', 2)]), ({'epochs': 30, 'base_epochs': 10}, [('scale', 3)]), ({'clips': 200, 'epochs': 30, 'base_epochs': 10}, [('scale', 6)]), ({'clips': 'many'}, [])):
            with self.subTest(plan):
                self.assertEqual(self.scale(dict(plan)), expected)
        self.assertEqual(self.scale({'clips': 200}, est_h=None), [], 'it does not say how long it takes')
        hint, = checks.check_plan_eta_scale([dict(name='j', script='# perf_receipt=r.md', header={'est_h': 1})], {'clips': 200, 'epochs': 3, 'base_epochs': 2})
        self.assertEqual(hint['hint'], 'j: est_h=1h is not scaled by clips 200/100 (\u00d72.00) * epochs 3/2 (\u00d71.50); consider raising to 3.0h (or check `xctl eta j`)')
        self.assertEqual((hint['basis'], hint['scale_factor'], hint['declared_est_h']), ('clips 200/100 (\u00d72.00) \u00d7 epochs 3/2 (\u00d71.50)', 3, 1))

    def test_another_time_than_the_receipt_says(self):
        self.receipt('step_s: 3.6 s/step')
        other = [('receipt_eta_mismatch', 3)]
        for plan, script, h, expected in (({'job': {'steps': 3000}}, '', {}, other), ({'job': {'why': '3000 steps'}}, '', {}, other), ({}, '# steps=3000\n', {}, other), ({}, '', {'max_steps': 3000}, other), ({}, '# steps=1000\n', {}, []),
                                          ({'packed': 9}, '# steps=3000\n# perf_probe=1\n', {}, []), ({'job': {'steps': 1000, 'packed': 3}, 'base_packed': 1}, '', {}, [('scale', 3), *other])):
            with self.subTest(plan, script=script, **h):
                self.assertEqual(self.scale(dict(plan), script + '# perf_receipt=r.md\nrun', **h), expected)

    def test_an_evaluation_that_skips_the_receipt(self):
        many = ' '.join(f'm{i}.pt' for i in range(10))
        for script, hours, before, expected in (('run ' + many, 0.4, None, '10 checkpoints'), ('run ' + many[:-6], 0.4, None, None), ('# ckpts=10\nrun', 0.4, None, '10 checkpoints'), ('run', 0.4, 1.3, 'family measured P50 1.30h'), ('run', 0.4, 1.1, None),
                                                ('run ' + many, 0.5, None, None), ('run ' + many, 0, None, None), ('run ' + many, 0.4, 2, 'family measured P50 2.00h, 10 checkpoints')):
            spec = dict(name='j', script='# kind=eval\n# perf_exempt=reads from a disk\n' + script, header={'est_h': hours})
            with self.subTest(script, hours=hours, before=before), mock.patch.object(receipt_eta.runstats, 'measured_before', return_value=dict(recommend=dict(run_h_p50=before))):
                hints = checks.check_perf_exempt_eval_hints([spec])
                self.assertEqual([(hint['job'], hint['kind'], hint['hint'].split('(')[1].split(';')[0]) for hint in hints], [('j', 'eval_perf_exempt_est_h', expected)] if expected else [])
                for a, b in (('eval', 'train-large'), ('reads from a disk', 'no')):
                    self.assertEqual(checks.check_perf_exempt_eval_hints([dict(spec, script=spec['script'].replace(a, b))]), [])


class BuilderTests(unittest.TestCase):
    def test_a_receipt_from_a_job_that_has_run(self):
        receipt = dict(gpu_busy_ratio=0.812, window_s=240, cpu_cores_avg=6.4, cpu_granted=8.0, rate_per_s=2.5)
        attempt = dict(id='probe~1', slot='gpu-node-a/0', state='done', started_ts=1000.0, finished_ts=1300.0, samples=dict(vram=[12.4, 14.2]), receipt=receipt)
        text, facts = xctl.build_receipt_text(dict(task=dict(id='probe', req=dict(vram=16.0, cpu=8.0)), attempts=[attempt]))
        self.assertEqual(facts['recommended_gpu_gib'], 17.0)
        for line in ('gpu_busy: 0.812', 'vram_peak: 14.20 GiB', 'cpu_util: 6.40/8', 'tf32: on'):
            self.assertIn(line, text)
        json.dumps(facts)


if __name__ == '__main__':
    unittest.main()
