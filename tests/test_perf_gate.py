"""What the strict profile asks of a job: the kind of its work, and a receipt that fits what it wants."""
import contextlib
import io
import json
import os
import time
import unittest
from pathlib import Path
from unittest import mock

from support.home import new_folder
from support.receipts import signed_receipt

from x_sched.gates import perf_gate, signed_receipts
from x_sched.gates.directives import job_directives, job_gpu_h, jobs_of, positive
from x_sched.gates.receipts import OPT_KEYS
from x_sched.kernel.schema import header

GOOD = {'gpu_busy': 0.9, 'cpu_util': '13.1/16', 'vram_peak': '20 GiB', 'step_s': '0.5 s/step', **dict.fromkeys(OPT_KEYS, 'on')}
FULL = {'n1_step_s': '2 step/s @ gpu-node-a', 'top_ops': 'mm 60%; cpu_gap 5%', 'fusion': 'no -- cuBLAS 78%', 'equiv_test': 'tests/equiv.py max_diff=1e-5 PASS'}
LARGE = {**FULL, 'bf16': 'on'}
SERVING = {'n1_step_s': '2 step/s @ gpu-node-a', 'concurrency': 64, 'prefix_cache': 'on', 'tp/instances': 'tp=1 instances=4'}


class GateCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(new_folder(self))
        env = mock.patch.dict(os.environ, {'XK_STATE_DIR': str(self.root / 'state'), 'XSCHED_ALLOW_LEGACY_RECEIPT': '1'})
        env.start()
        self.addCleanup(env.stop)

    def receipt(self, name='r.md', **changes):
        """A receipt with nothing wrong, apart from these changes. None leaves a line out."""
        lines = [f'{key}: {value}' for key, value in {**GOOD, **changes}.items() if value is not None]
        (self.root / name).write_text('\n'.join(lines) + '\n')
        return name

    def job(self, name='tune-a', kind='train-large', gpu_gib=23, est_h=1, script='python run.py', fields=None, **said):
        """A job that says all this in its script. `fields` come with the submission instead."""
        said = {'kind': kind, 'gpu_gib': gpu_gib, 'est_h': est_h, **said}
        return dict(name=name, script='\n'.join([*(f'# {key}={value}' for key, value in said.items() if value is not None), script, '']), header=fields or {})

    def ask(self, *jobs, **more):
        with contextlib.redirect_stderr(io.StringIO()) as self.stderr:
            return perf_gate.check(list(jobs), header, str(self.root), **more)

    def check(self, answer, problem=None, warning=None, about_receipt=None, skipped=None):
        """Exactly these are found: a part of the one problem, and so on."""
        for key, part in (('problems', problem), ('warnings', warning), ('receipt_warnings', about_receipt)):
            self.assertEqual(len(answer[key]), 0 if part is None else 1, (key, answer[key]))
            self.assertIn(part or '', ''.join(answer[key]))
        self.assertEqual([rule for rule, _ in answer['exempts']], skipped or [])


class DirectiveTests(GateCase):
    def test_what_counts_if_a_job_says_it_twice(self):
        script = '# kind=eval\r\n  #  ckpts = 4 \n# kind=cpu\n# packed=\n# color=red\n'
        for fields, extra, expected in (({}, {}, {'kind': 'eval', 'ckpts': '4'}), ({}, {'kind': 'api', 'workers': 2, 'ckpts': None, 'pack_rng': '', 'color': 'blue'}, {'kind': 'eval', 'ckpts': '4', 'workers': '2'}),
                                        ({'kind': 'train-small', 'packed': 8, 'gpu_gib': 11, 'ckpts': None}, {'kind': 'api', 'packed': 2}, {'kind': 'train-small', 'ckpts': '4', 'packed': '8'})):
            with self.subTest(fields, extra=extra):
                self.assertEqual(job_directives(dict(script=script, header=fields), extra), expected)
        self.assertEqual(job_directives({}), {})

    def test_each_job_of_a_plan_can_say_it(self):
        fields = dict(kind='Train-Small', packed=8, pack_rng='per-run', perf_receipt=self.receipt(vram_peak='10 GiB'), gpu_gib=11)
        job = dict(name='tune', script='python run.py', header=fields)
        self.check(self.ask(job))
        self.check(self.ask(dict(job, header={**fields, 'packed': 4, 'perf_receipt': self.receipt('half.md', gpu_busy=0.6, vram_peak='10 GiB')})), problem='must pack 8-16 runs')
        perf_gate.stamp_spec_metadata([job], str(self.root))
        self.assertEqual({key: job['header'][key] for key in ('kind', 'packed', 'perf_receipt', 'receipt_gpu_busy')}, dict(kind='train-small', packed=8, perf_receipt='r.md', receipt_gpu_busy=0.9))

    def test_how_long_it_takes(self):
        for fields, hours, gpu_h in (({}, 0, 1), (dict(est_h=2), 2, 2), (dict(est_s=1800), 0.5, 0.5), (dict(est_s=1800, est_h=2), 0.5, 0.5), (dict(est_h=2, items=3), 2, 6), (dict(est_h=2, gpus=4), 2, 8), (dict(est_h=2, gpus=4, items=3), 2, 24), (dict(est_h=2, gpu_gib=0), 2, 0), (dict(est_h='soon'), 0, None)):
            with self.subTest(fields):
                job, = jobs_of([dict(header={'gpu_gib': 8, **fields})], lambda text: {}, '.')
                self.assertEqual((job.hours, None if gpu_h is None else job_gpu_h(job.h)), (hours, gpu_h))
        self.assertEqual([positive(x) for x in ('1.5', 0, -1, 'inf', 'nan', None, 'x')], [1.5] + [None] * 6)


class KindTests(GateCase):
    def test_a_job_has_to_say_its_kind(self):
        for name, gib, script, likely in (('a', 20, 'vllm serve m', 'llm-serve'), ('a', 8, 'python train.py', 'train-small'), ('train-a', 9, 'python run.py', 'train-large'),
                                          ('a', 20, 'python predict.py', 'eval'), ('a', 0, 'python ask_openai.py --model openai', 'api'), ('a', 0, 'sort x', 'cpu'), ('a', 20, 'python run.py', 'train-large')):
            with self.subTest(name=name, gib=gib, script=script):
                found = self.ask(self.job(name, None, gib, script=script, perf_receipt=self.receipt()))['problems']
                self.assertIn(f'missing `# kind=` (train-small | train-large | eval | llm-serve | cpu | api; suggested `# kind={likely}`:', found[-1 if script != 'vllm serve m' else 0])

    def test_exceptions_and_mistakes(self):
        rec = self.receipt()
        for said, expected in (({'kind': None, 'kind_exempt': 'a new kind of work'}, dict(skipped=['kind_exempt'])), ({'kind': None, 'kind_exempt': 'yes'}, dict(problem='missing `# kind=`')),
                               ({'kind': 'training'}, dict(problem='invalid kind=training')), ({'kind': 'Train-Large'}, {}),
                               ({'kind': 'cpu', 'workers': 'auto'}, dict(problem='kind=cpu requested GPU (--gpu-gib 23)'))):
            with self.subTest(said):
                self.check(self.ask(self.job(perf_receipt=rec, **said)), **expected)

    def test_small_models_are_trained_together(self):
        busy, half = self.receipt('busy.md', gpu_busy=0.7, vram_peak='9 GiB'), self.receipt('half.md', gpu_busy=0.5, vram_peak='9 GiB')
        large, slow = self.receipt('large.md', gpu_busy=0.4, vram_peak='12 GiB'), self.receipt('slow.md', gpu_busy=0.4, vram_peak='9 GiB')
        rng, why, must = {'pack_rng': 'per-run'}, {'perf_exempt': 'reads from a disk'}, dict(problem='must pack 8-16 runs per process')
        few = {'packed': 4, **rng}
        for said, free, expected in (({}, None, must), ({'packed': 8, **rng, 'perf_receipt': half}, None, {}), ({'packed': 8}, None, dict(problem='packed=8 requires `# pack_rng=per-run`')),
                                     ({'packed': 8, 'pack_rng': 'same'}, None, dict(problem='packed=8 requires')), ({'packed': 16, **rng}, None, {}), ({'packed': 17, **rng}, None, dict(warning='packed=17 > 16')),
                                     (few, None, {}), ({'packed': 1}, None, {}), ({'packed': 2}, None, dict(problem='packed=2 requires')),
                                     ({**few, 'perf_receipt': half}, None, must), ({**few, 'perf_receipt': half}, 0, must), ({**few, 'perf_receipt': half}, 1, {}),
                                     ({**few, 'perf_receipt': large, 'gpu_gib': 14, **why}, None, dict(skipped=['perf_exempt'])), ({**few, 'perf_receipt': slow, **why}, 1, {**must, 'skipped': ['perf_exempt']}),
                                     ({'pack_exempt': 'each run depends on the last'}, None, dict(skipped=['pack_exempt'])), ({'pack_exempt': 'no'}, None, must)):
            with self.subTest(said, free=free):
                self.check(self.ask(self.job(kind='train-small', **{'gpu_gib': 11, 'perf_receipt': busy, **said}), free_cards=free), **expected)
        for receipt in (None, self.receipt('empty.md', gpu_busy=None, vram_peak=None)):
            self.assertIn(must['problem'], ''.join(self.ask(self.job(kind='train-small', gpu_gib=11, perf_receipt=receipt, **few), free_cards=1)['problems']))
        two = [self.job(f'tune-{i}', 'train-small', 11, packed=4, pack_rng='per-run', perf_receipt=half) for i in 'ab']
        self.assertEqual(len(self.ask(*two, free_cards=1)['problems']), 2, 'there is a free GPU for one of them')
        self.assertEqual(self.ask(*two, free_cards=2)['problems'], [])
        self.check(self.ask(self.job('tune-smoke', 'train-small', 11, est_h=0.2, packed=1)))

    def test_half_of_a_gpu_needs_more_than_words(self):
        half = self.receipt(vram_peak='14/24 GiB', gpu_busy=0.9)
        for kind, size in (('train-small', None), ('train-large', None), ('eval', None), ('train-large', 24)):
            with self.subTest(kind):
                answer = self.ask(self.job(kind=kind, gpu_gib=17, ckpts=4, perf_receipt=half, pack_exempt='two do not fit', fields={'slot_gib': size} if size else None))
                self.check(answer, problem='[PACK_DEAD_ZONE_UNPROVEN]: vram_frac=0.583')
        words = {'pack_exempt': 'two do not fit'}
        self.check(self.ask(self.job(gpu_gib=17, perf_receipt=half)))
        for size in (18, 80):
            self.check(self.ask(self.job(gpu_gib=17, perf_receipt=half, **words, fields={'slot_gib': size})))
        self.check(self.ask(self.job(gpu_gib=11, perf_receipt=self.receipt('unknown.md', vram_peak='10 GiB'), **words)))
        self.check(self.ask(self.job(kind='cpu', gpu_gib=0, workers='auto', perf_receipt=half, **words)))
        self.check(self.ask(self.job(**words)), problem='missing `# perf_receipt=<path>`')
        self.check(self.ask(self.job(perf_receipt=self.receipt('unknown.md', vram_peak=None, slot_gib=24), **words)), problem='vram_peak missing')

    def test_an_evaluation_takes_several_checkpoints_at_once(self):
        rec, many = self.receipt(), dict(problem='batch has 9 checkpoints but job evaluates only 1')
        for said, expected in (({}, dict(problem='kind=eval requires `# ckpts=N`')), ({'ckpts': 1}, {}), ({'ckpts': 1, 'parent_ckpts': 9}, many), ({'ckpts': 4, 'parent_ckpts': 9}, {}),
                               ({'ckpts': 1, 'parent_ckpts': 9, 'ckpt_exempt': 'each needs its own data'}, dict(skipped=['ckpt_exempt'])), ({'ckpts': 1, 'parent_ckpts': 9, 'ckpt_exempt': 'no'}, many)):
            with self.subTest(said):
                self.check(self.ask(self.job(kind='eval', perf_receipt=rec, **said)), **expected)
        jobs = [self.job(f'eval-{i}', 'eval', perf_receipt=rec, ckpts=1) for i in range(4)]
        self.assertEqual((len(self.ask(*jobs[:3])['problems']), len(self.ask(*jobs)['problems'])), (0, 4))

    def test_workers_and_requests(self):
        mismatch, few = dict(problem='does not match requested --cpu 4'), dict(problem='kind=api requires `# concurrency=N` (N>=8')
        for kind, said, expected in (('cpu', {}, dict(problem='kind=cpu requires `# workers=` (matching --cpu 4')), ('cpu', {'workers': 4}, {}), ('cpu', {'workers': 8}, mismatch),
                                     ('cpu', {'workers': 'x'}, mismatch), ('cpu', {'workers': '$XP_CPU'}, {}), ('cpu', {'workers': '${XP_CPU}'}, {}), ('cpu', {'workers': 'auto'}, {}),
                                     ('cpu', {'cpu': 1, 'workers': 1}, dict(warning='workers=1 single process')), ('cpu', {'cpu': None, 'workers': 1}, dict(warning='workers=1 single process')),
                                     ('api', {'concurrency': 8}, {}), ('api', {'concurrency': 7}, few), ('api', {}, few), ('api', {'concurrency_exempt': 'one call at a time'}, dict(skipped=['concurrency_exempt'])),
                                     ('api', {'concurrency': 64, 'stream_predictions': None}, dict(warning='stream_predictions'))):
            with self.subTest(kind, **said):
                said = {'cpu': 4, **({'stream_predictions': 'answers.jsonl'} if kind == 'api' else {}), **said}
                self.check(self.ask(self.job(kind=kind, gpu_gib=0, **said)), **expected)


class ReceiptTests(GateCase):
    def test_a_gpu_job_needs_one(self):
        self.check(self.ask(self.job()), problem='1 GPU job(s) (tune-a) missing `# perf_receipt=<path>`')
        self.check(self.ask(*(self.job(f'tune-{i}') for i in range(5))), problem='5 GPU job(s) (tune-0, tune-1, tune-2, tune-3...) missing')
        self.check(self.ask(self.job(perf_receipt='gone.md')), problem='receipt file gone.md does not exist')
        self.check(self.ask(self.job(perf_receipt=self.receipt() + ' (of the whole family)')))
        self.check(self.ask(self.job(perf_receipt=self.root / self.receipt())))

    def test_what_is_wrong_with_a_receipt_is_said_once(self):
        jobs = [self.job(f'tune-{i}', perf_receipt='r.md') for i in 'ab']
        for changes, problem in (({'amp': None}, 'r.md: amp missing or still a placeholder'), ({'amp': '<on|off>'}, 'r.md: amp missing'), ({'amp': 'off'}, 'r.md: amp must be on/yes or `off/n/a -- <reason>`'),
                                 ({'amp': 'off -- a CPU model'}, None), ({'gpu_busy': 'high'}, 'r.md: gpu_busy must include'), ({'step_s': 'fast'}, 'r.md: step_s must include'), ({'vram_peak': 'all'}, 'r.md: vram_peak must include')):
            with self.subTest(changes):
                self.receipt(**changes)
                self.check(self.ask(*jobs), problem=problem)

    def test_the_gpu_and_the_cpu_have_to_be_busy(self):
        slow, both, bound = 'optimize per checklist first', 'both CPU and GPU underutilized', 'CPU-bound GPU noisy neighbor'
        why, exempt = {'perf_exempt': 'reads from a disk'}, ['perf_exempt']
        for changes, said, problems, skipped in (
                ({'gpu_busy': 0.5, 'cpu_util': 0.3}, {}, [], []), ({'gpu_busy': 0.4}, {}, [slow], []), ({'gpu_busy': 0.4}, why, [], exempt), ({'gpu_busy': 0.4}, {'perf_exempt': 'io'}, [slow], []), ({'gpu_busy': 0.4}, {'perf_exempt': 'once'}, [], exempt),
                ({'gpu_busy': 0.4, 'cpu_util': 0.7}, why, [], exempt), ({'cpu_util': None}, {}, ['is missing cpu_util'], []),
                ({'gpu_busy': 0.4, 'cpu_util': 0.3}, why, [both], exempt), ({'gpu_busy': 0.4, 'cpu_util': 0.3}, {}, [slow, both], []),
                ({'gpu_busy': 0.4, 'cpu_util': 0.3, 'serial_reason': 'one long chain of steps'}, why, [], exempt), ({'gpu_busy': 0.4, 'cpu_util': 0.3, 'serial_reason': 'serial'}, why, [both], exempt),
                ({'gpu_busy': 0.2}, why, [], exempt), ({'gpu_busy': 0.2}, {**why, 'est_h': 5}, [bound], []), ({'gpu_busy': 0.3}, {**why, 'est_h': 5}, [], exempt),
                ({'gpu_busy': 0.2, 'cpu_util': 0.3, 'serial_reason': 'one long chain of steps'}, {**why, 'est_h': 5}, [], exempt),
                ({'gpu_busy': 0.2, 'decouple_reason': 'the simulator shares its memory'}, {**why, 'est_h': 5}, [], exempt), ({'gpu_busy': 0.2, 'decouple_reason': '<reason>'}, {**why, 'est_h': 5}, [bound], []),
                ({'gpu_busy': 0.2, 'decouple_reason': 'the simulator shares its memory'}, {'est_h': 5}, [bound], [])):
            with self.subTest(changes, **said):
                answer = self.ask(self.job(perf_receipt=self.receipt(step_s='9 s/sample', **changes), **said))
                self.assertEqual(len(answer['problems']), len(problems), answer['problems'])
                for problem, part in zip(answer['problems'], problems):
                    self.assertIn(part, problem)
                self.assertEqual([rule for rule, _ in answer['exempts']], skipped)

    def test_it_asks_for_as_much_memory_as_it_needs(self):
        exempt, unlike = {'vram_exempt': 'longer texts than the probe'}, dict(about_receipt='[VRAM_RECEIPT_MISMATCH]: receipt r.md (vram_peak=20 GiB) does not match this job (dtype mismatch (receipt bf16 vs job fp16))')
        for asked, changes, said, expected in (
                (23, {}, {}, {}), (19, {}, {}, dict(about_receipt='requested --gpu-gib 19 is below receipt r.md vram_peak=20 GiB (recommend >=22 GiB)')), (19, {}, exempt, {}),
                (25, {}, {}, {}), (26, {}, {}, dict(problem='VRAM cross-tier overbook -- requested --gpu-gib 26 (40G tier), while receipt r.md measured vram_peak=20 GiB; recommend 22 GiB (22G tier)')),
                (26, {}, exempt, dict(skipped=['vram_exempt'])), (18, {'vram_peak': '10 GiB'}, {}, dict(problem='VRAM excessive overbook -- requested --gpu-gib 18')), (17, {'vram_peak': '10 GiB'}, {}, {}),
                (68, {'vram_peak': '50 GiB'}, {}, dict(problem='VRAM excessive overbook -- requested --gpu-gib 68')), (67, {'vram_peak': '50 GiB'}, {}, {}), (40, {'weights_gib': 30, 'vram_peak': '34 GiB'}, {}, {}),
                (23, {'vram_peak': '0 GiB'}, {}, {}), (40, {'gpu_busy': 0.4}, {}, dict(problem='optimize per checklist first')), (26, {'gpu_busy': 0.4}, {'perf_exempt': 'reads from a disk'}, dict(problem='cross-tier', skipped=['perf_exempt'])),
                (100, {'vram_peak': '60 GiB'}, {}, dict(problem='(130G tier), while receipt r.md measured vram_peak=60 GiB; recommend 69 GiB (78G tier)')),
                (140, {'vram_peak': '60 GiB'}, {}, dict(problem='(>130G tier)')),
                (30, {'weights_gib': 30, 'vram_peak': '34 GiB'}, {}, dict(problem='model weights exceed request -- --gpu-gib 30 <= receipt r.md weights_gib=30 GiB (no headroom for KV cache/activations); raise --gpu-gib to >=40 GiB')),
                (30, {'weights_gib': 30, 'vram_peak': '34 GiB'}, exempt, dict(skipped=['vram_exempt'])),
                (40, {'dtype': 'bf16'}, {'why': 'x', 'script': 'run --dtype fp16'}, unlike), (40, {'dtype': 'bf16'}, {'script': 'run --dtype fp16', **exempt}, dict(skipped=['vram_exempt'])),
                (40, {'vram_peak[phi4/bf16]': 33}, {'script': 'run phi4 --dtype bf16'}, {}), (70, {'vram_peak[phi4/bf16]': 33}, {'script': 'run phi4 --dtype bf16'}, dict(problem='r.md (profile phi4/bf16) measured vram_peak=33 GiB'))):
            with self.subTest(asked, **changes, **said):
                self.check(self.ask(self.job(gpu_gib=asked, perf_receipt=self.receipt(**changes), **said)), **expected)

    def test_a_whole_gpu_is_used(self):
        under, skipped = dict(problem='[UNDERPACKED_SINGLE_SLOT_PROBE]: single-slot receipt r.md uses vram_peak=20/40 GiB (50% < 80%) and gpu_busy=0.60 < 0.65'), dict(skipped=['underpacked_waiver'])
        for changes, said, expected in (
                ({}, {}, {}), ({'slot_gib': 40}, {}, under), ({}, {'exclusive_gpu': 1}, under), ({'slot_gib': 40}, {'gpus': 2}, {}), ({'slot_gib': 40, 'gpu_busy': 0.65}, {}, {}), ({'slot_gib': 25}, {}, {}),
                ({'vram_peak': '18/24 GiB'}, {'gpu_gib': 20}, dict(problem='uses vram_peak=18/24 GiB (75% < 80%)')), ({'vram_peak': '18/24 GiB'}, {'gpu_gib': 19}, {}),
                ({'slot_gib': 40}, {'underpacked_waiver': 'all the data there is'}, skipped), ({'slot_gib': 40}, {'pack_exempt': 'one'}, under), ({'slot_gib': 40, 'serial_reason': 'one after the other'}, {}, skipped),
                ({'slot_gib': 40, 'underpacked_waiver': '<reason>'}, {}, under)):
            with self.subTest(changes, **said):
                self.check(self.ask(self.job(perf_receipt=self.receipt(**{'vram_peak': '20/40 GiB', 'gpu_busy': 0.6, **changes}), **said)), **expected)
        self.receipt(vram_peak='20/24 GiB', slot_gib=None, gpu_busy=0.6)
        self.check(self.ask(self.job(perf_receipt='r.md')))

    def test_it_takes_as_long_as_the_receipt_says(self):
        steps, clips, epochs = (self.receipt(f'{unit}.md', step_s=f'4 s/{unit}') for unit in ('step', 'clip', 'epoch'))
        for rec, said, fields in ((steps, {'steps': 2000}, {}), (clips, {}, {'clips': 2000}), (clips, {}, {'manifest_clips': 2000, 'clips': 1}), (epochs, {}, {'epochs': 2000}), (steps, {'steps': 1000, 'packed': 2}, {})):
            with self.subTest(rec, **said, **fields):
                if said.get('packed'):
                    self.receipt(rec, step_s='4 s/step (packed=1)')
                self.check(self.ask(self.job(est_h=2, perf_receipt=rec, **said, fields=fields)))
                self.check(self.ask(self.job(est_h=1, perf_receipt=rec, **said, fields=fields)), warning='[ETA_RECEIPT_MISMATCH]: declared est_h=1h differs by 2.2x (underestimate)')
        self.check(self.ask(self.job('tune-smoke', est_h=0.1, perf_receipt=self.receipt(step_s='4 s/step'), steps=2000)))

    def test_a_large_submission_needs_more(self):
        missing = [f'r.md: {key} missing or still a placeholder' for key in FULL]
        for kind, changes, absent in (('train-large', {}, [*missing, 'r.md: bf16 missing or still a placeholder']), ('train-large', FULL, ['r.md: bf16 missing or still a placeholder']), ('train-large', LARGE, []),
                                      ('eval', {}, missing), ('eval', FULL, []), ('llm-serve', FULL, ['r.md: concurrency missing or still a placeholder', 'r.md: prefix_cache missing or still a placeholder',
                                                                                                      'r.md: tp_instances missing or still a placeholder']), ('llm-serve', SERVING, []),
                                      ('eval', {**FULL, 'fusion': 'maybe'}, ['r.md: fusion must start with no/yes: no with reason, or yes with before/after step/s and speedup'])):
            with self.subTest(kind, **changes):
                job = self.job(kind=kind, est_h=15, ckpts=4, perf_receipt=self.receipt(step_s='9 s/sample', **changes))
                answer = self.ask(job)
                self.check(answer, problem='GPU batch estimated 15.0 GPU-h >= 15; receipt invalid:' if absent else None)
                self.assertEqual([line.strip() for line in ''.join(answer['problems']).split('\n  ')[1:1 + len(absent)]], absent)
        usual = self.ask(self.job(kind=None, est_h=15, perf_receipt=self.receipt(step_s='9 s/sample')))['problems']
        self.assertEqual((len(usual), [f'r.md: {key}' in usual[1] for key in (*FULL, 'bf16')]), (2, [True] * 4 + [False]))
        small = self.job(est_h=8, perf_receipt=self.receipt(step_s='9 s/sample'))
        self.check(self.ask(small))
        self.check(self.ask(small, prior_gpu_h=7), problem='GPU batch estimated 8.0 + 7.0 active on card GPU-h >= 15')
        self.check(self.ask(self.job(est_h=8, perf_receipt='r.md', perf_exempt='only this once'), prior_gpu_h=7), skipped=['perf_exempt'])
        self.check(self.ask(self.job(kind='cpu', gpu_gib=0, workers='auto', perf_exempt='not about the other job'), small, prior_gpu_h=7), problem='GPU-h >= 15')
        self.check(self.ask(self.job(kind='cpu', gpu_gib=0, workers='auto'), prior_gpu_h=20))
        probes = [self.job(f'kind{i}-smoke', est_h=0.5) for i in range(30)]
        self.check(self.ask(*probes), problem='GPU batch estimated 15.0 GPU-h >= 15; missing `# perf_receipt=<path>` (fields: n1_step_s, top_ops, fusion, equiv_test, bf16, compile)')


class ProbeTests(GateCase):
    def test_a_short_run_that_measures_needs_no_receipt(self):
        for said, problem in (({'name': 'tune-smoke'}, None), ({'perf_probe': 1}, None), ({'perf_probe': 'no'}, 'missing `# perf_receipt=<path>`'), ({'perf_probe': 1, 'est_h': 0.5}, None), ({'perf_probe': 1, 'est_h': 0.52}, 'perf probe estimated 0.52 GPU-h > 0.5'),
                              ({'perf_probe': 1, 'est_h': None}, 'perf probe estimated 1.00 GPU-h > 0.5')):
            with self.subTest(said):
                self.check(self.ask(self.job(**{'est_h': 0.3, **said})), problem=problem)
        low = self.receipt(vram_peak='20/40 GiB', gpu_busy=0.6)
        self.check(self.ask(self.job('tune-smoke', est_h=0.1, perf_receipt=low)), problem='[UNDERPACKED_SINGLE_SLOT_PROBE]')
        self.check(self.ask(self.job('tune-smoke', est_h=0.1, perf_receipt=low, gpus=2)))
        for missing in ('vram_peak', 'gpu_busy', 'slot_gib'):
            self.check(self.ask(self.job('tune-smoke', est_h=0.1, perf_receipt=self.receipt(**{'vram_peak': '20 GiB', 'gpu_busy': 0.6, 'slot_gib': 40, missing: None}))))

    def test_two_a_day_are_enough(self):
        now = time.time()
        before = dict(card='c', perf_probe=1, submit_ts=now - 3600, state='done', tries=1)
        names = [f'tune-v{i}' for i in (1, 2)]
        probe, limit = self.job('tune-v3', est_h=0.1, perf_probe=1, card='c'), 'family tune on card c already used 2 perf probes in 24h (limit 2)'
        for change, problem in (({}, limit), ({'card': 'd'}, None), ({'submit_ts': now - 90000}, None), ({'state': 'cancelled', 'tries': 0}, None), ({'state': 'cancelled'}, limit), ({'state': 'pending', 'tries': 0}, limit), ({'perf_probe': None}, None)):
            with self.subTest(change):
                self.check(self.ask(probe, tasks={name: {**before, **change} for name in names}), problem=problem)
        self.check(self.ask(probe, tasks={names[0]: before}))
        self.check(self.ask(self.job('tune-v4', est_h=0.1, perf_probe=1, card='c', probe_exempt='the others measured nothing'), tasks=dict.fromkeys(names, before)), skipped=['probe_exempt'])
        three = [self.job(f'tune-smoke-v{i}', est_h=0.1) for i in (1, 2, 3)]
        self.check(self.ask(*three), problem='tune-smoke-v3: family tune-smoke on card - already used 2')


class IdleFamilyTests(GateCase):
    def setUp(self):
        super().setUp()
        self.mark = time.time() - 1000
        folder = self.root / 'state' / '_xpool' / 'perf'
        folder.mkdir(parents=True)
        (folder / 'idle_families.json').write_text(json.dumps({'tune': dict(first_ts=self.mark, evidence=[dict(task='tune-v1', gpu_busy=0.04, cores=1, granted=16)])}))

    def test_after_an_idle_gpu_the_receipt_has_to_be_new_and_good(self):
        for changes, age, problem in ((None, 0, 'family tune was flagged GPU-idle at'), ({}, 2000, 'receipt r.md predates the idle mark'), ({}, 0, None), ({'gpu_busy': 0.4}, 0, 'receipt r.md has gpu_busy=0.4 < 0.5'),
                                      ({'gpu_busy': None}, 0, 'receipt r.md has gpu_busy=None')):
            with self.subTest(changes, age=age):
                if changes is not None:
                    os.utime(self.root / self.receipt(**changes), (time.time() - age,) * 2)
                answer = self.ask(self.job('tune-v2', perf_receipt='r.md' if changes is not None else None))
                self.check(answer, problem=problem)
                if problem:
                    self.assertIn('(tune-v1: gpu_busy=0.04, cpu=1/16)', answer['problems'][0])
        self.check(self.ask(self.job('tune-v2', perf_receipt='gone.md')), problem='receipt gone.md does not exist, so re-measure')
        self.check(self.ask(self.job('other-v2', perf_receipt=self.receipt())))
        del os.environ['XSCHED_ALLOW_LEGACY_RECEIPT']
        self.check(self.ask(self.job('tune-v2', perf_receipt='r.md')))

    def test_many_slow_evaluations_are_all_right_if_they_say_why(self):
        said = dict(kind='eval', ckpts=4, perf_exempt='reads many small files')
        slow = dict(gpu_busy=0.15, serial_reason='one long chain of steps', scale_out_ready='true')
        self.check(self.ask(self.job('tune-v2', perf_receipt=self.receipt(**slow), **said)), skipped=['perf_exempt'])
        for changes, others in (({'gpu_busy': 0.14}, {}), ({'serial_reason': None}, {}), ({'scale_out_ready': 'no'}, {}), ({}, {'perf_exempt': None}), ({}, {'kind': 'train-large'})):
            with self.subTest(changes, **others):
                self.check(self.ask(self.job('tune-v2', perf_receipt=self.receipt(**{**slow, **changes}), **{**said, **others})), problem='< 0.5: parallelize')

    def test_a_signed_receipt_has_to_be_new_too(self):
        (self.root / 'signed.json').write_text(json.dumps(signed_receipt()))
        job = self.job('tune-v2', gpu_gib=64, perf_receipt='signed.json')
        self.check(self.ask(job))
        os.utime(self.root / 'signed.json', (self.mark - 1000,) * 2)
        self.check(self.ask(job), problem='receipt signed.json predates the idle mark')
        (self.root / 'signed.json').write_text(json.dumps(signed_receipt(verdict='FAIL')))
        self.check(self.ask(job), problem='[RECEIPT_PROBE_FAILED]')


class SignedTests(GateCase):
    """Without $XSCHED_ALLOW_LEGACY_RECEIPT, perf_kit has to have measured and signed a receipt. What is in it is for test_probe_receipt.py."""

    def setUp(self):
        super().setUp()
        del os.environ['XSCHED_ALLOW_LEGACY_RECEIPT']

    def signed(self, script=None, **changes):
        (self.root / 'signed.json').write_text(json.dumps(signed_receipt(script, **changes)))
        return 'signed.json'

    def test_who_needs_one(self):
        rec, unsigned = self.receipt(), '[RECEIPT_UNSIGNED_OR_MANUAL]'
        for said, problem in (({}, unsigned), ({'kind': 'llm-serve'}, None), ({'kind': 'llm-serve', 'perf_runner': 'train_runner'}, unsigned), ({'kind': 'llm-serve', 'signed_probe': 'yes'}, unsigned),
                              ({'perf_receipt': None}, '[RECEIPT_MISSING]: signed Kineto probe receipt missing (est_h=1.0'), ({'perf_receipt': None, 'est_h': 0.2, 'items': 2}, 'batch_count=2')):
            with self.subTest(said):
                self.check(self.ask(self.job(**{'perf_receipt': rec, **said})), problem=problem)
        for receipt in (rec, None):
            self.check(self.ask(self.job(est_h=0.05, perf_receipt=receipt)), about_receipt='fast probe exemption applied')
        answer = self.ask(self.job(est_h=0.2))
        self.check(answer, problem='missing `# perf_receipt=<path>`', about_receipt='no probe receipt supplied for short single-job run')

    def test_runs_that_measure(self):
        probe = dict(name='tune-smoke', est_h=0.1)
        self.check(self.ask(self.job(**probe, perf_runner='train_runner')))
        self.check(self.ask(self.job(**probe, perf_runner='train_runner', perf_receipt=self.receipt())), about_receipt=None, problem='[RECEIPT_UNSIGNED_OR_MANUAL]')
        self.check(self.ask(self.job(**probe, perf_receipt=self.signed(verdict='FAIL'))), problem='[RECEIPT_PROBE_FAILED]')

    def test_a_signed_one_needs_nothing_else(self):
        for said in ({'kind': 'train-large'}, {'kind': 'llm-serve'}, {'est_h': 20}):
            self.check(self.ask(self.job(**{'gpu_gib': 64, 'perf_receipt': self.signed(), **said})))
        tampered = {**signed_receipt(), 'vram_frac': 0.83}
        (self.root / 'signed.json').write_text(json.dumps(tampered))
        for kind in ('train-large', 'llm-serve'):
            for env in ({}, {'XSCHED_ALLOW_LEGACY_RECEIPT': '1'}):
                with self.subTest(kind, **env), mock.patch.dict(os.environ, env):
                    self.check(self.ask(self.job(kind=kind, gpu_gib=64, perf_receipt='signed.json')), problem='[RECEIPT_INVALID_SIG]')

    def test_it_is_for_this_script_and_this_gpu(self):
        for name in ('train.py', 'other.py'):
            (self.root / name).write_text(f'print({name!r})')
        self.signed(self.root / 'train.py')
        self.check(self.ask(self.job(gpu_gib=64, perf_receipt='signed.json', probe_script='train.py')))
        self.check(self.ask(self.job(gpu_gib=64, perf_receipt='signed.json', probe_script='other.py')), problem='[SCRIPT_SHA_MISMATCH]')
        self.signed(vram_peak_gib=45.0, slot_usable_gib=50.0, vram_frac=0.9)
        self.check(self.ask(self.job(gpu_gib=45, perf_receipt='signed.json')))
        answer = self.ask(self.job(gpu_gib=45, perf_receipt='signed.json', fields={'slot_gib': 78}, pack_exempt='two do not fit'))
        self.check(answer, problem="without valid two_slot_evidence (two_slot_evidence must be a non-empty JSON object); free-text pack_exempt='two do not fit' is rejected")
        with mock.patch.object(signed_receipts.probe_receipt_gate, 'check_probe_receipt', wraps=signed_receipts.probe_receipt_gate.check_probe_receipt) as look:
            self.ask(self.job(est_h=2, gpus=2, items=10))
        self.assertEqual({key: look.call_args.kwargs[key] for key in ('est_h', 'batch_count', 'gpu_count', 'script_path', 'slot_gib')}, dict(est_h=2, batch_count=10, gpu_count=2, script_path=None, slot_gib=None))

    def test_without_them(self):
        job = self.job(perf_receipt=self.receipt())
        for name, value in (('XSCHED_REQUIRE_SIGNED_PROBE', '0'), ('XSCHED_ALLOW_LEGACY_RECEIPT', 'yes')):
            with self.subTest(name), mock.patch.dict(os.environ, {name: value}):
                self.check(self.ask(job))
                self.assertIn(f'bypassed ({name}={value})', self.stderr.getvalue())
                self.assertEqual(signed_receipts.switched_off(), f'{name}={value}')
                self.ask(self.job(kind='cpu', gpu_gib=0, workers='auto'))
                self.assertEqual(self.stderr.getvalue(), '')
        self.ask(job)
        self.assertEqual(self.stderr.getvalue(), '')


class AfterwardsTests(GateCase):
    def test_what_the_hub_gets_to_know(self):
        self.receipt(gpu_busy='83% @ gpu-node-a')
        jobs = [self.job('tune-smoke', packed=8, perf_receipt='r.md (shared)'), self.job('b', None, script='echo'), self.job('c', None, fields=dict(kind='Eval', perf_receipt='r.md')),
                self.job('d', None, perf_receipt='gone.md')]
        perf_gate.stamp_spec_metadata(jobs, str(self.root), extra=dict(perf_probe=''))
        self.assertEqual([job['header'] for job in jobs], [dict(kind='train-large', perf_receipt='r.md', receipt_gpu_busy=0.83, packed=8, perf_probe=1), {},
                                                           dict(kind='eval', perf_receipt='r.md', receipt_gpu_busy=0.83), dict(perf_receipt='gone.md')])
        self.assertEqual([job.get('kind') for job in jobs], ['train-large', None, 'eval', None])
        perf_gate.stamp_spec_metadata(jobs[1:2], str(self.root), extra=dict(kind='cpu', packed='2', perf_probe='1', perf_receipt='r.md'))
        self.assertEqual(jobs[1]['header'], dict(kind='cpu', perf_receipt='r.md', receipt_gpu_busy=0.83, packed=2, perf_probe=1))

    def test_what_is_kept_about_it(self):
        jobs = [self.job(name, fields=dict(line='bio', card='c')) for name in 'ab']
        with mock.patch.object(perf_gate.hooks, 'notify') as notify, mock.patch.object(perf_gate.hooks, 'audit_log') as audit:
            perf_gate.record(jobs, header, dict(problems=['p'], receipt_warnings=['g'], exempts=[('x', 'y')], gpu_h=1))
            notify.assert_called_once_with('perf_reject', 'Performance gate rejected 2 job(s): p', line='bio', digest=True, extra=dict(tasks=['a', 'b'], card='c'))
            audit.assert_not_called()
            for gpu_h, digest in ((1, True), (15, False)):
                notify.reset_mock()
                perf_gate.record(jobs, header, dict(problems=[], receipt_warnings=['g'], exempts=[('perf_exempt', 'only once'), ('x', 'y')], gpu_h=gpu_h), actor='me')
                text = f'Skipped performance gate: 2 job(s) (a..., card c, est {gpu_h:.1f} GPU-h) perf_exempt=only once; x=y'
                self.assertEqual(notify.call_args_list, [mock.call('perf_receipt_grace', 'Performance receipt warnings: g', line='bio', digest=True), mock.call('perf_exempt', f'[me] {text}', line='bio', digest=digest)])
                audit.assert_called_with('me', text, job='a', line='bio', card='c')
            for env, who in (({'XP_ACTOR': 'an agent'}, 'an agent'), ({'XP_ACTOR': ''}, 'xctl')):
                with mock.patch.dict(os.environ, env):
                    perf_gate.record([self.job('a')], header, dict(problems=[], receipt_warnings=[], exempts=[('x', 'y')], gpu_h=1))
                audit.assert_called_with(who, 'Skipped performance gate: 1 job(s) (a, card -, est 1.0 GPU-h) x=y', job='a', line='', card='')
            notify.reset_mock()
            perf_gate.record([], header, dict(problems=[], receipt_warnings=[], exempts=[], gpu_h=0))
            notify.assert_not_called()

    def test_nothing_is_said_twice(self):
        del os.environ['XSCHED_ALLOW_LEGACY_RECEIPT']
        jobs = [self.job(f'tune-{i}', 'eval', est_h=0.05, perf_receipt=self.receipt(), ckpts=1, ckpt_exempt='each needs its own data') for i in 'ab']
        self.check(self.ask(*jobs[:1]), about_receipt='fast probe exemption applied', skipped=['ckpt_exempt'])
        os.environ['XSCHED_ALLOW_LEGACY_RECEIPT'] = '1'
        self.check(self.ask(*jobs), skipped=['ckpt_exempt'])

    def test_what_unfinished_jobs_of_a_card_need(self):
        task = dict(card='a', state='running', gpu_gib=8, est_s=7200)
        tasks = dict(one=task, two={**task, 'state': 'pending', 'items': 3}, other={**task, 'card': 'b'}, done={**task, 'state': 'done'}, cpu={**task, 'gpu_gib': 0}, unknown={**task, 'est_s': 0})
        self.assertEqual(perf_gate.prior_card_gpu_h(tasks, {'a'}), 2 + 6 + 1)
        self.assertEqual(perf_gate.prior_card_gpu_h(None, {'a'}), 0)


if __name__ == '__main__':
    unittest.main()
