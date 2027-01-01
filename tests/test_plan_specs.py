"""Files with many jobs."""
import contextlib
import io
import json
import os
import unittest

from support.home import new_folder

from x_sched.client import job_spec
from x_sched.gates import directives
from x_sched.kernel.schema import header, task_from_header


class PlanSpecsTests(unittest.TestCase):
    def setUp(self):
        self.td = new_folder(self)

    def write(self, plan, name='plan.json'):
        p = os.path.join(self.td, name)
        with open(p, 'w', encoding='utf-8') as fh:
            json.dump(plan, fh)
        return p

    def test_defaults_folds_retries_and_line_card(self):
        with open(os.path.join(self.td, 'train.sh'), 'w', encoding='utf-8') as fh:
            fh.write('#!/bin/bash\npython train.py\n')
        p = self.write({
            'version': 1, 'name': 'grid', 'line': 'line-a', 'card': 'card-7', 'retry': {'max_attempts': 3},
            'defaults': {'gpu_gib': 8, 'est_h': 0.5, 'pools': 'alpha'},
            'jobs': [
                {'name_tpl': 'exp-f{fold}', 'expand_folds': [0, 1, 2], 'script': 'train.sh', 'after': 'prep'},
                {'name': 'prep', 'cmd': 'python prep.py', 'gpu_gib': 0, 'cpu': 4, 'resumable': True},
            ],
        })
        specs = job_spec.plan_specs(p)
        self.assertEqual([s['name'] for s in specs], ['exp-f0', 'exp-f1', 'exp-f2', 'prep'])
        h0 = specs[0]['header']
        self.assertEqual((h0['line'], h0['card'], h0['gpu_gib'], h0['cpu'], h0['max_retries']), ('line-a', 'card-7', 8, 2, 2))
        self.assertEqual(h0['pools'], ['pool:alpha'])
        self.assertEqual(h0['after'], ['prep'])
        self.assertIn('python train.py', specs[0]['script'])
        hp = specs[3]['header']
        self.assertEqual((hp['cpu'], hp['resumable']), (4, '1'))
        self.assertEqual(hp['gpu_gib'], 0)
        self.assertIn('cd "$XP_WORK"\npython prep.py', specs[3]['script'])

    def test_a_job_can_say_all_that_a_script_can(self):
        job = {'code': 'src, conf', 'env': 'torch', 'items': 4, 'expect_files': 2, 'outputs': ['out/'], 'vram_strict': True, 'resumable': False, 'anywhere': 'true', 'filler': 1, 'needs': [], 'code_sha': 'x', 'note': 'mine'}
        spec, = job_spec.plan_specs(self.write({'jobs': [{'name': 'a', 'cmd': 'true', **job}]}))
        self.assertEqual(spec['header'], dict(code=['src', 'conf'], env='torch', items=4, expect_files=2, outputs=['out/'], vram_strict='1', resumable='0', anywhere='1', filler=1))
        task = task_from_header('a', '# resumable=1', {**header('# resumable=1'), **spec['header']}, 0.0)
        self.assertEqual((task.items, task.resumable, task.filler, task.hdr['env'], task.hdr['code']), (4, False, True, 'torch', ['src', 'conf']))

    def test_everything_that_a_script_can_say_is_known(self):
        job = {**dict.fromkeys(directives.DIRECTIVES, '8'), 'elastic_yield': 1, 'kind': 'eval'}
        spec, = job_spec.plan_specs(self.write({'jobs': [{'name': 'a', 'cmd': 'true', **job}]}))
        self.assertEqual({k: str(v) for k, v in spec['header'].items()}, {k: str(v) for k, v in job.items()})

    def test_values_have_the_kind_that_the_hub_expects(self):
        for name, value, means in (('items', '3', 3), ('max_workers', '2', 2), ('filler', '0', 0), ('filler', True, 1), ('max_retries', False, 0), ('priority', 4.0, 4),
                                   ('cpu', 0.5, 0.5), ('gpu_gib', '6', 6.0), ('resumable', 'yes', '1'), ('exclusive_gpu', 'True', '1'), ('dep_local', False, '0'), ('dep_local', 0, '0'),
                                   ('anywhere', 'no', ''), ('anywhere', '0', ''), ('anywhere', 'if it must be', 'if it must be'), ('card', 12, '12'), ('outputs', ['a b', ' c'], ['a b', 'c']),
                                   ('after', 7, ['7'])):
            with self.subTest(name=name, value=value):
                spec, = job_spec.plan_specs(self.write({'jobs': [{'name': 'a', 'cmd': 'true', name: value}]}))
                found = spec['header'][name]
                self.assertEqual((found, type(found)), (means, type(means)))
        for name, value, why in (('env', {'LR': '1'}, 'takes one value.*Variables go into the command'), ('env', ['torch'], 'takes one value'), ('items', 'many', 'not a number'),
                                 ('items', 2.5, 'not a whole number'), ('items', 10 ** 9, 'out of range'), ('est_h', 'nan', 'not a number'), ('gpu_gib', -1, 'out of range')):
            with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, f"job a: header field {name}.*{why}"):
                job_spec.plan_specs(self.write({'jobs': [{'name': 'a', 'cmd': 'true', name: value}]}))

    def test_names_that_are_probably_mistakes(self):
        known = dict.fromkeys(('clips', 'manifest_clips', 'receipt_clips', 'epochs', 'base_epochs', 'base_packed', 'steps', 'max_steps', 'pin_mode', 'fold', 'note'), '1')
        with contextlib.redirect_stderr(io.StringIO()) as said:
            job_spec.plan_specs(self.write({'defaults': {'gpu_mem': 10}, 'jobs': [{'name': 'a', 'cmd': 'true', **known}, {'name': 'b', 'cmd': 'true', 'output': 'x'}]}))
        self.assertEqual(said.getvalue().splitlines(), ['Warning: plan job a: `gpu_mem` has no effect. Did you mean `gpu_gib`?', 'Warning: plan job b: `gpu_mem` has no effect. Did you mean `gpu_gib`?',
                                                        'Warning: plan job b: `output` has no effect. Did you mean `outputs`?'])

    def test_what_the_gates_ask_for_can_be_said_for_each_job(self):
        plan = {'kind': 'cpu', 'defaults': {'kind': 'eval', 'ckpts': 4}, 'jobs': [{'name': 'a', 'cmd': 'true'}, {'name': 'b', 'cmd': 'true', 'kind': 'train-small', 'packed': 8, 'perf_receipt': 'r.md', 'ckpts': ''}]}
        self.assertEqual([spec['header'] for spec in job_spec.plan_specs(self.write(plan))], [dict(kind='eval', ckpts='4'), dict(kind='train-small', packed=8, perf_receipt='r.md')])

    def test_halving_declarations_follow_fold_expansion(self):
        p = self.write({
            'line': 'line-a', 'halving': 'hp:val_loss:min:0.5:0.5',
            'jobs': [{'name_tpl': 'hp-c{fold}', 'expand_folds': [1, 2], 'cmd': 'true'},
                     {'name': 'summary', 'cmd': 'true', 'halving': False}],
        })
        specs = job_spec.plan_specs(p)
        self.assertTrue(all(s['header'].get('halving') for s in specs[:2]))
        self.assertNotIn('halving', specs[2]['header'])

    def test_invalid_plans_are_rejected(self):
        for bad in ({'jobs': {}}, {'jobs': [{'name': 'x'}]},
                    {'jobs': [{'name_tpl': 'no-fold', 'expand_folds': [0], 'cmd': 'true'}]},
                    {'jobs': [{'name_tpl': 'f{fold}', 'expand_folds': [0, 0], 'cmd': 'true'}]}):
            with self.assertRaises(ValueError):
                job_spec.plan_specs(self.write(bad))
        with self.assertRaises(SystemExit):
            job_spec.plan_specs(self.write({'jobs': [{'name': 'g', 'cmd': 'true', 'gate': {'expr': 'acc > 0.5'}}]}))
