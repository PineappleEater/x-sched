"""Plan JSON loading for `xctl plan`: defaults, fold expansion, retries, halving and validation."""
import json
import os
import tempfile
import unittest

from x_sched.client import job_spec
from x_sched.kernel import xctl


class PlanSpecsTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)

    def write(self, plan, name='plan.json'):
        p = os.path.join(self.td.name, name)
        with open(p, 'w', encoding='utf-8') as fh:
            json.dump(plan, fh)
        return p

    def test_defaults_folds_retries_and_line_card(self):
        with open(os.path.join(self.td.name, 'train.sh'), 'w', encoding='utf-8') as fh:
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


class CliSurfaceTests(unittest.TestCase):
    def test_legacy_migration_subcommand_is_gone(self):
        with self.assertRaises(SystemExit):
            xctl.main(['import-v3', '--db', 'x', '--blobs', 'y'])
        self.assertNotIn('import-v3', xctl.__doc__)


if __name__ == '__main__':
    unittest.main()
