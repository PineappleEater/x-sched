#!/usr/bin/env python3
"""Code snapshot guard regression tests:
1. xctl.auto_code AST recursive import + sys.path.insert sibling dir + static protocol file packing,
   plus LINT_CODE_IMPORT_UNRESOLVED warnings.
2. agent.missing_file_err_line (CODE_MISSING_FILE) + hub.breaker + gpu_idle_guard non-misattribution.
3. hub.py LINT_NEEDS_STAGE_ENV regex matching XK_STAGE_<ID>.
"""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from x_sched.client import code_trace, hub_api, send_code
from x_sched.gates import gpu_idle_guard as GIG
from x_sched.kernel import schema
from own_home import setUpModule  # noqa: F401
from test_nas_io_stall_guard import _make_agent, _make_hub


class CodeSnapshotAndStageEnvLintTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.td = self._td.name
        self.now = 1_800_000_000.0

    def tearDown(self):
        self._td.cleanup()

    def _build_topic_tree(self):
        def w(rel, text):
            fp = os.path.join(self.td, rel)
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            with open(fp, 'w', encoding='utf-8') as f:
                f.write(text)

        w('topics/demo/proposal/protocol-v6.md', '# Frozen Protocol\n')
        w('topics/demo/src/v5_models.py', 'import math\ndef base_fn(): return 1\n')
        w('topics/demo/src/v6_models.py', 'from v5_models import base_fn\ndef v6_fn(): return base_fn() + 1\n')
        w('topics/demo/src/hidden_local.py', 'def secret(): return 42\n')
        w('topics/demo/experiments/phase4/helper.py', 'def extract(): return []\n')
        w(
            'topics/demo/experiments/phase6/judge.py',
            'from pathlib import Path\n'
            'def verify():\n'
            '    p = Path(__file__).resolve().parents[2] / "proposal/protocol-v6.md"\n'
            '    return p.read_text()\n',
        )
        w(
            'topics/demo/experiments/phase6/run_entry.py',
            'import os, sys\n'
            'from pathlib import Path\n'
            'import torch, numpy, momentfm\n'
            'HERE = Path(__file__).resolve().parent\n'
            'TOPIC_DIR = HERE.parents[1]\n'
            'SRC_DIR = TOPIC_DIR / "src"\n'
            '_ext = os.environ.get("XK_STAGE_EXT", "")\n'
            'for p in (([os.path.join(_ext, "src")] if _ext else []) + [\n'
            '    str(HERE),\n'
            '    str(SRC_DIR),\n'
            '    str(TOPIC_DIR / "experiments" / "phase4"),\n'
            ']):\n'
            '    if p and p not in sys.path:\n'
            '        sys.path.insert(0, p)\n'
            'from judge import verify\n'
            'from v6_models import v6_fn\n'
            'from helper import extract\n',
        )

    def test_auto_code_ast_and_unresolved_lint(self):
        self._build_topic_tree()
        script = '#!/bin/bash\npython3 topics/demo/experiments/phase6/run_entry.py --epochs 10\n'
        res = code_trace.analyze_code_imports(script, self.td)
        paths = set(res['paths'])
        for exp in (
            'topics/demo/experiments/phase6/run_entry.py',
            'topics/demo/experiments/phase6/judge.py',
            'topics/demo/src/v6_models.py',
            'topics/demo/src/v5_models.py',
            'topics/demo/experiments/phase4/helper.py',
            'topics/demo/proposal/protocol-v6.md',
        ):
            self.assertIn(exp, paths)
        self.assertEqual(res['unresolved'], [])

        spec = {'name': 'demo-job', 'script': '# code=topics/demo/experiments/phase6\n' + script, 'header': {}}
        self.assertEqual(code_trace.check_code_imports([spec], root=self.td), [])
        with mock.patch.object(hub_api, 'post'):
            send_code.ship_code([spec], root=self.td, say=lambda text: None)
        self.assertLessEqual({'topics/demo/src/v6_models.py', 'topics/demo/proposal/protocol-v6.md'}, set(spec['header']['code']), 'they are sent as well')

        fp = os.path.join(self.td, 'topics/demo/experiments/phase6/dyn_entry.py')
        with open(fp, 'w', encoding='utf-8') as f:
            f.write('import sys, os\nsys.path.insert(0, os.environ.get("DYN", ""))\nimport hidden_local\nfrom ..missing_pkg import x\n')
        res2 = code_trace.analyze_code_imports('python3 topics/demo/experiments/phase6/dyn_entry.py\n', self.td)
        h2 = [u['hint'] for u in res2['unresolved']]
        self.assertTrue(any('hidden_local' in h and 'topics/demo/src/hidden_local.py' in h for h in h2), h2)
        self.assertTrue(any('..missing_pkg' in h for h in h2), h2)

    def test_code_missing_file_breaker_and_no_nas_misattribution(self):
        ag = _make_agent(self.td)
        os.makedirs(ag.path('logs'), exist_ok=True)
        work_rel = 'topics/demo/proposal/protocol-v6.md'
        with open(ag.path('logs', 'job-fnf.log'), 'w', encoding='utf-8') as f:
            f.write(f"FileNotFoundError: [Errno 2] No such file or directory: '{os.path.join(ag.work, work_rel)}'\n")
        self.assertTrue(ag.missing_file_err_line({'name': 'job-fnf'}).startswith(work_rel + ' | '))

        hub = _make_hub(self.td)
        alerts = []
        hub.alert = lambda msg, to='all': alerts.append((to, msg))
        res = hub.op_submit([{'name': 'demo-f0', 'script': '#!/bin/bash\n# line=line-a\n# gpu_gib=8\necho hi\n'}], self.now)
        self.assertEqual(res['accepted'], ['demo-f0'])
        t = hub.tasks['demo-f0']
        for i in range(2):
            a = schema.Attempt(f'demo-f0~{i + 1}', 'demo-f0', 'node-a', 'node-a/0', 'running', self.now - 5 + i)
            hub.attempts[a.id] = a
            hub.end_attempt(a, 1, self.now + i, f'CODE_MISSING_FILE: {work_rel} | FileNotFoundError')
        self.assertEqual(hub.breaker.fam_hold[t.family].get('kind'), 'code_missing')
        self.assertIn(f'code snapshot missing {work_rel}', alerts[-1][1])
        self.assertIn('not a storage I/O issue', alerts[-1][1])

        r = GIG.tick(
            {
                'tasks': {'demo-f0': {'gpu_gib': 16, 'line': 'line-a', 'family': 'demo-f'}},
                'attempts': {
                    'demo-f0~1': {'task': 'demo-f0', 'host': 'node-a', 'slot': 'node-a/0', 'state': 'failed',
                                  'reason': f'CODE_MISSING_FILE: {work_rel} | FileNotFoundError'},
                    'demo-f0~2': {'task': 'demo-f0', 'host': 'node-a', 'slot': 'node-a/0', 'state': 'running',
                                  'started_ts': self.now - 400,
                                  'receipt': {'gpu_busy_ratio': 0.0, 'cpu_cores_avg': 0.1, 'cpu_granted': 8.0,
                                              'window_s': 360, 'd_state_s': 350.0, 'd_state_streak_s': 350.0}},
                },
                'hosts': {'node-a': {'io_health': {'paused': True, 'stalled': True, 'mb_s': 0.5, 'path': '/nas'}}},
            },
            ws=self.td, now=self.now, post=lambda *a, **k: None, dump=lambda *a: '',
        )
        self.assertEqual(r['io_stall'], [])

    def test_hub_lint_needs_stage_env_accepts_xk_stage_prefixed_vars(self):
        hub = _make_hub(self.td)
        hub.artifacts['demo-packs'] = schema.Artifact('demo-packs', kind='dataset', bytes=1024)
        hub.replicas['demo-packs'] = {'pool:a': '/data/packs'}
        res_ok = hub.op_submit([{
            'name': 'stage-ok',
            'script': '#!/bin/bash\n# line=line-a\n# needs=demo-packs\nPDIR="${XK_STAGE_DEMO_PACKS:-/storage/data/packs}"\npython3 run.py "$PDIR"\n',
        }], self.now)
        self.assertNotIn('LINT_NEEDS_STAGE_ENV', (res_ok.get('warnings') or {}).get('stage-ok', ''))
        res_bad = hub.op_submit([{
            'name': 'stage-bad',
            'script': '#!/bin/bash\n# line=line-a\n# needs=demo-packs\npython3 run.py /storage/data/packs\n',
        }], self.now)
        self.assertIn('LINT_NEEDS_STAGE_ENV', (res_bad.get('warnings') or {}).get('stage-bad', ''))


if __name__ == '__main__':
    unittest.main()
