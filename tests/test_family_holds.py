"""Jobs wait when others of the same kind have failed."""
import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout

from support.agents import new_agent
from support.home import new_folder
from support.hubs import HubCase, new_hub, submit
from support.relay import RelayCase

from x_sched.gates import gpu_idle_guard
from x_sched.kernel import hub_breaker, schema, xctl
from x_sched.kernel.schema import Attempt, Req, Slot, Task

NOW = 1_760_000_000.0


class WarningTests(unittest.TestCase):
    def test_helper_warns_only_for_held_family(self):
        holds = {'exp-v2-fam': {'reason': 'rc=1 quick fail', 'since': 100.0}}
        w = hub_breaker.held_family_warning('exp-v2-fam', holds)
        self.assertIn('FAMILY_HOLD_ACTIVE', w)
        self.assertIn('xctl family resume exp-v2-fam', w)
        self.assertEqual(hub_breaker.held_family_warning('clean-fam', holds), '')

    def test_show_submit_prints_warning_to_stderr(self):
        res = {
            'accepted': ['exp-v2-fam-v2'],
            'rejected': {},
            'warnings': {'exp-v2-fam-v2': hub_breaker.held_family_warning('exp-v2-fam', {'exp-v2-fam': {'reason': 'boom'}})},
        }
        out_s, err_s = io.StringIO(), io.StringIO()
        with redirect_stdout(out_s), redirect_stderr(err_s):
            xctl.show_submit(res, as_json=False)
        self.assertIn('submitted exp-v2-fam-v2', out_s.getvalue())
        self.assertIn('FAMILY_HOLD_ACTIVE', err_s.getvalue())


class BreakerTests(unittest.TestCase):
    def test_the_same_failure_on_two_nodes_has_the_same_cause(self):
        cause = hub_breaker.FamilyBreaker._cause
        self.assertEqual(cause('rc=1 [log: /data/a/.xkernel/agent-a/failed_logs/x~1.txt]'), cause('rc=1 [log: /data/b/.xkernel/agent-b/failed_logs/y~12.txt]'))
        self.assertEqual(cause('rc=127: /data/a/.xkernel/agent-a/scripts/x~1.sh: line 2: foo: command not found [log: /a]'),
                         cause('rc=127: /b/scripts/y~3.sh: line 41: foo: command not found [log: /b]'))
        self.assertNotEqual(cause("rc=1: KeyError: 'lr' [log: /a]"), cause("rc=1: KeyError: 'wd' [log: /a]"))
        self.assertEqual(cause("rc=2: python3: can't open file '/data/a/.xkernel/agent-a/code/x~1/train.py'"),
                         cause("rc=2: python3: can't open file '/b/agent-b/code/x~12/train.py'"))
        self.assertNotEqual(cause('rc=1 [log: /a]'), cause('rc=12 [log: /a]'))
        self.assertEqual(cause('rc=12: 3 of 40 files are missing'), 'rc=12: # of # files are missing')

    def test_family_breaker_standalone_and_hub_composition(self):
        td = new_folder(self)
        hold_path = os.path.join(td, 'holds.json')
        alerts = []
        breaker = hub_breaker.FamilyBreaker(
            {'quick_breaker_n': 2, 'quick_fail_s': 120},
            hold_path,
            alert_fn=lambda msg, where='all': alerts.append((where, msg)),
        )
        t = Task(id='t1', line='ml', priority=5, req=Req(8.0, 0.5, 4.0, 16.0), script='echo hi', family='fam-b')
        a1 = Attempt('t1~1', 't1', 'node-a', 'node-a/0', '0', t.req, 'failed', NOW, started_ts=NOW, finished_ts=NOW + 10, reason='rc=1')
        a2 = Attempt('t1~2', 't1', 'node-a', 'node-a/0', '0', t.req, 'failed', NOW + 15, started_ts=NOW + 15, finished_ts=NOW + 25, reason='rc=1')
        breaker.record_failure(t, a1, NOW + 10)
        self.assertNotIn('fam-b', breaker.fam_hold)
        breaker.record_failure(t, a2, NOW + 25)
        self.assertIn('fam-b', breaker.fam_hold)
        self.assertEqual(breaker.fam_hold['fam-b']['kind'], 'quick')
        self.assertEqual(len(alerts), 1)
        self.assertTrue(os.path.exists(hold_path))

        # Post-hold success auto-resumes quick hold
        a3 = Attempt('t1~3', 't1', 'node-a', 'node-a/0', '0', t.req, 'done', NOW + 30, started_ts=NOW + 30, finished_ts=NOW + 40, rc=0)
        breaker.autoresume(t, a3, NOW + 40)
        self.assertNotIn('fam-b', breaker.fam_hold)

        # Manual hold persists and is never auto-pruned
        breaker.hold('fam-m', reason='manual', now=NOW + 50)
        self.assertEqual(breaker.prune_stale_holds({}, {}, NOW + 10000), 0)
        self.assertIn('fam-m', breaker.fam_hold)
        self.assertTrue(breaker.resume('fam-m')['resumed'])
        self.assertNotIn('fam-m', breaker.fam_hold)


class QuickFailureTests(RelayCase):
    line = 'sm'

    def test_quick_fail_breaker_trips_at_3_and_ignores_colab_stage_fail(self):
        self.hub.pool_of['colab'] = 'pool:drive'
        self.hub.hosts['colab'] = dict(pool='pool:drive', last=self.now, hb={}, cpu=8.0, ram=16.0,
                                       paused=False, caps=frozenset({'colab'}), shared=[], cpu_phys=0.0)
        self.hub.slots['colab/0'] = Slot('colab/0', 'colab', '0', 't4', 15.0, 'pool:drive', frozenset({'colab'}))
        for i in range(4):
            self.submit(f'qfam-s{i}', line='sm', gpu_gib=2.0, max_retries=0)
        t0 = self.hub.tasks['qfam-s0']
        for k in range(3):
            t0.state = 'running'
            ac = Attempt(f'qfam-s0~c{k}', 'qfam-s0', 'colab', 'colab/0', '0', t0.req, 'running', self.now, self.now)
            self.hub.attempts[ac.id] = ac
            self.hub.end_attempt(ac, 76, self.now + 10, 'rc=76')
        self.assertNotIn(t0.family, self.hub.breaker.fam_hold)

        for i in range(3):
            ti = self.hub.tasks[f'qfam-s{i}']
            ti.state = 'running'
            ai = Attempt(f'qfam-s{i}~1', ti.id, 'a', 'a/0', '0', ti.req, 'running', self.now + 20, self.now + 20)
            self.hub.attempts[ai.id] = ai
            self.hub.end_attempt(ai, 2, self.now + 35, 'rc=2')
            if i < 2:
                self.assertNotIn(ti.family, self.hub.breaker.fam_hold)
        self.assertIn(t0.family, self.hub.breaker.fam_hold)
        self.assertEqual(self.hub.breaker.fam_hold[t0.family].get('kind'), 'quick')


class MissingFileTests(unittest.TestCase):
    def setUp(self):
        self.td = new_folder(self)
        self.now = 1_800_000_000.0

    def test_code_missing_file_breaker_and_no_nas_misattribution(self):
        ag = new_agent(self.td)
        os.makedirs(ag.path('logs'), exist_ok=True)
        work_rel = 'topics/demo/proposal/protocol-v6.md'
        with open(ag.path('logs', 'job-fnf.log'), 'w', encoding='utf-8') as f:
            f.write(f"FileNotFoundError: [Errno 2] No such file or directory: '{os.path.join(ag.work, work_rel)}'\n")
        self.assertTrue(ag.missing_file_err_line({'name': 'job-fnf'}).startswith(work_rel + ' | '))

        hub = new_hub(self.td)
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

        r = gpu_idle_guard.tick(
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


class SlowJobsTests(HubCase):
    def test_perf_family_hold_not_blindly_autoresumed(self):
        r = self.hub.op_family('slow-fam', 'hold', reason='gpu_idle_guard: idle', kind='perf')
        self.assertTrue(r['held'])
        self.assertEqual(self.hub.breaker.fam_hold['slow-fam']['kind'], 'perf')
        t = submit(self.hub, 'slow-fam-f0', self.now, gpu_gib=8)
        t.family = 'slow-fam'
        a = schema.Attempt('slow-fam-f0~1', t.id, 'a', 'a/0', '0', 'done', self.now, self.now, self.now + 60, rc=0)
        self.hub.breaker.autoresume(t, a, self.now + 60)
        self.assertIn('slow-fam', self.hub.breaker.fam_hold, 'kind=perf hold must not auto-release on an arbitrary rc=0')


class EndOfAHoldTests(unittest.TestCase):
    def test_a_hold_ends_when_its_last_job_is_cancelled(self):
        td = new_folder(self)
        hub, now = new_hub(td), 5000.0
        self.addCleanup(hub.db.con.close)
        answer = hub.op_submit([
            {"name": "up-s1", "script": "echo ok", "header": {"line": "alpha", "pools": ["pool:a"], "pin_reason": "sealed_data", "outputs": ["out/a"]}},
            {"name": "down-s1", "script": "echo ok", "header": {"line": "alpha", "after": ["up-s1"]}},
        ], now)
        self.assertIn("LINT_AFTER_POOL_OR_NEEDS", answer["warnings"]["down-s1"])
        hub.breaker.fam_hold["down"] = {"since": now, "reason": "IMPORT_ERR: missing", "n": 2, "line": "alpha", "kind": "import"}
        hub.op_cancel("down-s1", now + 1)
        self.assertNotIn("down", hub.breaker.fam_hold)
