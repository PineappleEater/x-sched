"""Pluggable notify/audit hooks: default JSONL sinks, registered handlers, XK_HOOKS_MODULE, and gate/hub routing."""
import json
import os
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

from x_sched.gates import gpu_idle_guard, perf_gate
from x_sched.kernel import hooks


class HooksTestCase(unittest.TestCase):
    def setUp(self):
        hooks.reset()
        self.addCleanup(hooks.reset)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('XK_STATE_DIR', None)
        os.environ.pop('XK_HOOKS_MODULE', None)
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)

    def read(self, name):
        with open(os.path.join(self.td.name, name), encoding='utf-8') as fh:
            return [json.loads(x) for x in fh]


class DefaultSinkTests(HooksTestCase):
    def test_nothing_written_without_configured_state_dir(self):
        self.assertIsNone(hooks.state_dir())
        self.assertFalse(hooks.notify('perf_reject', 'rejected 1 job', line='line-a'))
        self.assertFalse(hooks.audit_log('xctl', 'skipped perf gate'))
        self.assertEqual(os.listdir(self.td.name), [])

    def test_configured_dir_receives_jsonl_records(self):
        hooks.configure(state_dir=self.td.name)
        self.assertTrue(hooks.notify('job', 'gpu idle', line='line-a', dedup='gpu-idle:x'))
        self.assertTrue(hooks.audit_log('hub', 'family hold', where='gpu-node-a'))
        n, = self.read('notify.jsonl')
        self.assertEqual((n['kind'], n['text'], n['line'], n['dedup']), ('job', 'gpu idle', 'line-a', 'gpu-idle:x'))
        a, = self.read('audit.jsonl')
        self.assertEqual((a['actor'], a['text'], a['where']), ('hub', 'family hold', 'gpu-node-a'))

    def test_env_state_dir_and_missing_dir_is_skipped(self):
        os.environ['XK_STATE_DIR'] = self.td.name
        self.assertTrue(hooks.notify('k', 'x'))
        self.assertEqual(len(self.read('notify.jsonl')), 1)
        os.environ['XK_STATE_DIR'] = os.path.join(self.td.name, 'does-not-exist')
        self.assertFalse(hooks.notify('k', 'y'))
        self.assertFalse(os.path.exists(os.path.join(self.td.name, 'does-not-exist')))


class RecentAlertsTests(HooksTestCase):
    def alert(self, at, text, **meta):
        with mock.patch.object(hooks.time, 'time', return_value=at):
            hooks.notify('job', text, **meta)

    def test_the_dashboard_gets_the_alerts_of_the_last_day(self):
        hooks.configure(state_dir=self.td.name)
        self.assertEqual(hooks.recent_alerts(90700.0), [])                 # no alert yet
        self.alert(1000.0, 'an old alert', line='line-a')
        self.alert(90000.0, 'GPU busy 4%', line='line-a', where='gpu-node-a', dedup='gpu-idle:x')
        self.alert(90600.0, 'GPU busy 7%', line='line-a', where='gpu-node-a', dedup='gpu-idle:x')
        self.alert(90700.0, 'skipped the gate', digest=True)
        with open(os.path.join(self.td.name, 'notify.jsonl'), 'a', encoding='utf-8') as fh:
            fh.write('[1]\n{"time": 1, "message": "from another program"}\n{"ts": "soon", "kind": "job", "text": "x"}\n{"ts": 90800.0, "kind": "job", "te')
        newest = dict(id='skipped the gate', ts=90700.0, kind='job', msg='skipped the gate', line='', host='', level='info')
        self.assertEqual(hooks.recent_alerts(90700.0), [newest, dict(id='gpu-idle:x', ts=90600.0, kind='job', msg='GPU busy 7%', line='line-a', host='gpu-node-a', level='warn')])
        self.assertEqual(hooks.recent_alerts(90700.0, limit=1), [newest])
        self.assertEqual(hooks.recent_alerts(90650.0 + 86400), [newest], 'the other one is more than a day old')

    def test_an_alert_that_repeats_does_not_push_out_another_one(self):
        hooks.configure(state_dir=self.td.name)
        self.alert(1000.0, 'the disk is full', level='crit')
        for i in range(2000):
            self.alert(1001.0 + i, 'this GPU is idle: ' + 100 * '.', dedup='idle')
        self.assertEqual([a['id'] for a in hooks.recent_alerts(3001.0)], ['idle', 'the disk is full'])
        self.assertEqual(hooks.recent_alerts(3001.0)[1]['level'], 'crit')

    def test_without_a_state_directory_there_are_none(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.td.name)
        with open('notify.jsonl', 'w', encoding='utf-8') as fh:
            fh.write('{"ts": 1000.0, "kind": "job", "text": "of another program"}\n')
        self.assertEqual(hooks.recent_alerts(1000.0), [])

    def test_an_own_handler_does_not_hide_alerts_from_the_dashboard(self):
        hooks.configure(state_dir=self.td.name)
        hooks.register(notify=mock.Mock(side_effect=RuntimeError('chat endpoint down')))
        hooks.notify('job', 'gpu idle')
        self.assertEqual([a['msg'] for a in hooks.recent_alerts(time.time())], ['gpu idle'])


class RegisteredHandlerTests(HooksTestCase):
    def test_registered_handlers_replace_defaults_and_failures_are_swallowed(self):
        seen = []
        hooks.register(notify=lambda kind, text, **m: seen.append(('n', kind, text, m)),
                       audit_log=lambda actor, text, **m: seen.append(('a', actor, text, m)))
        hooks.notify('perf_exempt', 'hello', line='line-a')
        hooks.audit_log('xctl', 'world', job='j1')
        self.assertEqual(seen, [('n', 'perf_exempt', 'hello', {'line': 'line-a'}), ('a', 'xctl', 'world', {'job': 'j1'})])

        def boom(*a, **k):
            raise RuntimeError('chat endpoint down')
        hooks.register(notify=boom)
        self.assertIsNone(hooks.notify('k', 'x'))

    def test_hooks_module_from_environment(self):
        mod = types.ModuleType('xs_test_deploy_hooks')
        mod.calls = []
        mod.notify = lambda kind, text, **m: mod.calls.append((kind, text))
        sys.modules['xs_test_deploy_hooks'] = mod
        self.addCleanup(sys.modules.pop, 'xs_test_deploy_hooks', None)
        os.environ['XK_HOOKS_MODULE'] = 'xs_test_deploy_hooks'
        hooks.notify('job', 'from module')
        self.assertEqual(mod.calls, [('job', 'from module')])


class GateRoutingTests(HooksTestCase):
    def test_perf_gate_exemption_goes_through_hooks(self):
        seen = []
        hooks.register(notify=lambda kind, text, **m: seen.append(('n', kind, m.get('line'), m.get('digest'))),
                       audit_log=lambda actor, text, **m: seen.append(('a', actor, m.get('job'))))
        specs = [dict(name='exp-a-f1', script='#!/bin/bash\n')]
        hs = [dict(line='line-a', card='card-1')]
        perf_gate.record_exempt(specs, hs, 1.0, 'perf_exempt=short smoke run', actor='tester', ws=self.td.name)
        self.assertIn(('a', 'tester', 'exp-a-f1'), seen)
        self.assertIn(('n', 'perf_exempt', 'line-a', True), seen)      # below push thresholds -> digest only

    def test_gpu_idle_guard_default_post_and_log_use_hooks(self):
        seen = []
        hooks.register(notify=lambda kind, text, **m: seen.append(('n', kind, text, m.get('line'))),
                       audit_log=lambda actor, text, **m: seen.append(('a', actor, text)))
        gpu_idle_guard._post('line-a', 'idle card', dedup='gpu-idle:x', kind='job')
        gpu_idle_guard._log_op('marked x idle')
        self.assertEqual(seen, [('n', 'job', 'idle card', 'line-a'), ('a', 'gpu_idle_guard', 'marked x idle')])


if __name__ == '__main__':
    unittest.main()
