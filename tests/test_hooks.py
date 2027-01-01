"""Notices and the audit log: files at first, or functions of the user."""
import io
import json
import os
import sys
import textwrap
import time
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock

from support.home import new_folder

from x_sched import cli
from x_sched.client import job_spec, user_errors
from x_sched.gates import gpu_idle_guard, perf_gate
from x_sched.kernel import hooks
from x_sched.kernel.schema import header


class HooksTestCase(unittest.TestCase):
    def setUp(self):
        hooks.reset()
        self.addCleanup(hooks.reset)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('XK_STATE_DIR', None)
        os.environ.pop('XK_HOOKS_MODULE', None)
        self.td = new_folder(self)

    def read(self, name):
        with open(os.path.join(self.td, name), encoding='utf-8') as fh:
            return [json.loads(x) for x in fh]


class DefaultSinkTests(HooksTestCase):
    def test_nothing_written_without_configured_state_dir(self):
        self.assertIsNone(hooks.state_dir())
        self.assertFalse(hooks.notify('perf_reject', 'rejected 1 job', line='line-a'))
        self.assertFalse(hooks.audit_log('xctl', 'skipped perf gate'))
        self.assertEqual(os.listdir(self.td), [])

    def test_configured_dir_receives_jsonl_records(self):
        self.assertEqual([hooks.configure(folder) for folder in ('/srv/first', None, self.td)], [None, '/srv/first', None], 'it returns the one before, to go back to')
        self.assertTrue(hooks.notify('job', 'gpu idle', line='line-a', dedup='gpu-idle:x'))
        self.assertTrue(hooks.audit_log('hub', 'family hold', where='gpu-node-a'))
        n, = self.read('notify.jsonl')
        self.assertEqual((n['kind'], n['text'], n['line'], n['dedup']), ('job', 'gpu idle', 'line-a', 'gpu-idle:x'))
        a, = self.read('audit.jsonl')
        self.assertEqual((a['actor'], a['text'], a['where']), ('hub', 'family hold', 'gpu-node-a'))

    def test_env_state_dir_and_missing_dir_is_skipped(self):
        os.environ['XK_STATE_DIR'] = self.td
        self.assertTrue(hooks.notify('k', 'x'))
        self.assertEqual(len(self.read('notify.jsonl')), 1)
        os.environ['XK_STATE_DIR'] = os.path.join(self.td, 'does-not-exist')
        self.assertFalse(hooks.notify('k', 'y'))
        self.assertFalse(os.path.exists(os.path.join(self.td, 'does-not-exist')))


class RecentAlertsTests(HooksTestCase):
    def alert(self, at, text, **meta):
        with mock.patch.object(hooks.time, 'time', return_value=at):
            hooks.notify('job', text, **meta)

    def test_the_dashboard_gets_the_alerts_of_the_last_day(self):
        hooks.configure(state_dir=self.td)
        self.assertEqual(hooks.recent_alerts(90700.0), [])                 # no alert yet
        self.alert(1000.0, 'an old alert', line='line-a')
        self.alert(90000.0, 'GPU busy 4%', line='line-a', where='gpu-node-a', dedup='gpu-idle:x')
        self.alert(90600.0, 'GPU busy 7%', line='line-a', where='gpu-node-a', dedup='gpu-idle:x')
        self.alert(90700.0, 'skipped the gate', digest=True)
        with open(os.path.join(self.td, 'notify.jsonl'), 'a', encoding='utf-8') as fh:
            fh.write('[1]\n{"time": 1, "message": "from another program"}\n{"ts": "soon", "kind": "job", "text": "x"}\n{"ts": 90800.0, "kind": "job", "te')
        newest = dict(id='skipped the gate', ts=90700.0, kind='job', msg='skipped the gate', line='', host='', level='info')
        self.assertEqual(hooks.recent_alerts(90700.0), [newest, dict(id='gpu-idle:x', ts=90600.0, kind='job', msg='GPU busy 7%', line='line-a', host='gpu-node-a', level='warn')])
        self.assertEqual(hooks.recent_alerts(90700.0, limit=1), [newest])
        self.assertEqual(hooks.recent_alerts(90650.0 + 86400), [newest], 'the other one is more than a day old')

    def test_an_alert_that_repeats_does_not_push_out_another_one(self):
        hooks.configure(state_dir=self.td)
        self.alert(1000.0, 'the disk is full', level='crit')
        for i in range(2000):
            self.alert(1001.0 + i, 'this GPU is idle: ' + 100 * '.', dedup='idle')
        self.assertEqual([a['id'] for a in hooks.recent_alerts(3001.0)], ['idle', 'the disk is full'])
        self.assertEqual(hooks.recent_alerts(3001.0)[1]['level'], 'crit')

    def test_without_a_state_directory_there_are_none(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.td)
        with open('notify.jsonl', 'w', encoding='utf-8') as fh:
            fh.write('{"ts": 1000.0, "kind": "job", "text": "of another program"}\n')
        self.assertEqual(hooks.recent_alerts(1000.0), [])

    def test_an_own_handler_does_not_hide_alerts_from_the_dashboard(self):
        hooks.configure(state_dir=self.td)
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


class SiteTests(HooksTestCase):
    """hooks.py in the state directory."""

    def write(self, text):
        with open(os.path.join(self.td, 'hooks.py'), 'w', encoding='utf-8') as fh:
            fh.write(textwrap.dedent(text))

    def test_its_functions_are_called(self):
        self.write("""\
            import json, os
            from pathlib import Path
            CALLS = Path(__file__).with_name('calls')

            def keep(*what):
                with open(CALLS, 'a') as f:
                    f.write(json.dumps(what) + '\\n')
                return 'done'

            def notify(kind, text, **meta):
                return keep('notify', kind, text, meta)

            def audit_log(actor, text, **meta):
                return keep('audit_log', actor, text, meta)
            """)
        self.assertFalse(hooks.notify('job', 'there is no state directory yet'))
        hooks.configure(self.td)
        self.assertEqual((hooks.notify('job', 'GPU idle', line='vision'), hooks.audit_log('hub', 'a hold')), ('done', 'done'))
        self.assertEqual(self.read('calls'), [['notify', 'job', 'GPU idle', {'line': 'vision'}], ['audit_log', 'hub', 'a hold', {}]])
        self.assertEqual([a['text'] for a in self.read('notify.jsonl')], ['GPU idle'], 'for the dashboard')
        self.assertFalse(os.path.exists(os.path.join(self.td, 'audit.jsonl')))
        hooks.register(notify=lambda kind, text, **meta: 'registered')
        self.assertEqual((hooks.notify('job', 'x'), hooks.audit_log('hub', 'y')), ('registered', 'done'))

    def test_one_in_the_current_directory_has_nothing_to_do_with_it(self):
        self.write('raise SystemExit("not for x-sched")')
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.td)
        self.assertFalse(hooks.notify('job', 'there is no state directory'))

    def test_a_change_takes_effect_at_once(self):
        hooks.configure(self.td)
        with self.assertNoLogs('x_sched.hooks', 'WARNING'):
            self.assertIs(hooks.audit_log('hub', 'there is no file yet'), True)
        for at, answer in ((1_800_000_000, 1), (1_800_000_001, 2), (1_700_000_000, 3)):           # also one that is older, such as a backup
            self.write(f'from __future__ import annotations\nimport dataclasses\n@dataclasses.dataclass\nclass Entry:\n    n: int\naudit_log = lambda *_, **__: Entry({answer}).n\n')
            os.utime(os.path.join(self.td, 'hooks.py'), (at, at))
            self.assertEqual([hooks.audit_log('hub', 'a hold') for _ in range(2)], [answer] * 2)
        os.remove(os.path.join(self.td, 'hooks.py'))
        self.assertIs(hooks.audit_log('hub', 'gone'), True)
        self.assertCountEqual(os.listdir(self.td), ['audit.jsonl'])

    def test_one_with_a_mistake_stops_nothing(self):
        found = dict(issuer_session='', issuer_label='bob@box', submitted_via='manual')
        for text in ('def notify(:\n', 'import no_such_module\n', 'notify = audit_log = issuer = 3\n', 'def issuer(found):\n    return {}\n', 'issuer = lambda found, **about: 3\n', 'raise SystemExit(1)\n'):
            self.write(text)
            hooks.reset()
            hooks.configure(self.td)
            with self.subTest(text), self.assertLogs('x_sched.hooks', 'INFO') as said:
                self.assertTrue(hooks.notify('job', 'GPU idle'))
                self.assertTrue(hooks.audit_log('hub', 'a hold'))
                self.assertEqual(hooks.issuer(found, said='', env={}, card='', line=''), found)
            self.assertEqual(sum('cannot load' in line or 'hook failed' in line for line in said.output), 0 if '= 3' in text else 1, said.output)
        self.write('import sys\ndef notify(*_, **__):\n    sys.exit("no token")\naudit_log = notify\n')
        with self.assertLogs('x_sched.hooks', 'WARNING') as said:
            self.assertEqual((hooks.notify('job', 'GPU idle'), hooks.audit_log('hub', 'a hold')), (None, None))
        self.assertEqual([line.count('no token') for line in said.output], [1, 1])

    def test_it_can_say_who_submits_a_job(self):
        self.write("""\
            def issuer(found, *, said, env, card, line):
                if found['issuer_session'].endswith(env['LEAD']):
                    return dict(issuer_label=f'lead of {line} ({said or card})', submitted_via='card:' + card)
            """)
        os.environ.update(XK_STATE_DIR=self.td, LEAD='ses_12345678', XSCHED_SESSION_KEY='opencode:ses_12345678')
        out = io.StringIO()
        with redirect_stdout(out):
            cli.main(['run', '--dry-run', '--json', '--cpu-only', '--line', 'vision', '--header', 'card=exp-7', '--', 'true'])
        header = json.loads(out.getvalue())['tasks'][0]['header']
        self.assertEqual([header[k] for k in ('issuer_session', 'issuer_label', 'submitted_via')], ['opencode:ses_12345678', 'lead of vision (exp-7)', 'card:exp-7'])
        specs = [dict(name='a', script='# issuer_session=codex:ses_12345678\n# line=nlp\n', header={}), dict(name='b', script='', header=dict(issuer='codex:someone-else'))]
        job_spec.stamp_provenance(specs)
        self.assertEqual([s['header']['issuer_label'] for s in specs], ['lead of nlp (codex:ses_12345678)', 'Codex(someone-)'])


class CommandTests(HooksTestCase):
    def test_a_command_knows_the_state_directory(self):
        """Alerts of a gate that says no before the Hub knows of the job are for the dashboard, too. Nobody has to `source env.sh` for that."""
        os.environ['HOME'] = self.td
        os.mkdir(os.path.join(self.td, '.xkernel'))
        seen = []
        self.assertEqual(user_errors.run_guarded(lambda argv: seen.append(hooks.state_dir()) or hooks.notify('perf_reject', argv[0]), ['x'], wants_json=None), True)
        self.assertEqual((seen, hooks.state_dir()), ([os.path.join(self.td, '.xkernel')], None))
        self.assertEqual([a['text'] for a in self.read('.xkernel/notify.jsonl')], ['x'])
        os.environ.pop('XK_CLUSTER_CONFIG', None)
        with open(os.path.join(self.td, '.xkernel/cluster.json'), 'w', encoding='utf-8') as fh:
            json.dump(dict(state_dir='~/big'), fh)
        os.mkdir(os.path.join(self.td, 'big'))
        user_errors.run_guarded(lambda argv: hooks.notify('perf_reject', argv[0]), ['y'], wants_json=None)
        self.assertEqual([a['text'] for a in self.read('big/notify.jsonl')], ['y'])


class GateRoutingTests(HooksTestCase):
    def test_perf_gate_exemption_goes_through_hooks(self):
        seen = []
        hooks.register(notify=lambda kind, text, **m: seen.append(('n', kind, m.get('line'), m.get('digest'))),
                       audit_log=lambda actor, text, **m: seen.append(('a', actor, m.get('job'))))
        jobs = [dict(name='exp-a-f1', script='# line=line-a\n# card=card-1\n')]
        perf_gate.record(jobs, header, dict(problems=[], receipt_warnings=[], exempts=[('perf_exempt', 'short smoke run')], gpu_h=1), actor='tester')
        self.assertIn(('a', 'tester', 'exp-a-f1'), seen)
        self.assertIn(('n', 'perf_exempt', 'line-a', True), seen)      # below push thresholds -> digest only

    def test_gpu_idle_guard_default_post_and_log_use_hooks(self):
        seen = []
        hooks.register(notify=lambda kind, text, **m: seen.append(('n', kind, text, m.get('line'))),
                       audit_log=lambda actor, text, **m: seen.append(('a', actor, text)))
        gpu_idle_guard._post('line-a', 'idle card', dedup='gpu-idle:x', kind='job')
        gpu_idle_guard._log_op('marked x idle')
        self.assertEqual(seen, [('n', 'job', 'idle card', 'line-a'), ('a', 'gpu_idle_guard', 'marked x idle')])
