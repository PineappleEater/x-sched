"""Unit tests for configuration-driven rules moved out of hardcoded defaults:
1. Hub `privacy_hard_exclude` and `colab.red_patterns` (and `restricted_compute_pools`).
2. Agent `protected_processes` (default empty).
3. `perf_gate` active immediately without hardcoded rollout timestamps.
"""
import io
import os
import secrets
import tarfile
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from unittest import mock

from x_sched.gates import perf_gate as PG
from x_sched.kernel import agent as A
from x_sched.kernel import colab_bundle, colab_sessions
from x_sched.kernel import hub as H
from x_sched.kernel import schema as S
from x_sched.providers.colab import colab_denied, colab_static_block


def _make_hub(td, extra_cfg=None):
    os.makedirs(td, exist_ok=True)
    key = os.path.join(td, 'admin.key')
    with open(key, 'w', encoding='utf-8') as f:
        f.write(secrets.token_hex(16))
    code_dir = os.path.join(td, 'code')
    os.makedirs(code_dir, exist_ok=True)
    with open(os.path.join(code_dir, 'abc123def456.tar.gz'), 'wb') as f:
        f.write(b'stub')
    cfg = dict(
        keys=dict(admin=key),
        db=os.path.join(td, 'hub.db'),
        code_dir=code_dir,
        stale_s=60,
        pools_of_host={'a': 'pool:a', 'b': 'pool:b'},
        pools={'pool:a': {'ssh': 'host-a'}, 'pool:b': {'ssh': 'host-b'}},
    )
    if extra_cfg:
        cfg.update(extra_cfg)
    return H.Hub(cfg, td)


def _write_proc(proc_root, pid, comm, state, ppid, utime_ticks, start_ticks, cmdline=''):
    pdir = os.path.join(proc_root, str(pid))
    os.makedirs(pdir, exist_ok=True)
    fields = [state, str(ppid), str(pid), str(pid)] + ['0'] * 7 + [str(utime_ticks), '0'] + ['0'] * 6 + [str(start_ticks), '0', '0']
    with open(os.path.join(pdir, 'stat'), 'w', encoding='utf-8') as fh:
        fh.write(f'{pid} ({comm}) ' + ' '.join(fields) + '\n')
    with open(os.path.join(pdir, 'cmdline'), 'wb') as fh:
        fh.write(cmdline.replace(' ', '\x00').encode('utf-8') + (b'\x00' if cmdline else b''))
    return pdir


class HubPrivacyConfigTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.td = self._td.name
        self.now = time.time()

    def tearDown(self):
        self._td.cleanup()

    def test_privacy_hard_exclude_default_empty_and_custom_blocks_even_under_no_privacy(self):
        hub_default = _make_hub(os.path.join(self.td, 'def'))
        try:
            self.assertEqual(hub_default.privacy_hard_exclude(), ())
            self.assertFalse(hub_default.is_hard_excluded_text('clinical-raw/cohort1'))
            t = S.Task('t-clean', line='demo', script='#!/bin/bash\npython run.py --data clinical-raw\n',
                       req=S.Req(8, 0, 2, 0), hdr={'code_sha': 'abc123def456', 'code': ['src']})
            self.assertEqual(hub_default.colab.auto_check(t, None, t.req, {}, 40.0, now=self.now), '')
        finally:
            hub_default.db.con.close()

        hub_cfg = _make_hub(
            os.path.join(self.td, 'cfg'),
            extra_cfg={'privacy_hard_exclude': ['clinical-raw'], 'no_privacy_rules': True},
        )
        try:
            self.assertEqual(hub_cfg.privacy_hard_exclude(), ('clinical-raw',))
            self.assertTrue(hub_cfg.is_hard_excluded_text('data/CLINICAL-RAW/sub01'))
            t_blocked = S.Task('t-clin', line='demo', script='#!/bin/bash\npython run.py --data clinical-raw\n',
                               req=S.Req(8, 0, 2, 0), hdr={'code_sha': 'abc123def456', 'code': ['src']})
            why = hub_cfg.colab.auto_check(t_blocked, None, t_blocked.req, {}, 40.0, now=self.now)
            self.assertIn('privacy_hard_exclude', why)

            hub_cfg.artifacts['clinical-raw-ds'] = S.Artifact('clinical-raw-ds', bytes=100)
            hub_cfg.replicas['clinical-raw-ds'] = {'pool:a': '/data/clinical-raw'}
            with self.assertRaisesRegex(ValueError, r'hard-excluded'):
                hub_cfg.send_stage('clinical-raw-ds', 'pool:drive', 'a', self.now)
        finally:
            hub_cfg.db.con.close()

    def test_test_paths_are_ordinary_paths_on_colab_unless_script_path_guard_is_on(self):
        def why(hub, script):
            t = S.Task(script, line='demo', script='#!/bin/bash\n' + script, req=S.Req(8, 0, 2, 0), hdr={'code_sha': 'abc123def456', 'code': ['src']})
            return hub.colab.auto_check(t, None, t.req, {}, 40.0, now=self.now)
        ordinary = ('python src/test_model.py --out out/test_acc.json\n', 'python src/run.py --vocab src/tokenizer.json\n', '# outputs=out/tests\npython src/run.py\n')
        for guard in (False, True):
            hub = _make_hub(os.path.join(self.td, f'guard-{guard}'), extra_cfg={'script_path_guard': guard})
            try:
                self.assertEqual([bool(why(hub, s)) for s in ordinary], [guard, False, guard])
                for secret in ('src/hf_token', 'src/token.json', 'src/api_tokens.txt', 'src/hftoken.txt', 'src/token-prod', 'src/server.pem', 'private/x.py', 'src/.env.local',
                               'src/token.pickle', 'src/github.token', 'src/server.key.bak'):
                    self.assertTrue(why(hub, f'python src/run.py {secret}\n'), secret)
                self.assertFalse(why(hub, '# outputs=out/tokens.json\npython src/run.py --out out/tokens.json\n'), 'a result')
                self.assertFalse(why(hub, 'python src/run.py --vocab src/tokens.txt --data src/tokens\n'), 'a vocabulary')
                both = S.Task('both', line='demo', script='# outputs=src\npython src/run.py\n', req=S.Req(8, 0, 2, 0),
                              hdr={'code_sha': 'abc123def456', 'code': ['src'], 'needs_files': ['src/hf_token']})
                self.assertIn('hf_token', hub.colab.auto_check(both, None, both.req, {}, 40.0, now=self.now), 'an input, although it lies below the results')
            finally:
                hub.db.con.close()

    def test_colab_gets_all_code_and_names_what_is_left_out(self):
        code = ('src/run.py', 'src/tokenizer.py', 'src/tests/util.py', 'src/keys/map.py', 'src/special_tokens_map.json')
        home = os.path.join(self.td, 'home')
        os.makedirs(os.path.join(home, '.xkernel', 'code'))
        secrets = ('data/api_tokens.txt', 'data/hf_tokens', 'data/hftoken.txt', 'data/passwords.txt', 'data/server.pem', 'data/token-prod')
        for rel in (*code, 'src/.env', 'src/my_token.yaml', 'data/in.csv', 'data/token_counts.json', *secrets):
            os.makedirs(os.path.dirname(os.path.join(self.td, 'w', rel)), exist_ok=True)
            with open(os.path.join(self.td, 'w', rel), 'w', encoding='utf-8') as f:
                f.write('x')
        with tarfile.open(os.path.join(home, 'c.tgz'), 'w:gz') as tf:
            tf.add(os.path.join(self.td, 'w', 'src'), arcname='src')
        sha = colab_bundle.sha256(os.path.join(home, 'c.tgz'))
        os.rename(os.path.join(home, 'c.tgz'), os.path.join(home, '.xkernel', 'code', f'{sha}.tgz'))
        out = io.StringIO()
        with mock.patch.dict(os.environ, HOME=home), mock.patch.object(colab_sessions, 'POLICY', os.path.join(self.td, 'none.json')), redirect_stdout(out):
            self.assertEqual({r for r, _ in colab_bundle.code_snapshot(sha, os.path.join(self.td, 'x'))}, {*code, 'src/my_token.yaml'}, 'only packed if it was named')
            self.assertEqual([r for r, _ in colab_bundle.collect_inputs(os.path.join(self.td, 'w'), ['data'])], ['data/in.csv', 'data/token_counts.json'])
            with self.assertRaisesRegex(ValueError, 'data/hf_tokens does not go to Colab'):
                colab_bundle.collect_inputs(os.path.join(self.td, 'w'), ['data/hf_tokens'])
            self.assertTrue(colab_bundle.safe_rel('out/tokens.json', chosen=True) and colab_bundle.safe_rel('out/answer.key', chosen=True), 'a result comes back')
            self.assertFalse(any(colab_bundle.safe_rel(p, chosen=True) for p in ('out/.ssh/id', '../x', '/etc/x', '.env', 'a/.git/config')))
            self.assertTrue(colab_bundle.safe_rel('ckpt/special_tokens_map.json') and colab_bundle.safe_rel('ckpt/tokenizer_config.json') and colab_bundle.safe_rel('out/tests/a.json'))
            self.assertFalse(colab_bundle.safe_rel('ckpt/token') or colab_bundle.safe_rel('private/a.csv') or colab_bundle.safe_rel('a/.config/b.yaml'))
            secret = ('token.pickle', 'a/github.token', 'hf_token.bak', 'server.key.bak', 'gmail_token.pkl', 'cookies.pkl', 'credentials.pickle', 'token.dat', 'tokens.json',
                      'session_cookie.txt', 'hf_tokens2/a.txt', 'token_2.txt', 'github_token/x.dat', 'keys/rsa.dat', 'api_key.xml')
            self.assertEqual([p for p in secret if colab_bundle.safe_rel(p)], [])
            data = ('data/tokens.pkl', 'tokens_0.pkl', 'token_3.pkl', 'user_tokens.pkl', 'video_keys.pkl', 'state_dict_keys.pkl', 'keys.dat', 'cookie_theft.txt', 'cookie_theft.dat',
                    'tokens_0.json', 'tokens2.json', 'tokens_0/a.json', 'class_token.json', 'patch_token.pkl')
            self.assertEqual([p for p in data if not colab_bundle.safe_rel(p)], [])
        with mock.patch.object(colab_bundle, '_no_privacy_enabled', return_value=True):
            self.assertEqual([colab_bundle.safe_rel(p) for p in ('private/a.csv', 'data/hf_tokens', 'id_rsa', 'a/.aws/credentials')], [True, True, False, False])
            for name in ('data/answer.key', 'certs/server.pem', '.netrc', 'data/hf_tokens', 'private/a.csv'):        # what it refuses must not get that far
                t = S.Task('j', line='demo', script='python run.py\n', req=S.Req(8, 0, 2, 0), hdr={'code_sha': 'abc123def456', 'code': ['data', 'certs', '.netrc', 'private'], 'needs_files': [name]})
                self.assertEqual(colab_static_block(t, no_privacy=True) == '', colab_bundle.safe_rel(name), name)
        self.assertIn('private data: src/.env\n', out.getvalue())
        self.assertIn('private data: ' + ', '.join(secrets[:5]) + ' and 1 more\n', out.getvalue())

    def test_results_from_colab_do_not_replace_a_credential_that_stayed_here(self):
        work = os.path.join(self.td, 'w')
        os.makedirs(os.path.join(work, 'keys'))
        for rel in ('token.json', 'keys/api.txt', 'metrics.json'):
            with open(os.path.join(work, rel), 'w', encoding='utf-8') as f:
                f.write('mine')
        found = [tarfile.TarInfo(n) for n in ('token.json', 'keys/api.txt', 'hf_token', 'metrics.json', 'in.csv', 'data/x.bin', '../up', 'a/.ssh/id')]
        with mock.patch.object(colab_sessions, 'POLICY', os.path.join(self.td, 'none.json')):
            members, mine = colab_bundle.returned_files(found, [], {'in.csv'}, work)
            self.assertEqual(([m.name for m in members], mine), (['hf_token', 'metrics.json'], ['token.json', 'keys/api.txt']))
            members, mine = colab_bundle.returned_files(found, ['keys', '*.json'], {'in.csv'}, work)
            self.assertEqual(([m.name for m in members], mine), (['token.json', 'keys/api.txt', 'metrics.json'], []), 'the user has named these')

    def test_colab_red_patterns_configurable_and_respects_no_privacy_rules(self):
        hub = _make_hub(
            os.path.join(self.td, 'red'),
            extra_cfg={'colab': {'red_patterns': ['secret-cohort', r'embargo_\d+']}},
        )
        try:
            self.assertEqual(hub.colab.red_patterns(), ('secret-cohort', r'embargo_\d+'))
            t_hit = S.Task('t-red', line='demo', script='#!/bin/bash\npython run.py --cohort embargo_42\n',
                           req=S.Req(8, 0, 2, 0), hdr={'code_sha': 'abc123def456', 'code': ['src']})
            why = hub.colab.auto_check(t_hit, None, t_hit.req, {}, 40.0, now=self.now)
            self.assertIn('red_patterns', why)
            self.assertTrue(colab_denied('data/secret-cohort/train.csv', red_patterns=hub.colab.red_patterns()))
            self.assertFalse(colab_denied('data/public/train.csv', red_patterns=hub.colab.red_patterns()))

            # Under no_privacy_rules, soft red_patterns are bypassed (unlike privacy_hard_exclude).
            hub.cfg['no_privacy_rules'] = True
            self.assertEqual(hub.colab.auto_check(t_hit, None, t_hit.req, {}, 40.0, now=self.now), '')
        finally:
            hub.db.con.close()

    def test_restricted_compute_pools_config_override(self):
        hub = _make_hub(
            os.path.join(self.td, 'wlc'),
            extra_cfg={'restricted_compute_pools': ['pool:a', 'pool:drive']},
        )
        try:
            hub.register_work(
                [dict(aid='work-static:demo:x', kind='work-static', rels=['x'], bytes=64, sha256='a' * 64,
                      sealed=True, replicas=[dict(pool='pool:a', path='$XP_WORK')])],
                self.now,
            )
            wl = hub.artifacts['work-static:demo:x'].whitelist
            self.assertEqual(wl, ['pool:a'])
            self.assertNotIn('pool:drive', wl)
        finally:
            hub.db.con.close()


class AgentProtectedProcessesConfigTests(unittest.TestCase):
    def test_protected_processes_default_empty_and_custom_skips_matching_orphans(self):
        with tempfile.TemporaryDirectory() as td:
            hz = int(os.sysconf('SC_CLK_TCK') or 100)
            uptime_s = 5 * 86400.0
            with open(os.path.join(td, 'uptime'), 'w', encoding='utf-8') as fh:
                fh.write(f'{uptime_s} 0.0\n')
            age_2d_start = int(3 * 86400 * hz)
            _write_proc(
                td, 5001, comm='python3', state='R', ppid=1,
                utime_ticks=int(2 * 86400 * 0.65 * hz), start_ticks=age_2d_start,
                cmdline='python3 /opt/services/custom_watcher.py --serve',
            )
            _write_proc(
                td, 5002, comm='python3', state='R', ppid=1,
                utime_ticks=int(2 * 86400 * 0.70 * hz), start_ticks=age_2d_start,
                cmdline='python3 /tmp/runaway_worker.py',
            )

            # Default config (no protected_processes): both orphaned high-CPU Python processes are flagged.
            ag_def = A.Agent.__new__(A.Agent)
            ag_def.cfg = {'d_zombie_min_age_s': 86400.0, 'orphan_py_min_cpu': 0.30}
            ag_def.jobs, ag_def.waiting = {}, {}
            zs_def = ag_def.scan_d_zombies({}, proc=td, uid=os.getuid(), agent_pid=999999)
            self.assertEqual({z['pid'] for z in zs_def}, {5001, 5002})

            # Custom list config: custom_watcher.py is protected, runaway_worker.py still flagged.
            ag_list = A.Agent.__new__(A.Agent)
            ag_list.cfg = {
                'd_zombie_min_age_s': 86400.0,
                'orphan_py_min_cpu': 0.30,
                'protected_processes': ['custom_watcher.py'],
            }
            ag_list.jobs, ag_list.waiting = {}, {}
            zs_list = ag_list.scan_d_zombies({}, proc=td, uid=os.getuid(), agent_pid=999999)
            self.assertEqual({z['pid'] for z in zs_list}, {5002})

            # Comma-separated string config is also supported.
            ag_str = A.Agent.__new__(A.Agent)
            ag_str.cfg = {
                'd_zombie_min_age_s': 86400.0,
                'orphan_py_min_cpu': 0.30,
                'protected_processes': 'custom_watcher.py, other_svc.py',
            }
            ag_str.jobs, ag_str.waiting = {}, {}
            zs_str = ag_str.scan_d_zombies({}, proc=td, uid=os.getuid(), agent_pid=999999)
            self.assertEqual({z['pid'] for z in zs_str}, {5002})


class PerfGateAlwaysActiveTests(unittest.TestCase):
    def test_perf_gate_active_without_rollout_timestamps(self):
        # No hardcoded rollout/grace timestamp constants remain in perf_gate.
        for attr in ('GRACE_UNTIL', 'ROLLOUT_TS', 'ENFORCE_AFTER', 'ALL_GPU_START'):
            self.assertFalse(hasattr(PG, attr), f'unexpected hardcoded timestamp attr {attr}')

        with tempfile.TemporaryDirectory() as td:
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
                r_kind = PG.check(spec_no_kind, S.header, td, now=ts)
                self.assertTrue(r_kind['problems'], f'expected kind rejection at ts={ts}')
                r_rec = PG.check(spec_no_receipt, S.header, td, now=ts)
                self.assertTrue(r_rec['problems'], f'expected receipt rejection at ts={ts}')
                self.assertTrue(any('perf_receipt' in p for p in r_rec['problems']), r_rec['problems'])


if __name__ == '__main__':
    unittest.main()
