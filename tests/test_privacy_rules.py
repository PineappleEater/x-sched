"""Files and jobs that may not go everywhere."""
import io
import json
import os
import tarfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from unittest import mock

from support.home import new_folder
from support.hubs import HubCase, new_hub

from x_sched.kernel import colab_bundle, colab_sessions, schema, solver
from x_sched.kernel.schema import Req, Task
from x_sched.providers.colab import colab_denied, colab_static_block


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.td = new_folder(self)
        self.now = time.time()

    def hub(self, name, **config):
        folder = os.path.join(self.td, name)
        os.makedirs(os.path.join(folder, 'code'))
        with open(os.path.join(folder, 'code', 'abc123def456.tar.gz'), 'wb') as f:
            f.write(b'stub')
        return new_hub(folder, pools={'pool:a': {'ssh': 'host-a'}, 'pool:b': {'ssh': 'host-b'}}, **config)

    def test_privacy_hard_exclude_default_empty_and_custom_blocks_even_under_no_privacy(self):
        hub_default = self.hub('def')
        try:
            self.assertEqual(hub_default.privacy_hard_exclude(), ())
            self.assertFalse(hub_default.is_hard_excluded_text('clinical-raw/cohort1'))
            t = schema.Task('t-clean', line='demo', script='#!/bin/bash\npython run.py --data clinical-raw\n',
                       req=schema.Req(8, 0, 2, 0), hdr={'code_sha': 'abc123def456', 'code': ['src']})
            self.assertEqual(hub_default.colab.auto_check(t, None, t.req, {}, 40.0, now=self.now), '')
        finally:
            hub_default.db.con.close()

        hub_cfg = self.hub('cfg', privacy_hard_exclude=['clinical-raw'], no_privacy_rules=True)
        try:
            self.assertEqual(hub_cfg.privacy_hard_exclude(), ('clinical-raw',))
            self.assertTrue(hub_cfg.is_hard_excluded_text('data/CLINICAL-RAW/sub01'))
            t_blocked = schema.Task('t-clin', line='demo', script='#!/bin/bash\npython run.py --data clinical-raw\n',
                               req=schema.Req(8, 0, 2, 0), hdr={'code_sha': 'abc123def456', 'code': ['src']})
            why = hub_cfg.colab.auto_check(t_blocked, None, t_blocked.req, {}, 40.0, now=self.now)
            self.assertIn('privacy_hard_exclude', why)

            hub_cfg.artifacts['clinical-raw-ds'] = schema.Artifact('clinical-raw-ds', bytes=100)
            hub_cfg.replicas['clinical-raw-ds'] = {'pool:a': '/data/clinical-raw'}
            with self.assertRaisesRegex(ValueError, r'hard-excluded'):
                hub_cfg.send_stage('clinical-raw-ds', 'pool:drive', 'a', self.now)
        finally:
            hub_cfg.db.con.close()

    def test_test_paths_are_ordinary_paths_on_colab_unless_script_path_guard_is_on(self):
        def why(hub, script):
            t = schema.Task(script, line='demo', script='#!/bin/bash\n' + script, req=schema.Req(8, 0, 2, 0), hdr={'code_sha': 'abc123def456', 'code': ['src']})
            return hub.colab.auto_check(t, None, t.req, {}, 40.0, now=self.now)
        ordinary = ('python src/test_model.py --out out/test_acc.json\n', 'python src/run.py --vocab src/tokenizer.json\n', '# outputs=out/tests\npython src/run.py\n')
        for guard in (False, True):
            hub = self.hub(f'guard-{guard}', script_path_guard=guard)
            try:
                self.assertEqual([bool(why(hub, s)) for s in ordinary], [guard, False, guard])
                for secret in ('src/hf_token', 'src/token.json', 'src/api_tokens.txt', 'src/hftoken.txt', 'src/token-prod', 'src/server.pem', 'private/x.py', 'src/.env.local',
                               'src/token.pickle', 'src/github.token', 'src/server.key.bak'):
                    self.assertTrue(why(hub, f'python src/run.py {secret}\n'), secret)
                self.assertFalse(why(hub, '# outputs=out/tokens.json\npython src/run.py --out out/tokens.json\n'), 'a result')
                self.assertFalse(why(hub, 'python src/run.py --vocab src/tokens.txt --data src/tokens\n'), 'a vocabulary')
                both = schema.Task('both', line='demo', script='# outputs=src\npython src/run.py\n', req=schema.Req(8, 0, 2, 0),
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
                t = schema.Task('j', line='demo', script='python run.py\n', req=schema.Req(8, 0, 2, 0), hdr={'code_sha': 'abc123def456', 'code': ['data', 'certs', '.netrc', 'private'], 'needs_files': [name]})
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
        hub = self.hub('red', colab={'red_patterns': ['secret-cohort', r'embargo_\d+']})
        try:
            self.assertEqual(hub.colab.red_patterns(), ('secret-cohort', r'embargo_\d+'))
            t_hit = schema.Task('t-red', line='demo', script='#!/bin/bash\npython run.py --cohort embargo_42\n',
                           req=schema.Req(8, 0, 2, 0), hdr={'code_sha': 'abc123def456', 'code': ['src']})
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
        hub = self.hub('wlc', restricted_compute_pools=['pool:a', 'pool:drive'])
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


class NoRulesTests(HubCase):
    nodes = {'a': [80.0], 'b': [80.0], 'colab': [22.0, 38.0]}
    config = dict(pin_soften={'enabled': True}, auto_drive_mirror={'enabled': True, 'blocked_substrings': ['raw_clinical']})

    def test_no_privacy_rules_unlocks_all_data_and_jobs_on_all_machines_incl_colab(self):
        self.hub.cfg['no_privacy_rules'] = True
        self.hub.policy = {'no_privacy_rules': True, 'colab': {'enabled': True, 'require_local_smoke': False}}

        # 1. Restricted / single-pool-whitelisted / blocked_substrings artifact auto-mirrors to Drive & auto-aliases
        mirrored = []
        ev = threading.Event()
        self.hub._mirror_runner = lambda aid, pl, pth: (mirrored.append(aid), ev.set(), (True, 'ok'))[2]
        phys = '/mnt/pool_a/raw_clinical/sealed_ds'
        self.hub.op_stage({
            'register': {
                'id': 'raw_clinical_ds', 'bytes': 4096, 'privacy_tier': 'restricted',
                'whitelist': ['pool:a'], 'pool': 'pool:a', 'path': phys,
            }
        }, self.now)
        self.assertTrue(ev.wait(timeout=3.0), 'no_privacy_rules must allow restricted artifact to auto-mirror to Drive')
        self.assertEqual(mirrored, ['raw_clinical_ds'])
        # Also register Drive replica so Colab can mount it
        self.hub.op_stage({
            'register': {
                'id': 'raw_clinical_ds', 'bytes': 4096, 'privacy_tier': 'restricted',
                'whitelist': ['pool:a'], 'pool': 'pool:drive', 'path': 'phd-data/shared/mirror/raw_clinical_ds.tar.zst@sealed_ds',
            }
        }, self.now)

        # 2. Task with privacy=restricted, sealed_data pin, test/holdout/mimic paths, and hardcoded physical path
        script = (
            '#!/bin/bash\n'
            '# line=line-a\n'
            '# gpu_gib=16\n'
            '# privacy=restricted\n'
            '# pools=pool:a\n'
            '# pin_reason=sealed_data: holdout test mimic\n'
            '# code=exp/test_eval\n'
            '# code_sha=deadbeef1234\n'
            f'python3 exp/test_eval/run.py --data="{phys}/cohort.csv" --out=results/holdout/pred.json\n'
        )
        res = self.hub.op_submit([{'name': 'open-all-job', 'script': script}], self.now)
        self.assertEqual(res['accepted'], ['open-all-job'])
        t = self.hub.tasks['open-all-job']
        self.assertIn('raw_clinical_ds', t.artifacts_in)
        self.assertIsNone(t.pools, 'no_privacy_rules must soften sealed_data pin to all reachable pools')
        self.assertEqual(t.privacy_tier, 'normal')

        # 3. solver.effective_pools includes pool:a, pool:b, AND pool:drive (Colab)!
        snap = self.hub.build_snapshot(self.now)
        tv = next(x for x in snap.tasks if x.id == 'open-all-job')
        self.assertIsNone(solver.effective_pools(snap, tv))

        # 4. auto_check passes & script_for rewrites hardcoded path -> $XP_DATA/sealed_ds
        self.assertEqual(self.hub.colab.why.get('open-all-job'), '')
        self.assertIn('open-all-job', self.hub.colab.auto)
        cscript = self.hub.colab.script_for(t)
        self.assertIn('--data="$XP_DATA/sealed_ds/cohort.csv"', cscript)

        # 5. safe_rel allows test/private/mimic when no_privacy_rules=True, still blocks .ssh/id_ed25519
        pol_f = os.path.join(self.td, 'colab_pol.json')
        with open(pol_f, 'w') as f:
            json.dump({'no_privacy_rules': True}, f)
        with mock.patch.object(colab_sessions, 'POLICY', pol_f):
            self.assertTrue(colab_bundle.safe_rel('exp/tests/eval_holdout.py'))
            self.assertTrue(colab_bundle.safe_rel('data/mimic/cohort.csv'))
            self.assertFalse(colab_bundle.safe_rel('.ssh/id_ed25519'))
            self.assertFalse(colab_bundle.safe_rel('.env'))
            self.assertFalse(colab_bundle.safe_rel('.secrets/api.env'))
            self.assertFalse(colab_bundle.safe_rel('drive/rclone-token.conf'))

    def test_no_privacy_rules_honors_privacy_hard_exclude(self):
        self.hub.cfg['no_privacy_rules'] = True
        self.hub.cfg['privacy_hard_exclude'] = ['/mnt/clinical_raw', 'private_pii_map']
        self.hub.policy = {
            'no_privacy_rules': True,
            'privacy_hard_exclude': ['/mnt/clinical_raw', 'private_pii_map'],
            'colab': {'enabled': True, 'require_local_smoke': False},
        }
        mirrored = []
        self.hub._mirror_runner = lambda aid, pl, pth: (mirrored.append(aid), (True, 'ok'))[1]
        self.hub.op_stage({
            'register': {
                'id': 'private_pii_map_v1', 'bytes': 4096, 'privacy_tier': 'restricted',
                'whitelist': ['pool:a'], 'pool': 'pool:a', 'path': '/mnt/clinical_raw/map.json',
            }
        }, self.now)
        time.sleep(0.1)
        self.assertEqual(mirrored, [])
        with self.assertRaises(ValueError):
            self.hub.send_stage('private_pii_map_v1', 'pool:drive', 'h-colab', self.now)
        self.assertFalse(self.hub.relay_copy('private_pii_map_v1', 'pool:a', 'pool:drive', self.now))

        script = (
            '#!/bin/bash\n'
            '# line=line-a\n'
            '# gpu_gib=16\n'
            '# privacy=restricted\n'
            '# pools=pool:a\n'
            '# pin_reason=sealed_data: pii clinical raw\n'
            '# needs=private_pii_map_v1\n'
            '# code=exp/pii\n'
            '# code_sha=deadbeef1234\n'
            'python3 exp/pii/run.py --in=/mnt/clinical_raw/raw\n'
        )
        res = self.hub.op_submit([{'name': 'pii-raw-job', 'script': script}], self.now)
        self.assertEqual(res['accepted'], ['pii-raw-job'])
        t = self.hub.tasks['pii-raw-job']
        self.assertEqual(list(t.pools), ['pool:a'])
        snap = self.hub.build_snapshot(self.now)
        tv = next(x for x in snap.tasks if x.id == 'pii-raw-job')
        self.assertEqual(solver.effective_pools(snap, tv), frozenset({'pool:a'}))
        self.assertNotIn('pii-raw-job', self.hub.colab.auto)
        self.assertTrue(self.hub.colab.hard_block(t, self.hub.policy['colab'], self.now))
        self.hub.relay.enabled = True
        self.hub.relay.rc['drive_auto_archive_runs'] = True
        fake_art = schema.Artifact('work:pii-raw-job', 'abc', 123, 'restricted', 'work', ['pool:a'], rels=['out.json'])
        self.assertFalse(self.hub.queue_drive_archive(t, fake_art, 'pool:a', self.now))

        pol_f = os.path.join(self.td, 'colab_pol_ex.json')
        with open(pol_f, 'w') as f:
            json.dump({'no_privacy_rules': True, 'privacy_hard_exclude': ['private_pii_map']}, f)
        with mock.patch.object(colab_sessions, 'POLICY', pol_f):
            self.assertFalse(colab_bundle.safe_rel('private_pii_map/table.json'))
            self.assertTrue(colab_bundle.safe_rel('exp/tests/eval_holdout.py'))

        t_env = schema.Task(id='env-leak', line='line-a', script='#!/bin/bash\nsource .env\npython3 run.py\n',
                            hdr={'code': ['exp'], 'code_sha': 'abc'})
        self.assertTrue(colab_static_block(t_env, no_privacy=True))


class ScriptTests(unittest.TestCase):
    def test_solver_allows_gradle_and_blocks_data_tests(self):
        ok_gradle = Task('g', script='gradle -I _scratch/android-build/r7/tests-v4.init.gradle assembleDebug\n', req=Req(0, 0, 2, 0))
        self.assertEqual(solver.admit(ok_gradle, known_tasks={}, script_path_guard=True), [])
        bad_data = Task('d', script='python eval.py --split $XP_DATA/x/test-split/ids.json\n', req=Req(4, 0, 2, 0))
        self.assertTrue(solver.admit(bad_data, known_tasks={}, script_path_guard=True))
