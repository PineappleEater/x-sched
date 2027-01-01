"""Jobs that can run on any node, because x-sched brings their inputs."""
import json
import os
import unittest
from pathlib import Path
from unittest import mock

from support.agents import bare_agent
from support.home import new_folder
from support.hubs import new_hub
from support.relay import RelayCase, write

from x_sched.client import checks
from x_sched.kernel import script_paths
from x_sched.kernel.schema import Artifact, Attempt, Decision, Req, Task


class InferenceTests(unittest.TestCase):
    EVAL = ('#!/usr/bin/env bash\n# needs=mcd-fp\n# code=ng\ncd "$XP_WORK"\nexec "$XP_PY" ng/export.py \\\n'
            '--output-dir "$XP_WORK/ng/exports/m3/mcd/f0" \\\n--checkpoint "$XP_WORK/ng/checkpoints/m3-f0/train-v1/last_model.pth" \\\n'
            '--source "$XP_WORK/ng/source" --readout "$XP_WORK/ng/readout.json" --refs "$XP_WORK/frozen/score"\n')

    def test_outputs_inputs(self):
        self.assertEqual(script_paths.outputs_of(self.EVAL), ['ng/exports/m3/mcd/f0'])
        self.assertEqual(script_paths.outputs_of(self.EVAL, ['a/b', '../x', '/abs']), ['a/b'])          # Declared wins; unsafe paths dropped
        allr, inp = script_paths.inputs_of(self.EVAL, ['ng/exports/m3/mcd/f0'], ['ng'])
        self.assertIn('ng/source', allr)
        self.assertEqual(inp, ['ng/checkpoints/m3-f0/train-v1/last_model.pth', 'ng/source', 'ng/readout.json', 'frozen/score'])
        _, inp2 = script_paths.inputs_of(self.EVAL + '--nextgen-dir "$XP_WORK/ng"\n', ['ng/exports/m3/mcd/f0'], ['ng'])
        self.assertNotIn('ng', inp2, 'root-dir arg (parent of other refs) should not be staged')
        s3 = '#!/bin/bash\ncat > ng/score-configs/x.json <<EOF\n{}\nEOF\nexec "$XP_PY" score.py --config "$XP_WORK/ng/score-configs/x.json" --refs "$XP_WORK/frozen/score"\n'
        self.assertEqual(script_paths.inputs_of(s3, script_paths.outputs_of(s3), ['ng'])[1], ['frozen/score'], 'heredoc config written by script is not an input')

    def test_norm(self):
        self.assertEqual(script_paths.norm('a/b/'), 'a/b')
        self.assertIsNone(script_paths.norm('a/../b'))
        self.assertIsNone(script_paths.norm('a b'))


class PortableCase(RelayCase):
    config = dict(portable_legacy_env=[['rl-eval-', 'env-x']])
    relay = dict(env_auto_build=True, link_bps={'pool:a': 400000}, link_max={'pool:a': 1})

    def setUp(self):
        envs = new_folder(self)
        write(os.path.join(envs, 'build_env.sh'), '#!/bin/bash\nset -e\nmkdir -p "$2/$1/bin"\nprintf "#!/bin/sh\\n" > "$2/$1/bin/python"\n'
                                                       'chmod +x "$2/$1/bin/python"\necho "ENV_OK $1 0123456789abcdef"\n')
        write(os.path.join(envs, 'env-x', 'lock.txt'), 'torch==2.8\n')
        self.config = dict(self.config, envs_dir=envs)
        super().setUp()

    TRAIN = '#!/bin/bash\n# line=rl\n# outputs=ng/ck/m3-f0/train-v1/last_model.pth,ng/ck/m3-f0/train-v1/complete.json\ntrue\n'
    EVAL = ('#!/bin/bash\n# line=rl\n# code=ng\ncd "$XP_WORK"\nexec "$XP_PY" ng/export.py --output-dir "$XP_WORK/ng/exports/m3/mcd/f0" '
            '--checkpoint "$XP_WORK/ng/ck/m3-f0/train-v1/last_model.pth" --refs "$XP_WORK/frozen/score"\n')


class HomeTests(PortableCase):
    """Task header # home=<pool> overrides line_home per task."""
    def test_home_header_overrides_line_home(self):
        t = self.submit('rl-train-hb', self.TRAIN.replace('m3-f0', 'hb').replace('# line=rl\n', '# line=rl\n# home=b\n'))
        self.assertEqual(self.hub.task_home(t), 'pool:b')
        Bw = self.dirs['pool:b']['work']
        write(os.path.join(Bw, 'ng/ck/hb/train-v1/last_model.pth'), 'w')
        write(os.path.join(Bw, 'ng/ck/hb/train-v1/complete.json'), '{}')
        self.finish_on(t, 'b')
        self.assertEqual(t.hdr['sync']['state'], 'home', 'finished on own home pool, no sync to line_home')
        self.assertEqual(sorted(self.hub.replicas['work:rl-train-hb']), ['pool:b'])

    def test_unknown_home_falls_back_to_line_home(self):
        t = self.submit('rl-train-hx', self.TRAIN.replace('m3-f0', 'hx'))
        t.hdr['home'] = 'nowhere'                             # A node that has been removed since the submission
        self.assertEqual(self.hub.task_home(t), 'pool:a')

    def test_shared_nas_alias(self):
        self.hub.relay.pools['pool:gpu-cluster'] = dict(work='/x/xk_work-gpu-cluster', ssh='gpu-cluster')
        self.hub.cfg['relay']['home_alias'] = {'pool:gpu-node-c': 'pool:gpu-cluster'}
        t = self.submit('rl-train-hw', self.TRAIN.replace('m3-f0', 'hw').replace('# line=rl\n', '# line=rl\n# home=gpu-node-c\n'))
        self.assertEqual(self.hub.task_home(t), 'pool:gpu-cluster')

    def test_no_home_header_keeps_line_home(self):
        t = self.submit('rl-train-hn', self.TRAIN.replace('m3-f0', 'hn'))
        self.assertEqual(self.hub.task_home(t), 'pool:a')


class EnvironmentTests(PortableCase):
    def test_env_missing_stays_pending_with_advice(self):
        t = self.submit('rl-x', '#!/bin/bash\n# line=rl\n# env=never-built\n# gpu_gib=2\ntrue\n')
        snap = self.hub.build_snapshot(self.now)
        self.assertNotIn(t.id, [x.id for x in snap.tasks])
        self.assertEqual(t.state, 'pending')
        self.assertTrue(any(a.get('kind') == 'env_not_built' and 'never-built not built yet' in a['msg'] for a in self.hub.advice()))

    def test_env_build_relayed(self):
        r = self.hub.op_portable(dict(env_build=dict(tag='env-x', pool='pool:b')), self.now)
        self.assertTrue(r['queued'])
        self.hub.relay.pump()
        self.assertEqual(self.hub.replicas['env:env-x']['pool:b'], os.path.join(self.dirs['pool:b']['data'], 'env-x'))
        self.assertTrue(os.access(os.path.join(self.dirs['pool:b']['data'], 'env-x', 'bin', 'python'), os.X_OK))

    def test_an_environment_below_the_home_directory_of_a_node(self):
        with mock.patch.dict(os.environ, HOME=self.td):
            self.hub.relay.pools['pool:b']['data'] = '~/b/data'
            self.hub.op_portable(dict(env_build=dict(tag='env-x', pool='pool:b')), self.now)
            self.hub.relay.pump()
            found = bare_agent(cfg={}, root=self.td).env_python(dict(env='env-x', env_path=self.hub.replicas['env:env-x']['pool:b']))
        self.assertEqual(found, os.path.join(self.dirs['pool:b']['data'], 'env-x/bin/python'))

    def test_where_an_environment_does_not_work(self):
        bad = self.hub.relay.env_unsupported_pools
        self.assertEqual(bad('env-x', self.hub.pool_of), set(), 'there is no hosts.json')
        hosts, no = os.path.join(self.hub.relay.envs_src, 'env-x', 'hosts.json'), {'status': 'unsupported', 'reason': 'old driver'}
        for rows, pools in (({'a': no, 'b': {'status': 'ok'}}, {'pool:a'}), ({'host-b': no}, {'pool:b'}), ({'b': no, 'gone': no}, {'pool:b'}), ([1], set()), ({'a': 'no'}, set())):
            with self.subTest(rows=rows):
                write(hosts, json.dumps(rows))
                self.assertEqual(bad('env-x', {'a': 'pool:a'}), pools)

    def test_label_counts_as_env_and_run_cmd_carries_path(self):
        self.hub.artifacts['stack-x'] = Artifact('stack-x')
        self.hub.replicas['stack-x'] = {'pool:b': '$XP_DATA/stack-x'}
        t = self.submit('rl-y', '#!/bin/bash\n# line=rl\n# env=stack-x\n# gpu_gib=2\ntrue\n')
        snap = self.hub.build_snapshot(self.now)
        tv = next(x for x in snap.tasks if x.id == t.id)
        self.assertIn('env:stack-x', tv.artifacts_in)
        self.hub.apply(Decision('run', t.id, 'b/0'), self.now)
        cmd = [x for x in self.hub.cmds['b'] if x['cmd'] == 'run'][-1]
        self.assertEqual((cmd['env'], cmd['env_path']), ('stack-x', '$XP_DATA/stack-x'))

    def test_agent_sets_xp_py_or_refuses(self):
        ag = bare_agent()
        data = self.dirs['pool:b']['data']
        ag.cfg, ag.root = dict(env=dict(XP_DATA=data)), self.td
        self.assertEqual(ag.env_python(dict(env='e1')), '', 'no fallback when env is absent')
        write(os.path.join(data, 'e1', 'bin', 'python'), '#!/bin/sh\n')
        os.chmod(os.path.join(data, 'e1', 'bin', 'python'), 0o755)
        self.assertEqual(ag.env_python(dict(env='e1')), os.path.join(data, 'e1', 'bin', 'python'))
        self.assertEqual(ag.env_python(dict(env='zz', env_path='$XP_DATA/e1')), os.path.join(data, 'e1', 'bin', 'python'))
        with mock.patch.dict(os.environ, HOME=os.path.dirname(data)):
            ag.cfg = dict(env=dict(XP_DATA=f'~/{os.path.basename(data)}'))
            self.assertEqual(ag.env_python(dict(env='e1')), os.path.join(data, 'e1', 'bin', 'python'))

    def test_a_copy_of_an_environment_on_a_disk_of_the_node(self):
        """It is faster than the one on shared storage, and taken if it is complete and built from the same lock file."""
        ag, folder = bare_agent(cfg={}, root=self.td), Path(self.td)
        shared, local = folder / 'nas/e1', folder / 'local_envs/e1'
        for env in (shared, local):
            write(str(env / 'bin/python'), '#!/bin/sh\n')
            (env / 'bin/python').chmod(0o755)
        for mark, sha, expected in ((None, '', shared), ('tag=e1\n', '', shared), ('lock_sha256=abc123\ntag=e1\n', '', local), (None, 'abc123', local), (None, 'zzz999', shared)):
            if mark:
                (local / '.env_ok').write_text(mark)
            with self.subTest(mark=mark, sha=sha):
                self.assertEqual(ag.env_python(dict(env='e1', env_path=str(shared), env_sha=sha)), str(expected / 'bin/python'))


class BackfillTests(PortableCase):
    def test_register_sealed_moves_within_compute_not_drive(self):
        aid = 'work-static:vision:vision-std-xd/score'
        r = self.hub.register_work([dict(aid=aid, kind='work-static', rels=['vision-std-xd/score'], bytes=100, sha256='a' * 64, sealed=True,
                                         replicas=[dict(pool='pool:a', path='$XP_WORK')])], self.now)
        self.assertEqual(r, [aid])
        a = self.hub.artifacts[aid]
        self.assertEqual(a.privacy_tier, 'restricted')
        self.assertNotIn('pool:drive', a.whitelist)
        self.assertIn('pool:a', a.whitelist)
        self.assertIn('pool:b', a.whitelist)
        self.assertTrue(self.hub.stageable(aid, a), 'stageable within whitelisted compute pools')
        self.assertFalse(self.hub.relay_copy(aid, 'pool:a', 'pool:drive', self.now), 'never uploads to drive')
        self.assertTrue(self.hub.relay_copy(aid, 'pool:a', 'pool:b', self.now), 'can move between compute pools')

    def test_backfill_syncs_historical_done_to_home(self):
        t = self.submit('rl-train-m3-f0', self.TRAIN)
        # A historical DB entry predates the output verification flag.
        t.hdr.pop('_verify_outputs', None)
        Bw = self.dirs['pool:b']['work']
        write(os.path.join(Bw, 'ng/ck/m3-f0/train-v1/last_model.pth'), 'w')
        write(os.path.join(Bw, 'ng/ck/m3-f0/train-v1/complete.json'), '{}')
        self.hub.tasks[t.id].state = 'running'
        a = Attempt(f'{t.id}~1', t.id, 'b', 'b/0', '0', t.req, 'running', self.now, self.now)
        self.hub.attempts[a.id] = a
        self.hub.end_attempt(a, 0, self.now + 1, '')          # done -> on_task_done queues measure + sync to home
        self.hub.relay.pump(); self.hub.relay.pump()          # inline: runs measure and sync synchronously
        self.assertEqual(t.hdr['sync']['state'], 'synced')
        self.assertIn('pool:a', self.hub.replicas['work:' + t.id])
        # Delete home replica to simulate historical gap; backfill must restore it
        self.hub.replicas['work:' + t.id].pop('pool:a')
        self.hub.db.del_replica('work:' + t.id, 'pool:a')
        self.hub.backfill_ts = 0
        n = self.hub.backfill(self.now + 100)
        self.assertGreaterEqual(n, 1)
        self.hub.relay.pump(); self.hub.relay.pump()
        self.assertIn('pool:a', self.hub.replicas['work:' + t.id], 'backfill restored home replica')


class UpdateTests(unittest.TestCase):
    def test_update_on_terminal_task_is_benign(self):
        td = new_folder(self)
        hub = new_hub(td)
        self.addCleanup(hub.db.con.close)
        hub.tasks['x'] = Task('x', req=Req(vram=0), state='failed')
        hub.tasks['x'].hdr['pin_reason'] = ''
        answer = hub.op_update('x', dict(pools_add=['pool:a']))
        self.assertEqual((answer['state'], answer['updated']), ('failed', False))


class GateTests(PortableCase):
    def setUp(self):
        super().setUp()
        self.hub.cfg['policy_profile'] = 'strict-lab'

    def rej(self, name, script, **hdr):
        r = self.hub.op_submit([dict(name=name, script=script, header=hdr)], self.now)
        return r['rejected'].get(name)

    def test_hub_gate(self):
        msg = self.rej('g1', '#!/bin/bash\n# machines=a\n# pin_reason=data_local_only: ckpt\ntrue\n')
        self.assertIn('# needs=', msg[0])
        self.assertIn('stages checkpoints, data, and environments automatically', msg[0])
        self.assertIn('PIN_REASON_REQUIRED', self.rej('g2', '#!/bin/bash\n# pools=pool:a\ntrue\n')[0])
        self.assertIn('PIN_REASON_ENUM', self.rej('g3', '#!/bin/bash\n# machines=a\n# pin=hard\n# pin_reason=because\ntrue\n')[0])
        self.assertIsNone(self.rej('g4', '#!/bin/bash\n# machines=a\n# pin_reason=hw_timing_fairness: same card\ntrue\n'))
        self.assertIsNone(self.rej('g5', '#!/bin/bash\n# machines=a\ntrue\n'), 'unreasoned machines= allowed (auto-unpins after 30 min)')
        self.assertIsNone(self.rej('g6', '#!/bin/bash\n# env=x\n# outputs=o\ntrue\n'))
        self.assertIn('RETIRED', self.rej('g7', '#!/bin/bash\n# pin_reason=data_local_only\ntrue\n')[0], 'retired reason rejected even without pin')
        self.assertIsNone(self.rej('g8', '#!/bin/bash\n# machines=a\n# pin_reason=sealed_data: frozen test\ntrue\n'))

    def test_huge_data_threshold(self):
        self.hub.artifacts['big'] = Artifact('big', bytes=310 * 10**9)
        self.hub.artifacts['small'] = Artifact('small', bytes=10**9)
        self.assertIsNone(self.rej('h1', '#!/bin/bash\n# machines=a\n# needs=big\n# pin_reason=huge_data: 310 GB\ntrue\n'))
        self.assertIn('>=300 GB', self.rej('h2', '#!/bin/bash\n# machines=a\n# needs=small\n# pin_reason=huge_data: big\ntrue\n')[0])

    def test_xctl_gate(self):
        old_prof = os.environ.get('XK_POLICY_PROFILE')
        os.environ['XK_POLICY_PROFILE'] = 'strict-lab'
        try:
            with self.assertRaises(SystemExit) as cm:
                checks.ask_gates([dict(name='x', script='#!/bin/bash\n# machines=gpu-node-a\n# pin_reason=data_local_only: c\ntrue\n', header={})])
            self.assertIn('PIN_REASON_RETIRED', str(cm.exception.code))
            checks.ask_gates([dict(name='y', script='#!/bin/bash\n# machines=gpu-node-a\n# pin_reason=hw_timing_fairness: t\n# kind=cpu\n# workers=auto\ntrue\n', header={})])
            checks.ask_gates([dict(name='z', script='#!/bin/bash\n# env=venv-vision\n# outputs=a\n# kind=cpu\n# workers=auto\ntrue\n', header={})])
        finally:
            if old_prof is None:
                os.environ.pop('XK_POLICY_PROFILE', None)
            else:
                os.environ['XK_POLICY_PROFILE'] = old_prof


class ScriptTests(unittest.TestCase):
    def test_the_python_path_is_no_input(self):
        script = ('#!/usr/bin/env bash\nPYTHONPATH="$XP_WORK/tools/scripts:$XP_WORK/lib" "$XP_PY" run.py '
                  '--data "$XP_WORK/frozen/val.json" --out "$XP_WORK/out/res"\n')
        self.assertEqual(script_paths.inputs_of(script, ['out/res'])[1], ['frozen/val.json'])
