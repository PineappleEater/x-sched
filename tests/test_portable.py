"""Portable jobs: relay transfer (fake SSH runner mapping hosts to temp dirs with real tar/sha256),
artifact registration and home sync, input inference, env->XP_PY, unpin migration, and pin admission (pin_policy)."""
import json
import os
import secrets
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from x_sched.client import checks
from x_sched.kernel import hub as H, relay_commands, relay_runner, script_paths
from x_sched.kernel import solver  # noqa: E402
from x_sched.kernel.schema import Artifact, Attempt, Decision, Slot  # noqa: E402


# Tests make files look old by changing their date. What the file system notes on its own says that they were written just now.
by_date = mock.patch.object(relay_commands, 'WRITTEN', 'written = lambda s: s.st_mtime')


class FakeSSH(relay_runner.Runner):
    """Fake SSH runner: records aliases and runs commands locally in bash against temp host dirs, with optional tamper hook."""
    def __init__(self):
        self.calls, self.corrupt = [], None

    def argv(self, alias, cmd='bash -s'):
        return ['FAKE', alias or 'local', cmd]

    def run(self, argv, input=None, timeout=600, env=None):
        self.calls.append(('run', argv[1], argv[2][:60]))
        return super().run(['bash', '-c', argv[2]], input=input, timeout=timeout)

    def pipe(self, src_argv, dst_argv, bps, timeout, src_input=None, dst_input_prefix=None, env=None):
        self.calls.append(('pipe', src_argv[1] if src_argv[0] == 'FAKE' else 'local', dst_argv[1], bps))
        s = ['bash', '-c', src_argv[2]] if src_argv[0] == 'FAKE' else src_argv
        r = super().pipe(s, ['bash', '-c', dst_argv[2]], 0, timeout)
        if self.corrupt:
            self.corrupt()
        return r


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


class Inference(unittest.TestCase):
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


class Base(unittest.TestCase):
    """Two pools: pool:a = home for line rl; pool:b = remote host. All dirs live under temp dir."""
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        td = self.td = self._td.name
        key = os.path.join(td, 'admin.key')
        write(key, secrets.token_hex(16))
        self.dirs = {p: dict(work=os.path.join(td, p[5:], 'work'), data=os.path.join(td, p[5:], 'data')) for p in ('pool:a', 'pool:b')}
        for d in self.dirs.values():
            os.makedirs(d['work']); os.makedirs(d['data'])
        envs = os.path.join(td, 'repo', 'tools', 'envs')
        write(os.path.join(envs, 'build_env.sh'), '#!/bin/bash\nset -e\nmkdir -p "$2/$1/bin"\nprintf "#!/bin/sh\\n" > "$2/$1/bin/python"\n'
                                                   'chmod +x "$2/$1/bin/python"\necho "ENV_OK $1 0123456789abcdef"\n')
        write(os.path.join(envs, 'env-x', 'lock.txt'), 'torch==2.8\n')
        cfg = dict(keys=dict(admin=key), db=os.path.join(td, 'hub.db'), stale_s=60, pools_of_host={'a': 'pool:a', 'b': 'pool:b'},
                   pools={'pool:a': {'ssh': 'host-a'}, 'pool:b': {'ssh': 'host-b'}}, line_home={'rl': 'pool:a'},
                   solver=dict(allow_stage=True),
                   relay=dict(inline=True, env_auto_build=True, agent_configs=os.path.join(td, 'none'), pool_dirs=self.dirs, envs_src=envs,
                              link_bps={'pool:a': 400000}, link_max={'pool:a': 1}),
                   portable_legacy_env=[['rl-eval-', 'env-x']])
        self.hub = H.Hub(cfg, td)
        self.fake = self.hub.relay.runner = FakeSSH()
        self.now = time.time()
        for name, pool in (('a', 'pool:a'), ('b', 'pool:b')):
            self.hub.hosts[name] = dict(pool=pool, last=self.now, hb={}, cpu=32.0, ram=64.0, paused=False, caps=frozenset(), shared=[], cpu_phys=0.0)
            self.hub.slots[f'{name}/0'] = Slot(f'{name}/0', name, '0', '24g', 24.0, pool)
            self.hub.slots[f'{name}/cpu'] = Slot(f'{name}/cpu', name, None, 'cpu', 0.0, pool)

    def tearDown(self):
        self.hub.db.con.close()
        self._td.cleanup()

    def submit(self, name, script, **hdr):
        r = self.hub.op_submit([dict(name=name, script=script, header=hdr)], self.now)
        self.assertEqual(r['accepted'], [name], r)
        return self.hub.tasks[name]

    def finish_on(self, t, host):
        a = Attempt(f'{t.id}~1', t.id, host, f'{host}/0', '0', t.req, 'running', self.now, self.now)
        self.hub.attempts[a.id] = a
        t.state = 'running'
        self.hub.end_attempt(a, 0, self.now + 1, '')
        self.hub.relay.pump()
        self.hub.relay.pump()
        self.hub.relay.pump()

    TRAIN = '#!/bin/bash\n# line=rl\n# outputs=ng/ck/m3-f0/train-v1/last_model.pth,ng/ck/m3-f0/train-v1/complete.json\ntrue\n'
    EVAL = ('#!/bin/bash\n# line=rl\n# code=ng\ncd "$XP_WORK"\nexec "$XP_PY" ng/export.py --output-dir "$XP_WORK/ng/exports/m3/mcd/f0" '
            '--checkpoint "$XP_WORK/ng/ck/m3-f0/train-v1/last_model.pth" --refs "$XP_WORK/frozen/score"\n')


class RelayCopy(Base):
    def test_copy_verifies_sha_moves_aside_and_skips_identical(self):
        A, B = self.dirs['pool:a']['work'], self.dirs['pool:b']['work']
        write(os.path.join(A, 'x/out/f.txt'), 'new\n')
        write(os.path.join(B, 'x/out/f.txt'), 'stale\n')
        sha = self.hub.relay.measure('pool:a', [('k', 'work', ['x/out'])])['k']['sha']
        job = dict(kind='copy', key=('copy', 'w', 'pool:b'), aid='w', src='pool:a', dst='pool:b', root='work', rels=['x/out'], sha=sha)
        res = self.hub.relay.do_copy(job)
        self.assertTrue(res['ok'], res)
        self.assertEqual(open(os.path.join(B, 'x/out/f.txt')).read(), 'new\n')
        aside = [n for n in os.listdir(os.path.join(B, 'x')) if n.startswith('out.pre-xk-')]
        self.assertEqual(len(aside), 1, 'old content moved aside and preserved, not deleted')
        self.assertEqual(open(os.path.join(B, 'x', aside[0], 'f.txt')).read(), 'stale\n')
        pipes = [c for c in self.fake.calls if c[0] == 'pipe']
        self.assertEqual(pipes, [('pipe', 'host-a', 'host-b', 400000.0)], 'relayed via hub with link rate limit on pool:a end')
        self.assertTrue(self.hub.relay.do_copy(job).get('skipped'), 'identical content skipped without retransfer')

    def test_sha_mismatch_detected(self):
        A, B = self.dirs['pool:a']['work'], self.dirs['pool:b']['work']
        write(os.path.join(A, 'y/f'), 'abc\n')
        sha = self.hub.relay.measure('pool:a', [('k', 'work', ['y'])])['k']['sha']
        self.fake.corrupt = lambda: write(os.path.join(B, 'y/f'), 'tampered\n')
        res = self.hub.relay.do_copy(dict(kind='copy', key=1, aid='y', src='pool:a', dst='pool:b', root='work', rels=['y'], sha=sha))
        self.assertFalse(res['ok'])
        self.assertIn('sha256 mismatch', res['err'])

    def test_add_only_keeps_existing_files(self):
        A, B = self.dirs['pool:a']['work'], self.dirs['pool:b']['work']
        write(os.path.join(A, 'z/f.txt'), 'new\n')
        write(os.path.join(A, 'z/g.txt'), 'add\n')
        write(os.path.join(B, 'z/f.txt'), 'new\n')                # Existing identical file: skipped, missing files filled
        sha = self.hub.relay.measure('pool:a', [('k', 'work', ['z'])])['k']['sha']
        res = self.hub.relay.do_copy(dict(kind='copy', key=1, aid='z', src='pool:a', dst='pool:b', root='work', rels=['z'], sha=sha, add_only=True))
        self.assertTrue(res['ok'], res)
        self.assertEqual(open(os.path.join(B, 'z/g.txt')).read(), 'add\n', 'missing file filled')
        write(os.path.join(B, 'z/f.txt'), 'old-keep\n')           # Existing differing file: add-only preserves it and flags sha mismatch
        res = self.hub.relay.do_copy(dict(kind='copy', key=2, aid='z', src='pool:a', dst='pool:b', root='work', rels=['z'], sha=sha, add_only=True))
        self.assertFalse(res['ok'])
        self.assertEqual(res['err'], 'pool:b already has another version of z/f.txt')
        self.assertEqual(open(os.path.join(B, 'z/f.txt')).read(), 'old-keep\n', 'never overwrite existing file')

    def test_source_changed_after_register_is_resealed(self):
        """If source is modified after registration and destination matches current source, reseal instead of retrying sha mismatch forever."""
        A = self.dirs['pool:a']['work']
        write(os.path.join(A, 'r/f.txt'), 'v1\n')
        old = self.hub.relay.measure('pool:a', [('k', 'work', ['r'])])['k']['sha']
        write(os.path.join(A, 'r/extra.txt'), 'later\n')
        res = self.hub.relay.do_copy(dict(kind='copy', key=3, aid='r', src='pool:a', dst='pool:b', root='work', rels=['r'], sha=old, add_only=True))
        self.assertTrue(res['ok'], res)
        self.assertEqual(res['resealed']['old'], old)
        self.assertNotEqual(res['sha'], old)

    def test_link_concurrency_cap(self):
        rl = self.hub.relay
        rl.inline, gate = False, threading.Event()
        rl._exec = lambda job: gate.wait(5)
        for i in range(3):
            rl.submit(dict(kind='copy', key=('copy', f'w{i}', 'pool:a'), aid=f'w{i}', src='pool:b', dst='pool:a'))
        rl.submit(dict(kind='copy', key=('copy', 'z', 'pool:b'), aid='z', src='pool:c', dst='pool:b'))
        self.assertEqual(rl.pump(), 2, 'pool:a link cap 1 + other link 1')
        self.assertEqual(sorted(k[1] for k in rl.running), ['w0', 'z'])
        gate.set()

    def test_bw_recorded(self):
        self.hub.relay.observe_bw('pool:a', 'pool:b', 4e6, 2.0)
        self.assertEqual(self.hub.relay.bw_table()['pool:a->pool:b'], 2e6)
        self.assertEqual(self.hub.relay.bw_table()['pool:b->pool:a'], 400000.0, 'unmeasured link uses configured rate cap')


class SyncRecover(Base):
    def test_lost_relay_jobs_are_requeued_after_restart(self):
        """After hub restart loses in-memory relay queue, sync_recover re-enqueues tasks stuck in syncing/measuring."""
        t = self.submit('rl-train-m3-f0', self.TRAIN)
        Bw = self.dirs['pool:b']['work']
        write(os.path.join(Bw, 'ng/ck/m3-f0/train-v1/last_model.pth'), 'weights')
        write(os.path.join(Bw, 'ng/ck/m3-f0/train-v1/complete.json'), '{}')
        self.finish_on(t, 'b')
        self.assertEqual(t.hdr['sync']['state'], 'synced')
        now = time.time()
        t.hdr['sync'] = dict(state='syncing', pool='pool:a', src='pool:b', ts=now - 600)   # Simulate lost relay queue during home sync
        os.remove(os.path.join(self.dirs['pool:a']['work'], 'ng/ck/m3-f0/train-v1/last_model.pth'))
        self.hub.replicas['work:rl-train-m3-f0'].pop('pool:a', None)
        self.assertEqual(self.hub.sync_recover(now), 1)
        self.assertTrue(self.hub.relay.busy(('copy', 'work:rl-train-m3-f0', 'pool:a')), 're-enqueued')
        self.hub.relay.pump()
        self.assertEqual(t.hdr['sync']['state'], 'synced', 'inline relay completes sync to home')
        t.hdr['sync'] = dict(state='syncing', pool='pool:a', src='pool:b', ts=now - 10)
        self.assertEqual(self.hub.sync_recover(now), 0, 'fresh syncing task untouched')


class WorkArtifacts(Base):
    def test_done_registers_and_syncs_home(self):
        t = self.submit('rl-train-m3-f0', self.TRAIN)
        Bw = self.dirs['pool:b']['work']
        write(os.path.join(Bw, 'ng/ck/m3-f0/train-v1/last_model.pth'), 'weights')
        write(os.path.join(Bw, 'ng/ck/m3-f0/train-v1/complete.json'), '{}')
        self.finish_on(t, 'b')
        art = self.hub.artifacts['work:rl-train-m3-f0']
        self.assertEqual(sorted(self.hub.replicas['work:rl-train-m3-f0']), ['pool:a', 'pool:b'])
        self.assertEqual(art.bytes, 9)
        self.assertEqual(t.hdr['sync']['state'], 'synced')
        self.assertEqual(t.hdr['sync']['sha'], art.sha256)
        self.assertEqual(open(os.path.join(self.dirs['pool:a']['work'], 'ng/ck/m3-f0/train-v1/last_model.pth')).read(), 'weights')
        self.assertEqual(art.rep_sha, {'pool:b': art.sha256, 'pool:a': art.sha256})

    def test_names_of_outputs_keep_them_on_their_node_only_with_script_path_guard(self):
        for i, (guard, out) in enumerate(((False, 'results/test_acc.json'), (False, 'private/keys/map.json'), (False, 'holdout/a.json'), (True, 'holdout/b.json'))):
            self.hub.cfg['script_path_guard'] = guard
            t = self.submit(f'rl-{i}', f'#!/bin/bash\n# line=rl\n# outputs={out}\ntrue\n')
            write(os.path.join(self.dirs['pool:b']['work'], out), '{}')
            self.finish_on(t, 'b')
            self.assertEqual((t.state, self.hub.artifacts['work:' + t.id].privacy_tier), ('outputs_missing', 'restricted') if guard else ('done', 'normal'), out)
            self.assertEqual(os.path.exists(os.path.join(self.dirs['pool:a']['work'], out)), not guard, out)

    def test_home_run_no_sync_and_missing_outputs_flagged(self):
        t = self.submit('rl-train-home', self.TRAIN.replace('m3-f0', 'h'))
        write(os.path.join(self.dirs['pool:a']['work'], 'ng/ck/h/train-v1/last_model.pth'), 'w')
        write(os.path.join(self.dirs['pool:a']['work'], 'ng/ck/h/train-v1/complete.json'), '{}')
        self.finish_on(t, 'a')
        self.assertEqual(t.hdr['sync']['state'], 'home')
        t2 = self.submit('rl-train-miss', self.TRAIN.replace('m3-f0', 'miss'))
        self.finish_on(t2, 'b')
        self.assertEqual(t2.hdr['sync']['state'], 'outputs_missing')
        self.assertNotIn('work:rl-train-miss', self.hub.artifacts)

    def test_child_inputs_resolved_and_static_registered_lazily(self):
        p = self.submit('rl-train-m3-f0', self.TRAIN)
        Bw, Aw = self.dirs['pool:b']['work'], self.dirs['pool:a']['work']
        write(os.path.join(Bw, 'ng/ck/m3-f0/train-v1/last_model.pth'), 'weights')
        write(os.path.join(Bw, 'ng/ck/m3-f0/train-v1/complete.json'), '{}')
        write(os.path.join(Aw, 'frozen/score/ref.npy'), 'ref')
        self.finish_on(p, 'b')
        c = self.submit('rl-eval-m3-f0-mcd', self.EVAL, after=['rl-train-m3-f0'], env='env-x')
        self.hub.op_portable(dict(env_register=dict(tag='env-x', pool='pool:a', path='/opt/env-x')), self.now)
        ids = [x[0] for x in self.hub.work_inputs(c)]
        self.assertEqual(ids, ['work:rl-train-m3-f0', 'work-static:rl:frozen/score'])
        snap = self.hub.build_snapshot(self.now)                # Round 1: static input unregistered -> restricted to home
        tv = next(x for x in snap.tasks if x.id == c.id)
        self.assertEqual(tv.pools, frozenset({'pool:a'}))
        self.hub.relay.pump()
        self.assertIn('work-static:rl:frozen/score', self.hub.artifacts)
        snap = self.hub.build_snapshot(self.now)
        tv = next(x for x in snap.tasks if x.id == c.id)
        self.assertEqual(tv.pools, frozenset({'pool:a', 'pool:b'}), 'after registration: all relay-reachable pools eligible')
        self.assertEqual(set(tv.artifacts_in), {'env:env-x', 'work:rl-train-m3-f0', 'work-static:rl:frozen/score'})
        self.assertTrue(snap.artifacts['work-static:rl:frozen/score'][3], 'stageable')
        self.assertTrue(snap.artifacts['env:env-x'][3], 'env spec present: auto-buildable')

    def test_run_withheld_until_staged(self):
        p = self.submit('rl-train-m3-f0', self.TRAIN)
        write(os.path.join(self.dirs['pool:a']['work'], 'ng/ck/m3-f0/train-v1/last_model.pth'), 'w')
        write(os.path.join(self.dirs['pool:a']['work'], 'ng/ck/m3-f0/train-v1/complete.json'), '{}')
        self.finish_on(p, 'a')
        c = self.submit('rl-child', '#!/bin/bash\n# line=rl\ncat "$XP_WORK/ng/ck/m3-f0/train-v1/last_model.pth"\n', after=[p.id], env='')
        c.hdr['portable'] = '1'
        self.hub.relay.inline = False                         # Hold staging job in queue
        self.hub.relay._exec = lambda job: None
        self.hub.apply(Decision('stage', task=c.id, slot='b/0', artifact='work:' + p.id, src='pool:a', dst='pool:b'), self.now)
        self.hub.apply(Decision('run', c.id, 'b/0', deps=('work:' + p.id,)), self.now)
        self.assertFalse(any(a.task == c.id for a in self.hub.attempts.values()), 'do not dispatch before replica arrives')
        self.assertIn(('work:' + p.id, 'pool:b'), self.hub.staging)
        self.hub.replicas['work:' + p.id]['pool:b'] = '$XP_WORK'
        self.hub.apply(Decision('run', c.id, 'b/0', deps=('work:' + p.id,)), self.now)
        self.assertTrue(any(a.task == c.id for a in self.hub.attempts.values()))
        cmd = [x for x in self.hub.cmds['b'] if x['cmd'] == 'run'][-1]
        self.assertEqual(cmd['wait_stage'], [], 'relay mode does not make target host wait_stage')

    def test_solver_plans_stage_for_portable_child(self):
        p = self.submit('rl-train-m3-f0', self.TRAIN)
        for k in ('last_model.pth', 'complete.json'):
            write(os.path.join(self.dirs['pool:a']['work'], 'ng/ck/m3-f0/train-v1', k), 'w')
        self.finish_on(p, 'a')
        c = self.submit('rl-child', '#!/bin/bash\n# line=rl\n# gpu_gib=4\ncat "$XP_WORK/ng/ck/m3-f0/train-v1/last_model.pth"\n', after=[p.id])
        c.hdr['portable'] = '1'
        self.hub.slots['a/0'].state = 'down'                  # No GPU on home pool
        snap = self.hub.build_snapshot(self.now)
        ds = solver.solve(snap, self.now)
        kinds = [(d.kind, d.slot, d.artifact) for d in ds if d.task == c.id]
        self.assertEqual(kinds, [('stage', 'b/0', 'work:' + p.id), ('run', 'b/0', '')])


class TaskHome(Base):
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


class EnvPy(Base):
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
        from x_sched.kernel import agent as A
        ag = A.Agent.__new__(A.Agent)
        data = self.dirs['pool:b']['data']
        ag.cfg, ag.root = dict(env=dict(XP_DATA=data)), self.td
        self.assertEqual(ag.env_python(dict(env='e1')), '', 'no fallback when env is absent')
        write(os.path.join(data, 'e1', 'bin', 'python'), '#!/bin/sh\n')
        os.chmod(os.path.join(data, 'e1', 'bin', 'python'), 0o755)
        self.assertEqual(ag.env_python(dict(env='e1')), os.path.join(data, 'e1', 'bin', 'python'))
        self.assertEqual(ag.env_python(dict(env='zz', env_path='$XP_DATA/e1')), os.path.join(data, 'e1', 'bin', 'python'))


class RegisterAndBackfill(Base):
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


class Unpin(Base):
    PR = '# pin_reason=data_local_only: checkpoints local to a\n'

    def legacy(self, name, script, **kw):
        """Legacy task queued before admission change: inserted directly into hub."""
        from x_sched.kernel.schema import header, task_from_header
        h = header(script)
        h.update(kw)
        t = task_from_header(name, script, h, self.now, self.hub.pool_of)
        self.hub.tasks[name] = t
        return t

    def test_rollout_prefix_then_all(self):
        p = self.legacy('rl-train-m3-f0', self.TRAIN)
        p.state = 'done'
        self.hub.done_host[p.id] = 'a'
        self.hub.artifacts['mcd'] = Artifact('mcd')
        self.hub.replicas['mcd'] = {'pool:a': '$XP_DATA/mcd', 'pool:b': '$XP_DATA/mcd'}
        self.hub.op_portable(dict(env_register=dict(tag='env-x', pool='pool:a', path='/opt/env-x')), self.now)
        write(os.path.join(self.dirs['pool:a']['work'], 'frozen/score/r'), 'r')
        ev = self.legacy('rl-eval-m3-f0-mcd', self.EVAL.replace('# line=rl\n', '# line=rl\n# machines=a\n# pin=hard\n' + self.PR) + '# needs=mcd\n',
                         after=['rl-train-m3-f0'])
        ev.hdr['dep_local'] = '1'
        other = self.legacy('rl-other', '#!/bin/bash\n# line=rl\n# machines=a\n' + self.PR + 'true\n')
        hw = self.legacy('rl-timing', '#!/bin/bash\n# line=rl\n# machines=a\n# pin_reason=hw_timing_fairness: same card\ntrue\n')
        r = self.hub.op_portable(dict(rollout=['rl-eval-']), self.now)
        self.assertEqual(r['unpinned_now'], 0, 'static inputs register first')
        self.hub.relay.pump()
        self.hub.portable_migrate(self.now, force=True)
        self.assertIsNone(ev.pools)
        self.assertEqual(ev.prefer, ['pool:a'])
        self.assertEqual(ev.hdr['pin_auto_dropped']['pools'], ['pool:a'])
        self.assertEqual((ev.hdr['dep_local'], ev.hdr['dep_prefer'], ev.hdr['env']), ('0', '1', 'env-x'))
        self.assertEqual(other.pools, ['pool:a'], 'outside rollout prefix')
        self.hub.op_portable(dict(rollout='all'), self.now)
        self.assertIsNone(other.pools)
        self.assertEqual(hw.pools, ['pool:a'], 'hw_timing_fairness never auto-unpins')
        snap = self.hub.build_snapshot(self.now)
        tv = next(x for x in snap.tasks if x.id == ev.id)
        self.assertIn('pool:a', tv.prefer)
        self.assertEqual(self.hub.portable_revert('rl-eval-'), [ev.id])
        self.assertEqual(ev.pools, ['pool:a'])

    def test_blocked_cases(self):
        self.hub.port['rollout'] = 'all'
        sealed = self.legacy('rl-s', '#!/bin/bash\n# line=rl\n# machines=a\n' + self.PR + 'true\n', privacy='restricted')
        absp = self.legacy('rl-abs', '#!/bin/bash\n# line=rl\n# machines=a\n' + self.PR + 'cat /srv/storage/x\n')
        noenv = self.legacy('rl-eval-noenv', '#!/bin/bash\n# line=rl\n# machines=a\n' + self.PR + 'true\n')
        unreg = self.legacy('rl-unreg', '#!/bin/bash\n# line=rl\n# machines=a\n# needs=ghost\n' + self.PR + 'true\n')
        run = self.legacy('rl-run', '#!/bin/bash\n# line=rl\n# machines=a\n' + self.PR + 'true\n')
        self.hub.attempts['rl-run~1'] = Attempt('rl-run~1', 'rl-run', 'a', 'a/0', '0', run.req, 'running', self.now, self.now)
        self.hub.portable_migrate(self.now, force=True)
        for t in (sealed, absp, noenv, unreg, run):
            self.assertEqual(t.pools, ['pool:a'], t.id)
        self.assertIn('privacy', self.hub.port_block['rl-s'])
        self.assertIn('host absolute path', self.hub.port_block['rl-abs'])
        self.assertIn('env env-x not built yet', self.hub.port_block['rl-eval-noenv'])
        self.assertIn('ghost', self.hub.port_block['rl-unreg'])
        self.assertNotIn('rl-run', self.hub.port_block, 'running task untouched')


class Update(unittest.TestCase):
    def test_update_on_terminal_task_is_benign(self):
        td = tempfile.TemporaryDirectory(); key = os.path.join(td.name, 'k')
        write(key, secrets.token_hex(8))
        cfg = dict(keys=dict(admin=key), db=os.path.join(td.name, 'db'), stale_s=60, pools_of_host={'a': 'pool:a'})
        hub = H.Hub(cfg, td.name)
        from x_sched.kernel.schema import Task, Req
        hub.tasks['x'] = Task('x', req=Req(vram=0), state='failed')
        hub.tasks['x'].hdr['pin_reason'] = ''
        r = hub.op_update('x', dict(pools_add=['pool:a']))
        self.assertEqual((r['state'], r['updated']), ('failed', False))
        hub.db.con.close(); td.cleanup()


class Gate(Base):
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
                checks.pin_check([dict(name='x', script='#!/bin/bash\n# machines=gpu-node-a\n# pin_reason=data_local_only: c\ntrue\n', header={})])
            self.assertIn('PIN_REASON_RETIRED', str(cm.exception.code))
            checks.pin_check([dict(name='y', script='#!/bin/bash\n# machines=gpu-node-a\n# pin_reason=hw_timing_fairness: t\ntrue\n', header={})])
            checks.pin_check([dict(name='z', script='#!/bin/bash\n# env=vol-venv-vision\n# outputs=a\ntrue\n', header={})])
        finally:
            if old_prof is None:
                os.environ.pop('XK_POLICY_PROFILE', None)
            else:
                os.environ['XK_POLICY_PROFILE'] = old_prof


@by_date
class VerifyOutputsGuards(Base):
    def test_stale_leftovers_rejected_alerted_and_retryable(self):
        script = '#!/bin/bash\n# line=rl\n# outputs=ng/runs/rl-eval-s0\necho "$XP_JOB"\n'
        t = self.submit('rl-eval-s0-r1', script)
        Bw = self.dirs['pool:b']['work']
        stale_file = os.path.join(Bw, 'ng/runs/rl-eval-s0/engine.json')
        write(stale_file, '{"old":true}')
        old_ts = self.now - 600
        os.utime(stale_file, (old_ts, old_ts))

        alerts = []
        self.hub.alert_line = lambda line, msg, where='', dedup='': alerts.append((line, msg, where, dedup))
        self.finish_on(t, 'b')

        self.assertEqual(t.hdr['sync']['state'], 'outputs_missing', t.hdr['sync'])
        self.assertEqual(t.hdr['sync']['reason'], 'outputs_stale_only', t.hdr['sync'])
        self.assertEqual(t.hdr['sync']['stale'], ['ng/runs/rl-eval-s0'])
        self.assertNotIn('work:rl-eval-s0-r1', self.hub.artifacts)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0][0], 'rl')
        self.assertIn('rl-eval-s0-r1', alerts[0][1])

        res = self.hub.op_retry('rl-eval-s0-r1', self.now + 10)
        self.assertEqual(res['state'], 'pending')
        self.assertNotIn('sync', t.hdr)

    def test_resumed_attempt_outputs_from_earlier_attempt_not_stale(self):
        script = '#!/bin/bash\n# line=rl\n# outputs=ng/runs/rl-long-s0/part1.jsonl\ntrue\n'
        t = self.submit('rl-long-s0', script)
        Bw = self.dirs['pool:b']['work']
        f = os.path.join(Bw, 'ng/runs/rl-long-s0/part1.jsonl')
        write(f, '{"i":1}\n')
        t1 = self.now - 3600
        os.utime(f, (t1 + 60, t1 + 60))
        a1 = Attempt('rl-long-s0~0', t.id, 'b', 'b/0', '0', t.req, 'lost', t1, t1)
        self.hub.attempts[a1.id] = a1
        self.finish_on(t, 'b')
        self.assertEqual(t.hdr['sync']['state'], 'synced', t.hdr['sync'])

    def test_explicit_exemption_preserves_legacy_mixed_directory(self):
        script = '#!/bin/bash\n# line=rl\n# outputs=ng/runs/rl-resume-s0\ntrue\n'
        t = self.submit('rl-resume-s0', script, outputs_verify_exempt='third-party fixed checkpoint')
        Bw = self.dirs['pool:b']['work']
        old_ckpt = os.path.join(Bw, 'ng/runs/rl-resume-s0/ckpt.pt')
        fresh_pred = os.path.join(Bw, 'ng/runs/rl-resume-s0/predictions.jsonl')
        write(old_ckpt, 'old-ckpt')
        old_ts = self.now - 600
        os.utime(old_ckpt, (old_ts, old_ts))
        write(fresh_pred, '{"ok":1}\n')
        self.finish_on(t, 'b')
        self.assertEqual(t.hdr['sync']['state'], 'synced', t.hdr['sync'])
        self.assertIn('work:rl-resume-s0', self.hub.artifacts)
        # Normal done+synced task remains non-retryable
        with self.assertRaises(ValueError):
            self.hub.op_retry('rl-resume-s0', self.now + 10)

    def test_array_verifies_outputs_from_workers_with_successful_items(self):
        parent = self.submit('array-parent', '# line=rl\n# outputs=results\n# expect_files=2\ntrue', items=2)
        child = self.submit('array-child', '# line=rl\n# after=array-parent\ntrue')
        # The worker on b successfully reported both items before losing its terminal heartbeat.
        for host, state in (('a', 'done'), ('b', 'lost')):
            a = Attempt(f'array-parent-{host}', parent.id, host, f'{host}/cpu', None,
                        parent.req, state, self.now, self.now)
            self.hub.attempts[a.id] = a
        for row in self.hub.items[parent.id]:
            row.update(state='done', worker='array-parent-b', rc=0)
        b_work = self.dirs['pool:b']['work']
        write(os.path.join(b_work, 'results/one'), '1')
        self.hub.check_array(parent, self.now + 1)
        self.hub.relay.pump()
        self.assertEqual(parent.state, 'outputs_missing')
        self.assertEqual(parent.hdr['sync']['pool'], 'pool:b')
        self.assertNotIn(child.id, {t.id for t in self.hub.build_snapshot(self.now + 2).tasks})

        write(os.path.join(b_work, 'results/two'), '2')
        self.hub.op_portable({'sync': parent.id}, self.now + 2)
        for _ in range(3):
            self.hub.relay.pump()
        self.assertEqual(parent.state, 'done')
        self.assertEqual(parent.hdr['sync']['pool'], 'pool:a')
        self.assertTrue(os.path.exists(os.path.join(self.dirs['pool:a']['work'], 'results/two')))
        self.assertIn(child.id, {t.id for t in self.hub.build_snapshot(self.now + 3).tasks})

    def test_gate_checks_count_and_keeps_child_held_after_archival(self):
        parent = self.submit('count-parent', '# line=rl\n# outputs=results\n# expect_files=2\ntrue')
        child = self.submit('count-child', '# line=rl\n# after=count-parent\ntrue')
        write(os.path.join(self.dirs['pool:a']['work'], 'results/one'), '1')
        self.finish_on(parent, 'a')
        self.assertEqual(parent.state, 'outputs_missing')
        self.assertIn('there should be at least 2', parent.hdr['sync']['detail'])
        self.assertNotIn(parent.id, self.hub.db.archive(self.now + 100000))
        self.assertNotIn(child.id, {t.id for t in self.hub.build_snapshot(self.now + 3).tasks})
        self.assertEqual(child.hdr.get('sync_wait'), [parent.id])
        write(os.path.join(self.dirs['pool:a']['work'], 'results/two'), '2')
        self.hub.op_portable({'sync': parent.id}, self.now + 4)
        self.hub.relay.pump()
        self.assertEqual(parent.state, 'done')
        self.assertIn(child.id, {t.id for t in self.hub.build_snapshot(self.now + 5).tasks})

    def test_cross_pool_unchanged_content_with_stale_home_mtime_is_held(self):
        self.hub.cfg['strict_outputs'] = True
        parent = self.submit('stale-home', '# line=rl\n# outputs=results/one\n# expect_files=1\ntrue')
        child = self.submit('stale-child', '# line=rl\n# after=stale-home\ntrue')
        for pool in ('pool:a', 'pool:b'):
            write(os.path.join(self.dirs[pool]['work'], 'results/one'), 'identical')
        old = self.now - 600
        home_file = os.path.join(self.dirs['pool:a']['work'], 'results/one')
        os.utime(home_file, (old, old))
        self.finish_on(parent, 'b')
        self.assertEqual(parent.hdr['sync']['pool'], 'pool:a')
        self.assertEqual(parent.state, 'outputs_missing')
        self.assertNotIn(child.id, {t.id for t in self.hub.build_snapshot(self.now + 3).tasks})

    def test_submit_lint_and_xp_job_base(self):
        s_bad = '#!/bin/bash\n# line=rl\n# outputs=ng/runs/rl-eval-s0\nmkdir -p "$XP_WORK/ng/runs/$XP_JOB"\n'
        r1 = self.hub.op_submit([dict(name='rl-eval-s0-r1', script=s_bad, header={})], self.now)
        self.assertIn('LINT_OUTPUTS_JOB_MISMATCH', (r1.get('warnings') or {}).get('rl-eval-s0-r1', ''))

        s_ok = '#!/bin/bash\n# line=rl\n# outputs=ng/runs/rl-eval-s0\nmkdir -p "$XP_WORK/ng/runs/$XP_JOB_BASE"\n'
        r2 = self.hub.op_submit([dict(name='rl-eval-s0-r2', script=s_ok, header={})], self.now)
        self.assertNotIn('LINT_OUTPUTS_JOB_MISMATCH', (r2.get('warnings') or {}).get('rl-eval-s0-r2', ''))

        from x_sched.kernel import agent as A
        ag = A.Agent.__new__(A.Agent)
        ag.host, ag.work, ag.gpus = 'b', self.dirs['pool:b']['work'], {'0': {'total_gib': 24.0, 'tier': '24g'}}
        ag.cfg = dict(job_machine='b', gpu_total_gib=24.0, exec_wrapper='echo')
        ag.cpu_grant = lambda c: 2
        ag.vram_grant = lambda c: 4.0
        ag.path = lambda *p: os.path.join(self.td, *p)
        env1 = ag.job_environment(dict(name='rl-eval-s0-r1', task='rl-eval-s0-r1', gpu='0', gpu_gib=4.0, cpu=2, line='rl'))
        self.assertEqual(env1['XP_JOB_BASE'], 'rl-eval-s0')

    def test_agent_survives_edquot_on_outbox_and_state_writes(self):
        import errno
        from x_sched.kernel import agent as A
        ag = A.Agent.__new__(A.Agent)
        ag.host, ag.root, ag.work = 'n0', self.td, self.td
        for d in ('running', 'memory'):
            os.makedirs(os.path.join(self.td, d), exist_ok=True)
        ag.cfg = dict(pool='pool:n0', cpu=8, ram_gib=32, auto_update=False)
        ag.lock, ag.wake = threading.RLock(), threading.Event()
        ag.jobs, ag.waiting, ag.outbox, ag.acks, ag.handled = {}, {}, [], set(), set()
        ag.caps, ag.gpus, ag.seq, ag.sha, ag._seen = [], {}, 0, 'abc123', {}
        ag.connected = True
        ag.paused = lambda: False
        ag.cards = lambda: []
        ag.cpu_cap = lambda cards=None: 8.0
        ag.client = mock.Mock()
        ag.client.call.return_value = dict(cmds=[])

        with mock.patch.object(A, '_write_json', side_effect=OSError(errno.EDQUOT, 'Disk quota exceeded')):
            ag.emit('exit', attempt='j~1', rc=0, reason='')
            ag.save_job(dict(attempt='j~1', name='j'))
            hb = ag.heartbeat()
            self.assertEqual((hb.get('disk_write_err') or {}).get('errno'), errno.EDQUOT)
            self.assertIn('since', hb.get('disk_write_err') or {})
            self.assertTrue(ag.sync(0))
            self.assertEqual(ag.outbox, [])
        self.assertTrue(ag.sync(0))
        self.assertIsNone(ag.heartbeat().get('disk_write_err'))

        # hub 5-min sustained disk_write_err alert
        alerts = []
        self.hub.alert_line = lambda line, msg, where='', dedup='': alerts.append((line, msg, where, dedup))
        self.hub.op_poll(dict(host='a', hb=dict(pool='pool:a', cpu=8, ram_gib=32,
                                                disk_write_err=dict(since=self.now - 100, ts=self.now, label='outbox', errno=122, err='EDQUOT'))), self.now)
        self.assertEqual(alerts, [])
        self.hub.op_poll(dict(host='a', hb=dict(pool='pool:a', cpu=8, ram_gib=32,
                                                disk_write_err=dict(since=self.now - 100, ts=self.now + 240, label='outbox', errno=122, err='EDQUOT'))), self.now + 240)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0][0], 'scheduler')


if __name__ == '__main__':
    unittest.main()
