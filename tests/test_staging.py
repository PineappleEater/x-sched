"""Datasets and files that a job needs on its node."""
import argparse
import json
import os
import time
import unittest
from pathlib import Path
from unittest import mock

from support.agents import new_agent
from support.home import new_folder
from support.hubs import HubCase, new_hub, run_att
from support.relay import RelayCase, write

from x_sched.client import staging
from x_sched.kernel import agent as A, hub_http, schema, solver
from x_sched.kernel.schema import Artifact, Req, Task
from x_sched.perf_kit import pack_dir_tar_zst, stage_bundle_to_local_tmp


class InputTests(RelayCase):
    def _round(self, dt=1):
        for h in self.hub.hosts.values():
            h['last'] = self.now + dt
        self.hub.round(self.now + dt)

    def test_checkpoint_files_nonexistent_does_not_block_dispatch(self):
        """Resumable job declaring # checkpoint_files=runs/train/resume.pth dispatches immediately even if
        resume.pth does not exist yet and even if a stale work-static replica exists on another pool."""
        rel = 'runs/train/resume.pth'
        stale_aid = f'work-static:rl:{rel}'
        self.hub.artifacts[stale_aid] = Artifact(stale_aid, bytes=1024, kind='work-static', rels=[rel])
        self.hub.replicas[stale_aid] = {'pool:a': '$XP_WORK'}  # file deleted on pool:a

        t = self.submit(
            'train-fresh-ckpt',
            line='rl',
            gpu_gib=6.0,
            cpu=4,
            resumable='1',
            pools=['pool:b'],
            pin_reason='debug_single_host: test',
            checkpoint_files=[rel],
        )
        self.assertEqual(self.hub.unbundled_needs_files(t), [])
        self._round(1)
        self.assertNotIn(t.id, self.hub.port_wait)
        atts = [a for a in self.hub.attempts.values() if a.task == t.id]
        self.assertEqual(len(atts), 1)
        self.assertEqual(atts[0].host, 'b')

    def test_missing_needs_files_exposed_in_why_with_host_reason(self):
        """Non-portable job with nonexistent needs_files surfaces exact missing path in /v1/why and hosts[].reason."""
        rel = 'data/missing_ckpt.pth'
        t = self.submit(
            'nf-missing-nonport',
            line='rl',
            gpu_gib=6.0,
            cpu=4,
            pools=['pool:b'],
            pin_reason='debug_single_host: test',
            needs_files=[rel],
        )
        self._round(1)
        self.assertIn(t.id, self.hub.port_wait)
        # Pump relay -> measure fails (file does not exist on pool:b)
        self.hub.relay.pump()
        self._round(2)

        w = hub_http.why(self.hub, t.id)
        self.assertFalse(w['ready'])
        self.assertIn(rel, w.get('portable_wait', ''))
        self.assertRegex(w.get('blocked_reason', ''), rf'^needs_files missing on pool:b: /\S+/{rel}\. x-sched looks for this every minute$')
        self.assertLess(max(self.hub.port_cool.values()) - time.time(), 61)
        self.assertIn(rel, w.get('blocked_reason', ''))
        self.assertTrue(w.get('measure_failed'))
        m_entry = next(iter(w['measure_failed'].values()))
        self.assertEqual(m_entry['pool'], 'pool:b')
        self.assertEqual(m_entry['missing'], [rel])
        by_host = {r['host']: r for r in w.get('hosts', [])}
        self.assertIn('b', by_host)
        self.assertIn(rel, by_host['b'].get('reason', ''))
        self.assertNotIn('fits now', str(by_host['b']))

    def test_stale_replica_stage_det_fail_blocks_solver_and_explains_in_why(self):
        """When a stale needs_files replica exists on pool:a (deleted on disk) and job targets pool:b:
        - Round 1 (stage in flight): dispatch_hold prevents /v1/why from lying 'fits now'.
        - After relay fails with src_missing: stage_det_fail blocks solver & /v1/why explains src_missing."""
        rel = 'data/stale_ckpt.pth'
        aid = f'work-static:rl:{rel}'
        self.hub.artifacts[aid] = Artifact(aid, bytes=1024, kind='work-static', rels=[rel])
        self.hub.replicas[aid] = {'pool:a': '$XP_WORK'}  # file does NOT exist on pool:a!

        t = self.submit(
            'nf-stale-replica',
            line='rl',
            gpu_gib=6.0,
            cpu=4,
            pools=['pool:b'],
            pin_reason='debug_single_host: test',
            needs_files=[rel],
        )
        # Round 1: solver schedules stage + run; apply() holds run because deps not ready on pool:b
        self._round(1)
        self.assertEqual(t.state, 'pending')
        self.assertIn(t.id, self.hub.dispatch_hold)
        w1 = hub_http.why(self.hub, t.id)
        self.assertFalse(w1['ready'])
        self.assertIn('dispatch_blocked', w1)
        hb1 = {r['host']: r for r in w1['hosts']}['b']
        self.assertIn('deps not ready on pool:b', hb1.get('reason', ''))
        self.assertNotIn('slots', hb1)
        self.assertNotIn('fits now', str(hb1))

        # Pump relay -> relay_copy hits deterministic src_missing on pool:a
        self.hub.relay.pump()
        self.hub.relay.pump()
        self.assertIn((aid, 'pool:b'), self.hub.port_det_fail)

        # Round 2: solver sees stage_det_fail -> emits NO decisions, /v1/why explains src_missing cleanly
        self._round(2)
        self.assertEqual(solver.solve(self.hub.snap, self.now + 2), [])
        w2 = hub_http.why(self.hub, t.id)
        self.assertFalse(w2['ready'])
        self.assertIn('stage_det_fail', w2)
        self.assertIn('src_missing', w2.get('blocked_reason', ''))
        hb2 = {r['host']: r for r in w2['hosts']}['b']
        self.assertIn('src_missing', hb2.get('reason', ''))
        self.assertIn(rel, hb2.get('reason', ''))
        self.assertNotIn('slots', hb2)
        self.assertNotIn('fits now', str(hb2))

    def test_portable_task_missing_needs_files_exposed_in_why(self):
        """Portable job with missing needs_files also reports exact missing path in /v1/why."""
        self.hub.port['rollout'] = ['rl']
        rel = 'data/missing_port.pth'
        t = self.submit(
            'nf-missing-port',
            line='rl',
            gpu_gib=6.0,
            cpu=4,
            needs_files=[rel],
        )
        self._round(1)
        self.hub.relay.pump()
        self._round(2)
        w = hub_http.why(self.hub, t.id)
        self.assertFalse(w['ready'])
        self.assertIn('needs_files missing on pool:a', w.get('blocked_reason', ''))
        self.assertIn(rel, w.get('blocked_reason', ''))
        self.assertTrue(w.get('measure_failed'))

    def test_admit_rejects_malformed_checkpoint_and_needs_files_paths(self):
        """admit() rejects absolute, tilde, traversal, and backslash paths in checkpoint_files & needs_files,
        while accepting clean relative paths."""
        for field in ('checkpoint_files', 'needs_files'):
            for bad in ('/abs/resume.pth', '~/resume.pth', '../escape.pth', 'a/../../b.pth', 'a\\b.pth'):
                task = Task('t-bad', script='echo hi\n', req=Req(4, 0, 1, 0), hdr={field: [bad]})
                why = solver.admit(task, known_tasks={})
                self.assertTrue(why, f'{field}={bad!r} should be rejected')
                self.assertTrue(any(field in w and repr(bad) in w for w in why), why)
                sub = self.hub.op_submit([dict(name='sub-bad', script='#!/usr/bin/env bash\necho hi\n', header={field: [bad]})], self.now)
                self.assertEqual(sub['accepted'], [])
                self.assertIn('sub-bad', sub['rejected'])

        ok_task = Task(
            't-ok',
            script='echo hi\n',
            req=Req(4, 0, 1, 0),
            hdr={'checkpoint_files': ['runs/exp1/resume.pth'], 'needs_files': ['data/init.pth']},
        )
        self.assertEqual(solver.admit(ok_task, known_tasks={}), [])


class WhyTests(RelayCase):
    gib, relay = 48.0, dict(verify_timeout_s=60.0)

    def test_why_says_where_the_inputs_are(self):
        self.hub.artifacts['model-14b-awq'] = Artifact('model-14b-awq', kind='dataset', bytes=1024)
        self.hub.replicas['model-14b-awq'] = {'pool:a': '/storage/models/14b', 'pool:b': '/data/models/14b'}
        t = self.submit('job-art-why', line='rl', gpu_gib=20.0, needs=['model-14b-awq'])
        self.hub.round(self.now + 1)
        self.assertEqual(hub_http.why(self.hub, t.id)['artifact_pools']['model-14b-awq']['pool:a'], '/storage/models/14b')


class StageTests(RelayCase):
    line = 'sm'

    def test_stage_register_pool_validation_and_job_env_stage_paths(self):
        with self.assertRaisesRegex(ValueError, r"unknown pool 'pool:aa'.*pool:a"):
            self.hub.op_stage(dict(register=dict(id='sots-d3-resp', sha256='ab' * 32, bytes=1024,
                                                 pool='pool:aa', path='/data/sots-d3')), self.now)
        self.assertNotIn('sots-d3-resp', self.hub.artifacts)

        self.hub.op_stage(dict(register=dict(id='sots-d3-resp', sha256='ab' * 32, bytes=1024,
                                             pool='a', path='$XP_DATA/stage/sots-d3-resp')), self.now)
        self.assertEqual(self.hub.replicas['sots-d3-resp']['pool:a'], '$XP_DATA/stage/sots-d3-resp')

        fake_snap = lambda _p: dict(hosts={'node-alpha': {'pool': 'pool:alpha'}}, artifacts={})
        self.assertEqual(
            staging.resolve_pool(argparse.Namespace(pool=None, path='phd-data/sm/raw', remote=None, allow_unknown_pool=False), snap_fn=fake_snap),
            'pool:drive',
        )
        self.assertEqual(
            staging.resolve_pool(argparse.Namespace(pool='auto', path='/data/x', remote='user@node-alpha-direct', allow_unknown_pool=False), snap_fn=fake_snap),
            'pool:alpha',
        )
        # 12-02: client delegates authoritative unknown-pool rejection to hub (which knows shared pools)
        self.assertEqual(
            staging.resolve_pool(argparse.Namespace(pool='pool:alph', path='/data/x', remote=None, allow_unknown_pool=False), snap_fn=fake_snap),
            'pool:alph',
        )
        prod_snap = lambda _p: dict(hosts={'hub-host': {'pool': 'pool:hub'}, 'node-a': {'pool': 'pool:alpha'}})
        for pl in ('pool:hub', 'pool:alpha-shared'):
            self.assertEqual(staging.resolve_pool(argparse.Namespace(pool=pl, path='/x', remote=None, allow_unknown_pool=False),
                                                      snap_fn=prod_snap), pl)
        self.assertEqual(staging.resolve_pool(argparse.Namespace(pool='auto', path='/x', remote='node-a', allow_unknown_pool=False),
                                                  snap_fn=prod_snap), 'pool:alpha')

        t = self.submit('sots-p2r2-d3', '#!/usr/bin/env bash\necho "$XK_STAGE_SOTS_D3_RESP"\n',
                      line='sm', gpu_gib=4.0, needs=['sots-d3-resp'])
        sp = self.hub.task_stage_paths(t, 'a', 'pool:a')
        self.assertEqual(sp, {'sots-d3-resp': '$XP_DATA/stage/sots-d3-resp'})

        xp_data = os.path.join(self.td, 'xp_data_dir')
        os.makedirs(xp_data, exist_ok=True)
        ag = new_agent(os.path.join(self.td, 'agent'), env={'XP_DATA': xp_data})
        env = ag.job_environment(dict(
            name='sots-p2r2-d3', task='sots-p2r2-d3', attempt='sots-p2r2-d3~1',
            gpu='0', gpu_gib=4.0, cpu=2, stage_paths=sp,
            wait_stage=['legacy-ds.v1', 'code:deadbeef'],
        ))
        self.assertEqual(env['XK_STAGE_SOTS_D3_RESP'], os.path.join(xp_data, 'stage/sots-d3-resp'))
        self.assertEqual(env['XK_STAGE_LEGACY_DS_V1'], os.path.join(xp_data, 'legacy-ds.v1'))
        self.assertNotIn('XK_STAGE_CODE_DEADBEEF', env)
        parsed = json.loads(env['XK_STAGE_PATHS'])
        self.assertEqual(parsed, {
            'legacy-ds.v1': os.path.join(xp_data, 'legacy-ds.v1'),
            'sots-d3-resp': os.path.join(xp_data, 'stage/sots-d3-resp'),
        })

    def test_stage_bundle_refreshes_mtime_and_recovers_from_tmpwatch_eviction(self):
        td = new_folder(self)
        src_tb = os.path.join(td, 'nas', 'toolbox')
        os.makedirs(os.path.join(src_tb, 'mne'), exist_ok=True)
        stub = os.path.join(src_tb, 'mne', '__init__.pyi')
        write(stub, 'def read_raw() -> None: ...\n')
        old_ts = time.time() - 30 * 86400
        os.utime(stub, (old_ts, old_ts))

        arc = pack_dir_tar_zst(src_tb)
        cache_dir = os.path.join(td, 'local_tmp')
        t_before = time.time()
        staged = stage_bundle_to_local_tmp(arc, cache_root=cache_dir)
        staged_stub = os.path.join(staged, 'mne', '__init__.pyi')
        self.assertTrue(os.path.isfile(staged_stub))
        self.assertGreaterEqual(os.path.getmtime(staged_stub), t_before - 5.0)

        os.remove(staged_stub)
        staged2 = stage_bundle_to_local_tmp(arc, cache_root=cache_dir)
        self.assertEqual(staged2, staged)
        self.assertTrue(os.path.isfile(staged_stub))

    def test_a_missing_file_is_brought_to_a_free_node_before_the_job_starts(self):
        self.hub.cfg['solver'] = dict(allow_stage=True)
        rel = 'data/ood/seed.npz'
        write(os.path.join(self.dirs['pool:a']['work'], rel), 'seed-bytes-v1')
        hog = self.submit('hog-a', line='sm', gpu_gib=24.0, exclusive_gpu='1')
        run_att(self.hub, hog, 'a/0', self.now)
        job = self.submit('reads', f'#!/usr/bin/env bash\ncat {rel}\n', line='sm', gpu_gib=4.0, needs_files=[rel])
        runs = lambda: [a.host for a in self.hub.attempts.values() if a.task == 'reads']
        for seconds, place in ((1, 'pool:a'), (2, 'pool:b')):                 # the Hub finds it on a, which is busy, and then copies it to b
            self.hub.round(self.now + seconds)
            self.assertEqual((job.state, runs()), ('pending', []))
            self.hub.relay.pump()
            self.hub.relay.pump()
            self.assertIn(place, self.hub.replicas[f'work-static:sm:{rel}'])
        self.assertEqual(Path(self.dirs['pool:b']['work'], rel).read_text(), 'seed-bytes-v1')
        self.hub.round(self.now + 3)
        self.assertEqual(runs(), ['b'])

    def test_op_stage_copy_and_unregister_unregistered_artifact_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, r"artifact 'gitbundle-015084ae' is not registered.*xctl stage register"):
            self.hub.op_stage(dict(artifact='gitbundle-015084ae', to_pool='pool:b'), self.now)

        orig_enabled = self.hub.relay.enabled
        self.hub.relay.enabled = False
        try:
            with self.assertRaisesRegex(ValueError, r"artifact 'gitbundle-015084ae' is not registered"):
                self.hub.op_stage(dict(artifact='gitbundle-015084ae', to_pool='pool:b'), self.now)
            with self.assertRaisesRegex(ValueError, r"artifact 'gitbundle-015084ae' is not registered"):
                self.hub.send_stage('gitbundle-015084ae', 'pool:b', 'b', self.now)
        finally:
            self.hub.relay.enabled = orig_enabled

        self.hub.op_stage(dict(register=dict(id='empty-art', sha256='cd' * 32, bytes=512)), self.now)
        with self.assertRaisesRegex(ValueError, r"artifact 'empty-art' has no registered replica"):
            self.hub.op_stage(dict(artifact='empty-art', to_pool='pool:b'), self.now)

        with self.assertRaisesRegex(ValueError, r"artifact 'gitbundle-015084ae' is not registered"):
            self.hub.op_stage(dict(unregister=dict(id='gitbundle-015084ae')), self.now)


class PathTests(HubCase):
    nodes = {'a': [40.0], 'b': [80.0], 'colab': [40.0]}
    config = dict(pin_soften={'enabled': True}, auto_path_needs={'enabled': True, 'blocked_substrings': ['raw_clinical']})

    def test_a_path_of_a_known_dataset_becomes_an_input(self):
        path = '/mnt/pool_a/models/qwen-27b'
        for pool, where in (('pool:a', path), ('pool:b', '/data/staged/qwen-27b')):
            self.hub.op_stage({'register': {'id': 'qwen-27b', 'bytes': 5000, 'privacy_tier': 'normal', 'pool': pool, 'path': where}}, self.now)
        sealed = {'id': 'sealed', 'bytes': 5000, 'privacy_tier': 'restricted', 'whitelist': ['pool:a'], 'pool': 'pool:a', 'path': '/mnt/pool_a/sealed/single_pool'}
        self.hub.op_stage({'register': sealed}, self.now)
        script = f'#!/bin/bash\n# line=line-a\n# gpu_gib=20\npython3 eval.py --model="{path}/weights.pt" --sealed="/mnt/pool_a/sealed/single_pool"\n'
        answer = self.hub.op_submit([{'name': 'alias-job', 'script': script}], self.now)
        job = self.hub.tasks['alias-job']
        self.assertEqual((job.artifacts_in, job.hdr['path_aliases']), (['qwen-27b'], {path: 'qwen-27b'}))
        self.assertNotIn('LINT_NEEDS_STAGE_ENV', (answer.get('warnings') or {}).get('alias-job', ''))

    def test_the_path_of_a_dataset_is_replaced_where_it_is_elsewhere(self):
        agent = new_agent(self.td, gpus={'0': 24})
        here = os.path.join(self.td, 'models')
        os.makedirs(here)
        def launched(path):
            script = f'#!/bin/bash\npython3 eval.py --model="{path}/weights.pt" --other="{path}-instruct" --ignore="/other{path}"\n'
            job = dict(attempt='j~1', task='j', name='j', script=script, gpu='0', gpu_gib=20.0, cpu=4.0, stage_paths={'qwen': '/data/staged/qwen'}, path_aliases={path: 'qwen'})
            with mock.patch.object(A.subprocess, 'Popen', return_value=mock.MagicMock(pid=99999)), mock.patch.object(A.threading, 'Thread'):
                agent.launch(job)
            return script, Path(agent.path('scripts', 'j~1.sh')).read_text()
        _, script = launched('/mnt/pool_a/models/qwen')
        self.assertIn('--model="/data/staged/qwen/weights.pt"', script)
        self.assertIn('--other="/mnt/pool_a/models/qwen-instruct" --ignore="/other/mnt/pool_a/models/qwen"', script, 'these are other paths')
        sent, script = launched(here)
        self.assertEqual(script, sent, 'it is there')


class HintTests(unittest.TestCase):
    def setUp(self):
        self.td = new_folder(self)
        self.now = 1_800_000_000.0

    def test_hub_lint_needs_stage_env_accepts_xk_stage_prefixed_vars(self):
        hub = new_hub(self.td)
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
