"""Phase 1 + Phase 2 full-cluster idle GPU utilization & portability regression tests.

Covers:
1. Dynamic big_card_penalty (solver.py): protect big cards (>=100G) only when an eligible empty
   small/medium card exists or an oversized (>78G) task is pending; otherwise open big cards at 1.0x.
2. eval_holdout pin_soften (pin_policy.py + hub.py + solver.py): softens single-pool pin to all
   private non-Colab pools (privacy_tier='restricted'), while sealed_data remains strictly hard-pinned.
3. line_default_env auto-injection (hub.py): injects locked env for GPU tasks missing # env= when
   replicas exist, respects explicit # env=, # no_default_env=1, and CPU tasks.
4. OOM_QUOTA exact escalation (hub.py): parses OOM_QUOTA(<need>G/<cap>G) and jumps to the right
   card tier in 1 hop while preserving GPU_OOM_MAX=2.
5. Phase 2A event-driven auto_drive_mirror (hub.py): triggers async mirror for normal artifacts on
   non-Colab pools, skips restricted / work:* / env:* / pool:drive / blocked_substrings.
6. Phase 2B auto_path_needs (hub.py) + agent.launch() path_aliases rewrite + ~/.local/bin/bwrap PATH.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
XK = os.path.dirname(HERE) if os.path.isfile(os.path.join(os.path.dirname(HERE), 'hub.py')) else os.path.join(os.path.dirname(HERE), 'x_sched', 'kernel')
sys.path.insert(0, XK)
sys.path.insert(0, HERE)

import agent as A  # noqa: E402
import hub as H  # noqa: E402
import solver  # noqa: E402
from schema import Artifact, HostV, Req, RunV, SlotV, Snapshot, TaskV  # noqa: E402
from test_calib_pin import add_host, mk_hub, run_att, submit  # noqa: E402


def _slot(host, idx, vram, tier='t1'):
    return SlotV(id=f'{host}/{idx}', host=host, index=idx, tier=tier, vram=vram)


def _host(host, pool=None, cpu=32.0, ram=128.0, caps=()):
    return HostV(host, pool or f'pool:{host}', cpu, ram, False, frozenset(caps))


def _snap(slots, hosts, tasks, running=()):
    return Snapshot(slots=slots, hosts={h.name: h for h in hosts}, tasks=tasks, running=list(running))


def _task(tid, vram=20.0, cpu=4.0, kind='train', prio=5, pools=None, privacy='normal', artifacts=()):
    return TaskV(
        id=tid, line='line-a', req=Req(vram, 0.0, cpu, 16.0),
        priority=prio, submit_ts=1.0, pools=frozenset(pools) if pools is not None else None,
        privacy_tier=privacy, artifacts_in=tuple(artifacts), kind=kind, family=tid,
    )


def _run(rid, tid, slot, host, vram=20.0, cpu=4.0, kind='eval'):
    return RunV(rid, tid, slot, host, 'line-a', 5, Req(vram, 0.0, cpu, 16.0), 10.0, 3600.0, kind=kind)


class DynamicBigCardPenaltyTests(unittest.TestCase):
    def test_protects_big_card_when_empty_small_exists(self):
        slots = [_slot('small', 0, 80.0, 'a80'), _slot('big', 0, 141.0, 'h200')]
        hosts = [_host('small', 'pool:s'), _host('big', 'pool:b')]
        s = _snap(slots, hosts, [_task('t1', vram=20.0)])
        decs = [d for d in solver.solve(s, now=100.0) if d.kind == 'run']
        self.assertEqual(len(decs), 1)
        self.assertEqual(decs[0].slot, 'small/0')

    def test_opens_big_card_immediately_when_small_busy_and_no_oversized_pending(self):
        slots = [_slot('small', 0, 80.0, 'a80'), _slot('big', 0, 141.0, 'h200')]
        hosts = [_host('small', 'pool:s'), _host('big', 'pool:b')]
        running = [_run('r0', 't0', 'small/0', 'small', vram=20.0, cpu=4.0, kind='eval')]
        s = _snap(slots, hosts, [_task('t1', vram=20.0, kind='eval')], running)
        decs = [d for d in solver.solve(s, now=100.0) if d.kind == 'run']
        self.assertEqual(len(decs), 1)
        self.assertEqual(decs[0].slot, 'big/0', 'small card busy and no >78G pending -> must spill to idle 141G card')

    def test_protects_big_card_when_oversized_task_pending(self):
        slots = [_slot('small', 0, 80.0, 'a80'), _slot('big', 0, 141.0, 'h200')]
        hosts = [_host('small', 'pool:s'), _host('big', 'pool:b')]
        running = [_run('r0', 't0', 'small/0', 'small', vram=20.0, cpu=4.0, kind='eval')]
        # High-priority small task + pending oversized 100G task targeting big host
        tasks = [
            _task('t_small', vram=20.0, kind='eval', prio=1),
            _task('t_huge', vram=100.0, kind='train', prio=5, pools=['pool:b']),
        ]
        s = _snap(slots, hosts, tasks, running)
        rd = solver._Round(s, 100.0)
        self.assertIn('big', rd.oversized_hosts())
        # With oversized task pending on big host, big_card_penalty protects big/0 so small eval prefers small/0
        pick_small = rd.best_slot(tasks[0], None)
        self.assertIsNotNone(pick_small)
        self.assertEqual(pick_small[1], 'small/0')

    def test_opens_big_card_when_empty_small_host_has_no_cpu(self):
        slots = [
            _slot('small', 0, 80.0, 'a80'),
            _slot('small', 1, 80.0, 'a80'),
            _slot('big', 0, 141.0, 'h200'),
        ]
        # small host has only 4 CPUs total, already consumed by running job on small/0 -> small/1 is unusable
        hosts = [_host('small', 'pool:s', cpu=4.0), _host('big', 'pool:b', cpu=32.0)]
        running = [_run('r0', 't0', 'small/0', 'small', vram=20.0, cpu=4.0, kind='eval')]
        s = _snap(slots, hosts, [_task('t1', vram=20.0, cpu=4.0, kind='eval')], running)
        decs = [d for d in solver.solve(s, now=100.0) if d.kind == 'run']
        self.assertEqual(len(decs), 1)
        self.assertEqual(decs[0].slot, 'big/0')


class FullPoolPortabilityHubTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.now = time.time()
        self.hub = mk_hub(self._td.name)
        self.hub.cfg['pin_soften'] = {'enabled': True}
        self.hub.cfg['line_default_env'] = {'line-a': 'stack-a', 'line-missing': 'unbuilt-env'}
        self.hub.cfg['auto_drive_mirror'] = {'enabled': True, 'blocked_substrings': ['raw_clinical']}
        self.hub.cfg['auto_path_needs'] = {'enabled': True, 'blocked_substrings': ['raw_clinical']}
        add_host(self.hub, 'a', 'pool:a', self.now, cards={'0': 40.0})
        add_host(self.hub, 'b', 'pool:b', self.now, cards={'0': 80.0})
        add_host(self.hub, 'colab', 'pool:drive', self.now, cards={'0': 40.0})

    def tearDown(self):
        self._td.cleanup()

    def test_eval_holdout_softens_to_private_non_colab_pools_while_sealed_stays_pinned(self):
        self.hub.op_stage({
            'register': {'id': 'ds-holdout', 'bytes': 1024, 'privacy_tier': 'normal', 'pool': 'pool:a', 'path': '/mnt/pool_a/holdout'}
        }, self.now)
        res_h = self.hub.op_submit([{
            'name': 'eval-h1',
            'script': '#!/bin/bash\n# line=line-a\n# gpu_gib=16\n# pools=pool:a\n# pin_reason=eval_holdout: holdout split\n# needs=ds-holdout\necho "$XK_STAGE_DS_HOLDOUT"\n',
        }], self.now)
        self.assertEqual(res_h['accepted'], ['eval-h1'])
        th = self.hub.tasks['eval-h1']
        self.assertIsNone(th.pools, 'eval_holdout must soften hard single-pool pin')
        self.assertIn('pool:a', th.prefer)
        self.assertEqual(th.privacy_tier, 'restricted', 'eval_holdout must forbid pool:drive/Colab')
        self.assertIn('pin_softened', th.hdr)

        # Verify solver effective_pools includes private pool:b and excludes pool:drive
        snap = self.hub.build_snapshot(self.now)
        tv = next(x for x in snap.tasks if x.id == 'eval-h1')
        ep = solver.effective_pools(snap, tv)
        self.assertIsNotNone(ep)
        self.assertIn('pool:a', ep)
        self.assertIn('pool:b', ep)
        self.assertNotIn('pool:drive', ep)

        # sealed_data MUST remain strictly hard-pinned
        res_s = self.hub.op_submit([{
            'name': 'eval-sealed',
            'script': '#!/bin/bash\n# line=line-a\n# gpu_gib=16\n# pools=pool:a\n# pin_reason=sealed_data: frozen test\n# needs=ds-holdout\necho "$XK_STAGE_DS_HOLDOUT"\n',
        }], self.now)
        self.assertEqual(res_s['accepted'], ['eval-sealed'])
        ts = self.hub.tasks['eval-sealed']
        self.assertEqual(ts.pools, ['pool:a'])
        self.assertNotIn('pin_softened', ts.hdr)

    def test_line_default_env_injection_rules(self):
        # Register env:stack-a replica
        self.hub.op_stage({
            'register': {'id': 'env:stack-a', 'kind': 'env', 'bytes': 2048, 'pool': 'pool:a', 'path': '/opt/envs/stack-a'}
        }, self.now)
        self.hub.op_stage({
            'register': {'id': 'env:custom', 'kind': 'env', 'bytes': 2048, 'pool': 'pool:a', 'path': '/opt/envs/custom'}
        }, self.now)

        # 1. GPU task without # env= gets stack-a
        t1 = submit(self.hub, 'env-auto-1', self.now, line='line-a', gpu_gib=10.0)
        self.assertEqual(t1.hdr.get('env'), 'stack-a')
        self.assertEqual(t1.hdr.get('env_auto'), 'stack-a')
        extra, _, note = self.hub.resolve_inputs(t1, self.now)
        self.assertFalse(note)
        self.assertIn('env:stack-a', extra)

        # 2. Explicit # env=custom is preserved
        t2 = submit(self.hub, 'env-explicit', self.now, line='line-a', gpu_gib=10.0, env='custom')
        self.assertEqual(t2.hdr.get('env'), 'custom')
        self.assertNotIn('env_auto', t2.hdr)

        # 3. Opt-out # no_default_env=1 skips injection
        res3 = self.hub.op_submit([{
            'name': 'env-optout',
            'script': '#!/bin/bash\n# line=line-a\n# gpu_gib=10\n# no_default_env=1\necho ok\n',
        }], self.now)
        self.assertEqual(res3['accepted'], ['env-optout'])
        self.assertEqual(self.hub.tasks['env-optout'].hdr.get('env'), '')

        # 4. CPU task skips injection
        t4 = submit(self.hub, 'env-cpu', self.now, line='line-a', gpu_gib=0.0, kind='cpu')
        self.assertEqual(t4.hdr.get('env'), '')

        # 5. Unbuilt default env skips safely without bricking task
        t5 = submit(self.hub, 'env-missing', self.now, line='line-missing', gpu_gib=10.0)
        self.assertEqual(t5.hdr.get('env'), '')

    def test_oom_quota_exact_single_hop_escalation(self):
        self.assertEqual(H.GPU_OOM_MAX, 2)
        t = submit(self.hub, 'oom-q1', self.now, gpu_gib=14.0, kind='eval')
        a = run_att(self.hub, t, 'a/0', self.now - 300, receipt=dict(vram_peak_gib=20.0))
        self.hub.end_attempt(a, 1, self.now, 'GPU_OOM: OOM_QUOTA(52.9G/35.2G) process killed')
        self.assertEqual(t.state, 'pending')
        self.assertEqual(t.hdr.get('gpu_oom_n'), 1)
        self.assertEqual(t.tries, 0)
        # 52.9 * 1.15 = 60.835 -> rounded to 60.8 (jumps straight past 40G onto 80G card in 1 hop)
        self.assertAlmostEqual(t.req.vram, 60.8, places=1)

    def test_auto_drive_mirror_event_driven_and_privacy_guarded(self):
        called = []
        done_ev = threading.Event()

        def fake_runner(aid, pool, path):
            called.append((aid, pool, path))
            done_ev.set()
            return True, 'mirrored ok'

        self.hub._mirror_runner = fake_runner

        # Restricted, work:*, env:*, pool:drive, blocked_substrings must NOT trigger mirror
        self.hub.op_stage({'register': {'id': 'ds-secret', 'bytes': 100, 'privacy_tier': 'restricted', 'pool': 'pool:a', 'path': '/mnt/pool_a/secret'}}, self.now)
        self.hub.op_stage({'register': {'id': 'work:t1', 'bytes': 100, 'privacy_tier': 'normal', 'pool': 'pool:a', 'path': '/mnt/pool_a/work_t1'}}, self.now)
        self.hub.op_stage({'register': {'id': 'env:stack-x', 'kind': 'env', 'bytes': 100, 'pool': 'pool:a', 'path': '/opt/envs/stack-x'}}, self.now)
        self.hub.op_stage({'register': {'id': 'ds-already-drive', 'bytes': 100, 'privacy_tier': 'normal', 'pool': 'pool:drive', 'path': 'phd-data/shared/mirror/x.tar.zst@x'}}, self.now)
        self.hub.op_stage({'register': {'id': 'ds-raw_clinical', 'bytes': 100, 'privacy_tier': 'normal', 'pool': 'pool:a', 'path': '/mnt/pool_a/raw_clinical/p1'}}, self.now)
        time.sleep(0.05)
        self.assertEqual(called, [])

        # Normal dataset on pool:a triggers async mirror immediately
        self.hub.op_stage({'register': {'id': 'ds-pub', 'bytes': 100, 'privacy_tier': 'normal', 'pool': 'pool:a', 'path': '/mnt/pool_a/public/ds-pub'}}, self.now)
        self.assertTrue(done_ev.wait(timeout=3.0), 'auto_drive_mirror thread did not run')
        self.assertEqual(called, [('ds-pub', 'pool:a', '/mnt/pool_a/public/ds-pub')])

    def test_auto_path_needs_and_agent_runtime_alias_rewrite(self):
        phys = '/mnt/pool_a/models/qwen-27b'
        self.hub.op_stage({'register': {'id': 'qwen-27b', 'bytes': 5000, 'privacy_tier': 'normal', 'pool': 'pool:a', 'path': phys}}, self.now)
        self.hub.op_stage({'register': {'id': 'qwen-27b', 'bytes': 5000, 'privacy_tier': 'normal', 'pool': 'pool:b', 'path': '/data/staged/qwen-27b'}}, self.now)
        # Sealed single-pool restricted dataset must NOT be auto-aliased
        self.hub.op_stage({
            'register': {
                'id': 'sealed-single', 'bytes': 5000, 'privacy_tier': 'restricted',
                'whitelist': ['pool:a'], 'pool': 'pool:a', 'path': '/mnt/pool_a/sealed/single_pool',
            }
        }, self.now)

        script = (
            '#!/bin/bash\n'
            '# line=line-a\n'
            '# gpu_gib=20\n'
            f'python3 eval.py --model="{phys}/weights.pt" --other="{phys}-instruct" --ignore="/other{phys}" --sealed="/mnt/pool_a/sealed/single_pool"\n'
        )
        res = self.hub.op_submit([{'name': 'alias-job', 'script': script}], self.now)
        self.assertEqual(res['accepted'], ['alias-job'])
        t = self.hub.tasks['alias-job']
        self.assertIn('qwen-27b', t.artifacts_in)
        self.assertNotIn('sealed-single', t.artifacts_in)
        self.assertEqual(t.hdr.get('path_aliases'), {phys: 'qwen-27b'})
        # Suppresses false-positive LINT_NEEDS_STAGE_ENV since qwen-27b is aliased
        self.assertNotIn('LINT_NEEDS_STAGE_ENV', (res.get('warnings') or {}).get('alias-job', ''))

        # Verify agent.launch() rewrites missing physical path on alien host, preserving boundary safety
        ag_dir = os.path.join(self._td.name, 'ag_alien')
        os.makedirs(os.path.join(ag_dir, 'scripts'), exist_ok=True)
        os.makedirs(os.path.join(ag_dir, 'logs'), exist_ok=True)
        os.makedirs(os.path.join(ag_dir, 'running'), exist_ok=True)
        ag = A.Agent.__new__(A.Agent)
        ag.host = 'b'
        ag.cfg = {'host': 'b', 'pool': 'pool:b', 'env': {}}
        ag.work = ag_dir
        ag.gpus = {'0': {'tier': 'a80'}}
        ag.running = {}
        ag.procs = {}
        ag.jobs = {}
        ag.path = lambda *p: os.path.join(ag_dir, *p)
        ag.runtime_dir = lambda: os.path.join(ag_dir, 'rt')
        ag.emit = lambda *a, **kw: None
        ag.reap = lambda *a, **kw: None

        cmd = {
            'attempt': 'att-alien',
            'task': 'alias-job',
            'name': 'alias-job',
            'script': script,
            'gpu': 0,
            'gpu_gib': 20.0,
            'cpu': 4.0,
            'stage_paths': {'qwen-27b': '/data/staged/qwen-27b'},
            'path_aliases': {phys: 'qwen-27b'},
        }
        fake_proc = mock.MagicMock()
        fake_proc.pid = 99999
        with mock.patch.object(A.subprocess, 'Popen', return_value=fake_proc), \
             mock.patch.object(A.threading, 'Thread', return_value=mock.MagicMock()):
            ag.launch(cmd)

        written = open(ag.path('scripts', 'att-alien.sh')).read()
        self.assertIn('--model="/data/staged/qwen-27b/weights.pt"', written)
        self.assertIn(f'--other="{phys}-instruct"', written, 'prefix-adjacent path must NOT be corrupted')
        self.assertIn(f'--ignore="/other{phys}"', written, 'embedded suffix path must NOT be corrupted')

        # Native host: when phys DOES exist on disk, script stays 100% untouched
        native_phys = os.path.join(self._td.name, 'native_models_qwen27b')
        os.makedirs(native_phys, exist_ok=True)
        native_script = f'#!/bin/bash\npython3 eval.py --model="{native_phys}/weights.pt"\n'
        cmd_native = dict(cmd, attempt='att-native', script=native_script, path_aliases={native_phys: 'qwen-27b'})
        with mock.patch.object(A.subprocess, 'Popen', return_value=fake_proc), \
             mock.patch.object(A.threading, 'Thread', return_value=mock.MagicMock()):
            ag.launch(cmd_native)
        written_native = open(ag.path('scripts', 'att-native.sh')).read()
        self.assertEqual(written_native, native_script)

    def test_agent_job_environment_includes_local_bin_in_path(self):
        fake_home = os.path.join(self._td.name, 'fakehome')
        local_bin = os.path.join(fake_home, '.local', 'bin')
        os.makedirs(local_bin, exist_ok=True)
        ag_dir = os.path.join(self._td.name, 'ag_env')
        os.makedirs(ag_dir, exist_ok=True)
        ag = A.Agent.__new__(A.Agent)
        ag.host = 'b'
        ag.cfg = {'host': 'b', 'pool': 'pool:b', 'env': {}}
        ag.work = ag_dir
        ag.gpus = {}
        ag.path = lambda *p: os.path.join(ag_dir, *p)
        ag.runtime_dir = lambda: os.path.join(ag_dir, 'rt')
        with mock.patch.dict(os.environ, {'HOME': fake_home, 'PATH': '/usr/bin:/bin'}):
            env = ag.job_environment({'attempt': 'att-1', 'task': 't1', 'name': 't1', 'cpu': 1, 'gpu_gib': 0})
        self.assertIn(local_bin, env['PATH'].split(os.pathsep))


if __name__ == '__main__':
    unittest.main()
