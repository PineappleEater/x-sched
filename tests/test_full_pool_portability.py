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


from x_sched.kernel import agent as A, hub_attempts
from x_sched.kernel import solver, solver_plugins  # noqa: E402
from x_sched.kernel.schema import Artifact, HostV, Req, RunV, SlotV, Snapshot, TaskV  # noqa: E402
from x_sched.providers.colab import colab_static_block  # noqa: E402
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

        # 6. Skip default env injection when script hardcodes an interpreter or activates its own env
        for i, body in enumerate(['/scratch/my-stack-t280/bin/python train.py', 'source /opt/venv/bin/activate && python x.py',
                                  'conda activate foo; python x.py', '/opt/envs/x/bin/python3.11 -u run.py']):
            res6 = self.hub.op_submit([{'name': f'env-hard-{i}', 'script': f'#!/bin/bash\n# line=line-a\n# gpu_gib=10\n{body}\n'}], self.now)
            self.assertEqual(res6['accepted'], [f'env-hard-{i}'])
            self.assertEqual(self.hub.tasks[f'env-hard-{i}'].hdr.get('env'), '', body)

    def test_oom_quota_exact_single_hop_escalation(self):
        self.assertEqual(hub_attempts.GPU_OOM_MAX, 2)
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


class ColabExpiryAndNoPrivacyTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.now = time.time()
        self.hub = mk_hub(self._td.name)
        self.hub.cfg['pin_soften'] = {'enabled': True}
        self.hub.cfg['auto_drive_mirror'] = {'enabled': True, 'blocked_substrings': ['raw_clinical']}
        self.hub.cfg['auto_path_needs'] = {'enabled': True, 'blocked_substrings': ['raw_clinical']}
        add_host(self.hub, 'a', 'pool:a', self.now, cards={'0': 80.0})
        add_host(self.hub, 'b', 'pool:b', self.now, cards={'0': 80.0})
        add_host(self.hub, 'colab', 'pool:drive', self.now, cards={'0': 22.0, '1': 38.0})

    def tearDown(self):
        self._td.cleanup()

    def test_expiry_plan_10_day_deadline_and_colab_auto_beats_local(self):
        from datetime import datetime, timedelta, timezone
        now_dt = datetime.fromtimestamp(self.now, timezone(timedelta(hours=8)))
        # Tranche 1: 325 CU expiring in 12 days -> 2 days until 10-day exhaust deadline!
        exp_soon = (now_dt + timedelta(days=12)).isoformat()
        exp_far = (now_dt + timedelta(days=75)).isoformat()
        self.hub.policy = {
            'colab': {
                'enabled': True,
                'exhaust_lead_days': 10.0,
                'max_cu_h': 10.61,
                'tranches': [
                    {'id': 'b1', 'remaining_cu': 325.0, 'expires_at': exp_soon},
                    {'id': 'b2', 'remaining_cu': 1000.0, 'expires_at': exp_far},
                ],
            }
        }
        plan = self.hub.colab.expiry_plan(now=self.now)
        self.assertGreaterEqual(plan['urgency'], 0.85)
        self.assertEqual(plan['score_mult'], 0.005)
        self.assertTrue(plan['burn'])
        self.assertTrue(plan['open_a100'])
        self.assertTrue(plan['ignore_cu_floor'])
        self.assertEqual(plan['nearest_tranche'], 'b1')

        # Solver: EVEN a COLAB_AUTO small (12G) job beats an empty local 80G card AND opens Colab A100 when L4 is busy
        params = self.hub.solver_params(self.now)
        slots = [
            _slot('a', 0, 80.0, 'a80'),
            SlotV(id='colab/0', host='colab', index=0, tier='l4', vram=22.0, state='up', acquire_cost=1.0),
            SlotV(id='colab/1', host='colab', index=1, tier='a100', vram=38.0, state='up', acquire_cost=3.5),
        ]
        hosts = [_host('a', 'pool:a'), _host('colab', 'pool:drive', caps=('colab',))]
        # Put a job on colab/0 so only local a/0 and colab/1 (A100) are free
        running = [_run('r0', 't0', 'colab/0', 'colab', vram=20.0, cpu=4.0, kind='eval')]
        t_auto = TaskV(
            id='t_auto', line='line-a', req=Req(12.0, 0.0, 4.0, 16.0),
            priority=5, submit_ts=1.0, pools=None, privacy_tier='normal',
            requires_cap=frozenset({'colab', solver_plugins.COLAB_AUTO}), kind='eval', family='t_auto',
        )
        s = Snapshot(slots=slots, hosts={h.name: h for h in hosts}, tasks=[t_auto], running=running, params=params)
        decs = [d for d in solver.solve(s, now=self.now) if d.kind == 'run']
        self.assertEqual(len(decs), 1)
        self.assertEqual(decs[0].slot, 'colab/1', 'urgent expiry must send COLAB_AUTO small job to Colab A100 ahead of local GPU')

        # Far-out tranche only -> gentle pacing, NOT emergency A100 burn
        self.hub.policy['colab']['tranches'] = [{'id': 'b2', 'remaining_cu': 200.0, 'expires_at': exp_far}]
        plan_far = self.hub.colab.expiry_plan(now=self.now)
        self.assertLess(plan_far['urgency'], 0.35)
        self.assertFalse(plan_far['burn'])
        self.assertFalse(plan_far['open_a100'])

    def test_cu_gate_ignores_floor_for_expiring_tranche(self):
        from datetime import datetime, timedelta, timezone
        now_dt = datetime.fromtimestamp(self.now, timezone(timedelta(hours=8)))
        bal_f = os.path.join(self._td.name, 'bal.json')
        pol_f = os.path.join(self._td.name, 'pol.json')
        ses_f = os.path.join(self._td.name, 'ses.json')
        with open(pol_f, 'w') as f:
            json.dump({'colab': {'cu_floor': 100.0, 'exhaust_lead_days': 10.0}}, f)
        with open(ses_f, 'w') as f:
            json.dump({}, f)

        ag = A.Agent.__new__(A.Agent)
        ag.cfg = {'cu_gate': {'balance_file': bal_f, 'policy_file': pol_f, 'sessions_file': ses_f, 'rates': {'0': 1.94}}}

        # 40 CU left (< floor 100), far expiry -> blocked by cu_floor
        with open(bal_f, 'w') as f:
            json.dump({'balance_cu': 40.0, 'observed_ts': self.now, 'tranches': [
                {'id': 'far', 'remaining_cu': 40.0, 'expires_at': (now_dt + timedelta(days=80)).isoformat()}
            ]}, f)
        self.assertFalse(ag.cu_gate('0'))

        # Same 40 CU left, expiring in 15 days (5d before 10-day deadline) -> floor drops to 0, allowed!
        with open(bal_f, 'w') as f:
            json.dump({'balance_cu': 40.0, 'observed_ts': self.now, 'tranches': [
                {'id': 'soon', 'remaining_cu': 40.0, 'expires_at': (now_dt + timedelta(days=15)).isoformat()}
            ]}, f)
        self.assertTrue(ag.cu_gate('0'))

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
        from x_sched.kernel import colab_bundle, colab_sessions
        from x_sched.kernel import schema
        pol_f = os.path.join(self._td.name, 'colab_pol.json')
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
        from x_sched.kernel import colab_bundle, colab_sessions
        from x_sched.kernel import schema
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

        pol_f = os.path.join(self._td.name, 'colab_pol_ex.json')
        with open(pol_f, 'w') as f:
            json.dump({'no_privacy_rules': True, 'privacy_hard_exclude': ['private_pii_map']}, f)
        with mock.patch.object(colab_sessions, 'POLICY', pol_f):
            self.assertFalse(colab_bundle.safe_rel('private_pii_map/table.json'))
            self.assertTrue(colab_bundle.safe_rel('exp/tests/eval_holdout.py'))

        t_env = schema.Task(id='env-leak', line='line-a', script='#!/bin/bash\nsource .env\npython3 run.py\n',
                            hdr={'code': ['exp'], 'code_sha': 'abc'})
        self.assertTrue(colab_static_block(t_env, no_privacy=True))


if __name__ == '__main__':
    unittest.main()
