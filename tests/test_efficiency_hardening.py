"""Scheduler efficiency and reliability hardening regression suite:
1. Long relay file lists stream via bash -s + tar -T, avoiding OSError(7, 'Argument list too long').
2. acquire rc=2 / quota full applies cooldown across quota_group; release clears cooldown immediately.
3. Static fatal lost marks terminal failure immediately; non-array tasks enforce global attempt cap (excluding preempted).
4. Colab require_local_smoke gate and rc=42 / IMPORT_ERR backoff.
5. Short done jobs (>=45s) enter family stats + downward CPU calibration + configurable cpu_lend warmup_s.
6. DB.archive reclaims freelist pages + gc_code_snapshots only deletes expired unreferenced snapshots.
7. solver.admit allows build scripts like tests-v4.init.gradle while enforcing test-split data red lines.
8. compute_efficiency_audit merges archive-*.jsonl over 7 days and isolates preemption overhead.
"""
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
XK = os.path.join(os.path.dirname(HERE), 'x_sched', 'kernel')
SCRIPTS = os.path.join(os.path.dirname(XK), 'gates')

from x_sched.kernel import hub as H  # noqa: E402
from x_sched.kernel import relay as R  # noqa: E402
from x_sched.kernel import solver  # noqa: E402
from x_sched.kernel.schema import DB, Req, Slot, Task  # noqa: E402
from own_home import setUpModule  # noqa: E402, F401
from test_calib_pin import Base, run_att, round_, submit  # noqa: E402


class LocalRunner(R.Runner):
    """Redirect any SSH alias to local bash for real tar/bash end-to-end tests."""
    def argv(self, alias, cmd='bash -s'):
        return ['bash', '-c', cmd] if cmd != 'bash -s' else ['bash', '-s']


class EfficiencyHardeningTests(Base):
    def test_relay_long_rels_shared_and_pipe_no_arg_max(self):
        td = tempfile.mkdtemp(prefix='xk_longrels_')
        try:
            src_d = os.path.join(td, 'src')
            dst_d = os.path.join(td, 'dst')
            os.makedirs(os.path.join(src_d, 'many'), exist_ok=True)
            rels = []
            # 220 files with long paths (~26 KB total) -> triggers _needs_tar_list + bash -s + tar -T
            for i in range(220):
                name = f'many/unit_{i:04d}_' + ('a' * 95) + '.txt'
                p = os.path.join(src_d, name)
                with open(p, 'w') as f:
                    f.write(f'payload-{i}\n')
                rels.append(name)
            self.assertTrue(R._needs_tar_list(rels))
            cfg = dict(
                pools={'pool:a': {'ssh': ''}, 'pool:b': {'ssh': ''}},
                relay=dict(
                    enabled=True, inline=True,
                    pool_dirs={'pool:a': {'work': src_d}, 'pool:b': {'work': dst_d}},
                    shared_fs=[{'pools': ['pool:a', 'pool:b'], 'prefix': td, 'run_on': 'pool:a', 'max': 2}],
                ),
            )
            rl = R.Relay(cfg, runner=LocalRunner())
            m = rl.measure('pool:a', [('x', 'work', rels)])['x']
            self.assertEqual(m['rc'], 0)
            self.assertEqual(m['files'], 220)
            # 1. Shared-fs bypass path
            job = dict(kind='copy', key=('copy', 'work:t1', 'pool:b'), aid='work:t1',
                       src='pool:a', dst='pool:b', root='work', rels=rels, sha=m['sha'],
                       _route='shared:pool:a+pool:b')
            res = rl.do_copy(job)
            self.assertTrue(res.get('ok'), res)
            self.assertEqual(res.get('sha'), m['sha'])
            # 2. Normal pipe path (no bypass)
            dst_d2 = os.path.join(td, 'dst2')
            cfg2 = dict(
                pools={'pool:a': {'ssh': ''}, 'pool:b': {'ssh': ''}},
                relay=dict(enabled=True, inline=True,
                           pool_dirs={'pool:a': {'work': src_d}, 'pool:b': {'work': dst_d2}}),
            )
            rl2 = R.Relay(cfg2, runner=LocalRunner())
            job2 = dict(kind='copy', key=('copy', 'work:t2', 'pool:b'), aid='work:t2',
                        src='pool:a', dst='pool:b', root='work', rels=rels, sha=m['sha'])
            res2 = rl2.do_copy(job2)
            self.assertTrue(res2.get('ok'), res2)
            self.assertEqual(res2.get('sha'), m['sha'])
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_quota_group_cooldown_and_release_clears(self):
        self.hub.slots['gpu-cluster/0'] = Slot('gpu-cluster/0', 'gpu-cluster', '0', '32g', 32.0, 'pool:gpu-cluster', 'booting', quota_group='gpu-cluster')
        self.hub.slots['gpu-cluster/1'] = Slot('gpu-cluster/1', 'gpu-cluster', '1', '32g', 32.0, 'pool:gpu-cluster', 'acquirable', quota_group='gpu-cluster')
        self.hub.slots['gpu-node-c/1'] = Slot('gpu-node-c/1', 'gpu-node-c', '1', '141g', 141.0, 'pool:gpu-node-c', 'acquirable', quota_group='gpu-cluster')
        self.hub.slots['other/0'] = Slot('other/0', 'other', '0', '24g', 24.0, 'pool:other', 'acquirable', quota_group='other')
        self.hub.acquire_failed('gpu-cluster/0', 2, 'account quota full (gpu-cluster + gpu-node-c share 6 cards)')
        now = time.time()
        self.assertGreater(self.hub.cool.get('gpu-cluster/0', 0), now + 60)
        self.assertGreater(self.hub.cool.get('gpu-cluster/1', 0), now + 60)
        self.assertGreater(self.hub.cool.get('gpu-node-c/1', 0), now + 60)
        self.assertNotIn('other/0', self.hub.cool)
        # Releasing a card in the group clears cooldown immediately
        self.hub.quota_released('gpu-cluster')
        self.assertNotIn('gpu-cluster/0', self.hub.cool)
        self.assertNotIn('gpu-cluster/1', self.hub.cool)
        self.assertNotIn('gpu-node-c/1', self.hub.cool)

    def test_static_lost_fails_fast_and_attempt_cap_ignores_preempted(self):
        # 1. Static code snapshot unsafe path fails immediately without bouncing across hosts
        t_bad = submit(self.hub, 'bad-snap', self.now, gpu_gib=8, cpu=4)
        a0 = run_att(self.hub, t_bad, 'a/0', self.now - 5)
        self.hub.end_attempt(a0, None, self.now, 'lost: code snapshot unsafe path ../foo.py')
        self.assertEqual(t_bad.state, 'failed')

        # 2. Repeated lost/quick-fail hits max_total_attempts cap, while preempted does NOT count toward cap
        self.hub.cfg['max_total_attempts'] = 4
        t_cap = submit(self.hub, 'storm-job', self.now, gpu_gib=8, cpu=4)
        # 5 preempted attempts should never trip the cap
        for i in range(5):
            ap = run_att(self.hub, t_cap, 'a/0', self.now - 200 + i)
            ap.stopping = True
            self.hub.end_attempt(ap, -15, self.now - 100 + i, 'preempted for priority')
        self.assertEqual(t_cap.state, 'pending')
        # 4 lost attempts trip cap -> failed
        for i in range(4):
            al = run_att(self.hub, t_cap, 'a/0', self.now - 50 + i)
            self.hub.end_attempt(al, None, self.now - 40 + i, 'lost: agent no longer reports it')
        self.assertEqual(t_cap.state, 'failed')

    def test_short_done_job_samples_and_cpu_down_calibration(self):
        # 3 short done jobs (60s each, req cpu=16, actual cpu_cores_avg=1.0) -> enter fam & calibrate new job cpu 16 -> 4
        for i in range(3):
            ti = submit(self.hub, f'eval-fast-f{i}', self.now - 500, gpu_gib=12, cpu=16)
            ai = run_att(self.hub, ti, 'a/0', self.now - 400 + i * 70,
                         receipt=dict(vram_peak_gib=6.0, cpu_cores_avg=1.0, cpu_granted=16.0, gpu_busy_ratio=0.25))
            self.hub.end_attempt(ai, 0, self.now - 340 + i * 70, '')
        # Also verify a short FAILED job (60s) is NOT added with 0 peaks
        tf = submit(self.hub, 'eval-shortfail-f0', self.now - 500, gpu_gib=12, cpu=16)
        af = run_att(self.hub, tf, 'a/0', self.now - 100, receipt=dict(vram_peak_gib=0.05, cpu_cores_avg=0.1))
        self.hub.end_attempt(af, 1, self.now - 40, 'rc=1')
        self.assertNotIn(('eval-shortfail', '24g'), self.hub.fam)

        t_new = submit(self.hub, 'eval-fast-f9', self.now, gpu_gib=12, cpu=16)
        t_strict = submit(self.hub, 'eval-fast-f10', self.now, gpu_gib=12, cpu=16, cpu_strict='1')
        snap = round_(self.hub, self.now)
        by_id = {x.id: x for x in snap.tasks}
        self.assertEqual(by_id[t_new.id].req.cpu, 4.0, 'family measured 1.0 core should calibrate declared 16 down to GPU_CPU_MIN=4')
        self.assertLess(by_id[t_new.id].req.vram, 12.0, 'short done job measuring 6G VRAM should trigger VRAM calibration')
        self.assertEqual(by_id[t_strict.id].req.cpu, 16.0, '# cpu_strict=1 should opt out of CPU calibration')

    def test_cpu_lend_configurable_warmup(self):
        self.hub.cfg['cpu_lend'] = dict(window_s=240, warmup_s=60)
        t = submit(self.hub, 'short-lend-f0', self.now, gpu_gib=8, cpu=16)
        run_att(self.hub, t, 'a/0', self.now - 320,
                receipt=dict(cpu_cores_avg=1.0, cpu_granted=16.0, window_s=240))
        snap = round_(self.hub, self.now)
        D = {r.task: r.D for r in snap.running}[t.id]
        self.assertEqual(D.cpu, 2.0)

    def test_colab_require_local_smoke_and_rc42_backoff(self):
        # Register colab slot and policy
        self.hub.slots['colab/0'] = Slot('colab/0', 'colab', '0', 'l4', 22.0, 'pool:drive', 'acquirable')
        self.hub.pool_of['colab'] = 'pool:drive'
        cp = {'enabled': True, 'auto': True, 'require_local_smoke': True}
        t = submit(self.hub, 'freshfam-f0', self.now, gpu_gib=8, cpu=4)
        why1 = self.hub.colab_auto_check(t, None, t.req, cp, 22.0, (), self.now)
        self.assertIn('require_local_smoke', why1)
        # Once one member finishes locally, smoke gate clears
        a_ok = run_att(self.hub, t, 'a/0', self.now - 120, receipt=dict(vram_peak_gib=5.0, cpu_cores_avg=1.0))
        self.hub.end_attempt(a_ok, 0, self.now - 60, '')
        self.assertTrue(self.hub.fam_has_success(t.family))
        # rc=42 on Colab triggers stage/env backoff
        t2 = submit(self.hub, 'freshfam-f1', self.now, gpu_gib=8, cpu=4)
        a_col = run_att(self.hub, t2, 'colab/0', self.now - 30)
        a_col.state, a_col.rc, a_col.reason = 'failed', 42, 'rc=42'
        self.assertTrue(self.hub.colab_stage_result(t2, a_col, self.now))
        self.assertTrue(self.hub.colab_blocked(t2.family, auto=False, now=self.now))

    def test_gc_code_snapshots_preserves_active_deletes_old(self):
        cdir = tempfile.mkdtemp(prefix='xk_codegc_')
        try:
            self.hub.cfg['code_dir'] = cdir
            self.hub.cfg['code_gc_keep_s'] = 3600
            old_active = os.path.join(cdir, 'sha_active.tgz')
            old_orphan = os.path.join(cdir, 'sha_orphan.tgz')
            fresh_orphan = os.path.join(cdir, 'sha_fresh.tgz')
            for p in (old_active, old_orphan, fresh_orphan):
                with open(p, 'wb') as f:
                    f.write(b'x' * 1024)
            old_t = self.now - 7200
            os.utime(old_active, (old_t, old_t))
            os.utime(old_orphan, (old_t, old_t))
            os.utime(fresh_orphan, (self.now - 100, self.now - 100))
            submit(self.hub, 'live-code-job', self.now, gpu_gib=8, cpu=4, code_sha='sha_active')
            removed = self.hub.gc_code_snapshots(self.now)
            self.assertEqual(removed, 1)
            self.assertTrue(os.path.exists(old_active))
            self.assertFalse(os.path.exists(old_orphan))
            self.assertTrue(os.path.exists(fresh_orphan))
        finally:
            shutil.rmtree(cdir, ignore_errors=True)

    def test_solver_allows_gradle_and_blocks_data_tests(self):
        ok_gradle = Task('g', script='gradle -I _scratch/android-build/r7/tests-v4.init.gradle assembleDebug\n', req=Req(0, 0, 2, 0))
        self.assertEqual(solver.admit(ok_gradle, known_tasks={}, script_path_guard=True), [])
        bad_data = Task('d', script='python eval.py --split $XP_DATA/x/test-split/ids.json\n', req=Req(4, 0, 2, 0))
        self.assertTrue(solver.admit(bad_data, known_tasks={}, script_path_guard=True))

    def test_efficiency_audit_reads_archive_and_preempt_loss(self):
        spec = importlib.util.spec_from_file_location('x_sched.gates._audit_fresh', os.path.join(SCRIPTS, 'audit.py'))
        cea = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cea)
        td = tempfile.mkdtemp(prefix='xk_audit_')
        try:
            dbp = os.path.join(td, 'hub.db')
            adir = os.path.join(td, 'archive')
            os.makedirs(adir, exist_ok=True)
            db = DB(dbp, adir)
            now = time.time()
            # 1 hot done task (1h, busy=0.8)
            t1 = Task(id='fam-hot-s0', line='sm', req=Req(16, 0, 8, 8), state='done', finished_ts=now - 60)
            db.put_task(t1)
            from x_sched.kernel.schema import Attempt
            a1 = Attempt('fam-hot-s0~1', 'fam-hot-s0', 'gpu-cluster', 'gpu-cluster/0', '0', Req(16, 0, 8, 8), 'done',
                         now - 3660, now - 3660, now - 60, 0, '', receipt={'gpu_busy_ratio': 0.8, 'cpu_cores_avg': 1.0, 'cpu_granted': 16.0})
            db.put_attempt(a1)
            db.commit()
            # 2 archived attempts 3 days ago: one acquire-failed preempted (loss=2h), one resumable normal preempted (ckpt=1h)
            day_str = time.strftime('%Y-%m-%d', time.gmtime(now - 3 * 86400))
            arch = os.path.join(adir, f'archive-{day_str}.jsonl')
            with open(arch, 'w') as f:
                f.write(json.dumps({'kind': 'task', 'id': 'fam-old-s0', 'line': 'vision', 'req': {'vram': 16, 'cpu': 16}, 'resumable': True}) + '\n')
                f.write(json.dumps({'kind': 'attempt', 'id': 'fam-old-s0~1', 'task': 'fam-old-s0', 'host': 'gpu-node-c',
                                    'slot': 'gpu-node-c/0', 'state': 'preempted', 'reason': 'acquire failed: card not booked',
                                    'started_ts': now - 3 * 86400, 'finished_ts': now - 3 * 86400 + 7200}) + '\n')
                f.write(json.dumps({'kind': 'attempt', 'id': 'fam-old-s0~2', 'task': 'fam-old-s0', 'host': 'gpu-node-c',
                                    'slot': 'gpu-node-c/0', 'state': 'preempted', 'reason': 'preempt for high prio',
                                    'started_ts': now - 3 * 86400 + 7300, 'finished_ts': now - 3 * 86400 + 10900}) + '\n')
            rep = cea.audit_db(dbp, days=7.0, now=now, archive_dir=adir)
            self.assertGreaterEqual(rep['span_days'], 2.9)
            self.assertEqual(rep['archived_loaded'], 2)
            self.assertAlmostEqual(rep['tot_gpu_h'], 4.0, places=1)
            self.assertAlmostEqual(rep['tot_wasted_gpu_h'], 2.0, places=1)
            self.assertAlmostEqual(rep['tot_preempt_ckpt_gpu_h'], 1.0, places=1)
            self.assertAlmostEqual(rep['tot_eff_gpu_h'], 0.8, places=1)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_standby_off_host_skips_revive_and_relay_but_resumes_on_use(self):
        # Powered-off standby host: registered in config; when offline with all cards off, skip revive/measure SSH; resumes on card enable or heartbeat
        self.hub.pools_of['cloud-4gpu'] = ['pool:4v']
        self.hub.pool_of['cloud-4gpu'] = 'pool:4v'
        self.hub.hosts['cloud-4gpu'] = dict(pool='pool:4v', last=self.now - 3600, paused=False, caps=frozenset(), cpu=32, ram=64)
        self.hub.policy['gpu_access'] = {'cloud-4gpu': {'0': {'state': 'off'}, '1': {'state': 'off'}}}
        self.hub.cfg['revive'] = {'cloud-4gpu': 'echo should-not-run'}
        self.assertTrue(self.hub.host_all_off('cloud-4gpu'))
        self.assertTrue(self.hub.pool_standby_off('pool:4v', self.now))
        self.hub.revive(self.now)
        self.assertNotIn('cloud-4gpu', self.hub.revived)
        # Automatically exits standby once host boots and sends a heartbeat
        self.hub.hosts['cloud-4gpu']['last'] = self.now - 5
        self.assertFalse(self.hub.pool_standby_off('pool:4v', self.now))
        # Or toggling any card back to 'use' in the panel immediately clears standby silence
        self.hub.hosts['cloud-4gpu']['last'] = self.now - 3600
        self.hub.policy['gpu_access']['cloud-4gpu']['0']['state'] = 'use'
        self.assertFalse(self.hub.host_all_off('cloud-4gpu'))
        self.assertFalse(self.hub.pool_standby_off('pool:4v', self.now))


class Round2ComputeUtilization(Base):
    def test_calibrated_req_pushed_to_agent_and_no_cpu_burst_back(self):
        from x_sched.kernel import agent as A
        self.hub.slots['a/0'].vram = 80.0
        t = submit(self.hub, 'eval-lowcpu-s1', self.now, gpu_gib=40, cpu=16)
        self.hub.fam[(H.fam_key(t), '24g')] = dict(vram=[8.0, 9.0, 10.0], cpu=[1.0, 1.1, 1.2])
        s = round_(self.hub, self.now)
        # 1. apply() dispatches calibrated cpu=4, cpu_calibrated=True, and +25% buffered VRAM limit (not raw 40G/16-core)
        self.hub.apply(H.solver.Decision('run', t.id, 'a/0'), self.now)
        cmd = [c for c in self.hub.pending_cmds('a') if c.get('cmd') == 'run'][-1]
        self.assertEqual(cmd['cpu'], 4.0)
        self.assertTrue(cmd['cpu_calibrated'])
        self.assertLess(cmd['gpu_gib'], 20.0)
        self.assertEqual(self.hub.attempts[cmd['attempt']].D.cpu, 4.0)
        # 2. agent.cpu_grant() respects cpu_calibrated and does not burst back to 16 cores on idle host
        ag = A.Agent.__new__(A.Agent)
        ag.cfg, ag.lock, ag.jobs, ag.cpu_view = {}, __import__('threading').RLock(), {}, (5.0, 128.0)
        ag.gpus = {'0': dict(total_gib=80, limit_gib=79.5, tier='80g')}
        self.assertEqual(ag.cpu_grant(cmd), 4.0)
        # 3. Even if an older agent reports cpu_granted=16 during warmup, cpu_upward_adjust does not inflate back to 16 unless actual usage spikes
        att = self.hub.attempts[cmd['attempt']]
        att.state, att.started_ts = 'running', self.now - 40
        att.receipt = dict(cpu_granted=16.0)
        s2 = round_(self.hub, self.now)
        booked = {r.task: r.D for r in s2.running}[t.id]
        self.assertEqual(booked.cpu, 4.0)
        att.samples = {'cpu_now': [10.0] * 5}
        s3 = round_(self.hub, self.now)
        self.assertAlmostEqual({r.task: r.D for r in s3.running}[t.id].cpu, 11.5, places=2)

    def test_short_job_70s_emits_gpu_busy_and_cpu_receipt(self):
        import tempfile, unittest.mock
        from x_sched.kernel import agent as A
        ag = A.Agent.__new__(A.Agent)
        ag.cfg, ag.lock, ag.cpu_view = {}, __import__('threading').RLock(), (20.0, 64.0)
        ag.root = tempfile.mkdtemp()
        for d in ('peaks', 'progress', 'memory', 'checkpoints'):
            os.makedirs(os.path.join(ag.root, d), exist_ok=True)
        ag.gpu_state = lambda: {'0': dict(used=8.0, util=22.0, temp=50.0, ext=0.0, own={201: 8.0}, own_procs={201: 1}, card_own_procs=1)}
        t0 = 2000.0
        j = dict(attempt='short~1', name='short-eval', pid=201, t0=t0, gpu='0', gpu_gib=8, cpu=4, cpu_granted=4, cpu_cores=1.4, rcpt={})
        ag.jobs = {'short~1': j}
        with unittest.mock.patch.object(A, 'group_mem_gib', return_value={201: 2.0}):
            for dt in range(5, 75, 5):
                ag.sample(t0 + dt)
        rc = ag.receipt(j, final=True)
        self.assertAlmostEqual(rc['gpu_busy_ratio'], 0.22, places=3)
        self.assertAlmostEqual(rc['card_util_avg'], 0.22, places=3)
        self.assertAlmostEqual(rc['cpu_cores_avg'], 1.4, places=2)

    def test_pythonpath_ignored_and_stage_cool_prevents_deadlock(self):
        script = (
            '#!/usr/bin/env bash\n'
            'PYTHONPATH="$XP_WORK/tools/scripts:$XP_WORK/lib" "$XP_PY" run.py '
            '--data "$XP_WORK/frozen/val.json" --out "$XP_WORK/out/res"\n'
        )
        _, inp = R.inputs_of(script, ['out/res'])
        self.assertEqual(inp, ['frozen/val.json'])
        # While cooling, do not dispatch stale stage/run; why reports cooling instead of fits now
        self.hub.cfg['solver'] = {'allow_stage': True}
        self.hub.artifacts['work-static:sm:foo'] = H.Artifact('work-static:sm:foo', bytes=1024, kind='work-static', rels=['foo'])
        self.hub.replicas['work-static:sm:foo'] = {'pool:a': '$XP_WORK'}
        self.hub.port_cool[('work-static:sm:foo', 'pool:b')] = self.now + 600
        self.hub.port_err[('work-static:sm:foo', 'pool:b')] = 'sha mismatch'
        t = submit(self.hub, 'cool-task', self.now, gpu_gib=4, pools=['pool:b'], pin_reason='debug_single_host: test',
                   needs=['work-static:sm:foo'])
        s = round_(self.hub, self.now)
        self.assertEqual(H.solver.solve(s, self.now), [])
        w = H.why(self.hub, t.id)
        hb = {r['host']: r['reason'] for r in w['hosts']}['b']
        self.assertIn('cooling', hb)
        self.assertIn('sha mismatch', hb)

    def test_measured_relay_bw_beats_static_hub_cfg_bw(self):
        self.hub.relay.enabled = True
        self.hub.relay.pools = {'pool:a': dict(ssh='a', work='/w'), 'pool:b': dict(ssh='b', work='/w')}
        self.hub.relay.bw = {'pool:a->pool:b': 42000.0}
        self.hub.cfg['bw'] = {'pool:a->pool:b': 4_000_000.0, 'pool:drive->pool:a': 15_000_000.0}
        s = round_(self.hub, self.now)
        self.assertEqual(s.bw['pool:a->pool:b'], 42000.0, 'measured bandwidth must override static config')
        self.assertEqual(s.bw['pool:drive->pool:a'], 15_000_000.0, 'unmeasured route keeps static fallback')

    def test_heavy_prefers_empty_card_over_stacking_past_baseline(self):
        from x_sched.kernel.schema import HostV, SlotV, TaskV, RunV, Snapshot, Req
        hs = {
            'gpu-node-a': HostV('gpu-node-a', 'pool:vol', 218.0, 1880.0, cpu_phys=128.0),
            'gpu-node-b': HostV('gpu-node-b', 'pool:qian', 64.0, 500.0, cpu_phys=64.0),
        }
        sl = tuple(
            [SlotV(f'gpu-node-a/{i}', 'gpu-node-a', str(i), '80g', 78.0) for i in range(4)]
            + [SlotV(f'gpu-node-b/{i}', 'gpu-node-b', str(i), '24g', 22.0) for i in range(3)]
        )
        # gpu-node-a has 2 cards busy (at baseline=2) with util=0.50 allowing stacking; cards 2/3 are idle
        runs = tuple(
            RunV(f'r{i}', f'tr{i}', f'gpu-node-a/{i}', 'gpu-node-a', 'sm', 5, Req(12.0, 0.0, 4.0, 8.0),
                 self.now - 900, est_s=3600, family='tr', kind='train-small')
            for i in range(2)
        )
        sutil = {'gpu-node-a/0': 0.5, 'gpu-node-a/1': 0.5}
        ts = {'80g': 0.65, '24g': 0.85}
        # 1. Unpinned heavy training: prefers idle baseline card on gpu-node-b
        t_any = TaskV('t-any', 'sm', 5, Req(12.0, 0.0, 4.0, 8.0), self.now, family='tr', kind='train-small')
        d1 = H.solver.solve(Snapshot(sl, hs, (t_any,), runs, tier_speed=ts, slot_util=sutil, params={'host_baseline': {'gpu-node-a': 2, 'gpu-node-b': 3}}), self.now)
        self.assertEqual(d1[0].slot, 'gpu-node-b/0')
        # 2. Heavy training restricted to gpu-node-a: opens idle card gpu-node-a/2 instead of stacking onto busy gpu-node-a/0
        t_vol = TaskV('t-vol', 'sm', 5, Req(12.0, 0.0, 4.0, 8.0), self.now, pools=frozenset({'pool:vol'}), family='tr', kind='train-small')
        d2 = H.solver.solve(Snapshot(sl, hs, (t_vol,), runs, tier_speed=ts, slot_util=sutil, params={'host_baseline': {'gpu-node-a': 2, 'gpu-node-b': 3}}), self.now)
        self.assertEqual(d2[0].slot, 'gpu-node-a/2')
        # 3. Light eval on gpu-node-a still packs into free VRAM on an active card
        t_ev = TaskV('t-ev', 'sm', 5, Req(8.0, 0.0, 4.0, 4.0), self.now, pools=frozenset({'pool:vol'}), family='ev', kind='eval')
        d3 = H.solver.solve(Snapshot(sl, hs, (t_ev,), runs, tier_speed=ts, slot_util=sutil, fam_sm={'ev': 0.1}, params={'host_baseline': {'gpu-node-a': 2, 'gpu-node-b': 3}}), self.now)
        self.assertIn(d3[0].slot, ('gpu-node-a/0', 'gpu-node-a/1'))

    def test_agent_extra_disk_floors_pause_check(self):
        import unittest.mock
        from x_sched.kernel import agent as A
        ag = A.Agent.__new__(A.Agent)
        ag.root = '/tmp/xk_none'
        ag.gs = {}
        ag.cfg = dict(disk_path='/data', disk_min_gb=100, extra_disk_floors={'/home': 30})
        fake_ok = lambda p: type('U', (), {'free': (500 if p == '/data' else 50) * 2**30})()
        fake_low_home = lambda p: type('U', (), {'free': (500 if p == '/data' else 20) * 2**30})()
        with unittest.mock.patch('shutil.disk_usage', side_effect=fake_ok):
            self.assertFalse(ag.paused())
        with unittest.mock.patch('shutil.disk_usage', side_effect=fake_low_home):
            self.assertTrue(ag.paused())


class Round3NorthStar(Base):
    """Full-cluster efficiency hardening: smart CPU routing, GPU-preserving OOM, smart unpinning, runtime TF32/thread/CUDA warnings, Colab telemetry, perf_kit/receipt."""
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.mkdtemp()
        self.hub.cfg['pin_soften'] = dict(enabled=True, debug_max_24h=2, debug_max_est_s=3600, vram_min_gib=22.0, hw_fairness_group=True)

    def test_cpu_smart_routing_avoids_control_plane_and_low_ram_oom_hosts(self):
        from x_sched.kernel.schema import HostV, SlotV, TaskV, Snapshot, Req
        hs = {
            'hub-host': HostV('hub-host', 'pool:win', 28.0, 96.0, cpu_phys=28.0, load1m=1.0),
            'gpu-cluster': HostV('gpu-cluster', 'pool:gpu-cluster', 64.0, 128.0, cpu_phys=64.0, load1m=2.0),
            'gpu-node-b': HostV('gpu-node-b', 'pool:qian', 96.0, 500.0, cpu_phys=96.0, load1m=4.0),
            'gpu-node-a': HostV('gpu-node-a', 'pool:vol', 218.0, 1880.0, cpu_phys=128.0, load1m=10.0),
        }
        sl = tuple(SlotV(f'{h}/cpu', h, None, 'cpu', 0.0) for h in hs)
        # Normal CPU jobs route to high-RAM / low-load gpu-node-a and gpu-node-b rather than saturating hub-host or small-RAM gpu-cluster
        tasks = tuple(TaskV(f'cpu-{i}', 'sm', 5, Req(0.0, 0.0, 8.0, 8.0), self.now + i) for i in range(4))
        decs = H.solver.solve(Snapshot(sl, hs, tasks, (), params={'cpu_control_hosts': ('hub-host',)}), self.now)
        chosen = [d.slot.split('/')[0] for d in decs]
        self.assertTrue(all(h in ('gpu-node-a', 'gpu-node-b') for h in chosen), f'expected big-RAM compute hosts, got {chosen}')
        # When gpu-node-a load1m spikes, automatically shift to idle gpu-node-b
        hs_hot = dict(hs)
        hs_hot['gpu-node-a'] = HostV('gpu-node-a', 'pool:vol', 218.0, 1880.0, cpu_phys=128.0, load1m=240.0)
        d_hot = H.solver.solve(Snapshot(sl, hs_hot, (TaskV('cpu-hot', 'sm', 5, Req(0.0, 0.0, 4.0, 4.0), self.now),), (), params={'cpu_control_hosts': ('hub-host',)}), self.now)
        self.assertEqual(d_hot[0].slot.split('/')[0], 'gpu-node-b')

    def test_oom_memory_protect_sacrifices_cpu_before_gpu(self):
        import signal
        import subprocess
        import unittest.mock
        from x_sched.kernel import agent as A
        # Real children: the agent only signals a PID whose owner and start time match the recorded job.
        procs = [subprocess.Popen(['sleep', '60'], start_new_session=True) for _ in range(2)]
        self.addCleanup(lambda: [(p.kill(), p.wait()) for p in procs])
        gpu_pid, cpu_pid = (p.pid for p in procs)
        ag = A.Agent.__new__(A.Agent)
        ag.cfg = dict(mem_floor_gib=16.0, oom_batch_max=1)
        ag.oom_last = 0.0
        ag.mem = {gpu_pid: 40.0, cpu_pid: 12.0}
        ag.jobs = {
            'gpu-job~1': dict(attempt='gpu-job~1', name='gpu-job', slot='gpu-cluster/0', gpu='0',
                              pid=gpu_pid, filler=False, t0=self.now - 100, ckpt_ts=0, est_s=3600),
            'cpu-job~1': dict(attempt='cpu-job~1', name='cpu-job', slot='gpu-cluster/cpu', gpu=None,
                              pid=cpu_pid, filler=False, t0=self.now - 500, ckpt_ts=0, est_s=3600),
        }
        for job in ag.jobs.values():
            ag._record_job_start_ticks(job, job['pid'])
        killed = []
        with unittest.mock.patch.object(A, 'effective_available_gib', return_value=(4.0, 128.0)), \
             unittest.mock.patch('os.killpg', side_effect=lambda pid, sig: killed.append((pid, sig))), \
             unittest.mock.patch.object(ag, 'save_job'), \
             unittest.mock.patch.object(ag, 'emit'):
            ag.memory_protect(self.now)
        # Even if GPU job uses 40G and CPU job only 12G (and ran longer), sacrifice CPU job first to protect GPU job
        self.assertEqual(killed, [(cpu_pid, signal.SIGTERM)])

    def test_pin_soften_rules_and_strict_pins_preserved(self):
        # 1. debug_single_host: first 2 short jobs per family in 24h keep hard pin; 3rd and long jobs auto-soften
        t1 = submit(self.hub, 'dbg-f0', self.now, gpu_gib=8, pools=['pool:a'], est_s=1800, pin_reason='debug_single_host: repro 1')
        t2 = submit(self.hub, 'dbg-f1', self.now, gpu_gib=8, pools=['pool:a'], est_s=1800, pin_reason='debug_single_host: repro 2')
        t3 = submit(self.hub, 'dbg-f2', self.now, gpu_gib=8, pools=['pool:a'], est_s=1800, pin_reason='debug_single_host: repro 3')
        t_long = submit(self.hub, 'dbglong-f0', self.now, gpu_gib=8, pools=['pool:a'], est_s=7200, pin_reason='debug_single_host: long')
        self.assertEqual(t1.pools, ['pool:a'])
        self.assertEqual(t2.pools, ['pool:a'])
        self.assertIsNone(t3.pools)
        self.assertIn('pool:a', t3.prefer)
        self.assertIsNone(t_long.pools)
        # 2. vram_physical_min: <=22G softens, >22G keeps hard pin
        tv_small = submit(self.hub, 'vsmall', self.now, gpu_gib=12, pools=['pool:a'], pin_reason='vram_physical_min: wants big card')
        tv_big = submit(self.hub, 'vbig', self.now, gpu_gib=23.5, pools=['pool:a'], pin_reason='vram_physical_min: needs >22G')
        self.assertIsNone(tv_small.pools)
        self.assertEqual(tv_big.pools, ['pool:a'])
        # 3. hw_timing_fairness: converted to fairness_group + soft preference
        tf = submit(self.hub, 'fair-s1', self.now, gpu_gib=12, pools=['pool:a'], pin_reason='hw_timing_fairness: seed compare')
        self.assertIsNone(tf.pools)
        self.assertIn('pool:a', tf.prefer)
        self.assertTrue(bool(tf.fairness_group))
        # 4. sealed_data / checkpoint_resume never soften
        ts = submit(self.hub, 'sealed-eval', self.now, gpu_gib=8, pools=['pool:a'], pin_reason='sealed_data: frozen test')
        self.assertEqual(ts.pools, ['pool:a'])
        # why() surfaces pin_softened details
        round_(self.hub, self.now)
        w = H.why(self.hub, tf.id)
        self.assertIn('pin_softened', w)

    def test_perf_family_hold_not_blindly_autoresumed(self):
        r = self.hub.op_family('slow-fam', 'hold', reason='gpu_idle_guard: idle', kind='perf')
        self.assertTrue(r['held'])
        self.assertEqual(self.hub.fam_hold['slow-fam']['kind'], 'perf')
        t = submit(self.hub, 'slow-fam-f0', self.now, gpu_gib=8)
        t.family = 'slow-fam'
        a = H.Attempt('slow-fam-f0~1', t.id, 'a', 'a/0', '0', 'done', self.now, self.now, self.now + 60, rc=0)
        self.hub.family_autoresume(t, a, self.now + 60)
        self.assertIn('slow-fam', self.hub.fam_hold, 'kind=perf hold must not auto-release on an arbitrary rc=0')

    def test_runtime_env_guards_tf32_and_colab_telemetry(self):
        import threading
        from x_sched.kernel import agent as A
        from x_sched.kernel import colab as C
        # 1. TORCH_STARTUP includes TF32 setup and subprocess CUDA-leak warnings
        self.assertIn('allow_tf32', A.TORCH_STARTUP)
        self.assertIn('XP_STRICT_FP32', A.TORCH_STARTUP)
        self.assertIn('XP_PERF_WARN', A.TORCH_STARTUP)
        # 2. job_environment injects BLAS thread cap, PASSIVE wait policy, and PYTHONPATH=$XP_WORK
        ag = A.Agent.__new__(A.Agent)
        ag.root = self.tmp
        ag.work = '/w/phd'
        ag.host = 'gpu-node-a'
        ag.cfg = dict(pool='pool:vol', cpu=16, cpu_burst=False)
        ag.hub = None
        ag.jobs = {}
        ag.gpus = {'0': dict(total_gib=80.0, tier='80g')}
        ag.gs = {}
        ag.lock = threading.Lock()
        env = ag.job_environment(dict(attempt='t~1', task='t', name='t', slot='gpu-node-a/0', gpu='0', gpu_gib=12, cpu=4))
        self.assertEqual(env['OPENBLAS_NUM_THREADS'], '4')
        self.assertEqual(env['OMP_WAIT_POLICY'], 'PASSIVE')
        self.assertEqual(env['TOKENIZERS_PARALLELISM'], 'false')
        self.assertIn('/w/phd', env['PYTHONPATH'].split(':'))
        # 3. colab.write_gpu_status writes readings + agent._gpu_basic reads telemetry_statusfile without affecting acquirable
        from pathlib import Path
        st_path = os.path.join(self.tmp, 'gpu-status.json')
        old_state = C.STATE
        try:
            C.STATE = Path(self.tmp)
            C.write_gpu_status({'0': dict(stage='up', gpu='L4')}, hb_idx='0',
                               hb=dict(util_pct=74.0, memory_used_gib=6.0, total_memory_gib=22.5))
        finally:
            C.STATE = old_state
        ag.cfg['telemetry_statusfile'] = st_path
        ag.cfg['gpu_source'] = ''
        gpus, _ = ag._gpu_basic()
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0]['i'], '0')
        self.assertAlmostEqual(gpus[0]['util'], 74.0, places=1)
        self.assertAlmostEqual(gpus[0]['used'], 6144.0, places=1)
        self.assertEqual(gpus[0]['name'], 'Colab-L4')

    def test_xctl_perf_kit_autoship_and_receipt_builder(self):
        import unittest.mock
        from x_sched.kernel import xctl
        # 1. When script imports perf_kit, ship_code automatically bundles x_sched/perf_kit
        pk_dir = os.path.join(self.tmp, 'tools', 'perf_kit')
        os.makedirs(pk_dir, exist_ok=True)
        open(os.path.join(pk_dir, '__init__.py'), 'w').write('X = 1\n')
        os.makedirs(os.path.join(self.tmp, 'exp'), exist_ok=True)
        open(os.path.join(self.tmp, 'exp', 'train.py'), 'w').write('from x_sched.perf_kit import X\n')
        specs = [dict(name='t-pk', script='#!/usr/bin/env bash\npython3 exp/train.py\n', header={})]
        posted = []
        with unittest.mock.patch.object(xctl, 'post', side_effect=lambda p, o, *a: posted.append((p, o)) or {'ok': True}):
            xctl.ship_code(specs, root=self.tmp)
        self.assertIn('tools/perf_kit', specs[0]['header']['code'])
        self.assertEqual(len(posted), 1)
        # 2. Fields emitted by build_receipt_text satisfy perf_gate parser rules
        doc = dict(
            task=dict(id='sm-probe-1', req=dict(vram=16.0, cpu=8.0)),
            attempts=[dict(id='sm-probe-1~1', slot='gpu-node-a/0', state='done', started_ts=1000.0, finished_ts=1300.0,
                           samples=dict(vram=[12.4, 14.2]),
                           receipt=dict(gpu_busy_ratio=0.812, window_s=240, cpu_cores_avg=6.4, cpu_granted=8.0, rate_per_s=2.5))]
        )
        txt, meta = xctl.build_receipt_text(doc)
        self.assertEqual(meta['recommended_gpu_gib'], 17.0)
        self.assertIn('gpu_busy: 0.812', txt)
        self.assertIn('vram_peak: 14.20 GiB', txt)
        self.assertIn('cpu_util: 6.40/8', txt)
        self.assertIn('tf32: on', txt)

    def test_pure_gate_after_relaxes_dep_local_while_data_after_stays_local(self):
        # 1. Pure gate parent (preflight) runs on pool:a; downstream shards without --anywhere must not be locked to pool:a
        p_gate = submit(self.hub, 'vision-crop-preflight-01', self.now, gpu_gib=8, pools=['pool:a'],
                        pin_reason='debug_single_host: preflight')
        p_gate.state = 'done'
        self.hub.done_host[p_gate.id] = 'a'
        self.hub.db.put_task(p_gate)
        # Fill pool:a cards while leaving pool:b idle
        a_busy = submit(self.hub, 'fill-a', self.now, gpu_gib=20, pools=['pool:a'],
                        pin_reason='debug_single_host: occupy a')
        run_att(self.hub, a_busy, 'a/0', self.now)
        child_gate = submit(self.hub, 'vision-crop-shard-01', self.now + 1, gpu_gib=12, after=[p_gate.id])
        s = round_(self.hub, self.now + 2)
        decs = H.solver.solve(s, self.now + 2)
        placed = {d.task: d.slot for d in decs}
        self.assertIn(child_gate.id, placed, 'pure-gate --after child should fan out to idle pool:b')
        self.assertTrue(placed[child_gate.id].startswith('b/'))
        # 2. Real train -> eval chain (non-gate parent) retains dep_local=1 so it stays with parent outputs
        p_train = submit(self.hub, 'sm-sft-v1', self.now, gpu_gib=8, pools=['pool:a'],
                         pin_reason='checkpoint_resume: local')
        p_train.state = 'done'
        self.hub.done_host[p_train.id] = 'a'
        self.hub.db.put_task(p_train)
        child_eval = submit(self.hub, 'sm-eval-v1', self.now + 1, gpu_gib=12, after=[p_train.id])
        s2 = round_(self.hub, self.now + 3)
        decs2 = H.solver.solve(s2, self.now + 3)
        self.assertNotIn(child_eval.id, {d.task for d in decs2}, 'non-gate child should keep dep_local and not cross pools')
        # 3. Gate parent whose child explicitly reads parent output path still keeps dep_local=1
        child_gate.state = 'done'
        self.hub.db.put_task(child_gate)
        p_probe = submit(self.hub, 'sm-probe-01', self.now, gpu_gib=8, pools=['pool:a'],
                         pin_reason='debug_single_host: p', outputs=['runs/probe_cfg.json'])
        p_probe.state = 'done'
        self.hub.done_host[p_probe.id] = 'a'
        self.hub.db.put_task(p_probe)
        r3 = self.hub.op_submit([dict(
            name='sm-main-01',
            script='#!/usr/bin/env bash\npython3 run.py --cfg runs/probe_cfg.json\n',
            header=dict(gpu_gib=12, after=[p_probe.id]),
        )], self.now + 1)
        self.assertEqual(r3['accepted'], ['sm-main-01'])
        child_reads = self.hub.tasks['sm-main-01']
        s3 = round_(self.hub, self.now + 4)
        decs3 = H.solver.solve(s3, self.now + 4)
        self.assertNotIn(child_reads.id, {d.task for d in decs3}, 'child reading parent output path must retain dep_local')

    def test_agent_clears_no_bytecode_and_sets_local_pycache(self):
        import threading
        from x_sched.kernel import agent as A

        ag = A.Agent.__new__(A.Agent)
        ag.root = self.tmp
        ag.work = '/w/proj'
        ag.host = 'gpu-node-a'
        ag.cfg = dict(pool='pool:a', cpu=16, cpu_burst=False, local_tmp=self.tmp)
        ag.hub = None
        ag.jobs = {}
        ag.gpus = {'0': dict(total_gib=24.0, tier='24g')}
        ag.gs = {}
        ag.lock = threading.Lock()
        old_nb = os.environ.get('PYTHONDONTWRITEBYTECODE')
        old_pc = os.environ.get('PYTHONPYCACHEPREFIX')
        old_keep = os.environ.get('XK_KEEP_NO_BYTECODE')
        try:
            os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
            os.environ.pop('PYTHONPYCACHEPREFIX', None)
            os.environ.pop('XK_KEEP_NO_BYTECODE', None)
            env = ag.job_environment(dict(attempt='t~1', task='t', name='t', slot='gpu-node-a/0', gpu='0', gpu_gib=8, cpu=4))
            self.assertNotIn('PYTHONDONTWRITEBYTECODE', env)
            expected_pc = os.path.join(self.tmp, f'xk-pycache-{os.getuid()}')
            self.assertEqual(env.get('PYTHONPYCACHEPREFIX'), expected_pc)
            self.assertTrue(os.path.isdir(expected_pc))
            self.assertEqual(os.stat(expected_pc).st_mode & 0o777, 0o700)

            # Respect explicit opt-out via XK_KEEP_NO_BYTECODE=1
            os.environ['XK_KEEP_NO_BYTECODE'] = '1'
            env_keep = ag.job_environment(dict(attempt='t~2', task='t', name='t', slot='gpu-node-a/0', gpu='0', gpu_gib=8, cpu=4))
            self.assertEqual(env_keep.get('PYTHONDONTWRITEBYTECODE'), '1')
        finally:
            for k, v in (('PYTHONDONTWRITEBYTECODE', old_nb), ('PYTHONPYCACHEPREFIX', old_pc), ('XK_KEEP_NO_BYTECODE', old_keep)):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_perf_gate_static_antipattern_lint_and_exempt(self):
        spec = importlib.util.spec_from_file_location('x_sched.gates._perf_gate_fresh', os.path.join(SCRIPTS, 'perf_gate.py'))
        pg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pg)
        pg.GRACE_DIGEST = False

        bad_py = os.path.join(self.tmp, 'preprocess_slow.py')
        with open(bad_py, 'w', encoding='utf-8') as fh:
            fh.write(
                'stream.thread_type = "AUTO"\n'
                'arr = frame.to_ndarray(format="rgb48le")\n'
                'arr = np.rot90(arr, k=1)\n'
            )

        # 1. Script with PYTHONDONTWRITEBYTECODE=1 + referencing slow python file catches all 3 rules
        script_bad = '# kind=cpu\n# workers=4\nPYTHONDONTWRITEBYTECODE=1 python3 preprocess_slow.py\n'
        specs = [dict(name='cpu-pre', script=script_bad, header=dict(gpu_gib=0, cpu=4))]
        res = pg.check(specs, lambda _s: {}, self.tmp)
        joined = '\n'.join(res['problems'])
        self.assertIn('[no_bytecode]', joined)
        self.assertIn('[video_auto_threads]', joined)
        self.assertIn('[fullframe_rgb48_rot90]', joined)

        # 2. Commented-out lines do NOT false-trigger
        script_clean = (
            '# kind=cpu\n# workers=4\n'
            '# PYTHONDONTWRITEBYTECODE=1\n'
            'python3 -c "print(1)"\n'
        )
        res_clean = pg.check([dict(name='cpu-ok', script=script_clean, header=dict(gpu_gib=0, cpu=4))], lambda _s: {}, self.tmp)
        self.assertEqual(res_clean['problems'], [])

        # 3. # perf_lint_exempt=<reason >=4 chars> clears problems and records audit exempts
        script_ex = '# kind=cpu\n# workers=4\n# perf_lint_exempt=legacy repro check\nPYTHONDONTWRITEBYTECODE=1 python3 preprocess_slow.py\n'
        res_ex = pg.check([dict(name='cpu-ex', script=script_ex, header=dict(gpu_gib=0, cpu=4))], lambda _s: {}, self.tmp)
        self.assertEqual(res_ex['problems'], [])
        ex_keys = {k for k, _ in res_ex['exempts']}
        self.assertIn('perf_lint_exempt(no_bytecode)', ex_keys)
        self.assertIn('perf_lint_exempt(video_auto_threads)', ex_keys)
        self.assertIn('perf_lint_exempt(fullframe_rgb48_rot90)', ex_keys)

        # 4. PyAV thread_type = "FRAME" (Python 3.12 early-close GIL deadlock) is also caught
        bad_frame = os.path.join(self.tmp, 'pyav_frame_deadlock.py')
        with open(bad_frame, 'w', encoding='utf-8') as fh:
            fh.write('video_stream.thread_type = "FRAME"\n')
        res_frame = pg.check([dict(name='cpu-frame', script='# kind=cpu\n# workers=2\npython3 pyav_frame_deadlock.py\n',
                                   header=dict(gpu_gib=0, cpu=2))], lambda _s: {}, self.tmp)
        self.assertIn('[video_auto_threads]', '\n'.join(res_frame['problems']))

    def test_view_transient_gproc_lag_no_gray_flash_and_rounding_clamp(self):
        import unittest.mock
        from x_sched.kernel import view as V

        now = 2000.0
        cfg = {'machines': {
            'shared-a': {'label': 'SharedA', 'allowed_gpus': [0, 1, 2, 3], 'own_whole': False},
            'solo-b': {'label': 'SoloB', 'allowed_gpus': [0], 'own_whole': True},
        }}
        snap = {
            'hosts': {'shared-a': {'last': now - 1}, 'solo-b': {'last': now - 1}},
            'slots': {
                'shared-a/0': {'host': 'shared-a', 'index': '0', 'vram': 80.0, 'state': 'up', 'tier': '80g'},
                'shared-a/1': {'host': 'shared-a', 'index': '1', 'vram': 80.0, 'state': 'up', 'tier': '80g'},
                'shared-a/2': {'host': 'shared-a', 'index': '2', 'vram': 80.0, 'state': 'up', 'tier': '80g'},
                'shared-a/3': {'host': 'shared-a', 'index': '3', 'vram': 80.0, 'state': 'up', 'tier': '80g'},
                'solo-b/0': {'host': 'solo-b', 'index': '0', 'vram': 24.0, 'state': 'up', 'tier': '24g'},
            },
            'tasks': {
                'j-solo': {'line': 'sm', 'gpu_gib': 16.0, 'cpu': 4},
                'j-shared-us': {'line': 'vision', 'gpu_gib': 12.0, 'cpu': 4},
                'j-shared-steady': {'line': 'bench', 'gpu_gib': 8.0, 'cpu': 4},
            },
            'attempts': {
                'a0': {'id': 'a0', 'task': 'j-solo', 'host': 'shared-a', 'slot': 'shared-a/0', 'state': 'running', 'booked': {'vram': 16.0}},
                'a1': {'id': 'a1', 'task': 'j-shared-us', 'host': 'shared-a', 'slot': 'shared-a/1', 'state': 'running', 'booked': {'vram': 12.0}},
                'a2': {'id': 'a2', 'task': 'j-shared-steady', 'host': 'shared-a', 'slot': 'shared-a/2', 'state': 'running', 'booked': {'vram': 8.0}},
            },
        }
        tele = {'hosts': {
            'shared-a': {
                'ts': now - 1, 'recv': now - 1,
                'gpus': [
                    {'i': '0', 'used': 20 * 1024, 'total': 80 * 1024, 'util': 80},
                    {'i': '1', 'used': 21 * 1024, 'total': 80 * 1024, 'util': 75},
                    {'i': '2', 'used': 38 * 1024, 'total': 80 * 1024, 'util': 90},
                    {'i': '3', 'used': 15 * 1024, 'total': 80 * 1024, 'util': 50},
                ],
                'gproc': {
                    '0': {'exact': True, 'own_mib': 0.0, 'other_mib': 0.0, 'jobs_mib': {}},
                    '1': {'exact': True, 'own_mib': 0.0, 'other_mib': 10 * 1024.0, 'jobs_mib': {}},
                    '2': {'exact': True, 'own_mib': 8 * 1024.0, 'other_mib': 10 * 1024.0, 'jobs_mib': {}},
                    '3': {'exact': True, 'own_mib': 0.0, 'other_mib': 0.0, 'jobs_mib': {}},
                },
            },
            'solo-b': {
                'ts': now - 1, 'recv': now - 1,
                'gpus': [{'i': '0', 'used': 60267, 'total': 81920, 'util': 50}],
                'gproc': {},
            },
        }}
        with unittest.mock.patch.object(V, 'fetch', return_value=(snap, tele, None)):
            ms = V.machines(cfg, {}, now=now)
            rows = V.frame_rows(cfg, {}, now=now, machines_=ms)
        by_i = {g['i']: g for g in rows['shared-a']['gpus']}
        self.assertAlmostEqual(by_i['0']['own'], 20.0, places=2)
        self.assertEqual(by_i['0']['other'], 0.0)
        self.assertAlmostEqual(by_i['1']['own'], 11.0, places=2)
        self.assertAlmostEqual(by_i['1']['other'], 10.0, places=2)
        self.assertAlmostEqual(by_i['2']['own'], 8.0, places=2)
        self.assertAlmostEqual(by_i['2']['other'], 30.0, places=2)
        self.assertEqual(by_i['3']['own'], 0.0)
        self.assertAlmostEqual(by_i['3']['other'], 15.0, places=2)
        self.assertEqual(rows['solo-b']['gpus'][0]['other'], 0.0)
        self.assertNotIn('other', by_i['0']['own_by_line'])

    def test_elastic_burst_uses_jobs_mib_without_false_other_while_rogue_still_caught(self):
        from x_sched.kernel import view as V
        now = 1_700_000_000.0
        cfg = {'machines': {'shared-q': {'host': 'shared-q', 'own_whole': False, 'allowed_gpus': ['1', '2']}}}
        snap = {
            'tasks': {'alpha-smoke': {'gpu_gib': 10.0, 'line': 'alpha', 'cpu': 4}},
            'attempts': {'a1': {'id': 'a1', 'task': 'alpha-smoke', 'host': 'shared-q', 'slot': 'shared-q/1',
                                'state': 'running', 'started_ts': now - 60, 'booked': {'vram': 10.0}}},
            'slots': {
                'shared-q/1': {'host': 'shared-q', 'index': '1', 'vram': 22.0, 'state': 'up'},
                'shared-q/2': {'host': 'shared-q', 'index': '2', 'vram': 22.0, 'state': 'up'},
            },
            'hosts': {'shared-q': {'last': now - 1, 'paused': False}},
            'quotas': {},
            'throughput': [],
        }
        tele = {'hosts': {'shared-q': {
            'ts': now - 1, 'recv': now - 1,
            'gpus': [
                {'i': '1', 'used': 15.16 * 1024, 'total': 24 * 1024, 'util': 80},
                {'i': '2', 'used': 10.5 * 1024, 'total': 24 * 1024, 'util': 60},
            ],
            'gproc': {
                '1': {'exact': True, 'own_mib': 15.16 * 1024, 'other_mib': 0.0, 'jobs_mib': {'alpha-smoke': 15.16 * 1024}},
                '2': {'exact': True, 'own_mib': 10.5 * 1024, 'other_mib': 0.0, 'jobs_mib': {}},
            },
        }}}
        with unittest.mock.patch.object(V, 'fetch', return_value=(snap, tele, None)):
            rows = V.frame_rows(cfg, {}, now=now)
        g1, g2 = rows['shared-q']['gpus']
        self.assertAlmostEqual(g1['own_by_line'].get('alpha', 0.0), 15.16, places=2)
        self.assertNotIn('other', g1['own_by_line'])
        self.assertAlmostEqual(g2['own_by_line'].get('other', 0.0), 10.5, places=2)


if __name__ == '__main__':
    unittest.main()
