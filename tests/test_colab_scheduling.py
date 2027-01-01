"""Which jobs run on Colab."""
import dataclasses
import json
import os
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from support.agents import bare_agent
from support.home import new_folder
from support.hubs import HubCase, new_cloud_hub, new_hub, run_att, submit

from x_sched.kernel import solver, solver_plugins
from x_sched.kernel.schema import Artifact, Attempt, HostV, Req, RunV, Slot, SlotV, Snapshot, Task, TaskV
from x_sched.kernel.solver_plugins import DEFAULT_PROVIDER_PLUGINS, ColabProviderPlugin, Filter, SolverProviderPlugin, build_filter_pipeline
from x_sched.providers import COLAB_POOL, ColabProvider

NOW = 1_760_000_000.0


class LocalFirstTests(unittest.TestCase):
    def snapshot(self, *, local_ready=True, inflight=False, colab_state='acquirable',
                 local_paused=False, running=(), local_vram=80):
        hosts = {
            'local': HostV('local', 'pool:local', 128, 1024, paused=local_paused),
            'colab': HostV('colab', 'pool:drive', 128, 1024, caps=frozenset({'colab'})),
        }
        task = TaskV('portable', 'review', 5, Req(18, .2, 4, 16), 1000,
                     requires_cap=frozenset({'colab'}), artifacts_in=('bundle',),
                     est_s=600, resumable=True, kind='eval')
        replicas = {'pool:drive', 'pool:local'} if local_ready else {'pool:drive'}
        return Snapshot(
            slots=(SlotV('local/0', 'local', '0', 'h200', local_vram, 'up'),
                   SlotV('colab/0', 'colab', '0', 'a100', 80, colab_state, 1, 150)),
            hosts=hosts, tasks=(task,), running=running,
            artifacts={'bundle': (2_000_000_000, 'normal', None, True)},
            replicas={'bundle': frozenset(replicas)},
            staging=frozenset({('bundle', 'pool:local')}) if inflight else frozenset(),
            params=dict(colab_burn=True, colab_open_a100=True, allow_stage=True, bw=1_000_000),
        )

    def decisions(self, snapshot, scoring):
        return [(d.kind, d.slot) for d in solver.solve(snapshot, 1000, scoring=scoring)]

    def test_local_pending_transfer_does_not_suppress_colab_acquisition(self):
        for scoring in ('legacy', 'cost'):
            for inflight in (False, True):
                with self.subTest(scoring=scoring, inflight=inflight):
                    s = self.snapshot(local_ready=False, inflight=inflight)
                    self.assertEqual(self.decisions(s, scoring), [('acquire', 'colab/0')])

    def test_ready_local_preempts_booting_and_acquirable_colab(self):
        for scoring in ('legacy', 'cost'):
            for state in ('booting', 'acquirable'):
                with self.subTest(scoring=scoring, state=state):
                    self.assertEqual(self.decisions(self.snapshot(colab_state=state), scoring),
                                     [('run', 'local/0')])

    def test_packable_ready_local_preempts_booting_colab(self):
        run = RunV('other~1', 'other', 'local/0', 'local', 'other', 5,
                   Req(5, .1, 4, 16), 100, est_s=3600, kind='eval')
        for scoring in ('legacy', 'cost'):
            with self.subTest(scoring=scoring):
                self.assertEqual(self.decisions(self.snapshot(colab_state='booting', running=(run,)), scoring),
                                 [('run', 'local/0')])

    def test_local_pause_and_physical_vram_limits_are_preserved(self):
        for scoring in ('legacy', 'cost'):
            for kw in (dict(local_paused=True), dict(local_vram=10)):
                with self.subTest(scoring=scoring, kw=kw):
                    self.assertEqual(self.decisions(self.snapshot(**kw), scoring), [('acquire', 'colab/0')])

    def test_ready_colab_retains_burn_priority(self):
        for scoring in ('legacy', 'cost'):
            with self.subTest(scoring=scoring):
                self.assertEqual(self.decisions(self.snapshot(colab_state='up'), scoring), [('run', 'colab/0')])

    def test_host_iteration_order_does_not_change_ready_local_preference(self):
        s = self.snapshot(colab_state='booting')
        for scoring in ('legacy', 'cost'):
            for hosts in (s.hosts, dict(reversed(list(s.hosts.items())))):
                with self.subTest(scoring=scoring, order=tuple(hosts)):
                    self.assertEqual(self.decisions(dataclasses.replace(s, hosts=hosts), scoring),
                                     [('run', 'local/0')])


class ExpiringUnitsTests(unittest.TestCase):
    def test_colab_auto_formal_job_prefers_colab_under_burn_even_with_moderate_urgency(self):
        now = 1_800_000_000.0
        hosts = {
            "local-a": HostV("local-a", "pool:a", 64.0, 256.0, False, frozenset()),
            "colab": HostV("colab", "pool:drive", 30.0, 0.0, False, frozenset({"colab"})),
        }
        slots = (
            SlotV("local-a/0", "local-a", "0", "24g", 24.0, "up", 0.0, 0.0, "", None, 60.0),
            SlotV("colab/2", "colab", "2", "a100", 38.0, "acquirable", 3.5, 150.0, "", None, 60.0),
        )
        t_auto = TaskV(
            id="portable-eval", line="vision", priority=5,
            req=Req(18.0, 0.5, 4.0, 16.0), submit_ts=now - 30.0,
            pools=None, privacy_tier="normal",
            requires_cap=frozenset({solver_plugins.COLAB_CAP, solver_plugins.COLAB_AUTO}),
            est_s=3600.0, kind="eval", family="portable-eval",
        )
        # 1) When local-a/0 is idle (state=='up') and Colab is only acquirable/booting,
        #    idle local GPU immediately takes the task instead of deferring on Colab boot.
        snap = Snapshot(
            slots=slots, hosts=hosts, tasks=(t_auto,), running=(),
            tier_speed={"24g": 0.85, "a100": 0.65},
            params=dict(colab_burn=True, colab_open_a100=True, colab_urgency=0.22, colab_score_mult=0.55),
        )
        decs = solver.solve(snap, now)
        self.assertEqual([(d.kind, d.slot) for d in decs], [("run", "local-a/0")])

        # 2) When Colab slot is already `up`, burn mode routes non-filler portable tasks to Colab first.
        slots_up = (
            slots[0],
            SlotV(id="colab/2", host="colab", index="2", tier="a100", vram=38.0,
                  state="up", acquire_cost=3.5, boot_s=0.0, quota_group="", idle_since=None, release_idle_s=60.0),
        )
        snap_up = Snapshot(
            slots=slots_up, hosts=hosts, tasks=(t_auto,), running=(),
            tier_speed={"24g": 0.85, "a100": 0.65},
            params=dict(colab_burn=True, colab_open_a100=True, colab_urgency=0.22, colab_score_mult=0.55),
        )
        self.assertEqual([(d.kind, d.slot) for d in solver.solve(snap_up, now)], [("run", "colab/2")])

        # 3) When all local slots are unavailable, burn mode immediately acquires Colab (skipping gain gate).
        snap_cold = Snapshot(
            slots=(slots[1],), hosts={"colab": hosts["colab"]}, tasks=(t_auto,), running=(),
            tier_speed={"24g": 0.85, "a100": 0.65},
            params=dict(colab_burn=True, colab_open_a100=True, colab_urgency=0.22, colab_score_mult=0.55),
        )
        self.assertEqual([(d.kind, d.slot) for d in solver.solve(snap_cold, now)], [("acquire", "colab/2")])

        # 4) Filler job still prefers idle local GPU even against an up Colab slot
        t_filler = TaskV(
            id="bg-filler", line="vision", priority=9,
            req=Req(18.0, 0.5, 4.0, 16.0), submit_ts=now - 30.0,
            pools=None, privacy_tier="normal", filler=True,
            requires_cap=frozenset({solver_plugins.COLAB_CAP, solver_plugins.COLAB_AUTO}),
            est_s=3600.0, kind="eval", family="bg-filler",
        )
        snap_f = Snapshot(
            slots=slots_up, hosts=hosts, tasks=(t_filler,), running=(),
            tier_speed={"24g": 0.85, "a100": 0.65},
            params=dict(colab_burn=True, colab_open_a100=True, colab_urgency=0.22, colab_score_mult=0.55),
        )
        decs_f = solver.solve(snap_f, now)
        self.assertEqual([(d.kind, d.slot) for d in decs_f], [("run", "local-a/0")])


def _slot(host, idx, vram, tier='t1'):
    return SlotV(id=f'{host}/{idx}', host=host, index=idx, tier=tier, vram=vram)


def _host(host, pool=None, cpu=32.0, ram=128.0, caps=()):
    return HostV(host, pool or f'pool:{host}', cpu, ram, False, frozenset(caps))


def _run(rid, tid, slot, host, vram=20.0, cpu=4.0, kind='eval'):
    return RunV(rid, tid, slot, host, 'line-a', 5, Req(vram, 0.0, cpu, 16.0), 10.0, 3600.0, kind=kind)


class UnitsTests(HubCase):
    nodes, config = {'a': [80.0], 'b': [80.0], 'colab': [22.0, 38.0]}, dict(pin_soften={'enabled': True})

    def test_expiry_plan_10_day_deadline_and_colab_auto_beats_local(self):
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
        now_dt = datetime.fromtimestamp(self.now, timezone(timedelta(hours=8)))
        bal_f = os.path.join(self.td, 'bal.json')
        pol_f = os.path.join(self.td, 'pol.json')
        ses_f = os.path.join(self.td, 'ses.json')
        with open(pol_f, 'w') as f:
            json.dump({'colab': {'cu_floor': 100.0, 'exhaust_lead_days': 10.0}}, f)
        with open(ses_f, 'w') as f:
            json.dump({}, f)

        ag = bare_agent(cfg={'cu_gate': {'balance_file': bal_f, 'policy_file': pol_f, 'sessions_file': ses_f, 'rates': {'0': 1.94}}})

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


class LargeGpuTests(unittest.TestCase):
    def test_the_policy_can_open_the_large_gpu_of_colab(self):
        td = new_folder(self)
        hub = new_hub(td)
        self.addCleanup(hub.db.con.close)
        for choice in (True, False):
            hub.policy = {'colab': {'open_a100': choice}}
            self.assertEqual(bool(hub.solver_params(0.0).get('colab_open_a100')), choice)


class ProviderTests(unittest.TestCase):
    def test_expiry_plan_prepare_run_and_failure_memory(self):
        td = new_folder(self)
        hub = new_cloud_hub(td, colab_work=td)
        self.assertIsInstance(hub.colab, ColabProvider)
        self.assertIs(hub.providers.get('colab'), hub.colab)

        # 1. Expiry plan urgency from inline policy tranches

        near_exp = (datetime.fromtimestamp(NOW, timezone.utc) + timedelta(days=12)).isoformat()
        hub.policy = {
            'colab': {
                'exhaust_lead_days': 10.0,
                'tranches': [{'id': 't1', 'remaining_cu': 120.0, 'expires_at': near_exp}],
            },
        }
        plan = hub.colab.expiry_plan(hub.policy, now=NOW)
        self.assertEqual(plan, hub.colab.expiry_plan(now=NOW))
        self.assertTrue(plan['burn'])
        self.assertGreater(plan['urgency'], 0.7)
        self.assertEqual(plan['nearest_tranche'], 't1')

        # 2. prepare_run injects Colab script headers, path aliases, drive_inputs, and clears local env fields
        hub.artifacts['ds-pub'] = Artifact('ds-pub', bytes=1024, privacy_tier='normal')
        hub.replicas['ds-pub'] = {COLAB_POOL: 'sets/pub.tar.zst@pub_mount'}
        Path(os.path.join(td, 'helper.txt')).write_text('ok')
        t = Task(
            id='job-1',
            line='ml',
            priority=5,
            req=Req(12.0, 0.5, 4.0, 16.0),
            script='#!/usr/bin/env bash\n# env=py311\ncat /storage/raw/a.csv $XP_WORK/helper.txt\n',
            artifacts_in=['ds-pub'],
            family='fam-col',
            hdr={
                'env': 'py311',
                'code': ['src'],
                'code_sha': 'abc123',
                'path_aliases': {'/storage/raw': 'ds-pub'},
            },
        )
        colab_slot = Slot('cloud-colab/0', 'cloud-colab', '0', 'l4', 22.0, COLAB_POOL, 'up')
        base_cmd = {
            'cmd': 'run',
            'script': t.script,
            'needs_files': [],
            'env': 'py311',
            'env_sha': 'deadbeef',
            'env_path': '/opt/env',
            'drive_inputs': [],
        }
        prepared = hub.providers.prepare_run(t, colab_slot, dict(base_cmd))
        self.assertEqual(prepared['env'], '')
        self.assertEqual(prepared['env_sha'], '')
        self.assertEqual(prepared['env_path'], '')
        self.assertEqual((prepared['drive_inputs'], prepared['stage_paths']), (['sets/pub.tar.zst:data/pub_mount'], {'ds-pub': 'data/pub_mount'}))
        self.assertIn('helper.txt', prepared['needs_files'])
        self.assertIn('# xk_code=src', prepared['script'])
        self.assertIn('# xk_code_sha=abc123', prepared['script'])
        self.assertIn('$XP_DATA/pub_mount/a.csv', prepared['script'])

        # Local slot is untouched by ColabProvider.prepare_run
        local_slot = Slot('node-a/0', 'node-a', '0', '4090', 24.0, 'pool:a', 'up')
        local_cmd = hub.providers.prepare_run(t, local_slot, dict(base_cmd))
        self.assertEqual(local_cmd['env'], 'py311')
        self.assertEqual(local_cmd['drive_inputs'], [])

        # 3. Failure tracking + persistence + reset
        att = Attempt('job-1~1', 'job-1', 'cloud-colab', 'cloud-colab/0', '0', t.req, 'failed', NOW, rc=76, reason='stage err')
        self.assertTrue(hub.colab.stage_result(t, att, NOW))
        self.assertTrue(hub.colab.blocked('fam-col', auto=False, now=NOW + 10))
        self.assertIn('backing off', hub.colab.block_text('fam-col', now=NOW + 10))
        self.assertTrue(os.path.exists(hub.colab.fail_path))

        # eligible() asks hard_block() or auto_check()
        self.assertTrue(hub.colab.eligible(t, {'policy': {}, 'now': NOW + 10, 'mode': 'hard'}))
        reset_res = hub.op_family('fam-col', 'colab-reset')
        self.assertTrue(reset_res['reset'])
        self.assertFalse(hub.colab.blocked('fam-col', now=NOW + 10))


class PluginTests(unittest.TestCase):
    def test_colab_provider_plugin_decoupled_and_custom_plugin_supported(self):
        ch = HostV('cloud-colab', COLAB_POOL, 24.0, 64.0, False, frozenset({'colab'}), frozenset({COLAB_POOL}))
        lh = HostV('gpu-node-a', 'pool:a', 32.0, 128.0, False, frozenset(), frozenset({'pool:a'}))
        c_slot = SlotV('cloud-colab/0', 'cloud-colab', '0', 'a100', 38.0, 'acquirable', 1.0, 90.0, 'colab')
        l_slot = SlotV('gpu-node-a/0', 'gpu-node-a', '0', '24g', 24.0, 'up')

        # Task WITHOUT requires_cap=colab: blocked on pool:drive when ColabProviderPlugin is active (default),
        # but accepted when provider_plugins=() disables Colab-specific gates.
        t_plain = TaskV('j-plain', 'ml', 5, Req(12.0, 0.5, 4.0, 16.0), NOW, False, False, True, '', None, frozenset(), frozenset(), (), 600.0)
        s_only_colab = Snapshot((c_slot,), {'cloud-colab': ch}, (t_plain,), (), {'colab': 2}, {}, {}, {}, frozenset(), {}, {}, {})

        self.assertEqual(solver.solve(s_only_colab, NOW), [])
        ex_default = solver.explain(s_only_colab, 'j-plain', NOW)['hosts'][0]
        self.assertIn('requires_cap=colab', ex_default['reason'])

        decs_no_plugins = solver.solve(s_only_colab, NOW, provider_plugins=())
        self.assertEqual([(d.kind, d.slot) for d in decs_no_plugins], [('acquire', 'cloud-colab/0')])
        ex_no_plugins = solver.explain(s_only_colab, 'j-plain', NOW, provider_plugins=())['hosts'][0]
        self.assertEqual(ex_no_plugins['reason'], '')
        self.assertIn('cloud-colab/0: fits now', ex_no_plugins['slots'])

        # Pipeline builder omits Colab filters when ColabProviderPlugin is not registered.
        sh_core, dh_core, sf_core = build_filter_pipeline(())
        core_names = {f.name for f in sh_core + dh_core + sf_core}
        self.assertFalse(any(n.startswith('colab_') for n in core_names))
        sh_def, dh_def, sf_def = build_filter_pipeline(DEFAULT_PROVIDER_PLUGINS)
        def_names = {f.name for f in sh_def + dh_def + sf_def}
        self.assertTrue({'colab_cap', 'colab_task_guard', 'colab_a100_gate', 'colab_boot_limit', 'colab_gain'} <= def_names)
        self.assertIsInstance(DEFAULT_PROVIDER_PLUGINS[0], ColabProviderPlugin)

        # Custom SolverProviderPlugin: adds a pool-specific slot gate & score preference cleanly.
        class RunPodSolverPlugin(SolverProviderPlugin):
            name = 'runpod'
            pools = frozenset({'pool:runpod'})
            slot_filters = (
                Filter(
                    'runpod_min_vram',
                    lambda rnd, task, ctx: 'runpod requires >= 16 GiB' if ctx.host.pool == 'pool:runpod' and task.req.vram < 16.0 else None,
                ),
            )

            def score_adjust(self, rnd, task, ctx, score):
                return score * 0.1

        rp_h = HostV('rp-0', 'pool:runpod', 32.0, 128.0, False, frozenset(), frozenset({'pool:runpod'}))
        rp_sl = SlotV('rp-0/0', 'rp-0', '0', '80g', 80.0, 'up')
        t_small = TaskV('t-sm', 'ml', 5, Req(8.0, 0.5, 4.0, 16.0), NOW, False, False, True, '', None, frozenset(), frozenset(), (), 600.0)
        t_big = TaskV('t-bg', 'ml', 5, Req(20.0, 0.5, 4.0, 16.0), NOW, False, False, True, '', None, frozenset(), frozenset(), (), 600.0)
        plugins = DEFAULT_PROVIDER_PLUGINS + (RunPodSolverPlugin(),)

        s_sm = Snapshot((l_slot, rp_sl), {'gpu-node-a': lh, 'rp-0': rp_h}, (t_small,), (), {}, {}, {}, {}, frozenset(), {}, {}, {})
        self.assertEqual([d.slot for d in solver.solve(s_sm, NOW, provider_plugins=plugins)], ['gpu-node-a/0'])
        ex_sm = {r['host']: r for r in solver.explain(s_sm, 't-sm', NOW, provider_plugins=plugins)['hosts']}
        self.assertIn('runpod requires >= 16 GiB', ex_sm['rp-0']['slots'][0])

        s_bg = Snapshot((l_slot, rp_sl), {'gpu-node-a': lh, 'rp-0': rp_h}, (t_big,), (), {}, {}, {}, {}, frozenset(), {}, {}, {})
        self.assertEqual([d.slot for d in solver.solve(s_bg, NOW, provider_plugins=plugins)], ['rp-0/0'])


class SmokeTests(HubCase):
    def test_colab_require_local_smoke_and_rc42_backoff(self):
        # Register colab slot and policy
        self.hub.slots['colab/0'] = Slot('colab/0', 'colab', '0', 'l4', 22.0, 'pool:drive', 'acquirable')
        self.hub.pool_of['colab'] = 'pool:drive'
        cp = {'enabled': True, 'auto': True, 'require_local_smoke': True}
        t = submit(self.hub, 'freshfam-f0', self.now, gpu_gib=8, cpu=4)
        why1 = self.hub.colab.auto_check(t, None, t.req, cp, 22.0, (), self.now)
        self.assertIn('require_local_smoke', why1)
        # Once one member finishes locally, smoke gate clears
        a_ok = run_att(self.hub, t, 'a/0', self.now - 120, receipt=dict(vram_peak_gib=5.0, cpu_cores_avg=1.0))
        self.hub.end_attempt(a_ok, 0, self.now - 60, '')
        self.assertTrue(self.hub.fam_has_success(t.family))
        # rc=42 on Colab triggers stage/env backoff
        t2 = submit(self.hub, 'freshfam-f1', self.now, gpu_gib=8, cpu=4)
        a_col = run_att(self.hub, t2, 'colab/0', self.now - 30)
        a_col.state, a_col.rc, a_col.reason = 'failed', 42, 'rc=42'
        self.assertTrue(self.hub.colab.stage_result(t2, a_col, self.now))
        self.assertTrue(self.hub.colab.blocked(t2.family, auto=False, now=self.now))


class CodeTests(unittest.TestCase):
    def test_colab_auto_allows_xp_work_reads_covered_by_code_snapshot(self):
        td = new_folder(self)
        prov = ColabProvider.__new__(ColabProvider)
        prov._hub = SimpleNamespace(
            cfg={'work_dir': td, 'colab_work': td, 'colab': {'enabled': True, 'auto': True}},
            policy={},
            artifacts={},
            replicas={},
            pool_of={},
            no_privacy_rules=lambda: True,
            privacy_hard_exclude=lambda: (),
            is_hard_excluded_task=lambda t: False,
            is_hard_excluded_artifact=lambda x, a=None: False,
            is_hard_excluded_text=lambda s: False,
            is_portable=lambda t: True,
            work_inputs=lambda t: (),
            stageable=lambda x, a: True,
            fam_has_success=lambda fam: True,
            relay=SimpleNamespace(reachable=lambda p: True),
        )
        prov._static = {}
        prov._pkg = {}
        prov.fail = {}
        prov.expiry_plan = lambda policy=None, now=None: {'urgency': 1.0}
        prov.hard_block = lambda t, cp, now=None: ''
        prov.red_patterns = lambda: ()
        rq = SimpleNamespace(vram=16.0, gpus=1)
        t = SimpleNamespace(
            id='t-code-snap',
            line='line-a',
            family='t-code-snap',
            requires_cap=[],
            artifacts_in=[],
            exclusive=False,
            items=[],
            privacy_tier='normal',
            req=rq,
            hdr={'code': ['topics/demo/fast_train'], 'code_sha': 'abc123'},
            script='#!/usr/bin/env bash\npython3 "$XP_WORK/topics/demo/fast_train/run.py"\n',
        )
        # Outside hdr['code'], missing file on hub-host still blocks colab_auto.
        t_outside = SimpleNamespace(**dict(t.__dict__, id='t-outside', hdr={'code': ['topics/demo/other'], 'code_sha': 'abc123'}))
        blk = prov.auto_check(t_outside, None, rq, {'enabled': True, 'auto': True}, 38.0)
        self.assertIn('missing on hub-host', blk)
        # Covered by hdr['code'] with code_sha present, colab_auto allows it and colab_needs skips it.
        self.assertEqual(prov.auto_check(t, None, rq, {'enabled': True, 'auto': True}, 38.0), '')
        self.assertEqual(prov.needs(t, existing=False), [])
