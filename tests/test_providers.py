"""Tests for the Provider plugin interface (Colab/Shell), Hub subsystem decomposition,
and ColabProviderPlugin decoupling in the solver pipeline.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from x_sched.kernel import hub as H
from x_sched.kernel import solver
from x_sched.kernel.hub_breaker import FamilyBreaker
from x_sched.kernel.hub_drive import DriveLeaseCoordinator
from x_sched.kernel.schema import Artifact, Attempt, Decision, HostV, Req, RunV, Slot, SlotV, Snapshot, Task, TaskV
from x_sched.kernel.solver_plugins import (
    COLAB_CAP,
    ColabProviderPlugin,
    DEFAULT_PROVIDER_PLUGINS,
    Filter,
    SolverProviderPlugin,
    build_filter_pipeline,
)
from x_sched.providers import (
    COLAB_POOL,
    ColabProvider,
    Provider,
    ProviderRegistry,
    ShellProvider,
    build_shell_providers,
)


NOW = 1_760_000_000.0


def _make_hub(td: str, extra_cfg: dict | None = None) -> H.Hub:
    key_path = os.path.join(td, 'admin.key')
    Path(key_path).write_bytes(b'test-admin-secret')
    cfg = {
        'db': os.path.join(td, 'hub.db'),
        'keys': {'admin': key_path},
        'admins': ['admin'],
        'pools_of_host': {'node-a': 'pool:a', 'cloud-colab': COLAB_POOL},
    }
    if extra_cfg:
        cfg.update(extra_cfg)
    return H.Hub(cfg, base=td)


class ProviderRegistryTests(unittest.TestCase):
    def test_register_lookup_priority_and_prepare_run_chaining(self):
        class GenericProvider(Provider):
            name = 'generic'
            pool = ''

            def matches_slot(self, slot):
                return True

            def prepare_run(self, task, slot, cmd):
                cmd['trace'] = list(cmd.get('trace', [])) + ['generic']
                return cmd

        class RunPodProvider(Provider):
            name = 'runpod'
            pool = 'pool:runpod'

            def prepare_run(self, task, slot, cmd):
                cmd['trace'] = list(cmd.get('trace', [])) + ['runpod']
                cmd['provider_tag'] = 'runpod-v1'
                return cmd

        reg = ProviderRegistry()
        gen = GenericProvider()
        rp = RunPodProvider()
        reg.register(gen)
        reg.register(rp)

        self.assertIn('runpod', reg)
        self.assertEqual(len(reg), 2)
        self.assertEqual(reg.names(), ('generic', 'runpod'))
        self.assertEqual(reg.for_pool('pool:runpod'), [rp])
        self.assertEqual(reg.for_pool('pool:missing'), [])

        with self.assertRaises(ValueError):
            reg.register(rp, replace=False)

        slot_rp = Slot('rp-0/0', 'rp-0', '0', 'h100', 80.0, 'pool:runpod', 'acquirable')
        slot_other = Slot('node-a/0', 'node-a', '0', '4090', 24.0, 'pool:a', 'up')

        # Exact pool match beats generic provider even though generic was registered first.
        self.assertIs(reg.for_slot(slot_rp), rp)
        self.assertIs(reg.for_slot(slot_other), gen)

        cmd = reg.prepare_run(None, slot_rp, {'cmd': 'run'})
        self.assertEqual(cmd['trace'], ['runpod', 'generic'])
        self.assertEqual(cmd['provider_tag'], 'runpod-v1')

        # Default base Provider acquire/release return structured failure dicts.
        self.assertFalse(rp.acquire(slot_rp)['ok'])
        self.assertFalse(rp.release(slot_rp)['ok'])

        self.assertIs(reg.unregister('runpod'), rp)
        self.assertIsNone(reg.get('runpod'))


class ShellProviderTests(unittest.TestCase):
    def test_mock_acquire_and_release_from_booking_virtual_slots_and_providers_cfg(self):
        with tempfile.TemporaryDirectory() as td:
            log_file = os.path.join(td, 'events.log')
            py = sys.executable
            acq_tmpl = f'{py} -c "import sys; open({log_file!r}, \'a\').write(\'ACQ {{host}} {{index}} {{pool}}\\n\'); print(\'booted {{slot}}\')"'
            rel_tmpl = f'{py} -c "import sys; open({log_file!r}, \'a\').write(\'REL {{host}} {{index}} {{pool}}\\n\'); print(\'released {{slot}}\')"'

            cfg = {
                'providers': {
                    'runpod': {
                        'type': 'shell',
                        'pool': 'pool:runpod',
                        'acquire_cmd': acq_tmpl,
                        'release_cmd': rel_tmpl,
                    },
                    'slurm-gpu': {
                        'type': 'shell',
                        'pool': 'pool:slurm',
                        'acquire_cmd': f'{py} -c "import sys; print(\'quota full\'); sys.exit(2)"',
                        'release_cmd': f'{py} -c "print(\'ok\')"',
                    },
                },
                'booking': {
                    'lambda-0': {
                        'acquire_cmd': acq_tmpl,
                        'release_cmd': rel_tmpl,
                    },
                },
                'virtual_slots': [
                    {
                        'host': 'vnode',
                        'index': '0',
                        'pool': 'pool:virt',
                        'acquire_cmd': acq_tmpl,
                        'release_cmd': rel_tmpl,
                    },
                ],
            }

            provs = build_shell_providers(cfg)
            reg = ProviderRegistry(provs)
            self.assertIn('runpod', reg)
            self.assertIn('slurm-gpu', reg)
            self.assertIn('shell', reg)

            rp_slot = Slot('rp-a/0', 'rp-a', '0', 'a100', 80.0, 'pool:runpod', 'acquirable', quota_group='rp')
            lam_slot = Slot('lambda-0/1', 'lambda-0', '1', 'h100', 80.0, 'pool:lambda', 'acquirable', quota_group='lam')
            v_slot = Slot('vnode/0', 'vnode', '0', 'l4', 22.0, 'pool:virt', 'acquirable')
            slurm_slot = Slot('slurm-0/0', 'slurm-0', '0', 'a100', 80.0, 'pool:slurm', 'acquirable', quota_group='slurm')

            self.assertEqual(reg.for_slot(rp_slot).name, 'runpod')
            self.assertEqual(reg.for_slot(lam_slot).name, 'shell')
            self.assertEqual(reg.for_slot(v_slot).name, 'shell')
            self.assertEqual(reg.for_slot(slurm_slot).name, 'slurm-gpu')

            r1 = reg.for_slot(rp_slot).acquire(rp_slot)
            self.assertTrue(r1['ok'])
            self.assertEqual(r1['rc'], 0)
            self.assertIn('booted rp-a/0', r1['out'])

            r2 = reg.for_slot(lam_slot).release(lam_slot)
            self.assertTrue(r2['ok'])
            self.assertIn('released lambda-0/1', r2['out'])

            r3 = reg.for_slot(v_slot).acquire(v_slot)
            self.assertTrue(r3['ok'])

            r4 = reg.for_slot(slurm_slot).acquire(slurm_slot)
            self.assertFalse(r4['ok'])
            self.assertEqual(r4['rc'], 2)
            self.assertIn('quota full', r4['out'])

            lines = Path(log_file).read_text().splitlines()
            self.assertEqual(
                lines,
                [
                    'ACQ rp-a 0 pool:runpod',
                    'REL lambda-0 1 pool:lambda',
                    'ACQ vnode 0 pool:virt',
                ],
            )

    def test_shell_provider_timeout_and_quota_group_serialization(self):
        overlap = []
        active = 0
        mu = threading.Lock()

        def fake_runner(cmd: str, timeout: float):
            nonlocal active
            if 'slow' in cmd:
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
            with mu:
                active += 1
                overlap.append(active)
            time.sleep(0.05)
            with mu:
                active -= 1
            return 0, 'done'

        prov = ShellProvider(
            name='runpod',
            pool='pool:runpod',
            acquire_cmd='boot {slot}',
            release_cmd='stop {slot}',
            timeout_s=5.0,
            runner=fake_runner,
        )
        s0 = Slot('rp/0', 'rp', '0', 'a100', 80.0, 'pool:runpod', 'acquirable', quota_group='qg1')
        s1 = Slot('rp/1', 'rp', '1', 'a100', 80.0, 'pool:runpod', 'acquirable', quota_group='qg1')

        results = []
        t0 = threading.Thread(target=lambda: results.append(prov.acquire(s0)))
        t1 = threading.Thread(target=lambda: results.append(prov.acquire(s1)))
        t0.start()
        t1.start()
        t0.join()
        t1.join()

        self.assertEqual(len(results), 2)
        self.assertTrue(all(r['ok'] for r in results))
        self.assertEqual(max(overlap), 1, 'calls in the same quota_group must be serialized')

        tout_res = prov.run_command('slow-cmd', lock_key='t')
        self.assertFalse(tout_res['ok'])
        self.assertEqual(tout_res['rc'], -9)
        self.assertIn('timeout', tout_res['out'])

        unconfigured = ShellProvider(name='empty', pool='pool:none')
        miss = unconfigured.acquire(Slot('x/0', 'x', '0', 'a100', 80.0, 'pool:none', 'acquirable'))
        self.assertFalse(miss['ok'])
        self.assertEqual(miss['rc'], -2)

    def test_hub_dispatches_shell_provider_on_acquire_and_release(self):
        with tempfile.TemporaryDirectory() as td:
            marker = os.path.join(td, 'ran.txt')
            py = sys.executable
            hub = _make_hub(
                td,
                {
                    'providers': {
                        'runpod': {
                            'type': 'shell',
                            'pool': 'pool:runpod',
                            'acquire_cmd': f'{py} -c "open({marker!r}, \'a\').write(\'acq:{{slot}}\\n\')"',
                            'release_cmd': f'{py} -c "open({marker!r}, \'a\').write(\'rel:{{slot}}\\n\')"',
                        },
                    },
                    'virtual_slots': [
                        {'host': 'rp-0', 'index': '0', 'tier': 'a100', 'vram_gib': 80, 'pool': 'pool:runpod', 'quota_group': 'rp'},
                    ],
                },
            )
            self.assertIn('runpod', hub.providers)
            hub.apply(Decision('acquire', slot='rp-0/0', reason='demand'), NOW)
            hub.apply(Decision('release', slot='rp-0/0', reason='idle'), NOW + 10)
            deadline = time.time() + 5.0
            while time.time() < deadline:
                if os.path.exists(marker) and len(Path(marker).read_text().splitlines()) >= 2:
                    break
                time.sleep(0.05)
            lines = Path(marker).read_text().splitlines()
            self.assertEqual(sorted(lines), ['acq:rp-0/0', 'rel:rp-0/0'])


class ColabProviderTests(unittest.TestCase):
    def test_expiry_plan_prepare_run_and_failure_memory(self):
        with tempfile.TemporaryDirectory() as td:
            hub = _make_hub(td, {'colab_work': td})
            self.assertIsInstance(hub.colab, ColabProvider)
            self.assertIs(hub.providers.get('colab'), hub.colab)

            # 1. Expiry plan urgency from inline policy tranches
            from datetime import datetime, timedelta, timezone

            near_exp = (datetime.fromtimestamp(NOW, timezone.utc) + timedelta(days=12)).isoformat()
            hub.policy = {
                'colab': {
                    'exhaust_lead_days': 10.0,
                    'tranches': [{'id': 't1', 'remaining_cu': 120.0, 'expires_at': near_exp}],
                },
            }
            plan = hub.colab.expiry_plan(hub.policy, now=NOW)
            self.assertEqual(plan, hub.colab_expiry_plan(NOW))
            self.assertTrue(plan['burn'])
            self.assertGreater(plan['urgency'], 0.7)
            self.assertEqual(plan['nearest_tranche'], 't1')

            # 2. prepare_run injects Colab script headers, path aliases, drive_inputs, and clears local env fields
            hub.artifacts['ds-pub'] = Artifact('ds-pub', bytes=1024, privacy_tier='normal')
            hub.replicas['ds-pub'] = {COLAB_POOL: 'gdrive:data/pub@pub_mount'}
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
            self.assertEqual(prepared['drive_inputs'], ['gdrive:data/pub:data/pub_mount'])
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
            self.assertTrue(hub.colab.colab_stage_result(t, att, NOW))
            self.assertTrue(hub.colab_blocked('fam-col', auto=False, now=NOW + 10))
            self.assertIn('backing off', hub.colab_block_text('fam-col', now=NOW + 10))
            self.assertTrue(os.path.exists(hub.colab_fail_path))

            # Eligible() delegates to colab_hard_block / colab_auto_check
            self.assertTrue(hub.colab.eligible(t, {'policy': {}, 'now': NOW + 10, 'mode': 'hard'}))
            reset_res = hub.op_family('fam-col', 'colab-reset')
            self.assertTrue(reset_res['reset'])
            self.assertFalse(hub.colab_blocked('fam-col', now=NOW + 10))


class HubSubsystemsTests(unittest.TestCase):
    def test_drive_lease_coordinator_standalone_and_hub_composition(self):
        events = []
        dirty = []
        coord = DriveLeaseCoordinator(
            {'drive_write_max': 1, 'pools': {'pool:a': {'ssh': 'node-a'}}},
            log_fn=lambda ev, **kw: events.append((ev, kw)),
            mark_dirty=lambda: dirty.append(True),
        )
        self.assertEqual(coord.drive_write_max(), 1)
        g1 = coord.op_lease({'action': 'acquire', 'lease_id': 'l1', 'host': 'node-a', 'ttl_s': 60}, NOW)
        self.assertTrue(g1['granted'])
        g2 = coord.op_lease({'action': 'acquire', 'lease_id': 'l2', 'host': 'node-b'}, NOW + 1)
        self.assertFalse(g2['granted'])
        self.assertEqual(g2['reason'], 'slots_full')

        coord.relay_rate_limit('pool:a', '429 automated queries', now=NOW + 2, scope='host')
        self.assertIn('node-a', coord.snapshot(NOW + 3)['host_backoffs'])
        coord.op_lease({'action': 'release', 'lease_id': 'l1'}, NOW + 4)
        blocked_host = coord.op_lease({'action': 'acquire', 'lease_id': 'l3', 'host': 'node-a'}, NOW + 5)
        self.assertFalse(blocked_host['granted'])
        self.assertEqual(blocked_host['reason'], 'host_egress_backoff')
        self.assertTrue(any(e == 'DRIVE_EGRESS_BACKOFF' for e, _ in events))
        self.assertTrue(dirty)

    def test_the_same_failure_on_two_nodes_has_the_same_cause(self):
        cause = FamilyBreaker._cause
        self.assertEqual(cause('rc=1 [log: /data/a/.xkernel/agent-a/failed_logs/x~1.txt]'), cause('rc=1 [log: /data/b/.xkernel/agent-b/failed_logs/y~12.txt]'))
        self.assertEqual(cause('rc=127: /data/a/.xkernel/agent-a/scripts/x~1.sh: line 2: foo: command not found [log: /a]'),
                         cause('rc=127: /b/scripts/y~3.sh: line 41: foo: command not found [log: /b]'))
        self.assertNotEqual(cause("rc=1: KeyError: 'lr' [log: /a]"), cause("rc=1: KeyError: 'wd' [log: /a]"))
        self.assertEqual(cause("rc=2: python3: can't open file '/data/a/.xkernel/agent-a/code/x~1/train.py'"),
                         cause("rc=2: python3: can't open file '/b/agent-b/code/x~12/train.py'"))
        self.assertNotEqual(cause('rc=1 [log: /a]'), cause('rc=12 [log: /a]'))
        self.assertEqual(cause('rc=12: 3 of 40 files are missing'), 'rc=12: # of # files are missing')

    def test_family_breaker_standalone_and_hub_composition(self):
        with tempfile.TemporaryDirectory() as td:
            hold_path = os.path.join(td, 'holds.json')
            alerts = []
            breaker = FamilyBreaker(
                {'quick_breaker_n': 2, 'quick_fail_s': 120},
                hold_path,
                alert_fn=lambda msg, where='all': alerts.append((where, msg)),
            )
            t = Task(id='t1', line='ml', priority=5, req=Req(8.0, 0.5, 4.0, 16.0), script='echo hi', family='fam-b')
            a1 = Attempt('t1~1', 't1', 'node-a', 'node-a/0', '0', t.req, 'failed', NOW, started_ts=NOW, finished_ts=NOW + 10, reason='rc=1')
            a2 = Attempt('t1~2', 't1', 'node-a', 'node-a/0', '0', t.req, 'failed', NOW + 15, started_ts=NOW + 15, finished_ts=NOW + 25, reason='rc=1')
            breaker.record_failure(t, a1, NOW + 10)
            self.assertNotIn('fam-b', breaker.fam_hold)
            breaker.record_failure(t, a2, NOW + 25)
            self.assertIn('fam-b', breaker.fam_hold)
            self.assertEqual(breaker.fam_hold['fam-b']['kind'], 'quick')
            self.assertEqual(len(alerts), 1)
            self.assertTrue(os.path.exists(hold_path))

            # Post-hold success auto-resumes quick hold
            a3 = Attempt('t1~3', 't1', 'node-a', 'node-a/0', '0', t.req, 'done', NOW + 30, started_ts=NOW + 30, finished_ts=NOW + 40, rc=0)
            breaker.autoresume(t, a3, NOW + 40)
            self.assertNotIn('fam-b', breaker.fam_hold)

            # Manual hold persists and is never auto-pruned
            breaker.hold('fam-m', reason='manual', now=NOW + 50)
            self.assertEqual(breaker.prune_stale_holds({}, {}, NOW + 10000), 0)
            self.assertIn('fam-m', breaker.fam_hold)
            self.assertTrue(breaker.resume('fam-m')['resumed'])
            self.assertNotIn('fam-m', breaker.fam_hold)


class SolverProviderPluginTests(unittest.TestCase):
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


class HubDecompositionLineCountTests(unittest.TestCase):
    def test_hub_line_count_reduced_by_at_least_600_lines(self):
        hub_path = Path(__file__).resolve().parents[1] / 'x_sched' / 'kernel' / 'hub.py'
        line_count = len(hub_path.read_text(encoding='utf-8').splitlines())
        # Pre-decomposition baseline was 3,898 lines; target >= 600 lines extracted (<= 3,298 lines).
        self.assertLessEqual(line_count, 3298, f'hub.py has {line_count} lines (expected <= 3298, >= 600 lines reduced from 3898)')


if __name__ == '__main__':
    unittest.main()
