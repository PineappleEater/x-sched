"""Google Cloud: which GPU, in which zone, within which budget. Nothing here talks to Google."""
from __future__ import annotations

import datetime as dt
import types
import unittest
from unittest import mock

from x_sched.providers import (
    DryRunGcpBackend,
    FakeGcpBackend,
    GcpAccountConfig,
    GcpBudgetLedger,
    GcpGpuOffering,
    GcpLifecycleManager,
    GcpProvider,
    GcpRegionQuota,
    GcpTaskSpec,
    GcpZoneCapacity,
    build_safe_gcp_vm_spec,
    estimate_gcp_all_in_cost,
    select_gcp_candidate,
)

NOW = dt.datetime(2026, 12, 30, 12, 0, tzinfo=dt.timezone(dt.timedelta(hours=-8))).timestamp()

SPOT = GcpGpuOffering('g2-standard-4', 'nvidia-l4', 1, 24.0, 22.0, 4, 16.0, 1.0, 0.28, {'us-central1': 1.0}, provisioning_model='SPOT')


def _catalog() -> list[GcpGpuOffering]:
    return [
        GcpGpuOffering('g2-standard-4', 'nvidia-l4', 1, 24.0, 22.0, 4, 16.0, 1.0, 0.707, {'us-central1': 1.0, 'us-east1': 1.0}),
        GcpGpuOffering('a2-highgpu-1g', 'nvidia-tesla-a100', 1, 40.0, 38.0, 12, 85.0, 2.4, 3.67, {'us-central1': 1.0, 'us-east1': 1.02}),
        GcpGpuOffering('a2-ultragpu-1g', 'nvidia-a100-80gb', 1, 80.0, 78.0, 12, 170.0, 3.0, 5.07, {'us-central1': 1.0, 'us-east1': 1.02}, local_ssd_gb=375.0),
        GcpGpuOffering('a3-highgpu-1g', 'nvidia-h100-80gb', 1, 80.0, 78.0, 26, 234.0, 4.5, 11.06, {'us-central1': 1.0}),
    ]


def _account(*, enabled=False, dry_run=True, verified=False, global_quota=1) -> GcpAccountConfig:
    return GcpAccountConfig(
        account_id='acct-a',
        project_id='demo-project-a',
        enabled=enabled,
        dry_run=dry_run,
        auth_ready=True,
        compute_api_enabled=True,
        billing_linked=True,
        budget_alert_configured=True,
        global_gpu_quota_limit=global_quota,
        monthly_budget_usd=100.0,
        shared_other_workload_reserve_usd=10.0,
        lag_and_overage_buffer_usd=10.0,
        hard_stop_usd=80.0,
        max_concurrent_gpus=1,
        cloud_credits=[dict(period='2026-12', remaining_usd=100.0, expires='2027-12-05', applied=True, projected=False)],
        verified_sku_offsets={'nvidia-a100-80gb': verified, 'nvidia-tesla-a100': verified, 'nvidia-l4': verified},
        preferred_regions=('us-central1', 'us-east1'),
        preferred_gpu_models=('nvidia-a100-80gb', 'nvidia-tesla-a100', 'nvidia-h100-80gb', 'nvidia-l4'),
        prefer_large_vram=True,
    )


class GcpProviderTest(unittest.TestCase):
    def test_large_vram_preferred_over_l4_when_within_budget_cap(self):
        acc = _account(enabled=True, dry_run=False, verified=True)
        ledger = GcpBudgetLedger()
        quotas = {
            'acct-a': {
                'us-central1': GcpRegionQuota(
                    'us-central1',
                    gpu_limits={'nvidia-a100-80gb': 1, 'nvidia-tesla-a100': 1, 'nvidia-l4': 1},
                    vcpu_limit=24,
                    disk_gb_limit=500,
                )
            }
        }
        caps = {
            'acct-a': [
                GcpZoneCapacity('us-central1', 'us-central1-a', frozenset({'nvidia-a100-80gb', 'nvidia-tesla-a100', 'nvidia-l4'}), 0.9),
            ]
        }
        # Even for a 20G task, prefer_large_vram=True chooses A100-80G (not default L4!) when within cap.
        task = GcpTaskSpec(task_id='eval-large', vram_gib=20.0, est_s=1800, max_runtime_s=1800)
        best, _, _ = select_gcp_candidate(task, [acc], _catalog(), quotas, caps, ledger, now=NOW)
        self.assertIsNotNone(best)
        self.assertEqual(best.offering.machine_type, 'a2-ultragpu-1g')
        self.assertEqual(best.offering.gpu_model, 'nvidia-a100-80gb')

    def test_default_disabled_and_dry_run_never_calls_cloud(self):
        acc = _account(enabled=False, dry_run=True, verified=False)
        ledger = GcpBudgetLedger()
        quotas = {'acct-a': {'us-central1': GcpRegionQuota('us-central1', gpu_limits={'nvidia-a100-80gb': 1})}}
        caps = {'acct-a': [GcpZoneCapacity('us-central1', 'us-central1-a', frozenset({'nvidia-a100-80gb'}))]}
        task = GcpTaskSpec(task_id='dry-task', vram_gib=54.0, est_s=1800, max_runtime_s=1800)

        # Normal mode rejects disabled account
        best, _, rejs = select_gcp_candidate(task, [acc], _catalog(), quotas, caps, ledger, now=NOW)
        self.assertIsNone(best)
        self.assertTrue(any(r.category == 'account_disabled' for r in rejs))

        # Dry-run planning mode inspects candidate, but lifecycle manager refuses live create
        best_dr, _, _ = select_gcp_candidate(task, [acc], _catalog(), quotas, caps, ledger, now=NOW, allow_disabled_for_dry_run=True)
        self.assertIsNotNone(best_dr)
        self.assertEqual(best_dr.offering.machine_type, 'a2-ultragpu-1g')
        mgr = GcpLifecycleManager(DryRunGcpBackend(), ledger, _catalog(), dry_run=True)
        ok, res, msg = mgr.launch(best_dr, task, now=NOW)
        self.assertFalse(ok)
        self.assertEqual(msg, 'DRY_RUN_NO_CLOUD_CALL')
        self.assertEqual(res.state, 'DRY_RUN')
        self.assertEqual(ledger.reservations, {})

        # Provider plugin default-disabled check
        prov = GcpProvider([acc], ledger, dry_run=True, enabled=False)
        self.assertEqual(prov.eligible(type('T', (), {'id': 't1', 'privacy_tier': 'normal'})(), {'now': NOW}), 'gcp_provider_disabled_default_safe')
        self.assertFalse(prov.acquire({'id': 'gcp/0', 'pool': 'pool:gcp'})['ok'])

    def test_restricted_data_never_goes_there(self):
        acc = _account(enabled=True, dry_run=False, verified=True)
        prov, ledger = GcpProvider([acc], GcpBudgetLedger(), dry_run=False, enabled=True), GcpBudgetLedger()
        for tier in ('restricted', 'sealed', '', None):
            with self.subTest(tier=tier):
                self.assertIn('privacy_tier_blocked', prov.eligible(types.SimpleNamespace(id='t', privacy_tier=tier), {'now': NOW}))
                best, _, why = select_gcp_candidate(GcpTaskSpec(task_id='t', vram_gib=10, privacy_tier=tier), [acc], _catalog(), {}, {}, ledger, now=NOW)
                self.assertEqual((best, [r.category for r in why]), (None, ['privacy_tier_blocked']))

    def test_global_gpu_quota_zero_blocks_even_if_region_quota_exists(self):
        acc = _account(enabled=True, dry_run=False, verified=True, global_quota=0)
        ledger = GcpBudgetLedger()
        quotas = {'acct-a': {'us-central1': GcpRegionQuota('us-central1', gpu_limits={'nvidia-a100-80gb': 1})}}
        caps = {'acct-a': [GcpZoneCapacity('us-central1', 'us-central1-a', frozenset({'nvidia-a100-80gb'}))]}
        task = GcpTaskSpec(task_id='q0', vram_gib=54.0, est_s=1200)
        best, _, rejs = select_gcp_candidate(task, [acc], _catalog(), quotas, caps, ledger, now=NOW)
        self.assertIsNone(best)
        self.assertTrue(any(r.category == 'insufficient_global_gpu_quota' for r in rejs))

    def test_pilot_a100_80g_cost_budget_and_safe_vm_spec_and_reaper(self):
        acc = _account(enabled=True, dry_run=False, verified=False, global_quota=1)
        ledger = GcpBudgetLedger()
        quotas = {'acct-a': {'us-central1': GcpRegionQuota('us-central1', gpu_limits={'nvidia-a100-80gb': 1})}}
        caps = {'acct-a': [GcpZoneCapacity('us-central1', 'us-central1-a', frozenset({'nvidia-a100-80gb'}))]}
        task = GcpTaskSpec(task_id='pilot-80g', vram_gib=54.0, est_s=1800, max_runtime_s=1800, est_egress_gb=1.0)
        best, _, _ = select_gcp_candidate(task, [acc], _catalog(), quotas, caps, ledger, now=NOW)
        self.assertIsNotNone(best)
        self.assertTrue(best.pilot_mode)
        self.assertLessEqual(best.reserved_cost.total_usd, 5.0)
        self.assertGreater(best.reserved_cost.tax_usd, 0.0)

        be = FakeGcpBackend()
        mgr = GcpLifecycleManager(be, ledger, _catalog(), dry_run=False)
        ok, res, _ = mgr.launch(best, task, now=NOW)
        self.assertTrue(ok)
        spec = build_safe_gcp_vm_spec(res, policy=ledger.policy)
        self.assertEqual(spec['serviceAccounts'], [])
        self.assertEqual(spec['scheduling']['instanceTerminationAction'], 'DELETE')
        self.assertEqual(spec['scheduling']['maxRunDuration']['seconds'], '1800')
        self.assertTrue(all(d['autoDelete'] for d in spec['disks']))

        reaped = mgr.enforce_watchdogs(now=NOW + 1805)
        self.assertEqual(reaped, [res.reservation_id])
        self.assertEqual(res.state, 'DELETED')

    def test_no_single_job_cap_bounded_by_45_daily_and_90_monthly_caps(self):
        """User policy: no separate single-job cap; bounded by $45/day and $90/mo (minus relay/lag reserves)."""
        acc = _account(enabled=True, dry_run=False, verified=True, global_quota=1)
        acc.shared_other_workload_reserve_usd = 0.0
        acc.hard_stop_usd = 90.0
        ledger = GcpBudgetLedger()  # default: max_single_job_usd=None, daily_cap_usd=45.0
        quotas = {'acct-a': {'us-central1': GcpRegionQuota('us-central1', gpu_limits={'nvidia-a100-80gb': 1})}}
        caps = {'acct-a': [GcpZoneCapacity('us-central1', 'us-central1-a', frozenset({'nvidia-a100-80gb'}))]}

        # 4h A100-80G job costs ~$26.5 (no artificial $12 single-job block!) -> allowed within $45/day
        big_job = GcpTaskSpec(task_id='train-4h-80g', vram_gib=64.0, est_s=10800, max_runtime_s=14400, disk_gb=200.0, est_egress_gb=2.0)
        best, _, _ = select_gcp_candidate(big_job, [acc], _catalog(), quotas, caps, ledger, now=NOW)
        self.assertIsNotNone(best)
        self.assertGreater(best.reserved_cost.total_usd, 20.0)
        self.assertLess(best.reserved_cost.total_usd, 45.0)

        # 8h A100-80G job costs >$45 -> blocked by $45/day cap
        acc.max_vm_runtime_s = 28800.0
        huge_job = GcpTaskSpec(task_id='train-8h-80g', vram_gib=64.0, est_s=28800, max_runtime_s=28800, disk_gb=200.0, est_egress_gb=2.0)
        best2, _, rejs2 = select_gcp_candidate(huge_job, [acc], _catalog(), quotas, caps, ledger, now=NOW)
        self.assertIsNone(best2)
        self.assertTrue(any(r.category == 'insufficient_remaining_budget' for r in rejs2))

        # 30-min A100-80G pilot with 200G pd-balanced + 2G egress -> exact all-in total <= $4.10
        a100_80 = next(o for o in _catalog() if o.machine_type == 'a2-ultragpu-1g')
        c30 = estimate_gcp_all_in_cost(a100_80, 'us-central1', runtime_s=1800, disk_gb=200.0, est_egress_gb=2.0)
        self.assertAlmostEqual(c30.compute_usd, 2.9575, places=3)
        self.assertAlmostEqual(c30.total_usd, 4.0403, places=2)

    def test_equal_standing_dual_accounts_balance_by_monthly_utilization(self):
        """Two equal-standing accounts with same expiry & GPU cost alternate by lower monthly spend ratio."""
        a1 = _account(enabled=True, dry_run=False, verified=True, global_quota=1)
        a1.account_id = 'gcp-u1'
        a1.project_id = 'proj-1'
        a1.shared_other_workload_reserve_usd = 0.0
        a1.hard_stop_usd = 90.0

        a2 = _account(enabled=True, dry_run=False, verified=True, global_quota=1)
        a2.account_id = 'gcp-u2'
        a2.project_id = 'proj-2'
        a2.shared_other_workload_reserve_usd = 0.0
        a2.hard_stop_usd = 90.0

        ledger = GcpBudgetLedger()
        # Give gcp-u1 $15 settled spend while gcp-u2 has $0 -> equal-standing must pick gcp-u2 next
        ledger.settled_month_usd[('gcp-u1', '2026-12')] = 15.0
        quotas = {
            'gcp-u1': {'us-central1': GcpRegionQuota('us-central1', gpu_limits={'nvidia-a100-80gb': 1})},
            'gcp-u2': {'us-central1': GcpRegionQuota('us-central1', gpu_limits={'nvidia-a100-80gb': 1})},
        }
        caps = {
            'gcp-u1': [GcpZoneCapacity('us-central1', 'us-central1-a', frozenset({'nvidia-a100-80gb'}), 0.9)],
            'gcp-u2': [GcpZoneCapacity('us-central1', 'us-central1-a', frozenset({'nvidia-a100-80gb'}), 0.9)],
        }
        task = GcpTaskSpec(task_id='balanced-run', vram_gib=54.0, est_s=1800, max_runtime_s=1800)
        best, _, _ = select_gcp_candidate(task, [a1, a2], _catalog(), quotas, caps, ledger, now=NOW)
        self.assertIsNotNone(best)
        self.assertEqual(best.account.account_id, 'gcp-u2')

    def test_spot_machines_are_never_taken(self):
        acc = _account(enabled=True, dry_run=False, verified=True)
        quotas = {'acct-a': {'us-central1': GcpRegionQuota('us-central1', gpu_limits={'nvidia-l4': 1})}}
        caps = {'acct-a': [GcpZoneCapacity('us-central1', 'us-central1-a', frozenset({'nvidia-l4'}))]}
        best, _, rejs = select_gcp_candidate(GcpTaskSpec(task_id='cheap', vram_gib=20.0), [acc], [SPOT], quotas, caps, GcpBudgetLedger({'allow_spot': True}), now=NOW)
        self.assertEqual((best, [r.category for r in rejs]), (None, ['spot_forbidden']))

    def test_a_zone_that_is_out_of_stock_or_has_no_capacity_is_rejected(self):
        acc = _account(enabled=True, dry_run=False, verified=True)
        quotas = {'acct-a': {'us-central1': GcpRegionQuota('us-central1', gpu_limits={'nvidia-l4': 1})}}
        task = GcpTaskSpec(task_id='no-room', vram_gib=20.0, est_s=1800)
        for stockout, score in ((True, 1.0), (False, 0.0)):
            with self.subTest(stockout=stockout, capacity_score=score):
                caps = {'acct-a': [GcpZoneCapacity('us-central1', 'us-central1-a', frozenset({'nvidia-l4'}), score, stockout)]}
                best, _, rejs = select_gcp_candidate(task, [acc], _catalog(), quotas, caps, GcpBudgetLedger(), now=NOW)
                self.assertIsNone(best)
                self.assertIn('zone_no_capacity', [r.category for r in rejs])


class MoneyTest(unittest.TestCase):
    """From what is reserved for a run to what it has cost."""

    def setUp(self):
        self.account = _account(enabled=True, dry_run=False, verified=True)
        quotas = {'acct-a': {'us-central1': GcpRegionQuota('us-central1', gpu_limits={'nvidia-l4': 1}, egress_usd_per_gb=2.0)}}
        zones = {'acct-a': [GcpZoneCapacity('us-central1', 'us-central1-a', frozenset({'nvidia-l4'}))]}
        self.task = GcpTaskSpec(task_id='t', vram_gib=20.0, max_runtime_s=3600, est_egress_gb=10.0)
        self.ledger, self.backend, catalog = GcpBudgetLedger(), FakeGcpBackend(), [*_catalog(), SPOT]
        self.manager = GcpLifecycleManager(self.backend, self.ledger, catalog, dry_run=False)
        self.choice, _, _ = select_gcp_candidate(self.task, [self.account], catalog, quotas, zones, self.ledger, now=NOW)
        _, self.run, _ = self.manager.launch(self.choice, self.task, now=NOW)
        self.id, self.reserved = self.run.reservation_id, self.run.reserved_total_usd

    def test_a_run_that_uses_all_of_its_time(self):
        """It costs what was reserved, with the price for traffic in this region, and the price of the machine that it had."""
        self.assertGreater(self.reserved, 20.0)
        self.assertEqual(self.manager.teardown(self.id, now=NOW + 3600, reason='done'), (True, self.reserved))
        self.assertEqual(self.manager.teardown(self.id, now=NOW + 9000, reason='again'), (True, self.reserved))
        self.assertEqual((self.ledger.settled_month_usd, self.ledger.settled_day_usd), ({('acct-a', '2026-12'): self.reserved}, {('acct-a', '2026-12-30'): self.reserved}), 'counted once')
        self.assertEqual(self.ledger.monthly_committed_usd('acct-a', '2026-12'), self.reserved)

    def test_how_long_a_machine_stays(self):
        """Until its time is up, or until it has not answered for three minutes. Nobody else may delete it before."""
        at = self.manager.enforce_watchdogs
        self.assertEqual((at(now=NOW + 180), self.manager.reap_orphans([self.account], now=NOW + 180), self.run.state), ([], dict(vms=[], disks=[]), 'RUNNING'))
        self.run.last_hb_ts = NOW + 3599
        self.assertEqual((at(now=NOW + 3599), at(now=NOW + 3600), self.run.reason), ([], [self.id], 'ttl_max_runtime_exceeded'))
        _, silent, _ = self.manager.launch(self.choice, self.task, now=NOW + 86400)
        self.assertEqual((at(now=NOW + 86400 + 180), at(now=NOW + 86400 + 181), silent.reason), ([], [silent.reservation_id], 'heartbeat_timeout_cleanup'))
        self.assertEqual((self.backend.instances, at(now=NOW + 90000)), ({}, []))

    def test_when_google_has_no_gpu(self):
        """It costs nothing, and the zone is not asked again for a while."""
        self.manager.teardown(self.id, now=NOW + 60, reason='done', actual_egress_gb=0.0)
        spent = self.ledger.monthly_committed_usd('acct-a', '2026-12')
        for why, pause in (('QUOTA_EXCEEDED', 0), ('ZONE_RESOURCE_POOL_EXHAUSTED', 900), ('STOCKOUT', 1800)):
            self.backend.fail_create_zones = {('us-central1-a', 'nvidia-l4'): why}
            started, run, said = self.manager.launch(self.choice, self.task, now=NOW + 100)
            self.assertEqual((started, run.state, run.settled_usd, said), (False, 'RELEASED', 0.0, why))
            self.assertEqual((self.ledger.zone_in_cooldown('us-central1-a', 'nvidia-l4', NOW + 100), self.ledger.monthly_committed_usd('acct-a', '2026-12')), (pause, spent))

    def test_nothing_starts_unless_all_three_say_so(self):
        """The manager, `enabled` and `dry_run` of the account."""
        machines = dict(self.backend.instances)
        for manager, enabled, dry_run in ((True, True, False), (False, False, False), (False, True, True)):
            self.manager.dry_run, self.account.enabled, self.account.dry_run = manager, enabled, dry_run
            started, run, why = self.manager.launch(self.choice, self.task, now=NOW + 86400)
            self.assertEqual((started, run.state, why, self.backend.instances, list(self.ledger.reservations)), (False, 'DRY_RUN', 'DRY_RUN_NO_CLOUD_CALL', machines, [self.id]))

    def test_a_machine_that_cannot_be_deleted_at_once(self):
        self.backend.fail_delete_once.add(self.run.instance_name)
        self.assertEqual((self.manager.enforce_watchdogs(now=NOW + 3600), self.run.state), ([], 'CLEANUP_PENDING'))
        self.assertEqual(self.ledger.monthly_committed_usd('acct-a', '2026-12'), self.reserved)
        self.assertEqual((self.manager.enforce_watchdogs(now=NOW + 3700), self.run.state), ([self.id], 'DELETED'))
        self.assertGreater(self.run.settled_usd, self.reserved, 'it ran for longer')

    def test_a_disk_that_cannot_be_deleted_at_once(self):
        next(iter(self.backend.instances.values()))['auto_delete'] = False
        with mock.patch.object(self.backend, 'delete_disk', return_value=(False, 'busy')):
            self.assertEqual(self.manager.teardown(self.id, now=NOW + 3600, reason='done'), (False, self.reserved))
        with mock.patch.object(self.backend, 'list_unattached_managed_disks', side_effect=TimeoutError):
            self.assertEqual((self.manager.enforce_watchdogs(now=NOW + 3700), self.run.state), ([], 'CLEANUP_PENDING'))
        with mock.patch.object(self.backend, 'delete_instance', return_value=(False, 'notFound')):           # it is gone already
            self.assertEqual(self.manager.enforce_watchdogs(now=NOW + 10 * 3600), [self.id])
        self.assertEqual((self.backend.unattached_disks, self.run.state), ({}, 'DELETED'))
        self.assertTrue(self.reserved < self.run.settled_usd < self.reserved + 1, f'nine more hours of a disk, and not of the machine: {self.run.settled_usd} of {self.reserved}')

    def test_when_nobody_knows_if_there_is_a_machine(self):
        """The money stays reserved until Google says that there is none, or that it is gone."""
        self.manager.teardown(self.id, now=NOW + 60, reason='done', actual_egress_gb=0.0)
        spent, create = self.ledger.monthly_committed_usd('acct-a', '2026-12'), self.backend.create_instance

        def created_without_an_answer(spec):
            create(spec)
            raise TimeoutError('no answer')

        with mock.patch.object(self.backend, 'create_instance', created_without_an_answer):
            started, run, why = self.manager.launch(self.choice, self.task, now=NOW + 100)
        self.assertEqual((started, run.state, why), (False, 'CLEANUP_PENDING', 'create_unknown:TimeoutError: no answer'))
        self.assertAlmostEqual(self.ledger.monthly_committed_usd('acct-a', '2026-12'), spent + run.reserved_total_usd, places=3)
        with mock.patch.object(self.backend, 'delete_instance', side_effect=TimeoutError):
            self.assertEqual((self.manager.enforce_watchdogs(now=NOW + 200), run.state), ([], 'CLEANUP_PENDING'))
        self.assertEqual(self.manager.enforce_watchdogs(now=NOW + 300), [run.reservation_id])
        self.assertEqual((self.backend.instances, run.state), ({}, 'DELETED'))
        self.assertTrue(0 < run.settled_usd < run.reserved_total_usd)

    def test_a_machine_that_should_not_be_there_any_more(self):
        """It is deleted, and paid for if the ledger knows it."""
        next(iter(self.backend.instances.values()))['status'] = 'TERMINATED'
        spec = build_safe_gcp_vm_spec(self.run)
        self.backend.create_instance(dict(spec, name='unknown', labels={'managed-by': 'x-sched', 'reservation-id': 'other'}))
        self.backend.create_instance(dict(spec, name='not-ours', labels={}))
        self.backend.unattached_disks['demo-project-a', 'us-central1-a', 'left'] = dict(project='demo-project-a', zone='us-central1-a', name='left', labels={'managed-by': 'x-sched'})
        self.account.auth_ready = False
        self.assertEqual(self.manager.reap_orphans([self.account], now=NOW + 3600), dict(vms=[], disks=[]))
        self.account.auth_ready = True
        found = self.manager.reap_orphans([self.account], now=NOW + 3600)
        self.assertEqual(found, dict(vms=[f'demo-project-a/us-central1-a/{name}' for name in (self.run.instance_name, 'unknown')], disks=['demo-project-a/us-central1-a/left']))
        self.assertEqual([m['name'] for m in self.backend.instances.values()], ['not-ours'])
        self.assertEqual((self.run.state, self.run.settled_usd), ('DELETED', self.reserved))


if __name__ == '__main__':
    unittest.main()
