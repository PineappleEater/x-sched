"""Offline tests for x_sched.providers.gcp (large-VRAM priority, global+regional quota, dry-run, budget caps)."""
from __future__ import annotations

import datetime as dt
import unittest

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
        self.assertEqual(prov.eligible(type('T', (), {'id': 't1', 'privacy_tier': 'tier2'})(), {'now': NOW}), 'gcp_provider_disabled_default_safe')
        self.assertFalse(prov.acquire({'id': 'gcp/0', 'pool': 'pool:gcp'})['ok'])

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


if __name__ == '__main__':
    unittest.main()
