"""Budget-aware Google Cloud (GCP) on-demand GPU provider, escrow ledger, and lifecycle guard.

First-class elastic provider plugin for x-sched (`Provider` subclass) with hard local budget
enforcement, full all-in cost modeling (compute + disk + ephemeral IPv4 + egress + tax +
conservative safety margin), regional + global GPU quota checks, zone stockout failover,
server-side TTL (`maxRunDuration` + `DELETE`), and idempotent orphan VM/disk reaping.

It rents no real machines yet. Before it may, the ledger has to outlive a restart: now it is only in memory, so a new
process would take the machines of the old one for orphans, and count the pilot runs from zero again.

Safety invariants:
- Default-disabled (`enabled=False`) and `dry_run=True` until explicitly armed by operator.
- Pure stdlib; never creates credentials, never modifies IAM/OAuth/Billing, never calls live
  cloud APIs in dry-run mode.
- GCP Budgets are alert-only signals (ingested to raise a local spend floor), never hard caps.
- Projected/future monthly credit refreshes are excluded from spendable balance by default.
- Spot/preemptible instances, static external IPs, VM service accounts, and Tier-0/1 clinical
  or sealed tasks are strictly rejected.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ..base import Provider
from .budget import AccountConfig, GcpBudgetLedger
from .choice import check_task_privacy
from .prices import DEFAULT_POLICY, GpuOffering, RegionQuota, TaskSpec, ZoneCapacity


def load_gcp_config(path: str | Path) -> tuple[dict[str, Any], list[GpuOffering], list[AccountConfig], dict[str, dict[str, RegionQuota]], dict[str, list[ZoneCapacity]]]:
    """Load private ~/.xkernel/gcp-accounts.json (with optional offline quota/capacity snapshots)."""
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    pol = {**DEFAULT_POLICY, **(raw.get('defaults') or {})}
    catalog = [GpuOffering(**item) for item in raw.get('catalog') or ()]
    known_acc_fields = set(AccountConfig.__dataclass_fields__.keys())
    accounts: list[AccountConfig] = []
    quotas_by_acc: dict[str, dict[str, RegionQuota]] = {}
    caps_by_acc: dict[str, list[ZoneCapacity]] = {}

    for a in raw.get('accounts') or ():
        item = {k: v for k, v in a.items() if k in known_acc_fields}
        item['preferred_regions'] = tuple(item.get('preferred_regions') or ())
        item['preferred_gpu_models'] = tuple(item.get('preferred_gpu_models') or ())
        acc = AccountConfig(**item)
        accounts.append(acc)

        qmap: dict[str, RegionQuota] = {}
        for rname, qd in (a.get('region_quotas') or {}).items():
            qmap[rname] = RegionQuota(
                region=rname,
                gpu_limits=dict(qd.get('gpu_limits') or {}),
                gpu_in_use=dict(qd.get('gpu_in_use') or {}),
                vcpu_limit=int(qd.get('vcpu_limit', 24)),
                vcpu_in_use=int(qd.get('vcpu_in_use', 0)),
                disk_gb_limit=float(qd.get('disk_gb_limit', 500.0)),
                disk_gb_in_use=float(qd.get('disk_gb_in_use', 0.0)),
                egress_usd_per_gb=qd.get('egress_usd_per_gb'),
            )
        quotas_by_acc[acc.account_id] = qmap

        zlist: list[ZoneCapacity] = []
        for zd in (a.get('zone_capacities') or ()):
            zlist.append(ZoneCapacity(
                region=str(zd['region']),
                zone=str(zd['zone']),
                available_gpu_models=frozenset(zd.get('available_gpu_models') or ()),
                capacity_score=float(zd.get('capacity_score', 1.0)),
                stockout=bool(zd.get('stockout', False)),
            ))
        caps_by_acc[acc.account_id] = zlist

    return pol, catalog, accounts, quotas_by_acc, caps_by_acc


class GcpProvider(Provider):
    """x-sched Provider plugin for budget-gated GCP on-demand GPU instances (default dry-run & disabled)."""

    name: str = 'gcp'
    pool: str = 'pool:gcp'

    def __init__(
        self,
        accounts: list[AccountConfig] = (),
        ledger: GcpBudgetLedger | None = None,
        *,
        dry_run: bool = True,
        enabled: bool = False,
    ):
        self.accounts = list(accounts)
        self.ledger = ledger if ledger is not None else GcpBudgetLedger()
        self.dry_run = bool(dry_run)
        self.enabled = bool(enabled)

    def eligible(self, task: Any, ctx: dict | None = None) -> str:
        tier = getattr(task, 'privacy_tier', 'normal')
        is_clin = bool(getattr(task, 'is_clinical', False))
        sealed = bool(getattr(task, 'sealed', False))
        spec = TaskSpec(
            task_id=str(getattr(task, 'id', 'task')),
            vram_gib=max(1.0, float(getattr(getattr(task, 'req', None), 'vram', 1.0) or 1.0)),
            privacy_tier=tier,
            is_clinical=is_clin,
            sealed=sealed,
        )
        pblock = check_task_privacy(spec)
        if pblock:
            return pblock
        if not self.enabled:
            return 'gcp_provider_disabled_default_safe'
        now = float((ctx or {}).get('now', time.time()))
        if not any(
            a.auth_ready and a.enabled and a.compute_api_enabled and a.free_global_gpus() >= 1
            and self.ledger.remaining_monthly_usd(a, now) > 0
            for a in self.accounts
        ):
            return 'no_enabled_gcp_account_with_quota_and_budget'
        return ''

    def acquire(self, slot: Any) -> dict:
        return self._refuse(slot, 'acquire')

    def release(self, slot: Any) -> dict:
        return self._refuse(slot, 'release')

    def _refuse(self, slot: Any, kind: str) -> dict:
        """The result of `acquire` and `release`: no machine is started or stopped here yet."""
        sid = slot.get('id', '') if isinstance(slot, dict) else getattr(slot, 'id', '')
        if self.dry_run or not self.enabled:
            return dict(ok=False, rc=-2, out='gcp provider is in default-disabled/dry-run mode (no cloud call)', slot=sid, kind=kind)
        return dict(ok=False, rc=-2, out='gcp live backend requires explicit operator-approved credential hook', slot=sid, kind=kind)
