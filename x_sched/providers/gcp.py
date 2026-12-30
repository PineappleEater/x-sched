"""Budget-aware Google Cloud (GCP) on-demand GPU provider, escrow ledger, and lifecycle guard.

First-class elastic provider plugin for x-sched (`Provider` subclass) with hard local budget
enforcement, full all-in cost modeling (compute + disk + ephemeral IPv4 + egress + tax +
conservative safety margin), regional + global GPU quota checks, zone stockout failover,
server-side TTL (`maxRunDuration` + `DELETE`), and idempotent orphan VM/disk reaping.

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

from dataclasses import dataclass, field
import datetime as dt
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Protocol

from .base import Provider


ALLOWED_PRIVACY_TIERS = frozenset({'public', 'tier2', 'normal'})
FORBIDDEN_PRIVACY_TIERS = frozenset({'tier0', 'tier1', 'clinical', 'restricted', 'sealed'})
MANAGED_LABEL_KEY = 'managed-by'
MANAGED_LABEL_VAL = 'x-sched'

DEFAULT_POLICY: dict[str, Any] = dict(
    tax_rate=0.09,
    safety_margin_frac=0.15,
    boot_teardown_pad_s=300.0,
    disk_cleanup_pad_h=0.25,
    ephemeral_ipv4_usd_h=0.005,
    default_egress_usd_per_gb=0.12,
    default_disk_type='pd-balanced',
    default_disk_gb=100.0,
    runtime_pad_mult=1.35,
    max_vm_runtime_s=14400.0,
    pilot_max_runtime_s=1800.0,
    pilot_max_cost_usd=5.00,
    daily_cap_usd=45.0,
    max_single_job_usd=None,
    boot_timeout_s=300.0,
    hb_timeout_s=180.0,
    stockout_cooldown_base_s=900.0,
    stockout_cooldown_max_s=3600.0,
    allow_spot=False,
    require_no_service_account=True,
    require_auto_delete_disks=True,
    assume_credit_refresh=False,
    prefer_large_vram=True,
)

DEFAULT_DISK_RATES: dict[str, float] = {
    'pd-standard': 0.04,
    'pd-balanced': 0.10,
    'pd-ssd': 0.17,
}


def _sanitize_label(val: str) -> str:
    cleaned = re.sub(r'[^a-z0-9_-]+', '-', str(val or '').lower()).strip('-_')
    return (cleaned or 'unknown')[:63]


def _month_key(ts: float) -> str:
    """Monthly bucket aligned to Pacific Time (UTC-8 conservative boundary for GCP monthly budgets)."""
    pt = dt.datetime.fromtimestamp(ts, tz=dt.timezone(dt.timedelta(hours=-8)))
    return f'{pt.year:04d}-{pt.month:02d}'


def _day_key(ts: float) -> str:
    pt = dt.datetime.fromtimestamp(ts, tz=dt.timezone(dt.timedelta(hours=-8)))
    return pt.date().isoformat()


def _today_pt(ts: float) -> dt.date:
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone(dt.timedelta(hours=-8))).date()


@dataclass(frozen=True)
class GpuOffering:
    machine_type: str
    gpu_model: str
    gpu_count: int
    vram_gib: float
    usable_vram_gib: float
    vcpu: int
    ram_gib: float
    speed_factor: float
    base_hourly_usd: float
    region_multipliers: dict[str, float] = field(default_factory=dict)
    provisioning_model: str = 'STANDARD'
    local_ssd_gb: float = 0.0

    def hourly_usd(self, region: str) -> float:
        mult = float(self.region_multipliers.get(region, 1.15))
        return round(self.base_hourly_usd * mult, 6)


@dataclass(frozen=True)
class RegionQuota:
    region: str
    gpu_limits: dict[str, int] = field(default_factory=dict)
    gpu_in_use: dict[str, int] = field(default_factory=dict)
    vcpu_limit: int = 24
    vcpu_in_use: int = 0
    disk_gb_limit: float = 500.0
    disk_gb_in_use: float = 0.0
    egress_usd_per_gb: float | None = None

    def free_gpus(self, gpu_model: str) -> int:
        return max(0, int(self.gpu_limits.get(gpu_model, 0)) - int(self.gpu_in_use.get(gpu_model, 0)))

    def free_vcpu(self) -> int:
        return max(0, int(self.vcpu_limit) - int(self.vcpu_in_use))

    def free_disk_gb(self) -> float:
        return max(0.0, float(self.disk_gb_limit) - float(self.disk_gb_in_use))


@dataclass(frozen=True)
class ZoneCapacity:
    region: str
    zone: str
    available_gpu_models: frozenset[str]
    capacity_score: float = 1.0
    stockout: bool = False


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    vram_gib: float
    min_cpu: int = 4
    min_ram_gib: float = 12.0
    gpus: int = 1
    est_s: float = 1800.0
    max_runtime_s: float | None = None
    disk_gb: float = 100.0
    disk_type: str = 'pd-balanced'
    est_egress_gb: float = 2.0
    privacy_tier: str = 'tier2'
    is_clinical: bool = False
    sealed: bool = False
    resumable: bool = True
    preferred_regions: tuple[str, ...] = ()
    allowed_accounts: tuple[str, ...] = ()
    allowed_gpu_models: tuple[str, ...] = ()
    prefer_large_vram: bool | None = None


@dataclass(frozen=True)
class CostBreakdown:
    runtime_s: float
    billed_hours: float
    compute_usd: float
    disk_usd: float
    ip_usd: float
    egress_usd: float
    subtotal_usd: float
    tax_usd: float
    safety_margin_usd: float
    total_usd: float


@dataclass
class AccountConfig:
    account_id: str
    project_id: str
    label: str = ''
    enabled: bool = False
    dry_run: bool = True
    auth_ready: bool = False
    auth_block_reason: str = ''
    compute_api_enabled: bool = False
    billing_linked: bool = False
    budget_alert_configured: bool = False
    global_gpu_quota_limit: int = 0
    global_gpu_quota_in_use: int = 0
    monthly_budget_usd: float = 100.0
    shared_other_workload_reserve_usd: float = 0.0
    lag_and_overage_buffer_usd: float = 10.0
    hard_stop_usd: float = 90.0
    max_concurrent_gpus: int = 1
    cloud_credits: list[dict[str, Any]] = field(default_factory=list)
    verified_sku_offsets: dict[str, bool] = field(default_factory=dict)
    preferred_regions: tuple[str, ...] = ('us-central1', 'us-east1')
    preferred_gpu_models: tuple[str, ...] = ()
    prefer_large_vram: bool = True
    daily_cap_usd: float | None = None
    max_single_job_usd: float | None = None
    max_vm_runtime_s: float | None = None

    def free_global_gpus(self) -> int:
        return max(0, int(self.global_gpu_quota_limit) - int(self.global_gpu_quota_in_use))

    def verified_credits(self, today: dt.date) -> list[dict[str, Any]]:
        """Return ONLY verified, applied, non-expired credits. Projected credits are NEVER spendable."""
        iso = today.isoformat()
        out = []
        for c in self.cloud_credits or ():
            if c.get('projected') is True:
                continue
            if c.get('applied') is not True:
                continue
            exp = str(c.get('expires') or '')
            if not exp or exp <= iso:
                continue
            rem = float(c.get('remaining_usd') or 0.0)
            if rem > 0.0:
                out.append(dict(c, remaining_usd=rem))
        return out

    def verified_credit_total_usd(self, today: dt.date) -> float:
        return round(sum(c['remaining_usd'] for c in self.verified_credits(today)), 4)

    def nearest_verified_expiry(self, today: dt.date) -> str:
        vc = self.verified_credits(today)
        return min((str(c['expires']) for c in vc), default='9999-12-31')

    def is_sku_credit_verified(self, gpu_model: str) -> bool:
        return bool(self.verified_sku_offsets.get(gpu_model, False))

    def effective_monthly_cap_usd(self, today: dt.date, *, assume_credit_refresh: bool = False) -> float:
        """Compute conservative hard spend cap without assuming future monthly credit refreshes."""
        budget_derived = max(0.0, self.monthly_budget_usd - self.shared_other_workload_reserve_usd - self.lag_and_overage_buffer_usd)
        cap = min(float(self.hard_stop_usd), budget_derived)
        if not assume_credit_refresh:
            verified = self.verified_credit_total_usd(today)
            credit_derived = max(0.0, verified - self.shared_other_workload_reserve_usd - self.lag_and_overage_buffer_usd)
            cap = min(cap, credit_derived)
        return round(max(0.0, cap), 4)


def estimate_all_in_cost(
    offering: GpuOffering,
    region: str,
    *,
    runtime_s: float,
    disk_gb: float,
    disk_type: str = 'pd-balanced',
    est_egress_gb: float = 0.0,
    egress_usd_per_gb: float | None = None,
    policy: dict[str, Any] | None = None,
    disk_rates: dict[str, float] | None = None,
    include_safety_margin: bool = True,
) -> CostBreakdown:
    """Compute all-in GCP cost: compute + disk + ephemeral IPv4 + egress + tax + safety margin."""
    pol = {**DEFAULT_POLICY, **(policy or {})}
    drates = {**DEFAULT_DISK_RATES, **(disk_rates or {})}
    pad_s = float(pol['boot_teardown_pad_s'])
    billed_s = max(60.0, float(runtime_s) + pad_s)
    billed_h = billed_s / 3600.0

    compute_usd = billed_h * offering.hourly_usd(region)
    disk_rate = float(drates.get(disk_type, drates['pd-balanced']))
    disk_h = billed_h + float(pol['disk_cleanup_pad_h'])
    disk_usd = max(0.0, float(disk_gb)) * disk_rate * (disk_h / 730.0)
    ip_usd = billed_h * float(pol['ephemeral_ipv4_usd_h'])
    eg_rate = float(pol['default_egress_usd_per_gb']) if egress_usd_per_gb is None else float(egress_usd_per_gb)
    egress_usd = max(0.0, float(est_egress_gb)) * eg_rate

    subtotal = compute_usd + disk_usd + ip_usd + egress_usd
    tax = subtotal * float(pol['tax_rate'])
    safety = (subtotal + tax) * float(pol['safety_margin_frac']) if include_safety_margin else 0.0
    total = subtotal + tax + safety
    return CostBreakdown(
        runtime_s=round(float(runtime_s), 2),
        billed_hours=round(billed_h, 4),
        compute_usd=round(compute_usd, 4),
        disk_usd=round(disk_usd, 4),
        ip_usd=round(ip_usd, 4),
        egress_usd=round(egress_usd, 4),
        subtotal_usd=round(subtotal, 4),
        tax_usd=round(tax, 4),
        safety_margin_usd=round(safety, 4),
        total_usd=round(total, 4),
    )


@dataclass
class Reservation:
    reservation_id: str
    account_id: str
    project_id: str
    task_id: str
    region: str
    zone: str
    machine_type: str
    gpu_model: str
    gpu_count: int
    disk_gb: float
    disk_type: str
    est_egress_gb: float
    max_runtime_s: float
    reserved_total_usd: float
    created_ts: float
    expires_ts: float
    month_key: str
    day_key: str
    pilot_mode: bool = False
    state: str = 'RESERVED'
    instance_name: str = ''
    started_ts: float | None = None
    finished_ts: float | None = None
    settled_usd: float | None = None
    vm_deleted: bool = False
    disks_deleted: bool = False
    last_hb_ts: float | None = None
    reason: str = ''


class GcpBudgetLedger:
    """Local atomic escrow ledger enforcing hard spend caps despite GCP billing/alert lag."""

    def __init__(self, policy: dict[str, Any] | None = None):
        self.policy = {**DEFAULT_POLICY, **(policy or {})}
        self.reservations: dict[str, Reservation] = {}
        self.settled_month_usd: dict[tuple[str, str], float] = {}
        self.settled_day_usd: dict[tuple[str, str], float] = {}
        self.billing_reported_gross_usd: dict[tuple[str, str], float] = {}
        self.alert_floor_usd: dict[tuple[str, str], float] = {}
        self.pilot_runs_used: dict[tuple[str, str], int] = {}
        self.zone_cooldown_until: dict[tuple[str, str], tuple[float, int]] = {}
        self.alerts: list[dict[str, Any]] = []

    def ingest_billing_report(self, account_id: str, month_key: str, gross_pre_credit_usd: float) -> None:
        key = (account_id, month_key)
        prev = self.billing_reported_gross_usd.get(key, 0.0)
        self.billing_reported_gross_usd[key] = round(max(prev, float(gross_pre_credit_usd)), 4)

    def ingest_budget_alert(self, account: AccountConfig, month_key: str, threshold_pct: float, *, now: float) -> None:
        floor = round(account.monthly_budget_usd * (float(threshold_pct) / 100.0), 4)
        key = (account.account_id, month_key)
        prev = self.alert_floor_usd.get(key, 0.0)
        self.alert_floor_usd[key] = max(prev, floor)
        self.alerts.append(dict(
            ts=now,
            kind='gcp_budget_alert_ingested',
            account_id=account.account_id,
            month=month_key,
            threshold_pct=float(threshold_pct),
            raised_floor_usd=self.alert_floor_usd[key],
        ))

    def active_reservations(self, account_id: str, month_key: str | None = None) -> list[Reservation]:
        live_states = {'RESERVED', 'PROVISIONING', 'RUNNING', 'STOPPING', 'CLEANUP_PENDING'}
        return [
            r for r in self.reservations.values()
            if r.account_id == account_id
            and r.state in live_states
            and (month_key is None or r.month_key == month_key)
        ]

    def active_gpus(self, account_id: str) -> int:
        return sum(r.gpu_count for r in self.active_reservations(account_id))

    def monthly_committed_usd(self, account_id: str, month_key: str) -> float:
        key = (account_id, month_key)
        base_floor = max(
            self.settled_month_usd.get(key, 0.0),
            self.billing_reported_gross_usd.get(key, 0.0),
            self.alert_floor_usd.get(key, 0.0),
        )
        escrow = sum(r.reserved_total_usd for r in self.active_reservations(account_id, month_key))
        return round(base_floor + escrow, 4)

    def daily_committed_usd(self, account_id: str, day_key: str) -> float:
        key = (account_id, day_key)
        settled = self.settled_day_usd.get(key, 0.0)
        escrow = sum(r.reserved_total_usd for r in self.active_reservations(account_id) if r.day_key == day_key)
        return round(settled + escrow, 4)

    def remaining_monthly_usd(self, account: AccountConfig, now: float) -> float:
        mk = _month_key(now)
        cap = account.effective_monthly_cap_usd(
            _today_pt(now),
            assume_credit_refresh=bool(self.policy.get('assume_credit_refresh', False)),
        )
        return round(max(0.0, cap - self.monthly_committed_usd(account.account_id, mk)), 4)

    def remaining_daily_usd(self, account: AccountConfig, now: float) -> float:
        dk = _day_key(now)
        dcap = float(account.daily_cap_usd if account.daily_cap_usd is not None else self.policy['daily_cap_usd'])
        return round(max(0.0, dcap - self.daily_committed_usd(account.account_id, dk)), 4)

    def record_zone_stockout(self, zone: str, gpu_model: str, now: float) -> float:
        key = (zone, gpu_model)
        _, strikes = self.zone_cooldown_until.get(key, (0.0, 0))
        strikes += 1
        base = float(self.policy['stockout_cooldown_base_s'])
        cap = float(self.policy['stockout_cooldown_max_s'])
        until = now + min(cap, base * (2 ** (strikes - 1)))
        self.zone_cooldown_until[key] = (until, strikes)
        return until

    def zone_in_cooldown(self, zone: str, gpu_model: str, now: float) -> float:
        until, _ = self.zone_cooldown_until.get((zone, gpu_model), (0.0, 0))
        return max(0.0, until - now)

    def reserve(
        self,
        *,
        account: AccountConfig,
        task: TaskSpec,
        region: str,
        zone: str,
        offering: GpuOffering,
        max_runtime_s: float,
        cost: CostBreakdown,
        now: float,
        pilot_mode: bool,
        reservation_id: str | None = None,
    ) -> Reservation:
        mk = _month_key(now)
        dk = _day_key(now)
        if self.active_gpus(account.account_id) + offering.gpu_count > account.max_concurrent_gpus:
            raise ValueError(f'account {account.account_id} max_concurrent_gpus={account.max_concurrent_gpus} exceeded')
        rem_m = self.remaining_monthly_usd(account, now)
        if cost.total_usd > rem_m + 1e-9:
            raise ValueError(f'monthly_budget_exceeded: need ${cost.total_usd:.2f} > rem ${rem_m:.2f}')
        rem_d = self.remaining_daily_usd(account, now)
        if cost.total_usd > rem_d + 1e-9:
            raise ValueError(f'daily_cap_exceeded: need ${cost.total_usd:.2f} > rem ${rem_d:.2f}')
        rid = reservation_id or f'res-{account.account_id}-{_sanitize_label(task.task_id)[:24]}-{int(now)}-{len(self.reservations)+1}'
        r = Reservation(
            reservation_id=rid,
            account_id=account.account_id,
            project_id=account.project_id,
            task_id=task.task_id,
            region=region,
            zone=zone,
            machine_type=offering.machine_type,
            gpu_model=offering.gpu_model,
            gpu_count=offering.gpu_count,
            disk_gb=task.disk_gb,
            disk_type=task.disk_type,
            est_egress_gb=task.est_egress_gb,
            max_runtime_s=float(max_runtime_s),
            reserved_total_usd=cost.total_usd,
            created_ts=now,
            expires_ts=now + float(max_runtime_s),
            month_key=mk,
            day_key=dk,
            pilot_mode=pilot_mode,
        )
        self.reservations[rid] = r
        if pilot_mode:
            pkey = (account.account_id, offering.gpu_model)
            self.pilot_runs_used[pkey] = self.pilot_runs_used.get(pkey, 0) + 1
        return r

    def settle_confirmed_delete(
        self,
        reservation_id: str,
        *,
        offering: GpuOffering,
        now: float,
        actual_runtime_s: float | None = None,
        actual_egress_gb: float | None = None,
        egress_usd_per_gb: float | None = None,
        never_created: bool = False,
        reason: str = '',
    ) -> float:
        r = self.reservations[reservation_id]
        if never_created:
            r.vm_deleted = True
            r.disks_deleted = True
            r.state = 'RELEASED'
            r.settled_usd = 0.0
            r.finished_ts = now
            r.reason = reason or 'never_created'
            if r.pilot_mode:
                pkey = (r.account_id, r.gpu_model)
                self.pilot_runs_used[pkey] = max(0, self.pilot_runs_used.get(pkey, 1) - 1)
            return 0.0
        if not (r.vm_deleted and r.disks_deleted):
            r.state = 'CLEANUP_PENDING'
            r.reason = reason or 'awaiting_vm_and_disk_delete_confirmation'
            return r.reserved_total_usd
        wall_s = (
            float(actual_runtime_s)
            if actual_runtime_s is not None
            else max(60.0, (now - (r.started_ts or r.created_ts)))
        )
        actual_cost = estimate_all_in_cost(
            offering,
            r.region,
            runtime_s=wall_s,
            disk_gb=r.disk_gb,
            disk_type=r.disk_type,
            est_egress_gb=r.est_egress_gb if actual_egress_gb is None else float(actual_egress_gb),
            egress_usd_per_gb=egress_usd_per_gb,
            policy=self.policy,
            include_safety_margin=True,
        )
        settled = actual_cost.total_usd if actual_cost.total_usd > r.reserved_total_usd else min(r.reserved_total_usd, actual_cost.total_usd)
        r.settled_usd = round(settled, 4)
        r.state = 'DELETED'
        r.finished_ts = now
        r.reason = reason or 'deleted_and_settled'
        mkey = (r.account_id, r.month_key)
        dkey = (r.account_id, r.day_key)
        self.settled_month_usd[mkey] = round(self.settled_month_usd.get(mkey, 0.0) + r.settled_usd, 4)
        self.settled_day_usd[dkey] = round(self.settled_day_usd.get(dkey, 0.0) + r.settled_usd, 4)
        return r.settled_usd

    def to_dict(self) -> dict[str, Any]:
        return dict(
            schema='x-sched-gcp-ledger-v1',
            settled_month_usd={f'{k[0]}|{k[1]}': v for k, v in self.settled_month_usd.items()},
            settled_day_usd={f'{k[0]}|{k[1]}': v for k, v in self.settled_day_usd.items()},
            billing_reported_gross_usd={f'{k[0]}|{k[1]}': v for k, v in self.billing_reported_gross_usd.items()},
            alert_floor_usd={f'{k[0]}|{k[1]}': v for k, v in self.alert_floor_usd.items()},
            pilot_runs_used={f'{k[0]}|{k[1]}': v for k, v in self.pilot_runs_used.items()},
            alerts=list(self.alerts[-100:]),
        )


@dataclass(frozen=True)
class CandidateDecision:
    account: AccountConfig
    region: str
    zone: str
    offering: GpuOffering
    max_runtime_s: float
    pilot_mode: bool
    reserved_cost: CostBreakdown
    expected_cost: CostBreakdown
    score_tuple: tuple[Any, ...]


@dataclass(frozen=True)
class RejectionRecord:
    scope: str
    target: str
    category: str
    reason: str


def check_task_privacy(task: TaskSpec) -> str | None:
    tier = str(task.privacy_tier or '').strip().lower()
    if task.is_clinical or task.sealed or tier in FORBIDDEN_PRIVACY_TIERS or tier not in ALLOWED_PRIVACY_TIERS:
        return f'privacy_tier_blocked: GCP only allows public/Tier-2 non-clinical tasks (got tier={tier!r}, clinical={task.is_clinical}, sealed={task.sealed})'
    return None


def select_candidate(
    task: TaskSpec,
    accounts: list[AccountConfig],
    catalog: list[GpuOffering],
    quotas_by_account: dict[str, dict[str, RegionQuota]],
    capacities_by_account: dict[str, list[ZoneCapacity]],
    ledger: GcpBudgetLedger,
    *,
    now: float,
    allow_disabled_for_dry_run: bool = False,
) -> tuple[CandidateDecision | None, list[CandidateDecision], list[RejectionRecord]]:
    """Select the best safe GCP GPU candidate respecting VRAM priority, quotas, capacity, TTL, and hard budget caps."""
    pol = ledger.policy
    rejections: list[RejectionRecord] = []
    candidates: list[CandidateDecision] = []

    pblock = check_task_privacy(task)
    if pblock:
        rejections.append(RejectionRecord('task', task.task_id, 'privacy_tier_blocked', pblock))
        return None, [], rejections

    today = _today_pt(now)
    for acc in accounts:
        if task.allowed_accounts and acc.account_id not in task.allowed_accounts:
            rejections.append(RejectionRecord('account', acc.account_id, 'account_not_allowed', 'not in task.allowed_accounts'))
            continue
        if not acc.auth_ready:
            rejections.append(RejectionRecord(
                'account', acc.account_id, 'account_auth_not_ready',
                acc.auth_block_reason or 'account auth/2FA not ready',
            ))
            continue
        if not acc.enabled and not allow_disabled_for_dry_run:
            rejections.append(RejectionRecord('account', acc.account_id, 'account_disabled', 'account dispatch disabled (default-off safe mode)'))
            continue
        if not acc.compute_api_enabled:
            rejections.append(RejectionRecord('account', acc.account_id, 'compute_api_disabled', 'Compute Engine API not enabled'))
            continue
        if not acc.billing_linked or not acc.budget_alert_configured:
            rejections.append(RejectionRecord(
                'account', acc.account_id, 'billing_or_budget_unconfigured',
                f'billing_linked={acc.billing_linked}, budget_alert_configured={acc.budget_alert_configured}',
            ))
            continue
        if acc.free_global_gpus() < task.gpus:
            rejections.append(RejectionRecord(
                'account', acc.account_id, 'insufficient_global_gpu_quota',
                f'GPUS_ALL_REGIONS free={acc.free_global_gpus()} < need={task.gpus}',
            ))
            continue
        if ledger.active_gpus(acc.account_id) + task.gpus > acc.max_concurrent_gpus:
            rejections.append(RejectionRecord(
                'account', acc.account_id, 'account_concurrency_full',
                f'active_gpus={ledger.active_gpus(acc.account_id)} + need={task.gpus} > max={acc.max_concurrent_gpus}',
            ))
            continue

        rem_m = ledger.remaining_monthly_usd(acc, now)
        rem_d = ledger.remaining_daily_usd(acc, now)
        if rem_m <= 0.0:
            rejections.append(RejectionRecord(
                'budget', acc.account_id, 'monthly_stop_line_reached',
                f'monthly committed ${ledger.monthly_committed_usd(acc.account_id, _month_key(now)):.2f} >= effective cap ${acc.effective_monthly_cap_usd(today, assume_credit_refresh=bool(pol.get("assume_credit_refresh", False))):.2f}',
            ))
            continue
        if rem_d <= 0.0:
            rejections.append(RejectionRecord(
                'budget', acc.account_id, 'daily_cap_reached',
                f'daily committed ${ledger.daily_committed_usd(acc.account_id, _day_key(now)):.2f} reached daily cap',
            ))
            continue

        acc_quotas = quotas_by_account.get(acc.account_id) or {}
        acc_zones = capacities_by_account.get(acc.account_id) or []
        prefer_large = (
            task.prefer_large_vram
            if task.prefer_large_vram is not None
            else (acc.prefer_large_vram if acc.prefer_large_vram is not None else bool(pol.get('prefer_large_vram', True)))
        )

        for off in catalog:
            if off.provisioning_model.upper() != 'STANDARD' and not pol.get('allow_spot', False):
                rejections.append(RejectionRecord('offering', f'{acc.account_id}/{off.machine_type}', 'spot_forbidden', 'Spot/Preemptible excluded from GCP developer credits'))
                continue
            if task.allowed_gpu_models and off.gpu_model not in task.allowed_gpu_models:
                continue
            if off.gpu_count != task.gpus:
                continue
            if off.usable_vram_gib + 1e-6 < task.vram_gib:
                rejections.append(RejectionRecord('offering', f'{acc.account_id}/{off.machine_type}', 'insufficient_vram', f'usable {off.usable_vram_gib}G < need {task.vram_gib}G'))
                continue
            if off.vcpu < task.min_cpu or off.ram_gib + 1e-6 < task.min_ram_gib:
                rejections.append(RejectionRecord('offering', f'{acc.account_id}/{off.machine_type}', 'insufficient_cpu_ram', f'{off.vcpu}c/{off.ram_gib}G < need {task.min_cpu}c/{task.min_ram_gib}G'))
                continue

            verified_sku = acc.is_sku_credit_verified(off.gpu_model)
            pilot_mode = not verified_sku
            pending_unverified_pilots = [
                gm for (aid, gm), cnt in ledger.pilot_runs_used.items()
                if aid == acc.account_id and cnt >= 1 and not acc.is_sku_credit_verified(gm)
            ]
            if pilot_mode and pending_unverified_pilots:
                rejections.append(RejectionRecord(
                    'budget', f'{acc.account_id}/{off.gpu_model}', 'pilot_verification_pending',
                    f'pilot run already executed on {sorted(pending_unverified_pilots)}; awaiting billing credit-offset confirmation before further unverified GPU trial',
                ))
                continue

            acc_max_rt = float(acc.max_vm_runtime_s if acc.max_vm_runtime_s is not None else pol['max_vm_runtime_s'])
            if pilot_mode:
                acc_max_rt = min(acc_max_rt, float(pol['pilot_max_runtime_s']))
            est_on_gpu_s = max(60.0, task.est_s / max(0.1, off.speed_factor))
            desired_max_s = (
                float(task.max_runtime_s)
                if task.max_runtime_s is not None
                else math.ceil(est_on_gpu_s * float(pol['runtime_pad_mult']))
            )
            eff_max_s = min(desired_max_s, acc_max_rt)
            if eff_max_s < est_on_gpu_s and not task.resumable:
                rejections.append(RejectionRecord(
                    'offering', f'{acc.account_id}/{off.machine_type}', 'exceeds_max_runtime_ttl',
                    f'est {est_on_gpu_s:.0f}s > max_ttl {eff_max_s:.0f}s and non-resumable',
                ))
                continue
            if pilot_mode and est_on_gpu_s > acc_max_rt:
                rejections.append(RejectionRecord(
                    'offering', f'{acc.account_id}/{off.machine_type}', 'exceeds_pilot_ttl',
                    f'pilot_only caps runtime at {acc_max_rt:.0f}s (task est {est_on_gpu_s:.0f}s)',
                ))
                continue

            raw_single_cap = acc.max_single_job_usd if acc.max_single_job_usd is not None else pol.get('max_single_job_usd')
            single_job_cap: float | None = float(raw_single_cap) if raw_single_cap is not None else None
            if pilot_mode:
                p_cap = float(pol['pilot_max_cost_usd'])
                single_job_cap = p_cap if single_job_cap is None else min(single_job_cap, p_cap)

            for zc in acc_zones:
                if off.gpu_model not in zc.available_gpu_models:
                    continue
                if zc.stockout or zc.capacity_score <= 0.0:
                    rejections.append(RejectionRecord('zone', f'{acc.account_id}/{zc.zone}/{off.gpu_model}', 'zone_no_capacity', 'zone reported stockout / capacity=0'))
                    continue
                cd_left = ledger.zone_in_cooldown(zc.zone, off.gpu_model, now)
                if cd_left > 0.0:
                    rejections.append(RejectionRecord('zone', f'{acc.account_id}/{zc.zone}/{off.gpu_model}', 'zone_stockout_cooldown', f'cooldown {cd_left:.0f}s remaining'))
                    continue

                rq = acc_quotas.get(zc.region)
                if rq is None:
                    rejections.append(RejectionRecord('region', f'{acc.account_id}/{zc.region}', 'missing_region_quota', 'no quota snapshot for region'))
                    continue
                if rq.free_gpus(off.gpu_model) < off.gpu_count:
                    rejections.append(RejectionRecord('region', f'{acc.account_id}/{zc.region}/{off.gpu_model}', 'insufficient_gpu_quota', f'free={rq.free_gpus(off.gpu_model)} < need={off.gpu_count}'))
                    continue
                if rq.free_vcpu() < off.vcpu or rq.free_disk_gb() + 1e-6 < task.disk_gb:
                    rejections.append(RejectionRecord('region', f'{acc.account_id}/{zc.region}', 'insufficient_vcpu_or_disk_quota', f'free_vcpu={rq.free_vcpu()}, free_disk={rq.free_disk_gb():.0f}G'))
                    continue

                res_cost = estimate_all_in_cost(
                    off, zc.region,
                    runtime_s=eff_max_s,
                    disk_gb=task.disk_gb,
                    disk_type=task.disk_type,
                    est_egress_gb=task.est_egress_gb,
                    egress_usd_per_gb=rq.egress_usd_per_gb,
                    policy=pol,
                    include_safety_margin=True,
                )
                if single_job_cap is not None and res_cost.total_usd > single_job_cap + 1e-9:
                    rejections.append(RejectionRecord(
                        'budget', f'{acc.account_id}/{zc.zone}/{off.machine_type}', 'exceeds_single_job_cap',
                        f'worst-case ${res_cost.total_usd:.2f} > single-job cap ${single_job_cap:.2f}',
                    ))
                    continue
                if res_cost.total_usd > rem_m + 1e-9 or res_cost.total_usd > rem_d + 1e-9:
                    rejections.append(RejectionRecord(
                        'budget', f'{acc.account_id}/{zc.zone}/{off.machine_type}', 'insufficient_remaining_budget',
                        f'worst-case ${res_cost.total_usd:.2f} > rem_month=${rem_m:.2f} / rem_day=${rem_d:.2f}',
                    ))
                    continue

                exp_cost = estimate_all_in_cost(
                    off, zc.region,
                    runtime_s=min(est_on_gpu_s, eff_max_s),
                    disk_gb=task.disk_gb,
                    disk_type=task.disk_type,
                    est_egress_gb=task.est_egress_gb,
                    egress_usd_per_gb=rq.egress_usd_per_gb,
                    policy=pol,
                    include_safety_margin=False,
                )
                pref_rank = 0
                if task.preferred_regions:
                    pref_rank = task.preferred_regions.index(zc.region) if zc.region in task.preferred_regions else len(task.preferred_regions)
                elif acc.preferred_regions:
                    pref_rank = acc.preferred_regions.index(zc.region) if zc.region in acc.preferred_regions else len(acc.preferred_regions)

                if prefer_large:
                    gpu_pref = (
                        acc.preferred_gpu_models.index(off.gpu_model)
                        if acc.preferred_gpu_models and off.gpu_model in acc.preferred_gpu_models
                        else len(acc.preferred_gpu_models)
                    )
                    # Large-VRAM priority: larger usable VRAM tier (or explicit preferred_gpu_models order)
                    # comes first within budget cap, then lower expected all-in job cost.
                    primary_key = (
                        0 if verified_sku else 1,
                        gpu_pref,
                        round(-off.usable_vram_gib, 2),
                        round(exp_cost.total_usd, 4),
                    )
                else:
                    primary_key = (
                        0 if verified_sku else 1,
                        round(exp_cost.total_usd, 4),
                        0,
                        round(-off.usable_vram_gib, 2),
                    )

                eff_cap_m = max(1e-6, acc.effective_monthly_cap_usd(
                    today, assume_credit_refresh=bool(pol.get('assume_credit_refresh', False)),
                ))
                util_ratio = round(ledger.monthly_committed_usd(acc.account_id, _month_key(now)) / eff_cap_m, 3)

                score_tuple = primary_key + (
                    round(res_cost.total_usd, 4),
                    round(-zc.capacity_score, 3),
                    acc.nearest_verified_expiry(today),
                    util_ratio,          # equal-standing balance across accounts with lower monthly spend first
                    pref_rank,
                    acc.account_id,
                    zc.zone,
                    off.machine_type,
                )
                candidates.append(CandidateDecision(
                    account=acc,
                    region=zc.region,
                    zone=zc.zone,
                    offering=off,
                    max_runtime_s=eff_max_s,
                    pilot_mode=pilot_mode,
                    reserved_cost=res_cost,
                    expected_cost=exp_cost,
                    score_tuple=score_tuple,
                ))

    candidates.sort(key=lambda c: c.score_tuple)
    return (candidates[0] if candidates else None), candidates, rejections


def build_safe_vm_spec(res: Reservation, *, policy: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a pure-data GCP Compute Engine instance spec enforcing every cost & security redline."""
    pol = {**DEFAULT_POLICY, **(policy or {})}
    if not pol.get('require_no_service_account', True):
        raise ValueError('require_no_service_account cannot be disabled')
    if not pol.get('require_auto_delete_disks', True):
        raise ValueError('require_auto_delete_disks cannot be disabled')
    inst_name = f"xk-{_sanitize_label(res.account_id)[:8]}-{_sanitize_label(res.task_id)[:24]}-{int(res.created_ts) % 100000}"[:62].rstrip('-')
    ttl_s = int(math.ceil(res.max_runtime_s))
    guard_s = max(30, ttl_s - 120)
    startup_script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "cleanup() { sync || true; sudo poweroff || poweroff || true; }\n"
        "trap cleanup EXIT ERR INT TERM\n"
        f"timeout --signal=TERM --kill-after=30 {guard_s} /opt/xsched/run_payload.sh\n"
    )
    return {
        'project': res.project_id,
        'zone': res.zone,
        'name': inst_name,
        'machineType': f'zones/{res.zone}/machineTypes/{res.machine_type}',
        'guestAccelerators': [
            {'acceleratorType': f'zones/{res.zone}/acceleratorTypes/{res.gpu_model}', 'acceleratorCount': res.gpu_count}
        ],
        'scheduling': {
            'provisioningModel': 'STANDARD',
            'onHostMaintenance': 'TERMINATE',
            'automaticRestart': False,
            'maxRunDuration': {'seconds': str(ttl_s)},
            'instanceTerminationAction': 'DELETE',
        },
        'serviceAccounts': [],
        'networkInterfaces': [
            {'accessConfigs': [{'name': 'External NAT', 'type': 'ONE_TO_ONE_NAT'}]}
        ],
        'disks': [
            {
                'boot': True,
                'autoDelete': True,
                'initializeParams': {
                    'diskSizeGb': str(int(math.ceil(res.disk_gb))),
                    'diskType': f'zones/{res.zone}/diskTypes/{res.disk_type}',
                    'labels': {
                        MANAGED_LABEL_KEY: MANAGED_LABEL_VAL,
                        'account': _sanitize_label(res.account_id),
                        'reservation-id': _sanitize_label(res.reservation_id),
                        'expires-epoch': str(int(res.expires_ts)),
                    },
                },
            }
        ],
        'labels': {
            MANAGED_LABEL_KEY: MANAGED_LABEL_VAL,
            'account': _sanitize_label(res.account_id),
            'task-id': _sanitize_label(res.task_id),
            'reservation-id': _sanitize_label(res.reservation_id),
            'expires-epoch': str(int(res.expires_ts)),
            'pilot': 'true' if res.pilot_mode else 'false',
        },
        'metadata': {
            'items': [
                {'key': 'startup-script', 'value': startup_script},
                {'key': 'enable-oslogin', 'value': 'FALSE'},
            ]
        },
    }


class GcpBackend(Protocol):
    def create_instance(self, spec: dict[str, Any]) -> tuple[bool, str]: ...
    def delete_instance(self, project: str, zone: str, name: str) -> tuple[bool, str]: ...
    def list_managed_instances(self, project: str) -> list[dict[str, Any]]: ...
    def list_unattached_managed_disks(self, project: str) -> list[dict[str, Any]]: ...
    def delete_disk(self, project: str, zone: str, name: str) -> tuple[bool, str]: ...


class DryRunGcpBackend:
    """Strict non-billing dry-run backend: refuses live cloud creation and never incurs cost."""

    def create_instance(self, spec: dict[str, Any]) -> tuple[bool, str]:
        return False, 'DRY_RUN_NO_CLOUD_CALL'

    def delete_instance(self, project: str, zone: str, name: str) -> tuple[bool, str]:
        return False, 'DRY_RUN_NO_CLOUD_CALL'

    def list_managed_instances(self, project: str) -> list[dict[str, Any]]:
        return []

    def list_unattached_managed_disks(self, project: str) -> list[dict[str, Any]]:
        return []

    def delete_disk(self, project: str, zone: str, name: str) -> tuple[bool, str]:
        return False, 'DRY_RUN_NO_CLOUD_CALL'


class FakeGcpBackend:
    """In-memory deterministic GCP simulator for offline tests (zero network, zero cost)."""

    def __init__(self):
        self.instances: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.unattached_disks: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.fail_create_zones: dict[tuple[str, str], str] = {}
        self.fail_delete_once: set[str] = set()
        self.events: list[tuple[Any, ...]] = []

    def create_instance(self, spec: dict[str, Any]) -> tuple[bool, str]:
        zone = spec['zone']
        gpu_model = spec['guestAccelerators'][0]['acceleratorType'].rsplit('/', 1)[-1]
        if (zone, gpu_model) in self.fail_create_zones:
            err = self.fail_create_zones[(zone, gpu_model)]
            self.events.append(('create_failed', zone, gpu_model, err))
            return False, err
        key = (spec['project'], zone, spec['name'])
        self.instances[key] = dict(
            project=spec['project'],
            zone=zone,
            name=spec['name'],
            status='RUNNING',
            labels=dict(spec['labels']),
            auto_delete=all(d.get('autoDelete') for d in spec['disks']),
            max_run_s=int(spec['scheduling']['maxRunDuration']['seconds']),
            service_accounts=list(spec['serviceAccounts']),
        )
        self.events.append(('created', key))
        return True, 'OK'

    def delete_instance(self, project: str, zone: str, name: str) -> tuple[bool, str]:
        if name in self.fail_delete_once:
            self.fail_delete_once.remove(name)
            self.events.append(('delete_failed_transient', name))
            return False, 'TRANSIENT_API_ERROR'
        key = (project, zone, name)
        inst = self.instances.pop(key, None)
        if inst and not inst.get('auto_delete', True):
            self.unattached_disks[(project, zone, f'{name}-boot')] = dict(
                project=project, zone=zone, name=f'{name}-boot', labels=dict(inst['labels']),
            )
        self.events.append(('deleted', key))
        return True, 'OK'

    def list_managed_instances(self, project: str) -> list[dict[str, Any]]:
        return [
            dict(v) for (proj, _, _), v in self.instances.items()
            if proj == project and v.get('labels', {}).get(MANAGED_LABEL_KEY) == MANAGED_LABEL_VAL
        ]

    def list_unattached_managed_disks(self, project: str) -> list[dict[str, Any]]:
        return [
            dict(v) for (proj, _, _), v in self.unattached_disks.items()
            if proj == project and v.get('labels', {}).get(MANAGED_LABEL_KEY) == MANAGED_LABEL_VAL
        ]

    def delete_disk(self, project: str, zone: str, name: str) -> tuple[bool, str]:
        self.unattached_disks.pop((project, zone, name), None)
        self.events.append(('disk_deleted', (project, zone, name)))
        return True, 'OK'


class GcpLifecycleManager:
    """Manages launch, TTL watchdogs, failure teardown, settlement, and idempotent orphan reaping."""

    def __init__(self, backend: GcpBackend, ledger: GcpBudgetLedger, catalog: list[GpuOffering], *, dry_run: bool = True):
        self.backend = backend
        self.ledger = ledger
        self.catalog_by_key = {(o.machine_type, o.gpu_model): o for o in catalog}
        self.dry_run = bool(dry_run)

    def _offering_for(self, res: Reservation) -> GpuOffering:
        return self.catalog_by_key[(res.machine_type, res.gpu_model)]

    def launch(self, decision: CandidateDecision, task: TaskSpec, *, now: float) -> tuple[bool, Reservation, str]:
        if self.dry_run or decision.account.dry_run or not decision.account.enabled:
            res = Reservation(
                reservation_id=f'dryrun-{decision.account.account_id}-{_sanitize_label(task.task_id)[:24]}-{int(now)}',
                account_id=decision.account.account_id,
                project_id=decision.account.project_id,
                task_id=task.task_id,
                region=decision.region,
                zone=decision.zone,
                machine_type=decision.offering.machine_type,
                gpu_model=decision.offering.gpu_model,
                gpu_count=decision.offering.gpu_count,
                disk_gb=task.disk_gb,
                disk_type=task.disk_type,
                est_egress_gb=task.est_egress_gb,
                max_runtime_s=decision.max_runtime_s,
                reserved_total_usd=decision.reserved_cost.total_usd,
                created_ts=now,
                expires_ts=now + decision.max_runtime_s,
                month_key=_month_key(now),
                day_key=_day_key(now),
                pilot_mode=decision.pilot_mode,
                state='DRY_RUN',
                reason='dry_run_or_disabled',
            )
            return False, res, 'DRY_RUN_NO_CLOUD_CALL'

        res = self.ledger.reserve(
            account=decision.account,
            task=task,
            region=decision.region,
            zone=decision.zone,
            offering=decision.offering,
            max_runtime_s=decision.max_runtime_s,
            cost=decision.reserved_cost,
            now=now,
            pilot_mode=decision.pilot_mode,
        )
        res.state = 'PROVISIONING'
        spec = build_safe_vm_spec(res, policy=self.ledger.policy)
        res.instance_name = spec['name']
        ok, msg = self.backend.create_instance(spec)
        if not ok:
            if 'ZONE_RESOURCE_POOL_EXHAUSTED' in msg or 'STOCKOUT' in msg:
                self.ledger.record_zone_stockout(res.zone, res.gpu_model, now)
            self.ledger.settle_confirmed_delete(
                res.reservation_id,
                offering=decision.offering,
                now=now,
                never_created=True,
                reason=f'create_failed:{msg}',
            )
            return False, res, msg
        res.state = 'RUNNING'
        res.started_ts = now
        res.last_hb_ts = now
        return True, res, 'RUNNING'

    def teardown(
        self,
        reservation_id: str,
        *,
        now: float,
        reason: str,
        actual_egress_gb: float | None = None,
    ) -> tuple[bool, float]:
        res = self.ledger.reservations[reservation_id]
        res.state = 'STOPPING'
        ok, msg = self.backend.delete_instance(res.project_id, res.zone, res.instance_name)
        if not ok:
            res.vm_deleted = False
            res.disks_deleted = False
            settled = self.ledger.settle_confirmed_delete(
                reservation_id,
                offering=self._offering_for(res),
                now=now,
                reason=f'delete_failed:{msg}',
            )
            self.ledger.alerts.append(dict(
                ts=now,
                kind='gcp_teardown_failed_escrow_locked',
                reservation_id=reservation_id,
                instance=res.instance_name,
                error=msg,
            ))
            return False, settled

        orphan_disks = [
            d for d in self.backend.list_unattached_managed_disks(res.project_id)
            if d.get('labels', {}).get('reservation-id') == _sanitize_label(res.reservation_id)
        ]
        disks_ok = True
        for d in orphan_disks:
            dok, _ = self.backend.delete_disk(res.project_id, d['zone'], d['name'])
            if not dok:
                disks_ok = False
        res.vm_deleted = True
        res.disks_deleted = disks_ok
        settled = self.ledger.settle_confirmed_delete(
            reservation_id,
            offering=self._offering_for(res),
            now=now,
            actual_egress_gb=actual_egress_gb,
            reason=reason,
        )
        return disks_ok, settled

    def enforce_watchdogs(self, *, now: float) -> list[str]:
        reaped: list[str] = []
        hb_to = float(self.ledger.policy['hb_timeout_s'])
        for res in list(self.ledger.reservations.values()):
            if res.state == 'CLEANUP_PENDING':
                ok, _ = self.teardown(res.reservation_id, now=now, reason='retry_cleanup_pending')
                if ok:
                    reaped.append(res.reservation_id)
                continue
            if res.state != 'RUNNING':
                continue
            if now >= res.expires_ts:
                self.teardown(res.reservation_id, now=now, reason='ttl_max_runtime_exceeded')
                reaped.append(res.reservation_id)
            elif res.last_hb_ts is not None and (now - res.last_hb_ts) > hb_to:
                self.teardown(res.reservation_id, now=now, reason='heartbeat_timeout_cleanup')
                reaped.append(res.reservation_id)
        return reaped

    def reap_orphans(self, accounts: list[AccountConfig], *, now: float) -> dict[str, list[str]]:
        reaped_vms: list[str] = []
        reaped_disks: list[str] = []
        if self.dry_run:
            return dict(vms=reaped_vms, disks=reaped_disks)
        live_rids = {
            _sanitize_label(r.reservation_id)
            for r in self.ledger.reservations.values()
            if r.state in ('PROVISIONING', 'RUNNING', 'STOPPING')
        }
        for acc in accounts:
            if not acc.auth_ready:
                continue
            for inst in self.backend.list_managed_instances(acc.project_id):
                labels = inst.get('labels') or {}
                rid = labels.get('reservation-id', '')
                exp = int(labels.get('expires-epoch') or 0)
                status = str(inst.get('status') or '').upper()
                should_reap = (
                    status in ('TERMINATED', 'STOPPED', 'SUSPENDED')
                    or (exp > 0 and now >= exp)
                    or (rid not in live_rids)
                )
                if should_reap:
                    ok, _ = self.backend.delete_instance(acc.project_id, inst['zone'], inst['name'])
                    if ok:
                        reaped_vms.append(f"{acc.project_id}/{inst['zone']}/{inst['name']}")
            for disk in self.backend.list_unattached_managed_disks(acc.project_id):
                ok, _ = self.backend.delete_disk(acc.project_id, disk['zone'], disk['name'])
                if ok:
                    reaped_disks.append(f"{acc.project_id}/{disk['zone']}/{disk['name']}")
        return dict(vms=reaped_vms, disks=reaped_disks)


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
        sid = slot.get('id', '') if isinstance(slot, dict) else getattr(slot, 'id', '')
        if self.dry_run or not self.enabled:
            return dict(ok=False, rc=-2, out='gcp provider is in default-disabled/dry-run mode (no cloud call)', slot=sid, kind='acquire')
        return dict(ok=False, rc=-2, out='gcp live backend requires explicit operator-approved credential hook', slot=sid, kind='acquire')

    def release(self, slot: Any) -> dict:
        sid = slot.get('id', '') if isinstance(slot, dict) else getattr(slot, 'id', '')
        if self.dry_run or not self.enabled:
            return dict(ok=False, rc=-2, out='gcp provider is in default-disabled/dry-run mode (no cloud call)', slot=sid, kind='release')
        return dict(ok=False, rc=-2, out='gcp live backend requires explicit operator-approved credential hook', slot=sid, kind='release')
