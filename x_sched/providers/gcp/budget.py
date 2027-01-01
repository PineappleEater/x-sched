"""Google Cloud: the accounts, what has been reserved and spent, and the caps that a new run must stay under."""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from typing import Any

from .prices import DEFAULT_POLICY, CostBreakdown, GpuOffering, TaskSpec, estimate_all_in_cost


def as_label(val: str) -> str:
    cleaned = re.sub(r'[^a-z0-9_-]+', '-', str(val or '').lower()).strip('-_')
    return (cleaned or 'unknown')[:63]


def pacific_date(ts: float) -> dt.date:
    """The date in California, where the months of Google Cloud begin and end. It is an hour behind in summer."""
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone(dt.timedelta(hours=-8))).date()


def day_key(ts: float) -> str:
    return pacific_date(ts).isoformat()


def month_key(ts: float) -> str:
    return day_key(ts)[:7]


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
    egress_usd_per_gb: float | None        # None: the rate in the rules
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
    vm_deleted_ts: float | None = None
    disks_deleted: bool = False
    last_hb_ts: float | None = None
    reason: str = ''

    @classmethod
    def for_task(
        cls,
        task: TaskSpec,
        account: AccountConfig,
        offering: GpuOffering,
        *,
        reservation_id: str,
        region: str,
        zone: str,
        max_runtime_s: float,
        reserved_total_usd: float,
        egress_usd_per_gb: float | None,
        now: float,
        pilot_mode: bool,
    ) -> Reservation:
        """A new record in state RESERVED. It is in no ledger yet."""
        return cls(
            reservation_id=reservation_id,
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
            egress_usd_per_gb=egress_usd_per_gb,
            max_runtime_s=max_runtime_s,
            reserved_total_usd=reserved_total_usd,
            created_ts=now,
            expires_ts=now + max_runtime_s,
            month_key=month_key(now),
            day_key=day_key(now),
            pilot_mode=pilot_mode,
        )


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

    def monthly_cap_usd(self, account: AccountConfig, today: dt.date) -> float:
        """What the account may spend in a month, under the rules of this ledger."""
        return account.effective_monthly_cap_usd(today, assume_credit_refresh=bool(self.policy.get('assume_credit_refresh', False)))

    def remaining_monthly_usd(self, account: AccountConfig, now: float) -> float:
        mk = month_key(now)
        cap = self.monthly_cap_usd(account, pacific_date(now))
        return round(max(0.0, cap - self.monthly_committed_usd(account.account_id, mk)), 4)

    def remaining_daily_usd(self, account: AccountConfig, now: float) -> float:
        dk = day_key(now)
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
        egress_usd_per_gb: float | None = None,
        reservation_id: str | None = None,
    ) -> Reservation:
        if self.active_gpus(account.account_id) + offering.gpu_count > account.max_concurrent_gpus:
            raise ValueError(f'account {account.account_id} max_concurrent_gpus={account.max_concurrent_gpus} exceeded')
        rem_m = self.remaining_monthly_usd(account, now)
        if cost.total_usd > rem_m + 1e-9:
            raise ValueError(f'monthly_budget_exceeded: need ${cost.total_usd:.2f} > rem ${rem_m:.2f}')
        rem_d = self.remaining_daily_usd(account, now)
        if cost.total_usd > rem_d + 1e-9:
            raise ValueError(f'daily_cap_exceeded: need ${cost.total_usd:.2f} > rem ${rem_d:.2f}')
        rid = reservation_id or f'res-{account.account_id}-{as_label(task.task_id)[:24]}-{int(now)}-{len(self.reservations)+1}'
        r = Reservation.for_task(
            task, account, offering, reservation_id=rid, region=region, zone=zone, max_runtime_s=float(max_runtime_s),
            reserved_total_usd=cost.total_usd, egress_usd_per_gb=egress_usd_per_gb, now=now, pilot_mode=pilot_mode,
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
        actual_egress_gb: float | None = None,
        never_created: bool = False,
        reason: str = '',
    ) -> float:
        """Replace what was reserved by what the run has cost, once its machine and disks are gone. Return the amount.

        A disk that is deleted later than the machine costs more, but not the price of the machine.
        """
        r = self.reservations[reservation_id]
        if r.settled_usd is not None:
            return r.settled_usd
        if never_created:
            r.vm_deleted_ts = now
            r.disks_deleted = True
            r.state = 'RELEASED'
            r.settled_usd = 0.0
            r.finished_ts = now
            r.reason = reason or 'never_created'
            if r.pilot_mode:
                pkey = (r.account_id, r.gpu_model)
                self.pilot_runs_used[pkey] = max(0, self.pilot_runs_used.get(pkey, 1) - 1)
            return 0.0
        if r.vm_deleted_ts is None or not r.disks_deleted:
            r.state = 'CLEANUP_PENDING'
            r.reason = reason or 'awaiting_vm_and_disk_delete_confirmation'
            return r.reserved_total_usd
        started = r.started_ts or r.created_ts
        actual_cost = estimate_all_in_cost(
            offering,
            r.region,
            runtime_s=max(60.0, r.vm_deleted_ts - started),
            disk_s=now - started,
            disk_gb=r.disk_gb,
            disk_type=r.disk_type,
            est_egress_gb=r.est_egress_gb if actual_egress_gb is None else float(actual_egress_gb),
            egress_usd_per_gb=r.egress_usd_per_gb,
            policy=self.policy,
            include_safety_margin=True,
        )
        r.settled_usd = actual_cost.total_usd
        r.state = 'DELETED'
        r.finished_ts = now
        r.reason = reason or 'deleted_and_settled'
        mkey = (r.account_id, r.month_key)
        dkey = (r.account_id, r.day_key)
        self.settled_month_usd[mkey] = round(self.settled_month_usd.get(mkey, 0.0) + r.settled_usd, 4)
        self.settled_day_usd[dkey] = round(self.settled_day_usd.get(dkey, 0.0) + r.settled_usd, 4)
        return r.settled_usd

    def to_dict(self) -> dict[str, Any]:
        def by_name(totals: dict[tuple[str, str], Any]) -> dict[str, Any]:
            return {f'{k[0]}|{k[1]}': v for k, v in totals.items()}

        return dict(
            schema='x-sched-gcp-ledger-v1',
            settled_month_usd=by_name(self.settled_month_usd),
            settled_day_usd=by_name(self.settled_day_usd),
            billing_reported_gross_usd=by_name(self.billing_reported_gross_usd),
            alert_floor_usd=by_name(self.alert_floor_usd),
            pilot_runs_used=by_name(self.pilot_runs_used),
            alerts=list(self.alerts[-100:]),
        )
