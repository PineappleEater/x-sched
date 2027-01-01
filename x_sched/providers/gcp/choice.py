"""Google Cloud: which machine to take for a task, in which zone and on which account, and why the others were not taken."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .budget import AccountConfig, GcpBudgetLedger, day_key, month_key, pacific_date
from .prices import CostBreakdown, GpuOffering, RegionQuota, TaskSpec, ZoneCapacity, estimate_all_in_cost

ALLOWED_PRIVACY_TIERS = frozenset({'public', 'tier2', 'normal'})
FORBIDDEN_PRIVACY_TIERS = frozenset({'tier0', 'tier1', 'clinical', 'restricted', 'sealed'})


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
    egress_usd_per_gb: float | None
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


@dataclass(frozen=True)
class _OpenAccount:
    """An account that may take the task, with the money and the machines that it has."""
    config: AccountConfig
    month_left_usd: float
    day_left_usd: float
    quotas: dict[str, RegionQuota]
    zones: list[ZoneCapacity]
    prefer_large_vram: bool


@dataclass(frozen=True)
class _PlannedRun:
    """The task on one kind of machine of an account, before a zone is chosen."""
    offering: GpuOffering
    pilot_mode: bool                # the first trial of a GPU whose cost is not yet known to be covered by credits
    gpu_s: float                    # how long the task is expected to take on this GPU
    max_runtime_s: float            # when the machine is deleted at the latest
    job_cap_usd: float | None


def _why_account_is_not_ready(task: TaskSpec, account: AccountConfig, ledger: GcpBudgetLedger, allow_disabled: bool) -> tuple[str, str] | None:
    """(category, reason) if the account cannot take the task, whatever money it has."""
    if task.allowed_accounts and account.account_id not in task.allowed_accounts:
        return 'account_not_allowed', 'not in task.allowed_accounts'
    if not account.auth_ready:
        return 'account_auth_not_ready', account.auth_block_reason or 'account auth/2FA not ready'
    if not account.enabled and not allow_disabled:
        return 'account_disabled', 'account dispatch disabled (default-off safe mode)'
    if not account.compute_api_enabled:
        return 'compute_api_disabled', 'Compute Engine API not enabled'
    if not account.billing_linked or not account.budget_alert_configured:
        return 'billing_or_budget_unconfigured', f'billing_linked={account.billing_linked}, budget_alert_configured={account.budget_alert_configured}'
    if account.free_global_gpus() < task.gpus:
        return 'insufficient_global_gpu_quota', f'GPUS_ALL_REGIONS free={account.free_global_gpus()} < need={task.gpus}'
    if ledger.active_gpus(account.account_id) + task.gpus > account.max_concurrent_gpus:
        return 'account_concurrency_full', f'active_gpus={ledger.active_gpus(account.account_id)} + need={task.gpus} > max={account.max_concurrent_gpus}'
    return None


def _why_hardware_is_too_small(task: TaskSpec, offering: GpuOffering) -> tuple[str, str] | None:
    if offering.usable_vram_gib + 1e-6 < task.vram_gib:
        return 'insufficient_vram', f'usable {offering.usable_vram_gib}G < need {task.vram_gib}G'
    if offering.vcpu < task.min_cpu or offering.ram_gib + 1e-6 < task.min_ram_gib:
        return 'insufficient_cpu_ram', f'{offering.vcpu}c/{offering.ram_gib}G < need {task.min_cpu}c/{task.min_ram_gib}G'
    return None


def _why_zone_is_out(zone: ZoneCapacity, gpu_model: str, ledger: GcpBudgetLedger, now: float) -> tuple[str, str] | None:
    if zone.stockout or zone.capacity_score <= 0.0:
        return 'zone_no_capacity', 'zone reported stockout / capacity=0'
    cooldown_left = ledger.zone_in_cooldown(zone.zone, gpu_model, now)
    if cooldown_left > 0.0:
        return 'zone_stockout_cooldown', f'cooldown {cooldown_left:.0f}s remaining'
    return None


def _why_too_expensive(worst_usd: float, job_cap_usd: float | None, account: _OpenAccount) -> tuple[str, str] | None:
    """(category, reason) if the most that the run can cost is over the cap for one job or over what the account has left."""
    if job_cap_usd is not None and worst_usd > job_cap_usd + 1e-9:
        return 'exceeds_single_job_cap', f'worst-case ${worst_usd:.2f} > single-job cap ${job_cap_usd:.2f}'
    if worst_usd > account.month_left_usd + 1e-9 or worst_usd > account.day_left_usd + 1e-9:
        return 'insufficient_remaining_budget', f'worst-case ${worst_usd:.2f} > rem_month=${account.month_left_usd:.2f} / rem_day=${account.day_left_usd:.2f}'
    return None


def _rank(name: str, preferred: tuple[str, ...]) -> int:
    """The place of a name in a list of preferences. Names that are not in it come after all that are."""
    return preferred.index(name) if name in preferred else len(preferred)


class _Search:
    """One call of `select_candidate`: what it looks for, and what it has found so far."""

    def __init__(self, task: TaskSpec, ledger: GcpBudgetLedger, now: float, allow_disabled: bool):
        self.task = task
        self.ledger = ledger
        self.policy = ledger.policy
        self.now = now
        self.today = pacific_date(now)
        self.allow_disabled = allow_disabled
        self.candidates: list[CandidateDecision] = []
        self.rejections: list[RejectionRecord] = []

    def reject(self, scope: str, target: str, category: str, reason: str) -> None:
        self.rejections.append(RejectionRecord(scope, target, category, reason))

    def open_account(
        self,
        account: AccountConfig,
        quotas_by_account: dict[str, dict[str, RegionQuota]],
        capacities_by_account: dict[str, list[ZoneCapacity]],
    ) -> _OpenAccount | None:
        """The account with its money and machines, or None if it cannot take the task."""
        if why := _why_account_is_not_ready(self.task, account, self.ledger, self.allow_disabled):
            return self.reject('account', account.account_id, *why)
        month_left = self.ledger.remaining_monthly_usd(account, self.now)
        day_left = self.ledger.remaining_daily_usd(account, self.now)
        if month_left <= 0.0:
            committed = self.ledger.monthly_committed_usd(account.account_id, month_key(self.now))
            cap = self.ledger.monthly_cap_usd(account, self.today)
            return self.reject('budget', account.account_id, 'monthly_stop_line_reached', f'monthly committed ${committed:.2f} >= effective cap ${cap:.2f}')
        if day_left <= 0.0:
            committed = self.ledger.daily_committed_usd(account.account_id, day_key(self.now))
            return self.reject('budget', account.account_id, 'daily_cap_reached', f'daily committed ${committed:.2f} reached daily cap')
        prefer_large = (
            self.task.prefer_large_vram
            if self.task.prefer_large_vram is not None
            else (account.prefer_large_vram if account.prefer_large_vram is not None else bool(self.policy.get('prefer_large_vram', True)))
        )
        quotas = quotas_by_account.get(account.account_id) or {}
        zones = capacities_by_account.get(account.account_id) or []
        return _OpenAccount(account, month_left, day_left, quotas, zones, prefer_large)

    def plan_run(self, account: AccountConfig, offering: GpuOffering) -> _PlannedRun | None:
        """How the task would run on this kind of machine, or None if it should not run on it."""
        task, policy = self.task, self.policy
        target = f'{account.account_id}/{offering.machine_type}'
        if offering.provisioning_model.upper() != 'STANDARD':
            return self.reject('offering', target, 'spot_forbidden', 'Spot/Preemptible excluded from GCP developer credits')
        if (task.allowed_gpu_models and offering.gpu_model not in task.allowed_gpu_models) or offering.gpu_count != task.gpus:
            return None                 # not what the task asks for, which is no reason worth listing
        if why := _why_hardware_is_too_small(task, offering):
            return self.reject('offering', target, *why)

        pilot_mode = not account.is_sku_credit_verified(offering.gpu_model)
        if pilot_mode and (tried := self._unconfirmed_pilots(account)):
            return self.reject(
                'budget', f'{account.account_id}/{offering.gpu_model}', 'pilot_verification_pending',
                f'pilot run already executed on {sorted(tried)}; awaiting billing credit-offset confirmation before further unverified GPU trial',
            )

        longest_s = float(account.max_vm_runtime_s if account.max_vm_runtime_s is not None else policy['max_vm_runtime_s'])
        if pilot_mode:
            longest_s = min(longest_s, float(policy['pilot_max_runtime_s']))
        gpu_s = max(60.0, task.est_s / max(0.1, offering.speed_factor))
        wanted_s = float(task.max_runtime_s) if task.max_runtime_s is not None else math.ceil(gpu_s * float(policy['runtime_pad_mult']))
        max_runtime_s = min(wanted_s, longest_s)
        if max_runtime_s < gpu_s and not task.resumable:
            return self.reject('offering', target, 'exceeds_max_runtime_ttl', f'est {gpu_s:.0f}s > max_ttl {max_runtime_s:.0f}s and non-resumable')
        if pilot_mode and gpu_s > longest_s:
            return self.reject('offering', target, 'exceeds_pilot_ttl', f'pilot_only caps runtime at {longest_s:.0f}s (task est {gpu_s:.0f}s)')
        return _PlannedRun(offering, pilot_mode, gpu_s, max_runtime_s, self._job_cap_usd(account, pilot_mode))

    def _unconfirmed_pilots(self, account: AccountConfig) -> list[str]:
        """GPU models that had a pilot run on this account and whose credit offset is still not confirmed."""
        return [
            gpu_model for (account_id, gpu_model), runs in self.ledger.pilot_runs_used.items()
            if account_id == account.account_id and runs >= 1 and not account.is_sku_credit_verified(gpu_model)
        ]

    def _job_cap_usd(self, account: AccountConfig, pilot_mode: bool) -> float | None:
        """The most that one job may cost, or None if only the caps of the day and month limit it."""
        cap = account.max_single_job_usd if account.max_single_job_usd is not None else self.policy.get('max_single_job_usd')
        cap = float(cap) if cap is not None else None
        if pilot_mode:
            pilot_cap = float(self.policy['pilot_max_cost_usd'])
            cap = pilot_cap if cap is None else min(cap, pilot_cap)
        return cap

    def consider_zone(self, account: _OpenAccount, run: _PlannedRun, zone: ZoneCapacity) -> None:
        """Add the zone to the candidates, or to the rejections with the first thing that is in the way."""
        config, offering = account.config, run.offering
        if why := _why_zone_is_out(zone, offering.gpu_model, self.ledger, self.now):
            return self.reject('zone', f'{config.account_id}/{zone.zone}/{offering.gpu_model}', *why)
        region = f'{config.account_id}/{zone.region}'
        quota = account.quotas.get(zone.region)
        if quota is None:
            return self.reject('region', region, 'missing_region_quota', 'no quota snapshot for region')
        if quota.free_gpus(offering.gpu_model) < offering.gpu_count:
            short = f'free={quota.free_gpus(offering.gpu_model)} < need={offering.gpu_count}'
            return self.reject('region', f'{region}/{offering.gpu_model}', 'insufficient_gpu_quota', short)
        if quota.free_vcpu() < offering.vcpu or quota.free_disk_gb() + 1e-6 < self.task.disk_gb:
            short = f'free_vcpu={quota.free_vcpu()}, free_disk={quota.free_disk_gb():.0f}G'
            return self.reject('region', region, 'insufficient_vcpu_or_disk_quota', short)

        worst = self._cost(offering, quota, zone.region, run.max_runtime_s, include_safety_margin=True)
        if why := _why_too_expensive(worst.total_usd, run.job_cap_usd, account):
            return self.reject('budget', f'{config.account_id}/{zone.zone}/{offering.machine_type}', *why)
        expected = self._cost(offering, quota, zone.region, min(run.gpu_s, run.max_runtime_s), include_safety_margin=False)
        self.candidates.append(CandidateDecision(
            account=config,
            region=zone.region,
            zone=zone.zone,
            offering=offering,
            max_runtime_s=run.max_runtime_s,
            pilot_mode=run.pilot_mode,
            reserved_cost=worst,
            expected_cost=expected,
            egress_usd_per_gb=quota.egress_usd_per_gb,
            score_tuple=self._score(account, run, zone, worst, expected),
        ))

    def _cost(self, offering: GpuOffering, quota: RegionQuota, region: str, runtime_s: float, *, include_safety_margin: bool) -> CostBreakdown:
        return estimate_all_in_cost(
            offering, region,
            runtime_s=runtime_s,
            disk_gb=self.task.disk_gb,
            disk_type=self.task.disk_type,
            est_egress_gb=self.task.est_egress_gb,
            egress_usd_per_gb=quota.egress_usd_per_gb,
            policy=self.policy,
            include_safety_margin=include_safety_margin,
        )

    def _score(self, account: _OpenAccount, run: _PlannedRun, zone: ZoneCapacity, worst: CostBreakdown, expected: CostBreakdown) -> tuple[Any, ...]:
        """The order of the candidates: the smallest tuple is taken."""
        config, offering = account.config, run.offering
        region_rank = _rank(zone.region, self.task.preferred_regions or config.preferred_regions or ())
        unverified = 1 if run.pilot_mode else 0
        vram = round(-offering.usable_vram_gib, 2)
        expected_usd = round(expected.total_usd, 4)
        if account.prefer_large_vram:
            # Large-VRAM priority: larger usable VRAM tier (or explicit preferred_gpu_models order)
            # comes first within budget cap, then lower expected all-in job cost.
            first = (unverified, _rank(offering.gpu_model, config.preferred_gpu_models), vram, expected_usd)
        else:
            first = (unverified, expected_usd, 0, vram)
        cap = max(1e-6, self.ledger.monthly_cap_usd(config, self.today))
        used_share = round(self.ledger.monthly_committed_usd(config.account_id, month_key(self.now)) / cap, 3)
        return first + (
            round(worst.total_usd, 4),
            round(-zone.capacity_score, 3),
            config.nearest_verified_expiry(self.today),
            used_share,          # equal-standing balance across accounts with lower monthly spend first
            region_rank,
            config.account_id,
            zone.zone,
            offering.machine_type,
        )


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
    """Select the best safe GCP GPU candidate respecting VRAM priority, quotas, capacity, TTL, and hard budget caps.

    Returns the best one (or None), all candidates from best to worst, and why everything else was not taken.
    """
    if blocked := check_task_privacy(task):
        return None, [], [RejectionRecord('task', task.task_id, 'privacy_tier_blocked', blocked)]
    search = _Search(task, ledger, now, allow_disabled_for_dry_run)
    for config in accounts:
        account = search.open_account(config, quotas_by_account, capacities_by_account)
        if account is None:
            continue
        for offering in catalog:
            run = search.plan_run(config, offering)
            if run is None:
                continue
            for zone in account.zones:
                if offering.gpu_model in zone.available_gpu_models:
                    search.consider_zone(account, run, zone)
    search.candidates.sort(key=lambda c: c.score_tuple)
    return (search.candidates[0] if search.candidates else None), search.candidates, search.rejections
