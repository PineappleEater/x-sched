"""Google Cloud: the machines to rent, what a task asks for, what a run costs, and the default rules."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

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


def estimate_all_in_cost(
    offering: GpuOffering,
    region: str,
    *,
    runtime_s: float,
    disk_s: float = 0.0,
    disk_gb: float,
    disk_type: str = 'pd-balanced',
    est_egress_gb: float = 0.0,
    egress_usd_per_gb: float | None = None,
    policy: dict[str, Any] | None = None,
    disk_rates: dict[str, float] | None = None,
    include_safety_margin: bool = True,
) -> CostBreakdown:
    """Compute all-in GCP cost: compute + disk + ephemeral IPv4 + egress + tax + safety margin.

    `disk_s` is for disks that exist for longer than the machine.
    """
    pol = {**DEFAULT_POLICY, **(policy or {})}
    drates = {**DEFAULT_DISK_RATES, **(disk_rates or {})}
    pad_s = float(pol['boot_teardown_pad_s'])
    billed_s = max(60.0, float(runtime_s) + pad_s)
    billed_h = billed_s / 3600.0

    compute_usd = billed_h * offering.hourly_usd(region)
    disk_rate = float(drates.get(disk_type, drates['pd-balanced']))
    disk_h = max(billed_h, float(disk_s) / 3600.0) + float(pol['disk_cleanup_pad_h'])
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
