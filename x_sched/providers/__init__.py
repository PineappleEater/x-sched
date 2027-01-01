"""Elastic compute provider plugin package (`Provider`, `ProviderRegistry`, `ColabProvider`, `GcpProvider`, `ShellProvider`)."""
from __future__ import annotations

from .base import Provider, ProviderRegistry
from .colab import (
    COLAB_AUTO,
    COLAB_BACKOFF_MAX,
    COLAB_BACKOFF_S,
    COLAB_BIG,
    COLAB_DENY_INPUTS,
    COLAB_HELPERS,
    COLAB_MAX_UPLOAD_MIB,
    COLAB_POOL,
    COLAB_RELAY_POOL,
    COLAB_STAGE_MAX,
    RC_ENV,
    RC_STAGE,
    ColabProvider,
    colab_denied,
    colab_static_block,
    colab_work_reads,
    script_data_mounts,
    script_unaliased_abs_paths,
)
from .gcp import GcpProvider, load_gcp_config
from .gcp.budget import AccountConfig as GcpAccountConfig, GcpBudgetLedger, Reservation as GcpReservation
from .gcp.choice import CandidateDecision as GcpCandidateDecision, select_candidate as select_gcp_candidate
from .gcp.machines import DryRunGcpBackend, FakeGcpBackend, GcpLifecycleManager, build_safe_vm_spec as build_safe_gcp_vm_spec
from .gcp.prices import (
    CostBreakdown as GcpCostBreakdown,
    GpuOffering as GcpGpuOffering,
    RegionQuota as GcpRegionQuota,
    TaskSpec as GcpTaskSpec,
    ZoneCapacity as GcpZoneCapacity,
    estimate_all_in_cost as estimate_gcp_all_in_cost,
)
from .shell import ShellProvider, build_shell_providers

__all__ = [
    'Provider',
    'ProviderRegistry',
    'ColabProvider',
    'GcpProvider',
    'GcpAccountConfig',
    'GcpBudgetLedger',
    'GcpCandidateDecision',
    'GcpCostBreakdown',
    'GcpGpuOffering',
    'GcpLifecycleManager',
    'GcpRegionQuota',
    'GcpReservation',
    'GcpTaskSpec',
    'GcpZoneCapacity',
    'DryRunGcpBackend',
    'FakeGcpBackend',
    'build_safe_gcp_vm_spec',
    'estimate_gcp_all_in_cost',
    'load_gcp_config',
    'select_gcp_candidate',
    'ShellProvider',
    'build_shell_providers',
    'COLAB_POOL',
    'COLAB_AUTO',
    'COLAB_HELPERS',
    'COLAB_RELAY_POOL',
    'COLAB_DENY_INPUTS',
    'COLAB_MAX_UPLOAD_MIB',
    'COLAB_BIG',
    'COLAB_STAGE_MAX',
    'COLAB_BACKOFF_S',
    'COLAB_BACKOFF_MAX',
    'RC_STAGE',
    'RC_ENV',
    'colab_static_block',
    'colab_work_reads',
    'colab_denied',
    'script_data_mounts',
    'script_unaliased_abs_paths',
]
