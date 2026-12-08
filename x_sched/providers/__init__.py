"""Elastic compute provider plugin package (`Provider`, `ProviderRegistry`, `ColabProvider`, `ShellProvider`)."""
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
from .shell import ShellProvider, build_shell_providers

__all__ = [
    'Provider',
    'ProviderRegistry',
    'ColabProvider',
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
