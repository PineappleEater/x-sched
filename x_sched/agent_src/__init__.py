"""Modular source package for the standalone xkernel node agent (`x_sched/kernel/agent.py`).

Edit modules in this directory and run `python3 scripts/build_agent.py` to regenerate
the single-file stdlib-only `x_sched/kernel/agent.py` artifact.
"""
from __future__ import annotations

from ._header import Client, fsha, sign, tree_sha256
from .code_sync import CodeSyncMixin
from .core import Agent
from .protect import ProtectMixin
from .runner import RunnerMixin
from .telemetry import TelemetryMixin

__all__ = [
    'Agent',
    'Client',
    'CodeSyncMixin',
    'ProtectMixin',
    'RunnerMixin',
    'TelemetryMixin',
    'fsha',
    'sign',
    'tree_sha256',
]
