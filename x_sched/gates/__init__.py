"""Efficiency governance primitives, policy profiles, and pluggable submission gates.

Modules:
  - ``profiles``: named policy profiles (``default``/``open``, ``warn``, ``strict-lab``)
  - ``registry``: ``Gate`` protocol, ``GateResult``, ``GateRegistry`` (built-in + custom gates)
  - ``perf_gate``: submission-side performance gate & receipt validator
  - ``pin_policy``: hard-pin & exclusive-GPU admission policy
  - ``gpu_idle_guard``: runtime GPU waste detector
  - ``halving``: successive-halving early stopping
  - ``goodput``: co-location throughput reference & waste analysis
  - ``audit``: weekly compute efficiency audit
"""
from . import profiles, registry
from .registry import Gate, GateRegistry, GateResult

__all__ = ["Gate", "GateRegistry", "GateResult", "profiles", "registry"]
