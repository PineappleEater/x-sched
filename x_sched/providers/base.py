"""Provider plugin interface and registry for elastic compute backends.

A Provider encapsulates backend-specific eligibility checks, run command preparation,
expiry/urgency planning, and slot acquire/release lifecycle hooks so new elastic
backends (Colab, RunPod, Lambda, Slurm partitions, etc.) can be plugged into Hub
without editing core scheduling internals.
"""
from __future__ import annotations

from typing import Any


class Provider:
    """Base interface for elastic/external compute providers.

    Subclasses should set `name` and `pool` (empty string for multi-pool/generic
    providers) and override whichever lifecycle hooks apply.
    """

    name: str = ''
    pool: str = ''

    def matches_slot(self, slot: Any) -> bool:
        """Return True if this provider manages the given Slot/SlotV or slot dict."""
        if not self.pool:
            return False
        slot_pool = slot.get('pool', '') if isinstance(slot, dict) else getattr(slot, 'pool', '')
        return bool(slot_pool) and slot_pool == self.pool

    def eligible(self, task: Any, ctx: dict | None = None) -> str:
        """Return '' if `task` is eligible to run on this provider, else a short block reason."""
        return ''

    def prepare_run(self, task: Any, slot: Any, cmd: dict) -> dict:
        """Mutate or return the agent `run` payload dict for a dispatch onto `slot`."""
        return cmd

    def expiry_plan(self, policy: dict | None = None, now: float | None = None) -> dict:
        """Return expiry/urgency planning metadata for this provider (empty dict if none)."""
        return {}

    def acquire(self, slot: Any) -> dict:
        """Acquire/boot an elastic slot. Returns a result dict with at least `ok`, `rc`, `out`."""
        sid = slot.get('id', '') if isinstance(slot, dict) else getattr(slot, 'id', '')
        return dict(ok=False, rc=-2, out=f'provider {self.name or type(self).__name__} does not implement acquire', slot=sid, kind='acquire')

    def release(self, slot: Any) -> dict:
        """Release/shut down an elastic slot. Returns a result dict with at least `ok`, `rc`, `out`."""
        sid = slot.get('id', '') if isinstance(slot, dict) else getattr(slot, 'id', '')
        return dict(ok=False, rc=-2, out=f'provider {self.name or type(self).__name__} does not implement release', slot=sid, kind='release')

    def solver_params(self, policy: dict | None = None, now: float | None = None) -> dict:
        """Return optional provider-specific solver parameters."""
        return {}


class ProviderRegistry:
    """Ordered registry of active compute providers."""

    def __init__(self, providers: tuple[Provider, ...] | list[Provider] = ()):
        self._providers: dict[str, Provider] = {}
        for prov in providers:
            self.register(prov)

    def register(self, provider: Provider, *, replace: bool = True) -> Provider:
        name = str(getattr(provider, 'name', '') or '').strip()
        if not name:
            raise ValueError('Provider must define a non-empty name')
        if not replace and name in self._providers:
            raise ValueError(f'Provider {name!r} is already registered')
        self._providers[name] = provider
        return provider

    def unregister(self, name: str) -> Provider | None:
        return self._providers.pop(name, None)

    def get(self, name: str) -> Provider | None:
        return self._providers.get(name)

    def all(self) -> tuple[Provider, ...]:
        return tuple(self._providers.values())

    def names(self) -> tuple[str, ...]:
        return tuple(self._providers.keys())

    def for_pool(self, pool: str) -> list[Provider]:
        if not pool:
            return []
        return [p for p in self._providers.values() if p.pool == pool]

    def for_slot(self, slot: Any) -> Provider | None:
        """Return the best matching provider for `slot` (exact pool match beats generic)."""
        slot_pool = slot.get('pool', '') if isinstance(slot, dict) else getattr(slot, 'pool', '')
        generic = None
        for p in self._providers.values():
            if not p.matches_slot(slot):
                continue
            if slot_pool and p.pool == slot_pool:
                return p
            if generic is None:
                generic = p
        return generic

    def matching_slot(self, slot: Any) -> list[Provider]:
        """Return all providers matching `slot` (exact pool matches first, then generic)."""
        slot_pool = slot.get('pool', '') if isinstance(slot, dict) else getattr(slot, 'pool', '')
        exact = []
        generic = []
        for p in self._providers.values():
            if not p.matches_slot(slot):
                continue
            if slot_pool and p.pool == slot_pool:
                exact.append(p)
            else:
                generic.append(p)
        return exact + generic

    def prepare_run(self, task: Any, slot: Any, cmd: dict) -> dict:
        """Run `prepare_run` for every provider matching `slot`."""
        for p in self.matching_slot(slot):
            res = p.prepare_run(task, slot, cmd)
            if isinstance(res, dict):
                cmd = res
        return cmd

    def __contains__(self, name: object) -> bool:
        return name in self._providers

    def __len__(self) -> int:
        return len(self._providers)

    def __iter__(self):
        return iter(self._providers.values())
