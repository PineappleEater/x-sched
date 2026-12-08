"""Lightweight submission-gate plugin interface and registry.

Built-in gates (``pin_policy``, ``perf_gate``) and user-defined custom gates
implement the same :class:`Gate` protocol::

    class MyGate:
        name = "budget_cap"

        def check(self, specs: list[dict], ctx: dict) -> GateResult:
            ...

Custom gates can be registered:
  1. Programmatically via ``registry.register(MyGate())``
  2. Via ``cluster.json`` / ``hub.json`` config: ``"gates": ["my_pkg.gates:MyGate"]``
     (or ``defaults.gates``)
  3. Via environment variable: ``XK_GATES="my_pkg.gates:MyGate,other:check_fn"``
  4. Via Python package entry points under group ``x_sched.gates``
"""
from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import logging
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from ..kernel import hooks
from . import perf_gate as _perf_gate
from . import pin_policy as _pin_policy
from . import profiles as _profiles

log = logging.getLogger("x_sched.gates.registry")

ENTRY_POINT_GROUP = "x_sched.gates"


@dataclass
class GateResult:
    """Structured outcome returned by a submission gate."""

    ok: bool = True
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    gate: str = ""
    verdict: str = ""

    def __post_init__(self) -> None:
        self.warnings = list(self.warnings or [])
        self.errors = list(self.errors or [])


@runtime_checkable
class Gate(Protocol):
    """Protocol implemented by built-in and custom submission gates."""

    name: str

    def check(self, specs: list[dict], ctx: dict) -> GateResult:
        ...


class FunctionGate:
    """Adapter turning a ``(specs, ctx) -> GateResult`` callable into a :class:`Gate`."""

    def __init__(self, name: str, fn: Callable[[list[dict], dict], GateResult]):
        if not name or not isinstance(name, str):
            raise TypeError("FunctionGate requires a non-empty string name")
        if not callable(fn):
            raise TypeError("FunctionGate requires a callable check function")
        self.name = name
        self._fn = fn

    def check(self, specs: list[dict], ctx: dict) -> GateResult:
        res = self._fn(specs, ctx)
        if not isinstance(res, GateResult):
            raise TypeError(f"gate {self.name!r} must return GateResult, got {type(res).__name__}")
        if not res.gate:
            res.gate = self.name
        return res


def _default_header_fn():
    from ..kernel.schema import header
    return header


def _resolve_mode(ctx: Mapping[str, object], key: str) -> str:
    explicit = _profiles.normalize_gate_mode(str(ctx.get(key) or ""))
    if explicit:
        return explicit
    pol = ctx.get("policy")
    if isinstance(pol, Mapping):
        pm = _profiles.normalize_gate_mode(str(pol.get(key) or ""))
        if pm:
            return pm
    profile_name = ctx.get("policy_profile")
    cluster_profile = ctx.get("cluster_profile")
    hub_cfg = ctx.get("hub_cfg")
    env = ctx.get("env")
    resolved = _profiles.resolve_policy(
        str(profile_name) if profile_name else None,
        cluster_profile=cluster_profile if isinstance(cluster_profile, Mapping) else None,
        hub_cfg=hub_cfg if isinstance(hub_cfg, Mapping) else None,
        env=env if isinstance(env, Mapping) else None,
    )
    return resolved[key]


class PinPolicyGate:
    """Built-in gate validating hard pins and exclusive GPU requests via ``pin_policy``."""

    name: str = "pin_policy"

    def check(self, specs: list[dict], ctx: dict) -> GateResult:
        mode = _resolve_mode(ctx, "pin_gate_mode")
        if mode == "off":
            return GateResult(ok=True, warnings=[], errors=[], gate=self.name, verdict="off")
        header_fn = ctx.get("header_fn") or _default_header_fn()
        warnings, errors = _pin_policy.check_specs(
            specs,
            header_fn,
            mode=mode,
            artifact_bytes=ctx.get("artifact_bytes"),
        )
        ok = not errors
        verdict = "reject" if errors else ("warn" if warnings else "ok")
        return GateResult(ok=ok, warnings=warnings, errors=errors, gate=self.name, verdict=verdict)


class PerfGate:
    """Built-in gate validating ``# kind=``, packing/checkpoint rules, and ``# perf_receipt=``."""

    name: str = "perf_gate"

    def check(self, specs: list[dict], ctx: dict) -> GateResult:
        mode = _resolve_mode(ctx, "perf_gate_mode")
        header_fn = ctx.get("header_fn") or _default_header_fn()
        root = str(ctx.get("root") or os.environ.get("XK_CODE_ROOT") or os.getcwd())
        extra = ctx.get("extra")
        dry = bool(ctx.get("dry", False))
        prior_gpu_h = float(ctx.get("prior_gpu_h") or 0.0)
        tasks = ctx.get("tasks")
        free_cards = ctx.get("free_cards")
        actor = ctx.get("actor")

        if mode == "off":
            # Optional # kind= and # perf_receipt= are still stamped and honored for scheduling.
            _perf_gate.stamp_spec_metadata(specs, {}, root, extra)
            return GateResult(ok=True, warnings=[], errors=[], gate=self.name, verdict="off")

        r = _perf_gate.check(specs, header_fn, root, extra, prior_gpu_h, tasks, free_cards=free_cards)
        advisory = list(r["warnings"]) + list(r["grace"])

        if mode == "warn":
            _perf_gate.stamp_spec_metadata(specs, r["kinds"], root, extra)
            if r["problems"]:
                warns = list(r["problems"]) + advisory
                return GateResult(ok=True, warnings=warns, errors=[], gate=self.name, verdict="warn")
            verdict = "exempt" if r["exempts"] else "ok"
            return GateResult(ok=True, warnings=advisory, errors=[], gate=self.name, verdict=verdict)

        # mode == "enforce"
        if r["problems"]:
            if not dry and _perf_gate.GRACE_DIGEST:
                try:
                    hs0 = _perf_gate.merged_headers(specs, header_fn)
                    names = [sp.get("name", "?") for sp in specs]
                    hooks.notify(
                        "perf_reject",
                        f"Performance gate rejected {len(names)} job(s): " + "; ".join(r["problems"])[:1500],
                        line=(hs0[0].get("line") if hs0 else "") or "",
                        digest=True,
                        extra=dict(tasks=names[:50], card=(hs0[0].get("card") if hs0 else "") or ""),
                    )
                except Exception as e:  # noqa: BLE001
                    log.warning("perf_gate: failed to record rejection digest: %r", e)
            return GateResult(ok=False, warnings=advisory, errors=list(r["problems"]), gate=self.name, verdict="reject")

        if r["grace"] and not dry and _perf_gate.GRACE_DIGEST:
            try:
                hs0 = _perf_gate.merged_headers(specs, header_fn)
                hooks.notify(
                    "perf_receipt_grace",
                    "Performance receipt warnings: " + "; ".join(r["grace"])[:1500],
                    line=(hs0[0].get("line") if hs0 else "") or "",
                    digest=True,
                )
            except Exception as e:  # noqa: BLE001
                log.warning("perf_gate: failed to record receipt digest: %r", e)

        _perf_gate.stamp_spec_metadata(specs, r["kinds"], root, extra)
        if r["exempts"] and not dry:
            _perf_gate.record_exempt(
                specs,
                _perf_gate.merged_headers(specs, header_fn),
                r["gpu_h"],
                "; ".join(f"{k}={v}" for k, v in r["exempts"]),
                actor,
            )
        verdict = "exempt" if r["exempts"] else "ok"
        return GateResult(ok=True, warnings=advisory, errors=[], gate=self.name, verdict=verdict)


def _coerce_gate(obj: object, *, fallback_name: str = "") -> Gate:
    """Convert a Gate instance, Gate subclass, 0-arg factory, or ``(specs, ctx)`` callable into a Gate."""
    if isinstance(obj, type):
        obj = obj()
    if isinstance(obj, Gate) and isinstance(getattr(obj, "name", None), str) and obj.name.strip():
        return obj
    if callable(obj):
        try:
            sig = inspect.signature(obj)
            req = [
                p for p in sig.parameters.values()
                if p.default is inspect.Parameter.empty
                and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
        except (TypeError, ValueError):
            req = []
        if len(req) == 0:
            produced = obj()
            if isinstance(produced, Gate) and isinstance(getattr(produced, "name", None), str) and produced.name.strip():
                return produced
            raise TypeError(f"gate factory {obj!r} did not return a valid Gate")
        gname = str(getattr(obj, "name", "") or fallback_name or getattr(obj, "__name__", "")).strip()
        return FunctionGate(gname, obj)
    raise TypeError(f"expected Gate instance, Gate class, or callable; got {type(obj).__name__}")


class GateRegistry:
    """Ordered registry of built-in and custom submission gates."""

    def __init__(self, *, load_builtins: bool = True) -> None:
        self._gates: dict[str, Gate] = {}
        self._loaded_specs: set[str] = set()
        self._entry_points_loaded: bool = False
        if load_builtins:
            self.register(PinPolicyGate())
            self.register(PerfGate())

    def register(self, gate: Gate, *, replace: bool = True) -> Gate:
        """Register a Gate implementation by ``gate.name``."""
        if not isinstance(gate, Gate) or not isinstance(getattr(gate, "name", None), str) or not gate.name.strip():
            raise TypeError("gate must implement Gate protocol with non-empty string `name` and callable `check(specs, ctx)`")
        name = gate.name.strip()
        if not replace and name in self._gates:
            raise ValueError(f"gate {name!r} is already registered")
        self._gates[name] = gate
        return gate

    def unregister(self, name: str) -> Gate | None:
        return self._gates.pop(name, None)

    def get(self, name: str) -> Gate | None:
        return self._gates.get(name)

    def names(self) -> tuple[str, ...]:
        return tuple(self._gates)

    def gates(self) -> tuple[Gate, ...]:
        return tuple(self._gates.values())

    def load_spec(self, spec: str, *, default_name: str = "") -> Gate:
        """Import and register a gate specified as ``module.path:attr`` or ``module.path``."""
        raw = str(spec or "").strip()
        if not raw:
            raise ValueError("empty gate spec")
        mod_path, _, attr = raw.partition(":")
        mod = importlib.import_module(mod_path.strip())
        if attr.strip():
            target = mod
            for part in attr.strip().split("."):
                target = getattr(target, part)
            fallback = default_name or attr.strip().split(".")[-1]
            gate = _coerce_gate(target, fallback_name=fallback)
        else:
            gate = None
            for cand in ("GATE", "create_gate", "get_gate"):
                if hasattr(mod, cand):
                    gate = _coerce_gate(getattr(mod, cand), fallback_name=default_name or mod_path.split(".")[-1])
                    break
            if gate is None and callable(getattr(mod, "check", None)):
                gname = str(getattr(mod, "NAME", "") or default_name or mod_path.split(".")[-1]).strip()
                gate = FunctionGate(gname, getattr(mod, "check"))
            if gate is None:
                raise ValueError(f"module {mod_path!r} exposes no GATE / create_gate / get_gate / check")
        self.register(gate)
        self._loaded_specs.add(raw)
        return gate

    def load_from_config(
        self,
        cfg: Mapping[str, object] | None = None,
        *,
        env: Mapping[str, str] | None = None,
    ) -> list[str]:
        """Load custom gate specs listed in config (``gates`` / ``defaults.gates``) or ``XK_GATES``."""
        specs: list[str] = []
        if isinstance(cfg, Mapping):
            for container in (cfg.get("defaults") if isinstance(cfg.get("defaults"), Mapping) else None, cfg):
                if not isinstance(container, Mapping):
                    continue
                raw_gates = container.get("gates")
                if isinstance(raw_gates, str):
                    specs.extend(x.strip() for x in raw_gates.split(",") if x.strip())
                elif isinstance(raw_gates, (list, tuple)):
                    for item in raw_gates:
                        if isinstance(item, str) and item.strip():
                            specs.append(item.strip())
                        elif isinstance(item, Mapping) and item.get("spec"):
                            specs.append(str(item["spec"]).strip())
        env_map: Mapping[str, str] = os.environ if env is None else env
        env_raw = str(env_map.get("XK_GATES") or "").strip()
        if env_raw:
            specs.extend(x.strip() for x in env_raw.split(",") if x.strip())

        loaded: list[str] = []
        for s in specs:
            if s in self._loaded_specs:
                continue
            g = self.load_spec(s)
            loaded.append(g.name)
        return loaded

    def load_entry_points(self, group: str = ENTRY_POINT_GROUP) -> list[str]:
        """Discover and register custom gates from Python package entry points."""
        if self._entry_points_loaded and group == ENTRY_POINT_GROUP:
            return []
        if group == ENTRY_POINT_GROUP:
            self._entry_points_loaded = True
        loaded: list[str] = []
        try:
            eps = importlib.metadata.entry_points(group=group)
        except Exception as e:  # noqa: BLE001
            log.warning("entry_points(%s) lookup failed: %r", group, e)
            return loaded
        for ep in eps:
            try:
                obj = ep.load()
                gate = _coerce_gate(obj, fallback_name=ep.name)
                self.register(gate)
                loaded.append(gate.name)
            except Exception as e:  # noqa: BLE001
                log.warning("failed to load gate entry point %s (%s): %r", ep.name, ep.value, e)
        return loaded

    def run(
        self,
        specs: list[dict],
        ctx: dict | None = None,
        *,
        only: Iterable[str] | None = None,
        skip: Iterable[str] | None = None,
    ) -> list[GateResult]:
        """Run selected registered gates in registration order and return individual :class:`GateResult`s."""
        run_ctx = dict(ctx or {})
        only_set = set(only) if only is not None else None
        skip_set = set(skip) if skip is not None else set()
        results: list[GateResult] = []
        for name, gate in self._gates.items():
            if only_set is not None and name not in only_set:
                continue
            if name in skip_set:
                continue
            res = gate.check(specs, run_ctx)
            if not isinstance(res, GateResult):
                raise TypeError(f"gate {name!r} returned {type(res).__name__}, expected GateResult")
            if not res.gate:
                res.gate = name
            results.append(res)
        return results

    def check_all(
        self,
        specs: list[dict],
        ctx: dict | None = None,
        *,
        only: Iterable[str] | None = None,
        skip: Iterable[str] | None = None,
    ) -> GateResult:
        """Run selected gates and return a combined :class:`GateResult`."""
        results = self.run(specs, ctx, only=only, skip=skip)
        warnings: list[str] = []
        errors: list[str] = []
        ok = True
        for r in results:
            if not r.ok or r.errors:
                ok = False
            warnings.extend(r.warnings)
            errors.extend(r.errors)
        return GateResult(
            ok=ok,
            warnings=warnings,
            errors=errors,
            gate="all",
            verdict="ok" if ok and not warnings else ("warn" if ok else "reject"),
        )


_DEFAULT_REGISTRY = GateRegistry(load_builtins=True)


def default_registry() -> GateRegistry:
    return _DEFAULT_REGISTRY


def register(gate: Gate, *, replace: bool = True) -> Gate:
    return _DEFAULT_REGISTRY.register(gate, replace=replace)


def unregister(name: str) -> Gate | None:
    return _DEFAULT_REGISTRY.unregister(name)


def get(name: str) -> Gate | None:
    return _DEFAULT_REGISTRY.get(name)


def list_gates() -> tuple[str, ...]:
    return _DEFAULT_REGISTRY.names()


def reset() -> None:
    """Reset the default registry back to built-in gates only (useful in tests)."""
    global _DEFAULT_REGISTRY
    _DEFAULT_REGISTRY = GateRegistry(load_builtins=True)


def load_configured_gates(
    profile: Mapping[str, object] | None = None,
    hub_cfg: Mapping[str, object] | None = None,
    env: Mapping[str, str] | None = None,
    *,
    include_entry_points: bool = True,
    registry: GateRegistry | None = None,
) -> GateRegistry:
    """Populate ``registry`` (default: global registry) with any config/env/entry-point gates."""
    reg = _DEFAULT_REGISTRY if registry is None else registry
    if include_entry_points:
        reg.load_entry_points()
    if isinstance(profile, Mapping):
        reg.load_from_config(profile, env=env)
    if isinstance(hub_cfg, Mapping):
        reg.load_from_config(hub_cfg, env=env)
    if profile is None and hub_cfg is None:
        reg.load_from_config(None, env=env)
    return reg


def run_gates(
    specs: list[dict],
    ctx: dict | None = None,
    *,
    registry: GateRegistry | None = None,
    only: Iterable[str] | None = None,
    skip: Iterable[str] | None = None,
) -> list[GateResult]:
    """Run gates from ``registry`` (default: global registry)."""
    reg = _DEFAULT_REGISTRY if registry is None else registry
    return reg.run(specs, ctx, only=only, skip=skip)
