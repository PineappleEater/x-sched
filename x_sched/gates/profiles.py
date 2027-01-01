"""Named submission policy profiles for x-sched.

Provides welcoming out-of-the-box defaults (`default` / `open`) alongside
advisory (`warn`) and strict lab-governance (`strict-lab`) presets so teams
can opt into strict efficiency receipts and pin-reason enforcement without
forcing new users through lab-specific rules on day one.

Profiles:
  - ``default`` (alias ``open``): ``perf_gate_mode='off'``, ``pin_gate_mode='off'``
    Hard pins work without requiring a ``pin_reason`` enum; ``# kind=`` and
    ``# perf_receipt=`` are optional and still honored when provided.
  - ``warn``: ``perf_gate_mode='warn'``, ``pin_gate_mode='warn'``
    Warns on missing ``# kind=``, ``# perf_receipt=``, or ``pin_reason``
    without rejecting submissions (retired pin tokens remain rejected).
  - ``strict-lab``: ``perf_gate_mode='enforce'``, ``pin_gate_mode='enforce'``
    Full lab efficiency preset enforcing all ``perf_gate`` and ``pin_policy`` rules,
    plus ``script_path_guard`` and ``strict_outputs`` (off in the other profiles).
"""
from __future__ import annotations

import os
from collections.abc import Mapping

VALID_GATE_MODES: tuple[str, ...] = ("off", "warn", "enforce")
DEFAULT_PROFILE: str = "default"
PROFILE_ALIASES: dict[str, str] = {"open": "default"}

PROFILES: dict[str, dict[str, str | bool]] = {
    "default": {
        "name": "default",
        "perf_gate_mode": "off",
        "pin_gate_mode": "off",
        "script_path_guard": False,
        "strict_outputs": False,
        "description": (
            "Permissive out-of-the-box defaults: hard pins work without pin_reason, "
            "and # kind= / # perf_receipt= are optional (still honored when provided)."
        ),
    },
    "warn": {
        "name": "warn",
        "perf_gate_mode": "warn",
        "pin_gate_mode": "warn",
        "script_path_guard": False,
        "strict_outputs": False,
        "description": (
            "Advisory mode: warns on missing # kind=, # perf_receipt=, or pin_reason "
            "without rejecting submissions."
        ),
    },
    "strict-lab": {
        "name": "strict-lab",
        "perf_gate_mode": "enforce",
        "pin_gate_mode": "enforce",
        "script_path_guard": True,
        "strict_outputs": True,
        "description": (
            "Strict lab efficiency preset: enforces perf_gate receipts/packing/kind rules "
            "and pin_policy reason enums, and rejects scripts that name test/private/key paths."
        ),
    },
}

PROFILE_NAMES: tuple[str, ...] = tuple(PROFILES)
PROFILE_CHOICES: tuple[str, ...] = PROFILE_NAMES + tuple(PROFILE_ALIASES)


def normalize_profile_name(name: str | None, *, strict: bool = False) -> str:
    """Canonicalize a policy profile name (mapping alias ``open`` -> ``default``)."""
    raw = str(name or "").strip().lower()
    if not raw:
        return ""
    canonical = PROFILE_ALIASES.get(raw, raw)
    if canonical in PROFILES:
        return canonical
    if strict:
        choices = ", ".join(PROFILE_NAMES)
        aliases = ", ".join(sorted(PROFILE_ALIASES))
        raise ValueError(f"unknown policy_profile {name!r}; expected one of: {choices} (aliases: {aliases})")
    return ""


def normalize_gate_mode(mode: str | None, *, strict: bool = False) -> str:
    """Canonicalize a single gate mode (``off`` | ``warn`` | ``enforce``)."""
    raw = str(mode or "").strip().lower()
    if not raw:
        return ""
    if raw in VALID_GATE_MODES:
        return raw
    if strict:
        raise ValueError(f"unknown gate mode {mode!r}; expected one of: {', '.join(VALID_GATE_MODES)}")
    return ""


def get_profile(name: str | None = None) -> dict[str, str | bool]:
    """Return a copy of the named policy profile (defaults to ``default``)."""
    canonical = normalize_profile_name(name, strict=True) if (name is not None and str(name).strip()) else DEFAULT_PROFILE
    return dict(PROFILES[canonical])


def resolve_policy(
    profile_name: str | None = None,
    *,
    cluster_profile: Mapping[str, object] | None = None,
    hub_cfg: Mapping[str, object] | None = None,
    env: Mapping[str, str] | None = None,
    fallback_profile: str = DEFAULT_PROFILE,
) -> dict[str, str]:
    """Resolve effective ``policy_profile``, ``perf_gate_mode``, and ``pin_gate_mode``.

    Precedence (highest to lowest):
      1. Explicit ``profile_name`` argument
      2. Environment variables (``XK_PERF_GATE_MODE`` / ``XK_PIN_GATE_MODE`` > ``XK_POLICY_PROFILE``)
      3. ``hub_cfg`` (``perf_gate_mode`` / ``pin_gate_mode`` > ``policy_profile``)
      4. ``cluster_profile`` (``defaults.perf_gate_mode`` / ``defaults.pin_gate_mode`` > ``defaults.policy_profile``)
      5. ``fallback_profile`` (default: ``default`` -> ``off`` / ``off``)
    """
    env_map: Mapping[str, str] = os.environ if env is None else env
    base = get_profile(fallback_profile)
    res: dict[str, str] = {
        "policy_profile": base["name"],
        "perf_gate_mode": base["perf_gate_mode"],
        "pin_gate_mode": base["pin_gate_mode"],
    }

    def _apply_layer(prof_raw: object, perf_raw: object, pin_raw: object) -> None:
        canonical = normalize_profile_name(str(prof_raw) if prof_raw is not None else "")
        if canonical:
            p = PROFILES[canonical]
            res["policy_profile"] = p["name"]
            res["perf_gate_mode"] = p["perf_gate_mode"]
            res["pin_gate_mode"] = p["pin_gate_mode"]
        pm = normalize_gate_mode(str(perf_raw) if perf_raw is not None else "")
        if pm:
            res["perf_gate_mode"] = pm
        pnm = normalize_gate_mode(str(pin_raw) if pin_raw is not None else "")
        if pnm:
            res["pin_gate_mode"] = pnm

    # Layer 4: cluster.json
    if isinstance(cluster_profile, Mapping):
        defaults = cluster_profile.get("defaults")
        dmap = defaults if isinstance(defaults, Mapping) else {}
        cp_prof = dmap.get("policy_profile") or cluster_profile.get("policy_profile")
        _apply_layer(cp_prof, dmap.get("perf_gate_mode"), dmap.get("pin_gate_mode"))

    # Layer 3: hub.json / Hub.cfg
    if isinstance(hub_cfg, Mapping):
        _apply_layer(
            hub_cfg.get("policy_profile"),
            hub_cfg.get("perf_gate_mode"),
            hub_cfg.get("pin_gate_mode"),
        )

    # Layer 2: environment variables
    _apply_layer(
        env_map.get("XK_POLICY_PROFILE"),
        env_map.get("XK_PERF_GATE_MODE"),
        env_map.get("XK_PIN_GATE_MODE"),
    )

    # Layer 1: explicit profile_name argument
    if profile_name is not None and str(profile_name).strip():
        canonical = normalize_profile_name(profile_name, strict=True)
        _apply_layer(canonical, None, None)

    return res
