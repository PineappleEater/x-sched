"""Explicit Task lifecycle state machine and runtime TaskStatus separation.

Every Task state mutation in the Hub (`hub.py`, `hub_array.py`, `portable.py`) MUST go
through `transition_task()`, which enforces `VALID_TRANSITIONS` and maintains the
`finished_ts` and transition-audit invariants.

Mutable runtime scheduler status (sync state, OOM counters/history, retry/attempt caps,
host exclusions, pin-softening state, halving records, lifecycle audit fields) lives in
`Task.status` (`TaskStatus`), separated from user-declared spec fields in `Task.hdr`.
`TaskHdr` provides transparent read-through/write-through compatibility for callers and
tests that still index `task.hdr[...]` for migrated legacy status keys, while SQLite
persistence stores clean spec-only `hdr` alongside `status` and seamlessly migrates
legacy rows lacking a `status` object on load.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields
from typing import Any

# ---------------------------------------------------------------- Task lifecycle FSM
TASK_STATES: frozenset[str] = frozenset({
    'pending',
    'running',
    'verifying_outputs',
    'outputs_missing',
    'done',
    'failed',
    'cancelled',
})

ARCHIVABLE_STATES: frozenset[str] = frozenset({'done', 'failed', 'cancelled'})
TERMINAL_STATES: frozenset[str] = frozenset({'done', 'failed', 'cancelled', 'outputs_missing'})
RETRY_FROM_STATES: frozenset[str] = frozenset({'done', 'failed', 'cancelled', 'outputs_missing'})

# Allowed direct state transitions.
# Notes:
# - TaskArrays stay in 'pending' while workers lease items, then complete directly via
#   pending -> verifying_outputs | done | failed.
# - 'done' has no normal outgoing transitions; re-queueing a done task whose post-sync
#   outputs were flagged missing requires an explicit retry path (`retry=True` or
#   `reason='retry'` / `reason.startswith('retry:')`).
VALID_TRANSITIONS: dict[str, frozenset[str]] = {
    'pending': frozenset({'running', 'verifying_outputs', 'done', 'failed', 'cancelled'}),
    'running': frozenset({'pending', 'verifying_outputs', 'done', 'failed', 'cancelled'}),
    'verifying_outputs': frozenset({'done', 'outputs_missing', 'cancelled'}),
    'outputs_missing': frozenset({'verifying_outputs', 'pending'}),
    'done': frozenset(),
    'failed': frozenset({'pending'}),
    'cancelled': frozenset({'pending'}),
}


class InvalidTransitionError(ValueError):
    """Raised when a Task attempts an illegal lifecycle state transition."""

    def __init__(
        self,
        message: str,
        *,
        task_id: str = '',
        from_state: str = '',
        to_state: str = '',
        reason: str = '',
    ):
        super().__init__(message)
        self.task_id = task_id
        self.from_state = from_state
        self.to_state = to_state
        self.reason = reason


@dataclass(frozen=True, slots=True)
class TransitionRecord:
    """Result returned by `transition_task()`."""

    task_id: str
    from_state: str
    to_state: str
    ts: float
    reason: str = ''
    changed: bool = True


def _is_retry_reason(reason: str) -> bool:
    return reason == 'retry' or reason.startswith('retry:')


def can_transition(
    from_state: str,
    to_state: str,
    *,
    allow_same: bool = False,
    retry: bool = False,
    reason: str = '',
) -> bool:
    """Return True iff `from_state -> to_state` is a valid Task lifecycle transition."""
    if from_state not in TASK_STATES or to_state not in TASK_STATES:
        return False
    if from_state == to_state:
        return bool(allow_same)
    if to_state in VALID_TRANSITIONS.get(from_state, frozenset()):
        return True
    if (retry or _is_retry_reason(reason)) and to_state == 'pending' and from_state in RETRY_FROM_STATES:
        return True
    return False


def transition_task(
    task: Any,
    to_state: str,
    *,
    now: float,
    reason: str = '',
    allow_same: bool = False,
    retry: bool = False,
) -> TransitionRecord:
    """Validate and apply a Task lifecycle state transition.

    Enforces `VALID_TRANSITIONS` (plus the explicit retry path from terminal states
    `done`/`failed`/`cancelled`/`outputs_missing` -> `pending` when `retry=True` or
    `reason` is `'retry'` / `'retry:...'`), updates `task.state` and `task.finished_ts`,
    and records transition audit metadata on `task.status`.
    """
    task_id = str(getattr(task, 'id', '') or '')
    from_state = str(getattr(task, 'state', '') or '')
    reason_s = str(reason or '')

    if from_state not in TASK_STATES:
        raise InvalidTransitionError(
            f'task {task_id}: unknown current state {from_state!r}',
            task_id=task_id,
            from_state=from_state,
            to_state=to_state,
            reason=reason_s,
        )
    if to_state not in TASK_STATES:
        raise InvalidTransitionError(
            f'task {task_id}: unknown target state {to_state!r}',
            task_id=task_id,
            from_state=from_state,
            to_state=to_state,
            reason=reason_s,
        )
    if from_state == to_state:
        if allow_same:
            return TransitionRecord(
                task_id=task_id,
                from_state=from_state,
                to_state=to_state,
                ts=float(now),
                reason=reason_s,
                changed=False,
            )
        raise InvalidTransitionError(
            f'task {task_id}: already in state {from_state!r}',
            task_id=task_id,
            from_state=from_state,
            to_state=to_state,
            reason=reason_s,
        )

    if not can_transition(from_state, to_state, allow_same=False, retry=retry, reason=reason_s):
        suffix = f' (reason={reason_s!r})' if reason_s else ''
        raise InvalidTransitionError(
            f'task {task_id}: illegal state transition {from_state!r} -> {to_state!r}{suffix}',
            task_id=task_id,
            from_state=from_state,
            to_state=to_state,
            reason=reason_s,
        )

    task.state = to_state
    task.finished_ts = float(now) if to_state in TERMINAL_STATES else None

    st = getattr(task, 'status', None)
    if isinstance(st, TaskStatus):
        st.last_transition_ts = float(now)
        st.last_transition_from = from_state
        st.last_transition_reason = reason_s
        st.transitions = int(st.transitions or 0) + 1

    return TransitionRecord(
        task_id=task_id,
        from_state=from_state,
        to_state=to_state,
        ts=float(now),
        reason=reason_s,
        changed=True,
    )


# ---------------------------------------------------------------- TaskStatus & spec/status separation
# Mutable runtime scheduler keys historically stored in `Task.hdr`.
_LEGACY_KEY_ORDER: tuple[str, ...] = (
    'rc0_attempts',
    'repeat_rc0_stopped',
    'api_dispatches',
    'bad_attempts',
    'sync',
    'partial_sync',
    'drive_archive',
    'sync_wait',
    'doomed',
    'gpu_oom_n',
    'gpu_oom',
    'gpu_oom_sibling_from',
    'oom_exceeds_pool_max',
    'co_loc_oom_n',
    'co_loc_oom',
    'co_loc_avoid_slots',
    'excluded',
    'pools0',
    'pools0_pin',
    'pin_softened',
    'pin_restored',
    'pin_kept_why',
    'pin_auto_dropped',
    'cancel_reason',
    'halving_elim',
    'halving_rep',
    'halving_bad',
    'gate_dep_relaxed',
    'nf_gate_since',
)

LEGACY_HDR_STATUS_KEYS: frozenset[str] = frozenset(_LEGACY_KEY_ORDER)

AUDIT_STATUS_KEYS: frozenset[str] = frozenset({
    'last_transition_ts',
    'last_transition_from',
    'last_transition_reason',
    'transitions',
})

STATUS_KEYS: frozenset[str] = LEGACY_HDR_STATUS_KEYS | AUDIT_STATUS_KEYS

_STATUS_DEFAULTS: dict[str, Any] = {
    'rc0_attempts': 0,
    'repeat_rc0_stopped': None,
    'api_dispatches': 0,
    'bad_attempts': 0,
    'sync': None,
    'partial_sync': None,
    'drive_archive': None,
    'sync_wait': None,
    'doomed': None,
    'gpu_oom_n': 0,
    'gpu_oom': None,
    'gpu_oom_sibling_from': None,
    'oom_exceeds_pool_max': None,
    'co_loc_oom_n': 0,
    'co_loc_oom': None,
    'co_loc_avoid_slots': None,
    'excluded': None,
    'pools0': None,
    'pools0_pin': None,
    'pin_softened': None,
    'pin_restored': None,
    'pin_kept_why': '',
    'pin_auto_dropped': None,
    'cancel_reason': '',
    'halving_elim': None,
    'halving_rep': None,
    'halving_bad': '',
    'gate_dep_relaxed': None,
    'nf_gate_since': None,
    'last_transition_ts': None,
    'last_transition_from': '',
    'last_transition_reason': '',
    'transitions': 0,
}


@dataclass(slots=True)
class TaskStatus:
    """Mutable runtime scheduler status for a Task, separated from user-declared spec in `Task.hdr`."""

    rc0_attempts: int = 0
    repeat_rc0_stopped: dict[str, Any] | None = None
    api_dispatches: int = 0
    bad_attempts: int = 0
    sync: dict[str, Any] | None = None
    partial_sync: dict[str, Any] | None = None
    drive_archive: dict[str, Any] | None = None
    sync_wait: list[str] | None = None
    doomed: list[str] | None = None
    gpu_oom_n: int = 0
    gpu_oom: list[dict[str, Any]] | None = None
    gpu_oom_sibling_from: dict[str, Any] | None = None
    oom_exceeds_pool_max: dict[str, Any] | None = None
    co_loc_oom_n: int = 0
    co_loc_oom: list[dict[str, Any]] | None = None
    co_loc_avoid_slots: dict[str, float] | None = None
    excluded: dict[str, str] | None = None
    pools0: list[str] | None = None
    pools0_pin: list[str] | None = None
    pin_softened: dict[str, Any] | None = None
    pin_restored: dict[str, Any] | None = None
    pin_kept_why: str = ''
    pin_auto_dropped: dict[str, Any] | None = None
    cancel_reason: str = ''
    halving_elim: dict[str, Any] | None = None
    halving_rep: dict[str, Any] | None = None
    halving_bad: str = ''
    gate_dep_relaxed: list[str] | None = None
    nf_gate_since: float | None = None
    last_transition_ts: float | None = None
    last_transition_from: str = ''
    last_transition_reason: str = ''
    transitions: int = 0
    _present: set[str] = field(default_factory=set, repr=False, compare=False)

    def __post_init__(self) -> None:
        for k, default in _STATUS_DEFAULTS.items():
            if getattr(self, k) != default:
                self._present.add(k)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        if name in _STATUS_DEFAULTS:
            try:
                present = object.__getattribute__(self, '_present')
            except AttributeError:
                return
            if name == 'pools0':
                # `pools0` may legitimately be saved as None (meaning original `pools=None`, any pool).
                present.add(name)
            elif value == _STATUS_DEFAULTS[name]:
                present.discard(name)
            else:
                present.add(name)

    def has(self, key: str) -> bool:
        """Return True iff `key` is a known status field currently populated on this TaskStatus."""
        if key not in _STATUS_DEFAULTS:
            return False
        if key in self._present:
            return True
        if key == 'pools0':
            return False
        return getattr(self, key) != _STATUS_DEFAULTS[key]

    def get_field(self, key: str, default: Any = None) -> Any:
        if not self.has(key):
            return default
        return getattr(self, key)

    def set_field(self, key: str, value: Any) -> None:
        if key not in _STATUS_DEFAULTS:
            raise KeyError(f'unknown TaskStatus field {key!r}')
        setattr(self, key, value)

    def clear_field(self, key: str) -> Any:
        if key not in _STATUS_DEFAULTS:
            return None
        prev = getattr(self, key) if self.has(key) else None
        object.__setattr__(self, key, _STATUS_DEFAULTS[key])
        self._present.discard(key)
        return prev

    def present_legacy_keys(self) -> tuple[str, ...]:
        return tuple(k for k in _LEGACY_KEY_ORDER if self.has(k))

    def to_dict(self) -> dict[str, Any]:
        """Serialize populated runtime status fields to a JSON-safe dict."""
        out: dict[str, Any] = {}
        for f in fields(self):
            k = f.name
            if k == '_present':
                continue
            if self.has(k):
                out[k] = copy.deepcopy(getattr(self, k))
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> TaskStatus:
        """Deserialize a TaskStatus dict, safely ignoring unknown keys."""
        st = cls()
        if not isinstance(raw, dict):
            return st
        for k, v in raw.items():
            if k in _STATUS_DEFAULTS:
                st.set_field(k, copy.deepcopy(v))
        return st


class TaskHdr(dict):
    """Spec dictionary with read-through/write-through compatibility for `TaskStatus`.

    User-declared spec keys live in the underlying `dict` storage; legacy runtime status
    keys (`LEGACY_HDR_STATUS_KEYS`) are transparently routed to/from the bound `TaskStatus`
    so existing callers and tests reading or writing `task.hdr['sync']`, `task.hdr['gpu_oom_n']`,
    etc. stay synchronized with `task.status` while `spec_dict()` and `to_doc()` persist clean
    spec-only `hdr` alongside `status`.
    """

    def __init__(self, spec: dict[str, Any] | None = None, status: TaskStatus | None = None):
        super().__init__()
        self._status = status if isinstance(status, TaskStatus) else TaskStatus()
        if spec:
            for k, v in spec.items():
                if k in LEGACY_HDR_STATUS_KEYS:
                    if not self._status.has(k):
                        self._status.set_field(k, v)
                else:
                    super().__setitem__(k, v)

    def spec_dict(self) -> dict[str, Any]:
        """Return a plain dict containing only user-declared spec keys (no runtime status)."""
        return dict(super().items())

    def _merged(self) -> dict[str, Any]:
        out = dict(super().items())
        for k in self._status.present_legacy_keys():
            out[k] = getattr(self._status, k)
        return out

    def __getitem__(self, key: str) -> Any:
        if key in LEGACY_HDR_STATUS_KEYS:
            if self._status.has(key):
                return getattr(self._status, key)
            raise KeyError(key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key in LEGACY_HDR_STATUS_KEYS:
            return self._status.get_field(key, default)
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str) and key in LEGACY_HDR_STATUS_KEYS:
            return self._status.has(key)
        return super().__contains__(key)

    def __setitem__(self, key: str, value: Any) -> None:
        if key in LEGACY_HDR_STATUS_KEYS:
            self._status.set_field(key, value)
        else:
            super().__setitem__(key, value)

    def __delitem__(self, key: str) -> None:
        if key in LEGACY_HDR_STATUS_KEYS:
            if not self._status.has(key):
                raise KeyError(key)
            self._status.clear_field(key)
        else:
            super().__delitem__(key)

    def pop(self, key: str, *args: Any) -> Any:
        if len(args) > 1:
            raise TypeError(f'pop expected at most 2 arguments, got {1 + len(args)}')
        if key in LEGACY_HDR_STATUS_KEYS:
            if self._status.has(key):
                return self._status.clear_field(key)
            if args:
                return args[0]
            raise KeyError(key)
        return super().pop(key, *args)

    def setdefault(self, key: str, default: Any = None) -> Any:
        if key in LEGACY_HDR_STATUS_KEYS:
            if self._status.has(key):
                return getattr(self._status, key)
            self._status.set_field(key, default)
            return getattr(self._status, key)
        return super().setdefault(key, default)

    def update(self, *args: Any, **kwargs: Any) -> None:
        for k, v in dict(*args, **kwargs).items():
            self[k] = v

    def __iter__(self):
        yield from super().__iter__()
        yield from self._status.present_legacy_keys()

    def __len__(self) -> int:
        return super().__len__() + len(self._status.present_legacy_keys())

    def __bool__(self) -> bool:
        return bool(super().__len__() or self._status.present_legacy_keys())

    def keys(self):
        return self._merged().keys()

    def values(self):
        return self._merged().values()

    def items(self):
        return self._merged().items()

    def copy(self) -> dict[str, Any]:
        return self._merged()

    def __or__(self, other: Any) -> dict[str, Any]:
        if isinstance(other, dict):
            return self._merged() | (other._merged() if isinstance(other, TaskHdr) else other)
        return NotImplemented

    def __ror__(self, other: Any) -> dict[str, Any]:
        if isinstance(other, dict):
            return (other._merged() if isinstance(other, TaskHdr) else other) | self._merged()
        return NotImplemented

    def __eq__(self, other: object) -> bool:
        if isinstance(other, dict):
            return self._merged() == (other._merged() if isinstance(other, TaskHdr) else other)
        return NotImplemented

    def __repr__(self) -> str:
        return repr(self._merged())


def split_spec_and_status(
    raw_hdr: dict[str, Any] | None,
    raw_status: dict[str, Any] | TaskStatus | None = None,
) -> tuple[dict[str, Any], TaskStatus]:
    """Separate user-declared spec keys from mutable runtime status keys.

    Explicit values in `raw_status` take precedence; any legacy runtime keys still present
    in `raw_hdr` (e.g. from pre-v3e-2 SQLite rows) are migrated into the returned `TaskStatus`.
    """
    if isinstance(raw_status, TaskStatus):
        st = raw_status
    elif isinstance(raw_status, dict):
        st = TaskStatus.from_dict(raw_status)
    else:
        st = TaskStatus()

    spec: dict[str, Any] = {}
    if isinstance(raw_hdr, TaskHdr):
        for k, v in raw_hdr.spec_dict().items():
            spec[k] = v
        for k in raw_hdr._status.present_legacy_keys():
            if not st.has(k):
                st.set_field(k, copy.deepcopy(getattr(raw_hdr._status, k)))
        for k in AUDIT_STATUS_KEYS:
            if raw_hdr._status.has(k) and not st.has(k):
                st.set_field(k, copy.deepcopy(getattr(raw_hdr._status, k)))
    elif isinstance(raw_hdr, dict):
        for k, v in raw_hdr.items():
            if k in LEGACY_HDR_STATUS_KEYS:
                if not st.has(k):
                    st.set_field(k, copy.deepcopy(v))
            else:
                spec[k] = v
    return spec, st
