"""Pluggable notification and audit hooks.

Gates, the hub and helper tools report noteworthy events through two calls:

* ``notify(kind, text, **meta)`` -- an operator-facing alert (a gate rejected or exempted a submission,
  a job family keeps failing, a GPU sits idle ...). Common ``meta`` keys: ``line`` (owning project line),
  ``digest`` (True = low urgency, may be batched into a daily digest), ``dedup`` (de-duplication key),
  ``cooldown_min``.
* ``audit_log(actor, text, **meta)`` -- an append-only operations log entry ("who changed what and why").
  Common ``meta`` keys: ``where`` (host/subsystem), ``job``, ``gpu``.

The default implementation emits a ``logging`` record on the ``x_sched.hooks`` logger and appends one JSON
object per call to ``notify.jsonl`` / ``audit.jsonl`` in the state directory: the directory passed to
:func:`configure` (the hub does this with its own directory), else ``$XK_STATE_DIR`` (exported by
``x-sched up`` / ``env.sh``). Without either, or when the directory does not exist, nothing is written --
library use and test runs never create files implicitly.

Deployments plug in their own delivery (chat, e-mail, an existing ops log ...) either programmatically::

    from x_sched.kernel import hooks
    hooks.register(notify=my_notify, audit_log=my_audit)

or by pointing ``$XK_HOOKS_MODULE`` at an importable module that defines ``notify(kind, text, **meta)``
and/or ``audit_log(actor, text, **meta)``; it is imported lazily on first use. Hook failures are logged
and swallowed: reporting must never break scheduling.
"""
from __future__ import annotations

import importlib
import json
import logging
import os
import threading
import time
from typing import Callable, Optional

log = logging.getLogger('x_sched.hooks')

NotifyFn = Callable[..., object]
AuditFn = Callable[..., object]

_LOCK = threading.Lock()
_STATE = {'dir': None, 'notify': None, 'audit_log': None, 'module_loaded': False}


def configure(state_dir: Optional[str] = None) -> None:
    """Set the directory used by the default JSONL sinks (e.g. the hub's state dir). ``None`` resets it."""
    _STATE['dir'] = os.path.expanduser(str(state_dir)) if state_dir else None


def state_dir() -> Optional[str]:
    """Directory of the default JSONL sinks, or None when neither configure() nor $XK_STATE_DIR set one."""
    d = _STATE['dir'] or os.environ.get('XK_STATE_DIR')
    return os.path.expanduser(d) if d else None


def register(notify: Optional[NotifyFn] = None, audit_log: Optional[AuditFn] = None) -> None:
    """Install deployment-specific handlers. Passing ``None`` for one keeps its current handler."""
    if notify is not None:
        _STATE['notify'] = notify
    if audit_log is not None:
        _STATE['audit_log'] = audit_log


def reset() -> None:
    """Drop registered handlers and the configured state dir (back to the JSONL defaults)."""
    _STATE.update(dir=None, notify=None, audit_log=None, module_loaded=False)


def _load_module_hooks() -> None:
    if _STATE['module_loaded']:
        return
    _STATE['module_loaded'] = True
    name = (os.environ.get('XK_HOOKS_MODULE') or '').strip()
    if not name:
        return
    try:
        mod = importlib.import_module(name)
    except Exception as e:  # noqa: BLE001
        log.warning('cannot import XK_HOOKS_MODULE=%s: %r', name, e)
        return
    if _STATE['notify'] is None and callable(getattr(mod, 'notify', None)):
        _STATE['notify'] = mod.notify
    if _STATE['audit_log'] is None and callable(getattr(mod, 'audit_log', None)):
        _STATE['audit_log'] = mod.audit_log


def _append_jsonl(name: str, rec: dict) -> bool:
    d = state_dir()
    if not d or not os.path.isdir(d):
        return False
    try:
        line = json.dumps(rec, ensure_ascii=False, default=str) + '\n'
        with _LOCK, open(os.path.join(d, name), 'a', encoding='utf-8') as fh:
            fh.write(line)
        return True
    except OSError as e:
        log.warning('cannot append %s: %r', name, e)
        return False


def default_notify(kind: str, text: str, **meta) -> bool:
    """Default notifier: log and append to ``<state dir>/notify.jsonl``."""
    log.info('[%s] %s', kind, text)
    return _append_jsonl('notify.jsonl', dict(ts=round(time.time(), 3), kind=kind, text=text, **meta))


def default_audit_log(actor: str, text: str, **meta) -> bool:
    """Default audit logger: log and append to ``<state dir>/audit.jsonl``."""
    log.info('%s: %s', actor, text)
    return _append_jsonl('audit.jsonl', dict(ts=round(time.time(), 3), actor=actor, text=text, **meta))


def notify(kind: str, text: str, **meta) -> object:
    """Send an operator-facing alert through the registered handler (default: JSONL + logging)."""
    _load_module_hooks()
    fn = _STATE['notify'] or default_notify
    try:
        return fn(kind, text, **meta)
    except Exception as e:  # noqa: BLE001
        log.warning('notify hook failed (%s): %r', kind, e)
        return None


def audit_log(actor: str, text: str, **meta) -> object:
    """Record an operations-log entry through the registered handler (default: JSONL + logging)."""
    _load_module_hooks()
    fn = _STATE['audit_log'] or default_audit_log
    try:
        return fn(actor, text, **meta)
    except Exception as e:  # noqa: BLE001
        log.warning('audit_log hook failed (%s): %r', actor, e)
        return None
