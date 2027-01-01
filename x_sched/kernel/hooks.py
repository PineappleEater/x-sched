"""What x-sched tells people about, and what a site does itself with that.

Gates, the Hub and helper tools report noteworthy events through two calls:

* ``notify(kind, text, **meta)``: an alert (a gate rejected or exempted a submission, a job family keeps failing, a GPU sits idle ...).
  Common ``meta`` keys: ``line`` (owning project line), ``where`` (host/subsystem), ``digest`` (True = low urgency, may be batched into a
  daily digest), ``dedup`` (de-duplication key), ``cooldown_min``. The dashboard lists the alerts of the last day.
* ``audit_log(actor, text, **meta)``: an entry in the operations log ("who changed what and why"). Common ``meta`` keys: ``where``
  (host/subsystem), ``job``, ``gpu``.

Each call makes a ``logging`` record on the ``x_sched.hooks`` logger, and appends one JSON object to ``notify.jsonl`` or ``audit.jsonl`` in the
state directory: the one passed to :func:`configure` (the Hub and the commands do this), else ``$XK_STATE_DIR``. Without either, or when the
directory does not exist, nothing is written: library use and test runs never create files implicitly.

A site can have functions of its own, in ``hooks.py`` in the state directory or in the module that ``$XK_HOOKS_MODULE`` names. The file is
loaded when it is needed, and again when it has changed. Each of these is optional::

    def notify(kind, text, **meta): ...               # send the alert to a chat or by e-mail as well
    def audit_log(actor, text, **meta): ...           # write the entry to another log instead of audit.jsonl
    def issuer(found, *, said, env, card, line): ...  # correct who submits a job: see provenance.py for the fields of `found`

A program can pass them to :func:`register` instead. One that fails is logged, and the work goes on: reporting must never break scheduling.
"""
from __future__ import annotations

import contextlib
import functools
import importlib
import json
import logging
import os
import sys
import threading
import time
from types import ModuleType
from typing import Callable, Optional

log = logging.getLogger('x_sched.hooks')

TAIL_BYTES, DAY_S = 4 << 20, 86400

_WRITING, _LOADING = threading.Lock(), threading.RLock()
_STATE: dict[str, Optional[str]] = {'dir': None}
_REGISTERED: dict[str, Callable] = {}


def configure(state_dir: Optional[str] = None) -> Optional[str]:
    """Set the directory of the JSONL files and of hooks.py (e.g. the Hub's state dir). ``None`` resets it. Returns the one before."""
    before, _STATE['dir'] = _STATE['dir'], os.path.expanduser(str(state_dir)) if state_dir else None
    return before


def state_dir() -> Optional[str]:
    """The directory of the JSONL files and of hooks.py, or None when neither configure() nor $XK_STATE_DIR set one."""
    d = _STATE['dir'] or os.environ.get('XK_STATE_DIR')
    return os.path.expanduser(d) if d else None


def register(notify: Optional[Callable] = None, audit_log: Optional[Callable] = None, issuer: Optional[Callable] = None) -> None:
    """Use these functions instead of those in hooks.py. Passing ``None`` for one keeps what there is."""
    _REGISTERED.update({what: fn for what, fn in dict(notify=notify, audit_log=audit_log, issuer=issuer).items() if fn is not None})


def reset() -> None:
    """Forget the registered functions, hooks.py and the configured state dir (back to the JSONL defaults)."""
    _STATE['dir'] = None
    _REGISTERED.clear()
    _site.cache_clear()


@functools.lru_cache(maxsize=1)
def _site(name: str, path: str, written: int) -> Optional[ModuleType]:
    """The module `name`, or else the file `path`, as it was `written` last. 0: there is none."""
    try:
        if name:
            return importlib.import_module(name)
        if written:
            module = sys.modules['x_sched_site_hooks'] = ModuleType('x_sched_site_hooks')          # not an import, which could take older bytecode
            module.__file__ = path
            with open(path, 'rb') as fh:
                exec(compile(fh.read(), path, 'exec', dont_inherit=True), module.__dict__)
            return module
    except (Exception, SystemExit) as e:  # noqa: BLE001
        log.warning('cannot load %s: %r', name or path, e)
    return None


def _function(what: str) -> Optional[Callable]:
    """What this site has for `what`: a registered function, or else one in its module."""
    if what in _REGISTERED:
        return _REGISTERED[what]
    folder, written = state_dir(), 0
    path = os.path.join(folder, 'hooks.py') if folder else ''
    with contextlib.suppress(OSError):
        written = os.stat(path).st_mtime_ns
    with _LOADING:                                     # the Hub reports from several threads
        found = getattr(_site((os.environ.get('XK_HOOKS_MODULE') or '').strip(), path, written), what, None)
    return found if callable(found) else None


def _append_jsonl(name: str, rec: dict) -> bool:
    d = state_dir()
    if not d or not os.path.isdir(d):
        return False
    try:
        line = json.dumps(rec, ensure_ascii=False, default=str) + '\n'
        with _WRITING, open(os.path.join(d, name), 'a', encoding='utf-8') as fh:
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
    """Record an alert, and deliver it with the function of this site. It is recorded all the same, because the dashboard reads the file."""
    recorded, fn = default_notify(kind, text, **meta), _function('notify')
    if fn is None:
        return recorded
    try:
        return fn(kind, text, **meta)
    except (Exception, SystemExit) as e:  # noqa: BLE001
        log.warning('notify hook failed (%s): %r', kind, e)
        return None


def audit_log(actor: str, text: str, **meta) -> object:
    """Record an operations-log entry with the function of this site (default: JSONL + logging)."""
    fn = _function('audit_log') or default_audit_log
    try:
        return fn(actor, text, **meta)
    except (Exception, SystemExit) as e:  # noqa: BLE001
        log.warning('audit_log hook failed (%s): %r', actor, e)
        return None


def issuer(found: dict[str, str], **about) -> dict[str, str]:
    """Who submits a job: what x-sched has `found`, and what the function of this site says differently."""
    if fn := _function('issuer'):
        try:
            return {**found, **(fn(dict(found), **about) or {})}
        except (Exception, SystemExit) as e:  # noqa: BLE001
            log.warning('issuer hook failed: %r', e)
    return found


@functools.lru_cache(maxsize=1)
def _recorded(path: str, size: int) -> list[dict]:
    """The alerts at the end of the file, up to a day before the last one, the newest first. They are read again when the size changes."""
    with open(path, 'rb') as fh:
        fh.seek(max(0, size - TAIL_BYTES))
        lines = fh.read().splitlines()
    alerts: list[dict] = []
    for line in reversed(lines):
        try:
            rec = json.loads(line)
            alert = dict(id=str(rec.get('dedup') or rec['text']), ts=float(rec['ts']), kind=str(rec['kind']), msg=str(rec['text']), line=str(rec.get('line') or ''),
                         host=str(rec.get('where') or ''), level=str(rec.get('level') or ('info' if rec.get('digest') else 'warn')))
        except (ValueError, KeyError, TypeError, AttributeError):          # a line that is cut, not complete yet, or from another program
            continue
        if alerts and alert['ts'] < alerts[0]['ts'] - DAY_S:
            break
        alerts.append(alert)
    return alerts


def recent_alerts(now: float, limit: int = 100) -> list[dict]:
    """The alerts of the last day, the newest first. Of those with the same ``dedup`` key only the last is listed."""
    path, found = os.path.join(state_dir() or '', 'notify.jsonl'), {}
    try:
        alerts = _recorded(path, os.path.getsize(path)) if state_dir() else []
    except OSError:
        return []
    for alert in alerts:
        if alert['ts'] >= now - DAY_S and len(found) < limit:
            found.setdefault(alert['id'], alert)
    return list(found.values())
