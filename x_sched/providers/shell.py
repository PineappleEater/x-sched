"""Generic shell-command provider for elastic backends (RunPod, Lambda, Slurm, cloud VMs).

Wraps `acquire_cmd` / `release_cmd` from Hub config (`booking`, `virtual_slots`, or
explicit `providers.<name>`) with per-quota-group locking so concurrent slot
acquisitions cannot race account caps.
"""
from __future__ import annotations

import subprocess
import threading
from typing import Any, Callable

from .base import Provider


def _slot_fields(slot: Any) -> dict[str, str]:
    if isinstance(slot, dict):
        host = str(slot.get('host', ''))
        index = str(slot.get('index', ''))
        sid = str(slot.get('id') or (f'{host}/{index}' if host else ''))
        return dict(
            id=sid,
            slot=sid,
            host=host,
            index=index,
            pool=str(slot.get('pool', '')),
            tier=str(slot.get('tier', '')),
            quota_group=str(slot.get('quota_group', '')),
        )
    host = str(getattr(slot, 'host', ''))
    index = str(getattr(slot, 'index', ''))
    sid = str(getattr(slot, 'id', '') or (f'{host}/{index}' if host else ''))
    return dict(
        id=sid,
        slot=sid,
        host=host,
        index=index,
        pool=str(getattr(slot, 'pool', '')),
        tier=str(getattr(slot, 'tier', '')),
        quota_group=str(getattr(slot, 'quota_group', '')),
    )


class ShellProvider(Provider):
    """Config-driven shell provider wrapping `acquire_cmd` and `release_cmd`."""

    def __init__(
        self,
        name: str = 'shell',
        pool: str = '',
        *,
        cfg: dict | None = None,
        acquire_cmd: str = '',
        release_cmd: str = '',
        hosts: tuple[str, ...] | list[str] | set[str] | None = None,
        timeout_s: float = 420.0,
        enabled: bool = True,
        runner: Callable[[str, float], tuple[int, str]] | None = None,
    ):
        self.name = str(name or 'shell')
        self.pool = str(pool or '')
        self.cfg = cfg if cfg is not None else {}
        self.acquire_cmd = str(acquire_cmd or '')
        self.release_cmd = str(release_cmd or '')
        self.hosts = frozenset(hosts) if hosts else frozenset()
        self.timeout_s = float(timeout_s)
        self.enabled = bool(enabled)
        self._runner = runner
        self._locks: dict[str, threading.Lock] = {}
        self._locks_mu = threading.Lock()

    def lock_for(self, key: str) -> threading.Lock:
        with self._locks_mu:
            lk = self._locks.get(key)
            if lk is None:
                lk = self._locks[key] = threading.Lock()
            return lk

    def raw_command_for(self, slot: Any, kind: str) -> str:
        """Look up the unformatted command template for `slot` and `kind` ('acquire' | 'release')."""
        field = f'{kind}_cmd'
        explicit = self.acquire_cmd if kind == 'acquire' else self.release_cmd if kind == 'release' else ''
        if explicit:
            return explicit
        f = _slot_fields(slot)
        cfg = self.cfg or {}
        psec = (cfg.get('providers') or {}).get(self.name)
        if isinstance(psec, dict) and psec.get(field):
            return str(psec[field])
        booking = (cfg.get('booking') or {}).get(f['host'])
        if isinstance(booking, dict) and booking.get(field):
            return str(booking[field])
        vs = next(
            (v for v in cfg.get('virtual_slots', ()) if f"{v.get('host', '')}/{v.get('index', '')}" == f['id']),
            None,
        )
        if isinstance(vs, dict) and vs.get(field):
            return str(vs[field])
        return ''

    def command_for(self, slot: Any, kind: str) -> str | None:
        """Return the formatted shell command for `slot` and `kind`, or None if unconfigured."""
        tmpl = self.raw_command_for(slot, kind)
        if not tmpl:
            return None
        f = _slot_fields(slot)
        return tmpl.format(**f)

    def matches_slot(self, slot: Any) -> bool:
        f = _slot_fields(slot)
        if self.hosts and f['host'] not in self.hosts:
            return False
        if self.pool:
            return f['pool'] == self.pool
        return bool(self.raw_command_for(slot, 'acquire') or self.raw_command_for(slot, 'release'))

    def eligible(self, task: Any, ctx: dict | None = None) -> str:
        if not self.enabled:
            return f'provider {self.name} is disabled'
        return ''

    def run_command(self, cmd: str, *, lock_key: str = '', timeout_s: float | None = None) -> dict:
        """Execute a shell command serialized by `lock_key`."""
        tout = self.timeout_s if timeout_s is None else float(timeout_s)
        lk = self.lock_for(lock_key or cmd)
        with lk:
            if self._runner is not None:
                try:
                    rc, out = self._runner(cmd, tout)
                    rc = int(rc)
                    out = str(out or '')[-200:]
                except subprocess.TimeoutExpired as e:
                    rc, out = -9, f'timeout after {e.timeout}s'
                except Exception as e:  # noqa: BLE001
                    rc, out = -1, str(e)[:200]
            else:
                try:
                    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=tout)
                    rc, out = r.returncode, (r.stdout or '')[-200:]
                except subprocess.TimeoutExpired as e:
                    rc, out = -9, f'timeout after {e.timeout}s'
                except Exception as e:  # noqa: BLE001
                    rc, out = -1, str(e)[:200]
        return dict(ok=(rc == 0), rc=rc, out=out, cmd=cmd)

    def _run_slot_action(self, slot: Any, kind: str) -> dict:
        f = _slot_fields(slot)
        cmd = self.command_for(slot, kind)
        if not cmd:
            return dict(
                ok=False,
                rc=-2,
                out=f'no {kind}_cmd configured for slot {f["id"]}',
                slot=f['id'],
                kind=kind,
                quota_group=f['quota_group'],
                cmd='',
            )
        res = self.run_command(cmd, lock_key=f['quota_group'] or f['id'])
        res.update(slot=f['id'], kind=kind, quota_group=f['quota_group'])
        return res

    def acquire(self, slot: Any) -> dict:
        return self._run_slot_action(slot, 'acquire')

    def release(self, slot: Any) -> dict:
        return self._run_slot_action(slot, 'release')


def build_shell_providers(cfg: dict | None) -> list[ShellProvider]:
    """Instantiate configured shell providers from `cfg['providers']` plus the default fallback."""
    cfg = cfg or {}
    out: list[ShellProvider] = []
    for pname, spec in sorted((cfg.get('providers') or {}).items()):
        if not isinstance(spec, dict):
            continue
        ptype = str(spec.get('type') or 'shell').strip().lower()
        if ptype != 'shell':
            continue
        out.append(
            ShellProvider(
                name=pname,
                pool=str(spec.get('pool') or ''),
                cfg=cfg,
                acquire_cmd=str(spec.get('acquire_cmd') or ''),
                release_cmd=str(spec.get('release_cmd') or ''),
                hosts=spec.get('hosts') or (),
                timeout_s=float(spec.get('timeout_s', 420.0)),
                enabled=bool(spec.get('enabled', True)),
            )
        )
    if not any(p.name == 'shell' for p in out):
        out.append(ShellProvider(name='shell', pool='', cfg=cfg))
    return out
