"""What this node can do (`# requires_cap=`): sandboxes, network namespaces, vLLM, access to Google Drive."""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import urllib.request

from .files import _read_text
from .processes import _read_proc


class CapabilityMixin:
    def _probe_drive_access(self):
        """Short-timeout reachability probe for Google Drive API using current/configured proxy environment."""
        env = {**os.environ, **{k: str(v) for k, v in (self.cfg.get('env') or {}).items() if v is not None}}
        url = str(self.cfg.get('drive_probe_url') or 'https://www.googleapis.com/generate_204')
        timeout = float(self.cfg.get('drive_probe_timeout_s', 3.0))
        proxies = {}
        for sch in ('https', 'http'):
            pv = env.get(f'{sch}_proxy') or env.get(f'{sch.upper()}_PROXY')
            if pv:
                proxies[sch] = pv
        opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies)) if proxies else urllib.request.build_opener()
        req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'xkernel-probe'})
        try:
            with opener.open(req, timeout=timeout) as resp:
                return 200 <= int(getattr(resp, 'status', 200)) < 400
        except Exception:  # noqa: BLE001 — unreachable / bad proxy route / timeout
            return False

    @staticmethod
    def _is_wsl(proc_version='/proc/version'):
        """Detect WSL2 kernel (where concurrent CLONE_NEWNET under mirrored networking deadlocks rtnl_lock)."""
        v = _read_proc(proc_version).lower()
        return ('microsoft' in v) or ('wsl' in v)

    def _is_wsl_mirrored_loopback(self, proc_version='/proc/version', loopback_dev='/sys/class/net/loopback0'):
        """Detect local WSL2 mirrored networking (never for exec_wrapper remote proxies like Colab)."""
        if (getattr(self, 'cfg', None) or {}).get('exec_wrapper'):
            return False
        is_wsl = self._is_wsl() if proc_version == '/proc/version' else self._is_wsl(proc_version)
        return is_wsl and os.path.exists(loopback_dev)

    def _forbid_bwrap_netns(self, proc_version='/proc/version'):
        """True on WSL2 (or when cfg['forbid_bwrap_netns'] is explicitly set); disables netns caps & wraps bwrap."""
        if 'forbid_bwrap_netns' in (self.cfg or {}):
            return bool(self.cfg['forbid_bwrap_netns'])
        return self._is_wsl(proc_version)

    def detect_capabilities(self):
        caps = []
        def ok(cmd, timeout=10):
            try:
                return subprocess.run(cmd, capture_output=True, timeout=timeout, cwd='/').returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                return False
        # On WSL2 / forbid_bwrap_netns hosts: probe bwrap with --share-net (no CLONE_NEWNET / rtnl_lock)
        # so bwrap stays advertised for seccomp+--share-net sandboxes, while netns is only advertised on native Linux.
        forbid_netns = self._forbid_bwrap_netns()
        local_bwrap = os.path.expanduser('~/.local/bin/bwrap')
        bwrap_bin = shutil.which('bwrap') or (local_bwrap if os.path.isfile(local_bwrap) and os.access(local_bwrap, os.X_OK) else None)
        bwrap_probe = [bwrap_bin, '--ro-bind', '/', '/', '--dev', '/dev', '--unshare-all']
        if forbid_netns:
            bwrap_probe.append('--share-net')
        bwrap_probe.extend(['--die-with-parent', 'true'])
        has_bwrap = bool(bwrap_bin) and ok(bwrap_probe)
        has_unshare = bool(shutil.which('unshare')) and ok(['unshare', '-Ur', 'true'])
        has_netns = (not forbid_netns) and (has_bwrap or (bool(shutil.which('unshare')) and ok(['unshare', '-Ur', '-n', 'true'])))
        if has_bwrap:
            caps.append('bwrap')
        if has_netns:
            caps.append('netns')
        if has_unshare:
            caps.append('unshare')
        if has_bwrap or has_unshare:
            caps.append('sandbox_bwrap')
        py = (self.cfg.get('env') or {}).get('XP_PY')
        if py and os.access(py, os.X_OK) and ok([py, '-c', 'import importlib.util,sys;sys.exit(0 if importlib.util.find_spec("vllm") else 1)'], 30):
            caps.append('vllm')
        cfg_caps = list(self.cfg.get('caps') or [])
        if (self.cfg.get('drive_probe', True) is not False
                and os.environ.get('XK_SKIP_DRIVE_PROBE') != '1'
                and 'drive' not in cfg_caps and 'no_drive' not in cfg_caps):
            caps.append('drive' if self._probe_drive_access() else 'no_drive')
        if self._is_wsl_mirrored_loopback():
            caps.append('wsl_mirrored_loopback')
        self.caps = caps + [c for c in cfg_caps if c not in caps]     # append statically configured capabilities

    @staticmethod
    def _is_elf_executable(path: str) -> bool:
        try:
            if not (os.path.isfile(path) and os.access(path, os.X_OK)):
                return False
            with open(path, 'rb') as fh:
                return fh.read(4) == b'\x7fELF'
        except OSError:
            return False

    @classmethod
    def _find_real_bwrap(cls, exclude_dir: str, search_path: str | None = None) -> str:
        """Resolve canonical real ELF bwrap binary in Python (never matches shell wrappers or exclude_dir)."""
        excl = os.path.realpath(exclude_dir) if exclude_dir else ''
        raw_path = os.environ.get('PATH', '') if search_path is None else search_path
        dirs = [d for d in raw_path.split(os.pathsep) if d]
        for fallback in ('/usr/bin', '/bin', '/usr/local/bin', os.path.expanduser('~/.local/bin')):
            if fallback not in dirs:
                dirs.append(fallback)
        seen = set()
        for d in dirs:
            rd = os.path.realpath(d)
            if not rd or rd == excl or rd in seen:
                continue
            seen.add(rd)
            cand = os.path.join(d, 'bwrap')
            if cls._is_elf_executable(cand):
                rcand = os.path.realpath(cand)
                if os.path.dirname(rcand) != excl:
                    return rcand
        return ''

    def _ensure_bwrap_netns_guard(self, real_bwrap: str | None = None):
        """Defense-in-depth bwrap PATH guard on WSL2 / forbid_bwrap_netns hosts.
        - Hardcodes real ELF bwrap path resolved in Python (no runtime PATH search -> zero mutual recursion).
        - Guards re-entrancy via _XK_BWRAP_GUARD_ACTIVE=1.
        - Parses bwrap options with full arity table and stops at -- or first positional COMMAND.
        - Refuses (exit 125) --unshare-net or --unshare-all without --share-net."""
        bdir = os.path.join(self.path('runtime'), 'bin')
        os.makedirs(bdir, exist_ok=True)
        wp = os.path.join(bdir, 'bwrap')
        resolved = real_bwrap if real_bwrap is not None else ((self.cfg or {}).get('bwrap_real_bin') or self._find_real_bwrap(bdir))
        script = (
            '#!/bin/sh\n'
            '# xkernel netns guard: refuses CLONE_NEWNET when network namespaces are disabled on this host\n'
            '# without silently weakening network-isolation experiment contracts.\n'
            f'REAL_BWRAP={shlex.quote(str(resolved or ""))}\n'
            'if [ -z "$REAL_BWRAP" ] || [ ! -x "$REAL_BWRAP" ]; then\n'
            '  echo "[xkernel] netns guard: real ELF bwrap not found ($REAL_BWRAP)" >&2\n'
            '  exit 127\n'
            'fi\n'
            'if [ "${_XK_BWRAP_GUARD_ACTIVE:-0}" = "1" ]; then\n'
            '  exec "$REAL_BWRAP" "$@"\n'
            'fi\n'
            'export _XK_BWRAP_GUARD_ACTIVE=1\n'
            'has_unshare_net=0\n'
            'has_unshare_all=0\n'
            'has_share_net=0\n'
            'check_bwrap_args() {\n'
            '  while [ $# -gt 0 ]; do\n'
            '    case "$1" in\n'
            '      --) break ;;\n'
            '      --unshare-net) has_unshare_net=1; shift ;;\n'
            '      --unshare-all) has_unshare_all=1; shift ;;\n'
            '      --share-net) has_share_net=1; shift ;;\n'
            '      --help|--version|--unshare-user|--unshare-user-try|--unshare-ipc|--unshare-pid|\\\n'
            '      --unshare-uts|--unshare-cgroup|--unshare-cgroup-try|--disable-userns|\\\n'
            '      --assert-userns-disabled|--clearenv|--new-session|--die-with-parent|--as-pid-1)\n'
            '        shift ;;\n'
            '      --args|--argv0|--userns|--userns2|--pidns|--uid|--gid|--hostname|--chdir|\\\n'
            '      --unsetenv|--lock-file|--sync-fd|--remount-ro|--exec-label|--file-label|\\\n'
            '      --proc|--dev|--tmpfs|--mqueue|--dir|--seccomp|--add-seccomp-fd|--block-fd|\\\n'
            '      --userns-block-fd|--info-fd|--json-status-fd|--cap-add|--cap-drop|--perms|--size)\n'
            '        shift; [ $# -gt 0 ] && shift ;;\n'
            '      --setenv|--bind|--bind-try|--dev-bind|--dev-bind-try|--ro-bind|--ro-bind-try|\\\n'
            '      --bind-fd|--ro-bind-fd|--file|--bind-data|--ro-bind-data|--symlink|--chmod)\n'
            '        shift; [ $# -gt 0 ] && shift; [ $# -gt 0 ] && shift ;;\n'
            '      -*) shift ;;\n'
            '      *) break ;;\n'
            '    esac\n'
            '  done\n'
            '}\n'
            'check_bwrap_args "$@"\n'
            'if [ "$has_unshare_net" = "1" ] || { [ "$has_unshare_all" = "1" ] && [ "$has_share_net" = "0" ]; }; then\n'
            '  echo "[xkernel] netns guard: network namespace creation is forbidden on this host; add # requires_cap=netns to run on native Linux, or enforce offline isolation via seccomp with explicit --share-net." >&2\n'
            '  exit 125\n'
            'fi\n'
            'exec "$REAL_BWRAP" "$@"\n'
        )
        try:
            cur = _read_text(wp) if os.path.exists(wp) else None
        except OSError:
            cur = None
        if cur != script:
            with open(wp + '.tmp', 'w', encoding='utf-8') as f:
                f.write(script)
            os.chmod(wp + '.tmp', 0o755)
            os.replace(wp + '.tmp', wp)
        return bdir
