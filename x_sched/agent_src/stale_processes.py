"""Old processes of this user that hang in the kernel, or that keep computing after their session has ended. They are reported, not stopped."""
from __future__ import annotations

import json
import os
import threading
import time

from .processes import _read_proc


class StaleProcessMixin:
    _ORPHAN_PY_WHITELIST = (
        'agent.py', 'mem_guard.py', 'gpu_idle_guard.py', 'hub.py', 'colab.py',
        'jupyter', 'ipykernel', 'vscode', 'tensorboard',
        '-m x_sched', 'bin/x-sched',       # scheduler daemons started as `python -m x_sched...` or via the console script
    )

    @staticmethod
    def _parse_proc_stat(st):
        lp, rp = st.find('('), st.rfind(')')
        if lp < 0 or rp <= lp:
            return None
        comm = st[lp + 1:rp][:48]
        fields = st[rp + 2:].split()
        if len(fields) < 20:
            return None
        try:
            return dict(
                comm=comm, state=fields[0], ppid=int(fields[1]), pgrp=int(fields[2]), sid=int(fields[3]),
                utime=int(fields[11]), stime=int(fields[12]), start_ticks=int(fields[19]),
            )
        except ValueError:
            return None

    _TRANSIENT_D_WCHANS = frozenset(('folio_wait_bit_common', 'wait_on_page_bit_common', 'wait_on_page_bit', 'io_schedule', 'blk_mq_get_tag'))
    _NON_JOB_DAEMON_COMMS = frozenset(('hermes', 'node', 'sshd', 'tailscaled', 'dockerd', 'containerd', 'rclone', 'code', 'cursor', 'syncthing'))

    def scan_d_zombies(self, job_by_pgid=None, proc='/proc', uid=None, agent_pid=None):
        """Non-blocking scan (run outside self.lock) for long-lived stale processes owned by this uid:
        1) D-state zombies (kind='d_state'): reads only /proc/uptime, stat, and wchan (never cmdline/environ/cwd on D-state processes);
           ignores mangled C++ wchan (_ZN...) and restricts uid=0 containers to agent/job descendants.
        2) High-CPU orphaned Python processes (kind='orphan_py'): owned by this uid, non-D, reparented to init/systemd,
           age >= d_zombie_min_age_s, sustained CPU >= orphan_py_min_cpu, not in active jobs or protected_processes."""
        if not os.path.isdir(proc):
            return []
        try:
            with open(os.path.join(proc, 'uptime')) as _uf:
                uptime_s = float(_uf.read().split()[0])
            hz = float(os.sysconf('SC_CLK_TCK') or 100)
        except (OSError, ValueError, AttributeError):
            return []
        cfg = getattr(self, 'cfg', None) or {}
        min_age_s = float(cfg.get('d_zombie_min_age_s', 86400.0))
        min_cpu = float(cfg.get('orphan_py_min_cpu', 0.30))
        raw_protected = cfg.get('protected_processes') or ()
        if isinstance(raw_protected, str):
            raw_protected = [x for x in raw_protected.split(',') if x.strip()]
        orphan_whitelist = self._ORPHAN_PY_WHITELIST + tuple(
            str(x).strip().lower() for x in raw_protected if str(x).strip()
        )
        my_uid = os.getuid() if uid is None else int(uid)
        me = os.getpid() if agent_pid is None else int(agent_pid)
        jmap = {int(k): v for k, v in (job_by_pgid or {}).items()}
        live_attempts = set(getattr(self, 'jobs', None) or {}) | set(getattr(self, 'waiting', None) or {})
        try:
            entries = os.listdir(proc)
        except OSError:
            return []

        own_procs = {}
        for pid_s in entries:
            if not pid_s.isdigit():
                continue
            pid = int(pid_s)
            pdir = os.path.join(proc, pid_s)
            try:
                if os.stat(pdir).st_uid != my_uid:
                    continue
                with open(os.path.join(pdir, 'stat')) as _sf:
                    inf = self._parse_proc_stat(_sf.read())
            except OSError:
                continue
            if inf is not None:
                own_procs[pid] = inf

        ext_procs = {}

        def anc_info(p):
            if p in own_procs:
                return own_procs[p]
            if p in ext_procs:
                return ext_procs[p]
            inf = None
            if p > 0:
                try:
                    with open(os.path.join(proc, str(p), 'stat')) as _af:
                        inf = self._parse_proc_stat(_af.read())
                except OSError:
                    inf = None
            ext_procs[p] = inf
            return inf

        def job_of(p):
            cur = p
            seen = set()
            for _ in range(32):
                if cur in seen or cur <= 0:
                    break
                seen.add(cur)
                inf = own_procs.get(cur)
                if inf is None:
                    hit = jmap.get(cur)
                    if hit:
                        return hit
                    break
                hit = jmap.get(cur) or jmap.get(inf['pgrp']) or jmap.get(inf['ppid'])
                if hit:
                    return hit
                cur = inf['ppid']
            return ('', '')

        cmd_cache = {}
        env_cache = {}
        d_thr_cache = {}

        def has_d_thread(p):
            if p in d_thr_cache:
                return d_thr_cache[p]
            inf = own_procs.get(p)
            if inf and inf['state'] == 'D':
                d_thr_cache[p] = True
                return True
            tdir = os.path.join(proc, str(p), 'task')
            res = False
            if os.path.isdir(tdir):
                try:
                    for tid in os.listdir(tdir):
                        if not tid.isdigit():
                            continue
                        with open(os.path.join(tdir, tid, 'stat')) as _tf:
                            tinf = self._parse_proc_stat(_tf.read())
                        if tinf and tinf['state'] == 'D':
                            res = True
                            break
                except OSError:
                    pass
            d_thr_cache[p] = res
            return res

        def read_non_d_cmdline(p):
            if p in cmd_cache:
                return cmd_cache[p]
            inf = own_procs.get(p)
            if not inf or has_d_thread(p):
                return ''
            txt = ''
            try:
                with open(os.path.join(proc, str(p), 'cmdline'), 'rb') as _cf:
                    raw = _cf.read(512)
                txt = raw.replace(b'\x00', b' ').decode('utf-8', errors='replace').strip()
            except OSError:
                txt = ''
            cmd_cache[p] = txt
            return txt

        def read_non_d_environ(p):
            if p in env_cache:
                return env_cache[p]
            inf = own_procs.get(p)
            if not inf or has_d_thread(p):
                return b''
            raw = b''
            try:
                with open(os.path.join(proc, str(p), 'environ'), 'rb') as _ef:
                    raw = _ef.read(16384)
            except OSError:
                raw = b''
            env_cache[p] = raw
            return raw

        our_roots = {me} | set(jmap.keys())

        def in_our_container_scope(p, allow_env=False):
            cur = p
            seen = set()
            for _ in range(32):
                if cur in seen or cur <= 0:
                    break
                seen.add(cur)
                if cur in our_roots:
                    return True
                inf = own_procs.get(cur)
                if inf is None:
                    break
                if inf['pgrp'] in our_roots or inf['ppid'] in our_roots:
                    return True
                cur = inf['ppid']
            if allow_env:
                env_b = b'\x00' + read_non_d_environ(p)
                if any(k in env_b for k in (b'\x00XK_ATTEMPT=', b'\x00XK_RTOK=', b'\x00XP_WORK=')):
                    return True
            return False

        def is_whitelisted_py(p):
            cur = p
            seen = set()
            for _ in range(16):
                if cur in seen or cur <= 0:
                    break
                seen.add(cur)
                if cur == me:
                    return True
                inf = own_procs.get(cur)
                if inf is None:
                    break
                cl = read_non_d_cmdline(cur).lower()
                if cl and any(w in cl for w in orphan_whitelist):
                    return True
                cur = inf['ppid']
            return False

        def has_live_attempt_env(p):
            if not live_attempts:
                return False
            env_b = read_non_d_environ(p)
            idx = env_b.find(b'XK_ATTEMPT=')
            if idx < 0 or (idx > 0 and env_b[idx - 1] != 0):
                return False
            end = env_b.find(b'\x00', idx)
            aid = env_b[idx + 11:end if end >= 0 else None].decode('utf-8', errors='replace')
            return aid in live_attempts

        def is_orphan_from_session(p):
            inf = own_procs.get(p)
            if not inf:
                return False
            parent = inf['ppid']
            if parent <= 1:
                return True
            anc = parent
            seen = {p}
            for _ in range(32):
                if anc in seen or anc <= 0:
                    break
                seen.add(anc)
                if anc == me:
                    return False
                ainf = anc_info(anc)
                if ainf is None:
                    return anc <= 1
                ac = ainf['comm'].lower()
                if ac.startswith(('sshd', 'tmux', 'screen', 'code', 'cursor')):
                    return False
                if ac in ('systemd', 'init', 'tini', 'dumb-init', 'docker-init'):
                    return True
                if ainf['ppid'] <= 1:
                    return True
                anc = ainf['ppid']
            return False

        def read_wchan(p):
            return _read_proc(os.path.join(proc, str(p), 'wchan')).strip()[:64]

        hist = getattr(self, '_proc_cpu_hist', None)
        if hist is None:
            hist = self._proc_cpu_hist = {}
        next_hist = {}
        d_min_samples = max(1, int(cfg.get('d_zombie_min_samples', 3)))
        d_min_span_s = float(cfg.get('d_zombie_min_span_s', 60.0))
        d_daemon_min_span_s = float(cfg.get('d_zombie_daemon_min_span_s', 1800.0))
        d_hist = getattr(self, '_d_state_hist', None)
        if d_hist is None:
            d_hist = self._d_state_hist = {}
        next_d_hist = {}
        found = []

        for pid in sorted(own_procs):
            if pid == me:
                continue
            inf = own_procs[pid]
            age_s = uptime_s - (inf['start_ticks'] / hz)
            state = inf['state']
            comm = inf['comm']
            is_py = comm == 'python' or comm.startswith(('python3', 'python2'))

            sustained_hot = False
            eff_cores = 0.0
            if is_py:
                cpu_s = (inf['utime'] + inf['stime']) / hz
                avg_cores = cpu_s / max(1.0, age_s)
                prev = hist.get(pid)
                if prev is not None and prev[2] == inf['start_ticks']:
                    dt = uptime_s - prev[0]
                    if dt >= 5.0:
                        recent_cores = max(0.0, (cpu_s - prev[1]) / dt)
                        hot = (prev[3] + 1) if recent_cores >= min_cpu else 0
                        next_hist[pid] = (uptime_s, cpu_s, inf['start_ticks'], hot)
                        sustained_hot = (hot >= 2) or (hot >= 1 and avg_cores >= min_cpu)
                        eff_cores = recent_cores
                    else:
                        next_hist[pid] = prev
                        sustained_hot = (prev[3] >= 2) or (prev[3] >= 1 and avg_cores >= min_cpu)
                        eff_cores = avg_cores
                else:
                    hot = 1 if avg_cores >= min_cpu else 0
                    next_hist[pid] = (uptime_s, cpu_s, inf['start_ticks'], hot)
                    sustained_hot = avg_cores >= min_cpu
                    eff_cores = avg_cores

            if age_s < min_age_s:
                continue

            if state == 'D':
                if my_uid == 0 and not in_our_container_scope(pid, allow_env=False):
                    continue
                wchan = read_wchan(pid)
                if wchan.startswith('_ZN'):
                    continue
                prev_d = d_hist.get(pid)
                if prev_d is not None and prev_d[0] == inf['start_ticks']:
                    first_d, streak = prev_d[1], prev_d[3] + 1
                else:
                    first_d, streak = uptime_s, 1
                d_span = max(0.0, uptime_s - first_d)
                next_d_hist[pid] = (inf['start_ticks'], first_d, uptime_s, streak)
                jname, jline = job_of(pid)
                is_slow_daemon = (not jname) and (
                    comm.lower() in self._NON_JOB_DAEMON_COMMS or wchan in self._TRANSIENT_D_WCHANS
                )
                req_span = max(d_min_span_s, d_daemon_min_span_s) if is_slow_daemon else d_min_span_s
                if streak < d_min_samples or d_span < req_span:
                    continue
                found.append(dict(pid=pid, comm=comm, kind='d_state', state='D',
                                  age_s=round(age_s), d_duration_s=round(d_span), d_samples=streak,
                                  wchan=wchan, job=jname, line=jline))
            elif is_py and sustained_hot:
                if my_uid == 0 and not in_our_container_scope(pid, allow_env=True):
                    continue
                jname, _ = job_of(pid)
                if jname or has_live_attempt_env(pid):
                    continue
                if not is_orphan_from_session(pid) or is_whitelisted_py(pid):
                    continue
                wchan = read_wchan(pid)
                cmd_snip = read_non_d_cmdline(pid)[:120]
                found.append(dict(pid=pid, comm=comm, kind='orphan_py', state=state,
                                  age_s=round(age_s), cpu_pct=round(eff_cores * 100.0, 1),
                                  wchan=wchan, cmd=cmd_snip, job='', line='scheduler'))

        self._proc_cpu_hist = next_hist
        self._d_state_hist = next_d_hist
        found.sort(key=lambda x: (-int(x.get('age_s') or 0), int(x.get('pid') or 0)))
        return found[:20]

    def run_d_zombie_scan(self, jmap, timeout_s=None, scan_fn=None):
        """Run scan_d_zombies in a single-flight daemon thread (default 10s timeout) so a stalled proc read
        never blocks the monitor loop; on timeout, reuse the last snapshot and emit one stall event."""
        cfg = getattr(self, 'cfg', None) or {}
        tmo = float(cfg.get('d_zombie_scan_timeout_s', 10.0) if timeout_s is None else timeout_s)
        prev_th = getattr(self, '_dz_thread', None)
        if prev_th is not None and prev_th.is_alive():
            if not getattr(self, '_dz_stall_warned', False):
                self._dz_stall_warned = True
                if hasattr(self, 'emit') and hasattr(self, 'outbox'):
                    self.emit('d_zombie_scan_stalled', timeout_s=tmo)
                print(json.dumps(dict(ts=time.time(), event='D_ZOMBIE_SCAN_STALLED', timeout_s=tmo)), flush=True)
            return getattr(self, 'd_zombies', None) or []

        if getattr(self, '_dz_stall_warned', False):
            self._dz_stall_warned = False
            print(json.dumps(dict(ts=time.time(), event='D_ZOMBIE_SCAN_RECOVERED')), flush=True)

        fn = scan_fn or self.scan_d_zombies
        done = threading.Event()

        def _worker():
            try:
                self.d_zombies = fn(jmap)
            except Exception as exc:  # noqa: BLE001
                print(json.dumps(dict(ts=time.time(), event='D_ZOMBIE_SCAN_ERR', error=repr(exc)[:200])), flush=True)
            finally:
                done.set()

        th = threading.Thread(target=_worker, name='xk-dz-scan', daemon=True)
        self._dz_thread = th
        th.start()
        if done.wait(max(0.05, tmo)):
            return getattr(self, 'd_zombies', None) or []

        self._dz_stall_warned = True
        if hasattr(self, 'emit') and hasattr(self, 'outbox'):
            self.emit('d_zombie_scan_stalled', timeout_s=tmo)
        print(json.dumps(dict(ts=time.time(), event='D_ZOMBIE_SCAN_STALLED', timeout_s=tmo)), flush=True)
        return getattr(self, 'd_zombies', None) or []
