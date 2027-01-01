"""What /proc says about processes: which job they belong to, how much memory and CPU they use, and how to stop them."""
from __future__ import annotations

import os
import signal
import subprocess
import time


def _read_proc(path: str, default: str = '') -> str:
    """Best-effort text read for /proc or /sys pseudo-files."""
    try:
        with open(path, encoding='utf-8', errors='replace') as fh:
            return fh.read()
    except OSError:
        return default


MEM_FILE_FRAC = float(os.environ.get('XK_MEM_FILE_FRAC', '0.3'))


def _proc_stat_fields(pid, proc='/proc'):
    """Read (ppid, pgrp, sid, start_ticks) from <proc>/<pid>/stat safely."""
    try:
        with open(os.path.join(proc, str(int(pid)), 'stat'), encoding='utf-8', errors='replace') as fh:
            raw = fh.read()
        fields = raw.rsplit(')', 1)[1].split()
        if len(fields) < 20:
            return None
        return int(fields[1]), int(fields[2]), int(fields[3]), int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def _proc_uid(pid, proc='/proc'):
    try:
        return os.stat(os.path.join(proc, str(int(pid)))).st_uid
    except (OSError, ValueError):
        return None


def _proc_attempt_env(pid, proc='/proc', uid=None, owner=None):
    """Read XK_ATTEMPT from an own-UID process environ (strictly scoped by owner when given)."""
    my_uid = os.getuid() if uid is None else uid
    if _proc_uid(pid, proc) != my_uid:
        return None
    try:
        with open(os.path.join(proc, str(int(pid)), 'environ'), 'rb') as fh:
            env = fh.read()
    except (OSError, ValueError):
        return None
    i = env.find(b'XK_ATTEMPT=')
    if i < 0 or (i > 0 and env[i - 1] != 0):
        return None
    if owner is not None and b'\0XK_CHECKPOINT_FILE=' + owner.encode() not in b'\0' + env:
        return None
    end = env.find(b'\0', i)
    aid = env[i + 11:end if end >= 0 else None].decode(errors='replace').strip()
    return aid or None


def job_group(pid, own, proc='/proc', uid=None):
    """Map pid to its owning job group via pgid, sid, or own-UID /proc PPID ancestor chain (monotonic start_ticks)."""
    want = {int(x) for x in (own or ()) if isinstance(x, int) and x > 0}
    if pid in want:
        return pid
    st = _proc_stat_fields(pid, proc) if os.path.isdir(proc) else None
    if st is not None:
        ppid, pg, sid, start_ticks = st
        if pg in want:
            return pg
        if sid in want:
            return sid
        my_uid = os.getuid() if uid is None else uid
        if want and _proc_uid(pid, proc) == my_uid:
            seen, cur, child_ticks = {int(pid)}, ppid, start_ticks
            for _ in range(64):
                if cur <= 1 or cur in seen:
                    break
                seen.add(cur)
                if _proc_uid(cur, proc) != my_uid:
                    break
                pst = _proc_stat_fields(cur, proc)
                if pst is None:
                    break
                p_ppid, p_pg, p_sid, p_ticks = pst
                if p_ticks > child_ticks:
                    break
                if cur in want:
                    return cur
                if p_pg in want:
                    return p_pg
                if p_sid in want:
                    return p_sid
                child_ticks, cur = p_ticks, p_ppid
        return pg
    pg = os.getpgid(pid)
    if pg in want:
        return pg
    try:
        sid = os.getsid(pid)
    except OSError:
        return pg
    return sid if sid in want else pg


def collect_job_descendants(root_pid, proc='/proc', uid=None, tracked=None, root_start_ticks=None, exclude_pids=None):
    """Collect own-UID live job tree {pid: (pgid, sid, start_ticks)} including detached sessions."""
    if not os.path.isdir(proc):
        return {}
    my_uid = os.getuid() if uid is None else uid
    me = os.getpid()
    try:
        my_pgrp = os.getpgrp()
    except OSError:
        my_pgrp = -1
    excluded = {int(x) for x in (exclude_pids or ()) if isinstance(x, int) and x > 0}
    try:
        names = os.listdir(proc)
    except OSError:
        return {}
    ptbl = {}
    for n in names:
        if not n.isdigit():
            continue
        p = int(n)
        if p <= 1 or p == me or p in excluded:
            continue
        if _proc_uid(p, proc) != my_uid:
            continue
        st = _proc_stat_fields(p, proc)
        if st is not None:
            ptbl[p] = st
    matched, matched_groups = {}, set()
    root_i = int(root_pid) if isinstance(root_pid, int) and root_pid > 1 else 0
    if root_i and root_i not in excluded:
        rst = ptbl.get(root_i)
        if rst is not None and (root_start_ticks is None or rst[3] == int(root_start_ticks)):
            matched[root_i] = (rst[1], rst[2], rst[3])
            if root_i != my_pgrp:
                matched_groups.add(root_i)
        elif rst is None and root_start_ticks is not None and root_i != my_pgrp:
            matched_groups.add(root_i)
    for raw_p, raw_ticks in (tracked or {}).items():
        try:
            tp, tticks = int(raw_p), int(raw_ticks)
        except (TypeError, ValueError):
            continue
        if tp <= 1 or tp == me or tp in excluded:
            continue
        tst = ptbl.get(tp)
        if tst is not None and tst[3] == tticks:
            matched[tp] = (tst[1], tst[2], tst[3])
            if (tst[1] == tp or tst[2] == tp) and tp != my_pgrp:
                matched_groups.add(tp)
    if not matched and not matched_groups:
        return {}
    changed, iters = True, 0
    while changed and iters < 64:
        changed = False
        iters += 1
        for p, (ppid, pgid, sid, ticks) in ptbl.items():
            if p in matched:
                continue
            if root_start_ticks is not None and ticks < int(root_start_ticks):
                continue
            hit = (pgid in matched_groups) or (sid in matched_groups)
            if not hit:
                seen, cur, child_ticks = {p}, ppid, ticks
                for _ in range(64):
                    if cur <= 1 or cur in seen or cur in excluded:
                        break
                    seen.add(cur)
                    if cur in matched:
                        if matched[cur][2] <= child_ticks:
                            hit = True
                        break
                    pinfo = ptbl.get(cur)
                    if pinfo is None or pinfo[3] > child_ticks:
                        break
                    child_ticks, cur = pinfo[3], pinfo[0]
            if hit:
                matched[p] = (pgid, sid, ticks)
                if (pgid == p or sid == p) and p != my_pgrp:
                    matched_groups.add(p)
                changed = True
    return matched


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def attempt_procs(proc='/proc', uid=None, owner=None):
    """Return {pid: (attempt, age_s)} for processes owned by this user carrying XK_ATTEMPT in /proc/<pid>/environ.
    Env vars survive setsid/nohup detachment; `owner` filters by XK_CHECKPOINT_FILE prefix so co-located agents do not interfere.
    Returns empty on systems without /proc."""
    out, uid = {}, os.getuid() if uid is None else uid
    try:
        names = os.listdir(proc)
        boot = time.time() - float(open(os.path.join(proc, 'uptime')).read().split()[0])
        hz = os.sysconf('SC_CLK_TCK')
    except (OSError, ValueError, IndexError):
        return out
    me = os.getpid()
    for n in names:
        if not n.isdigit() or int(n) == me:
            continue
        d = os.path.join(proc, n)
        try:
            if os.stat(d).st_uid != uid:
                continue
            env = open(os.path.join(d, 'environ'), 'rb').read()
            i = env.find(b'XK_ATTEMPT=')
            if i < 0 or (i > 0 and env[i - 1] != 0):
                continue
            if owner is not None and b'\0XK_CHECKPOINT_FILE=' + owner.encode() not in b'\0' + env:
                continue
            aid = env[i + 11:env.find(b'\0', i) if env.find(b'\0', i) >= 0 else None].decode(errors='replace')
            st = open(os.path.join(d, 'stat')).read()
            start = int(st.rsplit(')', 1)[1].split()[19]) / hz
            if aid:
                out[int(n)] = (aid, time.time() - (boot + start))
        except (OSError, ValueError, IndexError):
            continue
    return out


def kill_strays(pids, grace=10.0, expected_ticks=None, proc='/proc', uid=None):
    """Send SIGTERM, wait up to grace seconds, then SIGKILL survivors. When expected_ticks is given, verify UID and start_ticks before each signal (skip missing entries)."""
    my_uid = os.getuid() if uid is None else uid
    strict_identity = expected_ticks is not None
    ticks_map = {int(k): int(v) for k, v in (expected_ticks or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}

    def _same_proc(p):
        if not strict_identity:
            return True
        exp = ticks_map.get(int(p))
        if exp is None:
            return False
        if _proc_uid(p, proc) != my_uid:
            return False
        st = _proc_stat_fields(p, proc)
        return st is not None and st[3] == exp

    for p in pids:
        if not _same_proc(p):
            continue
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass
    end = time.time() + grace
    while time.time() < end and any(_alive(p) and _same_proc(p) for p in pids):
        time.sleep(0.5)
    for p in pids:
        if _alive(p) and _same_proc(p):
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass


def _alive(p):
    try:
        os.kill(p, 0)
    except OSError:
        return False
    try:
        return open(f'/proc/{p}/stat').read().rsplit(')', 1)[1].split()[0] != 'Z'
    except (OSError, IndexError):
        return True


GROUP_TICKS = {}     # pgid -> cumulative utime+stime (+ cutime+cstime) ticks from latest scan; updated by group_mem_gib
GROUP_D_STATE = {}   # pgid -> {'pids': [...], 'wchan': str} for child processes currently in kernel D state


def _pss_charge_kb(path):
    """Host memory charge (KiB) for one process: Pss_Anon + Pss_Shmem + MEM_FILE_FRAC * Pss_File (default 0.3).
    Discounting reclaimable file-backed page cache avoids overcharging mmap-heavy workloads; real memory pressure is guarded by MemAvailable (mem_floor_gib).
    Falls back to full Pss when the kernel does not report Pss_Anon."""
    v = {}
    with open(path) as f:
        for l in f:
            k = l.split(':', 1)[0]
            if k in ('Pss', 'Pss_Anon', 'Pss_File', 'Pss_Shmem'):
                v[k] = int(l.split()[1])
    if 'Pss_Anon' not in v:
        return v.get('Pss', 0)
    return v['Pss_Anon'] + v.get('Pss_Shmem', 0) + MEM_FILE_FRAC * v.get('Pss_File', 0)


def group_mem_gib(pgids, proc='/proc'):
    """Return {pgid: GiB} for the given groups via /proc/<pid>/smaps_rollup on Linux (see _pss_charge_kb) or ps RSS elsewhere.
    On Linux, also accumulates utime+stime+cutime+cstime into GROUP_TICKS (including reaped short-lived children)
    and falls back to session ID and PPID ancestry so wrappers like `timeout` or setsid children stay attributed."""
    want, out = set(pgids), {g: 0.0 for g in pgids}
    if not want:
        return out
    if os.path.isdir(os.path.join(proc, 'self')):
        ticks = {g: 0 for g in want}
        d_state = {}
        # Build a full (pid -> state, ppid, pgid, sid, ticks, path) table, attribute whole trees via pgid/sid/PPID,
        # and record D-state processes and wchan (skipping smaps_rollup on D-state processes to avoid NFS mmap_lock stalls).
        ptbl = {}
        for e in os.scandir(proc):
            if not e.name.isdigit():
                continue
            try:
                f_ = open(e.path + '/stat').read().rsplit(')', 1)[1].split()
                ptbl[int(e.name)] = (f_[0], int(f_[1]), int(f_[2]), int(f_[3]),
                                     int(f_[11]) + int(f_[12]) + int(f_[13]) + int(f_[14]), e.path)
            except (OSError, ValueError, IndexError, StopIteration):
                continue
        for pid, (st, ppid, pgid, sid, tk, epath) in ptbl.items():
            g = pgid if pgid in want else (sid if sid in want else None)
            if g is None:
                seen, cur = {pid}, ppid
                while cur > 1 and cur not in seen:
                    if cur in want:
                        g = cur
                        break
                    seen.add(cur)
                    pinfo = ptbl.get(cur)
                    if not pinfo:
                        break
                    if pinfo[2] in want:
                        g = pinfo[2]
                        break
                    if pinfo[3] in want:
                        g = pinfo[3]
                        break
                    cur = pinfo[1]
            if g in want:
                ticks[g] += tk
                if st == 'D':
                    wchan = _read_proc(epath + '/wchan').strip()[:80]
                    ent = d_state.setdefault(g, dict(pids=[], wchan=''))
                    ent['pids'].append(pid)
                    if wchan and wchan != '0' and not ent['wchan']:
                        ent['wchan'] = wchan
                else:
                    try:
                        out[g] += _pss_charge_kb(epath + '/smaps_rollup') / 2**20
                    except OSError:
                        pass
        GROUP_TICKS.clear()
        GROUP_TICKS.update(ticks)
        GROUP_D_STATE.clear()
        GROUP_D_STATE.update(d_state)
        return out
    ps = subprocess.run(['ps', '-axo', 'pgid=,sess=,rss='], capture_output=True, text=True).stdout
    for line in ps.splitlines():
        f_ = line.split()
        try:
            g, rss = int(f_[0]), int(f_[-1])
        except (ValueError, IndexError):
            continue
        if g not in want and len(f_) == 3 and f_[1].isdigit():   # macOS sess is a kernel pointer, not a numeric SID
            g = int(f_[1])
        if g in want:
            out[g] += rss / 2**20
    return out
