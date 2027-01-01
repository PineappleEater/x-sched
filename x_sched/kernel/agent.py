#!/usr/bin/env python3
# GENERATED FROM x_sched/agent_src/ — run scripts/build_agent.py
# Do not edit x_sched/kernel/agent.py directly; edit modules under x_sched/agent_src/ and rebuild.
"""Standalone xkernel node agent (single-file deployment, Python 3.10+ stdlib only).
Long-polls the hub outbound, launches job process groups with setsid + oom_score_adj=1000,
collects GPU/memory/host receipts, enforces host OOM protection, and operates autonomously while offline.
Usage: python3 agent.py agent.json"""
from __future__ import annotations
import contextlib, hashlib, hmac, json, os, re, shlex, shutil, signal, socket, subprocess, sys, threading, time, unicodedata, uuid
import urllib.request


def _job_gpu_list(obj) -> list[str]:
    """Return ordered GPU index strings assigned to a run command or active job dict."""
    gs = obj.get('gpus')
    if isinstance(gs, (list, tuple)) and gs:
        out = [str(x).strip() for x in gs if x is not None and str(x).strip()]
        if out:
            return out
    g = obj.get('gpu')
    if g is not None and str(g).strip():
        return [x.strip() for x in str(g).split(',') if x.strip()]
    return []


def _pick_master_port() -> str:
    """Bind an ephemeral TCP port on 127.0.0.1 and release it for single-host DDP MASTER_PORT."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return str(s.getsockname()[1])


def _preflight_vram_fits(dispatch_vram_gib, declared_vram_gib, slot_free_gib, safety_margin_gib=1.0):
    """Canonical Hub/Agent preflight VRAM check (pure stdlib mirror of vram_truth.preflight_vram_fits)."""
    disp = float(dispatch_vram_gib) if dispatch_vram_gib is not None else 0.0
    decl = float(declared_vram_gib) if declared_vram_gib is not None else 0.0
    check_gib = round(disp if disp > 0.0 else max(0.0, decl), 3)
    if check_gib <= 0.0:
        return True, 0.0, 'cpu_or_zero_vram'
    if slot_free_gib is None:
        return True, check_gib, 'slot_free_unknown'
    free = float(slot_free_gib)
    if check_gib > free + 1e-6:
        return False, check_gib, f'insufficient_vram: need={check_gib:g}G > free={free:g}G'
    margin = max(0.0, float(safety_margin_gib))
    if check_gib > free - margin + 1e-6:
        return True, check_gib, f'ok_tight_margin: need={check_gib:g}G <= free={free:g}G (margin={margin:g}G)'
    return True, check_gib, f'ok: need={check_gib:g}G <= free={free:g}G'

TORCH_STARTUP = r'''
# Limits + zero-overhead TF32 fast-path + multi-CUDA leak warning applied lazily when torch is imported.
import builtins, os, sys
_xp_import=builtins.__import__
_xp_busy=False
def _xp_limited_import(name, *args, **kwargs):
 global _xp_busy
 result=_xp_import(name,*args,**kwargs)
 if name=='torch' and not _xp_busy:
  module=sys.modules.get('torch')
  if module is not None and hasattr(module,'set_num_threads') and hasattr(module,'cuda') and not getattr(module,'_xp_limits_applied',False):
   _xp_busy=True
   try:
    module.set_num_threads(int(os.environ.get('TORCH_NUM_THREADS','1')))
    if os.environ.get('XP_STRICT_FP32','').lower() not in ('1','true','yes'):
     try:
      if hasattr(module,'set_float32_matmul_precision'):module.set_float32_matmul_precision('high')
      if hasattr(module.backends,'cuda') and hasattr(module.backends.cuda,'matmul'):module.backends.cuda.matmul.allow_tf32=True
      if hasattr(module.backends,'cudnn'):module.backends.cudnn.allow_tf32=True
     except Exception:pass
    frac=float(os.environ.get('XP_GPU_FRACTION','0'))
    if frac>0 and os.environ.get('CUDA_VISIBLE_DEVICES',''):
     import threading
     original_init=module.cuda._lazy_init
     init_lock=threading.RLock()
     def _xp_cuda_init():
      # No CUDA context at import time: preserve vLLM/worker fork behaviour.
      with init_lock:
       original_init()
       if getattr(module,'_xp_gpu_limit_pid',None)!=os.getpid():
        module._xp_gpu_limit_pid=os.getpid()
        try:module.cuda.set_per_process_memory_fraction(min(1.,frac))
        except Exception:
         module._xp_gpu_limit_pid=None
         raise
        mdir=os.environ.get('XP_MEMORY_DIR')
        if mdir:
         try:
          os.makedirs(mdir,exist_ok=True)
          of=os.path.join(mdir,'_owner.pid')
          pid_s=str(os.getpid())
          if not os.path.exists(of):
           try:
            fd=os.open(of,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o644)
            os.write(fd,pid_s.encode());os.close(fd)
           except FileExistsError:pass
          owner=open(of).read().strip() if os.path.exists(of) else pid_s
          if owner and owner!=pid_s and os.environ.get('XP_ALLOW_MULTI_CUDA','').lower() not in ('1','true','yes') and 'vllm' not in sys.modules and not os.environ.get('LOCAL_RANK') and not os.environ.get('RANK'):
           sys.stderr.write(f'[XP_PERF_WARN] child pid={pid_s} initialized extra CUDA context (owner={owner}); use x_sched.perf_kit.run_cpu_gpu_pipeline to avoid VRAM/context bloat\n')
         except Exception:pass
         threading.Thread(target=_xp_sample,daemon=True).start()
     module.cuda._lazy_init=_xp_cuda_init
    module._xp_limits_applied=True
    if frac>0 and os.environ.get('XP_MEMORY_DIR'):
     import threading,time,json
     def _xp_sample():
      directory=os.environ['XP_MEMORY_DIR'];os.makedirs(directory,exist_ok=True)
      target=os.path.join(directory,str(os.getpid())+'.json')
      capf=os.path.join(directory,'_cap.json')
      cur_frac=min(1.,frac)
      while True:
       try:
        current=module.cuda.memory_reserved()/2**30;peak=module.cuda.max_memory_reserved()/2**30
        with open(target+'.tmp','w') as f:json.dump({'pid':os.getpid(),'ts':time.time(),'current_gib':current,'peak_gib':peak,'cap_frac':cur_frac},f)
        os.replace(target+'.tmp',target)
        if os.path.exists(capf):
         cd=json.load(open(capf))
         nf=float(cd.get('frac',0));tot=float(cd.get('total_gib',0))
         if 0<nf<=1.0 and abs(nf-cur_frac)>0.005 and (nf>cur_frac or (tot>0 and current/tot+0.02<nf)):
          module.cuda.set_per_process_memory_fraction(min(1.,nf));cur_frac=min(1.,nf)
       except Exception:pass
       time.sleep(5)
   finally:_xp_busy=False
 return result
builtins.__import__=_xp_limited_import
'''


WRAP = '{ echo 1000 > /proc/self/oom_score_adj; } 2>/dev/null; bash "$0"; echo $? > "$1"'
WRAP_ARRAY = '{ echo 1000 > /proc/self/oom_score_adj; } 2>/dev/null; exec bash "$0"'


def sign(key: bytes, method: str, path: str, body: bytes, ts: str) -> str:
    msg = f'{method}\n{path}\n{ts}\n{hashlib.sha256(body).hexdigest()}'.encode()
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def sign_reply(key: bytes, req_sig: str, status: int, body: bytes) -> str:
    """Sign a Hub reply together with the request it answers, so a recorded reply cannot be reused for another request."""
    msg = f'reply\n{req_sig}\n{int(status)}\n{hashlib.sha256(body).hexdigest()}'.encode()
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


class UnverifiedHub(OSError):
    """The reply was not signed with this cluster's key, so nothing in it (jobs, agent code) may be trusted."""


def fsha(path: str) -> str:
    """Return hex SHA-256 digest of a single file."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def dir_id(path: str) -> str:
    """Identify a directory, so that the same path on another machine is not taken for it."""
    st, machine = os.stat(path), ''
    try:
        with open('/etc/machine-id', encoding='ascii') as f:
            machine = f.read().strip()               # cloned machines and containers may share it
    except (OSError, ValueError):
        pass
    born = getattr(st, 'st_birthtime', '')           # macOS: the hostname there can change with the network
    return hashlib.sha256(f"{machine}:{born or socket.gethostname()}:{st.st_ino}".encode()).hexdigest()[:24]


def same_dir(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def link_dir(src: str, dst: str) -> bool:
    """Make `dst` a link to the directory `src`, unless something is there already. Return whether both are the same directory.

    The link ends in `/.`, which tells it from links that a user made (see `own_link`). It takes the place of earlier links that lead
    nowhere or to directories below `src`, because it leads there as well. Nothing else is removed, not even an empty directory."""
    if same_dir(src, dst):
        return True
    above = [os.path.dirname(dst)]
    while (up := os.path.dirname(above[-1])) != above[-1]:
        above.append(up)
    if os.path.join(os.path.realpath(dst), '').startswith(os.path.join(os.path.realpath(src), '')) or any(map(own_link, above)):
        return False                                     # a link there would lead in circles, or get into another project
    for pause in (0, 0.05):                              # once more, in case another process was doing the same
        time.sleep(pause)
        with contextlib.suppress(OSError):
            if own_link(dst) and not os.path.exists(dst):
                os.unlink(dst)
        with contextlib.suppress(OSError):
            if (links := links_in(dst)) and all(not os.path.exists(p) or same_dir(p, os.path.join(src, os.path.relpath(p, dst))) for p in links):
                for _, dirs, files, here in os.fwalk(dst, topdown=False):    # does not follow a link that another process puts there now
                    for name in dirs + files:
                        if name == '.DS_Store' or own_link(name, here):
                            os.unlink(name, dir_fd=here)
                        elif name in dirs:
                            os.rmdir(name, dir_fd=here)
                os.rmdir(dst)
        with contextlib.suppress(OSError):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(os.path.join(src, '.'), dst)      # fails if anything is there
        if same_dir(src, dst):
            return True
    return False


def own_link(path: str, dir_fd: int | None = None) -> str:
    """The directory that `path` leads to if `link_dir` made it, or ''."""
    try:
        target = os.readlink(path, dir_fd=dir_fd)
    except OSError:                                      # not a link
        return ''
    return target[:-2] if target.endswith('/.') else ''


def links_in(top: str) -> list[str]:
    """The links that `link_dir` made below the directory `top`, or [] if it holds anything else, apart from what the Finder leaves."""
    out: list[str] = []
    if os.path.islink(top) or not os.path.isdir(top) or not os.access(top, os.R_OK | os.X_OK):
        return out
    for p in (os.path.join(top, name) for name in os.listdir(top) if name != '.DS_Store'):
        if not (below := [p] if own_link(p) else links_in(p)):
            return []
        out += below
    return out


def tree_sha256(path: str) -> str:
    """File: content sha256; directory: sha256 of sorted (relpath, file sha256) manifest."""
    if os.path.isfile(path):
        return fsha(path)
    h = hashlib.sha256()
    for d, dirs, files in sorted(os.walk(path)):
        dirs.sort()
        for n in sorted(files):
            p = os.path.join(d, n)
            h.update(f'{os.path.relpath(p, path)}\0{fsha(p)}\n'.encode())
    return h.hexdigest()


class Client:
    """HMAC-signed JSON HTTP client (bypasses system proxies; hub is on loopback or private network).

    Replies are verified too. On a shared server any local account can listen on the Hub's port while the Hub or its
    SSH tunnel is down, and the agent runs whatever its Hub tells it to."""

    proven = set()                                       # (address, key) of each Hub whose last reply to this process was verified

    def __init__(self, hub: str, who: str, key: bytes):
        self.hub, self.who, self.key = hub.rstrip('/'), who, key
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(self, method, path, obj=None, timeout=30.0, raw=False):
        me, path = (self.hub, self.key), urllib.parse.quote(path, safe="/?&=%~:,+@!$'()*;", errors='surrogateescape')      # names in any language
        if method == 'POST' and me not in self.proven:   # a Hub up to 3.4.1 would act on this request before its reply gives it away
            self.call('GET', '/v1/attempts?since=inf', timeout=timeout)
        body = json.dumps(obj).encode() if obj is not None else b''
        ts = repr(time.time())
        sig = sign(self.key, method, path, body, ts)
        req = urllib.request.Request(self.hub + path, data=body if method == 'POST' else None, method=method, headers={
            'Content-Type': 'application/json', 'X-XK-Id': self.who, 'X-XK-Ts': ts, 'X-XK-Sig': sig})
        with self.opener.open(req, timeout=timeout) as r:
            data, status, got = r.read(), r.status, r.headers.get('X-XK-Reply-Sig') or ''
        if not self.key or not hmac.compare_digest(got.encode('utf-8', 'replace'), sign_reply(self.key, sig, status, data).encode()):
            self.proven.discard(me)
            raise UnverifiedHub(f"the reply from {self.hub} is not signed with this cluster's key: "
                                'an older Hub is still running, or another program is using its port')
        self.proven.add(me)
        return data if raw else json.loads(data)


def _read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _safe_log(obj):
    """Best-effort JSON stdout log; never crash the agent if agent.out hits EDQUOT/ENOSPC."""
    try:
        print(json.dumps(obj, ensure_ascii=False), flush=True)
    except OSError:
        pass


def _write_json(path, obj):
    tmp = path + '.tmp'
    try:
        with open(tmp, 'w') as f:
            json.dump(obj, f)
        os.replace(tmp, path)
    except OSError:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_proc(path: str, default: str = '') -> str:
    """Best-effort text read for /proc or /sys pseudo-files."""
    try:
        with open(path, encoding='utf-8', errors='replace') as fh:
            return fh.read()
    except OSError:
        return default


NET_FS_TYPES = frozenset({'nfs', 'nfs4', 'lustre', 'gpfs', 'ceph', 'beegfs', 'glusterfs', 'panfs', 'wekafs', 'cifs', 'smb3'})
MEM_FILE_FRAC = float(os.environ.get('XK_MEM_FILE_FRAC', '0.3'))
GPU_OOM_RE = re.compile(r'CUDA out of memory|torch\.OutOfMemoryError|OutOfMemoryError: CUDA|CUBLAS_STATUS_ALLOC_FAILED|cudaErrorMemoryAllocation'
                        r'|No available memory for the cache blocks|larger than the available KV cache memory|CUDA error: out of memory', re.I)
# Missing module errors (incomplete code snapshot or missing package) never recover on retry; match final traceback line in log tail.
IMPORT_ERR_RE = re.compile(r'^\s*(ModuleNotFoundError|ImportError): ')
# Workspace-relative FileNotFoundError at log tail marks CODE_MISSING_FILE to avoid misattributing missing files to storage I/O.
FILE_NOT_FOUND_RE = re.compile(r'^\s*(FileNotFoundError|IsADirectoryError|NotADirectoryError): ')
_FNF_PATH_RE = re.compile(r"No such file or directory:\s*['\"]([^'\"]+)['\"]")
_CODE_MISSING_BLOB_RE = re.compile(r'\.(pt|pth|ckpt|safetensors|bin|npy|npz|h5|parquet|mp4|mov|avi|mkv|wav|tar|zst|zip|gz|db|sqlite|sqlite3|pkl)$', re.I)
CPU_RCPT_V = 2      # CPU receipt algorithm version; discard older cpu_* accumulators on adoption (see tick_cores)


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


# ==============================================================================
# Section: telemetry.py (from x_sched/agent_src/telemetry.py)
# ==============================================================================

def effective_available_gib():
    """Return (available, total) GiB: min of MemAvailable and cgroup headroom (limit - (current - inactive_file)); uses vm_stat on macOS."""
    if os.path.exists('/proc/meminfo'):
        mi = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/meminfo')}
        avail, total = mi.get('MemAvailable', 0) * 1024, mi.get('MemTotal', 0) * 1024
        try:
            mx = open('/sys/fs/cgroup/memory.max').read().strip()
            if mx.isdigit():
                cur = int(open('/sys/fs/cgroup/memory.current').read().strip() or 0)
                inactive = next((int(l.split()[1]) for l in open('/sys/fs/cgroup/memory.stat') if l.startswith('inactive_file ')), 0)
                avail, total = min(avail, max(0, int(mx) - (cur - inactive))), min(total, int(mx))
        except (OSError, ValueError):
            pass
        return avail / 2**30, total / 2**30
    total = int(subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True, text=True).stdout.strip())
    vm = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout
    page = int(vm.split('page size of')[1].split()[0]) if 'page size of' in vm else 4096
    pages = {l.split(':')[0].strip(): int(l.split(':')[1].strip().rstrip('.')) for l in vm.splitlines()[1:] if ':' in l}
    free = sum(pages.get(k, 0) for k in ('Pages free', 'Pages inactive', 'Pages speculative', 'Pages purgeable'))
    return free * page / 2**30, total / 2**30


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


def tick_cores(prev_t, cur_t, debt, dt_s, hz, cap):
    """Compute per-group CPU cores for this interval plus updated tick debt.
    Because /proc scans are non-atomic, child reaping between reads can cause temporary negative deltas or spikes;
    negative deltas carry forward as one-interval debt and per-interval cores are capped at host core count."""
    per, new_debt = {}, {}
    for g, c in cur_t.items():
        if g not in prev_t:
            continue
        raw = c - prev_t[g]
        val = raw + debt.get(g, 0)
        new_debt[g] = min(0, raw)
        per[g] = min(float(cap), max(0.0, val / (dt_s * hz)))
    return per, new_debt


def _nvidia_smi_exe(src):
    """Resolve executable path for a `nvidia-smi:<path>` gpu_source; falls back to PATH lookup, and to where WSL has it."""
    if not isinstance(src, str) or not src.startswith('nvidia-smi:'):
        return None
    exe = src.split(':', 1)[1].strip()
    return exe or shutil.which('nvidia-smi') or next((p for p in ('/usr/bin/nvidia-smi', '/usr/lib/wsl/lib/nvidia-smi') if os.path.isfile(p)), None)


_LIBCUDA_VRAM_PROBE = (
    "import ctypes, json, sys\n"
    "ids = sys.argv[1:]\n"
    "cu = ctypes.CDLL('libcuda.so.1')\n"
    "if cu.cuInit(0) != 0: sys.exit(2)\n"
    "cnt = ctypes.c_int()\n"
    "if cu.cuDeviceGetCount(ctypes.byref(cnt)) != 0 or cnt.value <= 0: sys.exit(3)\n"
    "out = {}\n"
    "for pos, gid in enumerate(ids):\n"
    "    if pos >= cnt.value: break\n"
    "    dev = ctypes.c_int()\n"
    "    if cu.cuDeviceGet(ctypes.byref(dev), pos) != 0: continue\n"
    "    nbuf = ctypes.create_string_buffer(128)\n"
    "    name = nbuf.value.decode('utf-8', 'replace').strip() if (hasattr(cu, 'cuDeviceGetName') and cu.cuDeviceGetName(nbuf, 128, dev) == 0) else 'GPU'\n"
    "    ctx = ctypes.c_void_p()\n"
    "    if cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) != 0: continue\n"
    "    try:\n"
    "        free, total = ctypes.c_size_t(), ctypes.c_size_t()\n"
    "        if cu.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)) == 0 and total.value > 0:\n"
    "            tm = total.value / (1024.0 * 1024.0)\n"
    "            fm = free.value / (1024.0 * 1024.0)\n"
    "            out[gid] = {'total_mib': round(tm, 2), 'used_mib': round(max(0.0, tm - fm), 2), 'free_mib': round(fm, 2), 'name': name or 'GPU'}\n"
    "    finally:\n"
    "        cu.cuCtxDestroy_v2(ctx)\n"
    "print(json.dumps(out))\n"
)


def _is_nvml_mismatch_output(stdout, stderr):
    """True only when nvidia-smi specifically failed due to NVML driver/library version mismatch."""
    txt = f"{stderr or ''}\n{stdout or ''}".lower()
    return 'driver/library version mismatch' in txt or ('nvml' in txt and 'version mismatch' in txt)


def _probe_gpus_via_libcuda(gpu_ids, *, timeout_s=12):
    """Query GPU VRAM via libcuda.so.1 in a short-lived subprocess so the agent never retains a CUDA context."""
    ids = [str(g) for g in (gpu_ids or ()) if re.fullmatch(r'[0-9]+', str(g))]
    if not ids:
        return None
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = ','.join(ids)
    try:
        proc = subprocess.run(
            [sys.executable, '-I', '-B', '-c', _LIBCUDA_VRAM_PROBE, *ids],
            capture_output=True, text=True, timeout=timeout_s, env=env,
        )
        if proc.returncode != 0:
            return None
        data = json.loads((proc.stdout or '').strip() or '{}')
        if not isinstance(data, dict) or not data:
            return None
        return data
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _reading(text):
    """A number from nvidia-smi. 0 for what a GPU does not have, such as the utilization with MIG. None if the GPU does not answer."""
    try:
        return float(text)
    except ValueError:
        return 0.0 if text.strip('[]').lower() in ('n/a', 'not supported') else None


class TelemetryMixin:
    """Sampling, GPU/CPU telemetry, progress rates, and resource receipts."""

    def gpu_state(self):
        """Return {index: {used, util, temp, ext}}, or None if unreadable (blocks new GPU jobs). ext is external VRAM (None if unknown)."""
        src = self.cfg.get('gpu_source', '')
        try:
            if src.startswith('statusfile:'):
                st = json.load(open(src.split(':', 1)[1]))
                if not st.get('ok', True) or time.time() - st.get('ts', 0) > 180:
                    return None
                rows = st.get('gpus') or {next(iter(self.gpus), '0'): st}
                return {str(k): dict(used=v['mem_used_mib'] / 1024, util=float(v['util_pct']), temp=float(v.get('temp_c', 0)),
                                     ext=v.get('external_mib', 0) / 1024 if 'external_mib' in v else None) for k, v in rows.items()}
            if not src.startswith('nvidia-smi:'):
                return {}
            exe = _nvidia_smi_exe(src)
            if not exe:
                return {} if not self.gpus else None
            sample = subprocess.run([exe, '--query-gpu=index,memory.used,utilization.gpu,temperature.gpu,uuid', '--format=csv,noheader,nounits'],
                                    capture_output=True, text=True, timeout=25)
            if sample.returncode != 0:
                if _is_nvml_mismatch_output(sample.stdout, sample.stderr):
                    first_line = ((sample.stderr or sample.stdout or '').strip().splitlines() or ['NVML version mismatch'])[0]
                    self.nvml_mismatch = first_line[:200]
                    if self.cfg.get('allow_nvml_mismatch_fallback'):
                        obs_ts, raw = self._libcuda_gpu_rows()
                        if raw:
                            return {
                                gid: dict(
                                    used=round(float(row['used_mib']) / 1024.0, 4),
                                    free=round(float(row['free_mib']) / 1024.0, 4),
                                    total=round(float(row['total_mib']) / 1024.0, 4),
                                    util=0.0, temp=0.0, ext=None, obs_ts=obs_ts,
                                    nvml_fallback='libcuda',
                                )
                                for gid, row in raw.items()
                            }
                else:
                    self.nvml_mismatch = None
                return None
            self.nvml_mismatch = None
            out = sample.stdout
            r, uuids = {}, {}
            for line in out.strip().splitlines():
                f = [x.strip() for x in line.split(',')]
                if len(f) < 5 or not f[0].isdigit() or None in (row := [_reading(x) for x in f[1:4]]):
                    continue                             # a warning, or a GPU that has failed: the others still work
                r[f[0]] = dict(used=row[0] / 1024, util=row[1], temp=row[2], ext=None)
                uuids[f[4]] = f[0]
            if not r and self.gpus:
                return None
            if self.cfg.get('device_pids_foreign'):
                # Inside containers with host PIDs, process ownership cannot be matched directly;
                # treat compute PIDs first seen before our earliest job on that GPU as external (ext_known) as a lower bound.
                for g in r.values():
                    g['pids_foreign'] = True
                apps = subprocess.run([exe, '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'],
                                      capture_output=True, text=True, timeout=10)
                if apps.returncode == 0:
                    now, seen, live = time.time(), self._pid_seen(), set()
                    first = {}
                    with self.lock:
                        for j in self.jobs.values():
                            for gi in _job_gpu_list(j):
                                first[gi] = min(first.get(gi, now), j.get('t0') or now)
                    for g in r.values():
                        g['ext_known'] = 0.0
                        g['card_own_procs'] = 0
                    for line in apps.stdout.splitlines():
                        f = [x.strip() for x in line.split(',')]
                        if len(f) < 3 or not f[1].isdigit():
                            continue
                        i = uuids.get(f[0])
                        if i is None:
                            continue
                        key = f[0] + ':' + f[1]
                        live.add(key)
                        t = seen.setdefault(key, now)
                        if t < first.get(i, now) - 5:
                            r[i]['ext_known'] += float(f[2]) / 1024 if f[2].replace('.', '').isdigit() else 0.0
                        elif i in first:
                            r[i]['card_own_procs'] += 1
                    self._pid_seen_save({k: v for k, v in seen.items() if k in live})
                return r
            apps = subprocess.run([exe, '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'],
                                  capture_output=True, text=True, timeout=60)
            if apps.returncode == 0:
                own = {j['pid'] for j in self.jobs.values()}
                for g in r.values():
                    g['ext'], g['own'], g['own_procs'], g['card_own_procs'] = 0.0, {}, {}, 0
                has_proc = os.path.isdir('/proc/1')
                parsed_apps, n_local = [], 0
                for line in apps.stdout.splitlines():
                    f = [x.strip() for x in line.split(',')]
                    if len(f) < 3:
                        continue
                    gu, pid, mib = f[:3]
                    g = r.get(uuids.get(gu))
                    if g is None or not pid.isdigit():
                        continue
                    try:
                        pg = self._resolve_job_pid(int(pid), own)
                    except OSError:
                        pg = None
                    if pg in own or (has_proc and os.path.exists(f'/proc/{pid}')):
                        n_local += 1
                    parsed_apps.append((gu, uuids.get(gu), pid, mib, pg))
                has_gpu_job = any(bool(_job_gpu_list(j)) for j in self.jobs.values())
                if has_proc and parsed_apps and n_local == 0 and has_gpu_job:
                    now, seen, live = time.time(), self._pid_seen(), set()
                    first = {}
                    with self.lock:
                        for j in self.jobs.values():
                            for gi in _job_gpu_list(j):
                                first[gi] = min(first.get(gi, now), j.get('t0') or now)
                    for g in r.values():
                        g['pids_foreign'] = True
                        g['ext'] = None
                        g.pop('own', None)
                        g.pop('own_procs', None)
                        g['ext_known'] = 0.0
                        g['card_own_procs'] = 0
                    for gu, i, pid, mib, _ in parsed_apps:
                        key = gu + ':' + pid
                        live.add(key)
                        t = seen.setdefault(key, now)
                        if t < first.get(i, now) - 5:
                            r[i]['ext_known'] += float(mib) / 1024 if mib.replace('.', '').isdigit() else 0.0
                        elif i in first:
                            r[i]['card_own_procs'] += 1
                    self._pid_seen_save({k: v for k, v in seen.items() if k in live})
                else:
                    for _, i, _, mib, pg in parsed_apps:
                        g = r[i]
                        if pg in own:
                            g['own_procs'][pg] = g['own_procs'].get(pg, 0) + 1
                            g['card_own_procs'] += 1
                        if g['ext'] is None or not mib.replace('.', '').isdigit():
                            g['ext'], g['own'] = None, {}            # WSL does not say how much each process uses
                        elif pg in own:
                            g['own'][pg] = g['own'].get(pg, 0.0) + float(mib) / 1024
                        else:
                            g['ext'] += float(mib) / 1024
                    for g in r.values():
                        if g['ext'] is None:
                            del g['own']                 # as if nvidia-smi had not listed any processes
            return r
        except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
            return None

    def _pid_seen(self):
        if getattr(self, '_seen', None) is None:       # persisted so restarts still know which PIDs predated our jobs
            self._seen = _read_json(self.path('memory', 'gpu_pids_seen.json'), {}) or {}
        return self._seen

    def _pid_seen_save(self, seen):
        changed = set(seen) != set(self._seen or {})
        self._seen = seen
        if changed:
            self._persist_json(self.path('memory', 'gpu_pids_seen.json'), seen, label='pid_seen')

    def _share_util_mean(self, idx, cur_util, now=None):
        """Evaluate shared-mode GPU utilization over a sliding window (default 60s) to ignore brief spikes and transient dips."""
        now = time.time() if now is None else float(now)
        win = float(self.cfg.get('share_util_window_s', 60.0))
        hist = getattr(self, '_util_hist', None)
        if hist is None:
            hist = self._util_hist = {}
        buf = hist.setdefault(str(idx), [])
        u = float(cur_util or 0.0)
        if buf and buf[-1][0] == now:
            buf[-1] = (now, u)
        else:
            buf.append((now, u))
        if win > 0:
            cut = now - win
            buf[:] = [(t, v) for t, v in buf if t >= cut]
        return sum(v for _, v in buf) / len(buf) if buf else u

    def _share_ext_peak(self, idx, cur_ext=None, now=None):
        """Track sliding-window peak external VRAM (default 10m) on shared GPUs to avoid OOM;
        clear immediately once external VRAM stays below clear_gib for clear_s seconds."""
        now = time.time() if now is None else float(now)
        win = float(self.cfg.get('share_mem_window_s', 600.0))
        clear_gib = float(self.cfg.get('share_mem_clear_gib', 0.5))
        clear_s = float(self.cfg.get('share_mem_clear_s', 30.0))
        hist = getattr(self, '_ext_hist', None)
        if hist is None:
            hist = self._ext_hist = {}
        zs = getattr(self, '_ext_zero_since', None)
        if zs is None:
            zs = self._ext_zero_since = {}
        k = str(idx)
        buf = hist.setdefault(k, [])
        if cur_ext is not None:
            e = max(0.0, float(cur_ext))
            if e < clear_gib:
                if zs.get(k) is None:
                    zs[k] = now
                if now - zs[k] >= clear_s:
                    buf.clear()
            else:
                zs[k] = None
            if buf and buf[-1][0] == now:
                buf[-1] = (now, max(buf[-1][1], e))
            else:
                buf.append((now, e))
        if win > 0:
            cut = now - win
            buf[:] = [(t, v) for t, v in buf if t >= cut]
        return max((v for _, v in buf), default=(max(0.0, float(cur_ext)) if cur_ext is not None else 0.0))

    def _pol(self, key, default=None):
        """Resolve policy setting: prefer hub policy_overrides from heartbeat response, falling back to local agent.json."""
        ov = getattr(self, 'policy_ov', None) or {}
        return ov[key] if ov.get(key) is not None else self.cfg.get(key, default)

    def cards(self, now=None):
        """Build heartbeat card states: cap limits by external usage, and apply gpus_file rules for reserve/shared GPUs."""
        now = time.time() if now is None else float(now)
        mode, gs, out = self.cfg.get('slot_mode', 'owned'), self.gs, {}
        listed = None
        if self.cfg.get('gpus_file'):
            listed = {str(k): float(v) for k, v in (_read_json(self.cfg['gpus_file'], {}) or {}).items()}
        margin = float(self._pol('gpu_margin_gib', 2.0))
        share_pct = float(self._pol('share_util_pct', 50))
        cap_ov = self._pol('gpu_cap_gib', None)
        pmode = (getattr(self, 'policy_ov', None) or {}).get('mode')
        for idx, g in self.gpus.items():
            glim = min(float(g['limit_gib']), float(cap_ov)) if cap_ov is not None else float(g['limit_gib'])
            row = dict(tier=g['tier'], total_gib=g['total_gib'], limit_gib=round(glim, 2), state='up',
                       cap_gib=round(max(0.0, min(glim, g['total_gib'] - margin)), 2))       # what it offers when nobody else uses it
            if pmode:
                row['policy_mode'] = pmode
            if 'acquire_cost' in g:
                row['acquire_cost'] = g['acquire_cost']
            mine = [j for j in self.jobs.values() if idx in _job_gpu_list(j)]
            s = (gs or {}).get(idx)
            if gs is None or (gs and s is None):
                row.update(state='down', why='nvidia-smi does not list this GPU' if gs else 'nvidia-smi does not work there'
                           + (f': {self.nvml_mismatch}. A restart of the machine usually helps' if getattr(self, 'nvml_mismatch', None) else ''))
            eff_ext = 0.0
            if s:
                own = sum(max(j.get('vram_gib') or 0, j.get('gpu_gib') or 0) for j in mine)
                ext = s['ext'] if s.get('ext') is not None else max(s.get('ext_known') or 0.0, s['used'] - own)
                eff_ext = ext
                ext_peak = None
                if mode == 'shared':
                    ext_obs = s['ext'] if s.get('ext') is not None else (s.get('ext_known') if mine else s.get('used'))
                    ext_peak = self._share_ext_peak(idx, ext_obs, now)
                    eff_ext = max(ext, ext_peak)
                row.update(used_gib=round(s['used'], 2), util=s['util'], external_gib=round(ext, 2),
                           limit_gib=round(max(0.0, min(glim, g['total_gib'] - eff_ext - margin)), 2))
                if s.get('ext') is not None and gs is not getattr(self, '_yielded_sample', None):
                    row['observed_external_gib'] = s['ext']
                if ext_peak is not None:
                    row['external_peak_gib'] = round(ext_peak, 2)
            if listed is not None and row['state'] == 'up':
                if idx in listed:
                    row['limit_gib'] = min(row['limit_gib'], listed[idx])
                elif mode == 'reserve':
                    row['state'] = 'acquirable' if self.cu_gate(idx) else 'down'
                else:
                    row.update(state='reclaim' if mine else 'absent', why='gpus_file does not list it')
            u_avg = None
            if mode == 'shared':
                if mine:
                    _uh = getattr(self, '_util_hist', None)
                    if _uh is not None:
                        _uh.pop(str(idx), None)
                elif s:
                    u_avg = self._share_util_mean(idx, s['util'], now)
                    row['util_avg'] = round(u_avg, 1)
            if mode == 'shared' and s and row['state'] == 'up' and not mine:
                # External usage only gates placement on idle cards; active cards rely on gpus_file for reclamation.
                idle = float(self._pol('idle_mem_gib', 2.0))
                if eff_ext > idle:           # sliding-window peak VRAM
                    row.update(state='absent', why=f"others use {eff_ext:.1f} of its {g['total_gib']:g} GiB, and a shared node gives jobs a GPU only below {idle:g} GiB")
                elif u_avg is not None and u_avg > share_pct:
                    row.update(state='absent', why=f'others keep it {u_avg:.0f}% busy, and a shared node gives jobs a GPU only below {share_pct:.0f}%')
            out[idx] = row
        return out

    def checkpoint_ts(self, j, now):
        """Read checkpoint timestamp from <root>/checkpoints/<name>.json or the latest stable mtime of declared checkpoint_files."""
        rec = _read_json(self.path('checkpoints', j['name'] + '.json'), {}) or {}
        try:
            ts = float(rec['checkpoint_ts'])
            if j['t0'] <= ts <= now + 5:
                return ts
        except (KeyError, TypeError, ValueError):
            pass
        best = None
        for p in j.get('checkpoint_files') or []:
            if os.path.isabs(p) or '..' in p.split('/'):
                continue
            try:
                st = os.stat(os.path.join(j.get('cwd') or self.work, p))
                if st.st_size > 0 and j['t0'] <= st.st_mtime <= now - 5:
                    best = max(best or 0, st.st_mtime)
            except OSError:
                continue
        return best

    def preempt_cost(self, j, now):
        if j.get('array'):
            return now - j.get('item_t0', now)
        base = j.get('ckpt_ts') if j.get('resumable') and j.get('ckpt_ts') else j['t0']
        return now - base

    def sample(self, now):
        cfg = self.cfg
        # Use short warmup and final windows so short GPU jobs still produce valid utilization and CPU receipts.
        warm, minw, mins = cfg.get('receipt_warmup_s', 30), cfg.get('receipt_min_window_s', 120), cfg.get('receipt_min_samples', 3)
        self.gs = self.gpu_state()
        if self.gs and self.cfg.get('slot_mode') == 'shared':
            _mine_gpus = {gi for j in self.jobs.values() for gi in _job_gpu_list(j)}
            _uh = getattr(self, '_util_hist', None)
            for _idx, _st in self.gs.items():
                if not isinstance(_st, dict):
                    continue
                _k = str(_idx)
                if _k in _mine_gpus:
                    if _uh is not None:
                        _uh.pop(_k, None)
                    _ext_obs = _st['ext'] if _st.get('ext') is not None else _st.get('ext_known')
                else:
                    if 'util' in _st:
                        self._share_util_mean(_k, _st['util'], now)
                    _ext_obs = _st['ext'] if _st.get('ext') is not None else _st.get('used')
                if _ext_obs is not None:
                    self._share_ext_peak(_k, _ext_obs, now)
        if self.gs and self.jobs:
            self._refresh_vram_caps()
        if not self.gs and self.cfg.get('telemetry_statusfile'):
            # Remote exec_wrapper hosts can report GPU readings via a read-only telemetry_statusfile without affecting slot availability.
            st = _read_json(self.cfg['telemetry_statusfile'], {}) or {}
            if st.get('ok', True) and time.time() - float(st.get('ts') or 0) <= 300:
                rows = st.get('gpus') or {}
                self.gs = {str(k): dict(used=float(v.get('mem_used_mib', 0)) / 1024, util=float(v.get('util_pct', 0)),
                                        temp=float(v.get('temp_c', 0)), ext=0.0) for k, v in rows.items() if isinstance(v, dict)}
        pre = getattr(self, '_mem_pre', None)       # pre-scanned outside self.lock by monitor() to avoid blocking heartbeats
        self._mem_pre = None
        self.mem = pre if pre is not None else group_mem_gib([j['pid'] for j in self.jobs.values() if j.get('pid')])
        prev_t, prev_ts = getattr(self, '_own_ticks', None), getattr(self, '_own_ts', None)
        cur_t = dict(GROUP_TICKS)
        cur_d = dict(GROUP_D_STATE)
        dt_d = max(0.0, now - prev_ts) if (prev_ts and now > prev_ts) else 0.0
        for j in self.jobs.values():
            ds = cur_d.get(j.get('pid'))
            if ds:
                j['d_state_s'] = round(float(j.get('d_state_s') or 0.0) + dt_d, 1)
                j['d_state_streak_s'] = round(float(j.get('d_state_streak_s') or 0.0) + dt_d, 1)
                if ds.get('wchan'):
                    j['d_state_wchan'] = ds['wchan']
                j['d_state_pids'] = list(ds.get('pids') or ())
            else:
                j['d_state_streak_s'] = 0.0
                j['d_state_pids'] = []
        if prev_t is not None and prev_ts and now > prev_ts:
            hz = os.sysconf('SC_CLK_TCK') if hasattr(os, 'sysconf') else 100
            cap = (getattr(self, 'cpu_view', (None, None)) or (None, None))[1] or os.cpu_count() or 64
            per, self._tick_debt = tick_cores(prev_t, cur_t, getattr(self, '_tick_debt', {}), now - prev_ts, hz, cap)
            self.own_cpu_cores = round(sum(per.values()), 2)
            for j in self.jobs.values():
                if j.get('pid') in per:
                    j['cpu_cores'] = round(per[j['pid']], 2)
        self._own_ticks, self._own_ts = cur_t, now
        self.own_mem_gib = round(sum(self.mem.values()), 2)
        on_card = {}
        for j in self.jobs.values():
            for gi in _job_gpu_list(j):
                on_card.setdefault(gi, []).append(j)
        for j in self.jobs.values():
            r = j.setdefault('rcpt', {})
            r.setdefault('cpu_v', CPU_RCPT_V)
            pss = self.mem.get(j.get('pid'), 0.0)
            j['pss_gib'] = round(pss, 3)
            r['pss_peak'] = round(max(r.get('pss_peak', 0), pss), 3)
            j['ckpt_ts'] = self.checkpoint_ts(j, now) if j.get('resumable') or j.get('checkpoint_files') else None
            try:
                j['progress_age_s'] = round(now - os.stat(self.path('progress', j['name'] + '.json')).st_mtime)
            except OSError:
                j['progress_age_s'] = None
            try:
                j['log_age_s'] = round(now - os.stat(self.path('logs', j['name'] + '.log')).st_mtime)
            except OSError:
                j['log_age_s'] = None
            self.sample_rate(j, now)
            if j.get('gpu') is not None and not r.get('first_gpu_busy_ts'):
                self._sample_startup_activity(j, now)
            # Sample CPU cores before the GPU check so CPU-only jobs also report cpu_cores_avg.
            if now - j['t0'] >= warm and j.get('cpu_cores') is not None:
                r['cpu_n'] = r.get('cpu_n', 0) + 1
                r['cpu_sum'] = r.get('cpu_sum', 0.0) + j['cpu_cores']
                r.setdefault('cpu_first', now)
                r['cpu_last'] = now
            j_gids = _job_gpu_list(j)
            g = (self.gs or {}).get(j_gids[0]) if j_gids else None
            j['busy'] = None
            if not g:
                continue
            peak = (_read_json(self.path('peaks', j['name'] + '.peak.json'), {}) or {}).get('gib')
            pids_foreign = bool(self.cfg.get('device_pids_foreign') or g.get('pids_foreign'))
            if pids_foreign:
                r['pids_foreign'] = True
            own = (g.get('own') or {}).get(j['pid'])
            known_ext = g['ext'] if g.get('ext') is not None else (g.get('ext_known') or 0.0)   # container mode: subtract only confirmed external VRAM
            ext_unknown_shared = (not pids_foreign) and g.get('ext') is None and self.cfg.get('slot_mode') == 'shared'
            alone = all(len(on_card.get(gi, [])) == 1 for gi in j_gids) and known_ext < 0.5 and not ext_unknown_shared
            t_cur, t_peak = (None, None)
            if own is None:
                # Prefer per-process PyTorch memory snapshots from XP_MEMORY_DIR so shared-card external tenants never pollute VRAM.
                t_cur, t_peak = self.torch_mem(j['name'], now)
                if t_peak is not None:
                    peak = max(peak or 0.0, t_peak)
                if pids_foreign and t_cur is not None and alone and (g['used'] - known_ext - t_cur) >= 2.0:
                    alone = False
            if own is not None:
                cur = own
            elif t_cur is not None:
                cur = t_cur
            elif (not pids_foreign) and ('own' in g):
                cur = None
            elif alone and not ext_unknown_shared:
                cur = max(0.0, g['used'] - known_ext)
            else:
                cur = None
            if cur is None and (known_ext >= 0.5 or ext_unknown_shared) and not r.get('vram_peak'):
                r['vram_unattributed'] = True
            elif cur is not None:
                r.pop('vram_unattributed', None)
            vals = [v for v in (peak, cur) if isinstance(v, (int, float))]
            if vals:
                j['vram_gib'] = round(max(vals), 3)
                r['vram_peak'] = round(max(r.get('vram_peak', 0), *vals), 3)
                if r.get('cuda_active_ts') is None and r['vram_peak'] >= 1.5:
                    r['cuda_active_ts'] = now
            # Always record card-level utilization (upper bound even when co-located) while preserving exclusive gpu_busy_ratio semantics.
            card_jobs = max((len(on_card.get(gi, [])) for gi in j_gids), default=0)
            if now - j['t0'] >= warm and isinstance(g.get('util'), (int, float)):
                cu = min(max(g['util'], 0.0), 100.0) / 100
                if r.get('cuda_active_ts') is None and cu >= 0.05:
                    r['cuda_active_ts'] = now
                r['card_n'] = r.get('card_n', 0) + 1
                r['card_util_sum'] = r.get('card_util_sum', 0.0) + cu
                r.setdefault('card_first', now)
                r['card_last'] = now
                r['card_jobs'] = card_jobs
                ct = r.setdefault('card_tail', [])
                ct.append(round(cu, 3))
                if len(ct) > 60:
                    del ct[:-60]
                if alone:
                    j['busy'] = cu
                    if cu >= 0.05:
                        r.setdefault('first_gpu_busy_ts', now)
                    if cu == 0 and r.get('first_gpu_busy_ts') and now - r.get('last', 0) <= max(30, 3 * (r.get('sample_gap_s') or 0)):
                        r.setdefault('gpu_zero_since', now)
                    else:
                        r.pop('gpu_zero_since', None)
                    if r.get('last'):
                        r['sample_gap_s'] = now - r['last']
                    r['n'] = r.get('n', 0) + 1
                    r['busy_sum'] = r.get('busy_sum', 0.0) + cu
                    r.setdefault('first', now)
                    r['last'] = now
                    bt = r.setdefault('busy_tail', [])
                    bt.append(round(cu, 3))
                    if len(bt) > 60:
                        del bt[:-60]
                    if r.get('cuda_active_ts') is not None:
                        r['ss_n'] = r.get('ss_n', 0) + 1
                        r['ss_busy_sum'] = r.get('ss_busy_sum', 0.0) + cu
                        r.setdefault('ss_first', now)
                        r['ss_last'] = now
                else:
                    r.pop('gpu_zero_since', None)
                    if cu >= 0.05 and (r.get('cuda_active_ts') is not None or (j.get('cuda_procs') or 0) > 0):
                        r.setdefault('first_gpu_busy_ts', now)
            own_p = (g.get('own_procs') or {}).get(j['pid'])
            if own_p is None:
                own_p = self._torch_cuda_procs(j['name'], now)
            j['cuda_procs'] = own_p
            j['card_own_procs'] = g.get('card_own_procs')
            if isinstance(own_p, int) and own_p > 0:
                r['cuda_procs_peak'] = max(r.get('cuda_procs_peak', 0), own_p)
            r['min'] = (mins, minw)

    def _sample_startup_activity(self, j, now):
        # Read only a short tail of this user's job log and send a boolean, never the text.
        log_age = j.get('log_age_s')
        if log_age is None or log_age > 90:
            j.pop('startup_activity', None)
            return
        log_ts = now - log_age
        if abs(log_ts - j.get('startup_log_ts', -1)) < 2:
            return
        j['startup_log_ts'] = log_ts
        try:
            with open(self.path('logs', j['name'] + '.log'), 'rb') as fh:
                fh.seek(max(0, os.fstat(fh.fileno()).st_size - 2048))
                lines = fh.read(2048).splitlines()[-3:]
        except OSError:
            return
        j['startup_activity'] = any(
            re.search(rb'loading (?:model|weight|checkpoint|safetensor)|(?:extract|unpack|decompress|decod)(?:ing|ed).*?(?:[0-9]|shard)', line, re.I)
            for line in lines
        )


    def sample_rate(self, j, now):
        """Compute recent 10-minute progress rate (units/s) from the job's progress file (done/ts)."""
        pr = _read_json(self.path('progress', j['name'] + '.json'))
        if isinstance(pr, dict):        # forward optional successive-halving report {"frac","metric","split"} in receipts
            hv = pr.get('halving') or (pr.get('metrics') or {}).get('halving')
            j['halving'] = hv if isinstance(hv, dict) else None
            stage = pr.get('stage')
            j['startup_progress'] = isinstance(stage, str) and bool(re.search(
                r'(^|[_ -])(?:load(?:ing)?|(?:decompress|unpack|decod|preprocess)(?:ing|e)?)(?=$|[_ -])',
                stage, re.I,
            ))
        if not isinstance(pr, dict) or not isinstance(pr.get('done'), (int, float)) or not pr.get('ts'):
            return
        h = j.setdefault('prog_hist', [])
        if not h or pr['ts'] > h[-1][0] + 1e-6:
            if h and pr['done'] < h[-1][1]:          # progress reset (restart or new phase)
                h.clear()
            h.append((float(pr['ts']), float(pr['done'])))
        while len(h) > 2 and h[-1][0] - h[1][0] >= 600:
            h.pop(0)
        if len(h) >= 2 and h[-1][0] - h[0][0] >= 60 and h[-1][0] > now - 900:
            j['rate'] = round((h[-1][1] - h[0][1]) / (h[-1][0] - h[0][0]), 6)
        elif h and h[-1][0] <= now - 900:
            j['rate'] = 0.0                        # no progress for 15 minutes
        j['prog_total'] = pr.get('total')

    def receipt(self, j, final=False):
        """Host-side resource receipt: exclusive-GPU utilization average (gpu_busy_ratio) plus peak VRAM, host PSS, and CPU cores."""
        r = j.get('rcpt') or {}
        n = r.get('n', 0)
        mins, minw = r.get('min', (3, 120))
        window = r.get('last', 0) - r.get('first', 0) if n else 0
        out = dict(host_pss_peak_gib=r.get('pss_peak'), vram_peak_gib=r.get('vram_peak'),
                   cpu_cores_avg=round(r['cpu_sum'] / r['cpu_n'], 2) if r.get('cpu_n') else None, cpu_granted=j.get('cpu_granted'),
                   cpu_window_s=round(r['cpu_last'] - r['cpu_first']) if r.get('cpu_first') else None)
        if j.get('rate') is not None:
            out.update(rate_per_s=j['rate'], prog_total=j.get('prog_total'))
        if j.get('halving'):
            out['halving'] = j['halving']
        card_last = float(r.get('card_last') or 0)
        solo_last = float(r.get('last') or 0)
        gap_lim = max(120.0, 3.0 * float(r.get('sample_gap_s') or 10.0))
        solo_stale = bool(n and card_last and (card_last - solo_last) > gap_lim)
        cuda_ts = r.get('cuda_active_ts')
        solo_pre_cuda_only = bool(n and cuda_ts is not None and solo_last and solo_last < float(cuda_ts) and card_last > float(cuda_ts))
        cn = r.get('card_n', 0)
        card_avg = (r['card_util_sum'] / cn) if cn else None
        solo_avg = (r['busy_sum'] / n) if n else None
        solo_unrep = bool(
            solo_pre_cuda_only
            or (n and cn >= max(4 * n, n + 10)
                and card_avg is not None and card_avg >= 0.20
                and solo_avg is not None and solo_avg < 0.15)
        )
        if n >= mins and window >= (min(30, minw) if final else minw) and not solo_unrep:
            out.update(gpu_busy_ratio=round(r['busy_sum'] / n, 3), samples=n, window_s=round(window), source='node-host', final=final)
        if r.get('cuda_active_ts') is not None:
            out['cuda_active_ts'] = round(float(r['cuda_active_ts']), 1)
        sn = r.get('ss_n', 0)
        swin = r.get('ss_last', 0) - r.get('ss_first', 0) if sn else 0
        if sn >= mins and swin >= (min(30, minw) if final else minw):
            out.update(steady_gpu_busy_ratio=round(r['ss_busy_sum'] / sn, 3), steady_window_s=round(swin))
        bt = r.get('busy_tail') or ()
        if len(bt) >= mins and not solo_stale:
            half = sorted(bt[len(bt) // 2:])
            out['recent_gpu_busy_p50'] = round(float(half[len(half) // 2]), 3)
        ct = r.get('card_tail') or ()
        if len(ct) >= mins:
            chalf = sorted(ct[len(ct) // 2:])
            out['recent_card_util_p50'] = round(float(chalf[len(chalf) // 2]), 3)
        cwin = r.get('card_last', 0) - r.get('card_first', 0) if cn else 0
        if cn >= mins and cwin >= (min(30, minw) if final else minw):
            out.update(card_util_avg=round(r['card_util_sum'] / cn, 3), card_util_window_s=round(cwin), card_jobs=r.get('card_jobs'))
        if cn >= mins and ('gpu_busy_ratio' not in out or solo_stale):
            out['gpu_busy_status'] = 'unknown_foreign_pid' if r.get('pids_foreign') else 'unknown_colocated'
        if r.get('vram_unattributed'):
            out['vram_unattributed'] = True
        if j.get('cuda_procs') is not None:
            out['cuda_procs'] = j['cuda_procs']
        if j.get('log_age_s') is not None:
            out['log_age_s'] = j['log_age_s']
        if r.get('first_gpu_busy_ts') is not None:
            out['first_gpu_busy_ts'] = round(r['first_gpu_busy_ts'], 1)
            if r.get('last') and time.time() - r['last'] <= max(30, 3 * (r.get('sample_gap_s') or 0)):
                out['gpu_zero_tail_s'] = round(r['last'] - r.get('gpu_zero_since', r['last']))
        elif ((j.get('startup_activity') and j.get('log_age_s') is not None and j['log_age_s'] <= 90)
              or (j.get('startup_progress') and j.get('progress_age_s') is not None and j['progress_age_s'] <= 90)):
            out['startup_activity'] = True
        if j.get('d_state_s'):
            out['d_state_s'] = round(float(j['d_state_s']), 1)
            out['d_state_streak_s'] = round(float(j.get('d_state_streak_s') or 0.0), 1)
            if j.get('d_state_wchan'):
                out['d_state_wchan'] = j['d_state_wchan']
        if r.get('cuda_procs_peak'):
            out['cuda_procs_peak'] = r['cuda_procs_peak']
        if j.get('card_own_procs') is not None:
            out['card_own_procs'] = j['card_own_procs']
        return out

    def _torch_cuda_procs(self, name, now, fresh_s=60):
        """Count active PyTorch CUDA processes reported in memory/<job>/<pid>.json within fresh_s; None if unavailable."""
        d = self.path('memory', name)
        try:
            files = [f for f in os.listdir(d) if f.endswith('.json')]
        except OSError:
            return None
        n = 0
        for f in files:
            v = _read_json(os.path.join(d, f), {}) or {}
            if isinstance(v.get('current_gib'), (int, float)) and now - float(v.get('ts') or 0) <= fresh_s:
                n += 1
        return n if n else None

    def torch_mem(self, name, now, ctx_gib=0.5, fresh_s=60):
        """Return (current, peak) GiB summed from recent PyTorch reserved-memory snapshots (plus CUDA context overhead); (None, None) if absent."""
        d = self.path('memory', name)
        cur = pk = 0.0
        n = 0
        try:
            files = [f for f in os.listdir(d) if f.endswith('.json')]
        except OSError:
            return None, None
        for f in files:
            v = _read_json(os.path.join(d, f), {}) or {}
            if not isinstance(v.get('current_gib'), (int, float)) or now - float(v.get('ts') or 0) > fresh_s:
                continue
            cur += v['current_gib'] + ctx_gib
            pk += float(v.get('peak_gib') or v['current_gib']) + ctx_gib
            n += 1
        return (round(cur, 3), round(pk, 3)) if n else (None, None)

    # ------------------------------------------------------------ Telemetry
    def _cpu_sample(self):
        """Return (busy_s, total_s, cores); uses cgroup CPU quota when configured."""
        quota = None
        try:
            q, per = open('/sys/fs/cgroup/cpu.max').read().split()[:2]
            quota = None if q == 'max' else int(q) / int(per)
        except (OSError, ValueError):
            pass
        if quota:
            us = next(int(l.split()[1]) for l in open('/sys/fs/cgroup/cpu.stat') if l.startswith('usage_usec'))
            return us / 1e6, time.time() * quota, quota
        if not os.path.exists('/proc/stat'):      # macOS: no /proc; report 0 busy time rather than failing telemetry
            return 0.0, time.time() * (os.cpu_count() or 1), float(os.cpu_count() or 1)
        v = list(map(int, open('/proc/stat').readline().split()[1:]))
        hz = os.sysconf('SC_CLK_TCK')
        return (sum(v) - v[3] - v[4]) / hz, sum(v) / hz, float(os.cpu_count() or 1)

    @staticmethod
    def _parse_proc_stat_line(line):
        """Parse Linux /proc/stat first line into (non_nice_ticks, reclaimable_ticks, total_ticks).
        Fields: cpu user nice system idle iowait irq softirq steal [guest guest_nice].
        Sum v[:8] because guest/guest_nice are already accounted in user/nice."""
        parts = (line or '').split()
        if len(parts) < 5 or parts[0] != 'cpu':
            return None
        try:
            v = [int(x) for x in parts[1:9]]
        except ValueError:
            return None
        total = sum(v)
        if total <= 0:
            return None
        nice = v[1]
        idle = v[3]
        iowait = v[4] if len(v) > 4 else 0
        non_nice = max(0, total - nice - idle - iowait)
        reclaimable = max(0, nice + idle)
        return non_nice, reclaimable, total

    def _proc_stat_sample(self):
        """Read host-wide /proc/stat CPU priority breakdown, or None when unavailable."""
        try:
            if not os.path.exists('/proc/stat'):
                return None
            with open('/proc/stat') as f:
                return self._parse_proc_stat_line(f.readline())
        except OSError:
            return None

    def _libcuda_gpu_rows(self, *, ttl_s=10.0):
        """Cached short-lived libcuda.so.1 VRAM probe for NVML version mismatch fallback."""
        now = time.time()
        cache = getattr(self, '_libcuda_cache', None)
        if cache and now - cache[0] <= ttl_s and cache[1]:
            return cache[0], cache[1]
        ids = sorted((str(k) for k in (getattr(self, 'gpus', None) or {}).keys() if str(k).isdigit()), key=int)
        if not ids:
            return None, None
        raw = _probe_gpus_via_libcuda(ids)
        if not raw:
            return None, None
        self._libcuda_cache = (now, raw)
        return now, raw

    def _gpu_basic(self):
        src = self.cfg.get('gpu_source', '')
        if not src and self.cfg.get('telemetry_statusfile'):
            st = _read_json(self.cfg['telemetry_statusfile'], {}) or {}
            rows = st.get('gpus') or {}
            age = time.time() - float(st.get('ts') or 0)
            if rows and age <= 300:
                return [dict(i=str(k), used=float(v.get('mem_used_mib', 0)),
                             total=float(v.get('mem_total_mib') or self.gpus.get(str(k), {}).get('total_gib', 24) * 1024),
                             util=float(v.get('util_pct', 0)), temp=float(v.get('temp_c', 0)), name=v.get('name', 'GPU'),
                             stale=age > 180 or not st.get('ok', True))
                        for k, v in rows.items() if isinstance(v, dict)], {}
            return [], {}
        if src.startswith('statusfile:'):
            st = json.load(open(src.split(':', 1)[1]))
            rows = st.get('gpus') or {next(iter(self.gpus), '0'): st}
            age = time.time() - st.get('ts', 0)
            return [dict(i=str(k), used=float(v['mem_used_mib']), total=float(v.get('mem_total_mib') or self.gpus.get(str(k), {}).get('total_gib', 24) * 1024),
                         util=float(v['util_pct']), temp=float(v.get('temp_c', 0)), name=v.get('name', 'GPU'), stale=age > 180 or not st.get('ok', True))
                    for k, v in rows.items()], {}
        if not src.startswith('nvidia-smi:'):
            return [], {}
        exe = _nvidia_smi_exe(src)
        if not exe:
            return [], {}
        proc = subprocess.run([exe, '--query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu,name,uuid',
                               '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)   # short timeout so driver stalls drop fewer samples
        if proc.returncode != 0:
            if self.cfg.get('allow_nvml_mismatch_fallback') and _is_nvml_mismatch_output(proc.stdout, proc.stderr):
                _, raw = self._libcuda_gpu_rows()
                if raw:
                    return [dict(i=gid, used=float(row['used_mib']), total=float(row['total_mib']),
                                 util=None, temp=None, name=str(row.get('name') or 'GPU'))
                            for gid, row in raw.items()], {}
            return [], {}
        out = proc.stdout
        rows, uu = [], {}
        for line in out.strip().splitlines():
            f = [x.strip() for x in line.split(',')]
            if len(f) < 7 or not f[1].replace('.', '').isdigit():
                continue
            rows.append(dict(i=f[0], used=float(f[1]), total=float(f[2]), util=float(f[3]) if f[3].replace('.', '').isdigit() else None,
                             temp=float(f[4]) if f[4].replace('.', '').isdigit() else None, name=f[5]))
            uu[f[6]] = f[0]
        return rows, uu

    def _gproc(self, uu):
        """Per-GPU own vs external VRAM. In container mode (device_pids_foreign) host PIDs cannot be matched, so hub falls back to job accounting."""
        exe = _nvidia_smi_exe(self.cfg.get('gpu_source', ''))
        if not exe or self.cfg.get('device_pids_foreign'):
            return {}
        out = subprocess.run([exe, '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=30).stdout
        me, mine_pg = os.getuid(), {j.get('pid') for j in self.jobs.values() if j.get('pid')}
        res = {i: dict(own_mib=0.0, other_mib=0.0, own_n=0, other_n=0, exact=True, other_procs=[], jobs_mib={}) for i in uu.values()}
        import pwd
        for line in out.strip().splitlines():
            try:
                gu, pid, mib = [x.strip() for x in line.split(',')][:3]
                pid, mib = int(pid), float(mib)
            except ValueError:
                continue
            g = res.get(uu.get(gu))
            if g is None:
                continue
            try:
                uid = os.stat(f'/proc/{pid}').st_uid
            except OSError:
                uid = None
            try:
                pg = self._resolve_job_pid(pid, mine_pg)
            except OSError:
                pg = None
            if uid == me or pg in mine_pg:
                g['own_mib'] += mib
                g['own_n'] += 1
                if pg in mine_pg:
                    name = next((j['name'] for j in self.jobs.values() if j.get('pid') == pg), None)
                    if name:
                        g['jobs_mib'][name] = g['jobs_mib'].get(name, 0.0) + mib
            else:
                g['other_mib'] += mib
                g['other_n'] += 1
                if len(g['other_procs']) < 8:
                    try:
                        user = pwd.getpwuid(uid).pw_name if uid is not None else '?'
                    except KeyError:
                        user = f'uid{uid}'
                    try:
                        comm = open(f'/proc/{pid}/comm').read().strip()
                    except OSError:
                        comm = '?'
                    g['other_procs'].append(dict(user=user, pid=pid, mib=mib, comm=comm))
        return res

    def telemetry_loop(self):
        period, gp_every = float(self.cfg.get('tele_s', 1)), float(self.cfg.get('gproc_s', 10))
        gp_min_gap = float(self.cfg.get('gproc_min_gap_s', 1.5))
        prev, prev_ps, fails = None, None, 0
        gpx = dict(uu={}, gp={}, ts=0.0)
        gp_ev = threading.Event()
        last_used, last_jids, last_gp_trig = {}, None, 0.0

        def gproc_loop():       # per-process GPU attribution can take several seconds; run off the 1s sample loop
            while True:
                gp_ev.clear()
                t1 = time.time()
                try:
                    if gpx['uu']:
                        gpx['gp'], gpx['ts'] = self._gproc(dict(gpx['uu'])), t1
                except Exception:  # noqa: BLE001
                    pass
                elapsed = time.time() - t1
                if gp_ev.is_set():
                    time.sleep(max(0.0, gp_min_gap - elapsed))
                else:
                    gp_ev.wait(max(1.0, gp_every - elapsed))
        threading.Thread(target=gproc_loop, daemon=True).start()
        # Decouple sampling from HTTP posting so transient link stalls do not drop samples; include a 30s recent ring buffer for backfill.
        recent, box, ev = [], dict(body=None), threading.Event()

        def sender():
            sfails = 0
            while True:
                ev.wait(5)
                ev.clear()
                body = box['body']
                if body is None:
                    continue
                try:
                    self.client.call('POST', '/v1/telemetry', body, timeout=10)
                    sfails = 0
                except Exception as e:  # noqa: BLE001 — telemetry errors must not affect scheduling or jobs
                    sfails += 1
                    if sfails in (1, 10) or sfails % 300 == 0:
                        print(json.dumps(dict(event='telemetry_error', error=repr(e)[:200], fails=sfails)), flush=True)
                    time.sleep(min(30.0, period * sfails) if sfails >= 5 else 0)
        threading.Thread(target=sender, daemon=True).start()
        while True:
            t0 = time.time()
            try:
                gpus, uu = self._gpu_basic()
                if uu:
                    gpx['uu'] = uu
                cur_used = {str(g['i']): float(g.get('used') or 0) for g in gpus}
                with self.lock:
                    cur_jids = frozenset(self.jobs.keys())
                # Wake _gproc immediately when VRAM shifts >=256 MiB, active jobs change, or on startup.
                vram_jumped = any(abs(cur_used.get(k, 0.0) - last_used.get(k, 0.0)) >= 256.0
                                  for k in set(cur_used) | set(last_used))
                jobs_changed = (last_jids is not None and cur_jids != last_jids)
                if (gpx['ts'] == 0.0 or vram_jumped or jobs_changed) and (t0 - last_gp_trig >= gp_min_gap) and gpx['uu']:
                    last_gp_trig = t0
                    gp_ev.set()
                last_used, last_jids = cur_used, cur_jids
                gp, gp_ts = gpx['gp'], gpx['ts']
                cur = self._cpu_sample()
                busy = None
                if prev and cur[1] > prev[1]:
                    busy = round(100 * min(1.0, max(0.0, (cur[0] - prev[0]) / (cur[1] - prev[1]))), 1)
                    self.cpu_view = (busy, cur[2])
                cur_ps = self._proc_stat_sample()
                if prev_ps and cur_ps and cur_ps[2] > prev_ps[2]:
                    dt = float(cur_ps[2] - prev_ps[2])
                    nn_pct = round(100.0 * min(1.0, max(0.0, (cur_ps[0] - prev_ps[0]) / dt)), 1)
                    rec_pct = round(100.0 * min(1.0, max(0.0, (cur_ps[1] - prev_ps[1]) / dt)), 1)
                    self.cpu_nice_view = (nn_pct, rec_pct)
                try:
                    self.host_load1m = round(os.getloadavg()[0], 2)
                except OSError:
                    self.host_load1m = None
                prev, prev_ps = cur, cur_ps
                avail, total = effective_available_gib()
                ho = self.cfg.get('host_override') or {}    # virtual/emulated hosts: report configured size, keep real usage
                if ho.get('mem_total_gb'):
                    used = max(0.0, total - avail)
                    total = float(ho['mem_total_gb'])
                    avail = max(0.0, total - used)
                disks = []
                for d in [self.cfg.get('disk_path')] + list(self.cfg.get('disk_paths') or []):
                    if d:
                        try:
                            u = shutil.disk_usage(os.path.expanduser(d))
                            disks.append(dict(path=d, total_gb=u.total / 2**30, free_gb=u.free / 2**30))
                        except OSError:
                            pass
                with self.lock:
                    names = [j['name'] for j in self.jobs.values()]
                    cbj = {j['name']: j.get('cpu_cores') for j in self.jobs.values() if j.get('cpu_cores') is not None}
                    cgj = {j['name']: j.get('cpu_granted') or j.get('cpu') for j in self.jobs.values()}
                nproc_eff = int(ho.get('nproc') or cur[2])
                own_cpu = getattr(self, 'own_cpu_cores', None)
                own_mem = getattr(self, 'own_mem_gib', None)
                if ho.get('emulate_cpu'):
                    # Emulated nodes share one local machine; derive host CPU usage from active jobs' granted cores.
                    est_own = min(float(nproc_eff), sum(float(v or 0) for v in cgj.values()))
                    own_cpu = round(est_own, 1)
                    busy = round(min(96.0, 100.0 * (est_own + nproc_eff * 0.08) / max(1.0, float(nproc_eff))), 1)
                if ho.get('mem_total_gb') and ho.get('emulate_mem'):
                    total = float(ho['mem_total_gb'])
                    est_mem = min(total * 0.82, round(total * 0.14 + len(names) * 14.0, 1))
                    own_mem = round(min(est_mem, len(names) * 14.0), 1)
                    avail = round(max(0.0, total - est_mem), 1)
                prog = {}
                for n in names:
                    pr = _read_json(self.path('progress', n + '.json'))
                    if isinstance(pr, dict):
                        prog[n] = pr
                body = dict(host=self.host, ts=t0, gpus=gpus, gproc=gp, gproc_ts=gp_ts, cpu_busy_pct=busy, cpu_cores=nproc_eff,
                            nproc=int(ho.get('nproc') or os.cpu_count() or 1), load1=os.getloadavg()[0], mem_total_gb=total, mem_avail_gb=avail, disks=disks,
                            progress=prog, own_whole=bool(self.cfg.get('own_whole')),
                            cpu_own_cores=own_cpu, mem_own_gb=own_mem,
                            cpu_by_job=cbj, cpu_grant_by_job=cgj)
                recent.append(dict(ts=t0, cpu=busy, g=[[g['i'], g['used'], g['util']] for g in gpus]))
                del recent[:-30]
                body['recent'] = list(recent)
                box['body'] = body
                ev.set()
                fails = 0
            except Exception as e:  # noqa: BLE001 — telemetry errors must not affect scheduling or jobs
                fails += 1
                if fails in (1, 10) or fails % 300 == 0:
                    print(json.dumps(dict(event='telemetry_error', error=repr(e)[:200], fails=fails)), flush=True)
            time.sleep(max(0.2, period - (time.time() - t0)) if fails < 5 else min(60, period * fails))


# ==============================================================================
# Section: protect.py (from x_sched/agent_src/protect.py)
# ==============================================================================

def detect_net_fs_paths(candidates, mounts_path='/proc/mounts', dedup_mount=False):
    """Return directories residing on network/shared filesystems (NFS/Lustre/GPFS/Ceph, etc.); real mounts override autofs."""
    by_mp = {}
    try:
        with open(mounts_path, encoding='utf-8', errors='replace') as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 3:
                    mp = parts[1].replace('\\040', ' ').rstrip('/') or '/'
                    fstype = parts[2].lower()
                    if fstype == 'autofs' and mp in by_mp:
                        continue
                    by_mp[mp] = fstype
    except OSError:
        return []
    if not by_mp:
        return []
    mounts = sorted(((0 if mp == '/' else len(mp), mp, ft) for mp, ft in by_mp.items()), key=lambda x: -x[0])
    out, seen_mp = [], set()
    for p in candidates:
        if not p:
            continue
        rp = os.path.realpath(os.path.expanduser(str(p)))
        for _, mp, fstype in mounts:
            if mp == '/' or rp == mp or rp.startswith(mp + '/'):
                if fstype in NET_FS_TYPES and rp not in out and (not dedup_mount or mp not in seen_mp):
                    out.append(rp)
                    seen_mp.add(mp)
                break
    return out


def measure_dir_read_mb_s(directory, host='node', probe_bytes=4 * 1024 * 1024):
    """Measure sequential read throughput (MB/s) bypassing page cache (posix_fadvise DONTNEED), default 4 MB, to detect stalled NAS mounts."""
    d = os.path.expanduser(str(directory))
    if not os.path.isdir(d):
        raise FileNotFoundError(f'probe dir missing: {d}')
    safe_h = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(host or 'node'))
    probe_path = os.path.join(d, f'.xk_io_probe.{safe_h}.bin')
    target = max(1024 * 1024, int(probe_bytes))
    read_target = probe_path
    try:
        need_write = (not os.path.isfile(probe_path)) or os.path.getsize(probe_path) < target
        if need_write:
            tmp = f'{probe_path}.tmp.{os.getpid()}'
            chunk = b'XKIO' * 262144
            rem = target
            with open(tmp, 'wb') as f:
                while rem > 0:
                    n = min(rem, len(chunk))
                    f.write(chunk[:n])
                    rem -= n
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, probe_path)
    except OSError:
        read_target = ''
        try:
            for e in os.scandir(d):
                if e.is_file(follow_symlinks=True):
                    st = e.stat()
                    if st.st_size >= 1024 * 1024:
                        read_target = e.path
                        target = min(target, st.st_size)
                        break
        except OSError:
            pass
        if not read_target:
            raise
    fd = os.open(read_target, os.O_RDONLY)
    try:
        if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        t0 = time.monotonic()
        total = 0
        while total < target:
            buf = os.read(fd, min(1024 * 1024, target - total))
            if not buf:
                break
            total += len(buf)
        dt = max(time.monotonic() - t0, 1e-4)
        if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
    finally:
        os.close(fd)
    return round((total / float(1024 * 1024)) / dt, 2), read_target


def measure_dir_meta_ms(directory, host='node', n_files=16):
    """Measure small-file metadata + cold-read latency (ms) via stat+open+DONTNEED+read(4KB)*n_files to detect degraded shared storage."""
    d = os.path.expanduser(str(directory))
    if not os.path.isdir(d):
        raise FileNotFoundError(f'meta probe dir missing: {d}')
    cnt = max(4, int(n_files))
    safe_h = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(host or 'node'))
    mdir = os.path.join(d, f'.xk_io_meta.{safe_h}')
    targets = []
    try:
        os.makedirs(mdir, exist_ok=True)
        payload = b'XKM0' * 1024
        for i in range(cnt):
            fp = os.path.join(mdir, f'f{i:02d}.bin')
            if not os.path.isfile(fp) or os.path.getsize(fp) < 4096:
                with open(fp, 'wb') as f:
                    f.write(payload)
            targets.append(fp)
    except OSError:
        targets = []
        try:
            for e in os.scandir(d):
                if e.is_file(follow_symlinks=True):
                    targets.append(e.path)
                    if len(targets) >= cnt:
                        break
        except OSError:
            pass
    if not targets:
        return 0.0
    t0 = time.monotonic()
    for fp in targets:
        os.stat(fp)
        fd = os.open(fp, os.O_RDONLY)
        try:
            if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
            os.read(fd, 4096)
            if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
        finally:
            os.close(fd)
    return round((time.monotonic() - t0) * 1000.0, 1)


class ProtectMixin:
    """Memory/thermal/storage guards, credit gate, capability detection, bwrap guard, and zombie scanning."""

    def cu_gate(self, idx):
        """Credit-balance floor for on-demand cloud GPUs (e.g. Colab): report acquirable only when
        balance - active session reserves - 1h for the new session >= floor; never acquire if balance is unreadable.
        Drops floor to 0 when an expiring credit tranche is within 14 days of its exhaust_lead_days cutoff."""
        c = self.cfg.get('cu_gate')
        if not c:
            return True
        st = _read_json(c['balance_file'], {}) or {}
        bal = st.get('balance_cu')
        if not isinstance(bal, (int, float)):
            return False
        cp = ((_read_json(c.get('policy_file', ''), {}) or {}).get('colab') or {})
        floor = float(cp.get('cu_floor', c.get('floor', 100)))
        lead_days = float(cp.get('exhaust_lead_days', 10.0))
        rates, now, seen = c.get('rates') or {}, time.time(), float(st.get('observed_ts') or 0)
        for tr in st.get('tranches') or ():
            try:
                if float(tr.get('remaining_cu') or 0) <= 1e-6:
                    continue
                exp_s = str(tr.get('expires_at') or '')
                if not exp_s:
                    continue
                from datetime import datetime, timezone, timedelta
                dt = datetime.fromisoformat(exp_s.replace('Z', '+00:00'))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone(timedelta(hours=8)))
                if (dt.timestamp() - lead_days * 86400.0 - now) / 86400.0 <= 14.0:
                    floor = 0.0
                    break
            except (ValueError, TypeError):
                continue
        held = sum(float(rates.get(str(k), 10)) * ((now - max(float(v.get('started') or now), seen)) / 3600 + 1)
                   for k, v in (_read_json(c['sessions_file'], {}) or {}).items())
        return bal - held - float(rates.get(str(idx), 10)) >= floor

    def pause_reason(self):
        if os.path.exists(self.path('PAUSE')) or any(os.path.exists(os.path.expanduser(p)) for p in self.cfg.get('pause_files', [])):
            return 'pause_file'
        first = {self.cfg['disk_path']: self.cfg.get('disk_min_gb', 0)} if self.cfg.get('disk_path') else {}
        for path, least in {**first, **(self.cfg.get('extra_disk_floors') or {})}.items():
            full = os.path.expanduser(path)
            if not os.path.exists(full) and os.path.normpath(full) == getattr(self, 'work', ''):
                continue                                 # the workspace is made again when a job needs it
            try:
                free, least = shutil.disk_usage(full).free / 2**30, float(least)
            except OSError as e:
                return f'disk_err:{path} cannot be read: {e.strerror}'
            except (TypeError, ValueError):
                return f'disk_err:the limit for {path} is not a number: {least!r}'
            if free < least:
                return f'disk_low:{path} has {free:.1f} GiB free, and {least:g} GiB have to stay free'
        if self.cfg.get('mem_min_avail_gb') and (getattr(self, 'memrow', None) or {}).get('avail_gib', 1e9) < self.cfg['mem_min_avail_gb']:
            return 'mem_low'
        if self.cfg.get('hot_c') and self.gs:
            if max(v['temp'] for v in self.gs.values()) >= self.cfg['hot_c']:
                return 'hot'
        ih = getattr(self, 'io_health', None) or {}
        if ih.get('paused'):
            meta_s = f", meta={ih['meta_ms']}ms" if ih.get('meta_ms') is not None else ''
            return f"IO_DEGRADED:nas_io_stall({ih.get('mb_s')} MB/s{meta_s} @{ih.get('path') or 'nas'})"
        return ''

    def paused(self):
        return bool(self.pause_reason())

    def io_probe_paths(self):
        """Shared/network storage paths to probe: use explicit io_probe config if set, else auto-detect network mounts under work/data/XP_DATA."""
        cfg_io = self.cfg.get('io_probe')
        if cfg_io is False or (isinstance(cfg_io, dict) and cfg_io.get('enabled') is False):
            return []
        paths = []
        if isinstance(cfg_io, list):
            paths.extend(str(x) for x in cfg_io if x)
        elif isinstance(cfg_io, dict):
            for x in (cfg_io.get('paths') or ()):
                if x:
                    paths.append(str(x))
            if cfg_io.get('path'):
                paths.append(str(cfg_io['path']))
        if not paths:
            xp_data = (self.cfg.get('env') or {}).get('XP_DATA') or ''
            cands = [getattr(self, 'work', ''), getattr(self, 'data', ''), xp_data]
            paths = detect_net_fs_paths([c for c in cands if c], dedup_mount=True)
        out = []
        for p in paths:
            ep = os.path.expanduser(str(p))
            if ep not in out:
                out.append(ep)
        return out

    def run_io_probe(self, now=None, probe_fn=None, meta_fn=None):
        """Single-flight background probe for shared-storage read throughput and small-file metadata latency.
        Marks IO_DEGRADED immediately on timeout, read < stall_mb_s, or metadata >= meta_stall_ms, or after pause_rounds degraded probes;
        auto-resumes after resume_rounds healthy probes without blocking heartbeats."""
        paths = self.io_probe_paths()
        if not paths:
            return getattr(self, 'io_health', None)
        tnow = time.time() if now is None else float(now)
        cfg_io = self.cfg.get('io_probe') if isinstance(self.cfg.get('io_probe'), dict) else {}
        min_mb_s = float(cfg_io.get('min_mb_s', 12.0))
        stall_mb_s = float(cfg_io.get('stall_mb_s', min(2.0, min_mb_s)))
        resume_mb_s = float(cfg_io.get('resume_mb_s', max(min_mb_s * 1.5, 20.0)))
        pause_rounds = max(1, int(cfg_io.get('pause_rounds', 2)))
        resume_rounds = max(1, int(cfg_io.get('resume_rounds', 2)))
        probe_mb = float(cfg_io.get('probe_mb', 4.0))
        probe_bytes = int(probe_mb * 1024 * 1024)
        timeout_s = float(cfg_io.get('timeout_s', 6.0))
        meta_files = int(cfg_io.get('meta_files', 16))
        meta_max_ms = float(cfg_io.get('meta_max_ms', 800.0))
        meta_stall_ms = float(cfg_io.get('meta_stall_ms', max(2000.0, meta_max_ms * 2.0)))
        meta_resume_ms = float(cfg_io.get('meta_resume_ms', min(400.0, meta_max_ms * 0.6)))

        prev = dict(getattr(self, 'io_health', None) or {})
        was_paused = bool(prev.get('paused'))

        def _apply(ok, stalled, worst_mb, worst_path, err, worst_meta=None):
            meta_healthy = (worst_meta is None) or (worst_meta <= meta_resume_ms)
            mb_healthy = (worst_mb is None) or (worst_mb >= resume_mb_s)
            fully_healthy = bool(ok and mb_healthy and meta_healthy)
            prev_bad = int(prev.get('bad_streak') or 0)
            if not ok:
                bad_s = prev_bad + 1
            elif fully_healthy:
                bad_s = 0
            else:
                # Keep bad_streak in the hysteresis band (min_mb_s <= mb_s < resume_mb_s) so jitter does not bypass pausing.
                bad_s = prev_bad
            # Resume once throughput is back >= min_mb_s and metadata <= meta_resume_ms for resume_rounds; bad_streak resets only at >= resume_mb_s.
            recovered = bool(ok and ((worst_mb is None) or (worst_mb >= min_mb_s)) and meta_healthy)
            good_s = (int(prev.get('good_streak') or 0) + 1) if recovered else 0
            if stalled or (not ok and bad_s >= pause_rounds):
                paused = True
            elif was_paused:
                paused = not (good_s >= resume_rounds)
            else:
                paused = False
            read_s = round(probe_mb / worst_mb, 2) if (worst_mb is not None and worst_mb > 0) else None
            rec = dict(
                ok=ok, paused=paused, stalled=bool(stalled),
                status='IO_DEGRADED' if paused else ('degraded' if not ok else 'ok'),
                mb_s=worst_mb, read_s=read_s, meta_ms=worst_meta, path=worst_path,
                min_mb_s=min_mb_s, stall_mb_s=stall_mb_s, resume_mb_s=resume_mb_s,
                meta_max_ms=meta_max_ms, meta_stall_ms=meta_stall_ms, meta_resume_ms=meta_resume_ms,
                resume_rounds=resume_rounds,
                err=err[:160] if err else '',
                bad_streak=bad_s, good_streak=good_s, ts=round(tnow, 1),
            )
            self.io_health = rec
            if paused and not was_paused:
                print(json.dumps(dict(event='NAS_IO_STALL', host=getattr(self, 'host', ''), **rec)), flush=True)
            elif not paused and was_paused:
                print(json.dumps(dict(event='NAS_IO_RECOVERED', host=getattr(self, 'host', ''), **rec)), flush=True)
            return rec

        prev_th = getattr(self, '_io_probe_thread', None)
        if prev_th is not None and prev_th.is_alive():
            return _apply(False, True, 0.0, prev.get('path') or paths[0], f'probe thread still hung (> {timeout_s:g}s)')

        run_default_meta = (probe_fn is None and meta_fn is None and meta_files > 0)
        fn = probe_fn or (lambda p: measure_dir_read_mb_s(p, host=getattr(self, 'host', 'node'), probe_bytes=probe_bytes))
        mfn = meta_fn or ((lambda p: measure_dir_meta_ms(p, host=getattr(self, 'host', 'node'), n_files=meta_files)) if run_default_meta else None)
        res_box = {}
        done = threading.Event()

        def _worker():
            worst_mb, worst_meta, worst_path, err = None, None, paths[0], ''
            for p in paths:
                try:
                    raw_r = fn(p)
                    if isinstance(raw_r, (tuple, list)) and len(raw_r) >= 3:
                        mb_s, _, m_ms = raw_r[0], raw_r[1], raw_r[2]
                    else:
                        mb_s = raw_r[0]
                        m_ms = mfn(p) if mfn is not None else None
                    mb_s = round(float(mb_s), 2)
                    if m_ms is not None:
                        m_ms = round(float(m_ms), 1)
                    if worst_mb is None or mb_s < worst_mb:
                        worst_mb, worst_path = mb_s, p
                    if m_ms is not None and (worst_meta is None or m_ms > worst_meta):
                        worst_meta = m_ms
                        if worst_mb is None or worst_mb >= min_mb_s:
                            worst_path = p
                except Exception as exc:  # noqa: BLE001
                    worst_mb, worst_path, err = 0.0, p, f'{type(exc).__name__}: {exc}'
                    break
            res_box['out'] = (worst_mb, worst_meta, worst_path, err)
            done.set()

        th = threading.Thread(target=_worker, name='xk-io-probe', daemon=True)
        self._io_probe_thread = th
        th.start()
        if not done.wait(max(0.05, timeout_s)):
            return _apply(False, True, 0.0, paths[0], f'timeout after {timeout_s:g}s')
        worst_mb, worst_meta, worst_path, err = res_box.get('out') or (0.0, None, paths[0], 'no probe output')
        if err:
            return _apply(False, True, 0.0, worst_path, err, worst_meta)
        if worst_mb is None and worst_meta is None:
            return _apply(True, False, None, worst_path, '', None)
        mb_stall = (worst_mb is not None and worst_mb < stall_mb_s)
        meta_stall = (worst_meta is not None and worst_meta >= meta_stall_ms)
        stalled = bool(mb_stall or meta_stall)
        mb_ok = (worst_mb is None or worst_mb >= min_mb_s)
        meta_ok = (worst_meta is None or worst_meta <= meta_max_ms)
        ok = bool(mb_ok and meta_ok)
        why_parts = []
        if not mb_ok:
            why_parts.append(f'read {worst_mb} MB/s < {min_mb_s:g} MB/s')
        if not meta_ok:
            why_parts.append(f'meta {worst_meta} ms > {meta_max_ms:g} ms')
        return _apply(ok, stalled, worst_mb, worst_path, '; '.join(why_parts), worst_meta)

    def memory_protect(self, now):
        """When available host RAM falls below max(floor, floor_pct * total), terminate agent-owned job groups by (non-cold, CPU-first, filler-first, lowest PreemptCost, highest PSS)."""
        for j in self.jobs.values():
            if j.get('term_at') and not j.get('kill_at') and now - j['term_at'] >= 20 and group_alive(j['pid']):
                self._signal_job(j, signal.SIGKILL)
                j['kill_at'] = now
        try:
            avail, total = effective_available_gib()
        except (OSError, ValueError, IndexError):
            return
        floor = max(float(self.cfg.get('mem_floor_gib', 16)), float(self.cfg.get('mem_floor_pct', 0.06)) * total)
        self.memrow = dict(avail_gib=round(avail, 1), total_gib=round(total, 1), floor_gib=round(floor, 1))
        if avail >= floor or now - self.oom_last < float(self.cfg.get('oom_gap_s', 30)):
            return
        cands = [j for j in self.jobs.values() if j.get('pid') and not j.get('term_at') and self.mem.get(j['pid'], 0) >= 0.5]
        if not cands:
            return
        # Protect cold-starting GPU jobs (e.g. model loading) while memory pressure is not yet critical (avail >= 0.7 * floor).
        cold_s = float(self.cfg.get('mem_cold_grace_s', 180.0))
        def _cold(j):
            is_gpu = j.get('gpu') is not None and j.get('gpu') != ''
            return is_gpu and avail >= 0.7 * floor and (now - float(j.get('t0') or 0.0)) < cold_s
        # Prefer terminating CPU-only jobs before GPU jobs during host memory pressure.
        cands.sort(key=lambda j: (_cold(j), j.get('gpu') is not None and j.get('gpu') != '', not j.get('filler'), self.preempt_cost(j, now), -self.mem.get(j['pid'], 0)))
        self.oom_last = now
        need, freed = floor - avail, 0.0                 # terminate enough jobs in one pass to cover the memory deficit
        for j in cands[:int(self.cfg.get('oom_batch_max', 1))]:
            if freed >= need:
                break
            freed += self.mem[j['pid']]
            j.update(term_at=now, oom=dict(pss_gib=round(self.mem[j['pid']], 2), avail_gib=round(avail, 2), floor_gib=round(floor, 2)))
            self._signal_job(j, signal.SIGTERM)
            self.save_job(j)
            self.emit('oom', attempt=j['attempt'], job=j['name'], **j['oom'])
            print(json.dumps(dict(ts=now, event='HOST_OOM_PREVENTED', job=j['name'], **j['oom'])), flush=True)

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
            cur = open(wp, encoding='utf-8').read() if os.path.exists(wp) else None
        except OSError:
            cur = None
        if cur != script:
            with open(wp + '.tmp', 'w', encoding='utf-8') as f:
                f.write(script)
            os.chmod(wp + '.tmp', 0o755)
            os.replace(wp + '.tmp', wp)
        return bdir


# ==============================================================================
# Section: code_sync.py (from x_sched/agent_src/code_sync.py)
# ==============================================================================

# A job that has just started may still be reading its code. For so many seconds, no other version replaces it.
LOAD_S = 60
LOADING = 'waits for a job that is loading another version'
# Jobs often write to files like these, and Git often tracks them. An old copy must neither replace the results on a node nor stop
# the next job. Any other file could change what a job computes.
RESULT_LIKE = re.compile(r'\.(csv|tsv|txt|log|out|jsonl|md|html|png|jpe?g|svg|pdf)$|'
                         r'(^|[/_.-])(results?|metrics?|scores?|summary|history|logs?|predictions?)([_.-][^/]*)?\.json$', re.I)
# Below `# outputs=`, all files count as results except for source code. Notebooks and JavaScript are often part of a report.
SOURCE = re.compile(r'\.(py[ix]?|sh|c|cc|cpp|cu|h|hpp|go|rs|java|jl|r)$', re.I)
# `--code .` leaves these behind, and so does a directory in `--code`. They only come along if a job names the file itself.
DATA = re.compile(r'\.(pt|pth|ckpt|safetensors|bin|gguf|onnx|npy|npz|h5|hdf5|parquet|arrow|feather|tfrecord|lmdb|mdb|mat|nii|dcm|edf|tiff?|'
                  r'tar|tgz|zst|zip|gz|7z|mp4|mov|avi|mkv|mp3|wav|flac|db|sqlite|sqlite3|pkl|pickle|joblib)$', re.I)


def _some(names, n=3):
    names = sorted(set(names))
    return ', '.join(names[:n]) + (f' and {len(names) - n} more' if len(names) > n else '')


def _parents(name):
    """`a/b/c.py` -> ['a/b', 'a']"""
    parts = name.split('/')[:-1]
    return ['/'.join(parts[:i]) for i in range(len(parts), 0, -1)]


def _below(name, tops):
    """Whether `name` is one of the files or directories in `tops`, or below one."""
    return not tops.isdisjoint([name, *_parents(name)])


def _fold(name):
    """The same for all names that a filesystem may take for one: macOS and Windows ignore case and how accents are encoded."""
    return unicodedata.normalize('NFC', name).casefold()


class CodeSyncMixin:
    """Code snapshots from the Hub or a local Git mirror: where they go, what they replace, and checks of paths and symlinks."""

    def _code_sig(self, c):
        gc = str(c.get('git_commit') or '').strip()
        gd = str(c.get('git_diff_sha') or '').strip()
        cs = str(c.get('code_sha') or '').strip()
        if gc:
            return 'git-' + gc[:16] + ('-' + gd[:12] if gd else '') + ('-' + cs[:12] if cs and not gd else '')
        return cs

    # ------------------------------------------------------------ Where a job runs
    def _project_dir(self, c):
        """Where the workspace keeps the project of a job. Each project has its own directory, or they would overwrite each other's files."""
        return os.path.normpath(os.path.join(self.work, str(c.get('place') or '')))

    def _settle_dir(self, c):
        """Decide in which directory a job runs and bring its code there. Return (directory, error).

        Call this without holding the agent lock: the paths come from the submission and may be on a slow or dead mount."""
        local = not self.cfg.get('exec_wrapper')
        if c.get('workdir') and local:
            return self._find_workdir(c)
        src, home, packed = str(c.get('code_dir') or ''), self._project_dir(c), str(c.get('code_sha') or '')
        came = bool(packed or c.get('git_commit') and self._find_git_mirror())
        if src and local and os.path.isdir(src) and os.access(src, os.R_OK | os.X_OK):
            # Do not unpack where the code already is: that could overwrite newer work. This is the very directory of the
            # submission, or one with the same content (a shared filesystem), or no code came along. If the Hub looks up files of
            # the job in the workspace, a link leads there.
            here, tied, sync, linked = dir_id(src) == c.get('dir_id'), c.get('in_workspace'), self.cfg.get('code_sync'), same_dir(src, home)
            if here and (linked or not sync and (not tied or link_dir(src, home))):
                return src, None
            if (linked or not tied and not sync) and (not came or self._holds_snapshot(src, packed)):
                if not came:
                    self._note(c, f'No code came with this job. It uses the files in {src} on {self.host}, which were not compared with yours.')
                return src, None
            if here and not sync:                        # the user would look for the results in `src`
                inside = os.path.realpath(home).startswith(os.path.join(os.path.realpath(src), ''))
                self._note(c, f'This job runs in {home} and not in {src}, because ' + (
                    'the workspace is inside the project.' if inside else f'{home} is another directory. To have jobs run in {src}, move it away.'))
        if not came:
            os.makedirs(home, exist_ok=True)
            if src:
                self._note(c, f'No code came with this job. It uses the files that are in {home}. To send code, submit with --code PATHS.')
            return home, None
        if err := self.sync_job_code(c):
            return home, f'code snapshot {err}'
        place, files = str(c.get('place') or ''), self._snapshot_files(packed)[0] if packed else {}
        self._put_on_record('outputs', place, self._on_record('outputs', place).union(c.get('outputs') or ()))
        self._put_on_record('extras', place, self._ignored(place, files, c))
        return home, None

    def _find_workdir(self, c):
        """The first directory in `workdir` that holds the project. Return (directory, error).

        The scripts that the command names have to be there. Files may differ from those of the submission: many projects keep
        settings for each machine. The job uses what is there and its log says so."""
        needs, files, unlike = c.get('dir_needs') or [], c.get('dir_files') or {}, ''
        for place in c['workdir']:                       # absolute, ~/..., or relative to this node's workspace
            p = os.path.normpath(os.path.join(self.work, os.path.expanduser(place)))
            if not (os.path.isdir(p) and os.access(p, os.R_OK | os.X_OK)):
                continue
            if c.get('dir_id') and dir_id(p) == c['dir_id']:
                return p, None                           # the very directory: edits made since are meant to be used
            if self._is_sent_copy(p):                    # as old as the last job that brought its code
                unlike = unlike or f'{p} is only a copy that an earlier job with --code brought'
                continue
            found = {f: self._content_sha(os.path.join(p, f)) for f in files}
            absent, other = [f for f in files if found[f] == ''], [f for f, sha in files.items() if found[f] != '' and (found[f] or '')[:len(sha)] != sha]
            if gone := [f for f in needs if f in absent]:
                unlike = unlike or f'{p} has no {gone[0]}'
                continue
            if place == '.' and len(absent + other) == len(files):               # every node has a workspace, often with another project
                name = (needs or [*files, ''])[0]
                unlike = unlike or (f'{p} has a different {name}, which is an old copy or belongs to another project' if name in other else
                                    f'{p} has no {name}' if name else '')
                continue
            if absent:
                self._note(c, f'{self.host} has no {_some(absent)} in {p}. Your copy had {"it" if len(absent) == 1 else "them"} at submission.')
            if other:
                self._note(c, f"{_some(other)} in {p} {'differs' if len(other) == 1 else 'differ'} from your copy at submission. "
                              f'The job uses the version on {self.host}.')
            return p, None
        return None, f"workdir missing on host: {unlike or c['workdir'][0]}"

    @staticmethod
    def _note(c, text):
        """Tell the user something about this start: in the job's log and in `x-sched why`."""
        c.setdefault('_notes', []).append(text)

    def _code_lock(self):
        with self.lock:
            return self.__dict__.setdefault('_code_apply_lock', threading.RLock())

    def _with_code(self, c, start, wanted=lambda: True):
        """Settle where a job runs and call `start(directory, error)` while its directory holds its version of the code.

        Return what `start` returns, or None if the job is no longer `wanted` when its turn comes."""
        patience = time.time() + 2 * LOAD_S
        while wanted():
            with contextlib.nullcontext() if c.get('workdir') else self._code_lock():
                c.update(_notes=[], _patient=time.time() < patience)
                try:
                    cwd, err = self._settle_dir(c)
                except Exception as e:  # noqa: BLE001 - report it, or the job would wait forever
                    cwd, err = None, f'code snapshot {type(e).__name__}: {str(e)[:300]}'
                if not (err or '').endswith(LOADING):
                    return start(cwd, err) if wanted() else None
            time.sleep(1)
        return None

    def _prep_code(self, c):
        def start(cwd, err):
            with self.lock:
                if self.waiting.pop(c['attempt'], None) is None:
                    return                               # killed or drained while waiting
                if err:      # return to hub as lost without consuming retries
                    self.acks.add(c['id']) if c.get('id') else None
                    self.emit('exit', attempt=c['attempt'], rc=None, reason='lost: ' + err)
                    return
                self.handle(dict(c, _dir=cwd))
        self._with_code(c, start, lambda: c['attempt'] in self.waiting)

    def _users_of(self, place, names):
        """The running jobs that may be using files in `names`, which another version of the code in `place` replaces or removes."""
        home, snapshots = self._project_dir(dict(place=place)), self.__dict__.get('_snapshots', {})

        def uses(j):
            cwd = j.get('cwd') or ''
            if cwd == home:
                sent = snapshots.get(j.get('code'))      # not known if the agent has restarted since
                return sent is None or any(n.removeprefix(place + '/') in sent for n in names)
            return cwd not in ('', self.work) and any(os.path.join(self.work, n).startswith(cwd + os.sep) for n in names)
        with self.lock:
            return [j for j in self.jobs.values() if not j.get('ended') and uses(j)]

    # ------------------------------------------------------------ What x-sched wrote into the workspace
    def _workspace_notes(self, name):
        """Path of a small record inside the workspace, so that agents sharing it over a network filesystem agree."""
        d = os.path.join(self.work, '.x-sched')
        if not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, '.gitignore'), 'w') as f:
                f.write('*\n')
        return os.path.join(d, name)

    def _code_is_ready(self, csig):
        """True if the last thing unpacked into the workspace was this commit with these changes."""
        try:
            with open(os.path.join(self.work, '.x-sched', 'HEAD')) as f:
                return f.read().strip() == csig
        except OSError:
            return False

    def _own_record(self):
        """{place: {path: [sha256, ...]}} of the files that this agent wrote for the project in each place. Paths are relative to the
        workspace. A path has two versions while it is replaced."""
        path, own, since = os.path.join(self.work, '.x-sched', f'code-{self.host}.json'), {}, 0.0
        if os.path.exists(path):
            own, since = dict(_read_json(path, {}) or {}), os.stat(path).st_mtime
        if old := self._written_by_old_versions(since):  # also after a rollback
            own[''] = dict(own.get('') or {}, **old)
        return own

    def _shipped_files(self, own):
        """The same as `own`, with the files written by other agents that share the workspace."""
        out, d = {place: {rel: set(shas) for rel, shas in files.items()} for place, files in own.items()}, os.path.join(self.work, '.x-sched')
        for name in os.listdir(d) if os.path.isdir(d) else ():
            if name.startswith('code-') and name.endswith('.json') and name != f'code-{self.host}.json':
                for place, files in (_read_json(os.path.join(d, name), {}) or {}).items():
                    for rel, shas in files.items():
                        out.setdefault(place, {}).setdefault(rel, set()).update(shas)
        return out

    def _on_record(self, kind, place):
        """What is known from the jobs that brought the project in `place`, relative to it: `outputs` are their `# outputs=`, `extras` what Git
        ignored then. Agents may share the workspace."""
        d = os.path.join(self.work, '.x-sched')
        return {p for name in (os.listdir(d) if os.path.isdir(d) else ()) if name.startswith(kind + '-') and name.endswith('.json')
                for p in (_read_json(os.path.join(d, name), {}) or {}).get(place) or ()}

    def _put_on_record(self, kind, place, paths):
        name = f'{kind}-{self.host}.json'
        known = _read_json(os.path.join(self.work, '.x-sched', name), {}) or {}
        if sorted(paths) != (known.get(place) or []):
            self._persist_json(self._workspace_notes(name), {**known, place: sorted(paths)}, label=f'{kind}_record')

    def _ignored(self, place, files, c):
        """What Git ignores in the project in `place`, as far as this job and earlier ones know. Not what came with this one in another way:
        then Git does not ignore it any more."""
        now = {os.path.normpath(p) for p in c.get('extras') or ()}
        return now | self._on_record('extras', place) - {d for rel in files if not _below(rel, now) for d in (rel, *_parents(rel))}

    def _is_sent_copy(self, path):
        """True if x-sched put the project at `path` for jobs that brought their code."""
        below, own = os.path.relpath(path, self.work) + '/', _read_json(os.path.join(self.work, '.x-sched', f'code-{self.host}.json'), {}) or {}
        return below != './' and any(rel.startswith(below) for files in self._shipped_files(own).values() for rel in files)

    def _first_write(self):
        """When x-sched began to use this workspace. Its jobs probably wrote the files that changed since then."""
        d = self.path('code')
        old = [os.path.join(d, n) for n in os.listdir(d) if n.endswith('.applied')] if os.path.isdir(d) else []      # up to 3.4.1
        return min(os.stat(p).st_mtime for p in [*old, self._workspace_notes('.gitignore')])

    def _next_stamp(self):
        """The modification time for the files of the next version: a whole second that no other version here has.

        Python reuses compiled code if the size and the whole second of the source are the same. Two versions that were unpacked
        within one second would be taken for one."""
        d = os.path.dirname(self._workspace_notes(''))
        return max([int(time.time())] + [int(os.stat(os.path.join(d, n)).st_mtime) + 1 for n in os.listdir(d) if n.startswith('code-')])

    def _written_by_old_versions(self, since=0.0):
        """Versions up to 3.4.1 kept no record, only the snapshots they unpacked, marked by an `.applied` file. They skipped files
        that were already there, so a file is theirs if it has the content of a snapshot and is newer than the snapshot."""
        import tarfile
        found, d = {}, self.path('code')
        for name in sorted(os.listdir(d)) if os.path.isdir(d) else ():
            tgz = os.path.join(d, name)
            if not name.endswith('.tgz') or not os.path.exists(tgz[:-4] + '.applied') or os.stat(tgz[:-4] + '.applied').st_mtime <= since:
                continue
            try:
                with tarfile.open(tgz, mode='r:gz') as tf:
                    for m in tf:
                        path = os.path.join(self.work, m.name)
                        if m.isfile() and m.name not in found and os.path.isfile(path) and os.stat(path).st_mtime >= os.stat(tgz).st_mtime:
                            sha = hashlib.sha256(tf.extractfile(m).read()).hexdigest()
                            if sha == self._content_sha(path):
                                found[m.name] = [sha]
            except (OSError, EOFError, tarfile.TarError):
                continue
        return found

    def _find_git_mirror(self):
        exp = self.cfg.get('git_mirror') or os.environ.get('XK_GIT_MIRROR')
        if exp:
            p = os.path.expanduser(exp)
            return p if os.path.isdir(p) else ''
        mdir = os.path.expanduser('~/.xkernel/git-mirror')
        try:
            for name in sorted(os.listdir(mdir)):
                p = os.path.join(mdir, name)
                if name.endswith('.git') and os.path.isdir(p):
                    return p
        except OSError:
            pass
        return ''

    _UNSAFE_SYMLINK_PREFIXES = (
        '/etc', '/usr', '/bin', '/sbin', '/lib', '/lib64', '/var', '/tmp',
        '/private/etc', '/private/var', '/private/tmp', '/proc', '/sys', '/dev', '/boot', '/root',
    )
    _UNSAFE_HOME_SUBDIRS = ('.ssh', '.gnupg', '.aws', '.config', '.xkernel')

    def _is_safe_symlink_target(self, target_real: str, work_real: str) -> bool:
        if target_real == work_real or target_real.startswith(work_real + os.sep):
            return True
        for extra in [self.cfg.get('data'), (self.cfg.get('env') or {}).get('XP_DATA'), *(self.cfg.get('allowed_symlink_roots') or [])]:
            if extra:
                er = os.path.realpath(os.path.expanduser(str(extra)))
                if target_real == er or target_real.startswith(er + os.sep):
                    return True
        for bad in self._UNSAFE_SYMLINK_PREFIXES:
            if target_real == bad or target_real.startswith(bad + os.sep):
                return False
        home_real = os.path.realpath(os.path.expanduser('~'))
        for sub in self._UNSAFE_HOME_SUBDIRS:
            hb = os.path.join(home_real, sub)
            if target_real == hb or target_real.startswith(hb + os.sep):
                return False
        return target_real != '/'

    def _prepare_safe_code_dst(self, work: str, raw_name: str):
        """Validate code snapshot member path and create parent dirs (allow safe workspace/data symlinks, replace dangling dir symlinks, reject escapes)."""
        s = str(raw_name or '').replace('\\', '/')
        while s.startswith('./'):
            s = s[2:]
        if not s or s.startswith('/') or (len(s) >= 2 and s[1] == ':'):
            return None, 'unsafe path ' + str(raw_name)
        parts = [p for p in s.split('/') if p and p != '.']
        if not parts or any(p == '..' for p in parts):
            return None, 'unsafe path ' + str(raw_name)
        cur = work
        for seg in parts[:-1]:
            cur = os.path.join(cur, seg)
            if os.path.islink(cur):
                if os.path.exists(cur):
                    real_t = os.path.realpath(cur)
                    if not os.path.isdir(real_t) or not self._is_safe_symlink_target(real_t, work):
                        return None, 'unsafe path ' + str(raw_name)
                else:
                    # Replace dangling directory symlinks (e.g. from another host's mount layout) with a local directory.
                    try:
                        os.unlink(cur)
                    except OSError:
                        pass
                    os.makedirs(cur, exist_ok=True)
            else:
                os.makedirs(cur, exist_ok=True)
        return os.path.join(cur, parts[-1]), None

    def _content_sha(self, path):
        """sha256 of a file, '' if there is none, None if something else is in the way or it cannot be read."""
        known = self.__dict__.setdefault('_shas', {})
        try:
            with open(path, 'rb') as f:                  # on NFS, only opening a file shows changes made on other machines
                st = os.fstat(f.fileno())
                key = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
                if known.get(path, ('',))[0] == key:
                    return known[path][1]
                sha = hashlib.sha256(f.read()).hexdigest()
        except FileNotFoundError:
            return None if os.path.islink(path) else ''
        except OSError:
            return None
        if time.time() - st.st_ctime > 2:                # a file may change again within one tick of the clock
            known[path] = (key, sha)
        return sha

    def _apply_tar_stream(self, tf, c=None):
        """Unpack a seekable archive into the workspace. Return the same as `_apply`."""
        return self._apply(self._tar_files(tf), lambda: contextlib.nullcontext(tf), c)

    @staticmethod
    def _tar_files(tf):
        """{path: (sha256, mode)} of the files in an archive."""
        return {m.name: (hashlib.sha256(tf.extractfile(m).read()).hexdigest(), m.mode) for m in tf.getmembers() if m.isfile()}

    def _apply(self, files, archive, c=None, place='', sent=()):
        """Bring `files` to the directory `place` of the workspace. Return (number of files written, error).

        Files that an older version brought and this one does not have are removed, if they are below the paths in `sent`. Only files
        that x-sched wrote are replaced or removed. If a file on this node differs from both that and the new version, nothing is
        changed. Two kinds of files stay as they are instead: results, such as a table that jobs append to or what an earlier job
        declared in `# outputs=`, and in a `rerun` all that has changed since the job first started here, because it may have written
        that itself in an earlier item or attempt. A file that `sent` names itself is not taken for a result of an earlier job.
        `code_sync: true` in the node config gives the whole workspace to x-sched."""
        work, sync, home, prefix = os.path.realpath(self.work), bool(self.cfg.get('code_sync')), self._project_dir(dict(place=place)), place and place + '/'
        files, own = {prefix + name: about for name, about in files.items()}, self._own_record()
        shipped, written, todo, blocked, kept = self._shipped_files(own), {}, [], [], []
        for names in shipped.values():
            for name, shas in names.items():
                written.setdefault(name, set()).update(shas)
        for d in {d for name in files for d in _parents(name)} if sync else ():
            if own_link(os.path.join(work, d)):          # the workspace belongs to x-sched, but not the project that its link leads to
                os.unlink(os.path.join(work, d))
        gone, changed = self._left_over(place, files, sent, shipped.get(place) or {}, c or {})
        respelled, named = {_fold(name): name for name in gone}, {prefix + os.path.normpath(p) for p in sent}
        outputs = self._on_record('outputs', place)
        for name, (new, mode) in files.items():
            path = os.path.join(work, name)
            old = self._content_sha(path)
            if old and (was := respelled.get(_fold(name))) and same_dir(path, os.path.join(work, was)):
                old = ''                                 # what is there is the file under its old name, which goes
            ours = sync or old in written.get(name, ())
            if old is None and not sync:
                if way := self._in_the_way(work, name, gone):
                    blocked.append(way)
                    continue
                old = ''
            if old == new:
                if ours and mode & 0o100 and not os.access(path, os.X_OK):
                    os.chmod(path, mode & 0o777)
            elif not sync and (link := self._link_in_the_way(work, name)):
                blocked.append(link)
            elif old == '' or ours:
                todo.append((name, new, old))
            else:
                stays = (c and c.get('rerun') or RESULT_LIKE.search(name) and os.stat(path).st_mtime >= self._first_write()
                         or name not in named and not SOURCE.search(name) and _below(name.removeprefix(prefix), outputs))
                (kept if stays else blocked).append(name)

        def some(names):
            return _some(name.removeprefix(prefix) for name in names)
        if blocked:
            return None, f'would replace {some(blocked)} in {home}, which x-sched did not write'
        users = self._users_of(place, replaced) if (replaced := [name for name, _, old in todo if old] + sorted(gone)) else []
        if c and c.get('_patient') and any(j.get('code', '') != self._code_sig(c) and time.time() - (j.get('item_t0') or j['t0']) < LOAD_S for j in users):
            return None, LOADING
        for name, _, _ in todo:
            if gone.isdisjoint(_parents(name)) and (perr := self._prepare_safe_code_dst(work, name)[1]):
                return None, perr
        if c is not None:
            for names, note in ((kept, 'Kept the version of {} that is in {} on {}. It differs from the one you submitted.'),
                                (changed, 'Kept {} in {} on {}. The version you submitted does not have it, but it has changed since x-sched wrote it.'),
                                (gone, 'Removed {} from {} on {}: left over from an older version of the code.')):
                if names:
                    self._note(c, note.format(some(names), home, self.host))
        if todo or gone or not os.path.exists(os.path.join(self.work, '.x-sched', f'code-{self.host}.json')):
            self._write(place, own, todo, gone, files, archive)
        if replaced and not sync:
            self._tell(users, some(replaced), home)
        return len(todo), None

    def _write(self, place, own, todo, gone, files, archive):
        """Remove the files in `gone` and write those in `todo`: (path, sha256, sha256 of the file that is there or '')."""
        work, before = os.path.realpath(self.work), own.get(place) or {}
        record, stamp = self._workspace_notes(f'code-{self.host}.json'), self._next_stamp()

        def save(ours):
            if not self._persist_json(record, {**own, place: ours}, label='code_record'):
                raise OSError(f'cannot write {record}')
            os.utime(record, (stamp, stamp))
        # Both versions count as ours while files are replaced, so that a retry can finish an interrupted update.
        save({**before, **{name: [new] + ([old] if old else []) for name, new, old in todo}})
        for name in gone:
            with contextlib.suppress(FileNotFoundError):             # two names of one file: a Mac sends Net/a.py also as net/a.py if the code imports that
                os.unlink(os.path.join(work, name))
            for d in _parents(name.removeprefix(place + '/') if place else name):
                if not self._remove_empty(os.path.join(work, place, d)):
                    break
        spelled = {_fold(d): d for name in gone for d in _parents(name)}
        for d in sorted({d for name, _, _ in todo for d in _parents(name)}):
            if spelled.get(_fold(d), d) != d and same_dir(os.path.join(work, spelled[_fold(d)]), os.path.join(work, d)):
                os.rename(os.path.join(work, os.path.dirname(d), os.path.basename(spelled[_fold(d)])), os.path.join(work, d))
        with archive() if todo else contextlib.nullcontext() as tf:
            members = {(place + '/' if place else '') + m.name: m for m in tf.getmembers()} if todo else {}
            for name, _, old in todo:
                dst, perr = self._prepare_safe_code_dst(work, name)
                if perr:
                    raise OSError(perr)
                for d, _, _ in os.walk(dst, topdown=False) if os.path.isdir(dst) and not os.path.islink(dst) else ():
                    self._remove_empty(d)
                tmp, mtime = f'{dst}.{os.getpid()}.xk-tmp', max(stamp, int(os.stat(dst).st_mtime) + 1) if old else stamp
                try:
                    with open(tmp, 'wb') as f:
                        f.write(tf.extractfile(members[name]).read())
                    os.chmod(tmp, files[name][1] & 0o777 or 0o644)
                    os.utime(tmp, (mtime, mtime))
                    os.replace(tmp, dst)                 # also replaces a symlink, without touching its target
                except OSError:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
                    raise
        save({**{name: shas for name, shas in before.items() if name not in gone}, **{name: [new] for name, new, _ in todo}})

    @staticmethod
    def _remove_empty(d):
        """Remove a directory if it holds nothing but compiled code. Return whether it is gone."""
        if os.path.islink(d) or not os.path.isdir(d) or not set(os.listdir(d)) <= {'__pycache__'}:
            return False
        shutil.rmtree(os.path.join(d, '__pycache__'), ignore_errors=True)
        with contextlib.suppress(OSError):               # a job may have written something there just now
            os.rmdir(d)
        return not os.path.isdir(d)

    def _left_over(self, place, files, sent, before, c):
        """What earlier versions brought and this one does not have: ({files to remove}, [files that stay because they have changed]).

        That is, below the paths that were sent, and elsewhere modules that Python might import instead of one in `files`. A file that
        is only spelled in another way now, such as `Data.py` for `data.py`, goes as well if the filesystem has one file for both.

        Source code always follows the version, or a job could import what its project no longer has. Of the other files, a version says
        nothing about those that it would not bring anyway. The only copy may be here, or another job may be using it. So these stay: data,
        what Git ignores, unless this job names it, and results below `# outputs=`. Inputs stay too if the node already had the only copy
        when the job was submitted (`keep_files`)."""
        prefix, work, folded = place and place + '/', os.path.realpath(self.work), {_fold(name): name for name in files}
        keep, named = ({os.path.normpath(p) for p in paths} for paths in (c.get('keep_files') or (), sent))
        outputs, ignored = {*self._on_record('outputs', place), *(c.get('outputs') or ())}, self._ignored(place, [name.removeprefix(prefix) for name in files], c)
        home = os.path.join(os.path.realpath(os.path.join(self.work, prefix)), '')
        modules = {name[:-3] for name in files if name.endswith('.py')}
        packages = {d for name in files if name.endswith('.py') for d in _parents(name)}
        gone, changed = set(), []
        for name, shas in before.items():
            rel, path = name.removeprefix(prefix), os.path.join(work, name)
            if name in files or _below(rel, keep):
                continue
            respelled = same_dir(path, os.path.join(work, folded[_fold(name)])) if _fold(name) in folded else False
            hides = name.endswith('.py') and (name[:-3] in packages or not modules.isdisjoint(_parents(name)))
            stays = DATA.search(rel) or not SOURCE.search(rel) and (_below(rel, outputs) or _below(rel, ignored) and not _below(rel, named))
            if not (respelled or hides or not stays and ('.' in named or _below(rel, named))):
                continue
            if self._link_in_the_way(work, name):        # behind it is the user's own copy
                continue
            sha = self._content_sha(path)
            if sha in shas and os.path.join(os.path.realpath(os.path.dirname(path)), '').startswith(home):
                gone.add(name)
            elif sha and not respelled and not RESULT_LIKE.search(name):
                changed.append(name)
        return gone, changed

    @staticmethod
    def _in_the_way(work, name, gone):
        """What keeps a file from being written at `name`: a file where it needs a directory, or a directory. '' if all of that is in `gone`."""
        if up := next((d for d in _parents(name) if os.path.isfile(os.path.join(work, d))), ''):
            return '' if up in gone else up
        path = os.path.join(work, name)
        if os.path.islink(path) or not os.path.isdir(path):
            return name
        rest = {os.path.relpath(os.path.join(d, f), work) for d, ds, fs in os.walk(path) if os.path.basename(d) != '__pycache__'
                for f in fs + [x for x in ds if os.path.islink(os.path.join(d, x))]}
        return '' if rest <= gone else name

    def _tell(self, jobs, names, home):
        """Say in the logs of the jobs that run there which files have changed. An array gets its version back before the next item (see `_start_item`)."""
        for j in jobs:
            if j.get('array') and j.get('proto') != 'stdin':
                continue
            try:
                with open(self.path('logs', j['name'] + '.log'), 'a') as f:
                    f.write(f'[x-sched] Another job with a newer or older version of the code has replaced or removed {names} in {home}.\n')
            except OSError:
                pass

    @staticmethod
    def _link_in_the_way(work, name):
        """A symlink above `name` that leads nowhere, for example to a disk that is not mounted. `name` itself if x-sched made a link
        there (see `_settle_dir`): behind it is the user's own copy of a project."""
        for d in reversed(_parents(name)):
            path = os.path.join(work, d)
            if own_link(path):
                return name
            if os.path.islink(path) and not os.path.exists(path):
                return d
        return ''

    def _sync_git_commit(self, commit, c=None):
        """Unpack a commit from the local bare mirror (~/.xkernel/git-mirror/*.git) into self.work; return (found_in_mirror, err)."""
        import tarfile, tempfile
        if not re.fullmatch(r'[0-9a-f]{7,40}', commit or ''):
            return False, 'invalid commit'
        mirror = self._find_git_mirror()
        if not mirror:
            return False, 'no local git mirror'
        chk = subprocess.run(['git', '--git-dir', mirror, 'cat-file', '-e', commit + '^{commit}'],
                             capture_output=True, timeout=10)
        if chk.returncode != 0:
            return False, f'commit {commit[:12]} not in mirror'
        try:
            os.makedirs(self.path('code'), exist_ok=True)
            with tempfile.TemporaryFile(dir=self.path('code')) as f:
                p = subprocess.run(['git', '--git-dir', mirror, 'archive', '--format=tar', commit], stdout=f, stderr=subprocess.PIPE, timeout=300)
                if p.returncode != 0:
                    return True, f"git archive rc={p.returncode}: {p.stderr.decode(errors='replace')[-160:]}"
                f.seek(0)
                with tarfile.open(fileobj=f) as tf:
                    return True, self._apply_tar_stream(tf, c)[1]
        except Exception as e:  # noqa: BLE001
            return True, f'{type(e).__name__}: {e}'[:200]

    def sync_job_code(self, c):
        """Bring the code of a job into the workspace. Return an error or None.

        With a local Git mirror, that is the commit and then the uncommitted changes. The files packed for the job come last."""
        csig = self._code_sig(c)
        if not csig:
            return None
        gc, gd, cs = (str(c.get(k) or '').strip() for k in ('git_commit', 'git_diff_sha', 'code_sha'))
        with self._code_lock():
            mirror, head = bool(gc and self._find_git_mirror()), self._workspace_notes('HEAD')
            if mirror and self._code_is_ready(csig):         # unpacking a whole commit for every job would take too long
                found, err = True, None
            else:
                if os.path.exists(head):
                    os.unlink(head)
                found, err = self._sync_git_commit(gc, c) if gc else (False, None)
            if found and err:
                return err
            if not found and not cs:
                return f'cannot be restored: {err}, and the submission packed no files. Add --code PATHS'
            if mirror and gd and (err := self._sync_code(gd, c)):
                return 'git diff ' + err
            if cs and (err := self._sync_code(cs, c, str(c.get('place') or ''), c.get('code') or ())):
                return err
            if found:
                with open(head, 'w') as f:
                    f.write(csig)
            return None

    def _fetch_code(self, sha):
        """Return (bytes, error) of a snapshot, from the local cache or the Hub."""
        cache = self.path('code', sha + '.tgz')
        if os.path.exists(cache):
            with open(cache, 'rb') as f:
                data = f.read()
        else:
            # Retry transient transfer errors (up to 4 attempts with backoff) before reporting failure.
            data, last = None, None
            for wait in (0, 5, 15, 45):
                time.sleep(wait)
                try:
                    data = self.client.call('GET', '/v1/code/' + sha, timeout=300, raw=True)
                    break                                    # full payload received (sha mismatch is not retried)
                except Exception as e:  # noqa: BLE001     # retry transient network drops
                    last = f'{type(e).__name__}: {str(e)[:120]}'
            if data is None:
                return None, f'{last} after 4 tries'
        if hashlib.sha256(data).hexdigest() != sha:
            return None, 'sha256 mismatch'
        if os.path.exists(cache):
            os.utime(cache)
        else:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            with open(cache + '.tmp', 'wb') as f:
                f.write(data)
            os.replace(cache + '.tmp', cache)
            self._drop_old_snapshots()
        return data, None

    def _drop_old_snapshots(self):
        """Delete the snapshots that nothing here has used for three days. The Hub has those of its jobs. One with an `.applied` file
        is the record of a version up to 3.4.1."""
        for name in os.listdir(d := self.path('code')):
            path = os.path.join(d, name)
            with contextlib.suppress(OSError):
                if name.endswith('.tgz') and time.time() - os.stat(path).st_mtime > 3 * 86400 and not os.path.exists(path[:-4] + '.applied'):
                    os.unlink(path)

    def _snapshot_files(self, sha):
        """({path: (sha256, mode)}, error) of a packed snapshot. It stays in memory, because every start of a job compares it with the disk."""
        import io, tarfile
        known = self.__dict__.setdefault('_snapshots', {})
        if sha not in known:
            data, err = self._fetch_code(sha)
            if err:
                return {}, err
            with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tf:
                files = self._tar_files(tf)
            while len(known) > 15 or known and sum(map(len, known.values())) > 50_000:
                known.pop(next(iter(known)))
            known[sha] = files
        return known[sha], None

    def _sync_code(self, sha, c=None, place='', sent=()):
        """Fetch a packed snapshot and bring its files to `place`. Return an error or None."""
        import io, tarfile
        try:
            files, err = self._snapshot_files(sha)
            return err or self._apply(files, lambda: tarfile.open(fileobj=io.BytesIO(self._fetch_code(sha)[0]), mode='r:gz'), c, place, sent)[1]
        except Exception as e:  # noqa: BLE001
            return f'{type(e).__name__}: {e}'[:200]

    def _holds_snapshot(self, root, sha):
        """True if `root` has every file of the snapshot with the same content."""
        files, err = self._snapshot_files(sha) if sha else ({}, 'no snapshot')
        return not err and all(self._content_sha(os.path.join(root, name)) == want for name, (want, _) in files.items())


# ==============================================================================
# Section: runner.py (from x_sched/agent_src/runner.py)
# ==============================================================================

class RunnerMixin:
    """Job execution environment, resource grants, launch/reap lifecycle, and failure diagnosis."""

    def nice_prefix(self, j):
        """Run CPU-only jobs at lower priority so GPU training and data loaders get CPU first. Set cfg cpu_job_nice=0 to disable."""
        n = int(self.cfg.get('cpu_job_nice', 15))
        return ['nice', '-n', str(n)] if n and j.get('gpu') in (None, '') else []

    def local_env_dirs(self):
        """Ordered search directories for local fast-disk venv mirrors: local_env_dirs, local_env_dir, then <root>/local_envs."""
        raw = []
        v_list = self.cfg.get('local_env_dirs')
        if isinstance(v_list, str):
            raw.extend(x.strip() for x in v_list.split(',') if x.strip())
        elif isinstance(v_list, (list, tuple)):
            raw.extend(str(x).strip() for x in v_list if str(x).strip())
        if self.cfg.get('local_env_dir'):
            raw.append(str(self.cfg['local_env_dir']).strip())
        raw.append(self.path('local_envs'))
        out = []
        for d in raw:
            ep = os.path.expanduser(d)
            if ep and ep not in out:
                out.append(ep)
        return out

    def env_python(self, c):
        """Resolve env interpreter: prefer verified local mirror (local_env_dirs/<tag>/bin/python + .env_ok), else env_path or $XP_DATA/<tag>."""
        tag = str(c.get('env') or '').strip()
        want_sha = str(c.get('env_sha') or '').strip()
        if tag:
            for ld in self.local_env_dirs():
                ed = os.path.join(ld, tag)
                py = os.path.join(ed, 'bin', 'python')
                ok_f = os.path.join(ed, '.env_ok')
                if not (os.path.isfile(py) and os.access(py, os.X_OK) and os.path.isfile(ok_f)):
                    continue
                try:
                    with open(ok_f, encoding='utf-8', errors='replace') as _of:
                        ok_txt = _of.read(4096)
                except OSError:
                    continue
                if 'lock_sha256=' not in ok_txt:
                    continue
                if want_sha and f'lock_sha256={want_sha}' not in ok_txt:
                    continue
                return py
        data = (self.cfg.get('env') or {}).get('XP_DATA') or self.path('data')
        cands = []
        if c.get('env_path'):
            cands.append(os.path.join(c['env_path'].replace('${XP_DATA}', data).replace('$XP_DATA', data), 'bin', 'python'))
        if tag:
            cands.append(os.path.join(data, tag, 'bin', 'python'))
        return next((x for x in cands if os.path.isfile(x) and os.access(x, os.X_OK)), '')

    def stage(self, c):
        """Stage an artifact onto this host via rate-limited rsync (host:path) or local copy, verifying tree sha256 if provided."""
        aid = c['artifact']
        dst = os.path.join(os.path.expandvars(self.job_env({'name': 'stage', 'cpu': 1, 'gpu_gib': 0}).get('XP_DATA') or self.path('data')), aid)
        src, err = c['src'], ''
        try:
            if ':' in src.split('/')[0]:
                r = subprocess.run(['rsync', '-a', f'--bwlimit={c.get("bwlimit_kbps", 8000)}', src.rstrip('/') + ('/' if not src.endswith(('.gz', '.tar')) else ''), dst],
                                   capture_output=True, text=True)
                err = r.stderr[-300:] if r.returncode else ''
            elif os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
            if not err and c.get('sha256') and tree_sha256(dst) != c['sha256']:
                err = 'sha256 mismatch after transfer'
        except OSError as e:
            err = repr(e)[:300]
        with self.lock:
            self.stages[aid] = 'failed' if err else 'ok'
        self.emit('staged', artifact=aid, ok=not err, path=dst, error=err)

    def runtime_dir(self):
        # Write sitecustomize.py hook that enforces PyTorch memory fraction, thread limits, and VRAM sampling.
        d = self.path('runtime')
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, 'sitecustomize.py')
        if not os.path.exists(p) or open(p).read() != TORCH_STARTUP:
            with open(p + '.tmp', 'w') as f:
                f.write(TORCH_STARTUP)
            os.replace(p + '.tmp', p)
        return d

    def cpu_grant(self, c):
        """Compute elastic CPU grant above the declared --cpu floor up to cpu_burst_max (default 16),
        sharing half of currently idle cores while deducting bursts granted in the last 120s.
        Disables bursting when 1m load >= cpu_burst_load_max * cores (default 0.75) and splits per-card share when co-locating GPU jobs."""
        cfg, declared = self.cfg, float(c.get('cpu', 1) or 1)
        c_gids = set(_job_gpu_list(c))
        gpu = (c.get('gpu_gib') or 0) > 0 and bool(c_gids)
        if gpu:                                       # GPU jobs get at least gpu_cpu_min cores (default 4)
            declared = max(declared, float(cfg.get('gpu_cpu_min', 4)))
        if c.get('cpu_calibrated') or not cfg.get('cpu_burst', True) or cfg.get('exec_wrapper'):
            return declared                           # skip bursting when CPU was already calibrated by hub or disabled
        busy, cores = getattr(self, 'cpu_view', (None, None))
        if busy is None or not cores:
            return declared
        load1m = getattr(self, 'host_load1m', None)
        load_max = float(cfg.get('cpu_burst_load_max', 0.75))
        now = time.time()
        with self.lock:
            recent = sum(j.get('cpu_extra', 0) for j in self.jobs.values() if now - j.get('t0', 0) < 120)
            same_card = (1 + sum(1 for j in self.jobs.values() if c_gids & set(_job_gpu_list(j)))) if gpu else 1
        if load1m is not None and load_max > 0 and load1m >= cores * load_max:
            free = 0.0
        else:
            free_busy = cores * (1 - busy / 100.0)
            free_load = (cores - load1m) if load1m is not None else free_busy
            free = min(free_busy, free_load) - float(cfg.get('cpu_margin', 4)) - recent
        burst_max = float(cfg.get('cpu_burst_max', 16))
        ngpus = len(getattr(self, 'gpus', None) or {})
        if gpu and same_card > 1 and ngpus > 0:
            card_share = max(float(cfg.get('gpu_cpu_min', 4)), float(int(cores / ngpus / same_card)))
            burst_max = min(burst_max, card_share)
        cap = max(declared, burst_max)
        want = max(free * 0.5, min(float(cfg.get('gpu_cpu_normal', 8)), free)) if gpu else free * 0.5
        return float(int(min(cap, max(declared, want))))

    def _card_safe_cap(self, g_id):
        """Safe VRAM ceiling on one GPU for all agent jobs (after subtracting external peak, safety margin, and gpus_file cap)."""
        g = (getattr(self, 'gpus', None) or {}).get(str(g_id)) or {}
        total = float(g.get('total_gib', self.cfg.get('gpu_total_gib', 24.0)) or 24.0)
        cap_ov = self._pol('gpu_cap_gib', None)
        lim = min(float(g.get('limit_gib', total)), float(cap_ov)) if cap_ov is not None else float(g.get('limit_gib', total))
        margin = float(self._pol('gpu_margin_gib', 2.0))
        s = (getattr(self, 'gs', None) or {}).get(str(g_id))
        mine = [j for j in (getattr(self, 'jobs', None) or {}).values() if str(g_id) in _job_gpu_list(j)]
        if s:
            own = sum(max(j.get('vram_gib') or 0, j.get('gpu_gib') or 0) for j in mine)
            ext = s['ext'] if s.get('ext') is not None else max(s.get('ext_known') or 0.0, s['used'] - own)
            if self.cfg.get('slot_mode') == 'shared':
                ext = max(ext, self._share_ext_peak(str(g_id), None))
            lim = max(0.0, min(lim, total - ext - margin))
        if self.cfg.get('gpus_file'):
            listed = _read_json(self.cfg['gpus_file'], {}) or {}
            if str(g_id) in listed:
                lim = min(lim, float(listed[str(g_id)]))
        return lim, total, mine

    def vram_grant(self, c):
        """Dynamic transient VRAM burst cap: keeps XP_ALLOC_GIB at declared steady-state gib while allowing
        PyTorch memory fraction to absorb short spikes up to min(75% unreserved headroom, max(0.5*gib, min(8G, 0.25*total)))."""
        gib = float(c.get('gpu_gib') or 0.0)
        gids = _job_gpu_list(c)
        if gib <= 0 or not gids:
            return 0.0
        if c.get('vram_strict_cap') or self.cfg.get('vram_burst') is False:
            return gib
        caps = []
        for gid in gids:
            lim, total, mine = self._card_safe_cap(gid)
            other = sum(max(j.get('vram_gib') or 0, j.get('gpu_gib') or 0) for j in mine if j.get('attempt') != c.get('attempt'))
            avail_extra = max(0.0, (lim - other - gib) * 0.75)
            want_extra = max(gib * 0.5, min(8.0, 0.25 * total))
            caps.append(min(total, max(gib, min(lim, gib + min(want_extra, avail_extra)))))
        return round(min(caps), 2)

    def _write_vram_cap_file(self, name, cap_gib, total_gib):
        if not name or cap_gib <= 0 or total_gib <= 0:
            return
        try:
            mdir = self.path('memory', name)
            os.makedirs(mdir, exist_ok=True)
            p = os.path.join(mdir, '_cap.json')
            frac = round(min(1.0, cap_gib / total_gib), 4)
            with open(p + '.tmp', 'w') as f:
                json.dump(dict(frac=frac, cap_gib=round(cap_gib, 2), total_gib=round(total_gib, 2)), f)
            os.replace(p + '.tmp', p)
        except OSError:
            pass

    def _refresh_vram_caps(self):
        """Refresh per-job _cap.json files when co-located or external VRAM changes so runtime caps adjust smoothly."""
        if self.cfg.get('vram_burst') is False:
            return
        for j in list(self.jobs.values()):
            gib = float(j.get('gpu_gib') or 0.0)
            gids = _job_gpu_list(j)
            if gib <= 0 or not gids:
                continue
            gpus_map = getattr(self, 'gpus', None) or {}
            total = min(float((gpus_map.get(gid) or {}).get('total_gib', self.cfg.get('gpu_total_gib', 24.0)) or 24.0) for gid in gids)
            cap = self.vram_grant(j)
            if abs(cap - float(j.get('vram_cap_gib') or 0.0)) >= 0.25:
                j['vram_cap_gib'] = cap
                self._write_vram_cap_file(j.get('name'), cap, total)

    def job_environment(self, c):
        cfg, gib = self.cfg, c.get('gpu_gib', 0)
        cpu = c['cpu_granted'] = self.cpu_grant(c)
        env = dict(os.environ, **cfg.get('env', {}))
        env.update(cfg.get('env_by_line', {}).get(c.get('line', ''), {}))
        env.update(c.get('env_vars') or {})              # from `x-sched run --env`
        gpus_map = getattr(self, 'gpus', None) or {}
        gids = _job_gpu_list(c)
        gid0 = gids[0] if gids else ''
        total = (min((gpus_map.get(gi) or {}).get('total_gib', cfg.get('gpu_total_gib', 24.0)) for gi in gids)
                 if gids else cfg.get('gpu_total_gib', 24.0))
        cap_gib = c['vram_cap_gib'] = self.vram_grant(c) if (gib and gids) else float(gib or 0.0)
        frac_s = f'{min(1.0, cap_gib / total):.4f}' if (cap_gib and total) else '0.0000'
        if cap_gib > 0 and not cfg.get('exec_wrapper'):
            self._write_vram_cap_file(c.get('name'), cap_gib, total)
        cpu_s = str(int(cpu) if float(cpu).is_integer() else cpu)
        job_base = re.sub(r'-r\d+$', '', str(c['name'] or ''))
        cuda_vis = ','.join(gids)
        cwd = c.get('_dir') or self.work
        env.update(XP_MACHINE=cfg.get('job_machine', self.host), XP_WORK=cwd, PWD=cwd, XP_JOB=c['name'], XP_JOB_BASE=job_base, XP_CPU=cpu_s, XP_CPU_DECLARED=str(c.get('cpu', 1)), XP_GPU_GIB=str(gib),
                   XP_LOCAL_HOST=('127.0.0.2' if self._is_wsl_mirrored_loopback() else '127.0.0.1'),
                   XP_GPU_BURST_GIB=str(cap_gib), XP_GPU_FRACTION=frac_s, SM_GPU_FRACTION=frac_s, WIN_GPU_GIB=str(gib),
                   CUDA_VISIBLE_DEVICES=cuda_vis,
                   JOB_PROGRESS=self.path('progress', c['name'] + '.json'), XP_PEAK_FILE=self.path('peaks', c['name'] + '.peak.json'),
                   XP_MEMORY_DIR=self.path('memory', c['name']), XK_CHECKPOINT_FILE=self.path('checkpoints', c['name'] + '.json'),
                   XK_TASK=c.get('task', c['name']), XK_ATTEMPT=c.get('attempt', ''),
                   XK_GIT_COMMIT=str(c.get('git_commit') or ''), XK_GIT_DIFF_SHA=str(c.get('git_diff_sha') or ''))
        if len(gids) >= 2:
            env['XP_GPUS'] = str(len(gids))
            env['XP_GPU_INDICES'] = cuda_vis
            env['MASTER_ADDR'] = str(cfg.get('master_addr') or '127.0.0.1')
            env['MASTER_PORT'] = str(c.get('master_port') or cfg.get('master_port') or _pick_master_port())
        elif gids:
            env['XP_GPUS'] = '1'
            env['XP_GPU_INDICES'] = cuda_vis
        # Cap BLAS/OpenMP/NumExpr/tokenizer thread pools and use passive OMP waiting to prevent thread oversubscription.
        for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NUM_THREADS',
                  'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
            env.setdefault(k, cpu_s)
        env.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
        env.setdefault('TOKENIZERS_PARALLELISM', 'false')
        # Avoid cold-start recompilation on slow shared filesystems by clearing PYTHONDONTWRITEBYTECODE
        # and directing .pyc cache to a user-private local tmp dir (mode 0700). Opt out via keep_no_bytecode / XK_KEEP_NO_BYTECODE=1.
        if not cfg.get('keep_no_bytecode') and env.get('XK_KEEP_NO_BYTECODE') != '1':
            env.pop('PYTHONDONTWRITEBYTECODE', None)
            if not env.get('PYTHONPYCACHEPREFIX'):
                pc = os.path.join(cfg.get('local_tmp') or '/tmp', f'xk-pycache-{os.getuid()}')
                try:
                    os.makedirs(pc, mode=0o700, exist_ok=True)
                    env['PYTHONPYCACHEPREFIX'] = pc
                except OSError:
                    pass
        env.update(XP_ALLOC_GIB=str(gib), XP_ATTEMPT_ID=c.get('attempt', ''),
                   XP_CARD_TIER=self.gpus.get(gid0, {}).get('tier', ''))      # legacy job env contract
        if c.get('xp_py'):                    # resolved interpreter for requested env tag
            env['XP_PY'] = c['xp_py']
            # Prepend the env's bin/ to PATH (without dereferencing symlinks) so env CLI tools like ninja/nvcc resolve first.
            b = os.path.dirname(c['xp_py'])
            env['PATH'] = b + os.pathsep + env.get('PATH', '') if env.get('PATH') else b
            env['VIRTUAL_ENV'] = os.path.dirname(b)
        local_bin = os.path.expanduser('~/.local/bin')
        if os.path.isdir(local_bin) and local_bin not in env.get('PATH', '').split(os.pathsep):
            env['PATH'] = env['PATH'] + os.pathsep + local_bin if env.get('PATH') else local_bin
        if self._forbid_bwrap_netns() and not cfg.get('exec_wrapper'):
            try:
                gb = self._ensure_bwrap_netns_guard()
                if gb and gb not in env.get('PATH', '').split(os.pathsep):
                    env['PATH'] = gb + os.pathsep + env.get('PATH', '') if env.get('PATH') else gb
            except OSError:
                pass
        xp_data = os.path.expandvars(str(env.get('XP_DATA') or self.path('data')))
        raw_sp = dict(c.get('stage_paths') or {})
        for aid in c.get('wait_stage') or ():
            if isinstance(aid, str) and aid and not aid.startswith('code:') and aid not in raw_sp:
                raw_sp[aid] = os.path.join(xp_data, aid)
        if raw_sp:
            resolved_sp = {}
            for aid, raw_dst in sorted(raw_sp.items()):
                if not aid or not raw_dst:
                    continue
                dst = os.path.expanduser(str(raw_dst).replace('${XP_DATA}', xp_data).replace('$XP_DATA', xp_data))
                resolved_sp[str(aid)] = dst
                san = re.sub(r'[^A-Za-z0-9]+', '_', str(aid)).strip('_').upper()
                if san:
                    env[f'XK_STAGE_{san}'] = dst
            if resolved_sp:
                env['XK_STAGE_PATHS'] = json.dumps(resolved_sp, ensure_ascii=False, sort_keys=True)
        rt = self.runtime_dir()
        pp = [rt] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else [])
        pp += [cwd] if cwd not in pp else []         # packages in the job's directory, not those of another project
        env['PYTHONPATH'] = os.pathsep.join(pp)
        return env
    job_env = job_environment

    def _use_submitted_env(self, env, c):
        """Put the virtual or conda environment that was active at submission first on PATH."""
        if not c.get('venv') or c.get('xp_py') or self.cfg.get('exec_wrapper'):
            return
        for p in c['venv']:                              # absolute, ~/..., or relative to the job's directory
            p = os.path.normpath(os.path.join(c.get('_dir') or self.work, os.path.expanduser(p)))
            if os.access(os.path.join(p, 'bin', 'python'), os.X_OK):
                for k in ('VIRTUAL_ENV', 'CONDA_PREFIX', 'CONDA_DEFAULT_ENV', 'PYTHONHOME'):
                    env.pop(k, None)
                env['PATH'] = os.path.join(p, 'bin') + os.pathsep + env.get('PATH', '')
                if os.path.isdir(os.path.join(p, 'conda-meta')):
                    env.update(CONDA_PREFIX=p, CONDA_DEFAULT_ENV='base' if os.path.isdir(os.path.join(p, 'condabin')) else os.path.basename(p))
                else:
                    env['VIRTUAL_ENV'] = p
                return
        self._note(c, f"{self.host} does not have the environment that was active when this job was submitted ({c['venv'][0]}). "
                      'The job uses the default PATH of this node.')

    def _checkpoint_identity(self, job):
        """Check a task-private regular file without reading GBs under the agent lock."""
        import stat
        rel, = job['checkpoint_files']
        root = os.path.realpath(job.get('cwd') or self.work)
        path = os.path.join(root, rel)
        if (not rel or rel.startswith(('~', '/')) or '\\' in rel or '..' in rel.split('/')
                or os.path.realpath(path) != path or os.path.commonpath((root, path)) != root):
            raise ValueError('unsafe checkpoint path')
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return path, None
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or not os.access(path, os.R_OK):
            raise ValueError('checkpoint must be a readable private regular file')
        return path, [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]

    def request_yield(self, c):
        """Publish a single cooperative request. Never signal a PID or arm term_at."""
        j = self.jobs.get(c['attempt'])
        if (not j or not j.get('yield_id') or j['yield_id'] != c.get('token')
                or 'yield_before' in j or j.get('term_at') or j.get('draining')):
            return
        gpu = str(j['gpu'])
        s = (self.gs or {}).get(gpu) or {}
        if not ((s.get('ext') or 0) > 0 and s['used'] > self.gpus[gpu]['total_gib'] * c['fraction']):
            self.emit('yield_declined', attempt=j['attempt'], token=j['yield_id'], reason='GPU pressure cleared')
            return
        try:
            _, before = self._checkpoint_identity(j)
            j['yield_before'] = before
            # Persist the baseline before exposing the marker to a fast writer.
            if not self.save_job(j) or not self._persist_json(j['yield_file'], dict(attempt=j['attempt']), 'yield'):
                raise OSError('cannot persist yield request')
        except (OSError, ValueError) as exc:
            j.pop('yield_before', None)
            token = j.pop('yield_id')  # Do not retry a bad path or a failed request write in a loop.
            self.save_job(j)
            self.emit('yield_declined', attempt=j['attempt'], token=token, reason=str(exc))

    def _yield_proof(self, j):
        """Only a new, nonempty atomic replacement after the request can resume."""
        try:
            _, stamp = self._checkpoint_identity(j)
            before = j['yield_before']
            if (stamp and stamp[2] > 0 and (not before or stamp[:2] != before[:2])
                    and stamp[3] >= os.stat(j['yield_file']).st_mtime_ns):
                return dict(host=self.host, attempt=j['attempt'], token=j['yield_id'],
                            path=j['checkpoint_files'][0], stamp=stamp)
        except (OSError, ValueError):
            pass
        return None

    def _preflight_vram_check(self, c):
        """Validate dispatch VRAM against live slot free memory using standalone _preflight_vram_fits."""
        if self.cfg.get('exec_wrapper') or self.cfg.get('vram_preflight') is False:
            return True, float(c.get('gpu_gib') or 0.0), 'preflight_skipped'
        gids = _job_gpu_list(c)
        disp_gib = float(c.get('gpu_gib') or 0.0)
        decl_gib = float(c.get('declared_gpu_gib', disp_gib) or 0.0)
        if not gids or (disp_gib <= 0.0 and decl_gib <= 0.0):
            return True, 0.0, 'cpu_or_zero_vram'
        gpus_map = getattr(self, 'gpus', None) or {}
        gs_map = getattr(self, 'gs', None) or {}
        frees = []
        for gid in gids:
            g = gpus_map.get(gid)
            s = gs_map.get(gid)
            if not isinstance(g, dict) or not isinstance(s, dict):
                continue
            total = float(g.get('total_gib') or 0.0)
            if total <= 0.0 or s.get('used') is None:
                continue
            lim = float(g.get('limit_gib') or 0.0)
            cap = min(total, lim) if lim > 0.0 else total
            frees.append(max(0.0, cap - float(s.get('used') or 0.0)))
        slot_free = min(frees) if frees else None
        raw_margin = self._pol('gpu_margin_gib', None) if hasattr(self, '_pol') else (self.cfg or {}).get('gpu_margin_gib')
        margin = 1.0 if raw_margin is None else max(0.0, float(raw_margin))
        return _preflight_vram_fits(disp_gib, decl_gib, slot_free, safety_margin_gib=margin)

    def launch(self, c):
        """Start a job. If that fails, tell the Hub, which would otherwise count the job as running forever."""
        aid, cwd = c['attempt'], c.get('_dir') or self.work
        try:
            self._launch(c)
        except Exception as e:  # noqa: BLE001 - for example the directory was moved, or its disk is gone
            if (self.jobs.get(aid) or {}).get('pid'):
                raise
            self.jobs.pop(aid, None)
            why = f'cannot start the job: {type(e).__name__}: {str(e)[:160]}' if os.path.isdir(cwd) else f'workdir missing on host: {cwd}'
            self.emit('exit', attempt=aid, rc=None, reason='lost: ' + why)

    def _launch(self, c):
        aid, now = c['attempt'], time.time()
        fits, _, vram_why = self._preflight_vram_check(c)
        if not fits:
            if c.get('id'):
                self.acks.add(c['id'])
            self.emit('exit', attempt=aid, rc=None, reason=f'lost: vram preflight rejected ({vram_why})')
            return
        env, cwd = self.job_environment(c), c.get('_dir') or self.work
        self._use_submitted_env(env, c)
        script_text = c['script']
        aliases = c.get('path_aliases') or {}
        if aliases and env.get('XK_STAGE_PATHS') and not self.cfg.get('exec_wrapper'):
            try:
                sp_map = json.loads(env['XK_STAGE_PATHS'])
            except ValueError:
                sp_map = {}
            for phys, art_id in sorted(aliases.items(), key=lambda kv: -len(kv[0])):
                dst = sp_map.get(art_id)
                if phys and dst and dst != phys and not os.path.exists(phys) and phys in script_text:
                    script_text = re.sub(
                        r'(?<![A-Za-z0-9_.\-/])' + re.escape(phys) + r'(?=$|[\s"\'/,:;)\]}])',
                        lambda _, d=dst: d,
                        script_text,
                    )
        sp = self.path('scripts', aid + '.sh')
        with open(sp, 'w') as f:
            f.write(script_text)
        if self.cfg.get('exec_wrapper'):
            # Remote-exec host (e.g. Colab): run local wrapper that ships script/inputs and fetches outputs.
            if c.get('array'):
                self.emit('exit', attempt=aid, rc=2, reason='array tasks are not supported on remote-exec host')
                return
            env['XK_NEEDS_FILES'] = json.dumps(sorted(set(c.get('needs_files') or []) | set(c.get('code') or [])))
            env['XK_DRIVE_INPUTS'] = ','.join(c.get('drive_inputs') or [])
            env['XK_EST_S'] = str(c.get('est_s') or '')
            env['XK_JOB_ENV'] = json.dumps(c.get('env_vars') or {})
            shim = self.path('scripts', aid + '.wrap.sh')
            with open(shim, 'w') as f:
                f.write('exec ' + ' '.join(shlex.quote(str(x)) for x in self.cfg['exec_wrapper']) + ' ' + shlex.quote(sp) + '\n')
            sp = shim
        j_gids = _job_gpu_list(c)
        j = dict(attempt=aid, task=c['task'], name=c['name'], t0=now, gpu=c.get('gpu'), gpus=j_gids, gpu_gib=c.get('gpu_gib', 0), cpu=c.get('cpu', 1),
                 line=c.get('line', ''), array=c.get('array', False), proto=c.get('item_proto', 'env'), resumable=c.get('resumable'),
                 filler=c.get('filler'), checkpoint_files=c.get('checkpoint_files') or [], script=sp, rcpt={}, cwd=cwd, code=self._code_sig(c), _cmd=c,
                 cpu_granted=c.get('cpu_granted'), cpu_extra=max(0.0, float(c.get('cpu_granted') or 0) - float(c.get('cpu', 1) or 1)))
        resume = c.get('resume_checkpoint')
        if c.get('elastic_yield') or resume:
            try:
                if (not j['resumable'] or j['array'] or len(j_gids) != 1 or self.cfg.get('exec_wrapper')):
                    raise ValueError('requires a local resumable single-GPU job')
                path, stamp = self._checkpoint_identity(j)
                if resume and (resume.get('host') != self.host or resume.get('path') != j['checkpoint_files'][0]
                               or not stamp or stamp != resume.get('stamp')):
                    raise ValueError('checkpoint missing or changed')
            except (OSError, ValueError) as exc:
                self.emit('exit', attempt=aid, rc=1, reason=f'elastic checkpoint rejected: {exc}')
                return
            j['yield_id'] = uuid.uuid4().hex
            j['yield_file'] = self.path('running', j['yield_id'] + '.yield')
            env.update(XK_YIELD_FILE=j['yield_file'], XK_RESUME_FROM=path if resume else '')
        self.jobs[aid] = j
        try:
            with open(self.path('logs', c['name'] + '.log'), 'a') as log:
                if not j['array']:
                    j['log_at'] = log.seek(0, 2)         # what comes before is from earlier runs, or from an earlier job of this name
                    if j['log_at']:
                        log.write(f"[x-sched] {c['name']} starts again at {time.strftime('%Y-%m-%d %H:%M:%S')}. The lines above are from an earlier run.\n")
                log.writelines(f'[x-sched] {note}\n' for note in c.get('_notes') or ())
        except OSError:
            pass
        if j['array']:
            j['_drain'] = threading.Event()
            threading.Thread(target=self.worker, args=(j, env), daemon=True).start()
            while 'pid' not in j and not j.get('ended'):
                time.sleep(0.005)
        else:
            rcf = self.path('running', aid + '.rc')
            try:
                with open(self.path('logs', c['name'] + '.log'), 'ab') as log:
                    p = subprocess.Popen(self.nice_prefix(j) + ['bash', '-c', WRAP, sp, rcf], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            except OSError as e:
                now_e = time.time()
                prev = getattr(self, '_disk_write_err', None)
                since = float(prev.get('since') or now_e) if isinstance(prev, dict) else now_e
                self._disk_write_err = dict(since=round(since, 1), ts=round(now_e, 1), label='job_log', errno=getattr(e, 'errno', None), err=str(e)[:180])
                p = subprocess.Popen(self.nice_prefix(j) + ['bash', '-c', WRAP, sp, rcf], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            self.procs[aid], j['pid'], j['rcf'] = p, p.pid, rcf
            self._record_job_start_ticks(j, p.pid)
            self.watch_exit(p)
        self.save_job(j)
        self.emit('started', attempt=aid, pid=j.get('pid'), ts=now, cwd=cwd, **({'notes': c['_notes']} if c.get('_notes') else {}))

    def watch_exit(self, p):
        """Wake monitor immediately when a job exits (reaping still happens in monitor).
        One lightweight blocking wait() thread per active job."""
        def w():
            try:
                p.wait()
            except Exception:  # noqa: BLE001 — fall back to periodic sample_s polling on wait failure
                pass
            self.wake.set()
        threading.Thread(target=w, daemon=True).start()

    # ------------------------------------------------------------ TaskArray worker: persistent item puller
    def lease(self, j):
        while not j.get('draining') and not j.get('term_at'):
            try:
                r = self.client.call('GET', f"/v1/items/{j['task']}?worker={j['attempt']}", timeout=15)
                return r.get('item')
            except Exception:  # noqa: BLE001 — do not lease new items while disconnected; wait to reconnect
                time.sleep(1.0)
        return None

    def report_item(self, j, i, rc, elapsed):
        try:
            self.client.call('POST', f"/v1/items/{j['task']}/{i}", dict(worker=j['attempt'], rc=rc, elapsed=elapsed), timeout=15)
        except Exception:  # noqa: BLE001
            self.emit('item', task=j['task'], i=i, worker=j['attempt'], rc=rc, elapsed=elapsed)

    def worker(self, j, env):
        """stdin protocol: write item index per line, read '<item> <rc>' from $XK_ACK_FD while keeping worker alive.
        env protocol (legacy): invoke script once per item with XK_ITEM=<item>."""
        log = open(self.path('logs', j['name'] + '.log'), 'ab')
        rc = 0

        def ended(i, rc_i, t0):
            if rc_i:
                how = f'ended with exit code {rc_i}{self._signal_label(rc_i)}' if rc_i != -1 else 'did not finish, because its worker stopped'
                log.write(f'[x-sched] Item {i} {how}.\n'.encode())
                log.flush()
            self.report_item(j, i, rc_i, time.time() - t0)
        try:
            if j['proto'] == 'stdin':
                r_fd, w_fd = os.pipe()
                env = dict(env, XK_ACK_FD=str(w_fd), XK_ITEM_PROTO='stdin')
                p = subprocess.Popen(self.nice_prefix(j) + ['bash', '-c', WRAP_ARRAY, j['script']], cwd=j['cwd'], env=env, stdin=subprocess.PIPE,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(w_fd,), text=True)
                os.close(w_fd)
                acks = os.fdopen(r_fd)
                self.procs[j['attempt']], j['pid'] = p, p.pid
                self._record_job_start_ticks(j, p.pid)
                while p.poll() is None:
                    i = self.lease(j)
                    if i is None:
                        break
                    t0 = j['item_t0'] = time.time()
                    try:
                        p.stdin.write(f'{i}\n')
                        p.stdin.flush()
                    except (BrokenPipeError, OSError):
                        ended(i, -1, t0)
                        break
                    line = acks.readline().split()
                    if not line:
                        ended(i, -1, t0)
                        break
                    ended(i, int(line[1]) if len(line) > 1 else 0, t0)
                try:
                    p.stdin.close()
                except OSError:
                    pass
                rc = p.wait()
                acks.close()
            else:
                j['pid'] = None
                while True:
                    i = self.lease(j)
                    if i is None:
                        break
                    p = self._start_item(j, dict(env, XK_ITEM=str(i)), log)
                    if p is None:                            # stopped in the meantime: the Hub gives the item to another worker
                        break
                    t0 = j['item_t0']
                    self.procs[j['attempt']], j['pid'] = p, p.pid
                    self._record_job_start_ticks(j, p.pid)
                    rc_i = p.wait()
                    ended(i, rc_i if rc_i >= 0 else 128 - rc_i, t0)      # as a shell would count a signal
                    if j.get('term_at'):
                        break
        finally:
            log.close()
            with self.lock:
                j['ended'] = True
                self.finish(j, rc, 'drained' if j.get('draining') else '')

    def _start_item(self, j, env, log):
        """Start the script of an array for one item, with the code of the array: another job may have replaced it since the last item."""
        def start(cwd, err):
            if err:
                log.write(f'[x-sched] {err}\n'.encode())
                log.flush()
            j['item_t0'] = time.time()
            return subprocess.Popen(self.nice_prefix(j) + ['bash', '-c', 'exit 1' if err else WRAP_ARRAY, j['script']], cwd=cwd or j['cwd'], env=env,
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        if j['cwd'] != self._project_dir(j['_cmd']):         # it runs in place, where nothing is ever unpacked
            return start(j['cwd'], None)
        return self._with_code(dict(j['_cmd'], in_workspace=True, rerun=True), start, lambda: not (j.get('term_at') or j.get('draining')))

    RUN_LOG_RE = re.compile(r'Review (\S+)/run\.json and stdout-stderr\.log')

    def run_log_tail(self, tail, nbytes=65536):
        """Follow 'Review <run_dir>/run.json and stdout-stderr.log' pointers in wrapper logs to read the underlying traceback tail."""
        for m in reversed(list(self.RUN_LOG_RE.finditer(tail))):
            try:
                with open(os.path.join(m.group(1), 'stdout-stderr.log'), 'rb') as f:
                    f.seek(0, 2); f.seek(max(0, f.tell() - nbytes))
                    return f.read().decode(errors='replace')
            except OSError:
                continue
        return ''

    def job_log_tail(self, j, nbytes=65536):
        """The end of what this run has written to its log."""
        try:
            with open(self.path('logs', j['name'] + '.log'), 'rb') as f:
                size, begin = f.seek(0, 2), j.get('log_at') or 0
                f.seek(max(0, size - nbytes, begin if begin <= size else 0))
                tail = f.read().decode(errors='replace')
        except (OSError, KeyError):
            return ''
        return tail + '\n' + self.run_log_tail(tail, nbytes)

    def gpu_oom_line(self, j, nbytes=65536):
        """On non-zero exit, scan job and referenced run log tails for GPU OOM patterns (CUDA OOM / KV cache) and return the matching line."""
        tail = self.job_log_tail(j, nbytes)
        for ln in reversed(tail.splitlines()):
            if GPU_OOM_RE.search(ln):
                return ln.strip()[:160]
        return ''

    def import_err_line(self, j, nbytes=65536, last=40):
        """On non-zero exit, return the last ModuleNotFoundError/ImportError line within the final `last` non-empty log lines, else ''."""
        tail = self.job_log_tail(j, nbytes)
        for ln in reversed([x for x in tail.splitlines() if x.strip()][-last:]):
            if IMPORT_ERR_RE.search(ln):
                return ln.strip()[:160]
        return ''

    def missing_file_err_line(self, j, nbytes=65536, last=40):
        """On non-zero exit, detect workspace-relative FileNotFoundError lines in the log tail (excluding data blobs) and return '<relpath> | <line>'."""
        tail = self.job_log_tail(j, nbytes)
        work_abs = os.path.abspath(getattr(self, 'work', '') or '')
        work_real = os.path.realpath(work_abs) if work_abs else ''
        for ln in reversed([x for x in tail.splitlines() if x.strip()][-last:]):
            if not FILE_NOT_FOUND_RE.search(ln):
                continue
            m = _FNF_PATH_RE.search(ln)
            if not m:
                continue
            raw_p = m.group(1).strip()
            if not raw_p:
                continue
            rel = ''
            if not os.path.isabs(raw_p):
                norm = os.path.normpath(raw_p).replace('\\', '/').lstrip('./')
                if norm and not norm.startswith('../'):
                    rel = norm
            else:
                for base in (work_abs, work_real):
                    if base and raw_p.startswith(base.rstrip('/') + '/'):
                        rel = raw_p[len(base.rstrip('/')) + 1:].lstrip('/')
                        break
                if not rel:
                    m_ws = re.search(r'(?:^|/)((?:topics|projects|experiments|src|proposal|configs)/[^\s\'"]+)', raw_p)
                    if m_ws:
                        rel = m_ws.group(1)
            if not rel or _CODE_MISSING_BLOB_RE.search(rel):
                continue
            return f'{rel} | {ln.strip()[:120]}'[:180]
        return ''

    OOM_ALLOWED_RE = re.compile(r'([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)\s+(?:is\s+)?allowed', re.I)
    OOM_FREE_RE = re.compile(r'of which\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)\s+is\s+free', re.I)
    OOM_TOTAL_RE = re.compile(r'total capacity of\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)', re.I)
    OOM_SELF_INUSE_RE = re.compile(r'(?:this process has\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)|([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)\s+allocated\s+by\s+PyTorch)', re.I)
    OOM_OTHER_PROC_RE = re.compile(r'Process\s+(\d+)\s+has\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)\s+memory\s+in\s+use', re.I)
    OOM_INUSE_RE = re.compile(r'([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)\s+(?:memory\s+in\s+use|allocated\s+by\s+PyTorch)', re.I)

    @staticmethod
    def _to_gib(val_s, unit):
        v = float(val_s)
        return v / 1024.0 if str(unit).lower() == 'mib' else v

    def classify_gpu_oom(self, j, ln, peak_gib=0.0):
        """Distinguish CO_LOCATION_OOM (shared card contention), OOM_QUOTA (memory fraction cap), and OOM_PHYSICAL."""
        cap = float(j.get('gpu_gib') or 0.0)
        gpus = getattr(self, 'gpus', None) or {}
        total = float((gpus.get(str(j.get('gpu'))) or {}).get('total_gib') or 0.0)
        m_allow = self.OOM_ALLOWED_RE.search(ln or '')
        m_free = self.OOM_FREE_RE.search(ln or '')
        m_total = self.OOM_TOTAL_RE.search(ln or '')
        m_self = self.OOM_SELF_INUSE_RE.search(ln or '')
        allowed_gib = self._to_gib(*m_allow.groups()) if m_allow else 0.0
        free_gib = self._to_gib(*m_free.groups()) if m_free else 0.0
        parsed_total = self._to_gib(*m_total.groups()) if m_total else 0.0
        card_total = total or parsed_total
        my_pid = int(j.get('pid') or -1)
        other_proc_gib = 0.0
        for m_op in self.OOM_OTHER_PROC_RE.finditer(ln or ''):
            if int(m_op.group(1)) != my_pid:
                other_proc_gib += self._to_gib(m_op.group(2), m_op.group(3))
        used_gib = float(peak_gib or 0.0)
        if used_gib <= 0 and m_self:
            used_gib = self._to_gib(m_self.group(1) or m_self.group(3), m_self.group(2) or m_self.group(4))
        elif used_gib <= 0 and other_proc_gib <= 0:
            m_inuse = self.OOM_INUSE_RE.search(ln or '')
            if m_inuse:
                used_gib = self._to_gib(*m_inuse.groups())
        if not m_allow and cap > 0 and used_gib < 0.85 * cap:
            my_gids = set(_job_gpu_list(j))
            aid = j.get('attempt')
            peer_jobs = [
                oid for oid, oj in (getattr(self, 'jobs', None) or {}).items()
                if oid != aid and (my_gids & set(_job_gpu_list(oj))) and not oj.get('term_at')
            ]
            other_gib = max(other_proc_gib, max(0.0, card_total - used_gib - free_gib) if (card_total > 0 and m_free) else 0.0)
            card_crammed = bool(m_free) and free_gib < 4.0 and (
                (card_total > 0 and other_gib >= max(4.0, 0.20 * card_total)) or other_proc_gib >= 4.0
            )
            if peer_jobs or card_crammed:
                if other_gib >= 1.0:
                    return f'CO_LOCATION_OOM({used_gib:.1f}G/{cap:g}G,other={other_gib:.1f}G)'
                return f'CO_LOCATION_OOM({used_gib:.1f}G/{cap:g}G)'
        is_quota = False
        if m_allow and (card_total <= 0 or allowed_gib < 0.95 * card_total):
            is_quota = True
        elif 0 < cap < 0.95 * card_total and (free_gib >= 1.0 or (0 < used_gib < 0.90 * card_total)):
            is_quota = True
        is_weights_cap = bool(re.search(r'No available memory for the cache blocks|larger than the available KV cache memory', ln or '', re.I))
        w_sfx = ',weights_exceed_cap' if is_weights_cap else ''
        if is_quota or (is_weights_cap and cap > 0 and (card_total <= 0 or cap < 0.95 * card_total)):
            lim = allowed_gib or cap
            if used_gib > 0 and lim > 0:
                return f'OOM_QUOTA({used_gib:.1f}G/{lim:g}G{w_sfx})'
            if lim > 0:
                return f'OOM_QUOTA(cap={lim:g}G{w_sfx})'
            return f'OOM_QUOTA({w_sfx.lstrip(",")})' if w_sfx else 'OOM_QUOTA'
        phys = card_total or cap
        if used_gib > 0 and phys > 0:
            return f'OOM_PHYSICAL({used_gib:.1f}G/{phys:g}G{w_sfx})'
        if phys > 0:
            return f'OOM_PHYSICAL(phys={phys:g}G{w_sfx})'
        return f'OOM_PHYSICAL({w_sfx.lstrip(",")})' if w_sfx else 'OOM_PHYSICAL'

    @staticmethod
    def _signal_label(rc):
        if not isinstance(rc, int) or rc <= 128 or rc > 192:
            return ''
        sig_num = rc - 128
        try:
            return f' ({signal.Signals(sig_num).name})'
        except ValueError:
            return f' (SIG{sig_num})'

    def retain_failure_log(self, j, rc, reason=''):
        """Persist a compact failure summary (rc, signal, last 50 log lines) on every non-zero exit."""
        aid = str(j.get('attempt') or 'unknown')
        name = str(j.get('name') or aid)
        sig_s = self._signal_label(rc)
        tail = ''
        try:
            tail = self.job_log_tail(j, nbytes=16384)
        except Exception:  # noqa: BLE001
            tail = ''
        non_empty = [ln.rstrip() for ln in tail.splitlines() if ln.strip()]
        last_50 = non_empty[-50:]
        own = [ln for ln in last_50 if not ln.startswith('[x-sched] ')]      # what x-sched says about the start is not why the job failed
        meaningful = [
            ln for ln in own
            if not re.match(r'\[colab\] \S+ \{"', ln.lstrip())  # bridge timing record: "[colab] <label> {json}"
        ] or own
        last_line = re.sub(r'^\S+/scripts/\S+: line \d+: ', '', meaningful[-1].strip()) if meaningful else ''      # bash puts the path of our script first
        tail_excerpt = '\n'.join(meaningful[-12:])[-1200:]
        elapsed = round(max(0.0, time.time() - float(j.get('t0') or time.time())), 1)
        src_log = ''
        try:
            src_log = self.path('logs', name + '.log')
        except Exception:  # noqa: BLE001
            src_log = ''
        body = (
            f"attempt: {aid}\n"
            f"task: {name}\n"
            f"host: {getattr(self, 'host', '')}\n"
            f"rc: {rc}{sig_s}\n"
            f"elapsed_s: {elapsed}\n"
            f"reason: {reason}\n"
            f"source_log: {src_log}\n"
            f"--- last {len(last_50)} lines ---\n"
            + '\n'.join(last_50) + '\n'
        )
        safe_aid = re.sub(r'[^A-Za-z0-9._~-]+', '_', aid)
        saved_path = ''
        targets = []
        try:
            targets.append(self.path('failed_logs', safe_aid + '.txt'))
        except Exception:  # noqa: BLE001
            pass
        work = getattr(self, 'work', '') or ''
        if work and os.path.isdir(work) and j.get('cwd', work) == work:      # keep other project directories clean
            targets.append(os.path.join(work, '.xk_failed_logs', safe_aid + '.txt'))
        for tp in targets:
            try:
                os.makedirs(os.path.dirname(tp), exist_ok=True)
                with open(tp, 'w', encoding='utf-8') as fh:
                    fh.write(body[:4096])
                if not saved_path:
                    saved_path = tp
            except OSError:
                continue
        return saved_path, tail_excerpt, last_line, sig_s

    @staticmethod
    def _record_job_start_ticks(j, pid, proc='/proc'):
        st = _proc_stat_fields(pid, proc) if pid and os.path.isdir(proc) else None
        if st is not None:
            j['pid_start_ticks'] = int(st[3])

    @staticmethod
    def _remember_job_desc(j, pid, proc='/proc'):
        if not j or not pid or int(pid) == int(j.get('pid') or 0) or int(pid) == os.getpid():
            return
        st = _proc_stat_fields(pid, proc) if os.path.isdir(proc) else None
        if st is None:
            return
        desc = j.setdefault('desc_pids', {})
        if not isinstance(desc, dict):
            desc = {}
            j['desc_pids'] = desc
        if len(desc) >= 256 and str(int(pid)) not in desc:
            return
        desc[str(int(pid))] = int(st[3])

    def _resolve_job_pid(self, pid, own, proc='/proc'):
        want = {int(x) for x in (own or ()) if isinstance(x, int) and x > 0}
        pg = job_group(pid, want, proc=proc)
        if pg in want:
            j = next((x for x in self.jobs.values() if x.get('pid') == pg), None)
            if j is not None and os.path.isdir(proc):
                st = _proc_stat_fields(pid, proc)
                if st is not None and st[1] != pg:
                    self._remember_job_desc(j, pid, proc=proc)
            return pg
        if os.path.isdir(proc) and want:
            st = _proc_stat_fields(pid, proc)
            if st is not None and _proc_uid(pid, proc) == os.getuid():
                spid, cur_ticks = str(int(pid)), int(st[3])
                for j in self.jobs.values():
                    jpid = j.get('pid')
                    if jpid not in want:
                        continue
                    desc = j.get('desc_pids')
                    if isinstance(desc, dict) and desc.get(spid) == cur_ticks:
                        return jpid
                owner = (self.path('checkpoints') + os.sep) if getattr(self, 'root', None) else None
                if owner is not None:
                    aid = _proc_attempt_env(pid, proc=proc, owner=owner)
                    if aid:
                        j = self.jobs.get(aid)
                        if j is not None and j.get('pid') in want:
                            rt = j.get('pid_start_ticks')
                            if rt is None or cur_ticks >= int(rt):
                                self._remember_job_desc(j, pid, proc=proc)
                                return j['pid']
        return pg

    def _signal_job(self, j, sig, proc='/proc'):
        root_pid = j.get('pid')
        if not root_pid:
            return
        my_uid = os.getuid()
        me = os.getpid()
        try:
            my_pgrp = os.getpgrp()
        except OSError:
            my_pgrp = -1
        other_live = {
            int(x['pid']) for x in self.jobs.values()
            if x is not j and isinstance(x.get('pid'), int) and x.get('pid') > 0
        }
        tree = collect_job_descendants(
            root_pid, proc=proc, uid=my_uid, tracked=j.get('desc_pids'),
            root_start_ticks=j.get('pid_start_ticks'), exclude_pids=other_live,
        )
        for dpid, (_, _, dticks) in tree.items():
            if dpid != root_pid:
                self._remember_job_desc(j, dpid, proc=proc)
        root_i = int(root_pid) if isinstance(root_pid, int) else 0
        root_ok = False
        if root_i > 1 and root_i != me and root_i != my_pgrp and root_i not in other_live:
            if os.path.isdir(proc):
                rst = _proc_stat_fields(root_i, proc)
                if rst is not None:
                    ruid = _proc_uid(root_i, proc)
                    exp_rt = j.get('pid_start_ticks')
                    root_ok = (ruid == my_uid) and (exp_rt is None or rst[3] == int(exp_rt))
                else:
                    root_ok = any(d_pgid == root_i for dpid, (d_pgid, _, _) in tree.items() if dpid != me and dpid not in other_live)
            else:
                root_ok = True
        if root_ok:
            try:
                os.killpg(root_i, sig)
            except (ProcessLookupError, PermissionError, TypeError, OSError):
                pass
        for dpid, (d_pgid, _, dticks) in tree.items():
            if dpid == root_pid or dpid == me or dpid in other_live or d_pgid == root_pid or d_pgid == my_pgrp:
                continue
            if _proc_uid(dpid, proc) != my_uid:
                continue
            st = _proc_stat_fields(dpid, proc)
            if st is None or st[3] != dticks:
                continue
            try:
                os.kill(dpid, sig)
            except OSError:
                pass
            if d_pgid == dpid and d_pgid not in other_live and d_pgid != my_pgrp:
                try:
                    os.killpg(d_pgid, sig)
                except OSError:
                    pass

    def finish(self, j, rc, reason=''):
        aid = j['attempt']
        rcpt = self.receipt(j, final=True)
        if rc == 85 and 'yield_before' in j and not (reason or j.get('oom') or j.get('term_at')):
            proof = self._yield_proof(j)
            if proof:
                rcpt['yield_checkpoint'] = proof
            reason = 'elastic yield' if proof else 'elastic checkpoint rejected: no fresh atomic replacement'
        if rc not in (0, None) and not reason and not j.get('oom') and not j.get('term_at'):
            ln = self.gpu_oom_line(j)
            if ln:
                tag = self.classify_gpu_oom(j, ln, peak_gib=float((rcpt or {}).get('vram_peak_gib') or 0.0))
                reason = f'GPU_OOM: {tag} {ln}'
            else:
                ln = self.import_err_line(j)
                if ln:
                    reason = 'IMPORT_ERR: ' + ln
                else:
                    fnf = self.missing_file_err_line(j)
                    if fnf:
                        reason = 'CODE_MISSING_FILE: ' + fnf
        if j.get('oom'):
            reason = 'HOST_OOM_PREVENTED'
        elif j.get('term_at'):
            reason = j.get('stop_reason', 'killed')
        elif rc == 75 and self.cfg.get('exec_wrapper'):
            # Remote-exec convention: exit code 75 means remote session unavailable (report as lost, not job failure).
            rc, reason = None, 'lost: remote session unavailable'
        if rc not in (0, None) and 'yield_checkpoint' not in rcpt:
            saved_log, tail_ex, last_ln, sig_s = self.retain_failure_log(j, rc, reason)
            if isinstance(rcpt, dict):
                if saved_log:
                    rcpt['fail_log'] = saved_log
                if tail_ex:
                    rcpt['stderr_tail'] = tail_ex
            if not reason:
                if last_ln:
                    reason = f'rc={rc}{sig_s}: {last_ln[:140]}'
                elif saved_log:
                    reason = f'rc={rc}{sig_s} [log: {saved_log}]'
                elif sig_s:
                    reason = f'rc={rc}{sig_s}'
        self.emit('exit', attempt=aid, rc=rc, reason=reason, receipt=rcpt, **({'oom': j['oom']} if j.get('oom') else {}))
        if 'yield_before' in j and not j.get('term_at'):
            # The old measurement still includes the departing process. Wait
            # for a new GPU sample before asking another worker to yield.
            self._yielded_sample = self.gs
        else:
            extra_desc = {}
            if j.get('pid') and not self.cfg.get('exec_wrapper') and self.cfg.get('reap_strays') is not False:
                other_live = {
                    int(x['pid']) for a2, x in self.jobs.items()
                    if a2 != aid and isinstance(x.get('pid'), int) and x.get('pid') > 0
                }
                tree = collect_job_descendants(
                    j['pid'], tracked=j.get('desc_pids'), root_start_ticks=j.get('pid_start_ticks'),
                    exclude_pids=other_live,
                )
                extra_desc = {dp: dt for dp, (_, _, dt) in tree.items() if dp != j.get('pid')}
            self.reap_strays({aid}, extra_desc=extra_desc) if extra_desc else self.reap_strays({aid})
        self.jobs.pop(aid, None)
        self.procs.pop(aid, None)
        cleanup = [self.path('running', aid + '.json'), self.path('running', aid + '.rc')]
        if j.get('yield_file'):
            cleanup.append(j['yield_file'])
        for p in cleanup:
            try:
                os.remove(p)
            except OSError:
                pass

    def reap_strays(self, aids=None, min_age=0.0, extra_desc=None):
        """Terminate detached processes carrying XK_ATTEMPT matching `aids` or verified descendant start_ticks."""
        if self.cfg.get('exec_wrapper') or self.cfg.get('reap_strays') is False:
            return []
        live = set(self.jobs) | set(self.waiting)
        owner = self.path('checkpoints') + os.sep
        other_live_pids = {
            int(x['pid']) for a2, x in self.jobs.items()
            if (a2 not in aids if aids is not None else True) and isinstance(x.get('pid'), int) and x.get('pid') > 0
        }
        hits = {p: a for p, (a, age) in attempt_procs(owner=owner).items()
                if (a in aids if aids is not None else a not in live) and age >= min_age and p not in other_live_pids}
        expected_ticks = {}
        my_uid = os.getuid()
        for p in list(hits):
            if _proc_uid(p) != my_uid:
                hits.pop(p, None)
                continue
            st = _proc_stat_fields(p)
            if st is not None:
                expected_ticks[p] = st[3]
            else:
                hits.pop(p, None)
        tag = next(iter(sorted(aids)), 'desc') if aids else 'desc'
        for raw_p, raw_ticks in (extra_desc or {}).items():
            try:
                p, tk = int(raw_p), int(raw_ticks)
            except (TypeError, ValueError):
                continue
            if p <= 1 or p == os.getpid() or p in other_live_pids:
                continue
            if _proc_uid(p) != my_uid:
                continue
            st = _proc_stat_fields(p)
            if st is not None and st[3] == tk:
                hits.setdefault(p, tag)
                expected_ticks[p] = tk
        if hits:
            threading.Thread(
                target=kill_strays,
                args=(sorted(hits),),
                kwargs={'expected_ticks': expected_ticks},
                daemon=True,
            ).start()
            for a in sorted(set(hits.values())):
                pids = sorted(p for p, x in hits.items() if x == a)
                self.emit('strays', attempt=a, pids=pids[:20], n=len(pids))
                print(json.dumps(dict(ts=time.time(), event='STRAYS_KILLED', attempt=a, pids=pids[:20])), flush=True)
        return sorted(hits)

    def reap(self):
        for aid, j in list(self.jobs.items()):
            if j.get('array'):
                continue
            p = self.procs.get(aid)
            if p is not None:
                if p.poll() is None:
                    continue
            else:
                try:
                    os.kill(j['pid'], 0)
                    try:
                        if os.waitpid(j['pid'], os.WNOHANG)[0] == 0:
                            continue
                    except ChildProcessError:
                        if not os.path.exists(j['rcf']) or group_alive(j['pid']):
                            continue
                except ProcessLookupError:
                    pass
            if (j.get('term_at') or 'yield_before' in j) and group_alive(j['pid']):
                continue                 # wrapper exited while child processes in the group are still shutting down
            try:
                rc = int(open(j['rcf']).read().strip())
            except (OSError, ValueError):
                rc = -signal.SIGKILL if j.get('kill_at') else -1
            self.finish(j, rc)
        for aid, c in list(self.waiting.items()):
            states = [self.stages.get(a) for a in c.get('wait_stage') or []]
            if 'failed' in states:
                del self.waiting[aid]
                self.emit('exit', attempt=aid, rc=-1, reason='stage failed: ' + ','.join(c['wait_stage']))
            elif all(s == 'ok' for s in states):
                del self.waiting[aid]
                self.handle({k: v for k, v in c.items() if k != '_dir'})      # another job may have replaced the code meanwhile


# ==============================================================================
# Section: core.py (from x_sched/agent_src/core.py)
# ==============================================================================

def _settle_root(root):
    """Expand ~ in the path of the state directory. Versions up to 3.4.1 took it literally and kept their state in a
    directory named `~`: move that, and leave a link for running jobs, which write their exit code to the old path."""
    path = os.path.expanduser(root)
    if path != root and os.path.isdir(root) and not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        os.rename(root, path)
        os.symlink(path, root)
    return path


class Agent(TelemetryMixin, ProtectMixin, CodeSyncMixin, RunnerMixin):
    def __init__(self, cfg_path: str):
        self.cfg_path = os.path.abspath(cfg_path)
        cfg = self.cfg = json.load(open(cfg_path))
        self.host, self.root, self.work = cfg['host'], _settle_root(cfg['root']), os.path.normpath(os.path.expanduser(cfg['work']))
        # Append configured extra_path entries to PATH so non-login shells find user-installed tools (e.g., ~/.local/bin/bwrap).
        for d in cfg.get('extra_path') or []:
            d = os.path.expanduser(str(d))
            if d and d not in os.environ.get('PATH', '').split(os.pathsep):
                os.environ['PATH'] = (os.environ.get('PATH', '') + os.pathsep + d).lstrip(os.pathsep)
        for d in ('running', 'logs', 'checkpoints', 'progress', 'peaks', 'scripts', 'memory', 'data'):
            os.makedirs(os.path.join(self.root, d), exist_ok=True)
        try:
            os.chmod(self.root, 0o700)       # job commands and logs live here; other accounts on a shared server must not read them
        except OSError:
            pass
        self.client = Client(cfg['hub'], cfg.get('id', self.host), self._read_key())
        total = float(cfg.get('gpu_total_gib', 24.0))
        self.gpus = {}
        for idx, v in (cfg.get('gpus') or {}).items():
            v = v if isinstance(v, dict) else dict(limit_gib=float(v))
            self.gpus[str(idx)] = dict(limit_gib=float(v['limit_gib']), tier=v.get('tier', cfg.get('tier', f'{round(total)}g')),
                                       total_gib=float(v.get('total_gib', total)))
            if 'acquire_cost' in v:      # per-GPU acquisition cost for on-demand tiers
                self.gpus[str(idx)]['acquire_cost'] = float(v['acquire_cost'])
        self.lock = threading.RLock()
        self.jobs, self.procs, self.waiting, self.stages, self.handled = {}, {}, {}, {}, set()
        self.outbox = _read_json(os.path.join(self.root, 'outbox.json'), []) or []
        self.acks, self.gs, self.mem, self.caps, self.seq = set(), None, {}, [], 0
        self.connected, self.oom_last = False, 0.0
        # Wake monitor immediately on job events or process exit instead of waiting for the next sample_s tick.
        self.wake = threading.Event()
        self.sha = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
        self.adopt()

    # ------------------------------------------------------------ State persistence
    def path(self, *p):
        return os.path.join(self.root, *p)

    def _persist_json(self, path, obj, label='state'):
        """Persist JSON without crashing on EDQUOT/ENOSPC; keep in-memory state, report disk_write_err in heartbeat, and clear once writes recover."""
        try:
            _write_json(path, obj)
            cur = getattr(self, '_disk_write_err', None)
            if cur and (label == 'outbox' or cur.get('label') == label):
                self._disk_write_err = None
            return True
        except OSError as e:
            now = time.time()
            prev = getattr(self, '_disk_write_err', None)
            since = float(prev.get('since') or now) if isinstance(prev, dict) else now
            self._disk_write_err = dict(since=round(since, 1), ts=round(now, 1), label=label, errno=getattr(e, 'errno', None), err=str(e)[:180])
            if now - getattr(self, '_disk_err_log_ts', 0.0) >= 60.0:
                self._disk_err_log_ts = now
                _safe_log(dict(event='disk_write_error', label=label, errno=getattr(e, 'errno', None), error=str(e)[:200]))
            return False

    def save_job(self, j):
        return self._persist_json(self.path('running', j['attempt'] + '.json'), {k: v for k, v in j.items() if not k.startswith('_')}, label='job')

    def emit(self, ev, **kw):
        with self.lock:
            self.outbox.append(dict(kw, ev=ev, eid=uuid.uuid4().hex, ts=time.time()))
            self._persist_json(self.path('outbox.json'), self.outbox, label='outbox')
        self.wake.set()          # wake monitor immediately to flush outbox to hub

    def adopt(self):
        """Adopt surviving jobs after restart: single jobs keep running in their own session; array workers exit since their pipes closed."""
        for f in sorted(os.listdir(self.path('running'))):
            if not f.endswith('.json'):         # ignore sidecar files such as <attempt>.rc
                continue
            j = _read_json(self.path('running', f))
            if not isinstance(j, dict) or not j.get('attempt'):
                continue
            if j.get('array') or not j.get('pid'):
                self.emit('exit', attempt=j['attempt'], rc=-1, reason='agent restarted: array worker pipe closed')
                if j.get('pid') and group_alive(j['pid']):
                    self._signal_job(j, signal.SIGTERM)
                os.remove(self.path('running', f))
                continue
            r = j.get('rcpt')
            if isinstance(r, dict) and r.get('cpu_v') != CPU_RCPT_V:     # reset legacy CPU accumulators
                for k in ('cpu_n', 'cpu_sum', 'cpu_first', 'cpu_last'):
                    r.pop(k, None)
                r['cpu_v'] = CPU_RCPT_V
            if j.get('pid') and not j.get('pid_start_ticks'):
                self._record_job_start_ticks(j, j['pid'])
            self.jobs[j['attempt']] = j

    # ------------------------------------------------------------ Hub sync
    def heartbeat(self):
        self.seq += 1
        running = {}
        for aid, j in self.jobs.items():
            running[aid] = dict(pid=j.get('pid'), t0=j.get('t0'), busy=j.get('busy'), vram_gib=j.get('vram_gib'), pss_gib=j.get('pss_gib'),
                                ckpt_ts=j.get('ckpt_ts'), receipt=self.receipt(j), progress_age_s=j.get('progress_age_s'),
                                cpu_now=j.get('cpu_cores'))       # live CPU cores used for hub CPU lending/reclaim
            if j.get('yield_id') and not j.get('term_at'):
                running[aid].update(yield_id=j['yield_id'], yield_requested='yield_before' in j)
        for aid in self.waiting:
            running[aid] = dict(pid=None, waiting='stage')
        c = self.cfg
        cards = self.cards()
        cpu_c = self.cpu_cap(cards=cards)
        is_remote = bool(c.get('exec_wrapper'))
        # This agent does not unpack code over files of the user (`keeps_files`), and runs a job in the directory the job names (`workdir`).
        hb_caps = [*self.caps, 'keeps_files', *([] if is_remote else ['workdir'])]
        if not is_remote and self._is_wsl_mirrored_loopback() and 'wsl_mirrored_loopback' not in hb_caps:
            hb_caps.append('wsl_mirrored_loopback')
        return dict(seq=self.seq, elastic_yield=not is_remote,
                    pool=c.get('pool', 'pool:' + self.host), cpu=cpu_c, ram_gib=c.get('ram_gib', 0),
                    paused=self.paused(), caps=hb_caps, cards=cards, running=running, agent_sha=self.sha,
                    acquire_cost=c.get('acquire_cost', 0), boot_s=c.get('boot_s', 0), quota_group=c.get('quota_group', ''),
                    release_idle_s=c.get('release_idle_s', 600), mem=getattr(self, 'memrow', None), shared_pools=c.get('shared_pools', []),
                    cpu_phys=(float(c.get('cpu_phys') or cpu_c) if is_remote
                              else (c.get('cpu_phys') or getattr(self, 'cpu_view', (None, None))[1] or os.cpu_count() or 0)),   # cfg override for emulation/containers
                    load1m=(None if is_remote else getattr(self, 'host_load1m', None)),
                    d_zombies=([] if is_remote else (getattr(self, 'd_zombies', None) or [])),
                    disk_write_err=getattr(self, '_disk_write_err', None),
                    io_health=getattr(self, 'io_health', None),
                    **({'nvml_mismatch': self.nvml_mismatch} if getattr(self, 'nvml_mismatch', None) else {}),
                    pause_reason=self.pause_reason())

    def _remote_slot_cpu(self, cards=None):
        """Aggregate remote VM CPU cores for exec_wrapper proxy hosts (e.g. Colab).
        Uses fresh telemetry_statusfile per-slot cpu_n when present, else exec_wrapper_cpu_per_slot (default 8)."""
        c = self.cfg
        per_slot = max(1.0, float(c.get('exec_wrapper_cpu_per_slot', 8.0)))
        telem_cpu = {}
        tf = c.get('telemetry_statusfile')
        if tf:
            st = _read_json(tf, {}) or {}
            if st.get('ok', True) and time.time() - float(st.get('ts') or 0) <= 300:
                for k, v in (st.get('gpus') or {}).items():
                    if isinstance(v, dict) and v.get('cpu_n'):
                        try:
                            cn = float(v['cpu_n'])
                            if cn > 0:
                                telem_cpu[str(k)] = cn
                        except (TypeError, ValueError):
                            pass
        card_map = cards if isinstance(cards, dict) else self.cards()
        up_ids = [str(k) for k, v in card_map.items() if isinstance(v, dict) and v.get('state') == 'up']
        return sum(max(per_slot, telem_cpu.get(k, per_slot)) for k in up_ids)

    def cpu_cap(self, cards=None):
        """Reported CPU accounting cap. With cpu_auto on shared hosts, expand from base up to cpu_max using
        currently free cores (total - load1m - margin) and yield automatically as host load rises.
        When 1m load >= cpu_overload_mult * phys_cores (default 1.35), clamp cap to current job usage to shed new load.
        For exec_wrapper proxy hosts (remote VMs), never apply the proxy host's local load brake."""
        c = self.cfg
        ours = sum(max(float(j.get('cpu') or 1), float(j.get('cpu_cores') or 0)) for j in self.jobs.values())
        if c.get('exec_wrapper'):
            base = float(c.get('cpu') or 0)
            remote = self._remote_slot_cpu(cards=cards)
            per_slot = max(1.0, float(c.get('exec_wrapper_cpu_per_slot', 8.0)))
            return round(max(base, remote, ours, per_slot), 1)
        base = float(c.get('cpu', os.cpu_count() or 1))
        cap = base
        if c.get('cpu_auto'):
            try:
                total = float(os.cpu_count() or 1)
                free = total - os.getloadavg()[0] - float(c.get('cpu_margin', 4))
                cap = round(max(base, min(float(c.get('cpu_max', total)), ours + max(0.0, free))), 1)
            except OSError:
                cap = base
        load1m = getattr(self, 'host_load1m', None)
        mult = float(c.get('cpu_overload_mult', 1.35))
        phys = float((getattr(self, 'cpu_view', (None, None)) or (None, None))[1] or os.cpu_count() or 0)
        if load1m is not None and phys > 0 and mult > 0 and load1m >= phys * mult:
            nice_view = getattr(self, 'cpu_nice_view', None)
            nn_pct = rec_pct = None
            if isinstance(nice_view, (tuple, list)) and len(nice_view) >= 2:
                try:
                    nn_pct = float(nice_view[0]) if nice_view[0] is not None else None
                    rec_pct = float(nice_view[1]) if nice_view[1] is not None else None
                except (TypeError, ValueError):
                    nn_pct = rec_pct = None
            nn_max = float(c.get('cpu_overload_non_nice_max_pct', 50.0))
            rec_min = float(c.get('cpu_overload_reclaimable_min_pct', 30.0))
            iow_pct = (max(0.0, 100.0 - nn_pct - rec_pct)
                       if (nn_pct is not None and rec_pct is not None) else None)
            # Bypass 1-core lockdown when /proc/stat shows preemptible (nice + idle) CPU headroom
            # rather than genuine NI=0 CPU saturation or a D-state iowait storm.
            reclaimable_headroom = (
                rec_pct is not None and nn_pct is not None
                and (rec_pct >= rec_min or (nn_pct < nn_max and iow_pct is not None and iow_pct < 30.0))
            )
            if reclaimable_headroom:
                reclaimable_cores = round(phys * (rec_pct / 100.0), 1)
                card_map = cards if isinstance(cards, dict) else (self.cards() if hasattr(self, 'cards') else {})
                up_gpus = sum(1 for v in (card_map or {}).values()
                              if isinstance(v, dict) and v.get('state') == 'up')
                gpu_floor = float(c.get('cpu_overload_gpu_floor', 8.0)) * max(1, up_gpus) if up_gpus > 0 else 0.0
                cap = round(min(cap, max(ours, reclaimable_cores, gpu_floor)), 1)
            else:
                floor = float(c.get('cpu_overload_floor', 1.0))
                cap = round(min(cap, max(floor, ours)), 1)
        return cap

    def _read_key(self):
        with open(os.path.expanduser(self.cfg['key_file']), 'rb') as f:
            return f.read().strip()

    def sync(self, wait):
        with self.lock:
            events, acks, hb = list(self.outbox), sorted(self.acks), self.heartbeat()
        try:
            resp = self.client.call('POST', '/v1/poll', dict(host=self.host, hb=hb, events=events, acks=acks, wait=wait), timeout=wait + 20)
        except UnverifiedHub as e:
            if self.connected is not None:               # log once per episode, not on every retry
                _safe_log(dict(event='hub_unverified', error=str(e)))
            self.connected = None
            return False
        except Exception as e:  # noqa: BLE001 — offline: keep jobs running and buffer events in local outbox
            self.connected = False
            if getattr(e, 'code', None) == 401:          # `x-sched up` may have issued new keys while this agent was running
                try:
                    self.client.key = self._read_key()
                except OSError:
                    pass
            return False
        self.connected = True
        with self.lock:
            if isinstance(resp.get('policy_overrides'), dict):
                self.policy_ov = dict(resp['policy_overrides'])
            sent = {e['eid'] for e in events}
            self.outbox = [e for e in self.outbox if e['eid'] not in sent]
            self._persist_json(self.path('outbox.json'), self.outbox, label='outbox')
            self.acks -= set(acks)
            for cmd in resp.get('cmds', []):
                if cmd['id'] not in self.handled:
                    self.handled.add(cmd['id'])
                    try:
                        self.handle(cmd)
                    except Exception as e:  # noqa: BLE001
                        _safe_log(dict(event='cmd_error', cmd=cmd.get('cmd'), error=repr(e)[:300]))
                self.acks.add(cmd['id'])
        if resp.get('agent_sha') and resp['agent_sha'] != self.sha and self.cfg.get('auto_update', True):
            try:
                self.self_update(resp['agent_sha'])
            except OSError as e:
                self._disk_write_err = dict(ts=round(time.time(), 1), label='self_update', errno=getattr(e, 'errno', None), err=str(e)[:180])
                _safe_log(dict(event='self_update_error', errno=getattr(e, 'errno', None), error=str(e)[:200]))
        return True

    def handle(self, c):
        kind = c['cmd']
        if kind == 'run':
            if c['attempt'] in self.jobs or c['attempt'] in self.waiting:
                return
            if self.cfg.get('slot_mode') == 'reserve' and _job_gpu_list(c) and self.cfg.get('gpus_file'):
                booked = {str(k) for k in (_read_json(self.cfg['gpus_file'], {}) or {})}
                missing_g = [g for g in _job_gpu_list(c) if g not in booked]
                if missing_g:      # refuse to launch on unbooked GPU in reserve mode
                    self.emit('exit', attempt=c['attempt'], rc=None, reason=f"lost: gpu {','.join(missing_g)} not booked on this host")
                    return
            if '_dir' not in c and (c.get('workdir') or c.get('code_dir') or self._code_sig(c)):
                # Look at the job's directory and fetch code in a background thread so slow links and mounts do not stall heartbeats.
                self.stages['code:prep'] = 'pending'
                self.waiting[c['attempt']] = dict(c, wait_stage=['code:prep'])
                threading.Thread(target=self._prep_code, args=(c,), daemon=True).start()
                return
            miss = [f for f in c.get('needs_files') or [] if not os.path.exists(os.path.join(c.get('_dir') or self.work, f))]
            if miss:      # required files absent on host: return to hub as lost for re-dispatch without consuming retries
                self.acks.add(c['id']) if c.get('id') else None
                self.emit('exit', attempt=c['attempt'], rc=None, reason='lost: needs_files missing on host: ' + ','.join(miss[:3]))
                return
            if c.get('env'):      # resolve requested env tag; return to hub as lost if absent (never fall back to default XP_PY)
                py = self.env_python(c)
                if not py:
                    self.acks.add(c['id']) if c.get('id') else None
                    self.emit('exit', attempt=c['attempt'], rc=None, reason=f"lost: env {c['env']} missing on host")
                    return
                c['xp_py'] = py
            if any(self.stages.get(a) != 'ok' for a in c.get('wait_stage') or []):
                self.waiting[c['attempt']] = c
            else:
                self.launch(c)
        elif kind == 'yield':
            self.request_yield(c)
        elif kind in ('kill', 'drain'):
            j = self.jobs.get(c['attempt'])
            if j is None:
                if self.waiting.pop(c['attempt'], None):
                    self.emit('exit', attempt=c['attempt'], rc=None, reason='killed before start')
                return
            if kind == 'drain':
                j['draining'] = True
                ev = j.get('_drain')
                if ev:
                    ev.set()
            elif not j.get('term_at'):
                j.update(term_at=time.time(), stop_reason=c.get('reason', 'killed'))
                self._signal_job(j, signal.SIGTERM)
            self.save_job(j)
        elif kind == 'stage':
            self.stages[c['artifact']] = 'running'
            threading.Thread(target=self.stage, args=(c,), daemon=True).start()
        elif kind in ('acquire', 'release'):
            cmd = self.cfg.get(kind + '_cmd')
            if cmd:
                threading.Thread(target=lambda: self.emit('acquired' if kind == 'acquire' else 'released', index=c['index'],
                                 ok=subprocess.run(cmd.format(index=c['index']), shell=True, capture_output=True).returncode == 0),
                                 daemon=True).start()

    def monitor(self):
        # Two cadences: immediate wakeups (emit / job exit) do cheap reap + sync(0);
        # every sample_s runs full sampling, memory protection, and SIGKILL escalation.
        caps_ts, last_full, period = 0.0, 0.0, float(self.cfg.get('sample_s', 5))
        while True:
            self.wake.clear()
            now = time.time()
            full = now - last_full >= period
            try:
                if full:
                    # Pre-scan /proc/<pid>/smaps_rollup outside self.lock so slow scans on mmap-heavy jobs never stall heartbeats.
                    with self.lock:
                        pids = [j['pid'] for j in self.jobs.values() if j.get('pid')]
                    try:
                        self._mem_pre = group_mem_gib(pids)
                    except Exception:  # noqa: BLE001 — fall back to in-lock scan on failure
                        self._mem_pre = None
                    now = time.time()
                with self.lock:
                    self.reap()
                    if full:
                        last_full = now
                        self.sample(now)
                        self.memory_protect(now)
                        for j in self.jobs.values():
                            if j.get('term_at') and not j.get('kill_at') and now - j['term_at'] >= 20 and j.get('pid') and group_alive(j['pid']):
                                self._signal_job(j, signal.SIGKILL)
                                j['kill_at'] = now
                            if not j.get('array'):
                                self.save_job(j)
                if full and now - getattr(self, '_strays_ts', 0) > float(self.cfg.get('strays_s', 300)):
                    self._strays_ts = now        # reap detached strays left by finished attempts (age >= strays_min_age_s)
                    with self.lock:
                        self.reap_strays(None, min_age=float(self.cfg.get('strays_min_age_s', 600)))
                        jmap = {int(j['pid']): (j.get('name', ''), j.get('line', '')) for j in self.jobs.values() if j.get('pid')}
                    self.run_d_zombie_scan(jmap)
                if full and now - getattr(self, '_io_probe_ts', 0) > float(
                    (self.cfg.get('io_probe') or {}).get('interval_s', 30) if isinstance(self.cfg.get('io_probe'), dict) else self.cfg.get('io_probe_interval_s', 30)
                ):
                    self._io_probe_ts = now
                    self.run_io_probe(now)
                if full and now - caps_ts > float(self.cfg.get('caps_interval_s', 600)):
                    caps_ts = now
                    threading.Thread(target=self.detect_capabilities, daemon=True).start()
                if self.outbox:
                    self.sync(0)
            except Exception as e:  # noqa: BLE001 — sampling errors must not affect running jobs
                print(json.dumps(dict(event='monitor_error', error=repr(e)[:300])), flush=True)
            self.wake.wait(max(0.05, period - (time.time() - last_full)))

    def self_update(self, want):
        """Verify agent_sha from hub, atomically replace this script, and re-exec (running job sessions survive; deferred while array workers run)."""
        if any(j.get('array') for j in self.jobs.values()):
            return
        try:
            code = self.client.call('GET', '/v1/agent', raw=True)
        except Exception:  # noqa: BLE001
            return
        if hashlib.sha256(code).hexdigest() != want:
            return
        me = os.path.abspath(__file__)
        tmp = f'{me}.{os.getpid()}.new'      # several local agents may share this file
        with open(tmp, 'wb') as f:
            f.write(code)
        os.replace(tmp, me)
        with self.lock:
            for j in self.jobs.values():
                self.save_job(j)
        os.execv(sys.executable, [sys.executable, me, self.cfg_path])

    def main(self):
        import fcntl
        lock = open(self.path('agent.lock'), 'a+')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print('agent already running', flush=True)
            return
        try:                                             # `x-sched up` reads it: this agent looks for the Hub at another port too
            lock.truncate(0)
            lock.write(f'{os.getpid()}\n')
            lock.flush()
        except OSError:
            pass
        self._mem_pre = {}      # skip PSS scan on initial tick so startup heartbeats are immediate; monitor fills it on first cycle
        self.sample(time.time())
        threading.Thread(target=self.monitor, daemon=True).start()
        threading.Thread(target=self.telemetry_loop, daemon=True).start()
        print(json.dumps(dict(event='agent_start', host=self.host, sha=self.sha[:12], adopted=sorted(self.jobs))), flush=True)
        # Reconnect with exponential backoff (retry_min_s -> retry_max_s), resetting on success.
        lo = backoff = self.cfg.get('retry_min_s', 1)
        while True:
            try:
                ok = self.sync(self.cfg.get('poll_wait_s', 25))
            except Exception as e:  # noqa: BLE001 — never crash the main loop on transient errors (including EDQUOT/ENOSPC)
                ok = False
                _safe_log(dict(event='sync_error', error=repr(e)[:240]))
            if ok:
                backoff = lo
            else:
                time.sleep(backoff)
                backoff = min(backoff * 2, self.cfg.get('retry_max_s', 10))
                now = _read_json(self.cfg_path)          # the tunnel to the Hub may use another port by now
                if isinstance(now, dict) and now.get('hub'):
                    self.client.hub = str(now['hub']).rstrip('/')


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] in ('-h', '--help'):
        print('usage: agent.py <agent.json>')
        raise SystemExit(0)
    if len(sys.argv) != 2:
        raise SystemExit('usage: agent.py agent.json')
    Agent(sys.argv[1]).main()
