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
