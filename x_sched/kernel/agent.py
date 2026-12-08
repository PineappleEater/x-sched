#!/usr/bin/env python3
"""xkernel agent（单文件，部署只拷这一个；Python 3.10+ 标准库）。每台机器一份：主动出站长轮询 hub，
按指令以 setsid + oom_score_adj=1000 启动作业进程组，采集 GPU / 进程组内存 / 宿主机收据，内存熔断，断线自治。
用法：python3 agent.py agent.json"""
from __future__ import annotations
import hashlib, hmac, json, os, re, shlex, shutil, signal, subprocess, sys, threading, time, uuid
import urllib.request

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
           sys.stderr.write(f'[XP_PERF_WARN] child pid={pid_s} initialized extra CUDA context (owner={owner}); use tools.perf_kit.run_cpu_gpu_pipeline to avoid VRAM/context bloat\n')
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


def tree_sha256(path: str) -> str:
    """文件：内容 sha256；目录：按相对路径排序的 (路径, 文件 sha256) 清单的 sha256。"""
    def fsha(p):
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''):
                h.update(b)
        return h.hexdigest()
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
    """HMAC 签名的 JSON 客户端（不走系统代理：hub 永远在本机回环或 tailnet）。"""

    def __init__(self, hub: str, who: str, key: bytes):
        self.hub, self.who, self.key = hub.rstrip('/'), who, key
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(self, method, path, obj=None, timeout=30.0, raw=False):
        body = json.dumps(obj).encode() if obj is not None else b''
        ts = repr(time.time())
        req = urllib.request.Request(self.hub + path, data=body if method == 'POST' else None, method=method, headers={
            'Content-Type': 'application/json', 'X-XK-Id': self.who, 'X-XK-Ts': ts, 'X-XK-Sig': sign(self.key, method, path, body, ts)})
        with self.opener.open(req, timeout=timeout) as r:
            data = r.read()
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


def effective_available_gib():
    """(可用, 总量) GiB：MemAvailable 与 cgroup 剩余（limit − (current − inactive_file)）取小；macOS 用 vm_stat。"""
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


GROUP_TICKS = {}     # 进程组号 -> 最近一次扫描时组内进程 utime+stime 之和（时钟滴答），group_mem_gib 顺手更新
GROUP_D_STATE = {}   # 进程组号 -> {'pids': [...], 'wchan': str}，记录当前处于内核 D 态（如 NFS IO 卡死）的作业子进程
NET_FS_TYPES = frozenset({'nfs', 'nfs4', 'lustre', 'gpfs', 'ceph', 'beegfs', 'glusterfs', 'panfs', 'wekafs', 'cifs', 'smb3'})


def detect_net_fs_paths(candidates, mounts_path='/proc/mounts', dedup_mount=False):
    """返回落在网络/共享文件系统（NFS/Lustre/GPFS/Ceph 等）上的目录；同挂载点以后出现的真实挂载覆盖 autofs。"""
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
    """在目录上实测绕过页缓存（posix_fadvise DONTNEED）的顺序读吞吐（MB/s），默认 4 MB，用于检出 stat 正常但真实读盘卡死的 NAS。"""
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
    """实测小文件元数据+冷读延迟（毫秒）：stat+open+DONTNEED+read(4KB)×n_files，检出单文件被 NAS 服务端 ARC 缓存但 Python import 仍卡死 STAT=D 的退化。"""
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


MEM_FILE_FRAC = float(os.environ.get('XK_MEM_FILE_FRAC', '0.3'))
GPU_OOM_RE = re.compile(r'CUDA out of memory|torch\.OutOfMemoryError|OutOfMemoryError: CUDA|CUBLAS_STATUS_ALLOC_FAILED|cudaErrorMemoryAllocation'
                        r'|No available memory for the cache blocks|larger than the available KV cache memory|CUDA error: out of memory', re.I)
# 11-20 用户批准：缺模块（代码快照漏目录 / 环境缺包）重试多少次都不会好；只认日志末尾 40 行里 traceback 的最终异常行
IMPORT_ERR_RE = re.compile(r'^\s*(ModuleNotFoundError|ImportError): ')
# 12-03（SF-20261203-2036-bae3）：日志末尾指向工作区相对路径的 FileNotFoundError（代码快照漏协议/配置/脚本文件），直接标 CODE_MISSING_FILE 防误归因 NAS IO
FILE_NOT_FOUND_RE = re.compile(r'^\s*(FileNotFoundError|IsADirectoryError|NotADirectoryError): ')
_FNF_PATH_RE = re.compile(r"No such file or directory:\s*['\"]([^'\"]+)['\"]")
_CODE_MISSING_BLOB_RE = re.compile(r'\.(pt|pth|ckpt|safetensors|bin|npy|npz|h5|parquet|mp4|mov|avi|mkv|wav|tar|zst|zip|gz|db|sqlite|sqlite3|pkl)$', re.I)


def _pss_charge_kb(path):
    """一个进程计入主机内存记账的量（KiB）。11-20 04:4x（rPPG 实测）：训练器 np.load(mmap_mode='r') 读像素缓存，
    Pss 13–14 GiB 里 11–12 GiB 是 Pss_File（可回收、多进程共享的页缓存），私有内存只有约 2 GiB；按整个 Pss 记账把 whu 的
    160 GiB 上限虚占满、4 张 L40S 空着。现在记 Pss_Anon + Pss_Shmem + MEM_FILE_FRAC × Pss_File（默认 0.3）。
    真实内存压力仍由整机 MemAvailable 守卫（mem_floor_gib，低于即结束本 agent 作业）兜底，它把页缓存算作可回收。
    内核没有 Pss_Anon 字段时退回整个 Pss。"""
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
    """{进程组号: GiB}。Linux 取 /proc/<pid>/smaps_rollup（Pss_Anon+Pss_Shmem+0.3×Pss_File，见 _pss_charge_kb）；其他系统用 ps 的 RSS。只统计给定的组。
    Linux 下顺手把组内 CPU 时间累计到 GROUP_TICKS，用来算我们作业实际用了几核（11-18 面板“我/他/剩”）。
    11-21：除 utime+stime 外再加 cutime+cstime（组内进程已回收的子进程的 CPU 时间）。只算活进程时，两次扫描之间退出的
    短命子进程（agent 评测每题一个 `env -i python` 沙箱）的 CPU 时间整段丢失：sm657 实测回执 4.87/16 核，作业自报 16.7 核；
    win5090 探针（4 路并发、每个 1.5 s 的子进程）旧算法 0.13 核、新算法 2.81 核。子进程退出被回收时，它的时间转进父进程
    cutime，所以总和连续、不重复计。
    11-21 16:5x：进程组不在 want 里时再按会话号（session）归属。作业以 start_new_session 启动，进程组号 = 会话号 = 作业 pid；
    `timeout` 会给自己和子进程另开进程组（会话不变）。rppg-handover-accept-k 套了 `timeout 14400`，16 个 worker 约 6.5 核，
    回执只记到 0.031 GiB、cpu_cores_avg 为空。"""
    want, out = set(pgids), {g: 0.0 for g in pgids}
    if not want:
        return out
    if os.path.isdir(os.path.join(proc, 'self')):
        ticks = {g: 0 for g in want}
        d_state = {}
        # 2026-12-03（SF-20261202-1305-8905 / SF-20261203-1412-8a14）：先建 (pid -> state, ppid, pgid, sid, ticks, path) 全表，
        # 按 pgid / sid / PPID 祖先链归属整棵进程树（覆盖 vLLM EngineCore / bwrap setsid 子进程），
        # 并顺手记下 D 态进程及 wchan（跳过 D 态进程的 smaps_rollup，防止 NFS mmap_lock 卡死采样）。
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
                    wchan = ''
                    try:
                        wchan = open(epath + '/wchan').read().strip()[:80]
                    except OSError:
                        pass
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
        if g not in want and len(f_) == 3 and f_[1].isdigit():   # macOS 的 sess 是内核地址，不当会话号用
            g = int(f_[1])
        if g in want:
            out[g] += rss / 2**20
    return out


CPU_RCPT_V = 2      # 11-21 17:3x：回执用核算法版本；旧版本的 cpu_* 累计在接管时丢弃（见 tick_cores）


def tick_cores(prev_t, cur_t, debt, dt_s, hz, cap):
    """每组本轮用核 + 新的欠账。累计时间含已回收子进程（cutime），但扫 /proc 不是原子快照：子进程在两次读之间被回收，
    本轮要么整段漏掉（总量下降），要么重复计一次（总量突增）。原来把负增量截成 0，下一轮补回时就成了尖峰：rppg-handover-accept-k
    每折结束一个 bench.py 子树（约 54,000 CPU·s）被重计，回执 55.67 核，实测 15.9 核（11-21 17:26 误发超核告警）。
    处理：负增量记成欠账，只抵下一轮（漏读下一轮一定补回；真丢失也只多吃一轮）；单轮封顶 cap（机器核数），重复计的尖峰最多抬一个样本。"""
    per, new_debt = {}, {}
    for g, c in cur_t.items():
        if g not in prev_t:
            continue
        raw = c - prev_t[g]
        val = raw + debt.get(g, 0)
        new_debt[g] = min(0, raw)
        per[g] = min(float(cap), max(0.0, val / (dt_s * hz)))
    return per, new_debt


def job_group(pid, own):
    """pid 归到哪个作业：进程组号在 own 里就用它，否则看会话号（`timeout` 等另开进程组但不换会话，见 group_mem_gib）。"""
    pg = os.getpgid(pid)
    if pg in own:
        return pg
    try:
        sid = os.getsid(pid)
    except OSError:
        return pg
    return sid if sid in own else pg


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def attempt_procs(proc='/proc', uid=None, owner=None):
    """{pid: (attempt, 进程年龄 s)}：本用户进程里带 XK_ATTEMPT 环境变量的。2026-11-21：bench hm-g1l-full-q36-h200-v3 的
    vLLM api_server 用 setsid/nohup 脱离作业进程组，作业 19:30 取消后在 whu-h200/1 白占 66 GiB 5 小时（面板显示“未归线”）。
    环境变量跨 setsid/nohup 继承，按它认领比按进程组可靠。没有 /proc（macOS）返回空。
    owner：本 agent 的 checkpoints 目录前缀；只认 XK_CHECKPOINT_FILE 在它下面的进程（vol-theta/vol-native 同机同用户，互不误杀）。"""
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


def kill_strays(pids, grace=10.0):
    """先 SIGTERM，grace 秒后仍在的 SIGKILL。在后台线程里调用，不卡主循环。"""
    for p in pids:
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass
    end = time.time() + grace
    while time.time() < end and any(_alive(p) for p in pids):
        time.sleep(0.5)
    for p in pids:
        if _alive(p):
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


class Agent:
    def __init__(self, cfg_path: str):
        self.cfg_path = os.path.abspath(cfg_path)
        cfg = self.cfg = json.load(open(cfg_path))
        self.host, self.root, self.work = cfg['host'], cfg['root'], cfg['work']
        # 11-27：配置 `extra_path`（目录列表，~ 会展开）追加到本进程 PATH 末尾，作业继承：无 root 的共享机把 bwrap 等工具装在 ~/.local/bin，
        # agent 由 cron/ssh 非登录 shell 启动时 PATH 里没有它，导致 capability 探测不到 bwrap、sm 的沙箱作业放不上（whu-h200 已装好却被判缺 bwrap）。
        for d in cfg.get('extra_path') or []:
            d = os.path.expanduser(str(d))
            if d and d not in os.environ.get('PATH', '').split(os.pathsep):
                os.environ['PATH'] = (os.environ.get('PATH', '') + os.pathsep + d).lstrip(os.pathsep)
        for d in ('running', 'logs', 'checkpoints', 'progress', 'peaks', 'scripts', 'memory', 'data'):
            os.makedirs(os.path.join(self.root, d), exist_ok=True)
        key = open(os.path.expanduser(cfg['key_file']), 'rb').read().strip()
        self.client = Client(cfg['hub'], cfg.get('id', self.host), key)
        total = float(cfg.get('gpu_total_gib', 24.0))
        self.gpus = {}
        for idx, v in (cfg.get('gpus') or {}).items():
            v = v if isinstance(v, dict) else dict(limit_gib=float(v))
            self.gpus[str(idx)] = dict(limit_gib=float(v['limit_gib']), tier=v.get('tier', cfg.get('tier', f'{round(total)}g')),
                                       total_gib=float(v.get('total_gib', total)))
            if 'acquire_cost' in v:      # 逐卡开机代价（Colab：L4 比 A100 便宜，放得下就先开 L4）
                self.gpus[str(idx)]['acquire_cost'] = float(v['acquire_cost'])
        self.lock = threading.RLock()
        self.jobs, self.procs, self.waiting, self.stages, self.handled = {}, {}, {}, {}, set()
        self.outbox = _read_json(os.path.join(self.root, 'outbox.json'), []) or []
        self.acks, self.gs, self.mem, self.caps, self.seq = set(), None, {}, [], 0
        self.connected, self.oom_last = False, 0.0
        # 实时上报（2026-11-20 用户：hub 和面板必须实时）：有事件要报（作业起/停、数组片、stage 结果）或作业进程退出时
        # 立刻叫醒 monitor 线程收尸并 sync(0)，不再等下一次 sample_s 采样（原来作业结束最长要 sample_s=5 s 才报到 hub）。
        self.wake = threading.Event()
        self.sha = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
        self.adopt()

    # ------------------------------------------------------------ 状态持久化
    def path(self, *p):
        return os.path.join(self.root, *p)

    def _persist_json(self, path, obj, label='state'):
        """2026-12-02 (SF-20261202-1644-fcfc)：写盘遇 EDQUOT(122)/ENOSPC(28) 等 OSError 时绝不崩溃退出；
        内存态保持完整、心跳继续向 hub 报活并附带 disk_write_err，磁盘恢复后自动清零。"""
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
        self._persist_json(self.path('running', j['attempt'] + '.json'), {k: v for k, v in j.items() if not k.startswith('_')}, label='job')

    def emit(self, ev, **kw):
        with self.lock:
            self.outbox.append(dict(kw, ev=ev, eid=uuid.uuid4().hex, ts=time.time()))
            self._persist_json(self.path('outbox.json'), self.outbox, label='outbox')
        self.wake.set()          # 实时上报：monitor 立刻把 outbox 推给 hub

    def adopt(self):
        """重启后接管：单作业进程组独立会话，继续跑；数组 Worker 的管道随旧进程关闭，按结束上报。"""
        for f in sorted(os.listdir(self.path('running'))):
            if not f.endswith('.json'):         # running/ 里还有作业退出码 <attempt>.rc（11-18 qiancpu 因此重启即崩）
                continue
            j = _read_json(self.path('running', f))
            if not isinstance(j, dict) or not j.get('attempt'):
                continue
            if j.get('array') or not j.get('pid'):
                self.emit('exit', attempt=j['attempt'], rc=-1, reason='agent restarted: array worker pipe closed')
                if j.get('pid') and group_alive(j['pid']):
                    os.killpg(j['pid'], signal.SIGTERM)
                os.remove(self.path('running', f))
                continue
            r = j.get('rcpt')
            if isinstance(r, dict) and r.get('cpu_v') != CPU_RCPT_V:     # 旧算法的用核累计含回收尖峰，丢弃重计
                for k in ('cpu_n', 'cpu_sum', 'cpu_first', 'cpu_last'):
                    r.pop(k, None)
                r['cpu_v'] = CPU_RCPT_V
            self.jobs[j['attempt']] = j

    # ------------------------------------------------------------ 采集
    def gpu_state(self):
        """{index: {used, util, temp, ext}}；读不到返回 None（不接新 GPU 作业）。ext = 外部进程显存（未知为 None）。"""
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
            exe = src.split(':', 1)[1]
            out = subprocess.run([exe, '--query-gpu=index,memory.used,utilization.gpu,temperature.gpu,uuid', '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True, timeout=25).stdout
            r, uuids = {}, {}
            for line in out.strip().splitlines():
                i, m, u, t, uid = [x.strip() for x in line.split(',')][:5]
                r[i] = dict(used=float(m) / 1024, util=float(u), temp=float(t), ext=None)
                uuids[uid] = i
            if self.cfg.get('device_pids_foreign'):
                # Container sees host PIDs; track first-seen timestamp to bound external VRAM.
                for g in r.values():
                    g['pids_foreign'] = True
                apps = subprocess.run([exe, '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'],
                                      capture_output=True, text=True, timeout=10)
                if apps.returncode == 0:
                    now, seen, live = time.time(), self._pid_seen(), set()
                    first = {}
                    with self.lock:
                        for j in self.jobs.values():
                            if j.get('gpu') is not None:
                                for gi in str(j['gpu']).split(','):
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
                        pg = job_group(int(pid), own)
                    except OSError:
                        pg = None
                    if pg in own or (has_proc and os.path.exists(f'/proc/{pid}')):
                        n_local += 1
                    parsed_apps.append((gu, uuids.get(gu), pid, mib, pg))
                has_gpu_job = any(j.get('gpu') is not None for j in self.jobs.values())
                if has_proc and parsed_apps and n_local == 0 and has_gpu_job:
                    now, seen, live = time.time(), self._pid_seen(), set()
                    first = {}
                    with self.lock:
                        for j in self.jobs.values():
                            if j.get('gpu') is not None:
                                for gi in str(j['gpu']).split(','):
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
                            g['own'][pg] = g['own'].get(pg, 0.0) + float(mib) / 1024
                            g['own_procs'][pg] = g['own_procs'].get(pg, 0) + 1
                            g['card_own_procs'] += 1
                        else:
                            g['ext'] += float(mib) / 1024
            return r
        except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
            return None

    def nice_prefix(self, j):
        """纯 CPU 作业低优先级启动（11-18：4v 71 个 CPU 预处理作业占满 64 核，GPU 训练读数据被拖慢）。
        CPU 照样可以用满，GPU 作业（含其 DataLoader）要 CPU 时由内核优先给它们。cfg cpu_job_nice=0 关闭。"""
        n = int(self.cfg.get('cpu_job_nice', 15))
        return ['nice', '-n', str(n)] if n and j.get('gpu') in (None, '') else []

    def _pid_seen(self):
        if getattr(self, '_seen', None) is None:       # 持久化：agent 重启后仍知道哪些进程早于我们的作业
            self._seen = _read_json(self.path('memory', 'gpu_pids_seen.json'), {}) or {}
        return self._seen

    def _pid_seen_save(self, seen):
        changed = set(seen) != set(self._seen or {})
        self._seen = seen
        if changed:
            self._persist_json(self.path('memory', 'gpu_pids_seen.json'), seen, label='pid_seen')

    def _share_util_mean(self, idx, cur_util, now=None):
        """11-29（用户拍板）：shared 模式卡的 share_util_pct 按近 60 秒滑窗平均值判定——
        平均算力 <=50% 即可共用吃掉空闲 SM（不被偶发脉冲误封），持续满载卡的短暂低谷也不会拉低均值误插。"""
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
        """11-29（用户拍板）：shared 模式卡按近 10 分钟外部显存滑窗最大值（高水位）算安全余量防 OOM；
        若外部显存连续 30 秒 <0.5 GiB（对方进程已退出），立即清零高水位释放空卡。"""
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
        """11-29 真三档热生效：优先取 hub 心跳响应下发的 policy_overrides，未设时回退本地 agent.json。"""
        ov = getattr(self, 'policy_ov', None) or {}
        return ov[key] if ov.get(key) is not None else self.cfg.get(key, default)

    def cards(self, now=None):
        """心跳里的卡：上限按外部占用压低；预约卡/同门共享卡按 gpus_file 决定 up / acquirable / reclaim。"""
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
            row = dict(tier=g['tier'], total_gib=g['total_gib'], limit_gib=round(glim, 2), state='up')
            if pmode:
                row['policy_mode'] = pmode
            if 'acquire_cost' in g:
                row['acquire_cost'] = g['acquire_cost']
            mine = [j for j in self.jobs.values() if str(j.get('gpu')) == idx]
            s = (gs or {}).get(idx)
            if gs is None or (gs and s is None):
                row['state'] = 'down'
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
                if ext_peak is not None:
                    row['external_peak_gib'] = round(ext_peak, 2)
            if listed is not None and row['state'] == 'up':
                if idx in listed:
                    row['limit_gib'] = min(row['limit_gib'], listed[idx])
                elif mode == 'reserve':
                    row['state'] = 'acquirable' if self.cu_gate(idx) else 'down'
                else:
                    row['state'] = 'reclaim' if mine else 'absent'
            u_avg = None
            if mode == 'shared':
                if mine:
                    _uh = getattr(self, '_util_hist', None)
                    if _uh is not None:
                        _uh.pop(str(idx), None)
                elif s:
                    u_avg = self._share_util_mean(idx, s['util'], now)
                    row['util_avg'] = round(u_avg, 1)
            if mode == 'shared' and s and row['state'] == 'up' and not mine and eff_ext > self._pol('idle_mem_gib', 2.0):
                # 2026-11-18：外部占用只决定空卡能不能放新作业；卡上有本系统作业时“外部”= 已用−申请，作业实际显存超过申请
                # 就会被误算成外部，不能据此收回（上线首小时 4v 同一作业被误杀 5 次）。真收回以 gpus_file（keeper）为准。
                row['state'] = 'absent'      # 同事或过渡期 v3 作业占着这张卡（按近 10 分钟显存高水位判定，防 OOM）
            elif mode == 'shared' and s and row['state'] == 'up' and not mine and u_avg is not None and u_avg > share_pct:
                row['state'] = 'absent'      # 近 60s 滑窗平均算力超门槛：不插队
            out[idx] = row
        return out

    def cu_gate(self, idx):
        """付费卡（Colab）余额底线，2026-11-18 用户定 100 CU（compute_policy.json colab.cu_floor）：
        余额 − 已开会话预留（自开机或余额观测起的时长 + 1 h）− 新会话 1 h ≥ 底线，才报 acquirable；读不到余额一律不开。
        12-03：若有临期桶距“过期前 10 天红线” ≤ 14 天，底线自动降为 0，确保临期桶必须烧光而不被 cu_floor 截留。"""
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
        if self.cfg.get('disk_path'):
            try:
                if shutil.disk_usage(self.cfg['disk_path']).free / 2**30 < self.cfg.get('disk_min_gb', 0):
                    return 'disk_low'
            except OSError:
                return 'disk_err'
        for dp, dmin in (self.cfg.get('extra_disk_floors') or {}).items():
            try:
                if shutil.disk_usage(dp).free / 2**30 < float(dmin):
                    return f'disk_low:{dp}'
            except OSError:
                return f'disk_err:{dp}'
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
        """需要探活的共享存储/NAS 路径：支持 agent.json `io_probe` 显式配置，否则自动检测位于 NFS/Lustre/GPFS 等网络挂载上的 work/data/XP_DATA 目录（按挂载点去重）。"""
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
        """单飞守护线程探测 NAS/共享存储读吞吐 + 小文件元数据延迟（SF-20261203-1412-8a14 / SF-20261203-2001-a7dc）：
        - 默认 4 MB 微探针 + 16 小文件 stat/open/read；
        - 超时、读 4 MB 超 2s（< stall_mb_s=2.0 MB/s）或元数据 ≥ meta_stall_ms(2000ms) 立即标 IO_DEGRADED 暂停接新单；
        - 读吞吐 < min_mb_s(12 MB/s) 或元数据 > meta_max_ms(800ms) 累计 pause_rounds(2) 轮标 paused，中间波动不重置 bad_streak；
        - 连续 resume_rounds(2) 轮同时满足 ≥ min_mb_s(12 MB/s) 且元数据 ≤ meta_resume_ms(400ms) 自动解封（bad_streak 仅在 ≥ resume_mb_s(20 MB/s) 且元数据 ≤ 400ms 时清零）；绝不阻塞心跳。"""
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
                # 临界波动区间（min_mb_s <= mb_s < resume_mb_s）保留已有 bad_streak，防抖动绕过暂停
                bad_s = prev_bad
            # 解封只要求回到暂停线以上（≥min_mb_s 且元数据 ≤meta_resume_ms）连续 resume_rounds 轮；
            # 若要求 ≥resume_mb_s(20)，常态 14–16 MB/s 的共享 NAS 一旦暂停将永不恢复。防抖仍由 bad_streak 只在 ≥resume_mb_s 清零保证。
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

    def checkpoint_ts(self, j, now):
        """断点回执 <root>/checkpoints/<name>.json {"checkpoint_ts": …}；或声明的 checkpoint_files 稳定的 mtime。"""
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
                st = os.stat(os.path.join(self.work, p))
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
        # 2026-11-23：67.7% GPU 作业 <3 分钟（中位 73s），原 120s 预热+120s 最小窗口导致 94.6% 作业无 gpu_busy_ratio/cpu_cores_avg，
        # 叠放闸门与 CPU 校准长期盲驾；下调为 30s 预热、运行中 120s 窗、结束 30s 窗、最少 3 个样本（≥60s 作业即可出完整回执）。
        warm, minw, mins = cfg.get('receipt_warmup_s', 30), cfg.get('receipt_min_window_s', 120), cfg.get('receipt_min_samples', 3)
        self.gs = self.gpu_state()
        if self.gs and self.cfg.get('slot_mode') == 'shared':
            _mine_gpus = {gi for j in self.jobs.values() if j.get('gpu') is not None for gi in str(j['gpu']).split(',')}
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
            # 2026-11-23：Colab 等 exec_wrapper 节点通过只读 telemetry_statusfile 上报远端 GPU 读数进收据，不影响槽位 acquirable 状态
            st = _read_json(self.cfg['telemetry_statusfile'], {}) or {}
            if st.get('ok', True) and time.time() - float(st.get('ts') or 0) <= 300:
                rows = st.get('gpus') or {}
                self.gs = {str(k): dict(used=float(v.get('mem_used_mib', 0)) / 1024, util=float(v.get('util_pct', 0)),
                                        temp=float(v.get('temp_c', 0)), ext=0.0) for k, v in rows.items() if isinstance(v, dict)}
        pre = getattr(self, '_mem_pre', None)       # 11-27：monitor 在锁外预先扫好（见 monitor），避免 PSS 扫描占着 self.lock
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
            if j.get('gpu') is not None:
                on_card.setdefault(str(j['gpu']), []).append(j)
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
            # 11-21 16:5x：CPU 用核采样移到 GPU 判断之前。原来在 `if not g: continue` 之后，纯 CPU 作业（sm657-cmp-d1f、
            # rppg-handover-accept-k）回执 cpu_cores_avg 永远为空，超核/低核都看不见。cpu_first/cpu_last 给出 CPU 采样窗口。
            if now - j['t0'] >= warm and j.get('cpu_cores') is not None:
                r['cpu_n'] = r.get('cpu_n', 0) + 1
                r['cpu_sum'] = r.get('cpu_sum', 0.0) + j['cpu_cores']
                r.setdefault('cpu_first', now)
                r['cpu_last'] = now
            g = (self.gs or {}).get(str(j.get('gpu'))) if j.get('gpu') is not None else None
            j['busy'] = None
            if not g:
                continue
            peak = (_read_json(self.path('peaks', j['name'] + '.peak.json'), {}) or {}).get('gib')
            pids_foreign = bool(self.cfg.get('device_pids_foreign') or g.get('pids_foreign'))
            if pids_foreign:
                r['pids_foreign'] = True
            own = (g.get('own') or {}).get(j['pid'])
            known_ext = g['ext'] if g.get('ext') is not None else (g.get('ext_known') or 0.0)
            ext_unknown_shared = (not pids_foreign) and g.get('ext') is None and self.cfg.get('slot_mode') == 'shared'
            alone = len(on_card.get(str(j['gpu']), [])) == 1 and known_ext < 0.5 and not ext_unknown_shared
            t_cur, t_peak = (None, None)
            if own is None:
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
            card_jobs = len(on_card.get(str(j['gpu']), []))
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
        """吞吐（11-18 用户：每张卡的吞吐要压榨到最高）：按作业自己写的进度文件（done/ts）算最近 10 分钟的速率，单位=作业自己的条/步。"""
        pr = _read_json(self.path('progress', j['name'] + '.json'))
        if isinstance(pr, dict):        # 11-20 逐轮淘汰：作业在进度文件里报 {"frac","metric","split"}（旧版 job_progress 会放进 metrics），随回执上报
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
            if h and pr['done'] < h[-1][1]:          # 进度回退（重启/换阶段）：重新计
                h.clear()
            h.append((float(pr['ts']), float(pr['done'])))
        while len(h) > 2 and h[-1][0] - h[1][0] >= 600:
            h.pop(0)
        if len(h) >= 2 and h[-1][0] - h[0][0] >= 60 and h[-1][0] > now - 900:
            j['rate'] = round((h[-1][1] - h[0][1]) / (h[-1][0] - h[0][0]), 6)
        elif h and h[-1][0] <= now - 900:
            j['rate'] = 0.0                        # 15 分钟没推进
        j['prog_total'] = pr.get('total')

    def receipt(self, j, final=False):
        """宿主机侧收据：独占卡窗口内卡 util 均值 = gpu_busy_ratio；作业不需要打任何测速行。"""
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
        """作业内活跃的 torch CUDA 进程数（memory/<作业>/<pid>.json 60 s 内有更新的）；拿不到返回 None。"""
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
        """(当前, 峰值) GiB：作业内各进程 torch 自报的 reserved 显存之和（只算 60 s 内更新过的文件）；没有就 (None, None)。"""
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

    def memory_protect(self, now):
        """可用内存 < max(floor, 6%·总量) 时按（填空优先、PreemptCost 最小、PSS 最大）结束本 agent 启动的一个作业组。"""
        for j in self.jobs.values():
            if j.get('term_at') and not j.get('kill_at') and now - j['term_at'] >= 20 and group_alive(j['pid']):
                os.killpg(j['pid'], signal.SIGKILL)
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
        # 2026-12-03（SF-20261202-1305-8905）：GPU 作业冷加载期（如 vLLM 权重初始化，默认 180s）在非极端危急（avail >= 0.7*floor）时给予保护，优先淘汰非冷加载作业
        cold_s = float(self.cfg.get('mem_cold_grace_s', 180.0))
        def _cold(j):
            is_gpu = j.get('gpu') is not None and j.get('gpu') != ''
            return is_gpu and avail >= 0.7 * floor and (now - float(j.get('t0') or 0.0)) < cold_s
        # 2026-11-23：内存熔断优先牺牲纯 CPU 作业、保住昂贵的 GPU 训练/评测（修复 WHU 124 次连带杀 GPU 作业事故）
        cands.sort(key=lambda j: (_cold(j), j.get('gpu') is not None and j.get('gpu') != '', not j.get('filler'), self.preempt_cost(j, now), -self.mem.get(j['pid'], 0)))
        self.oom_last = now
        need, freed = floor - avail, 0.0                 # 一轮按缺口批量结束（主循环约 25 s 一轮，逐个结束跟不上）
        for j in cands[:int(self.cfg.get('oom_batch_max', 1))]:
            if freed >= need:
                break
            freed += self.mem[j['pid']]
            j.update(term_at=now, oom=dict(pss_gib=round(self.mem[j['pid']], 2), avail_gib=round(avail, 2), floor_gib=round(floor, 2)))
            try:
                os.killpg(j['pid'], signal.SIGTERM)      # 只对本 agent 记录的进程组发信号
            except ProcessLookupError:
                pass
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
        try:
            with open(proc_version, encoding='utf-8', errors='replace') as fh:
                v = fh.read().lower()
            return ('microsoft' in v) or ('wsl' in v)
        except OSError:
            return False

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
        self.caps = caps + [c for c in cfg_caps if c not in caps]     # 配置声明的能力（如 Colab 主机的 colab）

    _ORPHAN_PY_WHITELIST = (
        'agent.py', 'mem_guard.py', 'gpu_idle_guard.py', 'hub.py', 'compute_dashboard.py', 'dashboard_recorder.py',
        'eth4proxy.py', 'openai_meter.py', 'sm_queue.py', 'qiancpu_idle_keeper.py', 'whu_booking_keeper.py',
        'colab.py', 'mirasim', 'jupyter', 'ipykernel', 'vscode', 'tensorboard',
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
        """12-02（SF-0143-6218 / SF-0920-e6ec）：锁外非阻塞扫描本人账号下的两类 >24h 异常残留进程：
        1) D 态僵尸（kind='d_state'）：只读 /proc/uptime、stat、wchan，绝不碰 D 态进程的 cmdline/environ/cwd（防挂死 NFS mmap_lock）；
           过滤沙箱内核 C++ 条件变量修饰名 wchan（_ZN…），且 uid=0 容器只检查 agent/在跑作业后代，消除 supervisord 误报。
        2) 孤儿高占核 Python（kind='orphan_py'）：本人账号、非 D 态、父进程为 1/systemd 或 sshd 已断、存活 ≥24h、持续 CPU ≥30%、
           不属在跑作业且非 agent/mem_guard 等常驻守护白名单的 python 进程（抓 R/D 反复跳变的残留测量/脚本）。
        严格只检查本人 uid 进程，绝不触碰共享机其他用户。"""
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
                if cl and any(w in cl for w in self._ORPHAN_PY_WHITELIST):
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
            try:
                with open(os.path.join(proc, str(p), 'wchan')) as _wf:
                    return _wf.read().strip()[:64]
            except OSError:
                return ''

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
        """单飞守护线程执行 scan_d_zombies（默认超时 10s）：若目标进程某线程持 mmap_lock 卡死在 NFS 缺页，
        绝不阻塞 monitor 主循环（采样 / kill 升级 / 心跳），超时沿用上一轮结果并单次告警。"""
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

    # ------------------------------------------------------------ 与 hub 同步
    def heartbeat(self):
        self.seq += 1
        running = {}
        for aid, j in self.jobs.items():
            running[aid] = dict(pid=j.get('pid'), t0=j.get('t0'), busy=j.get('busy'), vram_gib=j.get('vram_gib'), pss_gib=j.get('pss_gib'),
                                ckpt_ts=j.get('ckpt_ts'), receipt=self.receipt(j), progress_age_s=j.get('progress_age_s'),
                                cpu_now=j.get('cpu_cores'))       # 11-21：此刻实际用核（hub 的 CPU 借出/恢复用）
        for aid in self.waiting:
            running[aid] = dict(pid=None, waiting='stage')
        c = self.cfg
        return dict(seq=self.seq, pool=c.get('pool', 'pool:' + self.host), cpu=self.cpu_cap(), ram_gib=c.get('ram_gib', 0),
                    paused=self.paused(), caps=self.caps, cards=self.cards(), running=running, agent_sha=self.sha,
                    acquire_cost=c.get('acquire_cost', 0), boot_s=c.get('boot_s', 0), quota_group=c.get('quota_group', ''),
                    release_idle_s=c.get('release_idle_s', 600), mem=getattr(self, 'memrow', None), shared_pools=c.get('shared_pools', []),
                    cpu_phys=(getattr(self, 'cpu_view', (None, None))[1] or os.cpu_count() or 0),
                    load1m=getattr(self, 'host_load1m', None),
                    d_zombies=getattr(self, 'd_zombies', None) or [],
                    disk_write_err=getattr(self, '_disk_write_err', None),
                    io_health=getattr(self, 'io_health', None),
                    pause_reason=self.pause_reason())

    def cpu_cap(self):
        """CPU 记账上限。用户 11-18 02:2x：“CPU 应该都能提到满……CPU 100% 占用也没任何问题”。
        cpu_auto（共享机）：我们已声明/实测的核数 + 机器此刻空着的核数（总核数 − 1 分钟负载 − 余量），
        别人不用的 CPU 全拿来用，别人负载上来时自动让出；cfg 的 cpu 是保底，cpu_max 是封顶。
        11-21 用户批准 CPU 过载软刹车：整机 1 分钟负载 ≥ cpu_overload_mult×物理核（缺省 1.35，如 vol 128 核负载 ≥173）时，
        把记账上限收紧到本机在跑作业的当前用核，防止新作业继续往已雪崩的机器上堆，自然分流到空闲机器。"""
        c = self.cfg
        base = float(c.get('cpu', os.cpu_count() or 1))
        ours = sum(max(float(j.get('cpu') or 1), float(j.get('cpu_cores') or 0)) for j in self.jobs.values())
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
            floor = float(c.get('cpu_overload_floor', 1.0))
            cap = round(min(cap, max(floor, ours)), 1)
        return cap

    def sync(self, wait):
        with self.lock:
            events, acks, hb = list(self.outbox), sorted(self.acks), self.heartbeat()
        try:
            resp = self.client.call('POST', '/v1/poll', dict(host=self.host, hb=hb, events=events, acks=acks, wait=wait), timeout=wait + 20)
        except Exception:  # noqa: BLE001 — 断线：作业照跑，结果留在本地 outbox
            self.connected = False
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
            if self.cfg.get('slot_mode') == 'reserve' and c.get('gpu') is not None and self.cfg.get('gpus_file'):
                booked = {str(k) for k in (_read_json(self.cfg['gpus_file'], {}) or {})}
                if str(c['gpu']) not in booked:      # 2026-11-18 红线：没预约到的卡一律不启动
                    self.emit('exit', attempt=c['attempt'], rc=None, reason=f"lost: gpu {c['gpu']} not booked on this host")
                    return
            csig = self._code_sig(c)
            if csig and not c.get('_code_ready') and not self._code_is_ready(c, csig):
                # 11-20 22:5x：快照下载/Git 展开挪到后台线程（慢链路上不卡心跳）；期间作业挂在 waiting，完成后再走一遍检查
                key = 'code:' + csig
                self.stages.setdefault(key, 'pending')
                self.waiting[c['attempt']] = dict(c, wait_stage=[key])
                threading.Thread(target=self._prep_code, args=(c,), daemon=True).start()
                return
            miss = [f for f in c.get('needs_files') or [] if not os.path.exists(os.path.join(self.work, f))]
            if miss:      # 2026-11-18：声明的代码/输入文件本机没有 → 退回 hub 改派别的机器（不算失败、不耗重试）
                self.acks.add(c['id']) if c.get('id') else None
                self.emit('exit', attempt=c['attempt'], rc=None, reason='lost: needs_files missing on host: ' + ','.join(miss[:3]))
                return
            if c.get('env'):      # 11-20 # env=<tag>：XP_PY 用该环境；本机没有就退回 hub 改派（绝不回落主机默认 XP_PY）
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
                try:
                    os.killpg(j['pid'], signal.SIGTERM)
                except (ProcessLookupError, TypeError):
                    pass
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

    def local_env_dirs(self):
        """本机高速盘虚拟环境镜像目录（按优先级）：配置 local_env_dirs / local_env_dir，其次 <agent.root>/local_envs。"""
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
        """环境解释器：优先本机高速盘已验签镜像（local_env_dirs/<tag>/bin/python + .env_ok），再回落 hub 副本路径与 $XP_DATA/<tag>。"""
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
        """传输由目标机执行：rsync 限速（远端 src=host:path）或本地复制，逐文件 sha256 核对后登记。"""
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
            '# xkernel WSL netns guard: refuses CLONE_NEWNET (rtnl_lock deadlock)\n'
            '# without silently weakening network-isolation experiment contracts.\n'
            f'REAL_BWRAP={shlex.quote(str(resolved or ""))}\n'
            'if [ -z "$REAL_BWRAP" ] || [ ! -x "$REAL_BWRAP" ]; then\n'
            '  echo "[xkernel] WSL netns guard: real ELF bwrap not found ($REAL_BWRAP)" >&2\n'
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
            '  echo "[xkernel] WSL netns guard: network namespace creation is forbidden on this host; add # requires_cap=netns to run on native Linux, or enforce offline isolation via seccomp with explicit --share-net." >&2\n'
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

    def runtime_dir(self):
        # 2026-11-18：移植 v3 的 torch 启动钩子（按申请量 set_per_process_memory_fraction、限线程、采显存），拼卡时防互相挤爆
        d = self.path('runtime')
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, 'sitecustomize.py')
        if not os.path.exists(p) or open(p).read() != TORCH_STARTUP:
            with open(p + '.tmp', 'w') as f:
                f.write(TORCH_STARTUP)
            os.replace(p + '.tmp', p)
        return d

    def cpu_grant(self, c):
        """弹性核数（用户 11-18 22:0x：“申请任务时不要这么保守，现在都是几个核，太少了”）。
        作业声明的 --cpu 是下限；启动时机器空着的核（按实测忙闲，容器按配额核数）分一半给它，封顶 cpu_burst_max（缺省 16）。
        近 2 分钟刚加给别的作业、还没跑起来的核先扣掉，免得一批作业同时启动都按同一份空闲抢。cfg cpu_burst=false 关闭。
        11-21 用户批准两道防雪崩上限：① 1 分钟负载 ≥ cpu_burst_load_max×物理核（缺省 0.75）时熔断弹性加核；
        ② 同卡叠放 k>1 个 GPU 作业时，弹性核封顶按 物理核/卡数/k 均分（如 vol 128 核 8 卡叠 3 个 → 每作业弹性上限 5 核，不再各给 16 核）。"""
        cfg, declared = self.cfg, float(c.get('cpu', 1) or 1)
        gpu = (c.get('gpu_gib') or 0) > 0 and c.get('gpu') is not None
        if gpu:                                       # 11-19 用户钉死：每个 GPU 作业最少 4 核，平时 8 核
            declared = max(declared, float(cfg.get('gpu_cpu_min', 4)))
        if c.get('cpu_calibrated') or not cfg.get('cpu_burst', True) or cfg.get('exec_wrapper'):
            return declared                           # 2026-11-23：hub 已按同族实测下调 CPU 的作业不再弹性拉回 16 核与 16 线程
        busy, cores = getattr(self, 'cpu_view', (None, None))
        if busy is None or not cores:
            return declared
        load1m = getattr(self, 'host_load1m', None)
        load_max = float(cfg.get('cpu_burst_load_max', 0.75))
        now = time.time()
        with self.lock:
            recent = sum(j.get('cpu_extra', 0) for j in self.jobs.values() if now - j.get('t0', 0) < 120)
            same_card = (1 + sum(1 for j in self.jobs.values() if j.get('gpu') is not None and str(j['gpu']) == str(c['gpu']))) if gpu else 1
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
        """单张 GPU 当前可供我方全部作业使用的安全显存天花板（已扣他人 10m 峰值与余量，受 gpus_file 约束）。"""
        g = (getattr(self, 'gpus', None) or {}).get(str(g_id)) or {}
        total = float(g.get('total_gib', self.cfg.get('gpu_total_gib', 24.0)) or 24.0)
        cap_ov = self._pol('gpu_cap_gib', None)
        lim = min(float(g.get('limit_gib', total)), float(cap_ov)) if cap_ov is not None else float(g.get('limit_gib', total))
        margin = float(self._pol('gpu_margin_gib', 2.0))
        s = (getattr(self, 'gs', None) or {}).get(str(g_id))
        mine = [j for j in (getattr(self, 'jobs', None) or {}).values() if str(j.get('gpu')) == str(g_id)]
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
        """2026-11-29（用户拍板）：全卡型通用动态瞬时显存弹性上限（无 >24G 门槛）。
        XP_ALLOC_GIB 保持申报稳态值 gib 不变；PyTorch set_per_process_memory_fraction 按本卡当前未预约安全余量的 75%
        与 max(0.5*gib, min(8G, 0.25*total)) 取小做瞬时尖峰缓冲，既防误杀 float64/cuDNN 尖峰，又不撑爆邻居或掩盖内存泄漏。"""
        gib = float(c.get('gpu_gib') or 0.0)
        if gib <= 0 or c.get('gpu') is None:
            return 0.0
        if c.get('vram_strict_cap') or self.cfg.get('vram_burst') is False:
            return gib
        gids = [x.strip() for x in str(c['gpu']).split(',') if x.strip()]
        if not gids:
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
        """同卡叠进新作业或他人显存上涨时，刷新每作业 _cap.json 让运行时采样线程平滑回落硬上限。"""
        if self.cfg.get('vram_burst') is False:
            return
        for j in list(self.jobs.values()):
            gib = float(j.get('gpu_gib') or 0.0)
            if gib <= 0 or j.get('gpu') is None:
                continue
            gid = str(j['gpu']).split(',')[0].strip()
            gpus_map = getattr(self, 'gpus', None) or {}
            total = float((gpus_map.get(gid) or {}).get('total_gib', self.cfg.get('gpu_total_gib', 24.0)) or 24.0)
            cap = self.vram_grant(j)
            if abs(cap - float(j.get('vram_cap_gib') or 0.0)) >= 0.25:
                j['vram_cap_gib'] = cap
                self._write_vram_cap_file(j.get('name'), cap, total)

    def job_environment(self, c):
        cfg, gib = self.cfg, c.get('gpu_gib', 0)
        cpu = c['cpu_granted'] = self.cpu_grant(c)
        env = dict(os.environ, **cfg.get('env', {}))
        env.update(cfg.get('env_by_line', {}).get(c.get('line', ''), {}))
        gpus_map = getattr(self, 'gpus', None) or {}
        gid0 = str(c.get('gpu') or '').split(',')[0].strip()
        total = (gpus_map.get(gid0) or {}).get('total_gib', cfg.get('gpu_total_gib', 24.0))
        cap_gib = c['vram_cap_gib'] = self.vram_grant(c) if (gib and c.get('gpu') is not None) else float(gib or 0.0)
        frac_s = f'{min(1.0, cap_gib / total):.4f}' if (cap_gib and total) else '0.0000'
        if cap_gib > 0 and not cfg.get('exec_wrapper'):
            self._write_vram_cap_file(c.get('name'), cap_gib, total)
        cpu_s = str(int(cpu) if float(cpu).is_integer() else cpu)
        job_base = re.sub(r'-r\d+$', '', str(c['name'] or ''))
        env.update(XP_MACHINE=cfg.get('job_machine', self.host), XP_WORK=self.work, XP_JOB=c['name'], XP_JOB_BASE=job_base, XP_CPU=cpu_s, XP_CPU_DECLARED=str(c.get('cpu', 1)), XP_GPU_GIB=str(gib),
                   XP_GPU_BURST_GIB=str(cap_gib), XP_GPU_FRACTION=frac_s, SM_GPU_FRACTION=frac_s, WIN_GPU_GIB=str(gib),
                   CUDA_VISIBLE_DEVICES=str(c['gpu']) if c.get('gpu') is not None else '',
                   JOB_PROGRESS=self.path('progress', c['name'] + '.json'), XP_PEAK_FILE=self.path('peaks', c['name'] + '.peak.json'),
                   XP_MEMORY_DIR=self.path('memory', c['name']), XK_CHECKPOINT_FILE=self.path('checkpoints', c['name'] + '.json'),
                   XK_TASK=c.get('task', c['name']), XK_ATTEMPT=c.get('attempt', ''),
                   XK_GIT_COMMIT=str(c.get('git_commit') or ''), XK_GIT_DIFF_SHA=str(c.get('git_diff_sha') or ''))
        # 2026-11-23：补齐 OpenBLAS/BLIS/NumExpr/Tokenizer 全家桶线程上限与被动等待，彻底消除多 worker BLAS/libgomp 线程雪崩
        for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NUM_THREADS',
                  'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
            env.setdefault(k, cpu_s)
        env.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
        env.setdefault('TOKENIZERS_PARALLELISM', 'false')
        # 2026-11-27（用户拍板，调度治理 8）：治慢盘冷启动 STAT=Dl——PYTHONDONTWRITEBYTECODE=1 让共享盘上每次冷启动都重新编译源码，
        # 默认清掉；.pyc 缓存改指向本人专属的本地 /tmp（0700，只作用于 agent 派出的作业进程，不影响共享机其他用户）。
        # 要保留旧行为：配置 keep_no_bytecode 或环境变量 XK_KEEP_NO_BYTECODE=1；已显式设 PYTHONPYCACHEPREFIX 的不覆盖。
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
                   XP_CARD_TIER=self.gpus.get(str(c.get('gpu')), {}).get('tier', ''))      # v3 契约补齐（r196 作业依赖 XP_ALLOC_GIB）
        if c.get('xp_py'):                    # 11-20 # env=<tag>
            env['XP_PY'] = c['xp_py']
            # 11-21：环境的 bin/ 放到 PATH 最前（不解析软链接：bin/python 常指向共享解释器）。否则环境里的命令行工具
            # （ninja、nvcc 包装等）子进程找不到——sm674 在 h200 上 flashinfer JIT 报 FileNotFoundError: 'ninja'。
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
        if self.work and self.work not in pp:
            pp.append(self.work)              # 2026-11-23：兜底让 tools.perf_kit 在所有机器可直接 import
        env['PYTHONPATH'] = os.pathsep.join(pp)
        return env
    job_env = job_environment

    def launch(self, c):
        aid, now = c['attempt'], time.time()
        env = self.job_environment(c)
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
            # 远程执行主机（Colab）：本机只跑一个驱动进程，由它把脚本和声明的输入送到远端执行并取回产物
            if c.get('array'):
                self.emit('exit', attempt=aid, rc=2, reason='array tasks are not supported on remote-exec host')
                return
            env['XK_NEEDS_FILES'] = json.dumps(sorted(set(c.get('needs_files') or []) | set(c.get('code') or [])))
            env['XK_DRIVE_INPUTS'] = ','.join(c.get('drive_inputs') or [])
            env['XK_EST_S'] = str(c.get('est_s') or '')
            shim = self.path('scripts', aid + '.wrap.sh')
            with open(shim, 'w') as f:
                f.write('exec ' + ' '.join(shlex.quote(str(x)) for x in self.cfg['exec_wrapper']) + ' ' + shlex.quote(sp) + '\n')
            sp = shim
        j = dict(attempt=aid, task=c['task'], name=c['name'], t0=now, gpu=c.get('gpu'), gpu_gib=c.get('gpu_gib', 0), cpu=c.get('cpu', 1),
                 line=c.get('line', ''), array=c.get('array', False), proto=c.get('item_proto', 'env'), resumable=c.get('resumable'),
                 filler=c.get('filler'), checkpoint_files=c.get('checkpoint_files') or [], script=sp, rcpt={},
                 cpu_granted=c.get('cpu_granted'), cpu_extra=max(0.0, float(c.get('cpu_granted') or 0) - float(c.get('cpu', 1) or 1)))
        self.jobs[aid] = j
        if j['array']:
            j['_drain'] = threading.Event()
            threading.Thread(target=self.worker, args=(j, env), daemon=True).start()
            while 'pid' not in j and not j.get('ended'):
                time.sleep(0.005)
        else:
            rcf = self.path('running', aid + '.rc')
            try:
                with open(self.path('logs', c['name'] + '.log'), 'ab') as log:
                    p = subprocess.Popen(self.nice_prefix(j) + ['bash', '-c', WRAP, sp, rcf], cwd=self.work, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            except OSError as e:
                now_e = time.time()
                prev = getattr(self, '_disk_write_err', None)
                since = float(prev.get('since') or now_e) if isinstance(prev, dict) else now_e
                self._disk_write_err = dict(since=round(since, 1), ts=round(now_e, 1), label='job_log', errno=getattr(e, 'errno', None), err=str(e)[:180])
                p = subprocess.Popen(self.nice_prefix(j) + ['bash', '-c', WRAP, sp, rcf], cwd=self.work, env=env, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            self.procs[aid], j['pid'], j['rcf'] = p, p.pid, rcf
            self.watch_exit(p)
        self.save_job(j)
        self.emit('started', attempt=aid, pid=j.get('pid'), ts=now)

    def watch_exit(self, p):
        """实时上报：单作业进程一退出就叫醒 monitor（reap 照旧在 monitor 里做，这里只等待、不改状态）。
        每个在跑作业多一个阻塞在 wait() 上的轻量线程，不占 CPU。"""
        def w():
            try:
                p.wait()
            except Exception:  # noqa: BLE001 — 等待失败就退回按 sample_s 轮询
                pass
            self.wake.set()
        threading.Thread(target=w, daemon=True).start()

    # ------------------------------------------------------------ TaskArray Worker：常驻进程逐片拉取
    def lease(self, j):
        while not j.get('draining') and not j.get('term_at'):
            try:
                r = self.client.call('GET', f"/v1/items/{j['task']}?worker={j['attempt']}", timeout=15)
                return r.get('item')
            except Exception:  # noqa: BLE001 — 断线时不领新片，等重连
                time.sleep(1.0)
        return None

    def report_item(self, j, i, rc, elapsed):
        try:
            self.client.call('POST', f"/v1/items/{j['task']}/{i}", dict(worker=j['attempt'], rc=rc, elapsed=elapsed), timeout=15)
        except Exception:  # noqa: BLE001
            self.emit('item', task=j['task'], i=i, worker=j['attempt'], rc=rc, elapsed=elapsed)

    def worker(self, j, env):
        """stdin 行协议：写入片号一行，作业处理完向 $XK_ACK_FD 写 "<片号> <rc>"，片间进程不退出。
        env 协议（旧脚本）：每片以 XK_ITEM=<片号> 起一次脚本。"""
        log = open(self.path('logs', j['name'] + '.log'), 'ab')
        rc = 0
        try:
            if j['proto'] == 'stdin':
                r_fd, w_fd = os.pipe()
                env = dict(env, XK_ACK_FD=str(w_fd), XK_ITEM_PROTO='stdin')
                p = subprocess.Popen(self.nice_prefix(j) + ['bash', '-c', WRAP_ARRAY, j['script']], cwd=self.work, env=env, stdin=subprocess.PIPE,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(w_fd,), text=True)
                os.close(w_fd)
                acks = os.fdopen(r_fd)
                self.procs[j['attempt']], j['pid'] = p, p.pid
                while p.poll() is None:
                    i = self.lease(j)
                    if i is None:
                        break
                    t0 = j['item_t0'] = time.time()
                    try:
                        p.stdin.write(f'{i}\n')
                        p.stdin.flush()
                    except (BrokenPipeError, OSError):
                        self.report_item(j, i, -1, 0)
                        break
                    line = acks.readline().split()
                    if not line:
                        self.report_item(j, i, -1, time.time() - t0)
                        break
                    self.report_item(j, i, int(line[1]) if len(line) > 1 else 0, time.time() - t0)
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
                    t0 = j['item_t0'] = time.time()
                    p = subprocess.Popen(self.nice_prefix(j) + ['bash', '-c', WRAP_ARRAY, j['script']], cwd=self.work, env=dict(env, XK_ITEM=str(i)),
                                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    self.procs[j['attempt']], j['pid'] = p, p.pid
                    rc_i = p.wait()
                    self.report_item(j, i, rc_i, time.time() - t0)
                    if j.get('term_at'):
                        break
        finally:
            log.close()
            with self.lock:
                j['ended'] = True
                self.finish(j, rc, 'drained' if j.get('draining') else '')

    RUN_LOG_RE = re.compile(r'Review (\S+)/run\.json and stdout-stderr\.log')

    def run_log_tail(self, tail, nbytes=65536):
        """11-27：经 experiments/run.py 包装的作业，真正的 traceback 在 run 目录的 stdout-stderr.log 里，
        agent 自己的作业日志只剩 "Review <run 目录>/run.json and stdout-stderr.log" 一行（pdbench m2a-train-v3-m5-fd 在 1.6 GiB
        校准上限下 CUDA OOM，被记成 rc=1，没触发 gpu_oom_escalate）。这里顺着该行把 run 日志末尾接上；读不到就返回空串。"""
        for m in reversed(list(self.RUN_LOG_RE.finditer(tail))):
            try:
                with open(os.path.join(m.group(1), 'stdout-stderr.log'), 'rb') as f:
                    f.seek(0, 2); f.seek(max(0, f.tell() - nbytes))
                    return f.read().decode(errors='replace')
            except OSError:
                continue
        return ''

    def job_log_tail(self, j, nbytes=65536):
        try:
            with open(self.path('logs', j['name'] + '.log'), 'rb') as f:
                f.seek(0, 2); f.seek(max(0, f.tell() - nbytes))
                tail = f.read().decode(errors='replace')
        except (OSError, KeyError):
            return ''
        return tail + '\n' + self.run_log_tail(tail, nbytes)

    def gpu_oom_line(self, j, nbytes=65536):
        """11-20 #3：作业非 0 退出时扫日志末尾，认出 GPU 显存不足（CUDA OOM / vLLM KV 放不下）返回那一行，否则 ''。
        11-27：run.py 包装的作业再顺着 "Review <run 目录>" 行读 run 目录的 stdout-stderr.log。"""
        tail = self.job_log_tail(j, nbytes)
        for ln in reversed(tail.splitlines()):
            if GPU_OOM_RE.search(ln):
                return ln.strip()[:160]
        return ''

    def import_err_line(self, j, nbytes=65536, last=40):
        """11-20：作业非 0 退出时，日志末尾 last 行内有 ModuleNotFoundError/ImportError 异常行就返回它，否则 ''。"""
        tail = self.job_log_tail(j, nbytes)
        for ln in reversed([x for x in tail.splitlines() if x.strip()][-last:]):
            if IMPORT_ERR_RE.search(ln):
                return ln.strip()[:160]
        return ''

    def missing_file_err_line(self, j, nbytes=65536, last=40):
        """12-03（SF-20261203-2036-bae3）：作业非 0 退出时，日志末尾 last 行内若有指向工作区相对路径的 FileNotFoundError
        （如协议 .md / 配置文件 / 代码文件漏打进 # code=），返回 '<相对路径> | <异常行>'；外部数据大文件或无关路径返回 ''。"""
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
            gpu_id = str(j.get('gpu'))
            aid = j.get('attempt')
            peer_jobs = [
                oid for oid, oj in (getattr(self, 'jobs', None) or {}).items()
                if oid != aid and str(oj.get('gpu')) == gpu_id and not oj.get('term_at')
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
        last_line = last_50[-1].strip() if last_50 else ''
        tail_excerpt = '\n'.join(last_50[-12:])[-500:]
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
        if work and os.path.isdir(work):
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

    def finish(self, j, rc, reason=''):
        aid = j['attempt']
        rcpt = self.receipt(j, final=True)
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
            # 远端执行主机（Colab）约定：75 = 远端会话不可用（VM 死了/连不上），不是作业失败：报 lost，不扣重试、不排除该主机（11-19）
            rc, reason = None, 'lost: remote session unavailable'
        if rc not in (0, None):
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
        self.reap_strays({aid})
        self.jobs.pop(aid, None)
        self.procs.pop(aid, None)
        for p in (self.path('running', aid + '.json'), self.path('running', aid + '.rc')):
            try:
                os.remove(p)
            except OSError:
                pass

    def reap_strays(self, aids=None, min_age=0.0):
        """杀掉脱离作业进程组的残留进程（XK_ATTEMPT 属于 aids；aids=None 时 = 不属于本 agent 在管/待启动的任何尝试）。"""
        if self.cfg.get('exec_wrapper') or self.cfg.get('reap_strays') is False:
            return []
        live = set(self.jobs) | set(self.waiting)
        owner = self.path('checkpoints') + os.sep
        hits = {p: a for p, (a, age) in attempt_procs(owner=owner).items()
                if (a in aids if aids is not None else a not in live) and age >= min_age}
        if hits:
            threading.Thread(target=kill_strays, args=(sorted(hits),), daemon=True).start()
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
            if j.get('term_at') and group_alive(j['pid']):
                continue                 # 包装进程退出了，组里的子进程还在收尾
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
                self.launch(c)

    # ------------------------------------------------------------ 遥测（面板唯一数据源，2026-11-18 用户：面板与调度同源）
    def _cpu_sample(self):
        """(累计忙时 s, 累计总时 s, 核数)：容器有 cgroup 配额时按配额核数算（4v：192 逻辑核里只有 64 核配额）。"""
        quota = None
        try:
            q, per = open('/sys/fs/cgroup/cpu.max').read().split()[:2]
            quota = None if q == 'max' else int(q) / int(per)
        except (OSError, ValueError):
            pass
        if quota:
            us = next(int(l.split()[1]) for l in open('/sys/fs/cgroup/cpu.stat') if l.startswith('usage_usec'))
            return us / 1e6, time.time() * quota, quota
        if not os.path.exists('/proc/stat'):      # macOS（单测在笔记本上跑）：没有 /proc，CPU 忙时记 0，不让整轮遥测失败
            return 0.0, time.time() * (os.cpu_count() or 1), float(os.cpu_count() or 1)
        v = list(map(int, open('/proc/stat').readline().split()[1:]))
        hz = os.sysconf('SC_CLK_TCK')
        return (sum(v) - v[3] - v[4]) / hz, sum(v) / hz, float(os.cpu_count() or 1)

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
        exe = src.split(':', 1)[1]
        out = subprocess.run([exe, '--query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu,name,uuid',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout   # vol 偶发卡 20 s：短超时，少断一段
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
        """每卡我们/他人显存。容器（device_pids_foreign）看到的是宿主 PID，无法按进程归属：exact=False，由 hub 侧按作业记账。"""
        exe = self.cfg.get('gpu_source', '').split(':', 1)[1] if self.cfg.get('gpu_source', '').startswith('nvidia-smi:') else None
        if not exe or self.cfg.get('device_pids_foreign'):
            return {}
        out = subprocess.run([exe, '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=30).stdout
        me, mine_pg = os.getuid(), {j.get('pid') for j in self.jobs.values()}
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
                pg = job_group(pid, mine_pg)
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
        prev, fails = None, 0
        gpx = dict(uu={}, gp={}, ts=0.0)
        gp_ev = threading.Event()
        last_used, last_jids, last_gp_trig = {}, None, 0.0

        def gproc_loop():       # 逐进程归属扫描在大机器上可能要几秒到十几秒：单独线程，不拖慢每秒采样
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
        # 采样与发送分开（2026-11-18）：vol/4v 到 hub 的反向隧道会周期性卡约 10 s，原来 POST 堵住整个循环，
        # 这几秒的采样直接丢失。现在每秒照常采样，发送线程只发最新一份，并附近 30 s 的精简样本（recent），
        # 记录器据此补写卡住期间的读数。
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
                except Exception as e:  # noqa: BLE001 — 遥测失败不影响调度与作业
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
                # 2026-11-27: wake _gproc immediately when VRAM shifts >=256 MiB, active jobs change, or on startup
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
                try:
                    self.host_load1m = round(os.getloadavg()[0], 2)
                except OSError:
                    self.host_load1m = None
                prev = cur
                avail, total = effective_available_gib()
                disks = []
                for d in [self.cfg.get('disk_path')] + list(self.cfg.get('disk_paths') or []):
                    if d:
                        try:
                            u = shutil.disk_usage(d)
                            disks.append(dict(path=d, total_gb=u.total / 2**30, free_gb=u.free / 2**30))
                        except OSError:
                            pass
                with self.lock:
                    names = [j['name'] for j in self.jobs.values()]
                    cbj = {j['name']: j.get('cpu_cores') for j in self.jobs.values() if j.get('cpu_cores') is not None}
                    cgj = {j['name']: j.get('cpu_granted') or j.get('cpu') for j in self.jobs.values()}
                prog = {}
                for n in names:
                    pr = _read_json(self.path('progress', n + '.json'))
                    if isinstance(pr, dict):
                        prog[n] = pr
                body = dict(host=self.host, ts=t0, gpus=gpus, gproc=gp, gproc_ts=gp_ts, cpu_busy_pct=busy, cpu_cores=cur[2],
                            nproc=os.cpu_count(), load1=os.getloadavg()[0], mem_total_gb=total, mem_avail_gb=avail, disks=disks,
                            progress=prog, own_whole=bool(self.cfg.get('own_whole')),
                            cpu_own_cores=getattr(self, 'own_cpu_cores', None), mem_own_gb=getattr(self, 'own_mem_gib', None),
                            cpu_by_job=cbj, cpu_grant_by_job=cgj)
                recent.append(dict(ts=t0, cpu=busy, g=[[g['i'], g['used'], g['util']] for g in gpus]))
                del recent[:-30]
                body['recent'] = list(recent)
                box['body'] = body
                ev.set()
                fails = 0
            except Exception as e:  # noqa: BLE001 — 遥测失败不影响调度与作业
                fails += 1
                if fails in (1, 10) or fails % 300 == 0:
                    print(json.dumps(dict(event='telemetry_error', error=repr(e)[:200], fails=fails)), flush=True)
            time.sleep(max(0.2, period - (time.time() - t0)) if fails < 5 else min(60, period * fails))

    def monitor(self):
        # 实时上报（2026-11-20）：两种节拍。
        #   * 被 self.wake 叫醒（emit / 作业进程退出）：只做便宜的 reap + sync(0)，作业结束→hub 约 0.1 s；
        #   * 每 sample_s：完整采样（nvidia-smi、PSS 扫描、内存熔断、SIGKILL 升级），与原来相同，开销不变。
        caps_ts, last_full, period = 0.0, 0.0, float(self.cfg.get('sample_s', 5))
        while True:
            self.wake.clear()
            now = time.time()
            full = now - last_full >= period
            try:
                if full:
                    # 11-27（qiancpu 心跳失联 ~50 分钟）：PSS 扫描（/proc/<pid>/smaps_rollup）对 mmap 大页缓存的训练进程要几十秒到数分钟，
                    # 原来整个 sample 都在 self.lock 里，sync 线程拿不到锁，hub 看到的心跳一直是 STALE。现在锁外先扫、锁内只用结果。
                    with self.lock:
                        pids = [j['pid'] for j in self.jobs.values() if j.get('pid')]
                    try:
                        self._mem_pre = group_mem_gib(pids)
                    except Exception:  # noqa: BLE001 — 扫描失败退回锁内扫描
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
                                os.killpg(j['pid'], signal.SIGKILL)
                                j['kill_at'] = now
                            if not j.get('array'):
                                self.save_job(j)
                if full and now - getattr(self, '_strays_ts', 0) > float(self.cfg.get('strays_s', 300)):
                    self._strays_ts = now        # 兜底：agent 重启前结束的作业留下的残留（不属于在管尝试、已活 ≥ 10 分钟）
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
            except Exception as e:  # noqa: BLE001 — 采集失败不影响在跑作业
                print(json.dumps(dict(event='monitor_error', error=repr(e)[:300])), flush=True)
            self.wake.wait(max(0.05, period - (time.time() - last_full)))

    def _code_sig(self, c):
        gc = str(c.get('git_commit') or '').strip()
        gd = str(c.get('git_diff_sha') or '').strip()
        cs = str(c.get('code_sha') or '').strip()
        if gc:
            return 'git-' + gc[:16] + ('-' + gd[:12] if gd else '') + ('-' + cs[:12] if cs and not gd else '')
        return cs

    def _read_head_sig(self):
        try:
            return open(self.path('code', 'HEAD.sig')).read().strip()
        except OSError:
            return ''

    def _code_is_ready(self, c, csig):
        if not csig:
            return True
        if c.get('git_commit'):
            return os.path.exists(self.path('code', csig + '.applied')) and self._read_head_sig() == csig
        return os.path.exists(self.path('code', csig + '.applied'))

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
        """校验代码快照成员路径并准备父目录（兼容 NAS 工作区目录软链，自愈跨机残留的悬空目录软链，拒绝越界软链）。"""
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
                    # 跨机 Git 跟踪的外部盘悬空目录软链：转为本机普通目录，防止 makedirs 抛 FileExistsError/FileNotFoundError
                    try:
                        os.unlink(cur)
                    except OSError:
                        pass
                    os.makedirs(cur, exist_ok=True)
            else:
                os.makedirs(cur, exist_ok=True)
        return os.path.join(cur, parts[-1]), None

    def _apply_tar_stream(self, tf):
        """将 tarfile 流原子落盘到 self.work（字节相同不重写，在跑作业已打开文件与未跟踪产物目录完全不受影响）。"""
        work = os.path.realpath(self.work)
        n = 0
        for m in tf:
            if not m.isfile():
                continue
            dst, perr = self._prepare_safe_code_dst(work, m.name)
            if perr:
                return None, perr
            if os.path.islink(dst):
                os.unlink(dst)
            fobj = tf.extractfile(m)
            if fobj is None:
                continue
            body = fobj.read()
            try:
                if open(dst, 'rb').read() == body:
                    continue
            except OSError:
                pass
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst + '.xk-tmp', 'wb') as f:
                f.write(body)
            os.chmod(dst + '.xk-tmp', m.mode & 0o777 or 0o644)
            os.replace(dst + '.xk-tmp', dst)
            n += 1
        return n, None

    def _sync_git_commit(self, commit):
        """从本机裸镜像 ~/.xkernel/git-mirror/*.git 展开指定 commit 到 self.work；成功返回 (True, None)，无此 commit 返回 (False, why)。"""
        import tarfile
        if not re.fullmatch(r'[0-9a-f]{7,40}', commit or ''):
            return False, 'invalid commit'
        mirror = self._find_git_mirror()
        if not mirror:
            return False, 'no local git mirror'
        chk = subprocess.run(['git', '--git-dir', mirror, 'cat-file', '-e', commit + '^{commit}'],
                             capture_output=True, timeout=10)
        if chk.returncode != 0:
            return False, f'commit {commit[:12]} not in mirror'
        p = subprocess.Popen(['git', '--git-dir', mirror, 'archive', '--format=tar', commit],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        err = None
        try:
            with tarfile.open(fileobj=p.stdout, mode='r|') as tf:
                _n, err = self._apply_tar_stream(tf)
        except Exception as e:  # noqa: BLE001
            err = f'{type(e).__name__}: {e}'[:200]
        finally:
            try:
                p.stdout.close()
            except OSError:
                pass
            rc = p.wait(timeout=120)
            stderr = p.stderr.read().decode(errors='replace')[-160:]
            p.stderr.close()
        if err:
            return True, err
        if rc != 0:
            return True, f'git archive rc={rc}: {stderr}'
        return True, None

    def sync_job_code(self, c):
        """2026-11-30：优先用本机 Git 裸镜像按 git_commit + git_diff_sha 秒级展开全仓代码；镜像尚未同步到该 commit 时自动回落 code_sha。"""
        csig = self._code_sig(c)
        if not csig:
            return None
        with self.lock:
            apply_lk = self.__dict__.setdefault('_code_apply_lock', threading.Lock())
        with apply_lk:
            if self._code_is_ready(c, csig):
                return None
            gc = str(c.get('git_commit') or '').strip()
            gd = str(c.get('git_diff_sha') or '').strip()
            cs = str(c.get('code_sha') or '').strip()
            if gc:
                found, gerr = self._sync_git_commit(gc)
                if found and gerr:
                    return gerr
                if found:
                    if gd:
                        derr = self._sync_code(gd, force=True)
                        if derr:
                            return 'git diff ' + derr
                    os.makedirs(self.path('code'), exist_ok=True)
                    open(self.path('code', 'HEAD.sig'), 'w').write(csig)
                    open(self.path('code', csig + '.applied'), 'w').write('git')
                    return None
                if not cs:
                    return gerr or f'commit {gc[:12]} unavailable and no code_sha fallback'
            err = self.sync_code(cs) if cs else None
            if err:
                return err
            if gd and gd != cs:
                derr = self._sync_code(gd, force=True)
                if derr:
                    return 'git diff ' + derr
            if gc:
                os.makedirs(self.path('code'), exist_ok=True)
                open(self.path('code', 'HEAD.sig'), 'w').write(csig)
                open(self.path('code', csig + '.applied'), 'w').write('fallback')
            return None

    def _prep_code(self, c):
        err = self.sync_job_code(c)
        with self.lock:
            if self.waiting.pop(c['attempt'], None) is None:
                return                                   # 等待期间已被 kill/drain
            if err:      # 拉不到/校验不过：退回 hub 改派（不耗重试）
                self.acks.add(c['id']) if c.get('id') else None
                self.emit('exit', attempt=c['attempt'], rc=None, reason='lost: code snapshot ' + err)
                return
            self.handle(dict(c, _code_ready=True))

    def sync_code(self, sha):
        with self.lock:
            lk = self.__dict__.setdefault('_code_locks', {}).setdefault(sha, threading.Lock())
        with lk:                                         # 同一快照多个作业同时到：只下载一次
            return self._sync_code(sha)

    def _sync_code(self, sha, force=False):
        """作业代码快照（2026-11-18）：从 hub 拉 <sha>.tgz（本机缓存），核 sha256 后展开到工作区——内容不同的文件才写，
        先写临时文件再原子替换（在跑作业已打开的文件不受影响）。返回 None 或错误说明。"""
        import io, tarfile
        cache = self.path('code', sha + '.tgz')
        done = self.path('code', sha + '.applied')
        if os.path.exists(done) and not force:
            return None
        try:
            if os.path.exists(cache):
                data = open(cache, 'rb').read()
            else:
                # 11-20 22:5x：慢链路（whu/h200/vol 经隧道）拉几十 MB 快照常被中途掐断（IncompleteRead/ConnectionReset/URLError），
                # 原来一次失败就 lost 改派，rppg r251 连重提 4 版；现在原地重试 4 次（5/15/45 s 退避），全失败才报错
                data, last = None, None
                for i, wait in enumerate((0, 5, 15, 45)):
                    time.sleep(wait)
                    try:
                        data = self.client.call('GET', '/v1/code/' + sha, timeout=300, raw=True)
                        break                                    # 完整收到（sha 不符在下面直接报，不重试）
                    except Exception as e:  # noqa: BLE001     # 中途断开（IncompleteRead 等）才重试
                        last = f'{type(e).__name__}: {str(e)[:120]}'
                if data is None:
                    return f'{last} after 4 tries'
            if hashlib.sha256(data).hexdigest() != sha:
                return 'sha256 mismatch'
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            if not os.path.exists(cache):
                with open(cache + '.tmp', 'wb') as f:
                    f.write(data)
                os.replace(cache + '.tmp', cache)
            with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tf:
                n, err = self._apply_tar_stream(tf)
            if err:
                return err
            open(done, 'w').write(str(n))
            return None
        except Exception as e:  # noqa: BLE001
            return f'{type(e).__name__}: {e}'[:200]

    def self_update(self, want):
        """hub 下发 agent_sha：校验后原子替换自身并 exec（作业进程组独立会话，不受影响）。数组 Worker 在跑时推迟。"""
        if any(j.get('array') for j in self.jobs.values()):
            return
        try:
            code = self.client.call('GET', '/v1/agent', raw=True)
        except Exception:  # noqa: BLE001
            return
        if hashlib.sha256(code).hexdigest() != want:
            return
        me = os.path.abspath(__file__)
        with open(me + '.new', 'wb') as f:
            f.write(code)
        os.replace(me + '.new', me)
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
        self._mem_pre = {}      # 11-27：启动首轮不做 PSS 扫描（大 mmap 作业上要数分钟，期间 agent 不上报）；monitor 第一轮会补上
        self.sample(time.time())
        threading.Thread(target=self.monitor, daemon=True).start()
        threading.Thread(target=self.telemetry_loop, daemon=True).start()
        print(json.dumps(dict(event='agent_start', host=self.host, sha=self.sha[:12], adopted=sorted(self.jobs))), flush=True)
        # 断线重连：指数退避 5 s → 30 s，连上即清零。hub 走本机反向隧道端点，重试很便宜；
        # 原上限 300 s 让 11-18 13:47 隧道恢复后 4v/qiancpu 又多失联约 5 分钟。
        lo = backoff = self.cfg.get('retry_min_s', 5)
        while True:
            try:
                ok = self.sync(self.cfg.get('poll_wait_s', 25))
            except Exception as e:  # noqa: BLE001 — 兜底：任何瞬态异常（含 EDQUOT/ENOSPC）不得令主循环崩溃
                ok = False
                _safe_log(dict(event='sync_error', error=repr(e)[:240]))
            if ok:
                backoff = lo
            else:
                time.sleep(backoff)
                backoff = min(backoff * 2, self.cfg.get('retry_max_s', 30))


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: agent.py agent.json')
    Agent(sys.argv[1]).main()
