#!/usr/bin/env python3
"""Colab 作为 xkernel 的按需虚拟机器（主机 colab，pool:drive），2026-11-18 调度负责人 fb72fe6d。

在 hub-host 上运行；Colab CLI 凭据只在本机 CLI 私有目录，不进日志、不上 VM。
  acquire IDX  hub 预约命令：底线（compute_policy.json colab.cu_floor，用户定 100 CU）与并发上限检查 → colab new →
               核对会话清单 → 登记 sessions.json / up.json（colab agent 的 gpus_file）/ v3 认领文件（面板显示、v3 看门狗不误停）
  release IDX  停会话并核对已从清单消失 → 记账 ledger.jsonl（估算 CU + 前后实测余额）→ 撤登记
  run SCRIPT   作业驱动（colab agent 的 exec_wrapper）：脚本 + needs_files 打包（≤ max_stage_gib，逐文件 sha256 清单）→
               分块上传 → VM 上核对后执行 → 取回声明的 outputs（sha256 核对）→ 以作业退出码退出
  reap         安全网（cron 每 5 分钟）：停掉不在登记表里的 xk-colab-* 会话，以及无驱动进程且 15 分钟没活的登记会话
  status       打印会话与余额（不含凭据）
护栏在 solver.py（只接 requires_cap=colab 的 GPU 作业、>6 h 且不可续跑不上、同族 60 s 稳定前不扇出、同时只开一台）。
"""
from __future__ import annotations
import argparse, contextlib, fcntl, fnmatch, hashlib, json, os, re, shutil, signal, subprocess, sys, tarfile, tempfile, time
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
STATE = Path(os.environ.get('XK_COLAB_DIR', os.path.expanduser('~/.xkernel/colab')))
POLICY = WS / 'tools/scripts/compute_policy.json'
BALANCE = WS / '_dashboard/colab-tranches.json'
CLAIMS = WS / '_xpool/colab-claims'
# 卡槽：index -> (Colab 加速器, 可用显存 GiB, CU/小时)。速率来自 2026-11-05 实测（A100 6.73）与 v3 记账（L4 1.94）。
SLOTS = {'0': ('L4', 22.0, 1.94), '1': ('L4', 22.0, 1.94), '2': ('A100', 38.0, 6.73)}
HIGH = ('A100', 'G4', 'H100')
PART = 2 * 1024**2                      # 单次 CLI 上传块（0.7.5 一次发整文件 base64）。11-19：32 MiB 块在 hub-host 上行慢时 150 s 超时，改 8 MiB + 每块重试 3 次
RC_ENV = 79                             # 11-20：VM 上按 # env=<tag> 建/恢复环境或探针失败（清楚的独立退出码，不混进 76；hub 走退避并告警）
ENV_CACHE = 'phd-data/xk-envs'          # 11-20：环境缓存 phd-data/xk-envs/<tag>/<tag>-<lock sha 前 16 位>.tar.zst（venv + uv python，VM 首次建好后上传）
RC_STAGE = 76                           # 11-19：上传/准备失败（代码包没传完、Drive 拉取失败、闲置回收打断）。hub 记入同族 Colab 失败，连续 2 次停派 Colab
UP_BPS = 0.2 * 2**20                    # 11-19 17:11 NET 告警：两槽同时直传 22 MiB 代码包打满 hub-host 上行（约 1 MB/s），DNS/ssh/hub 跟着断；限速 + 跨进程串行，compute_policy colab.upload_mbps 覆盖
MAX_UPLOAD_MIB = 100                    # 11-19：代码包（不含 Drive 输入）上限，compute_policy colab.max_upload_mib 覆盖；exp-batch 184 MiB（多为结果 json/png）传不完
IDLE_RELEASE_S = 600                    # 11-19：VM 上 10 分钟没有作业真正在执行（远端作业进程不在、GPU≈0）就释放，挂着作业也不例外
STAGE_GRACE_S = 1200                    # 远端从 Drive 拉取/解包阶段至少算 20 分钟“在忙”
STAGE_BPS = 20 * 2**20                  # 并按 Drive 输入量 ÷ 20 MiB/s 放宽（vision w2 一次拉 58 GiB，约 30 分钟；VM 在 Google 内网实测 ~35 MB/s）
RESULT_MAX = 2 * 1024**3
DENIED = re.compile(r'(^|/)(tests?|private|keys|\.ssh|\.config|\.git)(/|$)|(^|/)\.env|token|credential|id_ed25519|mimic', re.I)
DENIED_CRED_ONLY = re.compile(r'(^|/)(\.ssh|\.git|\.secrets)(/|$)|(^|/)\.env(\.|$)|id_ed25519|rclone[^/]*\.conf$', re.I)
REMOTE = '/content/xk'
# Drive 通道（2026-11-18 用户授权：所有数据都可以放 Google Drive 给 Colab 用）。国内各机上行 Drive 约 1 MB/s，
# 所以大文件只传一次：按 sha256 内容寻址放 phd-data/xk-cache/sha256/<sha>（去重），VM 在 Google 内网按文件 ID 拉取并核 sha256。
sys.path.insert(0, str(HERE))
try:
    import cluster as _cluster_mod  # noqa: E402
    _COLAB_CFG = _cluster_mod.colab_settings()
except ImportError:
    _cluster_mod = None
    _local_rc = os.path.expanduser('~/.local/bin/rclone')
    _COLAB_CFG = {
        'rclone': '~/.local/bin/rclone' if os.path.isfile(_local_rc) else 'rclone',
        'rclone_conf': '~/.config/rclone/own-client.conf',
        'rclone_conf_candidates': ('~/.config/rclone/own-client.conf', '~/.config/rclone/rclone.conf'),
        'rclone_remote': 'gdrive-own',
        'deny_inputs': (),
        'extra_red_patterns': (),
    }

RCLONE = os.path.expanduser(os.environ.get('XK_RCLONE') or str(_COLAB_CFG['rclone']))
RCLONE_CONF = os.path.expanduser('~/.config/rclone/own-client.conf')
TOKEN_CONF = os.path.expanduser(os.environ.get('XK_RCLONE_CONF') or str(_COLAB_CFG['rclone_conf']))     # 只含 access token、≤1 h，source_drive.py 每 10 分钟续
CACHE = 'phd-data/xk-cache/sha256'
BIG = 16 * 1024**2                     # needs_files 中 ≥ 16 MiB 的文件走 Drive，其余随代码包直传
PREWARM_IN_SESSION_MAX = 512 * 1024**2  # 开着会话时最多现场预热这么多（约 1 MB/s）；更多先跑 colab.py prewarm，免得空烧 CU


def now():
    return time.time()


def read_json(p, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + p.name, dir=p.parent)
    with os.fdopen(fd, 'w') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


@contextlib.contextmanager
def locked():
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / 'lock', 'a') as h:
        fcntl.flock(h, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(h, fcntl.LOCK_UN)


@contextlib.contextmanager
def cli_lock(idx):
    """同一台 Colab VM 的 CLI 调用串行（一台 VM 只有一个 Jupyter 内核；2026-11-18 起一台 VM 可叠多个作业）。"""
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / f'cli-{idx}.lock', 'a') as h:
        fcntl.flock(h, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(h, fcntl.LOCK_UN)


def drivers_alive(ent):
    """该会话上还活着的驱动进程（drivers: {attempt: pid}；兼容旧的 driver_pid）。"""
    ds = dict(ent.get('drivers') or {})
    if ent.get('driver_pid'):
        ds['_legacy'] = ent['driver_pid']
    return {a: p for a, p in ds.items() if p and Path(f'/proc/{p}').exists()}


def sessions():
    return read_json(STATE / 'sessions.json', {}) or {}


def write_gpu_status(s, hb_idx=None, hb=None):
    """2026-11-23：把远端 Colab VM 实测 GPU 读数写入 ~/.xkernel/colab/gpu-status.json，供 colab agent 上报面板遥测与回执。"""
    p = STATE / 'gpu-status.json'
    cur = (read_json(p, {}) or {}).get('gpus') or {}
    gpus = {}
    for k, v in (s or {}).items():
        if v.get('stage') != 'up' or k not in SLOTS:
            continue
        name, lim, _ = SLOTS[k]
        prev = cur.get(str(k)) if isinstance(cur.get(str(k)), dict) else {}
        tot_mib = float(prev.get('mem_total_mib') or (lim + 0.5) * 1024)
        used_mib = float(prev.get('mem_used_mib') or 0.0)
        util_pct = float(prev.get('util_pct') or 0.0)
        if hb_idx is not None and str(k) == str(hb_idx) and isinstance(hb, dict):
            if hb.get('total_memory_gib') is not None:
                tot_mib = float(hb['total_memory_gib']) * 1024.0
            if hb.get('memory_used_gib') is not None:
                used_mib = float(hb['memory_used_gib']) * 1024.0
            if hb.get('util_pct') is not None:
                util_pct = float(hb['util_pct'])
        gpus[str(k)] = dict(mem_used_mib=round(used_mib, 1), mem_total_mib=round(tot_mib, 1),
                            util_pct=round(util_pct, 1), temp_c=0.0, name=f'Colab-{name}')
    write_json(p, dict(ts=now(), ok=True, gpus=gpus))


def save_sessions(s):
    write_json(STATE / 'sessions.json', s)
    write_json(STATE / 'up.json', {k: SLOTS[k][1] for k, v in s.items() if v.get('stage') == 'up' and k in SLOTS})
    write_gpu_status(s)


def policy():
    return (read_json(POLICY, {}) or {}).get('colab') or {}


def log_op(what, gpu='', job=''):
    try:
        subprocess.run([str(WS / 'tools/scripts/log_op.sh'), 'xkernel-colab', what, 'colab', str(gpu), job],
                       capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        pass


class Backend:
    """官方 CLI 0.7.5 的薄封装：复用 tools/colab/colab_bridge.py 的 --internal-cli（限启动超时、关掉 CLI 日志），输出不落日志。"""
    def __init__(self):
        sys.path[:0] = [str(WS / 'tools/colab'), str(WS / 'tools/scripts')]
        from colab_bridge import ColabBackend
        self.b = ColabBackend(WS)

    def sessions(self):
        return self.b.sessions()

    def usage(self):
        return self.b.account_usage()

    def new(self, name, gpu):
        return self.b.new(name, gpu)

    def stop(self, name, endpoint=None):
        return self.b.stop(name, endpoint)

    def upload(self, name, src, dst):
        self.b.upload(name, src, dst)

    def download(self, name, src, dst, optional=False):
        return self.b.download(name, src, dst, optional=optional)

    def execute(self, name, path, timeout=90):
        self.b.execute(name, path, timeout)

    def exec_detached(self, name, path, timeout):
        env = dict(os.environ, COLAB_CLI_ASSIGN_RETRIES='0', COLAB_CLI_REQUEST_TIMEOUT='90')
        return subprocess.Popen(self.b.cli_command(['exec', '-s', name, '-f', str(path), '--timeout', str(int(timeout))]),
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, env=env)


# ------------------------------------------------------------------ 底线
def _no_privacy_enabled():
    cp_all = read_json(POLICY, {}) or {}
    return bool(cp_all.get('no_privacy_rules') or (cp_all.get('colab') or {}).get('no_privacy_rules'))


def _hard_exclude_patterns():
    cp_all = read_json(POLICY, {}) or {}
    return tuple(str(x).strip().lower() for x in (cp_all.get('privacy_hard_exclude') or ()) if str(x or '').strip())


def gate(idx, live_balance=None, s=None, t=None):
    """返回 (ok, 说明)。余额 − 已开会话各预留 1 h − 新会话 1 h ≥ cu_floor 才可开；同型并发不超过 l4_max / high_max。
    临期桶距过期前 10 天红线 ≤ 14 天时自动将有效底线降至 0，防止临期 CU 被底线截留浪费。"""
    p, s, t = policy(), sessions() if s is None else s, now() if t is None else t
    if p.get('enabled') is False:
        return False, 'compute_policy.json colab.enabled=false'
    floor = float(p.get('cu_floor', 100))
    lead_days = float(p.get('exhaust_lead_days', 10.0))
    gpu, _, rate = SLOTS[idx]
    st = read_json(BALANCE, {}) or {}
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
            if (dt.timestamp() - lead_days * 86400.0 - t) / 86400.0 <= 14.0:
                floor = 0.0
                break
        except (ValueError, TypeError):
            continue
    bal = live_balance
    if bal is None:
        bal = st.get('balance_cu')
    if not isinstance(bal, (int, float)):
        return False, '读不到 Colab 余额'
    held = sum(SLOTS.get(k, ('', 0, 10))[2] for k in s)
    left = bal - held - rate
    if left < floor:
        return False, f'余额 {bal:.1f} − 在开预留 {held:.1f} − 新会话 {rate:.2f} = {left:.1f} < 底线 {floor:.0f} CU'
    l4 = sum(SLOTS.get(k, ('',))[0] == 'L4' for k in s)
    hi = sum(SLOTS.get(k, ('',))[0] in HIGH for k in s)
    if gpu == 'L4' and l4 >= int(p.get('l4_max', 2)) or gpu in HIGH and hi >= int(p.get('high_max', 1)):
        return False, f'{gpu} 并发已满'
    return True, f'余额 {bal:.1f}，开后剩 {left:.1f} ≥ 底线 {floor:.0f}'


def claim_write(ent, line='xkernel', job='（空闲，等派作业）', est_h=12.0, hb=None):
    if not ent.get('endpoint'):
        return
    p = CLAIMS / (ent['endpoint'] + '.json')
    old = read_json(p, {}) or {}
    prev_hb = old.get('heartbeat') if isinstance(old.get('heartbeat'), dict) else {}
    merged_hb = dict(prev_hb)
    ts = (hb or {}).get('ts') or now()
    merged_hb['ts'] = ts
    for k in ('util_pct', 'memory_used_gib', 'total_memory_gib'):
        if isinstance(hb, dict) and hb.get(k) is not None:
            merged_hb[k] = hb[k]
    if isinstance(hb, dict) and hb.get('util_pct') is not None:
        merged_hb['util_ts'] = ts
    alive_jobs = list(dict.fromkeys(a.split('~')[0] for a in drivers_alive(ent) if a != '_legacy'))
    if alive_jobs:
        job_str = ', '.join(alive_jobs)
        if hb is None and old.get('line') and old.get('line') != 'xkernel':
            line = old['line']
    else:
        job_str = job
    write_json(p, dict(
        endpoint=ent['endpoint'], session=ent['session'], line=line, job=job_str, jobs=alive_jobs,
        contact='调度 xkernel（colab.py）', start=ent['started'], est_h=max(est_h, float(old.get('est_h') or 0)),
        source='xkernel', gpu=ent['gpu'], heartbeat=merged_hb))


def claim_drop(ent):
    if ent.get('endpoint'):
        try:
            (CLAIMS / (ent['endpoint'] + '.json')).unlink()
        except FileNotFoundError:
            pass


# ------------------------------------------------------------------ acquire / release
def acquire(idx, be=None):
    idx = str(idx)
    if idx not in SLOTS:
        print('unknown slot'); return 2
    be = be or Backend()
    gpu, _, rate = SLOTS[idx]
    with locked():
        s = sessions()
        if s.get(idx, {}).get('stage') == 'up':
            return 0
        try:
            u = be.usage()
        except Exception as e:  # noqa: BLE001
            u = {}
            print('usage unavailable:', type(e).__name__)
        ok, why = gate(idx, u.get('balance_cu'), {k: v for k, v in s.items() if k != idx})
        if not ok:
            print('gate:', why)
            log_op(f'Colab 槽 {idx} 不开：{why}', idx)
            return 3
        name = f'xk-colab-{idx}-{int(now())}'
        s[idx] = dict(session=name, gpu=gpu, rate=rate, stage='allocating', started=now(), balance_before=u.get('balance_cu'))
        save_sessions(s)
    try:
        endpoint = be.new(name, gpu)
    except Exception as e:  # noqa: BLE001 — 超时也可能实际分配成功：按名字查清单，有就停
        err = type(e).__name__ + ':' + str(e)[:80]
        stopped = True
        try:
            if any(x['name'] == name for x in be.sessions()):
                stopped = be.stop(name)
        except Exception:  # noqa: BLE001
            stopped = False
        with locked():
            s = sessions()
            if stopped:
                s.pop(idx, None)
            else:
                s[idx]['stage'] = 'stop-failed'
            save_sessions(s)
        log_op(f'Colab 槽 {idx} 开 {gpu} 失败（{err}）；残留会话{"已停" if stopped else "停止未核实，reap 会重试"}', idx)
        print('new failed:', err)
        return 1
    # 11-18 冒烟：new 返回时内核可能还没起来，紧接着的第一个 exec 失败。就绪探测通过才算开机，同时起单实例 _gpu_daemon.py 即使空转也有遥测。
    probe = STATE / f'probe-{idx}.py'
    probe.write_text("import subprocess,sys\nfrom pathlib import Path\nPath('/content/xk').mkdir(parents=True,exist_ok=True)\n"
                     "subprocess.run(['nvidia-smi','-L'],check=True,capture_output=True,timeout=30)\n"
                     "dm=Path('/content/xk/_gpu_daemon.py');dm.write_text(\"import fcntl,json,os,subprocess,time\\nfrom pathlib import Path\\n"
                     "lk=open('/content/xk/_gpu.lock','a');fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)\\n"
                     "cp=[0,0]\\n"
                     "def host():\\n a=[int(x) for x in open('/proc/stat').readline().split()[1:]];i,t=a[3]+a[4],sum(a);di,dt=i-cp[0],t-cp[1];first=cp[1]==0;cp[0],cp[1]=i,t\\n"
                     " mi={l.split(':')[0]:int(l.split()[1]) for l in open('/proc/meminfo')}\\n"
                     " return dict(cpu_pct=None if first or dt<=0 else round(100*(1-di/dt),1),cpu_n=os.cpu_count(),ram_used_gib=(mi['MemTotal']-mi['MemAvailable'])/2**20,ram_total_gib=mi['MemTotal']/2**20)\\n"
                     "while True:\\n try:\\n  r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)\\n"
                     "  u,g,tot=[float(x) for x in r.stdout.splitlines()[0].split(',')]\\n"
                     "  t=Path('/content/xk/_gpu.tmp');t.write_text(json.dumps(dict(ts=time.time(),util_pct=u,memory_used_gib=g/1024,total_memory_gib=tot/1024,**host())));t.replace(Path('/content/xk/_gpu.json'))\\n"
                     "  Path('/content/.keepalive').touch()\\n except Exception:pass\\n time.sleep(8)\\n\")\n"
                     "subprocess.Popen([sys.executable,str(dm)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)\n"
                     "print('XK_READY')\n")
    ready = False
    for k in range(8):
        try:
            be.execute(name, probe, timeout=60)
            ready = True
            break
        except Exception:  # noqa: BLE001
            time.sleep(15)
    if not ready:
        ok = False
        try:
            ok = be.stop(name, endpoint)
        except Exception:  # noqa: BLE001
            pass
        with locked():
            s = sessions()
            if ok:
                s.pop(idx, None)
            else:
                s[idx].update(stage='stop-failed', endpoint=endpoint)
            save_sessions(s)
        log_op(f'Colab 槽 {idx} {gpu} 开机后 2 分钟内核未就绪，已{"停" if ok else "尝试停（未核实，reap 重试）"}', idx)
        return 1
    with locked():
        s = sessions()
        s[idx].update(stage='up', endpoint=endpoint, up_ts=now(), last_busy=now())
        save_sessions(s)
        claim_write(s[idx])
    log_op(f'Colab 槽 {idx} 开机 {gpu}（{name}），{why}', idx)
    return 0


def release(idx, be=None, reason='idle'):
    idx = str(idx)
    if idx not in SLOTS:
        return 0
    be = be or Backend()
    with locked():
        ent = sessions().get(idx)
    if not ent:
        return 0
    try:
        ok = be.stop(ent['session'], ent.get('endpoint'))
    except Exception:  # noqa: BLE001
        ok = False
    if not ok:
        log_op(f'Colab 槽 {idx} 停 {ent["session"]} 未核实（{reason}），下一轮重试', idx)
        return 1
    t = now()
    try:
        after = be.usage().get('balance_cu')
    except Exception:  # noqa: BLE001
        after = None
    est = (t - ent['started']) / 3600 * ent.get('rate', SLOTS.get(idx, ('', 0, 10))[2])
    row = dict(ts=t, slot=idx, session=ent['session'], gpu=ent['gpu'], started=ent['started'], stopped=t,
               hours=round((t - ent['started']) / 3600, 4), cu_estimate=round(est, 4), balance_before=ent.get('balance_before'),
               balance_after=after, jobs=ent.get('jobs', []), reason=reason)
    with open(STATE / 'ledger.jsonl', 'a') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    with locked():
        s = sessions()
        s.pop(idx, None)
        save_sessions(s)
    claim_drop(ent)
    log_op(f'Colab 槽 {idx} 已停 {ent["session"]}（{reason}），{row["hours"]:.3f} h，估算 {est:.3f} CU，余额 {ent.get("balance_before")}→{after}', idx)
    return 0


def mark_active(idx, name, stage_until=None):
    """记一次“VM 上有作业真正在执行”（reap 的闲置判据）；stage_until：远端拉取输入的宽限截止时刻。"""
    with locked():
        s = sessions()
        if idx in s and s[idx].get('session') == name:
            s[idx]['active_ts'] = now()
            if stage_until:
                s[idx]['stage_until'] = max(stage_until, s[idx].get('stage_until') or 0)
            save_sessions(s)


def idle_s(ent, t=None):
    """会话闲置秒数：距最近一次“作业真正在执行”（没有就从开机算）。只挂着作业、卡在上传的不算在忙。"""
    t = now() if t is None else t
    return t - max(ent.get('active_ts') or 0, ent.get('started') or 0, min(ent.get('stage_until') or 0, t))


def reap(be=None):
    """hub/agent 挂掉时的安全网：不在登记表的 xk-colab-* 会话、或 15 分钟无驱动且没动静的登记会话，一律停。"""
    be = be or Backend()
    live = be.sessions()
    s, t, out = sessions(), now(), []
    known = {v['session'] for v in s.values()}
    for x in live:
        if x['name'].startswith('xk-colab-') and x['name'] not in known:
            out.append((x['name'], be.stop(x['name'], x.get('endpoint'))))
    for idx, ent in list(s.items()):
        alive = drivers_alive(ent)
        stale = t - max(ent.get('last_busy') or 0, ent.get('started') or 0) > 900
        if ent.get('stage') == 'stop-failed' or (stale and not alive):
            out.append((ent['session'], release(idx, be, reason='reap: 无驱动且 15 分钟无活动') == 0))
        elif ent.get('stage') == 'up' and idle_s(ent, t) > IDLE_RELEASE_S:
            # 11-19 事故：作业卡在上传，VM 开了 1 小时没跑任何东西。挂着作业也照样释放：先停驱动（退出码 76 记同族 Colab 失败）再停会话
            for pid in alive.values():
                try:
                    os.kill(pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    pass
            out.append((ent['session'], release(idx, be, reason=f'reap: {idle_s(ent, t) / 60:.0f} 分钟没有作业真正在执行（挂着 {len(alive)} 个驱动）') == 0))
    if out:
        log_op('Colab 安全网 reap：' + '；'.join(f'{n} {"已停" if ok else "停止失败"}' for n, ok in out))
    print(json.dumps(dict(stopped=out), ensure_ascii=False))
    return 0


# ------------------------------------------------------------------ Drive
def rclone(args, timeout=600):
    env = dict(os.environ, RCLONE_CONFIG=RCLONE_CONF)
    p = subprocess.run([RCLONE] + args + ['--retries', '2', '--low-level-retries', '3', '--timeout', '60s'],
                       capture_output=True, text=True, timeout=timeout, env=env)
    if p.returncode:
        raise RuntimeError(f'rclone {args[0]} failed')      # 不打印 rclone 输出（可能含路径以外的敏感信息）
    return p.stdout


def drive_ls(path, recursive=True):
    out = rclone(['lsjson', '--hash', '--files-only'] + (['-R'] if recursive else []) + ['gdrive-own:' + path], timeout=300)
    return json.loads(out or '[]')


def catalog():
    return read_json(STATE / 'drive-catalog.json', {}) or {}


def prewarm_files(files, budget=None, log=print):
    """[(相对路径, 本地路径)] → Drive 条目 [{id, path, sha256, bytes}]；已在 Drive 的按 sha256 去重跳过。
    budget：本次最多现场上传的字节数，超出抛 ValueError（不在开着会话时长时间上传）。"""
    cat, items, todo = catalog(), [], []
    for rel, p in files:
        sha, size = sha256(p), p.stat().st_size
        ent = cat.get(sha)
        if not ent:
            try:
                got = [x for x in drive_ls(f'{CACHE}/{sha[:2]}', recursive=False) if x.get('Name') == sha]
            except RuntimeError:
                got = []                 # 目录还不存在
            if got and (got[0].get('Hashes') or {}).get('sha256') == sha:
                ent = cat[sha] = dict(id=got[0]['ID'], bytes=got[0]['Size'])
        if ent:
            items.append(dict(id=ent['id'], path=rel, sha256=sha, bytes=size))
        else:
            todo.append((rel, p, sha, size))
    need = sum(x[3] for x in todo)
    if budget is not None and need > budget:
        raise ValueError(f'{need / 2**20:.0f} MiB 输入还没预热到 Drive（> {budget / 2**20:.0f} MiB）；先在 hub-host 运行 '
                         f'python3 tools/xkernel/colab.py prewarm <作业脚本>，或改用 # drive_inputs=')
    for rel, p, sha, size in todo:
        t0 = now()
        rclone(['copyto', str(p), f'gdrive-own:{CACHE}/{sha[:2]}/{sha}'], timeout=max(600, size // (256 * 1024)))
        got = [x for x in drive_ls(f'{CACHE}/{sha[:2]}', recursive=False) if x.get('Name') == sha]
        if not got or (got[0].get('Hashes') or {}).get('sha256') != sha:
            raise RuntimeError(f'Drive 上 {rel} 的 sha256 与本地不符')
        cat[sha] = dict(id=got[0]['ID'], bytes=size, first=rel, ts=now())
        write_json(STATE / 'drive-catalog.json', cat)
        items.append(dict(id=got[0]['ID'], path=rel, sha256=sha, bytes=size))
        log(f'[colab] 预热 {rel} {size / 2**20:.1f} MiB → Drive，{now() - t0:.0f} s')
    write_json(STATE / 'drive-catalog.json', cat)
    return items


def drive_inputs(text):
    """脚本头 # drive_inputs=phd-data/<线>/<目录或文件>:<目标相对路径>[,...] → Drive 条目（以 Drive 记录的 sha256 为准）。
    另加 hub 下发的 XK_DRIVE_INPUTS（--needs 标签在 pool:drive 的登记副本 → data/<标签>，2026-11-18）。"""
    labels = [x for x in (os.environ.get('XK_DRIVE_INPUTS') or '').split(',') if x.strip()]
    specs = list(labels)
    for m in re.finditer(r'^\s*#\s*drive_inputs=(\S+)', text, re.M):
        specs += m[1].split(',')
    items = []
    if specs:
        for spec in specs:
            src, _, dst = spec.partition(':')
            src, dst = src.strip().strip('/'), dst.strip().rstrip('/')
            if not src.startswith('phd-data/') or not safe_rel(src.replace('phd-data/', '', 1)) or not safe_rel(dst):
                raise ValueError(f'drive_inputs 路径不合规：{spec}')
            stat = json.loads(rclone(['lsjson', '--stat', '--hash', 'gdrive-own:' + src], timeout=120) or '{}')
            rows = drive_ls(src) if stat.get('IsDir') else [dict(stat, Path='')]
            for r in rows:
                sha = (r.get('Hashes') or {}).get('sha256')
                rel = dst + ('/' + r['Path'] if r['Path'] else '')
                if not sha or not safe_rel(rel):
                    raise ValueError(f'Drive 文件没有 sha256 或路径不合规：{src}/{r["Path"]}')
                items.append(dict(id=r['ID'], path=rel, sha256=sha, bytes=r['Size'],
                                  # 标签副本是 drive_queue/drive-mirror 打的包：VM 上核完 sha 后解包到 $XP_DATA/<标签>
                                  unpack=spec in labels and rel.endswith(('.tar', '.tar.zst'))))
    return items


def access_token():
    """短期 access token（不含 refresh token）。剩余 < 25 分钟先在本机续发。不打印。"""
    import configparser
    from datetime import datetime
    def read():
        c = configparser.ConfigParser(interpolation=None)
        c.read(TOKEN_CONF)
        tok = json.loads(c['gdrive']['token'])
        return tok['access_token'], datetime.fromisoformat(tok['expiry'].replace('Z', '+00:00')).timestamp()
    try:
        tok, exp = read()
    except (KeyError, OSError, ValueError):
        tok, exp = None, 0
    if exp - now() < 1500:
        subprocess.run([sys.executable, '-c', 'import sys;sys.path.insert(0,"tools/colab");import source_drive;'
                        'source_drive.renew([],local=True,log=False)'], cwd=str(WS), capture_output=True, timeout=120)
        tok, exp = read()
    if exp - now() < 600:
        raise RuntimeError('Drive 访问令牌续发失败')
    return tok


def prewarm_cmd(script):
    """预热一个作业脚本的大输入（在会话开机前跑，避免开着 Colab 等上传）。"""
    sys.path.insert(0, str(HERE))
    import schema
    text = Path(script).read_text()
    work = os.environ.get('XP_WORK') or os.path.expanduser(_cluster_mod.hub_work_default() if _cluster_mod else '~/workspace')
    files = [(r, p) for r, p in collect_inputs(work, schema.header(text)['needs_files']) if p.stat().st_size >= BIG]
    items = prewarm_files(files)
    di = drive_inputs(text)
    print(json.dumps(dict(prewarmed=len(items), mib=round(sum(x['bytes'] for x in items) / 2**20, 1),
                          drive_inputs=len(di), drive_inputs_gib=round(sum(x['bytes'] for x in di) / 2**30, 2)), ensure_ascii=False))
    return 0


# ------------------------------------------------------------------ 作业驱动
RUNNER = r'''
import hashlib,json,os,signal,subprocess,sys,tarfile,time
from pathlib import Path
d=Path(__D__);w=d/'work';m=json.loads((d/'manifest.json').read_text())
raw=d/'in.tar'
with raw.open('wb') as out:
 for i in range(m['parts']):
  p=d/('in.part%03d'%i);out.write(p.read_bytes());p.unlink()
assert hashlib.sha256(raw.read_bytes()).hexdigest()==m['tar_sha256'],'input-tar-sha-mismatch'
w.mkdir(parents=True,exist_ok=True)
with tarfile.open(raw) as t:t.extractall(w,filter='data')
raw.unlink()
for f in m['files']:
 assert hashlib.sha256((w/f['path']).read_bytes()).hexdigest()==f['sha256'],'input-sha-mismatch:'+f['path']
sup=d/'sup.py';sup.write_text(__SUP__)
subprocess.Popen([sys.executable,str(sup)],cwd=w,stdin=subprocess.DEVNULL,stdout=open(d/'sup.log','ab'),stderr=subprocess.STDOUT,start_new_session=True)
print('XK_STARTED')
'''
SUP = r'''
import hashlib,json,os,shutil,signal,subprocess,tarfile,threading,time
from pathlib import Path
d=Path(__D__);w=d/'work';m=json.loads((d/'manifest.json').read_text())
rt=d/'rt';rt.mkdir(exist_ok=True)
if m.get('sitecustomize'):(rt/'sitecustomize.py').write_text(m['sitecustomize'])
env=dict(os.environ,**m['env'],XP_WORK=str(w),XP_DATA=str(w/'data'),XP_PY='python3',JOB_PROGRESS=str(d/'progress.json'),
 XK_CHECKPOINT_FILE=str(d/'checkpoint.json'),CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1',
 PYTHONPATH=str(rt)+':'+str(w/'tools'/'scripts')+(':'+os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''))
_gpu={};_cp=[0,0]
def _host():
 a=[int(x) for x in open('/proc/stat').readline().split()[1:]];i,t=a[3]+a[4],sum(a);di,dt=i-_cp[0],t-_cp[1];first=_cp[1]==0;_cp[0],_cp[1]=i,t
 mi={l.split(':')[0]:int(l.split()[1]) for l in open('/proc/meminfo')}
 return dict(cpu_pct=None if first or dt<=0 else round(100*(1-di/dt),1),cpu_n=os.cpu_count(),
             ram_used_gib=(mi['MemTotal']-mi['MemAvailable'])/2**20,ram_total_gib=mi['MemTotal']/2**20)
def _sample_gpu():
 while True:
  try:_gpu.update(_host())
  except Exception:pass
  try:
   r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
   u,g,tot=[float(x) for x in r.stdout.splitlines()[0].split(',')]
   _gpu.update(util_pct=u,memory_used_gib=g/1024,total_memory_gib=tot/1024)
   gp=d.parent/'_gpu.tmp';gp.write_text(json.dumps(dict(ts=time.time(),**_gpu)));gp.replace(d.parent/'_gpu.json')
  except Exception:pass
  try:Path('/content/.keepalive').touch()
  except Exception:pass
  time.sleep(8)
threading.Thread(target=_sample_gpu,daemon=True).start()
def st(**k):
 q=d/'status.tmp';q.write_text(json.dumps({**_gpu,**(dict(ts=time.time(),**k))}));q.replace(d/'status.json')
dr=m.get('drive') or []
tk=d/'drive.token';tok=tk.read_text().strip() if tk.exists() else None
if dr:
 import concurrent.futures as cf,requests
 t1=time.time();done=[0]
 C=Path('/content/xk/_cache');C.mkdir(parents=True,exist_ok=True)
 def get(it):
  # 同一台 VM 上叠的作业共用一份：按 sha256 存 _cache，作业目录里放软链接（第二个作业起 0 秒复用、不多占盘）
  q=w/it['path'];q.parent.mkdir(parents=True,exist_ok=True);c=C/it['sha256'];err=None
  if not c.exists():
   for k in range(4):
    try:
     r=requests.get('https://www.googleapis.com/drive/v3/files/%s?alt=media&supportsAllDrives=true'%it['id'],headers={'Authorization':'Bearer '+tok},stream=True,timeout=120)
     r.raise_for_status();h=hashlib.sha256();tmp=str(c)+'.part%d'%os.getpid()
     with open(tmp,'wb') as f:
      for c_ in r.iter_content(8<<20):f.write(c_);h.update(c_)
     if h.hexdigest()!=it['sha256']:raise ValueError('drive-sha-mismatch:'+it['path'])
     os.replace(tmp,c);done[0]+=it['bytes'];err=None;break
    except Exception as e:
     err=e;time.sleep(5*(k+1))
   if err:raise err
  if q.is_symlink() or q.exists():q.unlink()
  try:os.link(c,q)              # 硬链接：只存一份，作业看来是普通文件（软链接会被作业的“输入不得指向外部”检查拒掉）
  except OSError:shutil.copy2(c,q)
 try:
  st(state='staging',files=len(dr),bytes=sum(x['bytes'] for x in dr))
  with cf.ThreadPoolExecutor(8) as ex:list(ex.map(get,dr))
  for it in dr:
   if not it.get('unpack'):continue
   q=w/it['path'];dst=q.parent;u=C/'u'/it['sha256'];st(state='unpacking',file=it['path'])
   (C/'u').mkdir(exist_ok=True);lk=Path(str(u)+'.lock')
   while not (u/'.xk-done').exists():          # 一台 VM 只解一次：拿到锁的解包，其他作业等它
    try:
     lk.mkdir()
    except FileExistsError:
     time.sleep(5);continue
    try:
     if not (u/'.xk-done').exists():
      u.mkdir(parents=True,exist_ok=True)
      subprocess.run(['tar']+(['--use-compress-program=zstd'] if str(q).endswith('.zst') else [])+['-xf',str(C/it['sha256']),'-C',str(u)],check=True)
      ks=[e for e in u.iterdir()]
      if len(ks)==1 and ks[0].is_dir():
       for e in list(ks[0].iterdir()):e.rename(u/e.name)
       ks[0].rmdir()
      (u/'.xk-done').write_text('ok')
    finally:
     lk.rmdir()
   q.unlink()
   subprocess.run(['cp','-al',str(u)+'/.',str(dst)+'/'],check=True)   # 硬链接整棵树
   (dst/'.xk-done').unlink(missing_ok=True)
  (d/'staged.json').write_text(json.dumps(dict(files=len(dr),bytes=done[0],seconds=round(time.time()-t1,1))))
 except Exception as e:
  tk.unlink(missing_ok=True);st(state='done',rc=1,t0=time.time(),end=time.time(),result=dict(error='drive staging: '+type(e).__name__+': '+str(e)[:200]));raise SystemExit(1)
exec(__ENVFN__)
exec(__COLLECT__)
_up=None
ev=m.get('envspec')
if ev:
 # 11-20 # env=<tag>：按 tools/envs/<tag> 的锁建/恢复到 /content/envs/<tag>（会话内复用 .env_ok；Drive 缓存 phd-data/xk-envs/<tag>/）
 st(state='env',tag=ev['tag'])
 try:
  py,einfo=xk_env(ev,tok,d)
  env['XP_PY']=py;(d/'env.json').write_text(json.dumps(einfo))
  if einfo.get('how')=='built' and ev.get('folder') and tok:
   _up=threading.Thread(target=xk_env_upload,args=(ev,tok,d),daemon=True);_up.start()
 except Exception as e:
  tk.unlink(missing_ok=True);st(state='done',rc=79,t0=time.time(),end=time.time(),result=dict(error='env: '+type(e).__name__+': '+str(e)[:400]));raise SystemExit(1)
tk.unlink(missing_ok=True)
pre_dirs=xk_dirs(w)
t0=time.time()
env['MPLBACKEND']='Agg'   # 11-20 冒烟：Colab 内核自带 MPLBACKEND=module://matplotlib_inline...，setdefault 不覆盖，作业里 import matplotlib 即报错
p=subprocess.Popen(['bash','job.sh'],cwd=w,env=env,stdin=subprocess.DEVNULL,stdout=open(d/'job.log','ab'),stderr=subprocess.STDOUT,start_new_session=True)
(d/'job.pid').write_text(str(p.pid))
while p.poll() is None:
 u=g=tot=None
 try:
  r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
  u,g,tot=[float(x) for x in r.stdout.splitlines()[0].split(',')]
 except Exception:pass
 st(state='running',pid=p.pid,t0=t0,util_pct=u,memory_used_gib=None if g is None else g/1024,total_memory_gib=None if tot is None else tot/1024)
 Path('/content/.keepalive').touch();time.sleep(10)
rc=p.returncode;res=None;t_end=time.time()
try:
 if m['outputs']:            # 声明了 # outputs=：支持 glob 通配符，部分缺失不丢弃已产出文件
  matched=[];miss=[]
  for o in m['outputs']:
   if any(ch in o for ch in '*?['):
    hits=sorted(q for q in w.glob(o) if q.exists())
    if hits:matched.extend((str(q.relative_to(w)),q) for q in hits)
    else:miss.append(o)
   else:
    q=w/o
    if q.exists():matched.append((o,q))
    else:miss.append(o)
  if matched:
   seen=set();roots=[]
   with tarfile.open(d/'result.tar','w') as t:
    for arc,q in matched:
     if arc not in seen:seen.add(arc);t.add(q,arcname=arc);roots.append(arc)
  elif rc==0:
   files,roots=xk_collect(w,t0,{f['path'] for f in m['files']},m['result_max'],pre_dirs)
   with tarfile.open(d/'result.tar','w') as t:
    for r in files:t.add(w/r,arcname=r,recursive=False)
  else:
   raise FileNotFoundError('missing outputs: '+','.join(miss[:5]))
 else:                       # 11-20：没声明 → 自动收集作业目录里 t0 之后新建/改过的文件（不含 data/、上传的输入、缓存、*.tmp）
  files,roots=xk_collect(w,t0,{f['path'] for f in m['files']},m['result_max'],pre_dirs)
  with tarfile.open(d/'result.tar','w') as t:
   for r in files:t.add(w/r,arcname=r,recursive=False)
 b=(d/'result.tar').read_bytes();res=dict(sha256=hashlib.sha256(b).hexdigest(),bytes=len(b),collected=roots[:500])
 if len(b)>m['result_max']:raise ValueError('result too large')
except Exception as e:
 res=dict(error=type(e).__name__+': '+str(e)[:300])
if _up is not None:
 st(state='env-upload',rc=rc,t0=t0,end=t_end);_up.join(900)     # 首次建好的环境传 Drive 缓存（最多再等 15 分钟）
st(state='done',rc=rc,t0=t0,end=t_end,result=res)
'''
# 11-20：VM 侧函数（以源码嵌进 SUP，测试里直接 exec 验证）
COLLECT = r"""
def xk_dirs(w):
 import os
 out=set()
 for dp,ds,fs in os.walk(w):
  r=os.path.relpath(dp,w)
  if r=='.':ds[:]=[x for x in ds if x not in ('data','_xkenv')];continue
  out.add(r)
 return out
def xk_collect(w,t0,inputs,cap,pre_dirs):
 import os
 SKIPD={'__pycache__','.cache','.ipynb_checkpoints','.pytest_cache'}
 out,tot=[],0
 for dp,ds,fs in os.walk(w):
  rd=os.path.relpath(dp,w);rd='' if rd=='.' else rd
  if not rd:ds[:]=[x for x in ds if x not in ('data','_xkenv')]
  ds[:]=[x for x in ds if x not in SKIPD]
  for f in fs:
   r=rd+'/'+f if rd else f
   if r in inputs or f.endswith('.tmp') or r=='job.sh':continue
   q=os.path.join(dp,f)
   if os.path.islink(q):continue
   s=os.stat(q)
   if s.st_mtime<=t0:continue
   tot+=s.st_size;out.append(r)
 if tot>cap:raise ValueError('auto-collected outputs %d bytes > result_max %d (declare # outputs= or write less)'%(tot,cap))
 roots=set()
 for r in out:
  ps=r.split('/');root=r
  for i in range(1,len(ps)):
   pre='/'.join(ps[:i])
   if pre not in pre_dirs:root=pre;break
  roots.add(root)
 return sorted(out),sorted(roots)
"""
ENVFN = r"""
def xk_env(ev,tok,d):
 import hashlib,os,shutil,subprocess,sys,time
 from pathlib import Path
 tag,lsha=ev['tag'],ev['lock_sha'];root=Path('/content/envs');E=root/tag;root.mkdir(parents=True,exist_ok=True)
 def ok():
  try:return ('lock_sha256='+lsha) in (E/'.env_ok').read_text().split('\n')
  except OSError:return False
 t1=time.time();info=dict(tag=tag,lock_sha=lsha,how='session' if ok() else '')
 spec=Path('/content/xk/_envspec');spec.mkdir(parents=True,exist_ok=True)
 shutil.copytree(d/'work'/'_xkenv',spec,dirs_exist_ok=True)
 ix=spec/tag/'index.txt'
 if ix.exists():            # Colab 在 Google 内网：先试 PyPI 官方源（同一份锁，只换下载源顺序，不换版本）
  lines=ix.read_text().splitlines();ix.write_text('\n'.join(['index-url https://pypi.org/simple']+[x for x in lines if x.strip()!='index-url https://pypi.org/simple'])+'\n')
 c=ev.get('cache')
 if not ok() and c and tok:
  lk=root/('.'+tag+'.restore');
  while True:
   try:lk.mkdir();break
   except FileExistsError:time.sleep(5)
  try:
   if not ok():
    import requests
    cd=Path('/content/xk/_envcache');cd.mkdir(parents=True,exist_ok=True);q=cd/c['sha256']
    if not q.exists():
     r=requests.get('https://www.googleapis.com/drive/v3/files/%s?alt=media&supportsAllDrives=true'%c['id'],headers={'Authorization':'Bearer '+tok},stream=True,timeout=120)
     r.raise_for_status();h=hashlib.sha256();tmp=str(q)+'.part'
     with open(tmp,'wb') as f:
      for b in r.iter_content(8<<20):f.write(b);h.update(b)
     if h.hexdigest()!=c['sha256']:raise ValueError('env cache sha256 mismatch')
     os.replace(tmp,q)
    t2=time.time();subprocess.run(['tar','-I','zstd -d -T0','-xf',str(q),'-C',str(root)],check=True)
    info.update(how='drive-cache',restore_s=round(time.time()-t2,1),cache_bytes=c.get('bytes'))
  finally:
   lk.rmdir()
 mk=Path('/content/xk/.uv_ok')
 if not mk.exists():        # build_env.sh 用到 uv python install --no-bin（uv ≥ 0.8）；Colab 自带的 uv 可能更旧
  subprocess.run([sys.executable,'-m','pip','install','-q','-U','uv>=0.8'],check=False,capture_output=True)
  if shutil.which('uv'):mk.write_text('ok')
 ve=dict(os.environ,XP_MACHINE='colab',MPLBACKEND='Agg',ENV_MIN_FREE_GB='10',ENV_PROBE_GPU='0',CUDA_VISIBLE_DEVICES='0')
 ve.pop('XP_PY',None)
 if shutil.which('uv'):ve['UV']=shutil.which('uv')
 if info['how']=='drive-cache':ve['ENV_FORCE_PROBE']='1'      # 恢复来的环境在本卡上重跑核对与探针
 fresh=not ok()
 with open(d/'env.log','ab') as lg:
  r=subprocess.run(['bash',str(spec/'build_env.sh'),tag,str(root)],env=ve,stdout=subprocess.PIPE,stderr=lg,text=True,timeout=5400)
 out=[x for x in (r.stdout or '').splitlines() if x.startswith(('ENV_OK','ENV_FAIL','ENV_UNSUPPORTED','ENV_PROBE'))]
 if r.returncode or not out or not out[-1].startswith('ENV_OK '):
  tail=(d/'env.log').read_text(errors='replace')[-600:].replace('\n',' | ')
  raise RuntimeError('build_env.sh rc=%s %s; log tail: %s'%(r.returncode,(out[-1] if out else 'no ENV_ line'),tail))
 if fresh and info['how']!='drive-cache':info['how']='built'
 pr=[x for x in out if x.startswith('ENV_PROBE')]
 info.update(seconds=round(time.time()-t1,1),probe=pr[-1][:400] if pr else '')
 return str(E/'bin'/'python'),info
def xk_env_upload(ev,tok,d):
 import json,os,shutil,subprocess,time
 from pathlib import Path
 t1=time.time();root=Path('/content/envs');tag=ev['tag']
 try:
  if not shutil.which('zstd'):raise RuntimeError('no zstd')
  out=Path('/content/xk/_envcache')/('up-'+ev['name']);out.parent.mkdir(parents=True,exist_ok=True)
  subprocess.run('tar -C %s -cf - %s .envpack/python | zstd -T0 -3 -q -f -o %s'%(root,tag,out),shell=True,check=True)
  import requests
  size=out.stat().st_size
  r=requests.post('https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=true',
   headers={'Authorization':'Bearer '+tok,'Content-Type':'application/json; charset=UTF-8','X-Upload-Content-Type':'application/octet-stream','X-Upload-Content-Length':str(size)},
   data=json.dumps(dict(name=ev['name'],parents=[ev['folder']])),timeout=60)
  r.raise_for_status();url=r.headers['Location'];pos=0
  with open(out,'rb') as f:
   while pos<size:
    b=f.read(64<<20);end=pos+len(b)-1
    rr=requests.put(url,headers={'Content-Range':'bytes %d-%d/%d'%(pos,end,size)},data=b,timeout=900)
    if rr.status_code not in (200,201,308):raise RuntimeError('upload http %d'%rr.status_code)
    pos=end+1
  out.unlink()
  (d/'env_upload.json').write_text(json.dumps(dict(ok=True,bytes=size,seconds=round(time.time()-t1,1))))
 except Exception as e:
  (d/'env_upload.json').write_text(json.dumps(dict(ok=False,error=type(e).__name__+': '+str(e)[:200],seconds=round(time.time()-t1,1))))
"""
KEEP = r'''
import time
from pathlib import Path
d=Path(__D__);t0=time.time()
while time.time()-t0<__T__:
 s=d/'status.json'
 try:
  import json
  if json.loads(s.read_text()).get('state')=='done':break
 except Exception:pass
 time.sleep(15)
'''
KILL = r'''
import os,signal
from pathlib import Path
p=Path(__D__)/'job.pid'
if p.exists():
 try:os.killpg(int(p.read_text()),signal.SIGTERM)
 except ProcessLookupError:pass
'''


def safe_rel(p):
    q = PurePosixPath(p)
    rx = DENIED_CRED_ONLY if _no_privacy_enabled() else DENIED
    if not p or q.is_absolute() or '..' in q.parts or '\\' in p or rx.search(p):
        return False
    pl = str(p).lower()
    if any(pat in pl for pat in _hard_exclude_patterns()):
        return False
    return True


def collect_inputs(work, needs):
    """needs_files（相对工作区）→ [(相对路径, 绝对路径)]。fail-closed：越界、敏感路径、缺失一律拒绝。"""
    files = []
    for n in needs:
        if not safe_rel(n):
            raise ValueError(f'input path denied: {n}')
        p = Path(work) / n
        if p.is_symlink() and not p.resolve().exists() or not p.exists():
            raise FileNotFoundError(f'input missing: {n}')
        if p.is_dir():
            for q in sorted(p.rglob('*')):
                r = str(q.relative_to(work))
                if q.is_file() and safe_rel(r) and '__pycache__' not in r:
                    files.append((r, q))
        else:
            files.append((n, p))
    return files


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def build_bundle(work, script, needs, outputs, env, tmp, max_bytes, files=None):
    files = collect_inputs(work, needs) if files is None else files
    total = sum(p.stat().st_size for _, p in files)
    if total > max_bytes:
        raise ValueError(f'inputs {total / 2**30:.2f} GiB > staging cap {max_bytes / 2**30:.2f} GiB')
    tar = Path(tmp) / 'in.tar'
    with tarfile.open(tar, 'w') as t:
        t.add(script, arcname='job.sh')
        for r, p in files:
            t.add(p.resolve(), arcname=r)
    man = dict(files=[dict(path='job.sh', sha256=sha256(script))] + [dict(path=r, sha256=sha256(p)) for r, p in files],
               outputs=list(outputs), env=env, tar_sha256=sha256(tar), result_max=RESULT_MAX,
               parts=max(1, -(-tar.stat().st_size // PART)))
    return tar, man


class EnvSpecError(Exception):
    pass


def code_snapshot(sha, dst):
    """hub 存的代码快照 <sha>.tgz（~/.xkernel/code 或 colab agent 的缓存）→ 解到 dst，返回 [(相对路径, 本地路径)]；找不到/校验不过返回 None。"""
    for c in (Path(os.path.expanduser('~/.xkernel/code')) / f'{sha}.tgz', WS / '_xk_colab' / 'code' / f'{sha}.tgz'):
        if not c.is_file() or sha256(c) != sha:
            continue
        out = []
        with tarfile.open(c) as tf:
            ms = [m for m in tf.getmembers() if m.isfile() and safe_rel(m.name) and '__pycache__' not in m.name]
            tf.extractall(dst, members=ms, filter='data')
        for m in ms:
            out.append((m.name, Path(dst) / m.name))
        return out
    return None


def env_spec(tag):
    """# env=<tag> → (manifest 段, 随包文件)。规格取本仓库 tools/envs/<tag>/（lock.txt、python_version、index.txt、probe.py）+ build_env.sh；
    Drive 缓存 phd-data/xk-envs/<tag>/<tag>-<lock 前 16 位>.tar.zst 有就给 VM 恢复，没有就给目录 ID 让 VM 建好后上传。"""
    sd = WS / 'tools' / 'envs'
    if not re.fullmatch(r'[\w.+-]+', tag) or not all((sd / tag / f).is_file() for f in ('lock.txt', 'python_version', 'probe.py')) \
            or not (sd / 'build_env.sh').is_file():
        raise EnvSpecError(f'tools/envs/{tag}/ 规格不全（要 lock.txt、python_version、probe.py 与 build_env.sh）')
    files = [('_xkenv/build_env.sh', sd / 'build_env.sh')] + [(f'_xkenv/{tag}/{p.name}', p) for p in sorted((sd / tag).iterdir()) if p.is_file()]
    lsha = sha256(sd / tag / 'lock.txt')
    name = f'{tag}-{lsha[:16]}.tar.zst'
    spec = dict(tag=tag, lock_sha=lsha, name=name, cache=None, folder=None)
    try:
        folder = f'{ENV_CACHE}/{tag}'
        got = [x for x in drive_ls(folder, recursive=False) if x.get('Name') == name and (x.get('Hashes') or {}).get('sha256')]
        if got:
            spec['cache'] = dict(id=got[0]['ID'], sha256=got[0]['Hashes']['sha256'], bytes=got[0]['Size'])
    except RuntimeError:
        try:
            rclone(['mkdir', f'gdrive-own:{ENV_CACHE}/{tag}'], timeout=120)
        except (RuntimeError, OSError, subprocess.SubprocessError):
            pass
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    if not spec['cache']:
        try:
            st = json.loads(rclone(['lsjson', '--stat', f'gdrive-own:{ENV_CACHE}/{tag}'], timeout=120) or '{}')
            spec['folder'] = st.get('ID') if st.get('IsDir') else None
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError):
            pass
    return spec, files


COMMON_HELPERS = ('tools/scripts/xpool_torch.py', 'tools/scripts/job_progress.py')


def run(script, be=None, poll_s=15):
    """agent 以 bash 包装调用；返回值即作业退出码。stdout 进 agent 的作业日志。"""
    sys.path.insert(0, str(HERE))
    import schema
    idx = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    attempt = re.sub(r'[^A-Za-z0-9_.~-]', '_', os.environ.get('XK_ATTEMPT') or os.environ.get('XP_ATTEMPT_ID') or str(int(now())))
    task = os.environ.get('XK_TASK', attempt)
    work = os.environ.get('XP_WORK') or os.getcwd()
    text = Path(script).read_text()
    h = schema.header(text)
    needs = json.loads(os.environ.get('XK_NEEDS_FILES') or 'null') or h['needs_files']
    # 本地节点工作区里都有的公共小工具（可续跑检查点、进度上报），Colab VM 是空盘：一律随包带上并进 PYTHONPATH（2026-11-18）
    needs = list(needs) + [x for x in COMMON_HELPERS if x not in needs and (Path(work) / x).is_file()]
    outputs = h['outputs']                 # 11-20：可以不写（VM 自动收集 t0 之后新建/改过的文件）；写了就只取这些
    if not all(safe_rel(o) for o in outputs):
        print('[colab] 拒绝：# outputs= 路径不合规（须相对工作区）'); return 2
    m_code = re.search(r'^\s*#\s*xk_code=(\S+)', text, re.M)
    m_sha = re.search(r'^\s*#\s*xk_code_sha=([0-9a-f]{64})\s*$', text, re.M)
    code_roots = [c.strip('/') for c in (m_code[1].split(',') if m_code else []) if c.strip('/')]
    tag = (h.get('env') or '').strip()
    with locked():
        ent = sessions().get(idx)
    if not ent or ent.get('stage') != 'up':
        print(f'[colab] 槽 {idx} 没有在开的会话'); return 75
    be = be or Backend()
    name, d = ent['session'], f'{REMOTE}/{attempt}'
    be_raw = be

    class _Locked:                     # 仅内核执行串行（upload/download 走 HTTP Contents API，不堵内核与状态轮询）
        def __getattr__(self, k):
            f = getattr(be_raw, k)
            if k != 'execute':
                return f

            def g(*a, **kw):
                with cli_lock(idx):
                    return f(*a, **kw)
            return g
    be = _Locked()
    env = {k: os.environ[k] for k in ('XP_GPU_GIB', 'XP_ALLOC_GIB', 'XP_CPU', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NUM_THREADS', 'XK_TASK', 'XK_ATTEMPT',
                                       'XP_JOB', 'XP_JOB_BASE', 'XP_MACHINE') if k in os.environ}
    env['XP_GPU_FRACTION'] = f"{min(0.95, float(os.environ.get('XP_GPU_GIB') or 0) / SLOTS[idx][1]):.4f}"
    est_h = max(0.25, float(os.environ.get('XK_EST_S') or h['est_s'] or h['est_h'] * 3600 or 3600) / 3600)
    stop = {'v': False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(v=True))
    with tempfile.TemporaryDirectory(prefix='xkcolab-') as tmp:
        tmp = Path(tmp)
        try:
            tb = now()
            snap = code_snapshot(m_sha[1], tmp / 'code') if (m_sha and code_roots) else None
            if snap is not None:           # 11-20：代码部分用 hub 的代码快照（已滤掉权重/结果），其余输入从 hub-host XP_WORK 取
                rest = [n for n in needs if n.strip('/') not in code_roots]
                files = collect_inputs(work, rest)
                have = {r for r, _ in files}
                files = [(r, p) for r, p in snap if r not in have] + files
            else:
                files = collect_inputs(work, needs)
            envspec, envfiles = (env_spec(tag) if tag else (None, []))
            big = [(r, p) for r, p in files if p.stat().st_size >= BIG]
            small = [x for x in files if x not in big]
            cap_mib = float(policy().get('max_upload_mib', MAX_UPLOAD_MIB))
            up_mib = sum(p.stat().st_size for _, p in small) / 2**20
            if up_mib > cap_mib:
                print(f'[colab] 代码包 {up_mib:.0f} MiB > 上限 {cap_mib:.0f} MiB（多半把结果目录当代码带上了；收窄 # code= / # needs_files=，'
                      f'大文件登记成 needs 标签放 Drive），退出码 {RC_STAGE}'); return RC_STAGE
            tar, man = build_bundle(work, script, needs, outputs, env, tmp, int(float(policy().get('max_stage_gib', 5)) * 2**30),
                                    files=small + envfiles)
            man['envspec'] = envspec
            t_bundle = now() - tb
            drive = prewarm_files(big, budget=PREWARM_IN_SESSION_MAX) + drive_inputs(text)
            cap = float(policy().get('max_drive_gib', 100)) * 2**30
            if sum(x['bytes'] for x in drive) > cap:
                raise ValueError(f'Drive 输入超过 {cap / 2**30:.0f} GiB 上限')
            man['drive'] = drive
            from agent import TORCH_STARTUP      # 与本地节点同一份显存/线程硬限额钩子（叠放时各作业锁在自己的 XP_GPU_FRACTION 内）
            man['sitecustomize'] = TORCH_STARTUP
        except EnvSpecError as e:
            print(f'[colab] 环境规格不可用（退出码 {RC_ENV}）：', e); return RC_ENV
        except RuntimeError as e:          # Drive/rclone 不可用：准备失败（hub 记同族退避）
            print(f'[colab] Drive 不可用，准备失败（退出码 {RC_STAGE}）：', e); return RC_STAGE
        except (ValueError, OSError) as e:
            print('[colab] 输入不合规，拒绝上 Colab：', e); return 2
        with locked():
            s = sessions()
            if idx in s:
                s[idx].setdefault('drivers', {})[attempt] = os.getpid()
                s[idx].update(last_busy=now(), job=task)
                s[idx].setdefault('jobs', []).append(task)
                save_sessions(s)
                claim_write(s[idx], line=os.environ.get('XP_LINE') or h['line'] or 'xkernel', job=task, est_h=est_h * 2)
        try:
            t0 = now()
            mk = tmp / 'mkdir.py'
            mk.write_text(f"from pathlib import Path\nPath({d!r}).mkdir(parents=True,exist_ok=True)\n")
            for k in range(3):
                try:
                    be.execute(name, mk, timeout=60)
                    break
                except Exception as e:  # noqa: BLE001
                    if k == 2:
                        # 11-19：VM 已死（WSL 死锁期间 A100 会话被拖死，之后 3 个作业在第一条命令就失败、被扣重试并排除 Colab）。
                        # 判定会话不可用：登记为 dead 让下一轮释放/重开，退出码 75 → agent 报 lost，不算作业失败。
                        with locked():
                            s = sessions()
                            if idx in s and s[idx].get('session') == name:
                                s[idx]['stage'] = 'stop-failed'
                                save_sessions(s)
                        log_op(f'Colab 槽 {idx} 会话 {name} 首条命令连续失败（{type(e).__name__}: {e}），判定 VM 不可用，标记待回收；作业 {task} 按 lost 退回队列', idx)
                        print('[colab] 远端会话不可用，作业退回队列：', e)
                        return 75
                    time.sleep(15)
            try:
                (tmp / 'manifest.json').write_text(json.dumps(man))
                be.upload(name, tmp / 'manifest.json', d + '/manifest.json')
                if man['drive'] or (envspec and (envspec.get('cache') or envspec.get('folder'))):
                    tf = tmp / 'drive.token'
                    tf.touch(mode=0o600)
                    tf.write_text(access_token())
                    be.upload(name, tf, d + '/drive.token')       # 只含 ≤1 h 的 access token；VM 拉完即删
                    tf.unlink()
                    print(f'[colab] Drive 输入 {len(man["drive"])} 个文件 {sum(x["bytes"] for x in man["drive"]) / 2**30:.2f} GiB，VM 侧直接拉取并核 sha256')
                with open(tar, 'rb') as f:
                    for i in range(man['parts']):
                        if stop['v']:
                            raise RuntimeError('上传中收到停止信号（闲置回收或取消）')
                        part = tmp / 'part'
                        part.write_bytes(f.read(PART))
                        bps = float(policy().get('upload_mbps') or 0) * 2**20 or UP_BPS
                        with open(STATE / 'uplink.lock', 'a') as lk:
                            fcntl.flock(lk, fcntl.LOCK_EX)      # 各槽上传串行：同一时刻只有一路占 hub-host 上行
                            for k in range(3):
                                t1 = time.time()
                                try:
                                    be.upload(name, part, f'{d}/in.part{i:03d}')
                                    time.sleep(max(0.0, part.stat().st_size / bps - (time.time() - t1)))
                                    break
                                except Exception:  # noqa: BLE001
                                    if k == 2 or stop['v']:
                                        raise
                                    time.sleep(10)
                print(f'[colab] {name} 上传 {len(man["files"])} 个文件 {tar.stat().st_size / 2**20:.1f} MiB，{now() - t0:.0f} s')
                D = repr(d)
                sup = SUP.replace('__D__', D).replace('__ENVFN__', repr(ENVFN)).replace('__COLLECT__', repr(COLLECT))
                (tmp / 'runner.py').write_text(RUNNER.replace('__D__', D).replace('__SUP__', repr(sup)))
                be.execute(name, tmp / 'runner.py', timeout=600)
            except Exception as e:  # noqa: BLE001 — 11-19：上传/启动失败不再抛出 traceback 退出 1（曾按普通失败无限重派，VM 一直开着）
                print(f'[colab] 上传/启动远端作业失败（{type(e).__name__}: {str(e)[:200]}），已传 {now() - t0:.0f} s，退出码 {RC_STAGE}')
                return RC_STAGE
            runner_ts = now()
            t_upload = runner_ts - t0
            grace = max(STAGE_GRACE_S, sum(x['bytes'] for x in man['drive']) / STAGE_BPS) + (2400 if envspec else 0)
            mark_active(idx, name, stage_until=runner_ts + grace)
            # SUP 后台线程每 8 秒在 VM 本地 touch /content/.keepalive 并采样 GPU，无需再从驱动端发 exec 保活抢占内核
            st, last = {}, now()
            while True:
                if stop['v']:
                    (tmp / 'kill.py').write_text(KILL.replace('__D__', D))
                    try:
                        be.execute(name, tmp / 'kill.py', timeout=60)
                    finally:
                        print('[colab] 收到停止信号，已结束远端作业')
                    return 143
                time.sleep(poll_s)
                if be.download(name, d + '/status.json', tmp / 'status.json', optional=True):
                    st = read_json(tmp / 'status.json', {}) or {}
                    last = now()
                    # 11-19：只有远端作业进程在跑 / GPU 有负载 / Drive 拉取解包（≤20 分钟）才算“在忙”，reap 按它判闲置
                    if (st.get('state') == 'running' or (st.get('util_pct') or 0) > 1
                            or (st.get('state') in ('staging', 'unpacking', 'env', 'env-upload') and now() - runner_ts < grace)):
                        mark_active(idx, name)
                if be.download(name, d + '/progress.json', tmp / 'progress.json', optional=True) and os.environ.get('JOB_PROGRESS'):
                    shutil.copy(tmp / 'progress.json', os.environ['JOB_PROGRESS'])
                with locked():
                    s = sessions()
                    if idx in s:
                        s[idx]['last_busy'] = now()
                        hb_obj = dict(ts=st.get('ts') or now(), util_pct=st.get('util_pct'), memory_used_gib=st.get('memory_used_gib'),
                                      total_memory_gib=st.get('total_memory_gib'))
                        save_sessions(s)
                        write_gpu_status(s, hb_idx=idx, hb=hb_obj)
                        claim_write(s[idx], line=h['line'] or 'xkernel', job=task, est_h=est_h * 2, hb=hb_obj)
                if st.get('state') == 'done':
                    break
                if now() - last > 600:
                    print('[colab] 10 分钟拿不到远端状态，按失败退出'); return 75
                if now() - t0 > est_h * 2 * 3600 + 1800:
                    stop['v'] = True
                    print('[colab] 超过 2× 预计时长')
            if man['drive'] and be.download(name, d + '/staged.json', tmp / 'staged.json', optional=True):
                sj = read_json(tmp / 'staged.json', {}) or {}
                print(f'[colab] VM 从 Drive 拉取 {sj.get("files")} 个文件 {(sj.get("bytes") or 0) / 2**30:.2f} GiB，{sj.get("seconds")} s，sha256 全部核对')
            if be.download(name, d + '/job.log', tmp / 'job.log', optional=True):
                print('[colab] —— 远端日志末尾 ——')
                print(''.join((tmp / 'job.log').read_text(errors='replace').splitlines(True)[-200:]))
            res, rc = st.get('result') or {}, st.get('rc', 1)
            tim = dict(task=task, attempt=attempt, session=name, gpu=SLOTS.get(idx, ('?',))[0], bundle_s=round(t_bundle, 1),
                       upload_s=round(t_upload, 1), bundle_mib=round(tar.stat().st_size / 2**20, 1))
            if man['drive'] and be.download(name, d + '/staged.json', tmp / 'staged2.json', optional=True):
                sj = read_json(tmp / 'staged2.json', {}) or {}
                tim.update(drive_s=sj.get('seconds'), drive_gib=round((sj.get('bytes') or 0) / 2**30, 3))
            if envspec and be.download(name, d + '/env.json', tmp / 'env.json', optional=True):
                ej = read_json(tmp / 'env.json', {}) or {}
                tim.update(env_how=ej.get('how'), env_s=ej.get('seconds'), env_probe=(ej.get('probe') or '')[:300])
                print(f"[colab] 环境 {envspec['tag']}：{ej.get('how')}，{ej.get('seconds')} s；{(ej.get('probe') or '')[:200]}")
            if envspec and be.download(name, d + '/env_upload.json', tmp / 'env_upload.json', optional=True):
                tim['env_upload'] = read_json(tmp / 'env_upload.json', {})
            if st.get('t0') and st.get('end'):
                tim['run_s'] = round(st['end'] - st['t0'], 1)
            if str(res.get('error') or '').startswith('drive staging'):
                print(f'[colab] VM 从 Drive 拉取输入失败：{res["error"]}，退出码 {RC_STAGE}')
                return RC_STAGE
            if str(res.get('error') or '').startswith('env:'):
                if be.download(name, d + '/env.log', tmp / 'env.log', optional=True):
                    print('[colab] —— 环境构建日志末尾 ——')
                    print(''.join((tmp / 'env.log').read_text(errors='replace').splitlines(True)[-60:]))
                print(f'[colab] VM 上建/恢复环境 {tag} 失败（不替换版本、不回落 python3）：{res["error"][:300]}，退出码 {RC_ENV}')
                return RC_ENV
            if res.get('sha256'):
                tr = now()
                ok = be.download(name, d + '/result.tar', tmp / 'result.tar')
                if not ok or sha256(tmp / 'result.tar') != res['sha256']:
                    print('[colab] 产物取回失败或 sha256 不符'); return rc or 1
                inputs = {f['path'] for f in man['files']}
                with tarfile.open(tmp / 'result.tar') as t:
                    if outputs:
                        members = [m for m in t.getmembers() if safe_rel(m.name) and (m.isfile() or m.isdir())
                                   and any(m.name == o or m.name.startswith(o.rstrip('/') + '/')
                                           or (any(ch in o for ch in '*?[') and fnmatch.fnmatchcase(m.name, o)) for o in outputs)]   # 11-20：VM 侧按 glob 打包，取回侧也要按 glob 认
                    else:                  # 自动收集：不许覆盖上传的输入、不落 data/ 与环境规格
                        members = [m for m in t.getmembers() if safe_rel(m.name) and m.isfile() and m.name not in inputs
                                   and not m.name.startswith(('data/', '_xkenv/'))]
                    t.extractall(work, members=members, filter='data')
                roots = [r for r in (res.get('collected') or outputs) if safe_rel(r)]
                write_json(STATE / 'outputs' / f'{task}.json', dict(task=task, attempt=attempt, outputs=roots, files=len(members),
                                                                   bytes=res['bytes'], auto=not outputs, ts=now()))
                tim.update(return_s=round(now() - tr, 1), result_mib=round(res['bytes'] / 2**20, 2), outputs=roots[:20])
                print(f'[colab] 取回 {len(members)} 项产物（{res["bytes"] / 2**20:.1f} MiB，sha256 已核对'
                      f'{"，自动收集" if not outputs else ""}）→ {", ".join(roots[:5])}，用时 {now() - t0:.0f} s')
            else:
                print('[colab] 未取回产物：', res.get('error'))
                rc = rc or 1
            tim['rc'] = rc
            print('[colab] 计时 ' + json.dumps(tim, ensure_ascii=False))
            with open(STATE / 'timings.jsonl', 'a') as f:
                f.write(json.dumps(dict(tim, ts=now()), ensure_ascii=False) + '\n')
            return rc
        finally:
            with locked():
                s = sessions()
                if idx in s:
                    alive = drivers_alive(s[idx])
                    alive.pop(attempt, None)
                    s[idx]['drivers'] = alive
                    s[idx].update(last_busy=now(), job=next(iter(alive), None))
                    save_sessions(s)
                    if not alive:
                        claim_write(s[idx])


def status():
    s = sessions()
    print(json.dumps(dict(sessions={k: {x: v.get(x) for x in ('session', 'gpu', 'stage', 'started', 'job')} for k, v in s.items()},
                          gate={k: gate(k, s={x: y for x, y in s.items() if x != k}) for k in SLOTS},
                          floor=policy().get('cu_floor', 100)), ensure_ascii=False, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest='op', required=True)
    for op in ('acquire', 'release'):
        sp.add_parser(op).add_argument('index')
    sp.add_parser('run').add_argument('script')
    sp.add_parser('reap')
    sp.add_parser('prewarm').add_argument('script')
    sp.add_parser('status')
    a = ap.parse_args(argv)
    if a.op == 'acquire':
        return acquire(a.index)
    if a.op == 'release':
        return release(a.index)
    if a.op == 'run':
        return run(a.script)
    if a.op == 'reap':
        return reap()
    if a.op == 'prewarm':
        return prewarm_cmd(a.script)
    return status()


if __name__ == '__main__':
    sys.exit(main())
