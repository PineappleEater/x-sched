#!/usr/bin/env python3
"""运行中 GPU 空转守卫（用户 2026-11-21 03:4x 批准“三个都做”）。compute_watch.py 每轮（cron 每 5 分钟）调用 tick()。

1. 判空转：在跑的 GPU 作业，hub 运行回执（attempts[*].receipt）窗口 window_s ≥ 600、已跑 ≥ 15 分钟，且
   gpu_busy_ratio < 0.15、cpu_cores_avg < 2、cpu_granted ≥ 8 → 记进 _xpool/perf/idle_families.json（键 = 族根，
   见 fam_root），并按告警路由（alert_routing.json kind=job，只发所属线）通知，正文带数字和尽力而为的 py-spy 调用栈。
   同一族根 60 分钟内只发一次。GPU 忙碌 0.46 / 1 核这类（如请求串行）不触发——阈值 0.15 是有意的。
2. 被标记的族根，perf_gate 在提交时要求带改后实测的性能收据（见 perf_gate.idle_family_problems）。
3. 自动解除：同族根有在跑作业回执 window_s ≥ 600 且 gpu_busy_ratio ≥ 0.5 → 去掉标记、写调度日志。
4. 超核告警（11-21 16:5x，sm 建议）：在跑作业回执窗口 ≥ 600 s、cpu_cores_avg > OVER_FRAC × cpu_granted 且多出 ≥ OVER_MIN_EXTRA 核
   → 发所属线（kind=job，同族根 60 分钟一次），只告警不标记。exp-batch-cmp-d1f 的 worker 在 torch import 之后才设 OMP_NUM_THREADS=1，
   libgomp 自旋，每个作业约 21 核/申报 16 核，单晚 CPU 是单独跑时的约 100 倍，1 小时后才被人发现。
只读 hub；不杀、不改任何作业。用法：python3 tools/scripts/gpu_idle_guard.py [tick|list|clear <族根>] [--dry-run]
"""
import json
import os
import re
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.environ.get('PHD_WS') or os.path.abspath(os.path.join(HERE, '..', '..'))
IDLE_BUSY, IDLE_CORES, IDLE_GRANTED = 0.15, 2.0, 8.0
MIN_WINDOW_S, MIN_AGE_S = 180, 240
DEFAULT_GPU_STARTUP_S = 600
VLLM_WARMUP_AGE_S, VLLM_MIN_WINDOW_S = 900, 600   # 12-02（SF-0143-6218）：vLLM/大模型冷启动权重加载期豁免（满 15m 且窗口 ≥10m 或显存/吞吐已就绪才判空转）
COLD_CUDA_VRAM_GIB = 1.5
PREHEAT_MAX_AGE_S = VLLM_WARMUP_AGE_S
_LLM_COLDSTART_RE = re.compile(
    r'\b(vllm|sglang|llm[-_]?serve|nemotron|qwen|llama|deepseek|mistral|mixtral|gemma|baichuan|internlm)\b',
    re.I,
)
CLEAR_BUSY = 0.5
ALERT_COOLDOWN_MIN = 60
OVER_FRAC, OVER_MIN_EXTRA = 1.2, 2.0
# 11-21 用户批准：抓“高 CPU + 低 GPU（GPU 在等 CPU，噪声邻居）”与“单卡作业多进程 CUDA 上下文泄漏”
CPU_BOUND_GPU_MAX = 0.25
CPU_BOUND_FRAC = 0.7
CPU_BOUND_MIN_CORES = 4.0
CUDA_PROCS_MAX = 4
CUDA_BLOAT_MIN_AGE_S = 120
# 11-23 用户批准（4 分钟快检 + 短作业批次检测 + 自动熔断排队兄弟，绝不杀在跑）：
CUDA_HOLD_PROCS = 8
SHORT_DONE_MIN_N = 3
SHORT_DONE_BUSY_MAX = 0.25
SHORT_DONE_WINDOW_S = 3600
SHORT_DONE_MIN_WIN_S = 30
AUTO_HOLD_MIN_TASKS = 2
# 2026-12-03（SF-20261203-1412-8a14）：进程长时间处于内核 D 态（如 NFS/NAS 读取卡死 folio_wait_bit_common）或宿主机 NAS 探活已卡死，
# 改报【IO 卡死】，绝不记成代码空转，也不给族加 perf_receipt 门槛或触发低效 family hold。
IO_STALL_D_STREAK_S = 120.0
IO_STALL_D_FRAC = 0.35
# SF-20261203-1717：IO 卡死告警前，(a) 日志/进度/检查点 N 分钟内有推进则不报；(b) 需连续两次巡检样本都命中才报。
IO_STALL_PROGRESS_MIN = float(os.environ.get('XK_IO_STALL_PROGRESS_MIN', '10'))
IO_STALL_CONSECUTIVE = 2
def _xk_mod(mod_name, ws=None):
    import importlib
    try:
        return importlib.import_module(f'x_sched.kernel.{mod_name}')
    except ImportError:
        kdir = os.path.join(ws or WS, 'tools', 'xkernel')
        if os.path.isdir(kdir) and kdir not in sys.path:
            sys.path.insert(0, kdir)
        return importlib.import_module(mod_name)


def _load_ssh_aliases():
    try:
        return _xk_mod('cluster').ssh_aliases()
    except Exception:  # noqa: BLE001
        try:
            return json.loads(os.environ.get('CS_SSH_ALIASES', '{}'))
        except ValueError:
            return {}


# hub 的 slot 主机名 → ssh 别名（同一台物理机多个入口）。没有的按原名试。
SSH_ALIAS = _load_ssh_aliases()
PYSPY_CANDIDATES = ('py-spy', '/root/miniconda3/bin/py-spy', '$HOME/.local/bin/py-spy', '/root/.local/bin/py-spy',
                    '$HOME/miniconda3/bin/py-spy')
_VER_TAIL = re.compile(r'(?:-(?:v|r|c)\d+[a-z]?)+$')


def fam_root(name):
    """族根：去掉末尾版本后缀（-v14、-r2、-c4-v4、-r30b …），再按 hub 的 family 规则（末尾 -f/-s/-p/-seed… 数字段、中间纯数字段→N）。
    11-21：定义只在 perf_gate.fam_root 一处（标记与拦截必须同口径），这里优先调用它；导入失败才用下面的本地兜底。"""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from perf_gate import fam_root as _pg_fam_root
        return _pg_fam_root(name)
    except Exception:                            # noqa: BLE001
        pass
    base = _VER_TAIL.sub('', name or '')
    try:
        return _xk_mod('schema').family(base)
    except Exception:                            # noqa: BLE001
        base = re.sub(r'(?:-(?:f|s|p|v|r|seed|fold|rep)\d+)+$', '', base)
        return '-'.join('N' if p.isdigit() else p for p in base.split('-'))


def state_path(ws=None):
    return os.path.join(ws or WS, '_xpool', 'perf', 'idle_families.json')


def load(ws=None):
    try:
        with open(state_path(ws)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save(st, ws=None):
    p = state_path(ws)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + '.tmp', 'w') as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    os.replace(p + '.tmp', p)


def _read(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return {}


def _write(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + '.tmp'
    json.dump(d, open(tmp, 'w'), ensure_ascii=False)
    os.replace(tmp, p)


def _in_model_coldstart(a, t, r, age, win):
    """12-02（SF-0143-6218）：识别 vLLM / 大模型冷启动加载权重阶段，避免 safetensors 读盘与图编译期被误判为 GPU 空转。
    满足任一即处于加载宽限期：
    1) 回执/进度显式标记 health_ready=False 或 stage='loading'（且未超时 15 分钟）；
    2) 属于 llm-serve / vLLM / SGLang / 30B+ 大模型族，且尚未同时跑满 VLLM_WARMUP_AGE_S(900s) 与采样窗口 VLLM_MIN_WINDOW_S(600s)
       （除非健康探针 health_ready=True 且已有正吞吐 rate_per_s>0 且窗口已满 MIN_WINDOW_S）；
    3) 大显存 GPU 作业（gpu_gib ≥ 20G）实测显存峰值尚未达到申报值 35%（权重仍在从共享盘往显存搬运），且 age < VLLM_WARMUP_AGE_S。"""
    if age >= VLLM_WARMUP_AGE_S and win >= VLLM_MIN_WINDOW_S:
        return False
    hv = r.get('halving') if isinstance(r.get('halving'), dict) else {}
    if r.get('health_ready') is False or hv.get('health_ready') is False or str(hv.get('stage') or '').lower() in ('loading', 'warmup', 'init'):
        return age < VLLM_WARMUP_AGE_S
    kind = str((t or {}).get('kind') or '').strip().lower()
    caps = (t or {}).get('requires_cap') or ()
    ident = ' '.join([str(a.get('task') or ''), str((t or {}).get('family') or ''), str((t or {}).get('card') or '')])
    is_llm = (kind == 'llm-serve') or ('vllm' in caps) or bool(_LLM_COLDSTART_RE.search(ident))
    gpu_gib = float((t or {}).get('gpu_gib') or 0.0)
    vpeak = r.get('vram_peak_gib')
    vram_unloaded = gpu_gib >= 20.0 and isinstance(vpeak, (int, float)) and vpeak < max(4.0, 0.35 * gpu_gib)
    if is_llm:
        ready_and_serving = (
            (r.get('health_ready') is True or hv.get('health_ready') is True)
            and float(r.get('rate_per_s') or 0.0) > 0.0
            and not vram_unloaded
        )
        if not ready_and_serving:
            return True
    if vram_unloaded and age < VLLM_WARMUP_AGE_S:
        return True
    return False


def io_stalled_info(a, t, hosts, now):
    """判别在跑 GPU 作业是否因内核 D 态 / 共享 NAS 读盘卡死导致 0% GPU，避免误判为代码空转。"""
    if (a.get('state') != 'running') or not float((t or {}).get('gpu_gib') or 0) > 0:
        return None
    # SF-20261203-2036-bae3：代码快照缺模块/缺文件绝不误归因为 NAS IO
    if str(a.get('reason') or '').startswith(('IMPORT_ERR', 'CODE_MISSING_FILE')):
        return None
    r = a.get('receipt') or {}
    busy = r.get('gpu_busy_ratio')
    if busy is not None and float(busy) >= CLEAR_BUSY:
        return None
    win = float(r.get('window_s') or 0.0)
    d_s = float(r.get('d_state_s') or 0.0)
    d_streak = float(r.get('d_state_streak_s') or 0.0)
    d_wchan = str(r.get('d_state_wchan') or '')
    host = str(a.get('host') or str(a.get('slot') or '').split('/')[0])
    hinfo = (hosts or {}).get(host) or {}
    for dz in (hinfo.get('d_zombies') or ()):
        if dz.get('kind') == 'd_state' and dz.get('job') == a.get('task'):
            dz_age = float(dz.get('age_s') or 0.0)
            if dz_age > d_streak:
                d_streak = dz_age
            if dz_age > d_s:
                d_s = dz_age
            if not d_wchan and dz.get('wchan'):
                d_wchan = str(dz.get('wchan'))
    ih = hinfo.get('io_health') if isinstance(hinfo.get('io_health'), dict) else {}
    sip = hinfo.get('shared_io_pause') if isinstance(hinfo.get('shared_io_pause'), dict) else {}
    host_io_stalled = bool(ih.get('stalled') or ih.get('paused') or sip)
    d_state_hit = (d_streak >= IO_STALL_D_STREAK_S) or (d_s >= IO_STALL_D_STREAK_S and (win <= 0 or d_s >= IO_STALL_D_FRAC * win))
    cores = r.get('cpu_cores_avg')
    host_stall_hit = host_io_stalled and busy is not None and float(busy) < IDLE_BUSY and (cores is None or float(cores) < IDLE_CORES)
    if not (d_state_hit or host_stall_hit):
        return None
    return dict(
        host=host,
        d_state_s=round(d_s, 1),
        d_state_streak_s=round(d_streak, 1),
        wchan=d_wchan,
        host_io_stalled=host_io_stalled,
        io_mb_s=ih.get('mb_s') if ih else sip.get('mb_s'),
        io_path=ih.get('path') or sip.get('path') or '',
        io_err=ih.get('err') or sip.get('err') or '',
    )


def io_progress_recent(a, now, win_min=None):
    """作业日志 mtime / 进度文件 / 检查点 / 进度速率在最近 win_min 分钟内有推进 → True（此时 D 态/NAS 探活命中也属误报）。"""
    lim = float(IO_STALL_PROGRESS_MIN if win_min is None else win_min) * 60.0
    r = a.get('receipt') or {}
    for k in ('log_age_s', 'progress_age_s'):
        v = r.get(k)
        if isinstance(v, (int, float)) and v < lim:
            return True
    ck = a.get('ckpt_ts')
    if isinstance(ck, (int, float)) and ck > 0 and now - float(ck) < lim:
        return True
    return False


def _recent_half_p50(a, r, key='recent_gpu_busy_p50', fallback_sm=True):
    """返回最近半程/稳态窗口的 GPU 忙碌率中位数（若回执未提供则回退读 a['samples']['sm'] 后半段）。"""
    v = r.get(key)
    if isinstance(v, (int, float)):
        return float(v)
    if fallback_sm:
        sm = (a.get('samples') or {}).get('sm') or ()
        vals = [float(x) for x in sm if isinstance(x, (int, float)) and x >= 0]
        if len(vals) >= 4:
            half = sorted(vals[len(vals) // 2:])
            return half[len(half) // 2]
    return None


def _in_ram_preheat(a, t, r, age, now):
    """2026-12-05 (SF-20261204-2014-ac6b)：对齐 44887576 的 cold CUDA 判定（<1.5 GiB）——
    一次性 CPU/RAM 预热阶段（尚未实质分配 CUDA 显存，或首次实质分配显存后稳态窗口未满 MIN_WINDOW_S）不判空转。"""
    gpu_gib = float((t or {}).get('gpu_gib') or 0.0)
    vpeak = r.get('vram_peak_gib')
    if gpu_gib >= 4.0 and isinstance(vpeak, (int, float)) and vpeak < COLD_CUDA_VRAM_GIB and age < PREHEAT_MAX_AGE_S:
        return True
    act_ts = r.get('cuda_active_ts')
    if isinstance(act_ts, (int, float)) and act_ts > 0 and now - float(act_ts) < MIN_WINDOW_S:
        return True
    return False


def _in_gpu_startup(a, now, startup_s):
    age = now - float(a.get('started_ts') or now)
    receipt = a.get('receipt') or {}
    return not receipt.get('first_gpu_busy_ts') and (
        age < startup_s or receipt.get('startup_activity') is True
    )


def _startup_window(task, stats):
    family = (stats.get('families') or {}).get(_xk_mod('runstats').fam_key_of(task)) or {}
    p90 = (family.get('gpu_startup_s') or {}).get('p90')
    return max(MIN_AGE_S, p90) if isinstance(p90, (int, float)) and p90 >= 0 else DEFAULT_GPU_STARTUP_S


def classify(a, t, now, startup_s=0):
    """一个在跑尝试 → 'idle' | 'good' | None（数据不够或不是 GPU 作业）。"""
    if (a.get('state') != 'running') or not float((t or {}).get('gpu_gib') or 0) > 0:
        return None
    r = a.get('receipt') or {}
    win, busy = float(r.get('window_s') or 0), r.get('gpu_busy_ratio')
    ss_win, ss_busy = float(r.get('steady_window_s') or 0), r.get('steady_gpu_busy_ratio')
    if ss_busy is not None and ss_win >= MIN_WINDOW_S:
        eff_busy, eff_win = float(ss_busy), ss_win
    else:
        if win < MIN_WINDOW_S or busy is None:
            return None
        eff_busy, eff_win = float(busy), win
    rec_p50 = _recent_half_p50(a, r)
    if eff_busy >= CLEAR_BUSY or (rec_p50 is not None and rec_p50 >= CLEAR_BUSY and eff_win >= MIN_WINDOW_S):
        return 'good'
    cores, granted = r.get('cpu_cores_avg'), float(r.get('cpu_granted') or (a.get('booked') or {}).get('cpu') or 0)
    age = now - float(a.get('started_ts') or now)
    if (_in_gpu_startup(a, now, startup_s) or _in_model_coldstart(a, t, r, age, eff_win)
            or _in_ram_preheat(a, t, r, age, now)):
        return None
    if rec_p50 is not None and rec_p50 >= IDLE_BUSY:
        return None
    if age >= MIN_AGE_S and eff_busy < IDLE_BUSY and cores is not None and cores < IDLE_CORES and granted >= IDLE_GRANTED:
        return 'idle'
    return None


def over_cores(a, now):
    """在跑尝试实际平均用核超过分到的 OVER_FRAC 倍（且至少多 OVER_MIN_EXTRA 核）→ (平均核, 分到)，否则 None。GPU/CPU 作业都看。"""
    if a.get('state') != 'running':
        return None
    r = a.get('receipt') or {}
    cores, granted = r.get('cpu_cores_avg'), float(r.get('cpu_granted') or (a.get('booked') or {}).get('cpu') or 0)
    if cores is None or granted <= 0 or float(r.get('cpu_window_s') or r.get('window_s') or 0) < MIN_WINDOW_S:
        return None
    if now - float(a.get('started_ts') or now) < MIN_AGE_S:
        return None
    if cores > OVER_FRAC * granted and cores - granted >= OVER_MIN_EXTRA:
        return float(cores), granted
    return None


def cpu_bound_gpu(a, t, now):
    """11-21 用户批准：GPU 作业所在卡持续低忙碌（<25%，叠卡用整卡 card_util_avg 作严格上界）而作业吃满核
    （≥max(4, 0.7×分到核)）→ 判“GPU 在等 CPU”（噪声邻居：既闲 GPU 又挤爆同机 CPU）。返回证据 dict，否则 None。"""
    if (a.get('state') != 'running') or not float((t or {}).get('gpu_gib') or 0) > 0:
        return None
    age = now - float(a.get('started_ts') or now)
    if age < MIN_AGE_S:
        return None
    r = a.get('receipt') or {}
    busy, bwin = r.get('gpu_busy_ratio'), float(r.get('window_s') or 0)
    ss_busy, sswin = r.get('steady_gpu_busy_ratio'), float(r.get('steady_window_s') or 0)
    cutil, cwin = r.get('card_util_avg'), float(r.get('card_util_window_s') or 0)
    if _in_model_coldstart(a, t, r, age, max(bwin, cwin, sswin)) or _in_ram_preheat(a, t, r, age, now):
        return None
    if ss_busy is not None and sswin >= MIN_WINDOW_S:
        util, uwin, stacked = float(ss_busy), sswin, False
    elif busy is not None and bwin >= MIN_WINDOW_S:
        util, uwin, stacked = float(busy), bwin, False
    elif cutil is not None and cwin >= MIN_WINDOW_S:
        util, uwin, stacked = float(cutil), cwin, (int(r.get('card_jobs') or 1) > 1)
    else:
        return None
    rec_p50 = _recent_half_p50(a, r)
    rec_cp50 = _recent_half_p50(a, r, key='recent_card_util_p50', fallback_sm=False)
    if util >= CPU_BOUND_GPU_MAX or (rec_p50 is not None and rec_p50 >= CPU_BOUND_GPU_MAX) or (rec_cp50 is not None and rec_cp50 >= CPU_BOUND_GPU_MAX):
        return None
    cores = r.get('cpu_cores_avg')
    granted = float(r.get('cpu_granted') or (a.get('booked') or {}).get('cpu') or 0)
    cpu_win = float(r.get('cpu_window_s') or r.get('window_s') or cwin or 0)
    if cores is None or granted <= 0 or cpu_win < MIN_WINDOW_S:
        return None
    if float(cores) >= max(CPU_BOUND_MIN_CORES, CPU_BOUND_FRAC * granted):
        return dict(util=util, stacked=stacked, card_jobs=int(r.get('card_jobs') or 1),
                    cores=float(cores), granted=granted, window_s=int(uwin))
    return None


def cuda_ctx_bloat(a, t, now):
    """11-21 用户批准：单卡作业拉起过多 CUDA 进程（如 16 个 DataLoader worker 各建一个 CUDA 上下文，白吃几十 G 显存与核）。
    优先用单作业 cuda_procs（裸机 nvidia-smi 或容器 torch_mem）；容器机缺失时用卡级 card_own_procs > 4×同卡作业数兜底。"""
    if (a.get('state') != 'running') or not float((t or {}).get('gpu_gib') or 0) > 0:
        return None
    if now - float(a.get('started_ts') or now) < CUDA_BLOAT_MIN_AGE_S:
        return None
    r = a.get('receipt') or {}
    jp = r.get('cuda_procs')
    if isinstance(jp, int) and jp > CUDA_PROCS_MAX:
        return dict(scope='job', procs=jp, card_jobs=int(r.get('card_jobs') or 1), limit=CUDA_PROCS_MAX)
    cp = r.get('card_own_procs')
    cj = max(1, int(r.get('card_jobs') or 1))
    lim = CUDA_PROCS_MAX * cj
    if isinstance(cp, int) and cp > lim:
        return dict(scope='card', procs=cp, card_jobs=cj, limit=lim)
    return None


def _ssh_alias(host):
    h = (host or '').split('/')[0]
    return SSH_ALIAS.get(h, h)


def pyspy_dump(slot, attempt_task, timeout=40):
    """尽力而为：到作业所在机器按 XK_ATTEMPT 找 CPU 最高的进程，py-spy dump 前 25 行。拿不到返回 ''。"""
    alias = _ssh_alias(slot)
    pys = ' '.join(PYSPY_CANDIDATES)
    marker = shlex.quote(f'XK_ATTEMPT={attempt_task}')
    remote = (f'P=""; best=-1; for p in $(ls /proc | grep -E "^[0-9]+$"); do '
              f'grep -Fqxz -- {marker} /proc/$p/environ 2>/dev/null || continue; '
              f'c=$(ps -o pcpu= -p $p 2>/dev/null | tr -d " " | cut -d. -f1); [ -n "$c" ] && [ "$c" -gt "$best" ] && best=$c && P=$p; done; '
              f'[ -z "$P" ] && exit 0; for s in {pys}; do s=$(eval echo $s); x=$(command -v $s 2>/dev/null || ([ -x "$s" ] && echo $s)); '
              f'[ -n "$x" ] && {{ timeout 20 $x dump --pid $P 2>&1 | head -25; exit 0; }}; done')
    runner = _xk_mod('remote_exec')
    cmd = (['bash', '-c', remote] if alias is None else
           runner.ssh_argv(alias, remote, max(1, timeout - 8), options=('-n',)))
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:                            # noqa: BLE001
        return ''
    keep = [ln for ln in out.splitlines() if ln.strip() and not ln.startswith(('Process ', 'Python v'))]
    return '\n'.join(keep[:20])


def _log_op(text, ws):
    try:
        subprocess.run([os.path.join(ws, 'tools/scripts/log_op.sh'), '调度·空转守卫', text], cwd=ws, timeout=30, capture_output=True)
    except Exception:                            # noqa: BLE001
        pass


def _hub_family(family, action, reason=None, kind=None):
    """调用 hub /v1/family（hold/resume）。失败返回 False，不拖垮守卫巡检。"""
    try:
        xctl = _xk_mod('xctl')
        body = dict(family=family, action=action)
        if reason:
            body['reason'] = reason
        if kind:
            body['kind'] = kind
        xctl.post('/v1/family', body, actor='gpu_idle_guard')
        return True
    except Exception:                            # noqa: BLE001
        return False


def short_done_idle(atts, tasks, now):
    """2026-11-23：短作业（1–4 分钟即 done）躲过在跑守卫时的批次兜底——1 小时内同族根 ≥3 个已结束 GPU 作业
    实测忙碌均值 < 25% 且最高 < 50% → 判为短作业批次低效，纳入标记、告警与排队自动暂停。"""
    by_root = {}
    for a in atts.values():
        if a.get('state') != 'done':
            continue
        tname = a.get('task') or ''
        t = tasks.get(tname) or {}
        if float(t.get('gpu_gib') or 0) <= 0:
            continue
        fin = float(a.get('finished_ts') or 0)
        if fin <= 0 or now - fin > SHORT_DONE_WINDOW_S:
            continue
        r = a.get('receipt') or {}
        if r.get('startup_activity') is True and not r.get('first_gpu_busy_ts'):
            continue
        busy = r.get('gpu_busy_ratio')
        win = float(r.get('window_s') or 0)
        if busy is None and r.get('card_util_avg') is not None:
            busy = r.get('card_util_avg')
            win = float(r.get('card_util_window_s') or 0)
        if busy is None or win < SHORT_DONE_MIN_WIN_S:
            continue
        if float(r.get('d_state_streak_s') or 0) >= IO_STALL_D_STREAK_S or float(r.get('d_state_s') or 0) >= max(60.0, IO_STALL_D_FRAC * win):
            continue
        root = fam_root(tname)
        slot_map = by_root.setdefault(root, {})
        prev = slot_map.get(tname)
        if prev is None or fin > prev['fin']:
            slot_map[tname] = dict(task=tname, slot=a.get('slot'), busy=float(busy), cores=r.get('cpu_cores_avg'),
                                   granted=r.get('cpu_granted'), window_s=win, fin=fin,
                                   line=t.get('line') or a.get('line') or '', card=t.get('card') or '',
                                   family=t.get('family') or a.get('family') or '')
    out = {}
    for root, tmap in by_root.items():
        if len(tmap) < SHORT_DONE_MIN_N:
            continue
        rows = sorted(tmap.values(), key=lambda x: x['fin'])
        avg_busy = sum(x['busy'] for x in rows) / len(rows)
        if avg_busy < SHORT_DONE_BUSY_MAX and max(x['busy'] for x in rows) < CLEAR_BUSY:
            out[root] = dict(avg_busy=avg_busy, n=len(rows), rows=rows,
                             line=rows[-1]['line'], card=rows[-1]['card'], family=rows[-1]['family'])
    return out


def tick(snap=None, ws=None, now=None, post=None, dump=pyspy_dump, dry=False, hold_fn=None, startup_stats=None):
    """一轮：标记新空转族、短作业批次检出、严重低效自动暂停排队兄弟（绝不杀在跑）、发告警、自动解除。"""
    ws, now = ws or WS, now or time.time()
    if snap is None:
        view = _xk_mod('view', ws)
        snap = view._client().get('/v1/snapshot')
    if post is None:
        sys.path.insert(0, os.path.join(ws, 'tools/scripts'))
        from alert_outbox import post
    tasks, atts, hosts = snap.get('tasks') or {}, snap.get('attempts') or {}, snap.get('hosts') or {}
    if startup_stats is None:
        try:
            startup_stats = _xk_mod('runstats', ws).load_stats(remote='local')
        except (ImportError, OSError, ValueError):
            startup_stats = {}
    st = load(ws)
    out = dict(marked=[], cleared=[], alerted=[], over=[], cpu_bound=[], cuda_bloat=[], short_idle=[], held=[], resumed=[], io_stall=[])
    good, severe = {}, {}
    perf_dir = os.path.dirname(state_path(ws))
    over_path = os.path.join(perf_dir, 'cpu_over_alerts.json')
    bound_path = os.path.join(perf_dir, 'cpu_bound_alerts.json')
    bloat_path = os.path.join(perf_dir, 'cuda_bloat_alerts.json')
    io_path = os.path.join(perf_dir, 'io_stall_alerts.json')
    holds_path = os.path.join(perf_dir, 'perf_auto_holds.json')
    iop_path = os.path.join(perf_dir, 'io_prev_samples.json')
    io_prev, io_cur = _read(iop_path), {}      # 上一轮各作业的 IO 卡死连续命中数；本轮未命中的自然清零
    over_seen, bound_seen, bloat_seen, io_seen, auto_holds = (
        _read(over_path), _read(bound_path), _read(bloat_path), _read(io_path), _read(holds_path)
    )

    def _note_severe(root, tname, why, line):
        sv = severe.setdefault(root, dict(tasks=set(), reasons=set(), line=line or ''))
        sv['tasks'].add(tname)
        sv['reasons'].add(why)
        if line and not sv['line']:
            sv['line'] = line

    code_fail_tasks = {
        a.get('task') for a in atts.values()
        if a.get('state') == 'failed' and str(a.get('reason') or '').startswith(('IMPORT_ERR', 'CODE_MISSING_FILE'))
    }
    for aid, a in atts.items():
        t = tasks.get(a.get('task')) or {}
        line = t.get('line') or a.get('line')
        ov = over_cores(a, now)
        if ov and line:
            oroot = fam_root(a.get('task'))
            if now - float(over_seen.get(oroot) or 0) >= ALERT_COOLDOWN_MIN * 60:
                stack = '' if dry else dump(a.get('slot'), a.get('task'))
                txt = (f'【超核】{a.get("task")}（{a.get("slot")}，已跑 {round((now - float(a.get("started_ts") or now)) / 60)} 分钟）运行回执：'
                       f'平均 {ov[0]:.1f} 核，分到 {ov[1]:g} 核（>{OVER_FRAC:g} 倍）。多出来的核在挤同机其他作业，常见是线程失控：'
                       f'OMP/MKL 线程数在 import torch/numpy 之后才设（不生效）、ProcessPool 子进程各开满线程、libgomp 自旋等待。'
                       f'修法：在任何 import 之前设 OMP_NUM_THREADS/MKL_NUM_THREADS，子进程里再 torch.set_num_threads(1)，必要时 OMP_WAIT_POLICY=PASSIVE；'
                       f'或者如实申报核数。'
                       + (f'\npy-spy（CPU 最高的进程）：\n{stack}' if stack else ''))
                if not dry:
                    post(line, txt, dedup=f'cpu-over:{oroot}', cooldown_min=ALERT_COOLDOWN_MIN, kind='job')
                    over_seen[oroot] = round(now)
                out['over'].append(oroot)
        startup_s = _startup_window(dict(t, id=t.get('id') or a.get('task')), startup_stats) if a.get('state') == 'running' and t.get('gpu_gib') else 0
        cb = None if _in_gpu_startup(a, now, startup_s) else cpu_bound_gpu(a, t, now)
        if cb and line:
            broot = fam_root(a.get('task'))
            _note_severe(broot, a.get('task'), f'cpu_bound({cb["util"]:.0%})', line)
            if now - float(bound_seen.get(broot) or 0) >= ALERT_COOLDOWN_MIN * 60:
                stack = '' if dry else dump(a.get('slot'), a.get('task'))
                where = (f'整卡忙碌均值 {cb["util"]:.1%}（同卡 {cb["card_jobs"]} 个作业，单作业上界 ≤{cb["util"]:.1%}）'
                         if cb['stacked'] else f'GPU 忙碌 {cb["util"]:.1%}')
                txt = (f'【GPU 等 CPU】{a.get("task")}（{a.get("slot")}，已跑 {round((now - float(a.get("started_ts") or now)) / 60)} 分钟）运行回执：'
                       f'{where}，但 CPU 平均占 {cb["cores"]:.1f} 核 / 分到 {cb["granted"]:g} 核（窗口 {cb["window_s"]} 秒）。'
                       f'这类高 CPU + 低 GPU 作业既浪费本卡又会把同机其他卡拖死。'
                       f'建议改法：① 在线解码/重预处理（如 PNG/视频解码）先用纯 CPU 作业预解码落缓存（三段式剥离）或改用 GPU 硬解；'
                       f'② LLM+沙箱类作业提高推理请求并发或把沙箱解耦到纯 CPU 槽/共享 vLLM 服务。'
                       + (f'\npy-spy（CPU 最高的进程）：\n{stack}' if stack else ''))
                if not dry:
                    post(line, txt, dedup=f'cpu-bound:{broot}', cooldown_min=ALERT_COOLDOWN_MIN, kind='job')
                    bound_seen[broot] = round(now)
                out['cpu_bound'].append(broot)
        bl = cuda_ctx_bloat(a, t, now)
        if bl and line:
            bl_root = fam_root(a.get('task'))
            if bl['scope'] == 'job' and bl['procs'] >= CUDA_HOLD_PROCS:
                _note_severe(bl_root, a.get('task'), f'cuda_bloat({bl["procs"]})', line)
            kroot = bl_root if bl['scope'] == 'job' else f'{a.get("slot")}:{bl_root}'
            if now - float(bloat_seen.get(kroot) or 0) >= ALERT_COOLDOWN_MIN * 60:
                who = (f'本作业在卡上拉起 {bl["procs"]} 个 CUDA 进程（单卡作业正常 ≤{bl["limit"]}）'
                       if bl['scope'] == 'job' else
                       f'所在卡 {a.get("slot")} 上本系统 {bl["card_jobs"]} 个作业合计拉起 {bl["procs"]} 个 CUDA 进程（正常 ≤{bl["limit"]}）')
                txt = (f'【CUDA 上下文泄漏】{a.get("task")}（{a.get("slot")}）：{who}。'
                       f'每个多余进程各占 0.5–1 GiB 显存并剧烈竞争 CPU/上下文。'
                       f'常见 bug：DataLoader worker 或子进程触碰 CUDA（在 fork 之前初始化 CUDA，或在 Dataset.__getitem__ 里调 .cuda()）。'
                       f'修法：确保 worker 全程纯 CPU（pin_memory=True、主进程再 .to(device)），且在 fork/创建 DataLoader 前不碰 CUDA。')
                if not dry:
                    post(line, txt, dedup=f'cuda-bloat:{kroot}', cooldown_min=ALERT_COOLDOWN_MIN, kind='job')
                    bloat_seen[kroot] = round(now)
                out['cuda_bloat'].append(bl_root)
        ios = None if a.get('task') in code_fail_tasks else io_stalled_info(a, t, hosts, now)
        if ios and io_progress_recent(a, now):
            continue                          # 日志/进度仍在推进：健康作业，不报 IO 卡死（也不记空转），连续计数随之清零
        # 连续命中计数（按作业，持久化在 io_prev_samples.json）：未命中的作业清零
        _ipk = str(a.get('task'))
        if ios:
            io_cur[_ipk] = int(io_prev.get(_ipk) or 0) + 1
        if ios and io_cur[_ipk] < IO_STALL_CONSECUTIVE:
            continue                          # 首次命中只记样本，下一轮仍命中才告警（非 GPU 空转，不落入 classify）
        if ios:
            iroot = fam_root(a.get('task'))
            out['io_stall'].append(iroot)
            ikey = f'{ios["host"]}:{iroot}'
            if line and now - float(io_seen.get(ikey) or 0) >= ALERT_COOLDOWN_MIN * 60:
                d_desc = (f'进程持续处于内核 D 态 {round(ios["d_state_streak_s"] / 60, 1)} 分钟'
                          + (f'（wchan={ios["wchan"]}）' if ios['wchan'] else '')) if ios['d_state_streak_s'] >= IO_STALL_D_STREAK_S else ''
                nas_desc = (f'宿主机 {ios["host"]} NAS 读盘探活异常（{ios["io_path"] or "NAS"}：{ios["io_mb_s"]} MB/s'
                            f'{("，" + ios["io_err"]) if ios["io_err"] else ""}）') if ios['host_io_stalled'] else ''
                detail = '；'.join(x for x in (d_desc, nas_desc) if x) or '内核 IO 阻塞'
                txt = (f'【IO 卡死】{a.get("task")}（{a.get("slot")}，已跑 {round((now - float(a.get("started_ts") or now)) / 60)} 分钟）：'
                       f'{detail}。这是存储/NAS IO 阻塞导致的 GPU 0%，**未记入代码空转，未给族 {iroot} 加 perf_receipt 门槛，也未暂停排队兄弟**。'
                       f'节点侧已触发 NAS 探活保护（若持续卡死会自动暂停派发并分流到其他正常机器）；已确认最近 10 分钟日志/进度无推进；请先看日志是否仍在走再决定是否迁移，勿直接迁移重跑。')
                if not dry:
                    post(line, txt, dedup=f'io-stall:{ikey}', cooldown_min=ALERT_COOLDOWN_MIN, kind='job')
                    io_seen[ikey] = round(now)
                    _log_op(f'IO 卡死免误判 {iroot}：{a.get("task")} @{a.get("slot")}（{detail}；未记空转）', ws)
            continue
        c = classify(a, t, now, startup_s)
        if not c:
            continue
        root = fam_root(a.get('task'))
        r = a.get('receipt') or {}
        if c == 'good':
            good.setdefault(root, (a.get('task'), r.get('gpu_busy_ratio'), r.get('window_s')))
            continue
        _note_severe(root, a.get('task'), f'idle({float(r.get("gpu_busy_ratio") or 0):.0%})', line)
        e = st.get(root)
        ev = dict(task=a.get('task'), slot=a.get('slot'), gpu_busy=r.get('gpu_busy_ratio'), cores=r.get('cpu_cores_avg'),
                  granted=r.get('cpu_granted'), window_s=r.get('window_s'), ts=round(now))
        if not e:
            e = st[root] = dict(line=t.get('line') or '', card=t.get('card') or '', family=a.get('family') or t.get('family') or '',
                                first_ts=round(now), last_alert_ts=0, evidence=[])
            out['marked'].append(root)
            if not dry:
                _log_op(f'GPU 空转标记 {root}：{ev["task"]} @{ev["slot"]} GPU 忙碌 {ev["gpu_busy"]}、平均 {ev["cores"]} 核/分到 {ev["granted"]}；'
                        f'同族再提交需带改后实测收据（gpu_busy ≥ {CLEAR_BUSY}）', ws)
        e['evidence'] = ([x for x in e.get('evidence', []) if x.get('task') != ev['task']] + [ev])[-5:]
        e['last_seen_ts'] = round(now)
        if now - float(e.get('last_alert_ts') or 0) >= ALERT_COOLDOWN_MIN * 60 and e.get('line'):
            stack = '' if dry else dump(a.get('slot'), a.get('task'))
            txt = (f'【GPU 空转】{ev["task"]}（{ev["slot"]}，已跑 {round((now - float(a.get("started_ts") or now)) / 60)} 分钟）运行回执：'
                   f'GPU 忙碌 {ev["gpu_busy"]:.1%}，平均 {ev["cores"]} 核 / 分到 {ev["granted"]} 核（窗口 {int(ev["window_s"] or 0)} 秒）。'
                   f'已把族根 {root} 记为空转：同族再提交要在作业头带 `# perf_receipt=<改后实测收据>`，收据写 `gpu_busy: ≥{CLEAR_BUSY}`'
                   f'（模板 tools/skills/task-cards/perf-receipt-template.md），否则闸门拒收；同族有作业实测 GPU 忙碌 ≥{CLEAR_BUSY:.0%} 会自动解除。'
                   f'常见原因：单线程读帧/解码/预处理、逐块 numpy 运算（不吃 OMP 线程）、DataLoader num_workers=0、推理请求串行。'
                   + (f'\npy-spy（CPU 最高的进程）：\n{stack}' if stack else '（py-spy 未取到调用栈）'))
            if not dry:
                post(e['line'], txt, dedup=f'gpu-idle:{root}', cooldown_min=ALERT_COOLDOWN_MIN, kind='job')
                e['last_alert_ts'] = round(now)
            out['alerted'].append(root)

    # 2026-11-23：短作业（1–4 分钟即 done）批次低效兜底检测
    for root, info in short_done_idle(atts, tasks, now).items():
        if root in good:
            continue
        out['short_idle'].append(root)
        for row in info['rows']:
            _note_severe(root, row['task'], f'short_idle(avg={info["avg_busy"]:.0%},n={info["n"]})', info['line'])
        e = st.get(root)
        last = info['rows'][-1]
        ev = dict(task=last['task'], slot=last['slot'], gpu_busy=round(info['avg_busy'], 4), cores=last['cores'],
                  granted=last['granted'], window_s=last['window_s'], ts=round(now), batch_n=info['n'])
        if not e:
            e = st[root] = dict(line=info['line'], card=info['card'], family=info['family'],
                                first_ts=round(now), last_alert_ts=0, evidence=[])
            out['marked'].append(root)
            if not dry:
                _log_op(f'GPU 短作业批次空转标记 {root}：近 1h {info["n"]} 个 GPU 作业均忙 {info["avg_busy"]:.1%}（例 {last["task"]}）', ws)
        e['evidence'] = ([x for x in e.get('evidence', []) if x.get('task') != ev['task']] + [ev])[-5:]
        e['last_seen_ts'] = round(now)
        if now - float(e.get('last_alert_ts') or 0) >= ALERT_COOLDOWN_MIN * 60 and e.get('line'):
            names = ', '.join(x['task'] for x in info['rows'][-3:])
            txt = (f'【短作业批次 GPU 空转】族根 {root} 近 1 小时内 {info["n"]} 个已结束 GPU 作业平均忙碌仅 {info["avg_busy"]:.1%}'
                   f'（例：{names}）。单作业跑得短躲过了在跑检查，但整批在低效空跑。'
                   f'已标记该族根；建议把多个小 run 打包进单进程（# packed=8–16）或预加载/共享数据后重提。')
            if not dry:
                post(e['line'], txt, dedup=f'gpu-short-idle:{root}', cooldown_min=ALERT_COOLDOWN_MIN, kind='job')
                e['last_alert_ts'] = round(now)
            out['alerted'].append(root)

    # 2026-11-23：同族 ≥2 个不同任务确认严重低效且队列中仍有 pending 兄弟 → 自动暂停排队兄弟（绝不杀在跑）
    pending_fams = {}
    for tname, t in tasks.items():
        if t.get('state') == 'pending' and float(t.get('gpu_gib') or 0) > 0:
            pending_fams.setdefault(fam_root(tname), set()).add(t.get('family') or tname)
    hf = hold_fn or _hub_family
    for root, sv in severe.items():
        if root in good or len(sv['tasks']) < AUTO_HOLD_MIN_TASKS:
            continue
        fams = sorted(pending_fams.get(root) or ())
        if not fams:
            continue
        rec = auto_holds.setdefault(root, dict(families=[], since=round(now), reasons=[]))
        already = set(rec.get('families') or [])
        newly = [f for f in fams if f not in already]
        if not newly:
            continue
        why_s = ', '.join(sorted(sv['reasons']))
        hreason = f'gpu_idle_guard: {why_s} ({len(sv["tasks"])} tasks in {root})'
        held_ok = []
        for fam in newly:
            ok = True if dry else bool(hf(fam, 'hold', reason=hreason, kind='perf'))
            if ok:
                held_ok.append(fam)
                out['held'].append(fam)
        if held_ok and not dry:
            rec['families'] = sorted(already | set(held_ok))
            rec['reasons'] = sorted(set(rec.get('reasons') or []) | sv['reasons'])
            rec['since'] = round(now)
            _log_op(f'严重低效自动暂停排队兄弟 {root} → family hold {",".join(held_ok)}（{hreason}；在跑作业未中断）', ws)
            if sv['line']:
                post(sv['line'],
                     f'【自动止损·暂停排队】族根 {root} 已有 {len(sv["tasks"])} 个不同 GPU 作业确认严重低效（{why_s}）。'
                     f'已自动暂停同族尚未开跑的排队作业（family hold：{", ".join(held_ok)}，**未杀任何在跑作业**），避免继续吞噬整池 GPU。'
                     f'请修复代码/数据管线后运行 `xpool.py family resume <族名>`，或提交修复后作业实测 GPU 忙碌 ≥{CLEAR_BUSY:.0%} 后将自动解除。',
                     dedup=f'perf-hold:{root}', cooldown_min=ALERT_COOLDOWN_MIN, kind='job')

    for seen in (over_seen, bound_seen, bloat_seen, io_seen):
        for k in [k for k, v in seen.items() if now - float(v) > 7 * 86400]:
            seen.pop(k, None)
    for root, (task, busy, win) in good.items():
        if root in st:
            e = st.pop(root)
            out['cleared'].append(root)
            if not dry:
                _log_op(f'GPU 空转解除 {root}：{task} 实测 GPU 忙碌 {busy:.1%}（窗口 {int(win or 0)} 秒）≥ {CLEAR_BUSY:.0%}；'
                        f'标记于 {time.strftime("%m-%d %H:%M", time.localtime(e.get("first_ts") or now))}', ws)
        if root in auto_holds:
            rec = auto_holds.pop(root)
            for fam in rec.get('families') or []:
                ok = True if dry else bool(hf(fam, 'resume'))
                if ok:
                    out['resumed'].append(fam)
            if not dry:
                _log_op(f'GPU 效率恢复自动解除排队暂停 {root} → family resume {",".join(rec.get("families") or [])}（{task} 忙碌 {busy:.1%}）', ws)
    if not dry:
        save(st, ws)
        _write(over_path, over_seen)
        _write(bound_path, bound_seen)
        _write(bloat_path, bloat_seen)
        _write(io_path, io_seen)
        _write(iop_path, io_cur)
        _write(holds_path, auto_holds)
    return out


def main(argv):
    dry = '--dry-run' in argv
    args = [a for a in argv[1:] if a != '--dry-run']
    cmd = args[0] if args else 'tick'
    if cmd == 'list':
        print(json.dumps(load(), ensure_ascii=False, indent=1))
    elif cmd == 'clear' and len(args) > 1:
        st = load()
        print('cleared' if st.pop(args[1], None) else 'not marked')
        save(st)
        _log_op(f'手动解除 GPU 空转标记 {args[1]}', WS)
    else:
        print(json.dumps(tick(dry=dry), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
