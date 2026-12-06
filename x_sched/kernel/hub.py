#!/usr/bin/env python3
"""xkernel hub：单进程。内存热状态 + SQLite + JSONL 归档；每轮 收心跳 → 快照 → solver.solve → 应用决策 → 推给 agent。
所有写操作只在 hub 线程执行（HTTP 线程把操作排队等结果）；只读接口读最近一次快照副本。用法：python3 hub.py hub.json"""
from __future__ import annotations
import collections, copy, dataclasses, hashlib, hmac, json, math, os, queue, re, statistics, subprocess, sys, threading, time, traceback
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, unquote

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from schema import (GPU_CPU_MIN, Req, SlotV, HostV, TaskV, RunV, Snapshot, Task, Attempt, Slot, Artifact, DB, TERMINAL,
                    header, task_from_header, to_doc)
import runstats
import solver
import policy_limits
from portable import PortableHub     # 11-20 可移植作业：产物登记、回 home、输入解析、解钉迁移、经 hub-host 中转（relay.py）
try:
    from x_sched.gates import halving, goodput as GP, pin_policy as PIN
except ImportError:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'gates'))
    import halving, goodput as GP, pin_policy as PIN

DOOM_AFTER_S = 3600.0     # 11-20 #4：就绪满 60 分钟仍被纯配置原因挡住 → 判失败
DOOM_STATIC = ('pool ', 'missing capability', 'Colab 只接收', 'needed artifact has no replica anywhere')
GPU_OOM_MAX = 2           # 11-20 #3：GPU 显存不足自动加量换卡的最多次数
CO_LOC_OOM_MAX = 3        # Co-location GPU OOM free re-schedule cap (keeps original VRAM quota, avoids congested slot)
FAM_MIN_RUN_S = 600.0     # 未结束/失败尝试的同族样本门槛（10 分钟，避开秒退 0 峰值）
FAM_MIN_DONE_S = 45.0     # 2026-11-23：正常 done 的短评测作业（中位 73s）满 45s 且有有效峰值即入样本库，打通校准与叠放闭环
FAM_RAM_MARGIN = 1.2      # 11-19：同族主机内存估计 = 各作业 PSS 峰值的 P95 × 1.2
FAM_CPU_MARGIN = 1.5      # 2026-11-23：同族 CPU 实测校准余量（P95 × 1.5，下限 GPU_CPU_MIN=4 核，治理 88% 作业 16 核虚报）
QUOTA_COOLDOWN_S = 180.0  # 2026-11-23：gpu-cluster+h200 撞账号额度上限（rc=2）时整组冷却，不再 2s 后轮番撞同组其余卡
CODE_GC_KEEP_S = 3 * 86400.0  # 2026-11-23：~/.xkernel/code 快照 3 天 TTL 清理（绝不删热库中任何任务引用的快照）
STATIC_LOST_PREFIXES = ('lost: code snapshot unsafe path', 'lost: code snapshot sha256 mismatch')
RAM_OVER_X = 1.5          # 11-19：在跑作业主机内存实测（P95）超过声明 1.5 倍 → status/snapshot 标 ram_over
CARD_UTIL_S = 120.0       # 11-19 叠放闸门：卡 util 取近 2 分钟心跳均值（nvidia-smi 瞬时值抖动大）
CPU_LEND_WINDOW_S, CPU_LEND_FRAC, CPU_LEND_RESTORE = 900.0, 0.25, 0.8    # 11-21 GPU 作业用不上的 CPU 借出（cfg cpu_lend 可覆盖/关闭）
SAMPLES_KEEP_S, SAMPLES_FLUSH_S = 14 * 86400.0, 60.0    # 11-19：测量样本（吞吐/同族/卡 util）落 hub.db samples 表，最多每 60 s 写一次，保留 14 天
PIN_UNPIN_S = 1800.0      # 11-19：--machines 钉住、未写 pin_reason、数据标签都已登记的作业，等满 30 分钟自动降为软偏好
from agent import sign
import cluster as _cluster_mod

ALIVE = ('starting', 'running')
POLICY_HOST, POLICY_TWINS = _cluster_mod.policy_host_maps()
MODE_RANK = {'收敛': 0, '正常': 1, '激进': 2}
MODE_TABLE = {
    '收敛': dict(share_util_pct=20.0, gpu_margin_gib=4.0, pack=0.88, stack_heavy=False, stack_probe_s=900.0, tier_over=6.0),
    '正常': dict(share_util_pct=50.0, gpu_margin_gib=2.0, pack=0.92, stack_heavy=True, stack_probe_s=600.0, tier_over=3.0),
    '激进': dict(share_util_pct=75.0, gpu_margin_gib=1.0, pack=0.96, stack_heavy=True, stack_probe_s=180.0, tier_over=1.0),
}
V3_DEAD = ('FAILED', 'CANCELLED', 'SUPERSEDED')

# ------------------------------------------------------------ 11-19 自动 Colab 资格（用户：“有任务在排队，按理应该自动用 colab 算力”）
# 没声明 requires_cap=colab 的作业，满足下列全部条件时 hub 在 build_snapshot 里给它补上 colab 能力（TaskV.requires_cap 加
# colab + colab_auto），求解器就把 Colab（pool:drive）当成可去的池；判定在 hub 预计算，不进求解器热循环。
# 隐私判定是保守白名单：拿不准就不去。工作区红线：Colab 绝不引用 sealed 路径、冻结 test 数据不解包、MIMIC 绝不进 Colab。
COLAB_POOL = 'pool:drive'
COLAB_AUTO = 'colab_auto'                 # TaskV.requires_cap 里的标记：自动资格（不享受 burn 模式的 Colab 优先，只溢出排队）
COLAB_HELPERS = ('tools/scripts/xpool_torch.py', 'tools/scripts/job_progress.py')   # colab.py 自动随包带的公共小工具
RC_STAGE = 76                             # colab.py：上传/准备失败的退出码
RC_ENV = 79                               # 11-20 colab.py：VM 上按 # env=<tag> 建/恢复环境或探针失败（不是作业代码的错，也不是 76）
COLAB_STAGE_MAX = 2                       # 同族连续 2 次准备失败 → 退避停派 Colab（含声明 colab 的作业）并告警
COLAB_BACKOFF_S, COLAB_BACKOFF_MAX = 600.0, 6 * 3600.0   # 11-20 用户“colab 当普通算力池”：rc 76/75 是暂时的 → 指数退避 10 min×2^(n−1)，封顶 6 h，首次成功清零
COLAB_RELAY_POOL = _cluster_mod.colab_relay_pool()
# 11-20 封存/冻结参照输入（含 dataset-a held-out-7 参照）：无论登记成什么，一律不进 Colab/Drive（hub.json colab_deny_inputs 可追加）
COLAB_DENY_INPUTS = _cluster_mod.colab_settings()['deny_inputs']
COLAB_MAX_UPLOAD_MIB = 100.0              # 代码包上限（compute_policy colab.max_upload_mib 覆盖），与 colab.py MAX_UPLOAD_MIB 一致
COLAB_BIG = 16 * 2**20                    # colab.py BIG：≥16 MiB 的文件走 Drive 预热，不进代码包
_CA_VLLM = re.compile(r'vllm', re.I)
_CA_VLLM_INSTALL = re.compile(r'pip3?\s+install[^\n]*vllm', re.I)
_CA_ENV = re.compile(r'^\s*#\s*colab_env=\S+', re.M)
# 全文红线：脚本任何位置出现即不去（no_privacy_rules=True 时仅保留凭据/SSH 私钥安全与 privacy_hard_exclude 永久排除路径）
_CA_RED = re.compile(r'sealed|mimic|physionet|id_ed25519|\.ssh/|credential', re.I)
_CA_CRED_ONLY = re.compile(r'id_ed25519|\.ssh/|\.secrets/|rclone[^/\s]*\.conf|(?:^|[\s"\'/=])\.env(?:\.|$|[\s"\'/])', re.I)
DEFAULT_HARD_EXCLUDE = ()
# 路径/标签红线（按段匹配）：test 集、私有目录、密钥
_CA_SEG = re.compile(r'^(tests?|test[-_.].*|.*[-_]tests?|holdout|held-?out|private|keys?|secrets?|\.env.*|.*token.*)$', re.I)
# 主机绝对路径：Colab VM 上不存在（作业只能用 $XP_WORK / $XP_DATA / 相对路径）
_CA_ABS = re.compile(r'(?<![\w$}.~-])/(data|storage|home|root|mnt|nfs|opt|srv|scratch|Users|media|public|share|workspace)(/|\b)')
_CA_PATH = re.compile(r'[\w.$/{}~-]*/[\w.$/{}~-]*')
# $XP_WORK/<相对路径>：Colab VM 上只有代码快照（# code=）+ 公共小工具 + 作业自己写的 outputs；权重/数据类文件代码快照不带
_CA_WORK = re.compile(r'\$\{?XP_WORK\}?/([\w./-]+)')
_CA_DATA = re.compile(r'\$\{?XP_DATA\}?/([\w.-]+)')
_CA_BLOB = re.compile(r'\.(pt|pth|ckpt|safetensors|bin|npy|npz|h5|parquet|tar|zst|zip|gz|pkl|joblib|onnx)$', re.I)
# Detect scripts directly invoking rclone / Google Drive remotes or configs
_DRIVE_SCRIPT_RE = re.compile(r'\brclone\b|gdrive[-_a-z0-9]*:|--rclone[-_]conf|rclone[^/\s]*\.conf|googleapis\.com/drive', re.I)
# Portable env fallback expressions (${XK_STAGE_...:-/storage/...}) are not hardcoded host paths
_ENV_FALLBACK_RE = re.compile(r'\$\{(?:XK_STAGE_[A-Za-z0-9_]+|XP_STAGE_[A-Za-z0-9_]+|XP_DATA|XP_WORK|XP_PY):-[^}]+\}')


def script_unaliased_abs_paths(script, path_aliases=None):
    """Return unaliased host/shared-FS absolute path prefixes in executable script lines."""
    body = '\n'.join(x for x in (script or '').splitlines() if not x.lstrip().startswith('#'))
    body = _ENV_FALLBACK_RE.sub('$XP_DATA/_env_fallback', body)
    for phys in sorted((path_aliases or {}).keys(), key=len, reverse=True):
        if phys:
            body = re.sub(r'(?<![A-Za-z0-9_.\-/])' + re.escape(phys) + r'(?=$|[\s"\'/,:;)\]}])', '$XP_DATA/_aliased', body)
    seen = []
    for m in _CA_ABS.finditer(body):
        tok = m.group(0)
        if tok not in seen:
            seen.append(tok)
    return seen


def script_needs_drive(script):
    """Return True if executable script lines invoke rclone or Google Drive remotes/configs."""
    body = '\n'.join(x for x in (script or '').splitlines() if not x.lstrip().startswith('#'))
    return bool(_DRIVE_SCRIPT_RE.search(body))


def _ca_bad_path(p):
    return next((seg for seg in str(p).replace('\\', '/').split('/') if seg and _CA_SEG.match(seg)), None)


def colab_static_block(t, no_privacy=False, hard_exclude=()):
    """作业自身（脚本/头/代码）的自动 Colab 资格；'' = 通过，否则返回第一条不满足的原因。结果只依赖作业本身，可按作业缓存。
    no_privacy=True 时取消一般数据/作业隐私红线，但永久保留凭据/SSH 私钥安全与 hard_exclude 硬拦截；
    已由 path_aliases 映射的物理路径不触发绝对路径拦截。"""
    if not no_privacy and t.privacy_tier != 'normal':
        return f'privacy_tier={t.privacy_tier}（只有 normal 自动上 Colab）'
    if t.items:
        return 'TaskArray 暂不上 Colab'
    text = t.script or ''
    m = (_CA_CRED_ONLY if no_privacy else _CA_RED).search(text)
    if m:
        return f'脚本出现红线词 {m.group(0)!r}（{"凭据/SSH 密钥不进 Colab" if no_privacy else "sealed/MIMIC/密钥不进 Colab"}）'
    if hard_exclude:
        tl = text.lower()
        for pat in hard_exclude:
            if pat and pat in tl:
                return f'脚本命中永久排除路径 {pat!r}（严禁上 Colab/Drive）'
    try:
        h = header(text)
    except ValueError as e:
        return f'脚本头解析失败：{e}'
    outs = h.get('outputs') or []       # 11-20：不再强制 # outputs=（没写时 VM 自动收集作业目录里 t0 之后新建/改过的文件）
    for o in outs:
        if o.startswith('/') or '..' in o.split('/') or (not no_privacy and _ca_bad_path(o)):
            return f'outputs 路径不合规：{o}'
    hdr = t.hdr or {}
    code = [c.rstrip('/') for c in (hdr.get('code') or []) if c]
    nf = [n.rstrip('/') for n in (hdr.get('needs_files') or []) if n]
    if not hdr.get('code_sha') or not code:
        return '没有代码快照（提交时 xctl 打的 code_sha）：代码无法随包分发到 Colab'
    for n in nf:
        if n not in COLAB_HELPERS and not any(n == c or n.startswith(c + '/') for c in code):
            return f'needs_files {n} 不在代码快照（# code=）里：Colab 侧拿不到'
    if hard_exclude:
        for p in list(t.artifacts_in) + code + nf + outs:
            pl = str(p or '').lower()
            for pat in hard_exclude:
                if pat and pat in pl:
                    return f'路径/标签 {p} 命中永久排除路径 {pat!r}（严禁上 Colab/Drive）'
    if not no_privacy:
        for p in list(t.artifacts_in) + code + nf + outs:
            bad = _ca_bad_path(p) or (_CA_RED.search(p) and p)
            if bad:
                return f'needs/代码路径 {p} 命中隐私红线（{bad}）'
        for tok in _CA_PATH.findall(text):
            if tok.startswith('#!'):
                continue
            bad = _ca_bad_path(tok)
            if bad:
                return f'脚本路径 {tok} 命中隐私红线段 {bad!r}'
    unaliased_abs = script_unaliased_abs_paths(text, hdr.get('path_aliases'))
    if unaliased_abs:
        return f'脚本引用主机绝对路径 {unaliased_abs[0]}…（Colab VM 上没有；改用 $XP_WORK/$XP_DATA）'
    # 11-20：脚本读的 $XP_WORK 路径（检查点、source/、readout…）不再静态拒绝：colab_auto_check 按 hub-host 副本/可中转判定，
    # colab.py 从 hub-host 的 XP_WORK 随包带上（≥16 MiB 的走 Drive 内容寻址缓存）
    return ''


def colab_work_reads(t):
    """作业读的 $XP_WORK 相对路径（不含自己的产物、根目录参数）：Colab 侧要从 hub-host 随包带上的输入。"""
    import relay as _R
    hdr = t.hdr or {}
    try:
        decl = hdr.get('outputs') if hdr.get('outputs') is not None else (header(t.script or '').get('outputs') or [])
    except ValueError:
        decl = []
    outs = _R.outputs_of(t.script, decl)
    return [r for r in _R.inputs_of(t.script, outs, hdr.get('code') or [])[1] if r not in COLAB_HELPERS]


def colab_denied(rel, extra=()):
    """输入路径是否命中 Colab 红线（隐私段、红线词、封存参照清单）；返回命中的说明或 ''。"""
    rel = str(rel)
    bad = _ca_bad_path(rel) or (_CA_RED.search(rel) and _CA_RED.search(rel).group(0))
    if bad:
        return f'隐私红线（{bad}）'
    for d in tuple(COLAB_DENY_INPUTS) + tuple(extra or ()):
        d = d.strip('/')
        if d and (rel == d or rel.startswith(d + '/') or d.startswith(rel.rstrip('/') + '/')):
            return f'封存/冻结参照 {d}（不进 Colab/Drive）'
    return ''


def script_data_mounts(text):
    """脚本里引用的 $XP_DATA/<目录名>（Colab 上必须都由 needs 标签的 Drive 副本挂出来）。"""
    body = '\n'.join(x for x in (text or '').splitlines() if not x.lstrip().startswith('#'))
    return frozenset(_CA_DATA.findall(body))


_CALIB_TOK = re.compile(r'((?:^|(?<=-))(?:p\d+r\d+|v\d+(?:\.\d+)?|r\d+)(?=-|$))|\d+', re.I)


def calib_key(fam):
    """Coarse calibration family key: normalizes numeric shard indices while preserving version/revision tokens (p3r3, v2, r3) and :packK."""
    base, sep, k = (fam or '').partition(':pack')
    return _CALIB_TOK.sub(lambda m: m.group(1) if m.group(1) else '#', base) + sep + k


def fam_key(t):
    """11-20 打包作业（# packed=K>1）：显存约 K 倍激活，不能借单 run 族的 P95 校准和轻重判定 → 校准/叠放用的族键加 :packK；
    自己的实测样本出来前按申报值记账、按重训练不叠放（solver.heavy：没有样本即重）。作业族熔断、family hold 仍用 t.family。"""
    k = int((t.hdr or {}).get('packed') or 0)
    return f'{t.family}:pack{k}' if k > 1 else t.family


def task_kind(t):
    """11-19 作业类型（# kind=，存 hdr['kind']）；不认识的值或没声明返回 ''（solver 按旧规则）。"""
    k = str((t.hdr or {}).get('kind') or '').strip().lower()
    return k if k in solver.KINDS else ''


def robust_peak(v, margin):
    """同族显存估计：先去掉超过中位数 2.5 倍的离群值（容器机整卡反推会误把别人的显存算进来，如 64.7 GiB）；
    样本 ≥5 取 P90×1.2，否则取剩余最大值×margin。"""
    v = sorted(v)
    med = v[len(v) // 2]
    v = [x for x in v if x <= 2.5 * med] or v
    return v[int(0.9 * (len(v) - 1))] * 1.2 if len(v) >= 5 else v[-1] * margin



SYNC_WAIT_STATES = ('measuring',)   # 11-20 13:5x：只等产物测量登记；回 home 的复制（syncing/sync_failed）不挡下游——输入可从上游所在池直接中转，回 vol 走 0.4 MB/s 链路曾挡住 16 个 GPU 作业、全池空转
SYNC_WAIT_MAX_S = 3600   # 11-20 #1：等待门默认超时 60 分钟（AGENTS.md），超时放行


def sync_gate(parents, now, limit_s=SYNC_WAIT_MAX_S):
    """11-20 07:5x（vision：M7 s2、M11 s1 打分两次报 missing npz）：上游作业 done 只代表跑完，可移植作业的产出还要中转回 line home。
    返回产出仍在回 home 路上（measuring / syncing / sync_failed 重试中）的上游 id；上游结束超过 limit_s 仍没回来就不再挡（防死等，
    hub 日志与面板会显示 sync_failed）。没有 sync 记录、已 synced / home / restricted / too_big 的不挡。"""
    out = []
    for p in parents:
        if p is None:
            continue
        st = ((p.hdr or {}).get('sync') or {}).get('state')
        if st in SYNC_WAIT_STATES and now - (p.finished_ts or now) < limit_s:
            out.append(p.id)
    return out


class Hub(PortableHub):
    def __init__(self, cfg: dict, base: str = '.'):
        self.cfg, self.base = cfg, base
        p = lambda x: os.path.join(base, os.path.expanduser(x))
        self.keys = {k: open(p(v), 'rb').read().strip() for k, v in cfg['keys'].items()}
        self.admins = set(cfg.get('admins', ['admin']))
        self.db = DB(p(cfg.get('db', 'xkernel.db')), p(cfg['archive_dir']) if cfg.get('archive_dir') else None)
        st = self.db.load()
        self.tasks, self.items, self.attempts, self.slots, self.artifacts = st['tasks'], st['items'], st['attempts'], st['slots'], st['artifacts']
        for t in self.tasks.values():                 # 11-19：老作业补上 GPU 作业最少 4 核的记账
            if t.req.vram > 0 and t.req.cpu < GPU_CPU_MIN and t.state not in TERMINAL:
                t.req = dataclasses.replace(t.req, cpu=GPU_CPU_MIN)
                self.db.put_task(t)
        self.replicas = {}
        for r in st['replicas']:
            self.replicas.setdefault(r['artifact'], {})[r['pool']] = r['path']
        pools = {h: [v] if isinstance(v, str) else list(v) for h, v in cfg.get('pools_of_host', {}).items()}
        self.pool_of = {h: v[0] for h, v in pools.items()}            # 本机池（工作区）
        self.pools_of = pools                                          # 本机池 + 共享池（如 gpu-cluster 的 pool:gpu-node-c）
        from schema import norm_pools
        for t in self.tasks.values():                                  # 12-02（SF-1156-b3e1）：重启时自愈历史未带 pool: 前缀的待跑作业
            if t.pools and t.state not in TERMINAL:
                fixed_p = norm_pools(t.pools, self.pool_of)
                if fixed_p and fixed_p != list(t.pools):
                    t.pools = fixed_p
                    self.db.put_task(t)
        self.v3_states, self.v3_polled, self.cool, self.host_missing_files = {}, 0.0, {}, {}
        self.done_host, self.v3_hosts = {}, {}
        for a in sorted(self.attempts.values(), key=lambda a: a.finished_ts or 0):
            if a.state == 'done':
                self.done_host[a.task] = a.host
        self.hosts, self.cmds, self.wake, self.cmd_lock = {}, {}, {}, threading.Lock()
        self._acquire_locks, self._acquire_mu = {}, threading.Lock()   # 2026-11-23：按 quota_group 串行化外部预约/释放，防并发竞态超订
        self._mirror_sem, self._mirror_inflight, self._mirror_lock, self._mirror_runner = threading.Semaphore(2), set(), threading.Lock(), None
        self._colab_expiry_cache = (0.0, None)
        self.tele = {}                     # host -> 最近一次遥测（agent 每 2 s 推）
        self.staging, self.seen, self.log_rows, self.actor = {}, collections.OrderedDict(), [], None
        self.fam = {}                      # (family, tier) -> {'vram':[], 'sm':[], 'ram':[]}
        self.fam_new = {}                  # 11-19：待落库的同族样本 attempt -> (ts, doc)（flush_samples 写 samples 表）
        for a in self.attempts.values():   # 11-19：重启（每次部署）后从热库里近 24 h 结束的尝试重建同族样本，校准不用从零攒
            if a.state not in ALIVE:
                self.fam_add(a, a.finished_ts or 0.0)
        self.calib, self.booked, self.ram_over = {}, {}, {}   # 每轮 build_snapshot 算：task -> 校准后 Req；attempt -> 记账 D；attempt -> 实测/声明
        self.cpu_lend_back = {}            # 11-21：attempt -> 上次恢复时刻（恢复后 cooldown_s 内不再借出，防来回抖动）
        self.cpu_lend = {}                 # 11-21：attempt -> dict(orig, lent, since, avg)（GPU 作业用不上的 CPU 借出，名下不变；见 cpu_lend_adjust）
        # 11-19 family 熔断（vision 请求 3）：1 小时内同族同原因失败 ≥ breaker_n 个 → 整族暂停、不再自动重试；compute_watch 读文件告警卡主
        self.fam_fail = {}                 # (family, reason) -> [ts]
        self.fam_auto = {}                 # family -> [自动解除熔断的时间戳]（防抖）
        self.hold_path = p(cfg.get('family_hold', os.path.join(os.path.dirname(p(cfg.get('db', 'xkernel.db'))), 'family_hold.json')))
        try:
            self.fam_hold = json.load(open(self.hold_path))
        except (OSError, ValueError):
            self.fam_hold = {}
        # 11-19 自动 Colab：自动派去 Colab 后失败过的作业族（family -> {ts, task, attempt, reason}），不再自动派；持久化到 ~/.xkernel
        self.colab_fail_path = p(cfg.get('colab_auto_fail', os.path.join(os.path.dirname(p(cfg.get('db', 'xkernel.db'))), 'colab_auto_fail.json')))
        try:
            with open(self.colab_fail_path) as f:
                self.colab_fail = json.load(f)
        except (OSError, ValueError):
            self.colab_fail = {}
        # 11-20 逐轮淘汰：组状态（保留线、红线封禁）持久化到 ~/.xkernel/halving.json；成员上报与结论在作业 hdr
        self.hv_path = p(cfg.get('halving_state', os.path.join(os.path.dirname(p(cfg.get('db', 'xkernel.db'))), 'halving.json')))
        try:
            with open(self.hv_path) as f:
                self.hv = halving.Engine(json.load(f))
        except (OSError, ValueError):
            self.hv = halving.Engine()
        self.hv_ts = 0.0
        self.colab_auto, self.colab_why, self._colab_static, self._colab_pkg = frozenset(), {}, {}, {}   # 本轮有自动资格的作业；task -> 原因（'' = 有资格）；静态判定缓存
        self.rate_obs = {}                # attempt -> (family, tier, 同卡同族数 n, 速率/s, ts)：吞吐实测（11-18）
        self.n1_path = p(cfg.get('n1_ref', os.path.join(os.path.dirname(p(cfg.get('db', 'xkernel.db'))), 'n1_ref.json')))
        try:                              # 11-20：各族 n=1 速率参照 {"族|卡型": [速率, ts]}，近 7 天，跨重启保留
            with open(self.n1_path) as f:
                self.n1 = json.load(f)
        except (OSError, ValueError):
            self.n1 = {}
        self.gp, self.gp_ts, self.n1_saved = {}, 0.0, 0.0     # 每 60 s 重算一次：{ref, best, waste, live}
        self.card_util = {}               # slot -> [(ts, util 0..1)]：心跳里的卡 util，叠放闸门“卡还有余量”用（11-19）
        self.samples_ts, self.samples_pruned = time.time(), 0.0     # 启动后第一次落库就剪一次 14 天前的
        self.load_samples(time.time())    # 11-19：重启后接上吞吐 k→k+1 样本、同族 vram/sm/ram（含 :packK）、卡 util
        self.q, self.dirty, self.seq = queue.Queue(), True, int(time.time() * 1000)
        self.portable_init(p)
        self.policy_path = p(cfg['policy_path']) if cfg.get('policy_path') else None
        self.policy = json.load(open(self.policy_path)) if self.policy_path and os.path.exists(self.policy_path) else {}
        agent_path = p(cfg.get('agent_path', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'agent.py')))
        self.agent_code = open(agent_path, 'rb').read()
        self.agent_sha = hashlib.sha256(self.agent_code).hexdigest()
        self.view, self.snap, self.last_round, self.last_archive, self.revived = {'ts': 0}, None, 0.0, time.time(), {}
        for v in cfg.get('virtual_slots', []):
            sid = f"{v['host']}/{v['index']}"
            if sid not in self.slots:
                self.slots[sid] = Slot(sid, v['host'], str(v['index']), v.get('tier', ''), float(v.get('vram_gib', 0)), v.get('pool', 'pool:drive'),
                                       'acquirable', float(v.get('acquire_cost', 0)), float(v.get('boot_s', 0)), v.get('quota_group', ''),
                                       float(v.get('release_idle_s', 60)), None, True)
        if cfg.get('import_machines'):
            self.import_machines(p(cfg['import_machines']))

    # ------------------------------------------------------------ 线程模型
    def call(self, fn, *args):
        box, ev = {}, threading.Event()
        self.q.put((fn, args, box, ev))
        ev.wait()
        if 'err' in box:
            raise box['err']
        return box['ok']

    def loop(self):
        while True:
            try:
                ops = [self.q.get(timeout=max(0.05, self.cfg.get('round_s', 2.0) - (time.time() - self.last_round)))]
            except queue.Empty:
                ops = []
            while True:
                try:
                    ops.append(self.q.get_nowait())
                except queue.Empty:
                    break
            for fn, args, box, ev in ops:
                try:
                    box['ok'] = fn(*args)
                except Exception as e:  # noqa: BLE001 — 把异常交还给请求线程
                    box['err'] = e
                    traceback.print_exc()
                ev.set()
            now = time.time()
            if self.dirty or now - self.last_round >= self.cfg.get('round_s', 2.0):
                try:
                    self.round(now)
                except Exception:
                    traceback.print_exc()
            if self.log_rows:
                self.db.append_jsonl(self.log_rows, now, 'events')
                self.log_rows = []
            if now - getattr(self, 'last_doom', 0) > 120:
                self.last_doom = now
                try:
                    self.doom_tick(now)          # 11-20 #4：配置缺失、注定跑不了的就绪作业直接判失败
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
            try:
                self.flush_samples(now)          # 11-19：测量样本有界落库（≤每 60 s）
            except Exception:  # noqa: BLE001 — 样本落库失败不能拖垮调度
                traceback.print_exc()
            self.db.commit()
            if now - self.last_archive > 3600:
                self.last_archive = now
                for tid in self.db.archive(now, self.cfg.get('archive_after_s', 86400)):
                    self.tasks.pop(tid, None); self.items.pop(tid, None)
                    for aid in [a for a, x in self.attempts.items() if x.task == tid]:
                        del self.attempts[aid]
                try:
                    self.gc_code_snapshots(now)
                except Exception:  # noqa: BLE001 — 快照 GC 失败不影响主循环
                    traceback.print_exc()
            self.revive(now)
            if self.cfg.get('v3_db') and now - self.v3_polled >= self.cfg.get('v3_poll_s', 30):
                self.v3_polled = now
                self.poll_v3()

    def log(self, ev, **kw):
        row = dict(ts=round(time.time(), 3), event=ev, **kw)
        if self.actor:
            row.setdefault('by', self.actor)
        self.log_rows.append(row)
        if ev in ('HOST_OOM_PREVENTED', 'rejected', 'lost'):
            print(json.dumps(row, ensure_ascii=False), flush=True)

    def as_actor(self, actor, op, fn):
        """写操作记在签名身份（如 admin）名下，并保留请求自报的 actor（v3 --why / XP_ACTOR），便于追溯是哪条线。"""
        self.actor = actor
        try:
            self.log('request', op=op)
            return fn()
        finally:
            self.actor = None

    # ------------------------------------------------------------ 认证
    def auth(self, method, path, body, headers):
        who, ts, sig = headers.get('X-XK-Id', ''), headers.get('X-XK-Ts', ''), headers.get('X-XK-Sig', '')
        key = self.keys.get(who)
        try:
            fresh = abs(time.time() - float(ts)) <= self.cfg.get('max_skew_s', 300)
        except ValueError:
            fresh = False
        if not key or not fresh or not hmac.compare_digest(sign(key, method, path, body, ts), sig):
            return None
        return who

    # ------------------------------------------------------------ 命令通道
    def push(self, host, cmd):
        self.seq += 1
        cmd['id'] = self.seq
        with self.cmd_lock:
            self.cmds.setdefault(host, []).append(cmd)
        self.wake.setdefault(host, threading.Event()).set()

    def pending_cmds(self, host):
        with self.cmd_lock:
            return list(self.cmds.get(host, []))

    # ------------------------------------------------------------ 导入与提交
    def import_machines(self, path):
        """v3 xpool_machines.json 的 data 标签 → Artifact + 副本（同池机器共享）。文件变了就重建（各线自助登记即时生效）。"""
        for label, pool in getattr(self, 'mreps', set()):
            (self.replicas.get(label) or {}).pop(pool, None)
        self.mreps = set()
        for host, m in json.load(open(path)).get('machines', {}).items():
            pool = (self.pools_of.get(host) or [None])[-1]      # 数据标签落在该主机的数据池（有共享池时是共享池）
            for label in m.get('data', []) if pool else []:
                self.artifacts.setdefault(label, Artifact(label, kind='dataset'))
                if pool not in self.replicas.setdefault(label, {}):
                    self.replicas[label][pool] = '$XP_DATA/' + label
                    self.mreps.add((label, pool))
        self._machines_m = os.stat(path).st_mtime_ns

    def machines_refresh(self):
        path = self.cfg.get('import_machines')
        try:
            if path and os.stat(os.path.expanduser(path)).st_mtime_ns != getattr(self, '_machines_m', None):
                self.import_machines(os.path.expanduser(path))
                self.log('machines_reloaded', labels=len({l for l, _ in self.mreps}))
        except (OSError, ValueError) as e:
            self.log('machines_reload_failed', error=repr(e)[:200])

    def slot_caps(self):
        caps = {}
        for s in self.slots.values():
            if s.index is not None:
                caps[s.pool] = max(caps.get(s.pool, 0.0), s.vram)
        return caps

    def op_submit(self, specs, now):
        """specs: [{name, script, header:{覆盖脚本头的字段}}]；返回 {accepted, rejected{name: [原因]}}。"""
        batch, rejected = [], {}
        for sp in specs:
            name = sp['name']
            if not re.fullmatch(r'[\w.@+-]{1,160}', name or ''):
                rejected[name] = [f'bad task name {name!r}']
                continue
            raw = sp['script'].encode('utf-8', 'surrogateescape') if isinstance(sp.get('script'), str) else b''
            try:
                h = header(sp.get('script') or '')
                h.update({k: v for k, v in (sp.get('header') or {}).items() if v is not None})
                for k in ('kind', 'perf_receipt'):             # 11-19：xctl 放在 spec 顶层的作业类型 / 性能收据也收进作业头
                    if sp.get(k) and not h.get(k):
                        h[k] = str(sp[k]).strip()
                t = task_from_header(name, sp.get('script') or '', h, now, self.pool_of)
                t.hdr['_measured_vram'] = True
                expected = str(h.get('expect_files', 0))
                if not re.fullmatch(r'[0-9]+', expected):
                    raise ValueError('expect_files must be a nonnegative integer')
                t.hdr['expect_files'] = int(expected)
                if h.get('outputs') and h['outputs'] != ['none'] and not h.get('outputs_verify_exempt'):
                    if self.relay.enabled:
                        t.hdr['_verify_outputs'] = True
                    else:
                        self.log('output_verification_unavailable', task=name, action='configure a reachable relay pool')
                elif int(expected) and not h.get('outputs_verify_exempt'):
                    raise ValueError('expect_files requires # outputs=...')
            except (ValueError, TypeError) as e:
                rejected[name] = [str(e)]
                continue
            self._inject_default_env(t, h)
            self._auto_path_needs(t, h)
            has_static_pools = bool(self.cfg.get('pools_of_host') or self.cfg.get('pools'))
            if has_static_pools and t.pools:
                known_p = self.known_pools()
                bad_p = [p for p in t.pools if p not in known_p]
                if bad_p:
                    import difflib
                    hints = []
                    for bp in bad_p:
                        cl = difflib.get_close_matches(bp, sorted(known_p), n=1, cutoff=0.5)
                        if cl:
                            hints.append(f'{bp} -> 是否想写 {cl[0]}？')
                    hint_s = f'（{"; ".join(hints)}）' if hints else ''
                    why_p = [f'UNKNOWN_POOL: 未知池 {bad_p}{hint_s}；已知池：{sorted(known_p)}']
                    rejected[name] = why_p
                    self.log('rejected', task=name, why=why_p)
                    continue
            bad = self.pin_gate(t, h)
            if bad:
                rejected[name] = bad
                self.log('rejected', task=name, why=bad)
                continue
            self.soften_pin(t, h, batch, now)
            old = self.tasks.get(name)
            if old and old.state not in TERMINAL:
                rejected[name] = [f'task {name} already exists in state {old.state}']
                continue
            hv_bad = self.hv.admit(t, list(self.tasks.values()) + [x for x, _ in batch])
            if hv_bad:
                rejected[name] = hv_bad
                continue
            batch.append((t, raw))
        tasks = [t for t, _ in batch]
        caps = self.slot_caps()
        for t, raw in batch:
            why = solver.admit(t, known_tasks=self.tasks, batch=tasks, slot_caps=caps, artifacts=self.artifacts,
                               script_bytes=raw, no_privacy_rules=(self.no_privacy_rules() and not self.is_hard_excluded_task(t)))
            if why:
                rejected[t.id] = why
                self.log('rejected', task=t.id, why=why)
        ok = [t for t in tasks if t.id not in rejected]
        warnings = {}
        ok_by_id = {t.id: t for t in ok}
        for t in ok:
            self.tasks[t.id] = t
            self.db.put_task(t)
            if t.items:
                self.items[t.id] = [dict(state='todo', worker=None, tries=0, rc=None) for _ in range(t.items)]
                self.db.put_items(t.id, self.items[t.id])
            self.log('submit', task=t.id, line=t.line, items=t.items)
            tw = []
            ps_info = (t.hdr or {}).get('pin_softened')
            if ps_info:
                tw.append(
                    f"PIN_SOFTENED: 硬钉 pools={ps_info.get('orig')} 已自动降为软偏好 prefer"
                    f"（原因：{ps_info.get('why')}），作业可能跨池派发；若确需硬钉请改用受保护枚举"
                )
            sc = t.script or ''
            aliased_aids = set((t.hdr or {}).get('path_aliases', {}).values())
            unaliased_needs = [a for a in t.artifacts_in if a not in aliased_aids and not a.startswith(('env:', 'code:', 'work:', 'work-static:'))]
            if (unaliased_needs
                    and not re.search(r'\b(?:XK_STAGE_[A-Za-z0-9_]*|XK_STAGE_PATHS|XP_DATA)\b', sc)
                    and (not re.search(r'\.py\b', sc) or re.search(r'(/storage/|/data/|/mnt/)', sc))):
                tw.append(
                    f"LINT_NEEDS_STAGE_ENV: declared # needs={','.join(unaliased_needs)} without referencing XK_STAGE_<ID>/XK_STAGE_PATHS/XP_DATA"
                )
            if t.after and not t.artifacts_in and t.pools is None and not (hasattr(self, 'portable_on') and self.portable_on(t)):
                for pid in t.after:
                    par = ok_by_id.get(pid) or self.tasks.get(pid)
                    if par is None or self.is_pure_gate_after(t, [par]):
                        continue
                    p_outs = (par.hdr or {}).get('outputs') or ()
                    if p_outs and par.pools:
                        tw.append(
                            f"LINT_AFTER_POOL_OR_NEEDS: upstream {pid} pinned to {sorted(par.pools)} with outputs={list(p_outs)[:2]} "
                            f"while downstream has no # needs= / pools / portable"
                        )
                        break
            outs_decl = (t.hdr or {}).get('outputs') or ()
            if outs_decl:
                base_id = re.sub(r'-r\d+$', '', t.id)
                uses_xp_job = bool(re.search(r'\$\{?XP_JOB\}?(?![A-Za-z0-9_])', sc))
                uses_xp_base = bool(re.search(r'\$\{?XP_JOB_BASE\}?(?![A-Za-z0-9_])', sc))
                if base_id != t.id:
                    stale_refs = [p for p in outs_decl if base_id in p and t.id not in p]
                    if stale_refs and uses_xp_job and not uses_xp_base:
                        tw.append(
                            f"LINT_OUTPUTS_JOB_MISMATCH: resubmitted task {t.id} uses $XP_JOB while # outputs={stale_refs[:2]} still points to {base_id} "
                            f"(update # outputs= to {t.id} or use $XP_JOB_BASE)"
                        )
                m_sh = re.match(r'^(.+)-(s|fold|seed)(\d+)$', base_id)
                if m_sh:
                    pfx, tag, idx = m_sh.group(1), m_sh.group(2), m_sh.group(3)
                    sib_pat = re.compile(re.escape(pfx) + r'-' + tag + r'(\d+)(?![0-9])')
                    bad_sib = [p for p in outs_decl if base_id not in p and any(m.group(1) != idx for m in sib_pat.finditer(p))]
                    if bad_sib:
                        tw.append(
                            f"LINT_OUTPUTS_JOB_MISMATCH: task {t.id} # outputs={bad_sib[:2]} references a different shard id"
                        )
            if tw:
                warnings[t.id] = ' | '.join(tw)
        self.dirty = True
        res = dict(accepted=[t.id for t in ok], rejected=rejected)
        if warnings:
            res['warnings'] = warnings
        return res

    def pin_gate(self, t, h):
        """11-20 钉子准入：硬钉（显式 pools= / pin=hard / machines= 带理由）要 pin_reason 枚举；data_local_only 退役拒收；
        huge_data 只在 needs 标签合计 ≥300 GB 时成立。不带理由的 machines= 照旧（30 分钟后自动降为软偏好）。"""
        reason = str(h.get('pin_reason') or '').strip()
        pinned = t.pools is not None or t.exclusive
        if not (pinned or reason):
            return []
        hard = t.pools is not None and (bool(h.get('pools')) or str(h.get('pin') or '').lower() in ('hard', 'compliance') or bool(reason))
        lb = sum(self.artifacts[x].bytes for x in t.artifacts_in if x in self.artifacts) if 'huge_data' in reason else None
        bad = PIN.admit(reason, hard=hard, label_bytes=lb)
        return bad if pinned else [b for b in bad if b.startswith('PIN_REASON_RETIRED')]

    def no_privacy_rules(self):
        """When True, disable general job/data privacy gates so datasets and jobs may run on any reachable machine,
        while still honoring immutable privacy_hard_exclude patterns and credential/SSH-key safety."""
        return bool(
            self.cfg.get('no_privacy_rules')
            or (self.policy or {}).get('no_privacy_rules')
            or (((self.policy or {}).get('colab') or {}).get('no_privacy_rules'))
        )

    def privacy_hard_exclude(self):
        pats = []
        for src in (
            DEFAULT_HARD_EXCLUDE,
            self.cfg.get('privacy_hard_exclude') or (),
            (self.policy or {}).get('privacy_hard_exclude') or (),
        ):
            for x in src:
                s = str(x or '').strip().lower()
                if s and s not in pats:
                    pats.append(s)
        return tuple(pats)

    def is_hard_excluded_text(self, text):
        tl = str(text or '').lower()
        return bool(tl) and any(pat in tl for pat in self.privacy_hard_exclude())

    def is_hard_excluded_artifact(self, aid, art=None, paths=()):
        if self.is_hard_excluded_text(aid):
            return True
        for p in (self.replicas.get(aid) or {}).values():
            if self.is_hard_excluded_text(p):
                return True
        for p in paths or ():
            if self.is_hard_excluded_text(p):
                return True
        if art is not None:
            for r in (art.rels or ()):
                if self.is_hard_excluded_text(r):
                    return True
        return False

    def is_hard_excluded_task(self, t):
        if self.is_hard_excluded_text(t.script):
            return True
        for x in (t.artifacts_in or ()):
            if self.is_hard_excluded_artifact(x, self.artifacts.get(x)):
                return True
        hdr = t.hdr or {}
        for k in ('code', 'needs_files', 'outputs'):
            for v in (hdr.get(k) or ()):
                if self.is_hard_excluded_text(v):
                    return True
        return False

    def colab_expiry_plan(self, now=None):
        """Compute FIFO expiry-driven urgency and weight: every tranche must be exhausted `lead_days` (default 10d) before expiry."""
        tnow = time.time() if now is None else float(now)
        cp = (self.policy or {}).get('colab') or {}
        lead = max(0.0, float(cp.get('exhaust_lead_days', self.cfg.get('colab_exhaust_lead_days', 10.0))))
        cap = max(0.1, float(cp.get('max_cu_h', self.cfg.get('colab_max_cu_h', 10.61))))
        tranches = cp.get('tranches')
        if tranches is None:
            cached_ts, cached_plan = getattr(self, '_colab_expiry_cache', (0.0, None))
            if cached_plan is not None and abs(tnow - cached_ts) < 30.0:
                return cached_plan
            tpath = self.cfg.get('colab_tranches_path') or cp.get('tranches_file')
            if not tpath and self.cfg.get('policy_path'):
                pp = os.path.expanduser(str(self.cfg['policy_path']))
                tpath = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(pp))), '_dashboard', 'colab-tranches.json')
            if tpath:
                try:
                    with open(os.path.expanduser(str(tpath))) as f:
                        tranches = (json.load(f) or {}).get('tranches') or []
                except (OSError, ValueError):
                    tranches = []
            else:
                tranches = []
        from datetime import datetime, timezone, timedelta
        active = []
        for b in tranches or ():
            try:
                rem = float(b.get('remaining_cu') or 0.0)
                exp_s = str(b.get('expires_at') or '')
                if rem <= 1e-6 or not exp_s:
                    continue
                dt = datetime.fromisoformat(exp_s.replace('Z', '+00:00'))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone(timedelta(hours=8)))
                active.append((dt.timestamp(), rem, b))
            except (ValueError, TypeError):
                continue
        active.sort(key=lambda x: x[0])
        if not active:
            plan = dict(lead_days=lead, max_cu_h=cap, total_remaining_cu=0.0, required_cu_h=0.0,
                        pressure=0.0, urgency=0.0, score_mult=1.0, burn=False, open_a100=False,
                        ignore_cu_floor=False, nearest_tranche=None, nearest_deadline=None, days_to_deadline=None)
        else:
            cum_cu, max_req, min_days, nearest_id, nearest_dl = 0.0, 0.0, None, None, None
            for exp_ts, rem, b in active:
                cum_cu += rem
                dl_ts = exp_ts - lead * 86400.0
                days_dl = (dl_ts - tnow) / 86400.0
                req_h = cum_cu / max((dl_ts - tnow) / 3600.0, 1.0)
                if req_h > max_req:
                    max_req = req_h
                if min_days is None or days_dl < min_days:
                    min_days = days_dl
                    nearest_id = b.get('id')
                    nearest_dl = datetime.fromtimestamp(dl_ts, timezone(timedelta(hours=8))).date().isoformat()
            pressure = max_req / cap
            if min_days <= 0.0:
                tf = 1.0
            elif min_days <= 7.0:
                tf = 0.70 + 0.30 * (1.0 - min_days / 7.0)
            elif min_days <= 30.0:
                tf = 0.25 + 0.45 * (1.0 - (min_days - 7.0) / 23.0)
            else:
                tf = max(0.05, 0.25 * (30.0 / min_days))
            urg = round(max(min(pressure, 2.0), tf), 4)
            if urg >= 0.85:
                mult = 0.005
            elif urg >= 0.35:
                mult = round(min(0.20, 0.05 / urg), 4)
            elif urg >= 0.12:
                mult = round(max(0.25, 1.0 - 2.0 * urg), 4)
            else:
                mult = 1.0
            plan = dict(lead_days=lead, max_cu_h=cap, total_remaining_cu=round(cum_cu, 4),
                        required_cu_h=round(max_req, 3), pressure=round(pressure, 4), urgency=urg,
                        score_mult=mult, burn=(urg >= 0.35), open_a100=((urg >= 0.50) or (max_req > 3.88)),
                        ignore_cu_floor=((min_days <= 14.0) or (pressure >= 0.35)),
                        nearest_tranche=nearest_id, nearest_deadline=nearest_dl,
                        days_to_deadline=round(min_days, 2))
        if cp.get('tranches') is None:
            self._colab_expiry_cache = (tnow, plan)
        return plan

    def _inject_default_env(self, t, h):
        """Auto-inject per-line locked environment (line_default_env) for GPU tasks without explicit # env=."""
        dmap = self.cfg.get('line_default_env') or {}
        if not dmap or (t.hdr or {}).get('kind') == 'cpu' or (t.req.vram <= 0 and not t.exclusive):
            return
        if h.get('env') or str(h.get('no_default_env') or '').lower() in ('1', 'true', 'yes') or re.search(r'(?m)^#\s*no_default_env\s*=\s*(1|true|yes)\b', t.script or '', re.I):
            return
        if any(str(a).startswith('env:') for a in (t.artifacts_in or ())):
            return
        if re.search(r'/bin/python[0-9.]*(?![A-Za-z0-9_.\-])|\b(conda|mamba|micromamba)\s+(activate|run)\b|(^|[\s;&|])(source|\.)\s+\S*/bin/activate\b',
                     t.script or '', re.M):
            return
        tag = str(dmap.get(t.line) or '').strip()
        if not tag:
            return
        reps = self.env_reps(tag) if hasattr(self, 'env_reps') else (self.replicas.get('env:' + tag) or self.replicas.get(tag) or {})
        if not reps:
            return
        t.hdr['env'] = tag
        t.hdr['env_auto'] = tag
        self.log('ENV_AUTO_INJECTED', task=t.id, line=t.line, env=tag)

    def _auto_path_needs(self, t, h):
        """Scan script for registered dataset/weight physical paths, auto-add # needs=<id> and record path_aliases."""
        apn = self.cfg.get('auto_path_needs')
        if isinstance(apn, dict) and not apn.get('enabled', True):
            return
        if str(h.get('no_auto_needs') or '').lower() in ('1', 'true', 'yes') or re.search(r'(?m)^#\s*no_auto_needs\s*=\s*(1|true|yes)\b', t.script or '', re.I):
            return
        sc = t.script or ''
        if not sc or '/' not in sc:
            return
        no_priv = self.no_privacy_rules()
        blocked_subs = () if no_priv else (tuple(str(x).lower() for x in ((apn or {}).get('blocked_substrings') or ()) if x) if isinstance(apn, dict) else ())
        cands = []
        for aid, rmap in self.replicas.items():
            if not aid or aid.startswith(('work:', 'work-static:', 'work-partial:', 'code:', 'env:', 'gitbundle-')):
                continue
            art = self.artifacts.get(aid)
            if self.is_hard_excluded_artifact(aid, art):
                continue
            if not no_priv and art and art.privacy_tier == 'restricted' and art.whitelist and len(art.whitelist) <= 1:
                continue
            if blocked_subs and any(b in aid.lower() for b in blocked_subs):
                continue
            for pl, pth in (rmap or {}).items():
                if pl == COLAB_POOL or not pth:
                    continue
                p_clean = str(pth).rstrip('/')
                if len(p_clean) < 12 or not p_clean.startswith('/') or any(ch.isspace() for ch in p_clean):
                    continue
                if self.is_hard_excluded_text(p_clean):
                    continue
                if blocked_subs and any(b in p_clean.lower() for b in blocked_subs):
                    continue
                cands.append((len(p_clean), p_clean, aid))
        if not cands:
            return
        cands.sort(key=lambda x: (-x[0], x[1]))
        matched_paths, aliases = [], dict((t.hdr or {}).get('path_aliases') or {})
        auto_added = []
        for _, p_clean, aid in cands:
            if p_clean not in sc or any(p_clean in mp for mp in matched_paths):
                continue
            if not re.search(r'(?<![A-Za-z0-9_.\-/])' + re.escape(p_clean) + r'(?=$|[\s"\'/,:;)\]}])', sc):
                continue
            matched_paths.append(p_clean)
            aliases[p_clean] = aid
            if aid not in t.artifacts_in:
                t.artifacts_in = list(t.artifacts_in) + [aid]
                auto_added.append(aid)
        if aliases:
            t.hdr['path_aliases'] = aliases
        if auto_added:
            t.hdr['auto_needs'] = auto_added
            self.log('AUTO_PATH_NEEDS', task=t.id, added=auto_added, aliases=len(aliases))

    def _maybe_auto_drive_mirror(self, a, pool, path):
        """Event-driven async mirror of newly registered normal artifacts to pool:drive (restricted artifacts never auto-uploaded)."""
        adm = self.cfg.get('auto_drive_mirror') or {}
        if not adm.get('enabled') or not pool or pool == COLAB_POOL:
            return
        aid = a.id
        if aid.startswith(('work:', 'work-static:', 'work-partial:', 'code:', 'env:', 'gitbundle-')):
            return
        if COLAB_POOL in (self.replicas.get(aid) or {}):
            return
        if self.is_hard_excluded_artifact(aid, a, paths=(path,)):
            return
        no_priv = self.no_privacy_rules()
        if not no_priv and a.privacy_tier != 'normal':
            return
        blocked_subs = () if no_priv else tuple(str(x).lower() for x in (adm.get('blocked_substrings') or ()) if x)
        if blocked_subs and (any(b in aid.lower() for b in blocked_subs) or any(b in str(path or '').lower() for b in blocked_subs)):
            return
        with self._mirror_lock:
            if aid in self._mirror_inflight:
                return
            self._mirror_inflight.add(aid)
        self.log('AUTO_DRIVE_MIRROR_QUEUED', artifact=aid, src_pool=pool)

        def _worker():
            try:
                with self._mirror_sem:
                    if self._mirror_runner is not None:
                        ok, detail = self._mirror_runner(aid, pool, path)
                    else:
                        script = os.path.expanduser(adm.get('script') or '')
                        if not script:
                            ok, detail = False, 'auto_drive_mirror.script not configured'
                        else:
                            dbp = os.path.expanduser(self.cfg.get('db', '~/.xkernel/hub.db'))
                            cmd_m = [sys.executable, script, 'mirror', '--db', dbp, '--only', aid]
                            if no_priv:
                                cmd_m.append('--no-privacy-rules')
                            r = subprocess.run(cmd_m, capture_output=True, text=True, timeout=int(adm.get('timeout_s', 7200)))
                            ok = (r.returncode == 0)
                            detail = (r.stdout or r.stderr)[-240:]
                    self.log('AUTO_DRIVE_MIRROR_DONE' if ok else 'AUTO_DRIVE_MIRROR_ERR',
                             artifact=aid, src_pool=pool, detail=str(detail)[:240])
            except Exception as e:  # noqa: BLE001
                self.log('AUTO_DRIVE_MIRROR_ERR', artifact=aid, src_pool=pool, detail=repr(e)[:240])
            finally:
                with self._mirror_lock:
                    self._mirror_inflight.discard(aid)

        threading.Thread(target=_worker, name=f'mirror-{aid[:24]}', daemon=True).start()

    def soften_pin(self, t, h, batch, now):
        """2026-11-23 智能解钉（cfg.pin_soften.enabled=true 生效）：堵住 debug_single_host / 低显存 vram_physical_min /
        hw_timing_fairness / eval_holdout（私有全池可跑、严禁公网 Colab）把大批作业锁死单机、他机空卡的漏洞。绝不软化 sealed_data /
        checkpoint_resume / vllm_whole_card / huge_data / 非 normal 隐私分级 / exclusive_gpu。"""
        ps = self.cfg.get('pin_soften') or {}
        no_priv = self.no_privacy_rules() and not self.is_hard_excluded_task(t)
        if not ps.get('enabled') or t.pools is None or t.exclusive or (not no_priv and t.privacy_tier != 'normal'):
            return
        reason = str(h.get('pin_reason') or '').strip()
        toks = set(PIN.parse(reason))
        hard_keep = {'shared_fs_pool', 'checkpoint_resume', 'vllm_whole_card', 'huge_data'} if no_priv else {'shared_fs_pool', 'sealed_data', 'checkpoint_resume', 'vllm_whole_card', 'huge_data'}
        if not toks or (toks & hard_keep) or (t.hdr or {}).get('target_hosts'):
            return
        # Never soften pool pins when executable script lines hardcode unaliased shared-FS/host paths
        unaliased_abs = script_unaliased_abs_paths(t.script, (t.hdr or {}).get('path_aliases'))
        if unaliased_abs:
            t.hdr['pin_kept_why'] = f'脚本包含未映射的主机/共享盘绝对路径 {unaliased_abs[0]}…（保留硬钉，不软化到池外或 Colab）'
            return
        if any(x not in self.artifacts or not self.replicas.get(x) for x in t.artifacts_in):
            return
        if not self.relay.enabled and hasattr(self, 'unbundled_needs_files'):
            unb = self.unbundled_needs_files(t)
            if unb and any(f'work-static:{t.line}:{r}' not in self.replicas and not self.producer_of(t, r) for r in unb):
                return
        soften_why = None
        mark_private_only = False
        if no_priv and (toks & {'sealed_data', 'eval_holdout'}):
            soften_why = 'no_privacy_rules -> all reachable pools (incl. Colab) + soft prefer'
            t.privacy_tier = 'normal'
        elif 'eval_holdout' in toks:
            soften_why = 'eval_holdout -> all private non-Colab pools (privacy_tier=restricted) + soft prefer'
            mark_private_only = True
        elif 'debug_single_host' in toks:
            max_est = float(ps.get('debug_max_est_s', 3600.0))
            max_24h = int(ps.get('debug_max_24h', 2))
            if t.est_s > max_est:
                soften_why = f'debug_single_host est_s={int(t.est_s)}>{int(max_est)}'
            else:
                fk = fam_key(t)
                used = 0
                for x in list(self.tasks.values()) + [bx for bx, _ in batch]:
                    if x.id == t.id or x.pools is None or (now - x.submit_ts) >= 86400 or (x.hdr or {}).get('pin_softened'):
                        continue
                    if fam_key(x) == fk and 'debug_single_host' in PIN.parse(str((x.hdr or {}).get('pin_reason') or '')):
                        used += 1
                if used >= max_24h:
                    soften_why = f'debug_single_host 24h quota ({used}/{max_24h} for {fk})'
        elif 'vram_physical_min' in toks:
            vmin = float(ps.get('vram_min_gib', 22.0))
            if t.req.vram <= vmin:
                soften_why = f'vram_physical_min gpu_gib={t.req.vram:g}<={vmin:g} fits standard 24G+ cards'
        elif 'hw_timing_fairness' in toks and ps.get('hw_fairness_group', True):
            if not t.fairness_group:
                t.fairness_group = t.family or fam_key(t) or t.id
            soften_why = f'hw_timing_fairness -> fairness_group={t.fairness_group} + soft prefer'
        if not soften_why:
            return
        orig = sorted(t.pools)
        t.prefer = sorted(set(t.prefer or []) | set(orig))
        t.pools = None
        if mark_private_only:
            t.privacy_tier = 'restricted'
        t.hdr['pin_softened'] = dict(orig=orig, tokens=sorted(toks), why=soften_why,
                                     fairness_group=t.fairness_group or None)
        self.log('PIN_SOFTENED', task=t.id, family=t.family, orig=orig, tokens=sorted(toks), why=soften_why,
                 **({'fairness_group': t.fairness_group} if t.fairness_group else {}))

    def is_pure_gate_after(self, t, parents):
        """2026-11-23：识别纯逻辑门禁型 --after（如 preflight/smoke/probe -> 独立并行分片）：
        未显式写 # dep_local=1、无跨 v3 依赖、全部父作业为门禁/探针类且子脚本不引用任何父作业名或其声明的 outputs →
        不再把并行子作业硬锁到父作业单池，而是降级为软偏好，放开全网并行。"""
        if not parents or any(p is None for p in parents) or t.ext_after or (t.hdr or {}).get('v3_parents'):
            return False
        if (t.hdr or {}).get('dep_local_explicit') == '1':
            return False
        sc = t.script or ''
        gate_re = re.compile(r'(?:^|[-_])(smoke|probe|preflight|canary|gate|check)(?:[-_]|$)', re.I)
        for p in parents:
            ph = p.hdr or {}
            if not (ph.get('perf_probe') or gate_re.search(p.id)):
                return False
            if p.id in sc:
                return False
            for out_rel in (ph.get('outputs') or ()):
                rel = str(out_rel).strip().lstrip('./').rstrip('/')
                if rel and rel in sc:
                    return False
        return True

    def _maybe_clear_orphan_hold_on_cancel(self, fam):
        h = self.fam_hold.get(fam) if fam else None
        if not h or h.get('reason') == 'manual':
            return
        if not any(x.state not in TERMINAL for x in self.tasks.values() if x.family == fam):
            self.fam_hold.pop(fam, None)
            for k in [k for k in self.fam_fail if k[0] == fam]:
                self.fam_fail.pop(k)
            self.save_hold()
            self.log('FAMILY_HOLD_PRUNED', family=fam, reason='cancelled_no_active_tasks')

    def op_cancel(self, name, now):
        t = self.tasks.get(name)
        if not t:
            raise KeyError(f'no task {name}')
        if t.state in TERMINAL:
            self._maybe_clear_orphan_hold_on_cancel(t.family)
            return dict(task=name, state=t.state)
        self.finish_task(t, 'cancelled', now)
        for a in self.attempts.values():
            if a.task == name and a.state in ALIVE and not a.stopping:
                a.stopping = True
                self.push(a.host, dict(cmd='kill', attempt=a.id, reason='cancelled'))
                self.db.put_attempt(a)
        self._maybe_clear_orphan_hold_on_cancel(t.family)
        return dict(task=name, state='cancelled')

    def op_retry(self, name, now):
        t = self.tasks[name]
        sync_missing = t.state == 'done' and ((t.hdr or {}).get('sync') or {}).get('state') == 'outputs_missing'
        verify_failed = t.state == 'outputs_missing'
        if t.state not in ('failed', 'cancelled') and not (verify_failed or sync_missing):
            raise ValueError(f'task {name} is {t.state}; retry requires failed, cancelled or outputs_missing')
        t.state, t.tries, t.finished_ts = 'pending', 0, None
        t.hdr.pop('bad_attempts', None)
        t.hdr.pop('sync', None)
        t.hdr.pop('partial_sync', None)
        if t.hdr.pop('halving_elim', None):          # 11-20：手动重试被逐轮淘汰的作业 = 人工推翻淘汰，之后的 rung 照常参加
            t.hdr.pop('cancel_reason', None)
            self.log('halving_override', task=name)
        if 'pools0' in t.hdr:                       # 恢复被 exclude_host 收窄前的池（修好代码/环境后重试应重新全网可去）
            t.pools = t.hdr.pop('pools0')
            t.hdr.pop('excluded', None)
        for i, it in enumerate(self.items.get(name, [])):
            if verify_failed or it['state'] in ('failed', 'cancelled', 'leased'):
                it.update(state='todo', worker=None, tries=0)
                self.db.put_item(name, i, it)
        self.db.put_task(t)
        self.dirty = True
        return dict(task=name, state='pending')

    def op_family(self, family, action, reason=None, kind=None):
        if action == 'resume':
            gone = self.fam_hold.pop(family, None)
            for k in [k for k in self.fam_fail if k[0] == family]:
                self.fam_fail.pop(k)
            self.save_hold()
            self.dirty = True
            self.log('FAMILY_RESUME', family=family)
            return dict(family=family, resumed=bool(gone))
        if action == 'colab-reset':          # 11-19：修好后允许该族重新自动派 Colab（family 留空 = 列出记忆）
            gone = self.colab_fail.pop(family, None) if family else None
            if gone:
                self.save_colab_fail()
                self.dirty = True
                self.log('COLAB_AUTO_RESET', family=family)
            return dict(family=family, reset=bool(gone), colab_fail=self.colab_fail)
        if action == 'hold':
            rec = dict(since=time.time(), reason=str(reason or 'manual')[:200], n=0)
            if kind:
                rec['kind'] = str(kind)[:32]
            self.fam_hold[family] = rec
            self.save_hold()
            self.log('FAMILY_HOLD', family=family, reason=rec['reason'], **({'kind': rec['kind']} if kind else {}))
            return dict(family=family, held=True, **({'kind': rec['kind']} if kind else {}))
        return dict(holds=self.fam_hold)

    def _resolve_migrate_targets(self, raw_vals):
        """Resolve migrate targets distinguishing host names (host:<name> or known host) from pool names (pool:<id>)."""
        from schema import norm_pool_token
        seq = raw_vals.split(',') if isinstance(raw_vals, str) else list(raw_vals or ())
        tokens = []
        for item in seq:
            for part in (str(item).split(',') if isinstance(item, str) else [str(item)]):
                p = part.strip()
                if p:
                    tokens.append(p)
        known_hosts = set(self.hosts) | set(self.pool_of)
        known_pools = self.known_pools() | set(self.pool_of.values())
        host_pool = {h: self.pool_of.get(h) or self.hosts[h]['pool'] for h in known_hosts}
        host_of_pool = {}
        for h, p in host_pool.items():
            host_of_pool.setdefault(p, set()).add(h)
        all_pools, pure_pools, host_targets = set(), set(), set()
        bad_hosts, bad_pools = [], []
        for tok in tokens:
            if tok.startswith('host:'):
                hn = tok[5:].strip()
                if hn not in known_hosts:
                    bad_hosts.append(hn or tok)
                else:
                    host_targets.add(hn)
                    all_pools.add(host_pool[hn])
            elif tok.startswith('pool:'):
                pn = norm_pool_token(tok, self.pool_of)
                if pn not in known_pools:
                    bad_pools.append(pn or tok)
                else:
                    pure_pools.add(pn)
                    all_pools.add(pn)
            elif tok in known_hosts:
                host_targets.add(tok)
                all_pools.add(host_pool[tok])
            else:
                pn = norm_pool_token(tok, self.pool_of)
                if pn not in known_pools:
                    bad_pools.append(pn or tok)
                else:
                    pure_pools.add(pn)
                    all_pools.add(pn)
        if bad_hosts:
            raise ValueError(f'unknown host(s): {bad_hosts}; known hosts: {sorted(known_hosts)}')
        if bad_pools:
            raise ValueError(f'unknown pool(s): {bad_pools}; known: {sorted(known_pools)}, hosts: {sorted(known_hosts)}')
        return all_pools, pure_pools, host_targets, host_of_pool

    def op_update(self, name, fields):
        t = self.tasks[name]
        if t.state in TERMINAL:                            # 11-20：对已结束作业的 update（compute_watch 对 failed 作业的 migrate 等）返回良性 ack，不抛
            return dict(task=name, state=t.state, updated=False)
        for k, v in fields.items():
            if k in ('priority', 'max_workers', 'max_retries'):
                setattr(t, k, int(v))
            elif k == 'filler':
                t.filler = bool(v)
            elif k in ('vram', 'ram'):                    # 11-19 set-gpu / set-ram：改预约；在跑作业每轮按 t.req 重算占用，立即生效
                v = float(v)
                if not 0 < v <= 2000:
                    raise ValueError(f'{k} must be in (0, 2000] GiB')
                t.req = dataclasses.replace(t.req, **{k: v})
            elif k in ('pools_add', 'pools_set'):        # 11-19 migrate：作业名不变改可去的池或机器（--after 链不断）
                all_pools, pure_pools, host_targets, host_of_pool = self._resolve_migrate_targets(v)
                if k == 'pools_set':
                    t.pools = sorted(all_pools)
                    t.hdr.pop('excluded', None)
                    if host_targets:
                        th = set(host_targets)
                        for p in pure_pools:
                            th |= host_of_pool.get(p, set())
                        t.hdr['target_hosts'] = sorted(th)
                    else:
                        t.hdr.pop('target_hosts', None)
                else:
                    prev_pools = list(t.pools) if t.pools is not None else None
                    if t.pools is not None:
                        t.pools = sorted(set(t.pools) | all_pools)
                    cur_hosts = set(t.hdr.get('target_hosts') or ())
                    if cur_hosts:
                        add_h = set(host_targets)
                        for p in pure_pools:
                            add_h |= host_of_pool.get(p, set())
                        merged = cur_hosts | add_h
                        if pure_pools and not host_targets and t.pools and all(host_of_pool.get(p) and host_of_pool[p] <= merged for p in t.pools):
                            t.hdr.pop('target_hosts', None)
                        else:
                            t.hdr['target_hosts'] = sorted(merged)
                    elif host_targets and prev_pools is not None:
                        multi_new = any(
                            len(host_of_pool.get(self.pool_of.get(h) or self.hosts[h]['pool'], ())) > 1
                            and (self.pool_of.get(h) or self.hosts[h]['pool']) not in prev_pools
                            for h in host_targets
                        )
                        if multi_new and all(host_of_pool.get(p) for p in prev_pools):
                            th = set(host_targets)
                            for p in prev_pools:
                                th |= host_of_pool.get(p, set())
                            for p in pure_pools:
                                th |= host_of_pool.get(p, set())
                            t.hdr['target_hosts'] = sorted(th)
                self.log('migrate', task=name, pools=t.pools, op=k,
                         **({'hosts': t.hdr['target_hosts']} if t.hdr.get('target_hosts') else {}))
            elif k in ('hosts_set', 'hosts_add'):
                raw = [x.strip() for x in (v.split(',') if isinstance(v, str) else (v or ())) if str(x).strip()]
                prefixed = [x if x.startswith('host:') else f'host:{x}' for x in raw]
                all_pools, _, host_targets, _ = self._resolve_migrate_targets(prefixed)
                if k == 'hosts_set':
                    t.pools = sorted(all_pools)
                    t.hdr['target_hosts'] = sorted(host_targets)
                    t.hdr.pop('excluded', None)
                else:
                    if t.pools is not None:
                        t.pools = sorted(set(t.pools) | all_pools)
                    t.hdr['target_hosts'] = sorted(set(t.hdr.get('target_hosts') or ()) | host_targets)
                self.log('migrate', task=name, pools=t.pools, hosts=t.hdr.get('target_hosts'), op=k)
        self.db.put_task(t)
        self.dirty = True
        return to_doc(t) | {'script': None}

    def op_stage(self, body, now):
        if body.get('unregister'):
            # 11-19：撤销登记（只删 hub 的副本记录，不动数据）。仍有未结束作业依赖该标签时拒绝。
            u = body['unregister']
            aid, pool = u['id'], u.get('pool') or None
            if aid not in self.artifacts and aid not in self.replicas:
                raise ValueError(f"artifact '{aid}' 未登记（先执行 xctl stage register {aid} <路径> --pool <池>）")
            if aid not in self.replicas:
                raise ValueError(f'no such artifact replica: {aid}')
            pools = [pool] if pool else sorted(self.replicas[aid])
            left = set(self.replicas[aid]) - set(pools)
            users = [t.id for t in self.tasks.values() if aid in t.artifacts_in and t.state not in TERMINAL]
            if users and not left:      # 11-20 09:2x：只删某池的坏副本（还有别的副本）不拦；删最后一份才要求先处理作业
                raise ValueError(f'{aid} 仍被 {len(users)} 个未结束作业使用（如 {users[0]}），且这是最后的副本，先取消或改作业')
            for p in pools:
                self.replicas[aid].pop(p, None)
                self.db.del_replica(aid, p)
            if not self.replicas[aid]:
                self.replicas.pop(aid)
            self.dirty = True
            return dict(unregistered=aid, pools=pools, remaining=sorted(self.replicas.get(aid, {})))
        if body.get('register'):
            r = body['register']
            eff_pool = None
            if r.get('pool') and r.get('path'):
                eff_pool = self.pool_by_path(r['path'], r['pool'])
                if eff_pool in self.pool_of:
                    eff_pool = self.pool_of[eff_pool]
                has_cluster = bool(self.pool_of or self.hosts or self.cfg.get('pools') or getattr(self.relay, 'pools', None))
                if has_cluster and not r.get('allow_unknown_pool'):
                    known = self.known_pools()
                    if eff_pool not in known:
                        import difflib
                        close = difflib.get_close_matches(str(eff_pool), sorted(known), n=1, cutoff=0.5)
                        hint = f"（是否想写 {close[0]}？）" if close else ''
                        raise ValueError(f"未知的数据池 '{r['pool']}'{hint}；当前集群已知池：{sorted(known)}")
            old = self.artifacts.get(r['id'])
            if old is not None and old.sha256 and r.get('sha256') and r['sha256'] != old.sha256 and not r.get('force'):
                # 11-20 09:2x 事故：vol 上 7 个文件的残缺副本被登记，覆盖了 exp-batch-fx-public-val-v1 的 sha/大小，8B raw 作业连环 DATA_NOT_FOUND
                raise ValueError(f"{r['id']} 的 sha 与已登记的不一致：本次 {r['sha256'][:12]}（{int(r.get('bytes', 0))} B）≠ 已登记 "
                                 f"{old.sha256[:12]}（{old.bytes} B）。副本不完整或内容不同，拒绝登记；确认要替换加 --force")
            a = Artifact(r['id'], r.get('sha256', ''), int(r.get('bytes', 0)), r.get('privacy_tier', 'normal'),
                         r.get('kind', 'dataset'), r.get('whitelist'))
            self.artifacts[a.id] = a
            self.db.put_artifact(a)
            if eff_pool and r.get('path'):
                r['pool'] = eff_pool
                self.replicas.setdefault(a.id, {})[r['pool']] = r['path']
                self.db.put_replica(a.id, r['pool'], r['path'], now)
                self._maybe_auto_drive_mirror(a, r['pool'], r['path'])
            self.dirty = True
            return to_doc(a)
        aid, dst = body['artifact'], body['to_pool']
        if aid not in self.artifacts:
            raise ValueError(f"artifact '{aid}' 未登记（先执行 xctl stage register {aid} <路径> --pool <池>）")
        if self.relay.enabled:      # 11-20：经 hub-host 中转（hosts 之间不能互 ssh）
            reps = self.replicas.get(aid) or {}
            src = body.get('from_pool') or next(iter(sorted(reps)), None)
            if not src:
                raise ValueError(f"artifact '{aid}' 尚无已登记副本（先执行 xctl stage register {aid} <路径> --pool <池>）")
            return dict(artifact=aid, to_pool=dst, src=src,
                        queued=self.relay_copy(aid, src, dst, now, purpose='manual',
                                               dst_base=body.get('dst_base'), delta=bool(body.get('delta'))))
        host = next((h for h, v in sorted(self.hosts.items()) if v['pool'] == dst and now - v['last'] < self.cfg.get('stale_s', 60)), None)
        if host is None:
            raise ValueError(f'no live agent in {dst}')
        self.send_stage(aid, dst, host, now)
        return dict(artifact=aid, to_pool=dst, host=host)

    def known_pools(self):
        pools = {COLAB_POOL, self.cfg.get('colab_relay_pool', COLAB_RELAY_POOL)}
        pools.update(self.pool_of.values())
        for ps in self.pools_of.values():
            pools.update(ps)
        for h in self.hosts.values():
            if h.get('pool'):
                pools.add(h['pool'])
            pools.update(h.get('shared') or ())
        pools.update((self.cfg.get('pools') or {}).keys())
        pools.update((self.cfg.get('pool_prefixes') or {}).values())
        pools.update((getattr(self.relay, 'pools', None) or {}).keys())
        return {p for p in pools if p}

    def task_stage_paths(self, t, host, pool):
        if pool == COLAB_POOL:
            return {}
        near = list(dict.fromkeys([pool] + list(self.pools_of.get(host, [])) + list((self.hosts.get(host) or {}).get('shared') or [])))
        out = {}
        for aid in t.artifacts_in:
            reps = self.replicas.get(aid) or {}
            p = next((reps[pl] for pl in near if pl in reps and reps[pl]), '')
            if p:
                out[aid] = p
        return out

    def pool_by_path(self, path, default):
        """Artifact 按路径前缀落到共享池（如 /storage/data/hkust_data → pool:gpu-node-c），否则用给定的池。"""
        return next((p for pre, p in sorted(self.cfg.get('pool_prefixes', {}).items(), key=lambda kv: -len(kv[0])) if path.startswith(pre)), default)

    def send_stage(self, aid, dst, host, now, src=None):
        a = self.artifacts.get(aid)
        if a is None:
            raise ValueError(f"artifact '{aid}' 未登记（先执行 xctl stage register {aid} <路径> --pool <池>）")
        reps = self.replicas.get(aid, {})
        a_wl = set(a.whitelist or [])
        hard_ex = self.is_hard_excluded_artifact(aid, a)
        if hard_ex and (dst == 'pool:drive' or (a_wl and dst not in a_wl)):
            raise ValueError(f'artifact {aid} is hard-excluded; {dst} is denied')
        if not self.no_privacy_rules() and a.privacy_tier == 'restricted' and (dst == 'pool:drive' or (a_wl and dst not in a_wl)):
            raise ValueError(f'artifact {aid} is restricted; {dst} is outside its whitelist')
        src = src or next(iter(sorted(reps)), None)
        if src is None:
            raise ValueError(f'artifact {aid} has no replica')
        spec = reps[src]
        ssh = self.cfg.get('pools', {}).get(src, {}).get('ssh')
        if ssh and src != dst:
            spec = f'{ssh}:{spec}'
        self.staging[(aid, dst)] = now
        self.push(host, dict(cmd='stage', artifact=aid, src=spec, sha256=a.sha256, bytes=a.bytes,
                             bwlimit_kbps=self.cfg.get('bwlimit_kbps', 8000)))
        self.log('stage', artifact=aid, src=src, dst=dst, host=host)

    def policy_refresh(self):
        # 2026-11-18 调度负责人：规则文件与面板（v3 gpu-access）共用，文件变了就重读，写回前也先重读，避免覆盖面板的改动。
        try:
            m = os.stat(self.policy_path).st_mtime_ns if self.policy_path else None
            if m is not None and m != getattr(self, '_policy_m', None):
                self.policy, self._policy_m = json.load(open(self.policy_path)), m
        except (OSError, ValueError):
            pass

    def get_policy(self):
        self.policy_refresh()
        return dict(self.policy)

    def _effective_host_mode(self, host):
        pmach = self.policy.get('machines') or {}
        twins_cfg = self.cfg.get('policy_twins') or POLICY_TWINS
        aliases = self.cfg.get('host_aliases') or POLICY_HOST
        twins = twins_cfg.get(host) or (aliases.get(host, host),)
        modes = [pmach[k]['mode'] for k in twins if isinstance(pmach.get(k), dict) and pmach[k].get('mode') in MODE_RANK]
        return min(modes, key=lambda m: MODE_RANK[m]) if modes else '正常'

    def agent_policy_overrides(self, host):
        """Translate 3-tier mode + per-host tune/limits into hot agent overrides returned on /v1/poll."""
        self.policy_refresh()
        if not self.policy:
            return {}
        mode = self._effective_host_mode(host)
        tpar = MODE_TABLE.get(mode, MODE_TABLE['正常'])
        aliases = self.cfg.get('host_aliases') or POLICY_HOST
        pk = aliases.get(host, host)
        pm = (self.policy.get('machines') or {}).get(host) or (self.policy.get('machines') or {}).get(pk) or {}
        mp = ((self.policy.get('mode_parameters') or {}).get(host) or (self.policy.get('mode_parameters') or {}).get(pk) or {}).get(mode) or {}
        tune = (pm.get('tune') or {}).get(mode) or {}
        out = dict(
            mode=mode,
            share_util_pct=float(mp.get('share_util_pct', tpar['share_util_pct'])),
            gpu_margin_gib=float(tune.get('gpu_margin_gib', mp.get('gpu_margin_gib', tpar['gpu_margin_gib']))),
            policy_revision=self.policy.get('revision'),
        )
        cap = tune.get('gpu_cap_gib')
        lim_gib = ((self.policy.get('machine_limits') or {}).get(pk) or {}).get('gpu_gib')
        if cap is not None or lim_gib is not None:
            vals = [float(x) for x in (cap, lim_gib) if isinstance(x, (int, float))]
            if vals:
                out['gpu_cap_gib'] = min(vals)
        return out

    def effective_policy(self, now=None):
        if not hasattr(self, '_limit_notices'):
            self._limit_notices = set()

        def notice(event, scope, meta):
            key = (event, scope, policy_limits.timestamp(meta.get('since')), policy_limits.timestamp(meta.get('expires')))
            if key in self._limit_notices:
                return
            self._limit_notices.add(key)
            self.log(event, scope=scope, owner=meta.get('owner'), expires=meta.get('expires'),
                     action='fill owner/reason/expires' if event == 'limit_legacy' else 'release restriction')

        return policy_limits.effective_policy(self.policy, now, notice)


    def op_policy(self, body):
        self.policy_refresh()
        policy = copy.deepcopy(self.policy)
        aliases = self.cfg.get('host_aliases') or POLICY_HOST
        patch = body.get('patch') if isinstance(body.get('patch'), dict) else None
        if patch:
            if isinstance(patch.get('lines'), dict):
                lw = {k: float(v['weight']) for k, v in patch['lines'].items() if isinstance(v, dict) and 'weight' in v}
                if lw:
                    policy.setdefault('line_weights', {}).update(lw)
            if isinstance(patch.get('cards'), dict):
                for slot_id, c in patch['cards'].items():
                    if '/' not in slot_id or not isinstance(c, dict):
                        continue
                    h, idx = slot_id.split('/', 1)
                    st = {'lend': 'lent'}.get(c.get('state'), c.get('state', 'use'))
                    setting = dict(state=st, note=str(c.get('note') or ''), since=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                                   by=str(body.get('actor') or 'panel'))
                    if c.get('evict') == 'now' and c.get('confirmed'):
                        setting.update(evict='now', confirmed=True)
                    policy.setdefault('gpu_access', {}).setdefault(aliases.get(h, h), {}).setdefault(str(idx), {}).update(setting)
        if isinstance(body.get('line_weights'), dict):
            policy.setdefault('line_weights', {}).update(body['line_weights'])
        meta_map = body.get('max_cards_meta') if isinstance(body.get('max_cards_meta'), dict) else {}
        for host, limit in (body.get('max_cards') or {}).items():
            pk = aliases.get(host, host)
            row = policy.setdefault('machines', {}).setdefault(pk, {})
            meta = meta_map.get(host) or meta_map.get(pk)
            if limit is not None and (type(limit) is not int or limit < 0):
                raise ValueError('max_cards must be a nonnegative integer or none')
            if limit is not None and limit != row.get('max_cards') and not isinstance(meta, dict):
                raise ValueError('Set max-cards with --owner, --reason and --expires (a future ISO timestamp)')
            row['max_cards'] = limit
            if isinstance(meta, dict):
                row.setdefault('limits_meta', {})['max_cards'] = meta
        policy.pop('max_cards', None)
        for host, cards in (body.get('gpu_access') or {}).items():
            for idx, setting in cards.items():
                policy.setdefault('gpu_access', {}).setdefault(host, {}).setdefault(str(idx), {}).update(setting)
        policy_limits.prepare_limit_updates(self.policy, policy, round(time.time(), 3))
        policy['updated'] = time.strftime('%Y-%m-%d %H:%M:%S%z')
        policy['revision'] = int(policy.get('revision', 0)) + 1
        if self.policy_path:
            tmp = self.policy_path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(policy, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.policy_path)
            self._policy_m = os.stat(self.policy_path).st_mtime_ns
        self.policy = policy
        self.dirty = True
        return dict(revision=self.policy['revision'])

    # ------------------------------------------------------------ 片（TaskArray）
    def op_lease(self, task, worker, now):
        a, t = self.attempts.get(worker), self.tasks.get(task)
        if not a or not t or a.task != task or a.state not in ALIVE or a.draining or a.stopping or t.state in TERMINAL:
            return dict(item=None, drain=True)
        rows = self.items.get(task, [])
        for i, it in enumerate(rows):
            if it['state'] == 'todo':
                it.update(state='leased', worker=worker)
                self.db.put_item(task, i, it)
                if a.state == 'starting':
                    a.state, a.started_ts = 'running', a.started_ts or now
                    self.db.put_attempt(a)
                self.dirty = True
                return dict(item=i)
        return dict(item=None, drain=False)

    def op_item(self, task, i, worker, rc, now, elapsed=None):
        rows, t = self.items.get(task), self.tasks.get(task)
        if rows is None or not 0 <= i < len(rows):
            raise KeyError(f'no item {task}/{i}')
        it = rows[i]
        if it['state'] not in ('leased', 'todo') or (it['state'] == 'leased' and it['worker'] != worker):
            return dict(item=i, state=it['state'], ignored=True)     # 重连补报的重复回执
        if rc == 0:
            it.update(state='done', rc=0, worker=worker)
        else:
            it['tries'] += 1
            it.update(rc=rc, worker=None, state='failed' if it['tries'] > t.max_retries else 'todo')
        self.db.put_item(task, i, it)
        a = self.attempts.get(worker)
        if a:
            a.items_done += 1
            if elapsed:
                a.samples.setdefault('item_s', []).append(float(elapsed))
                a.samples['item_s'] = a.samples['item_s'][-50:]
            self.db.put_attempt(a)
        self.check_array(t, now)
        self.dirty = True
        return dict(item=i, state=it['state'])

    def check_array(self, t, now):
        rows = self.items.get(t.id) or []
        if t.state in (*TERMINAL, 'verifying_outputs') or not rows or any(r['state'] in ('todo', 'leased') for r in rows):
            return
        if any(r['state'] == 'failed' for r in rows):
            self.finish_task(t, 'failed', now)
        elif t.hdr.get('_verify_outputs'):
            attempts = [a for a in self.attempts.values() if a.task == t.id]
            if any(a.state in ALIVE for a in attempts):
                return
            self.finish_successful_task(t, self.array_output_host(t), now)
        else:
            self.finish_task(t, 'done', now)

    def pool_viable(self, t, pool):
        """该池里是否有主机能跑 t：所需的已登记数据都在它可读的池里（allow_stage 关闭时缺数据就去不了）；Colab 只接 requires_cap=colab。"""
        for h, p in self.pool_of.items():
            if p != pool or (h == 'colab' and 'colab' not in (t.requires_cap or []) and t.id not in self.colab_auto):
                continue
            near = set(self.pools_of.get(h, [p]))
            if all(a not in self.artifacts or near & set(self.replicas.get(a, {})) for a in t.artifacts_in):
                return True
        return False

    def exclude_host(self, t, host, reason, now, fail_if_none=True):
        """作业在某机器环境不兼容（缺代码、启动即退出）时排除该机器的池。剩下的池都跑不了就直接判失败并写明各机原因，
        不再无限挂在“就绪”里（11-18 vision-nextgen 冒烟：vol 上脚本自身报错后逐台排除，剩 drive/qian 却永远派不出去）。
        返回 True 表示还有可去的池。原始池记在 hdr['pools0']，retry 时恢复。"""
        bad = self.pool_of.get(host, 'pool:' + host)
        left = sorted(set(t.pools if t.pools is not None else self.pool_of.values()) - {bad})
        if not fail_if_none and not any(self.pool_viable(t, p) for p in left):
            return False                            # 别处也去不了：不排除，按普通失败计重试
        t.hdr.setdefault('pools0', t.pools)
        t.hdr.setdefault('excluded', {})[host] = reason[:200]
        t.pools = left
        self.db.put_task(t)
        self.log('exclude_host', task=t.id, host=host, pool=bad, reason=reason[:200], left=left)
        if not any(self.pool_viable(t, p) for p in left):
            self.log('no_viable_pool', task=t.id, excluded=t.hdr['excluded'])
            self.finish_task(t, 'failed', now)
            return False
        self.dirty = True
        return True

    def code_path(self, sha):
        return os.path.join(os.path.expanduser(self.cfg.get('code_dir', '~/.xkernel/code')), sha + '.tgz')

    def gc_code_snapshots(self, now):
        """2026-11-23：定期清理超过 code_gc_keep_s（默认 3 天）且不被热库任何任务引用的代码快照，防止 ~/.xkernel/code 无限膨胀。"""
        keep_s = float(self.cfg.get('code_gc_keep_s', CODE_GC_KEEP_S))
        if keep_s <= 0:
            return 0
        cdir = os.path.expanduser(self.cfg.get('code_dir', '~/.xkernel/code'))
        if not os.path.isdir(cdir):
            return 0
        # 保护整个热库（含 pending/running 及 24h 内可能手动 xctl retry 的失败/取消任务）引用的快照
        active = set()
        for t in self.tasks.values():
            th = t.hdr or {}
            if th.get('code_sha'):
                active.add(th['code_sha'])
            if th.get('git_diff_sha'):
                active.add(th['git_diff_sha'])
        removed, freed = 0, 0
        for name in os.listdir(cdir):
            if not name.endswith('.tgz'):
                continue
            sha = name[:-4]
            if sha in active:
                continue
            fp = os.path.join(cdir, name)
            try:
                st = os.stat(fp)
                if now - st.st_mtime > keep_s:
                    os.unlink(fp)
                    removed += 1
                    freed += st.st_size
                    c = self.__dict__.get('_code_bytes')
                    if isinstance(c, dict):
                        c.pop(sha, None)
                    cm = self.__dict__.get('_code_members')
                    if isinstance(cm, dict):
                        cm.pop(sha, None)
            except OSError:
                continue
        if removed:
            self.log('code_gc', removed=removed, freed_mb=round(freed / 1e6, 2))
        return removed

    @staticmethod
    def validate_code_archive(data: bytes) -> frozenset[str]:
        import io, tarfile
        members = set()
        with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tf:
            for m in tf:
                raw = str(m.name or '')
                s = raw.replace('\\', '/')
                while s.startswith('./'):
                    s = s[2:]
                s_clean = s.rstrip('/')
                if not s_clean or s_clean == '.':
                    if m.isdir():
                        continue
                    raise ValueError('code snapshot unsafe path ' + raw)
                if s.startswith('/') or (len(s) >= 2 and s[1] == ':'):
                    raise ValueError('code snapshot unsafe path ' + raw)
                parts = [p for p in s_clean.split('/') if p and p != '.']
                if not parts or any(p == '..' for p in parts):
                    raise ValueError('code snapshot unsafe path ' + raw)
                if not (m.isfile() or m.isdir()):
                    raise ValueError('code snapshot unsafe path ' + raw)
                for i in range(1, len(parts) + 1):
                    members.add('/'.join(parts[:i]))
        return frozenset(members)

    def put_code(self, sha, b64):
        """作业代码快照（xctl 提交时打包）：按 sha256 存一份，各机 agent 开跑前拉取对齐。"""
        import base64
        data = base64.b64decode(b64)
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError('code snapshot sha256 mismatch')
        members = self.validate_code_archive(data)
        p = self.code_path(sha)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p):
            with open(p + '.tmp', 'wb') as f:
                f.write(data)
            os.replace(p + '.tmp', p)
        self.__dict__.setdefault('_code_bytes', {})[sha] = len(data)
        self.__dict__.setdefault('_code_members', {})[sha] = members
        return dict(sha=sha, bytes=len(data))

    def finish_successful_task(self, t, host, now, started_ts=None):
        self.done_host[t.id] = host
        if t.hdr.get('_verify_outputs'):
            t.state = 'verifying_outputs'
            self.dirty = True
        else:
            self.finish_task(t, 'done', now)
        try:
            self.on_task_done(t, host, now, started_ts=started_ts)
        except Exception as exc:
            if t.state == 'verifying_outputs':
                self.fail_output_verification(t, now, self.out_pool(host), str(exc))
            else:
                traceback.print_exc()

    def finish_task(self, t, state, now):
        t.state, t.finished_ts = state, now
        for i, it in enumerate(self.items.get(t.id, [])):
            if state == 'cancelled' and it['state'] in ('todo', 'leased'):
                it['state'] = 'cancelled'
                self.db.put_item(t.id, i, it)
        self.db.put_task(t)
        self.log('task_' + state, task=t.id)
        self.dirty = True

    # ------------------------------------------------------------ agent 上行
    def op_poll(self, body, now):
        host = body['host']
        hb = body.get('hb') or {}
        h = self.hosts.setdefault(host, dict(pool=hb.get('pool', self.pool_of.get(host, 'pool:' + host)), cards={}))
        h.update(last=now, hb=hb, pool=hb.get('pool', h['pool']), cpu=float(hb.get('cpu', 1)), ram=float(hb.get('ram_gib', 0)),
                 paused=bool(hb.get('paused')), caps=frozenset(hb.get('caps', [])), agent_sha=hb.get('agent_sha'), shared=hb.get('shared_pools', []),
                 cpu_phys=float(hb.get('cpu_phys') or 0), load1m=hb.get('load1m'),
                 io_health=hb.get('io_health'), pause_reason=str(hb.get('pause_reason') or ''))
        self.pool_of.setdefault(host, h['pool'])
        ih = hb.get('io_health')
        io_alerted = getattr(self, '_io_stall_alerted', None)
        if io_alerted is None:
            io_alerted = self._io_stall_alerted = {}
        if isinstance(ih, dict) and ih.get('paused'):
            if now - float(io_alerted.get(host) or 0.0) >= 3600.0:
                io_alerted[host] = now
                self.log('NAS_IO_STALL', host=host, status=ih.get('status') or 'IO_DEGRADED', mb_s=ih.get('mb_s'),
                         meta_ms=ih.get('meta_ms'), path=ih.get('path'), err=ih.get('err'), shared=list(h.get('shared') or ()))
                meta_s = f'、meta={ih["meta_ms"]}ms' if ih.get('meta_ms') is not None else ''
                r_rounds = int(ih.get('resume_rounds') or 2)
                r_mb = float(ih.get('min_mb_s') if ih.get('min_mb_s') is not None else 12.0)
                r_meta = ih.get('meta_resume_ms')
                if r_meta is None and (ih.get('meta_ms') is not None or ih.get('meta_max_ms') is not None):
                    r_meta = 400.0
                meta_cond = f' 且元数据 ≤{float(r_meta):g}ms' if r_meta is not None else ''
                self.alert_line(
                    'scheduler',
                    f'【IO_DEGRADED · {host}】共享存储探活异常（{ih.get("path") or "NAS"}：{ih.get("mb_s")} MB/s{meta_s}'
                    f'{("，" + ih["err"]) if ih.get("err") else ""}）；已自动暂停向 {host}'
                    f'（及共享同池的未恢复节点）派发新作业，待连续 {r_rounds} 轮 ≥{r_mb:g} MB/s{meta_cond} 自动解封。',
                    where=host, dedup=f'nas_io_stall:{host}',
                )
        elif isinstance(ih, dict) and not ih.get('paused') and host in io_alerted:
            io_alerted.pop(host, None)
            self.log('NAS_IO_RECOVERED', host=host, mb_s=ih.get('mb_s'), path=ih.get('path'))
        dwe = hb.get('disk_write_err')
        alerted = getattr(self, '_disk_err_alerted', None)
        if alerted is None:
            alerted = self._disk_err_alerted = {}
        if isinstance(dwe, dict) and dwe:
            since = min(float(h.get('disk_err_since') or now), float(dwe.get('since') or dwe.get('ts') or now))
            h['disk_err_since'] = since
            dur = now - since
            if dur >= 300.0 and now - float(alerted.get(host) or 0.0) >= 3600.0:
                alerted[host] = now
                self.log('AGENT_DISK_WRITE_ERR', host=host, duration_s=round(dur), label=dwe.get('label'), errno=dwe.get('errno'), err=dwe.get('err'))
                if hasattr(self, 'alert_line'):
                    self.alert_line(
                        'scheduler',
                        f'[AGENT_DISK_WRITE_ERR · {host}] agent local state write ({dwe.get("label") or "state"}) failing for {dur / 60:.0f} min ({dwe.get("err")})',
                        where=host, dedup=f'agent_disk_err:{host}',
                    )
        else:
            h.pop('disk_err_since', None)
            alerted.pop(host, None)
        acks = set(body.get('acks') or [])
        if acks:
            with self.cmd_lock:
                done = [c for c in self.cmds.get(host, []) if c['id'] in acks]
                self.cmds[host] = [c for c in self.cmds.get(host, []) if c['id'] not in acks]
            for c in done:
                a = self.attempts.get(c.get('attempt', ''))
                if c['cmd'] == 'run' and a:
                    a.acked = True
                    self.db.put_attempt(a)
        self.sync_slots(host, hb, now)
        for ev in body.get('events') or []:
            eid = ev.get('eid')
            if eid in self.seen:
                continue
            self.seen[eid] = now
            while len(self.seen) > 20000:
                self.seen.popitem(last=False)
            try:
                self.on_event(host, ev, now)
            except (KeyError, ValueError, TypeError) as e:      # 一条坏事件不能堵住整个上行通道
                self.log('bad_event', host=host, error=repr(e)[:200], kind=ev.get('ev'))
        running = hb.get('running') or {}
        for aid, r in running.items():
            a = self.attempts.get(aid)
            if not a or a.state not in ALIVE:
                continue
            if r.get('pid') and a.state == 'starting':
                a.state, a.started_ts = 'running', r.get('t0') or now
            sm = a.samples
            for k, v in (('vram', r.get('vram_gib')), ('sm', r.get('busy')), ('cpu', r.get('cpu')), ('ram', r.get('pss_gib')),
                         ('cpu_now', r.get('cpu_now'))):           # 11-21：作业此刻用了几个核（CPU 借出/恢复用；记账不读它）
                if isinstance(v, (int, float)) and v >= 0:
                    sm.setdefault(k, []).append(round(float(v), 3))
                    sm[k] = sm[k][-120:]
            if r.get('ckpt_ts'):
                a.ckpt_ts = float(r['ckpt_ts'])
            if r.get('receipt'):
                a.receipt = r['receipt']
                self.hv_report(a, r['receipt'].get('halving'), now)
            if r.get('progress_age_s') is not None:
                a.receipt['progress_age_s'] = r['progress_age_s']
            self.observe_rate(a, now)
        fresh = int(hb.get('seq', 0)) > h.get('seq', -1) or int(hb.get('seq', 0)) <= 1     # 并发同步时旧心跳不做丢失判定
        h['seq'] = int(hb.get('seq', 0))
        if fresh:
            queued = {c.get('attempt') for c in self.pending_cmds(host) if c['cmd'] == 'run'}
            for a in list(self.attempts.values()):
                if (a.host == host and a.state in ALIVE and a.id not in running and a.id not in queued
                        and now - a.dispatched_ts > self.cfg.get('lost_grace_s', 5)):
                    self.end_attempt(a, None, now, 'lost: agent no longer reports it')
        self.dirty = True
        return self.pending_cmds(host)

    def sync_slots(self, host, hb, now):
        cards = hb.get('cards') or {}
        seen = set()
        for idx, c in list(cards.items()) + [(None, {'tier': 'cpu', 'limit_gib': 0, 'state': 'up'})]:
            sid = f'{host}/{idx if idx is not None else "cpu"}'
            seen.add(sid)
            s = self.slots.get(sid) or Slot(sid, host, None if idx is None else str(idx), c.get('tier', 'cpu'))
            if idx is not None and isinstance(c.get('util'), (int, float)):      # 11-19 叠放闸门：近 2 分钟卡 util
                cu = self.card_util.setdefault(sid, [])
                cu.append((now, min(max(float(c['util']), 0.0), 100.0) / 100))
                while cu and now - cu[0][0] > CARD_UTIL_S:
                    cu.pop(0)
            new = dict(tier=c.get('tier', s.tier), vram=float(c.get('limit_gib', 0)), pool=self.hosts[host]['pool'],
                       acquire_cost=float(c.get('acquire_cost', hb.get('acquire_cost', 0))), boot_s=float(hb.get('boot_s', 0)),
                       quota_group=hb.get('quota_group', '') if idx is not None else '', release_idle_s=float(hb.get('release_idle_s', 600)))
            state = c.get('state', 'up')
            if state == 'absent':
                state = 'down'
            if s.state == 'booting' and state == 'acquirable':
                state = 'booting'      # 预约中：agent 还没看到卡
            elif s.state == 'booting':
                s.idle_since = None
            new['state'] = state
            if any(getattr(s, k) != v for k, v in new.items()) or sid not in self.slots:
                for k, v in new.items():
                    setattr(s, k, v)
                self.slots[sid] = s
                self.db.put_slot(s)
        for sid, s in self.slots.items():
            if s.host == host and sid not in seen and not s.virtual and s.state != 'down':
                s.state = 'down'
                self.db.put_slot(s)

    def on_event(self, host, ev, now):
        kind, a = ev.get('ev'), self.attempts.get(ev.get('attempt', ''))
        if kind == 'started' and a and a.state in ALIVE:
            a.state, a.started_ts = 'running', float(ev.get('ts') or now)
            self.db.put_attempt(a)
        elif kind == 'exit' and a:
            if ev.get('receipt'):
                a.receipt.update(ev['receipt'])
                self.hv_report(a, ev['receipt'].get('halving'), now)
            self.end_attempt(a, ev.get('rc'), float(ev.get('ts') or now), ev.get('reason', ''))
        elif kind == 'strays':           # 11-21：agent 清掉了脱离作业进程组的残留进程（setsid/nohup 起的 vLLM 等）
            self.log('strays', host=host, attempt=ev.get('attempt'), n=ev.get('n'), pids=ev.get('pids'))
        elif kind == 'item':
            self.op_item(ev['task'], int(ev['i']), ev['worker'], ev.get('rc'), now, ev.get('elapsed'))
        elif kind == 'staged':
            self.staging.pop((ev['artifact'], self.hosts[host]['pool']), None)
            pool = self.pool_by_path(ev.get('path', ''), self.hosts[host]['pool'])
            if ev.get('ok'):
                self.replicas.setdefault(ev['artifact'], {})[pool] = ev['path']
                self.db.put_replica(ev['artifact'], pool, ev['path'], now)
            self.log('staged', host=host, **{k: ev.get(k) for k in ('artifact', 'ok', 'path', 'error')})
        elif kind == 'oom':
            self.log('HOST_OOM_PREVENTED', host=host, **{k: v for k, v in ev.items() if k not in ('ev', 'eid', 'ts')})
        elif kind == 'acquired':
            s = self.slots.get(f"{host}/{ev.get('index')}")
            if s and not ev.get('ok', True):
                s.state = 'acquirable'
                self.db.put_slot(s)

    def family_breaker(self, t, a, now):
        if not t or not t.family or t.family in self.fam_hold:
            return
        raw_reason = a.reason or ''
        imp = raw_reason.startswith('IMPORT_ERR')
        cmf = raw_reason.startswith('CODE_MISSING_FILE')
        dur = (a.finished_ts or now) - a.started_ts if a.started_ts else 1e9
        quick = (not imp and not cmf and 'HOST_OOM' not in raw_reason
                 and 0 <= dur < float(self.cfg.get('quick_fail_s', 120)))
        reason = raw_reason[:160] if (imp or cmf) else re.sub(r'\d+', '#', raw_reason)[:80]
        k = (t.family, reason)
        if imp or cmf:
            win, need = 86400, int(self.cfg.get('import_breaker_n', 2))
        elif quick:
            win, need = 3600, min(int(self.cfg.get('breaker_n', 20)), int(self.cfg.get('quick_breaker_n', 3)))
        else:
            win, need = 3600, int(self.cfg.get('breaker_n', 20))
        ts = [x for x in self.fam_fail.get(k, []) if now - x < win] + [now]
        self.fam_fail[k] = ts
        if len(ts) < need:
            return
        kind_kw = {'kind': 'import'} if imp else ({'kind': 'code_missing'} if cmf else ({'kind': 'quick'} if quick else {}))
        self.fam_hold[t.family] = dict(since=now, reason=reason, n=len(ts), line=t.line, card=t.hdr.get('card', ''), example=a.id,
                                       **kind_kw)
        self.save_hold()
        self.log('FAMILY_BREAKER', family=t.family, reason=reason, n=len(ts), line=t.line, card=t.hdr.get('card', ''),
                 kind=kind_kw.get('kind', 'repeat'))
        if cmf:
            detail = reason.split(': ', 1)[-1]
            missing_rel = detail.split(' | ', 1)[0].strip()
            self.alert(f"作业族 {t.family}（{t.line}，卡 {t.hdr.get('card', '') or '?'}）连续 {len(ts)} 次失败（例 {a.id}）："
                       f"代码快照缺文件 {missing_rel}，请补 # code={missing_rel}（非 NAS IO 故障，重试/迁移不会好）；"
                       f"整族已暂停。修好后 xctl family resume {t.family}", 'all')
        elif imp:
            detail = reason.split(': ', 1)[-1]
            m_mod = re.search(r"No module named ['\"]([^'\"]+)['\"]", detail)
            mod_hint = f"模块 {m_mod.group(1)}" if m_mod else detail
            self.alert(f"作业族 {t.family}（{t.line}，卡 {t.hdr.get('card', '') or '?'}）连续 {len(ts)} 次缺模块失败：{detail}（例 {a.id}）。"
                       f"代码快照缺文件/{mod_hint}，请补 # code=（或核对 # env=；非 NAS IO 故障，重试/迁移不会好）；"
                       f"整族已暂停。修好后 xpool.py family resume {t.family}", 'all')
        elif quick:
            self.alert(f"作业族 {t.family}（{t.line}，卡 {t.hdr.get('card', '') or '?'}）连续 {len(ts)} 次秒退（<120s，原因 {reason}，例 {a.id}），"
                       f"整族已自动熔断止血。请核查 CLI 参数/路径/环境后执行 xctl family resume {t.family}", 'all')

    def family_autoresume(self, t, a, now):
        """11-21 用户批准：熔断期间同族有作业成功（rc=0，结束时间晚于熔断时刻）= 失败是暂时的，自动解除。
        不自动解：缺模块/缺文件熔断（kind=import/code_missing，旧快照上的成功不代表修好了）、手动 hold（reason=manual）。
        防抖：同族 24 h 内自动解除满 2 次就不再自动解（再熔断说明不是暂时性的，留给卡主 xctl family resume）。"""
        h = self.fam_hold.get(t.family) if t and t.family else None
        if not h or h.get('kind') in ('import', 'code_missing', 'perf') or h.get('reason') == 'manual' or now <= h.get('since', now):
            return
        hist = [x for x in self.fam_auto.get(t.family, []) if now - x < 86400]
        if len(hist) >= 2:
            return
        self.fam_auto[t.family] = hist + [now]
        self.fam_hold.pop(t.family, None)
        for k in [k for k in self.fam_fail if k[0] == t.family]:
            self.fam_fail.pop(k)
        self.save_hold()
        self.dirty = True
        self.log('FAMILY_AUTO_RESUME', family=t.family, line=t.line, task=t.id, attempt=a.id, held_reason=h.get('reason', ''), held_n=h.get('n', 0))
        self.alert(f"作业族 {t.family}（{t.line}）的熔断已自动解除：熔断后同族 {t.id} 成功结束（{a.id}），失败判为暂时性"
                   f"（原因：{h.get('reason', '')[:60]}，熔断时 {h.get('n', 0)} 次）。24 h 内自动解除满 2 次后不再自动，需 xctl family resume", 'all')

    def prune_stale_holds(self, now):
        """12-02（SF-0114-aacc）：族内已无非终态（pending/running）作业时自动回收残留熔断记录：
        优先核对熔断后的成功回执。全数取消立即回收，全数终态或热库已淘汰满 hold_orphan_ttl_s（默认 1800s）回收，不碰手动 hold。"""
        if not self.fam_hold:
            return 0
        ttl_s = float(self.cfg.get('hold_orphan_ttl_s', 1800.0))
        by_fam = collections.defaultdict(list)
        for t in self.tasks.values():
            if t.family:
                by_fam[t.family].append(t)
        newer_success = {}
        for a in getattr(self, 'attempts', {}).values():
            t = self.tasks.get(a.task)
            h = self.fam_hold.get(t.family) if t else None
            if (h and a.state == 'done' and a.rc == 0
                    and float(a.finished_ts or 0) > float(h.get('since') or now)):
                prior = newer_success.get(t.family)
                if prior is None or a.finished_ts > prior[1].finished_ts:
                    newer_success[t.family] = t, a
        for t, a in newer_success.values():
            self.family_autoresume(t, a, now)
        pruned = []
        for fam, h in list(self.fam_hold.items()):
            if (h or {}).get('reason') == 'manual':
                continue
            ts = by_fam.get(fam, ())
            if any(t.state not in TERMINAL for t in ts):
                continue
            if ts and all(t.state == 'cancelled' for t in ts):
                pruned.append((fam, 'all_cancelled'))
                continue
            last_ts = max([float((h or {}).get('since') or 0.0)] + [
                float(getattr(t, 'finished_ts', 0) or getattr(t, 'submit_ts', 0) or 0.0) for t in ts
            ])
            if now - last_ts >= ttl_s:
                pruned.append((fam, 'orphan_ttl'))
        if pruned:
            for fam, why in pruned:
                self.fam_hold.pop(fam, None)
                for k in [k for k in self.fam_fail if k[0] == fam]:
                    self.fam_fail.pop(k)
                self.log('FAMILY_HOLD_PRUNED', family=fam, reason=why)
            self.save_hold()
        return len(pruned)

    def colab_auto_failed(self, t, a, now):
        """自动派去 Colab（没声明 requires_cap=colab）的作业在 Colab 上真正执行后失败（作业代码的错）：记住整个作业族，以后不再自动派。
        计入：非 0 退出（76 准备失败 / 79 环境失败除外，它们走退避）；代码/needs_files 在 Colab 侧缺失（lost）。
        不计入：会话不可用（rc 75）、被抢占/取消。这是唯一的永久封禁：写进 colab_auto_fail.json、告警，xctl family colab-reset 解除。"""
        if (not t or self.pool_of.get(a.host) != COLAB_POOL or 'colab' in (t.requires_cap or []) or a.rc in (RC_STAGE, RC_ENV)
                or not (a.state == 'failed' or (a.state == 'lost' and a.reason.startswith(('lost: needs_files', 'lost: code snapshot'))))):
            return
        fam = t.family or t.id
        old = self.colab_fail.get(fam) or {}
        if old and old.get('blocked', True) and old.get('kind') == 'auto':
            return
        self.colab_fail[fam] = dict(ts=round(now), task=t.id, attempt=a.id, line=t.line, reason=(a.reason or '')[:200],
                                    kind='auto', blocked=True)
        self.save_colab_fail()
        self.log('COLAB_AUTO_FAIL', family=fam, task=t.id, reason=(a.reason or '')[:200])
        self.alert(f"作业族 {fam}（{t.line}）自动派到 Colab 后作业本身失败（{a.id}：{(a.reason or '')[:80]}），"
                   f"该族不再自动派 Colab（本地照常）；查明后 xctl family colab-reset {fam}")

    def colab_stage_result(self, t, a, now):
        """Colab 上的上传/准备失败（colab.py 退出码 76）、会话不可用（rc 75 → lost）、VM 上建环境失败（79）都是暂时性的：
        11-20 起不再永久停派，改为同族指数退避：第 n 次连续失败后 block_until = now + 10 min × 2^(n−1)（封顶 6 h），
        期间该族（含声明 requires_cap=colab 的）不派 Colab、本地照常；远端真正执行过（rc≠75/76/79）立即清零。
        返回 True = 这次是准备/环境失败。"""
        if not t or self.pool_of.get(a.host) != COLAB_POOL or a.state not in ('failed', 'lost', 'done'):
            return False
        fam = t.family or t.id
        rec = self.colab_fail.get(fam)
        env = a.state == 'failed' and (a.rc in (RC_ENV, 42) or (a.reason or '').startswith('IMPORT_ERR'))
        stage = env or (a.state == 'failed' and a.rc == RC_STAGE) or (a.state == 'lost' and 'remote session unavailable' in (a.reason or ''))
        if not stage:
            if rec and rec.get('kind') in ('stage', 'env'):     # 远端执行过：准备阶段没问题，退避清零
                self.colab_fail.pop(fam)
                self.save_colab_fail()
            return False
        if rec and rec.get('kind') == 'auto':
            return True                                    # 已因作业本身失败永久封禁：不覆盖
        rec = self.colab_fail.setdefault(fam, dict(kind='stage', blocked=False, stage_n=0))
        rec['stage_n'] = n = int(rec.get('stage_n', 0)) + 1
        rec.update(ts=round(now), task=t.id, attempt=a.id, line=t.line, reason=(a.reason or '')[:200], kind='env' if env else 'stage')
        rec.pop('blocked', None)
        back = min(COLAB_BACKOFF_S * 2 ** (n - 1), COLAB_BACKOFF_MAX)
        rec['until'] = round(now + back)
        what = 'VM 上建环境/探针失败' if env else '上传/准备失败或会话不可用'
        msg = (f"作业族 {fam}（{t.line}）在 Colab 上连续 {n} 次{what}（最近 {a.id}：{rec['reason'][:80]}），"
               f"退避 {back / 60:.0f} 分钟（至 {time.strftime('%H:%M', time.localtime(now + back))}）不派 Colab，本地照常；"
               f"首次成功即清零，或 xctl family colab-reset {fam} 立即恢复")
        self.log('COLAB_STAGE_BACKOFF', family=fam, line=t.line, n=n, task=t.id, reason=rec['reason'], until=rec['until'])
        if n >= COLAB_STAGE_MAX or env:                 # 第 1 次准备失败只记日志；连续 ≥2 次或环境失败才告警
            print(json.dumps(dict(event='COLAB_STAGE_BACKOFF', family=fam, msg=msg), ensure_ascii=False), flush=True)
            self.alert(msg)
        self.save_colab_fail()
        return True

    def alert(self, msg, where='colab'):
        """告警进调度日志（只在生产：配置了 policy_path 时；测试不写真实日志）。后台线程执行，不阻塞 hub 轮次。"""
        sh = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts', 'log_op.sh')
        if not self.cfg.get('policy_path') or not os.path.exists(sh):
            return
        threading.Thread(target=lambda: subprocess.run([sh, '调度xkernel', msg, where], capture_output=True, timeout=60),
                         daemon=True).start()

    def alert_line(self, line, msg, where='hub', dedup=''):
        ln = str(line or 'scheduler').strip() or 'scheduler'
        self.alert(f'[{ln}] {msg}', where)
        if not self.cfg.get('policy_path'):
            return
        outbox = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts', 'alert_outbox.py')
        if not os.path.exists(outbox):
            return
        cmd = [sys.executable, outbox, ln, msg]
        if dedup:
            cmd += ['--dedup', dedup, '--cooldown-min', '360']
        threading.Thread(target=lambda: subprocess.run(cmd, capture_output=True, timeout=30), daemon=True).start()

    # ------------------------------------------------------------ 11-20 逐轮淘汰（规则与判定在 tools/scripts/halving.py）
    def hv_report(self, a, rep, now):
        t = self.tasks.get(a.task)
        if not t or not t.hdr.get('halving') or rep is None:
            return
        changed, red = self.hv.report(t, rep, a.started_ts or None, now)
        if changed:
            self.db.put_task(t)
            self.log('halving_report', task=t.id, rungs=sorted(t.hdr.get('halving_rep') or {}), bad=t.hdr.get('halving_bad'))
        if red:
            self.save_hv()
            self.log('HALVING_REFUSED', task=t.id, group=self.hv.key(t), msg=red)
            print(json.dumps(dict(event='HALVING_REFUSED', msg=red), ensure_ascii=False), flush=True)
            self.alert(red, self.cfg.get('control_host', 'hub'))

    def hv_tick(self, now):
        """有新上报/提交时，或每 30 s（超时判定）跑一次判定；被淘汰的成员取消（不是失败：不计重试、冷却、熔断）。"""
        if not (self.hv.dirty or now - self.hv_ts >= 30):
            return
        self.hv_ts = now
        started = {a.task: a.started_ts for a in self.attempts.values() if a.state == 'running' and a.started_ts}
        acts = self.hv.step([t for t in self.tasks.values() if t.hdr.get('halving')], started, now)
        for e in acts:
            self.hv_cancel(self.tasks[e['task']], e['reason'], now)
            self.log('HALVING_ELIM', **{k: e[k] for k in ('task', 'group', 'rung', 'metric', 'rank', 'n', 'threshold', 'late', 'reason')})
        self.save_hv()
        byg = collections.defaultdict(list)
        for e in acts:
            byg[e['group']].append(e)
        for g, es in byg.items():
            self.alert(f"逐轮淘汰 {g}：取消 {len(es)} 个落后配置（rung {es[0]['rung']:g}）："
                       + '；'.join(f"{e['task']} 排名 {e['rank']}/{e['n']}" for e in es[:8]) + ('…' if len(es) > 8 else ''), self.cfg.get('control_host', 'hub'))

    def hv_cancel(self, t, reason, now):
        """取消被淘汰的成员（或连带的下游）：排队的直接取消，在跑的发 kill。"""
        if t.state in TERMINAL:
            return
        t.hdr['cancel_reason'] = '已淘汰：' + reason[:200]
        self.finish_task(t, 'cancelled', now)       # finish_task 落库（含 hdr['halving_elim']）
        for a in self.attempts.values():
            if a.task == t.id and a.state in ALIVE and not a.stopping:
                a.stopping = True                   # stopping → 退出记 preempted，不计重试与熔断
                self.push(a.host, dict(cmd='kill', attempt=a.id, reason='halving: ' + reason[:160]))
                self.db.put_attempt(a)

    def save_hv(self):
        tmp = self.hv_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.hv.state, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.hv_path)

    def colab_blocked(self, fam, auto=True, now=None):
        """该族此刻是否停派 Colab。auto=True：自动资格（退避中 + 作业本身失败的永久封禁）；auto=False：声明 colab 的作业（只认退避）。
        退避记录：until 未到期才算；老格式（blocked=True、没有 until）的准备失败记录按已封处理（colab-reset 解除）。"""
        rec = self.colab_fail.get(fam)
        if not rec:
            return False
        if rec.get('kind') == 'auto':
            return auto and rec.get('blocked', True)
        if 'until' in rec:
            return (time.time() if now is None else now) < rec['until']
        return bool(rec.get('blocked', False))

    def colab_block_text(self, fam, now=None):
        r = self.colab_fail.get(fam) or {}
        if r.get('kind') == 'auto':
            return f'同族 {fam} 自动派 Colab 后作业本身失败过（{r.get("reason", "")[:80]}），不再自动派；xctl family colab-reset {fam}'
        left = (r.get('until') or 0) - (time.time() if now is None else now)
        what = '建环境失败' if r.get('kind') == 'env' else '上传/准备失败或会话不可用'
        return (f"同族在 Colab 连续 {r.get('stage_n', COLAB_STAGE_MAX)} 次{what}（{r.get('reason', '')[:60]}），"
                + (f'退避中，还剩 {left / 60:.0f} 分钟' if left > 0 else '停派') + f'；xctl family colab-reset {fam} 立即恢复')

    def colab_work(self):
        return os.path.expanduser(self.cfg.get('colab_work', '~/workspace'))

    def colab_pkg_mib(self, t):
        """Colab 代码包（不含 Drive 输入）大小估计 MiB。11-20 起 colab.py 的代码部分直接取 hub 存的代码快照（# code= 打的
        <sha>.tgz：已滤掉权重/数据/结果大文件），其余是 needs_files 与作业读的 $XP_WORK 输入（<16 MiB 的随包直传）。
        没有快照时按旧口径：hub-host 工作区里 # code= ∪ needs_files 的小文件。都没有返回 None。按作业代码签名缓存。"""
        hdr = t.hdr or {}
        code = sorted({x.strip().strip('/') for x in hdr.get('code') or [] if x and x.strip()})
        extra = sorted({x.strip().strip('/') for x in list(hdr.get('needs_files') or []) + self.colab_needs(t, existing=False) if x and x.strip()})
        key = (hdr.get('code_sha') or '', tuple(code), tuple(extra))
        if key in self._colab_pkg:
            return self._colab_pkg[key]
        snap, work = None, self.colab_work()
        if hdr.get('code_sha') and os.path.exists(self.code_path(hdr['code_sha'])):
            import tarfile
            try:
                with tarfile.open(self.code_path(hdr['code_sha'])) as tf:
                    snap = sum(m.size for m in tf.getmembers() if m.isfile())
            except (OSError, tarfile.TarError):
                snap = None

        def small(paths):
            tot = 0
            for rel in paths:
                q = os.path.join(work, rel)
                walk = os.walk(q) if os.path.isdir(q) else [(os.path.dirname(q), [], [os.path.basename(q)])] if os.path.isfile(q) else []
                for dpath, _ds, fs in walk:
                    if '__pycache__' in dpath:
                        continue
                    for f in fs:
                        try:
                            sz = os.path.getsize(os.path.join(dpath, f))
                        except OSError:
                            continue
                        if sz < COLAB_BIG:
                            tot += sz
            return tot
        if snap is not None:
            under = lambda r: any(r == c or r.startswith(c + '/') for c in code)
            tot = snap + (small([x for x in extra if not under(x)]) if os.path.isdir(work) else 0)
        elif os.path.isdir(work) and (code or extra):
            tot = small(sorted(set(code) | set(extra)))
        else:
            tot = None
        self._colab_pkg[key] = None if tot is None else round(tot / 2**20, 1)
        return self._colab_pkg[key]

    def colab_needs(self, t, existing=True):
        """Colab 要从 hub-host XP_WORK 随包带上的输入（相对路径，除代码快照外）：脚本读的 $XP_WORK 输入（检查点、source/、readout…）
        + 可移植作业的 work-static 输入。existing=True 只给 hub-host 上此刻存在的（agent 会逐个核对，缺了按 lost 退回）。"""
        rels = list(colab_work_reads(t))
        if self.is_portable(t):
            for aid, kind, rr, _pid in self.work_inputs(t):
                if kind == 'work-static':
                    rels += [r for r in rr if r not in rels]
        if self.no_privacy_rules():
            rels = [r for r in dict.fromkeys(rels) if not self.is_hard_excluded_text(r) and not _CA_CRED_ONLY.search(str(r))]
        else:
            deny = tuple(self.cfg.get('colab_deny_inputs') or ())
            rels = [r for r in dict.fromkeys(rels) if not colab_denied(r, deny)]
        if existing:
            w = self.colab_work()
            rels = [r for r in rels if os.path.exists(os.path.join(w, r))]
        return rels

    def colab_script(self, t):
        """派到 Colab 的脚本：在 shebang 后补 # env=<tag>（迁移时才写进 hdr 的旧作业脚本里没有）、# xk_code= / # xk_code_sha=
        （colab.py 据此直接用代码快照打代码部分，不再把整个代码目录连结果一起传）。只影响这次下发，不改作业本身。"""
        text, add = t.script or '', []
        try:
            h = header(text)
        except ValueError:
            h = {}
        tag = self.env_tag(t)
        if tag and h.get('env') != tag:
            add.append(f'# env={tag}')
        hdr = t.hdr or {}
        aliases = hdr.get('path_aliases') or {}
        for phys, aid in sorted(aliases.items(), key=lambda kv: -len(kv[0])):
            rep = (self.replicas.get(aid) or {}).get(COLAB_POOL)
            if phys and rep and phys in text:
                mount = rep.partition('@')[2] or aid
                text = re.sub(r'(?<![A-Za-z0-9_.\-/])' + re.escape(phys) + r'(?=$|[\s"\'/,:;)\]}])',
                              lambda _, m=mount: f'$XP_DATA/{m}', text)
        if hdr.get('code_sha') and hdr.get('code'):
            add += [f"# xk_code={','.join(c.strip().strip('/') for c in hdr['code'] if c)}", f"# xk_code_sha={hdr['code_sha']}"]
        if not add:
            return text
        lines = text.split('\n')
        at = 1 if lines and lines[0].startswith('#!') else 0
        return '\n'.join(lines[:at] + add + lines[at:])

    def env_lock_sha(self, tag):
        """envs/<tag>/lock.txt 的 sha256（与 build_env.sh 的 LOCK_SHA 同算法），随派发下发为 env_sha，
        agent 只认 .env_ok 里 lock_sha256 一致的本机镜像，锁文件一改旧镜像自动失效、回落 hub 副本。读不到锁返回 ''。"""
        if not tag:
            return ''
        envs_root = (getattr(self, 'cfg', None) or {}).get('envs_dir') or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'envs'
        )
        p = os.path.join(envs_root, tag, 'lock.txt')
        try:
            st = os.stat(p)
        except OSError:
            return ''
        cache = self.__dict__.setdefault('_env_lock_sha_cache', {})
        hit = cache.get(tag)
        if hit and hit[0] == (st.st_mtime, st.st_size):
            return hit[1]
        h = hashlib.sha256()
        try:
            with open(p, 'rb') as f:
                for b in iter(lambda: f.read(1 << 20), b''):
                    h.update(b)
        except OSError:
            return ''
        cache[tag] = ((st.st_mtime, st.st_size), h.hexdigest())
        return cache[tag][1]

    def colab_env_block(self, tag):
        """# env=<tag> 在 Colab 上能否建：tools/envs/<tag>/ 有 lock.txt/python_version/probe.py、有 build_env.sh、hosts.json 没把 colab 标 unsupported。"""
        d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'envs')
        miss = [f for f in ('lock.txt', 'python_version', 'probe.py') if not os.path.isfile(os.path.join(d, tag, f))]
        if miss or not os.path.isfile(os.path.join(d, 'build_env.sh')):
            return f'环境 {tag} 的锁定规格不全（tools/envs/{tag}/ 缺 {",".join(miss) or "build_env.sh"}），Colab 上没法按锁重建'
        try:
            with open(os.path.join(d, tag, 'hosts.json')) as f:
                hj = (json.load(f) or {}).get('colab') or {}
            if hj.get('status') == 'unsupported':
                return f'环境 {tag} 在 hosts.json 里标了 colab 不支持：{hj.get("reason", "")[:80]}'
        except (OSError, ValueError):
            pass
        return ''

    def colab_hard_block(self, t, cp, now=None):
        """所有上 Colab 的作业（声明 colab 的和自动资格的）都要过的硬条件；'' = 可以。"""
        if self.is_hard_excluded_task(t):
            return '命中永久排除红线（严禁上 Colab/Drive）'
        fam = t.family or t.id
        if self.colab_blocked(fam, auto=False, now=now):
            return self.colab_block_text(fam, now)
        for x in t.artifacts_in:            # 数据集（needs 标签）只能从 Drive 副本挂出来；work:/env: 输入经 hub-host / VM 上建
            art = self.artifacts.get(x)
            if art is not None and art.kind not in ('work', 'work-static', 'env') and COLAB_POOL not in self.replicas.get(x, {}):
                return f'needs 标签 {x} 没有 pool:drive 副本（在 {",".join(sorted(self.replicas.get(x, {}))) or "无"}）'
        tag = self.env_tag(t)
        if tag:
            eb = self.colab_env_block(tag)
            if eb:
                return eb
        mib, cap = self.colab_pkg_mib(t), float(cp.get('max_upload_mib', COLAB_MAX_UPLOAD_MIB))
        if mib is not None and mib > cap:
            return f'Colab 代码包约 {mib:.0f} MiB > 上限 {cap:.0f} MiB（# code= 里带了结果/数据目录；收窄到代码，大文件登记 needs 标签放 Drive）'
        text = t.script or ''
        if _CA_VLLM.search(text) and not (_CA_ENV.search(text) or _CA_VLLM_INSTALL.search(text) or tag):
            return '作业用 vLLM，Colab 默认环境没有：需在脚本里装（pip install … vllm）或头里声明 # env=<tag> / # colab_env=<环境>'
        return ''

    def save_colab_fail(self):
        tmp = self.colab_fail_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.colab_fail, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.colab_fail_path)

    def fam_has_success(self, fam):
        """2026-11-23：判断作业族（或粗族）是否已有至少 1 次成功样本，供 Colab require_local_smoke 门禁使用。"""
        ck = calib_key(fam)
        for (f, _tier), st in self.fam.items():
            if (f == fam or calib_key(f) == ck) and any(st.get(k) for k in ('vram', 'ram', 'cpu', 'sm')):
                return True
        for a in self.attempts.values():
            if a.state == 'done':
                t = self.tasks.get(a.task)
                if t and ((t.family or t.id) == fam or calib_key(t.family or t.id) == ck):
                    return True
        return False

    def colab_auto_check(self, t, pools, rq, cp, slot_max, extra_in=(), now=None):
        """自动 Colab 资格（每轮 build_snapshot 对就绪作业调用）：'' = 可以，否则返回第一条不满足的原因。
        pools：已按 dep_local 收窄后的硬白名单；cp：compute_policy.json 的 colab 段；slot_max：Colab 卡最大可用显存；
        extra_in：可移植作业解析出的 work:/work-static:/env: 输入（11-20：work 类只要在 hub-host 有副本或能经中转送到 hub-host 就算满足，
        数据集才要 pool:drive 副本；env 在 VM 上按锁重建）。"""
        if 'colab' in (t.requires_cap or []):
            return '已声明 requires_cap=colab（不走自动资格）'
        if cp.get('enabled') is False or cp.get('auto', True) is False:
            return 'compute_policy.json colab.enabled/auto 关闭'
        if (cp.get('auto_lines') or {}).get(t.line, True) is False:
            return f'线 {t.line} 关闭了自动 Colab（compute_policy.json colab.auto_lines）'
        if not slot_max:
            return '没有 Colab 卡槽'
        if pools is not None and COLAB_POOL not in pools:
            return f'钉在 {sorted(pools)}，不含 pool:drive'
        fam = t.family or t.id
        if self.colab_blocked(fam, now=now):
            return self.colab_block_text(fam, now)
        plan = self.colab_expiry_plan(now)
        if cp.get('require_local_smoke') and plan.get('urgency', 0.0) < 0.50 and not self.fam_has_success(fam):
            return f'同族 {fam} 尚无本地成功样本（colab.require_local_smoke 门禁：先在本地跑通 1 次再自动溢出 Colab）'
        if not (rq.vram > 0 or t.exclusive):
            return 'Colab 只跑 GPU 作业'
        if rq.vram > slot_max + 1e-9:
            return f'显存需求 {rq.vram:g} GiB > Colab 最大卡 {slot_max:g} GiB'
        if self.is_hard_excluded_task(t):
            return '命中永久排除红线（严禁上 Colab/Drive）'
        no_priv = self.no_privacy_rules()
        hard_ex = self.privacy_hard_exclude()
        for x in t.artifacts_in:
            art = self.artifacts.get(x)
            if art is None:
                return f'needs 标签 {x} 未登记'
            if self.is_hard_excluded_artifact(x, art):
                return f'needs 标签 {x} 命中永久排除红线（严禁上 Colab/Drive）'
            if not no_priv and art.privacy_tier != 'normal':
                return f'needs 标签 {x} 是 {art.privacy_tier}'
            if COLAB_POOL not in self.replicas.get(x, {}) and art.kind not in ('work', 'work-static', 'env'):
                return f'needs 标签 {x} 没有 pool:drive 副本（在 {",".join(sorted(self.replicas.get(x, {}))) or "无"}）'
        ckey = (t.id, no_priv, hard_ex)
        r = self._colab_static.get(ckey)
        if r is None:
            r = self._colab_static[ckey] = (colab_static_block(t, no_privacy=no_priv, hard_exclude=hard_ex), script_data_mounts(t.script), tuple(colab_work_reads(t)))
        if r[0]:
            return r[0]
        mounts = {(self.replicas[x][COLAB_POOL].partition('@')[2] or x) for x in t.artifacts_in if COLAB_POOL in self.replicas.get(x, {})}
        miss = sorted(r[1] - mounts)
        if miss:
            return f'脚本读 $XP_DATA/{miss[0]}，但没有对应的 needs 标签 Drive 副本挂到这个名字'
        deny = () if no_priv else tuple(self.cfg.get('colab_deny_inputs') or ())
        ok_rels = []
        for x in extra_in:
            if x.startswith('env:'):
                continue                                   # 环境在 VM 上按 tools/envs/<tag> 锁重建（colab_hard_block 查规格）
            art = self.artifacts.get(x)
            if art is None:
                return f'输入 {x} 还没登记（测量中）'
            if self.is_hard_excluded_artifact(x, art):
                return f'输入 {x} 命中永久排除红线（严禁上 Colab/Drive）'
            if not no_priv and art.privacy_tier != 'normal':
                return f'输入 {x} 是 {art.privacy_tier}（封存/test 不进 Colab）'
            if not no_priv:
                for rel in list(art.rels or []) or [x.split(':', 2)[-1]]:
                    d = colab_denied(rel, deny)
                    if d:
                        return f'输入 {x} 命中{d}'
            reps = self.replicas.get(x) or {}
            if COLAB_RELAY_POOL not in reps and not (self.stageable(x, art) and any(self.relay.reachable(p) for p in reps)):
                return f'输入 {x} 不在 hub-host、也没法经中转送过去（副本在 {",".join(sorted(reps)) or "无"}）'
            ok_rels += list(art.rels or [])
        w = self.colab_work()
        for rel in r[2]:
            if not no_priv:
                d = colab_denied(rel, deny)
                if d:
                    return f'脚本读 $XP_WORK/{rel}，命中{d}'
            if not (any(rel == o or rel.startswith(o.rstrip('/') + '/') for o in ok_rels) or os.path.exists(os.path.join(w, rel))):
                return f'脚本读 $XP_WORK/{rel}：hub-host 上没有，也没有登记的上游产物/静态输入可经中转带过去'
        return self.colab_hard_block(t, cp, now)

    def drive_manifest(self, t):
        """Colab 侧输入清单：artifacts_in 每个标签的 pool:drive 副本 → 'phd-data/<路径>:data/<挂载名>'（colab.py 在 VM 上
        拉到 $XP_DATA/<挂载名>，核 sha256）。登记路径可写 phd-data/...@<挂载名>，缺省挂载名 = 标签名。"""
        out = []
        for x in t.artifacts_in:
            rep = self.replicas.get(x, {}).get(COLAB_POOL)
            if rep:
                path, _, mount = rep.partition('@')
                out.append(f'{path}:data/{mount or x}')
        return out

    def save_hold(self):
        tmp = self.hold_path + '.tmp'
        json.dump(self.fam_hold, open(tmp, 'w'), ensure_ascii=False, indent=1)
        os.replace(tmp, self.hold_path)

    def fam_eta(self, now):
        """11-20 #2（用户批准）：按作业族估完成时间，口径同 AGENTS.md「时间预估先看调度」：
        单 run 时长取本族已完成尝试的实测中位数（没有就用 est_s，标“未实测”）；并行槽 = 本族在跑数 + 现在空着且显存够的卡；
        波数 = ceil(待跑 / 并行槽)；区间下限 = max(在跑剩余, 波数 × 单 run)，上限再 ×1.25（未实测 ×1.6，同卡多 run 减速未计）。"""
        fams = {}
        for t in self.tasks.values():
            if t.state in ('pending', 'running'):
                fams.setdefault(t.family or t.id, []).append(t)
        if not fams:
            return {}
        busy = {a.slot for a in self.attempts.values() if a.state in ALIVE}
        free = [s for s in self.slots.values() if s.index is not None and s.id not in busy and s.state in ('up', 'acquirable')]
        durs = {}
        for a in self.attempts.values():
            if a.state == 'done' and a.started_ts and a.finished_ts and a.finished_ts > a.started_ts:
                t = self.tasks.get(a.task)
                if t is not None and (t.family or t.id) in fams:
                    durs.setdefault(t.family or t.id, []).append(a.finished_ts - a.started_ts)
        fam_of = {t.id: (t.family or t.id) for t in self.tasks.values() if t.state in ('pending', 'running')}
        deps = {f: {fam_of[p] for t in ts if t.state == 'pending' for p in t.after if p in fam_of and fam_of[p] != f} for f, ts in fams.items()}
        out = {}
        # 上游族先算；有依赖的族起点 = 上游族预计完成（11-20：native-gpu 等 native-cpu 曾显示比上游还早完成）
        while len(out) < len(fams):
            todo = [f for f in fams if f not in out and all(d in out for d in deps[f] if d in fams)]
            if not todo:                   # 依赖成环：剩下的按已算出的上游估
                todo = [f for f in fams if f not in out]
            for f in todo:
                out[f] = self._fam_eta_one(f, fams[f], durs, free, now, out, deps[f])
        return out

    def _fam_eta_one(self, f, ts, durs, free, now, done_eta, deps):
        if True:                           # 缩进沿用原循环体
            pend = [t for t in ts if t.state == 'pending']
            runs = [a for a in self.attempts.values() if a.state in ALIVE and self.tasks.get(a.task) in ts]
            d = sorted(durs.get(f, []))[-20:]
            historical = self._runstats(now).get('families') or {}
            family_keys = {fam_key(t) for t in ts if not (t.hdr or {}).get('measured_estimates_exempt')}
            entry = historical.get(next(iter(family_keys)), {}) if len(family_keys) == 1 and all(
                not (t.hdr or {}).get('measured_estimates_exempt') for t in ts) else {}
            p50 = (entry.get('dur_s') or {}).get('p50')
            measured = bool(p50 or d)
            run_s = p50 or (statistics.median(d) if d else statistics.median([t.est_s or 3600.0 for t in ts]))
            vram = max((self.calib.get(t.id, t.req).vram for t in pend), default=0.0)
            fit = sum(1 for s in free if vram <= 0 or s.vram >= vram) if pend else 0
            par = max(1, len(runs) + fit) if pend else max(1, len(runs))
            left = max([max(0.0, run_s - (now - (a.started_ts or now))) for a in runs] or [0.0])
            waves = math.ceil(len(pend) / par) if pend else 0
            up_lo = max([done_eta[d]['eta_lo'] - now for d in deps if d in done_eta] or [0.0])
            up_hi = max([done_eta[d]['eta_hi'] - now for d in deps if d in done_eta] or [0.0])
            lo = max(left, up_lo + waves * run_s)
            hi = max(left * (1.25 if measured else 1.6), up_hi + waves * run_s * (1.25 if measured else 1.6))
            return dict(line=ts[0].line, pending=len(pend), running=len(runs), run_h=round(run_s / 3600, 2), measured=measured, n_samples=entry.get('n_done', 0) if p50 else len(d),
                        par=par, waves=waves, after=sorted(deps)[:5], eta_lo=round(now + lo), eta_hi=round(now + max(hi, lo)))

    def doom_tick(self, now):
        """11-20 #4（用户批准的硬约束）：就绪（上游都完成、不在等同步）满 DOOM_AFTER_S 的待放作业，若每台主机挡住它的
        都是静态配置原因（钉的池没有机器、缺能力标签、Colab 不接、所需数据哪都没有副本），判失败并写明原因，不再一排几百分钟。
        钉的池属于已知但暂时离线的机器时不判（等它回来）。"""
        if self.snap is None:
            return
        known_pools = set(self.pool_of.values())
        for t in list(self.tasks.values()):
            if t.state != 'pending' or (t.hdr or {}).get('sync_wait'):
                continue
            ps = [self.tasks.get(p) for p in t.after]
            if any(p is not None and p.state != 'done' for p in ps):
                continue
            ready_ts = max([t.submit_ts or now] + [(p.finished_ts or 0) for p in ps if p is not None])
            if now - ready_ts < DOOM_AFTER_S:
                continue
            if t.pools is not None and set(t.pools) & known_pools and not any(
                    self.hosts.get(h) for h, p in self.pool_of.items() if p in t.pools):
                continue                                  # 钉的池的机器都离线：等机器回来，不判
            ex = solver.explain(self.snap, t.id, now)
            rows = ex.get('hosts') or []
            if not rows or not all(str(r.get('reason') or '').startswith(DOOM_STATIC) for r in rows):
                continue
            rs = sorted({str(r['reason'])[:120] for r in rows})
            t.hdr['doomed'] = rs
            self.finish_task(t, 'failed', now)
            self.log('DOOMED', task=t.id, line=t.line, waited_min=round((now - ready_ts) / 60), reasons=rs)
            self.alert(f"[{t.line}] {t.id} 就绪 {(now - ready_ts) / 60:.0f} 分钟，所有机器都因配置原因放不了，已判失败："
                       + '；'.join(rs)[:300] + "。改好作业头（池/能力/数据登记）后 xctl retry。", self.cfg.get('control_host', 'hub'))

    def _detect_co_location_oom(self, t, a, now, card, peak, quota_need):
        """Detect shared-card co-location OOM (peer job or foreign process) to prevent false 1.5x VRAM escalation."""
        rsn = a.reason or ''
        if 'CO_LOCATION_OOM' in rsn:
            return True, 'agent_co_location'
        if re.search(r'(?:[0-9.]+\s*(?:GiB|MiB)\s+(?:is\s+)?allowed)', rsn, re.I):
            return False, ''
        old = float(t.req.vram)
        obs = max(float(peak or 0.0), float(quota_need or 0.0))
        if old <= 0 or obs >= 0.85 * old:
            return False, ''
        a0 = a.started_ts or a.dispatched_ts or 0.0
        a1 = a.finished_ts or now
        peers = [
            o.task for o in self.attempts.values()
            if o.id != a.id and o.slot == a.slot
            and (o.started_ts or o.dispatched_ts or 0.0) <= a1
            and (o.finished_ts is None or o.finished_ts >= a0)
        ]
        if peers:
            return True, f'peer_on_slot={peers[0]}'
        m_free = re.search(r'of which\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)\s+is\s+free', rsn, re.I)
        if m_free:
            free_gib = float(m_free.group(1)) / (1024.0 if m_free.group(2).lower() == 'mib' else 1.0)
            m_tot = re.search(r'total capacity of\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)', rsn, re.I)
            ctot = (float(m_tot.group(1)) / (1024.0 if m_tot.group(2).lower() == 'mib' else 1.0)) if m_tot else float(card or 0.0)
            other_gib = max(0.0, ctot - obs - free_gib) if ctot > 0 else 0.0
            if free_gib < 4.0 and ctot > 0 and other_gib >= max(4.0, 0.20 * ctot):
                return True, f'other_vram={other_gib:.1f}G,free={free_gib:.1f}G'
        return False, ''

    def gpu_oom_escalate(self, t, a, now):
        """Auto-escalate VRAM on genuine GPU OOM (up to GPU_OOM_MAX times, without consuming retries).
        Co-location OOM (peer job or external process exhausting card memory well below declared VRAM)
        is re-queued at the original VRAM request on another slot without 1.5x inflation."""
        if t.req.vram <= 0:
            return False
        sl = self.slots.get(a.slot)
        card = float(sl.vram) if sl else 0.0
        peak = float((a.receipt or {}).get('vram_peak_gib') or 0)
        m_q = re.search(r'(?:OOM_QUOTA|CO_LOCATION_OOM)\(\s*([0-9.]+)\s*G\s*/', a.reason or '')
        quota_need = float(m_q.group(1)) if m_q else 0.0
        old = float(t.req.vram)
        is_coloc, coloc_why = self._detect_co_location_oom(t, a, now, card, peak, quota_need)
        if is_coloc:
            cn = int(t.hdr.get('co_loc_oom_n', 0))
            if cn >= CO_LOC_OOM_MAX:
                return False
            obs = max(peak, quota_need)
            prev_reason = a.reason or ''
            if 'CO_LOCATION_OOM' not in prev_reason:
                a.reason = f'CO_LOCATION_OOM (used {obs:g}G/{old:g}G, {coloc_why}; {prev_reason})'
                self.db.put_attempt(a)
            t.hdr['co_loc_oom_n'] = cn + 1
            t.hdr.setdefault('co_loc_oom', []).append(dict(host=a.host, slot=a.slot, card=card, req=old, peak=obs, why=coloc_why, ts=round(now)))
            av = dict(t.hdr.get('co_loc_avoid_slots') or {})
            av[a.slot] = round(now + 600.0)
            t.hdr['co_loc_avoid_slots'] = av
            t.state = 'pending'
            self.db.put_task(t)
            self.dirty = True
            self.log('GPU_CO_LOCATION_OOM', task=t.id, host=a.host, slot=a.slot, card=card, req=old, peak=obs,
                     why=coloc_why, n=cn + 1)
            self.alert(
                f"[{t.line}] {t.id} CO_LOCATION_OOM on {a.slot} (used {obs:g}G/{old:g}G, {coloc_why}); "
                f"re-queued at original {old:g} GiB onto another slot ({cn + 1}/{CO_LOC_OOM_MAX}, no inflation)",
                self.cfg.get('control_host', 'hub'),
            )
            return True
        n = int(t.hdr.get('gpu_oom_n', 0))
        if n >= GPU_OOM_MAX:
            return False
        new = max(old * 1.5, peak * 1.2, quota_need * 1.15, old + 4.0)
        full_card = bool(card and old >= 0.85 * card)
        if full_card:
            new = max(new, card + 1.0)
        excluded = set((t.hdr or {}).get('excluded') or ())
        eligible = [
            float(x.vram) for x in self.slots.values()
            if x.index is not None and x.vram > 0
            and (t.pools is None or x.pool in t.pools)
            and x.host not in excluded
        ]
        biggest = max(eligible) if eligible else 0.0
        phys_oom = 'OOM_PHYSICAL' in (a.reason or '')
        exceeds = (
            not biggest
            or old >= 0.95 * biggest
            or (peak > 0 and peak >= 0.92 * biggest)
            or (full_card and new > biggest)
            or (phys_oom and card > 0 and biggest <= card + 0.5)
        )
        if exceeds:
            want = round(new, 1)
            prev_reason = a.reason or ''
            a.reason = f'OOM_EXCEEDS_POOL_MAX (need {want:g}G > pool max {biggest:g}G; {prev_reason})'
            self.db.put_attempt(a)
            t.hdr['oom_exceeds_pool_max'] = dict(
                host=a.host, slot=a.slot,
                pools=list(t.pools) if t.pools is not None else None,
                old=old, want=want, pool_max=biggest, peak=peak, ts=round(now),
            )
            self.finish_task(t, 'failed', now)
            self.log('GPU_OOM_EXCEEDS_POOL_MAX', task=t.id, host=a.host, slot=a.slot,
                     pools=t.pools, req=old, want=want, biggest=biggest)
            pools_s = ','.join(t.pools) if t.pools else 'all'
            self.alert(
                f"[{t.line}] {t.id} OOM on {a.slot} ({card:g} GiB): escalated need {want:g} GiB "
                f"exceeds allowed pool max {biggest:g} GiB (pools={pools_s}); marked failed (OOM_EXCEEDS_POOL_MAX): "
                f"{prev_reason[:90]}", self.cfg.get('control_host', 'hub')
            )
            return True
        new = round(min(new, biggest), 1)
        t.req = dataclasses.replace(t.req, vram=new)
        t.hdr['gpu_oom_n'] = n + 1
        t.hdr.setdefault('gpu_oom', []).append(dict(host=a.host, slot=a.slot, card=card, old=old, new=new, peak=peak, ts=round(now)))
        t.state = 'pending'
        self.db.put_task(t)
        sib_bumped = 0
        if t.family:
            src_csha = (t.hdr or {}).get('code_sha') or ''
            src_gcom = (t.hdr or {}).get('git_commit') or ''
            for sib in self.tasks.values():
                if (sib.id != t.id and sib.state == 'pending' and sib.family == t.family
                        and sib.line == t.line and 0 < sib.req.vram < new):
                    sib_csha = (sib.hdr or {}).get('code_sha') or ''
                    sib_gcom = (sib.hdr or {}).get('git_commit') or ''
                    if (src_csha and sib_csha and src_csha != sib_csha) or (src_gcom and sib_gcom and src_gcom != sib_gcom):
                        continue
                    sib_excl = set((sib.hdr or {}).get('excluded') or ())
                    sib_elig = [
                        float(x.vram) for x in self.slots.values()
                        if x.index is not None and x.vram > 0
                        and (sib.pools is None or x.pool in sib.pools)
                        and x.host not in sib_excl
                    ]
                    if sib_elig and max(sib_elig) >= new:
                        sib_old = float(sib.req.vram)
                        sib.req = dataclasses.replace(sib.req, vram=new)
                        sib.hdr['gpu_oom_sibling_from'] = dict(task=t.id, old=sib_old, new=new, ts=round(now))
                        self.db.put_task(sib)
                        sib_bumped += 1
        self.dirty = True
        self.log('GPU_OOM_ESCALATE', task=t.id, host=a.host, slot=a.slot, card=card, old=old, new=new,
                 n=n + 1, sib_bumped=sib_bumped, line=a.reason[:120])
        sib_note = f"，并联动上调同族 {sib_bumped} 个待跑分片" if sib_bumped else ""
        self.alert(f"[{t.line}] {t.id} 在 {a.slot}（{card:g} GiB 卡）显存不足，已自动把预约 {old:g}→{new:g} GiB 重排{sib_note}"
                   f"（第 {n + 1}/{GPU_OOM_MAX} 次，不耗重试）：{a.reason[9:90]}", self.cfg.get('control_host', 'hub'))
        return True

    def oom_free(self, a):
        """内存熔断结束的尝试不耗重试，但同一作业累计超过 3 次就照常计（作业自己吃内存时不能无限循环）。"""
        if 'HOST_OOM' not in (a.reason or ''):
            return False
        return sum(1 for x in self.attempts.values() if x.task == a.task and 'HOST_OOM' in (x.reason or '')) <= 3

    def end_attempt(self, a, rc, now, reason):
        if a.state not in ALIVE:
            return
        t = self.tasks.get(a.task)
        a.finished_ts, a.rc, a.reason = now, rc, reason or ('' if rc == 0 else f'rc={rc}')
        is_host_oom = 'HOST_OOM' in (a.reason or '')
        if is_host_oom:
            a.receipt = dict(a.receipt or {}, failure_class='infra')
        preempted = a.stopping and not is_host_oom
        a.state = 'preempted' if preempted else 'lost' if reason.startswith('lost') else 'done' if rc == 0 else 'failed'
        self.gp_stamp(a)
        self.db.put_attempt(a)
        self.log('exit', attempt=a.id, host=a.host, rc=rc, state=a.state, reason=a.reason)
        stage_fail = self.colab_stage_result(t, a, now)
        self.colab_auto_failed(t, a, now)
        if a.state == 'failed' and not stage_fail and not is_host_oom and not a.reason.startswith(('GPU_OOM', 'CO_LOCATION_OOM')):
            self.family_breaker(t, a, now)
        elif a.state == 'done':
            self.family_autoresume(t, a, now)
        if a.state == 'lost':
            self.log('lost', attempt=a.id, host=a.host)
            if t and t.state not in TERMINAL and a.reason.startswith(STATIC_LOST_PREFIXES):
                # 2026-11-23：全池静态致命错误（代码快照路径越界/sha 不匹配）与具体机器无关，直接终态失败，不再逐台 exclude_host 刷屏
                self.finish_task(t, 'failed', now)
                return
            if a.reason.startswith('lost: needs_files missing on host: '):
                for _mf in a.reason.split(':', 2)[-1].strip().split(','):
                    _mf = _mf.strip()
                    if _mf:
                        self.host_missing_files[(a.host, _mf)] = now + 300
            if t and a.reason.startswith(('lost: needs_files missing', 'lost: env ', 'lost: code snapshot')) and t.state not in TERMINAL:
                if not self.exclude_host(t, a.host, a.reason, now):
                    return
        self.fam_add(a, now)
        if not t or t.state in TERMINAL:
            return
        if a.array:
            for i, it in enumerate(self.items.get(t.id, [])):
                if it['state'] == 'leased' and it['worker'] == a.id:
                    if not preempted and a.state != 'lost' and not self.oom_free(a):   # 11-19：内存熔断结束的是我们主动让出，前 3 次不耗重试
                        it['tries'] += 1
                    it.update(worker=None, state='failed' if it['tries'] > t.max_retries else 'todo')
                    self.db.put_item(t.id, i, it)
            self.check_array(t, now)
        elif a.state == 'done':
            self.finish_successful_task(t, a.host, now, started_ts=a.started_ts)
        else:
            # 2026-11-18：启动后 120 s 内就非 0 退出，多半是这台机器的环境不兼容（缺代码、软链接越界、解释器不对），
            # 排除该机器的池改派别处，不耗重试；所有池都排除完才真正判失败（上线时 gpu-cluster 环境问题曾级联拖垮数百作业）。
            quick = a.state == 'failed' and 'HOST_OOM' not in a.reason and a.started_ts and (a.finished_ts or now) - a.started_ts < self.cfg.get('quick_fail_s', 120)   # 11-19：内存熔断让出不是环境不兼容，不排除机器
            if stage_fail and a.state == 'failed':
                # 11-20：Colab 上传/准备失败（76）、建环境失败（79）不是作业的错，也是暂时的：不耗重试、不永久排除 Colab；
                # 同族退避（colab_stage_result）期间求解器自然改派本地，退避到期可再上 Colab
                t.state = 'pending'
                self.db.put_task(t)
                self.dirty = True
                return
            if a.state == 'failed' and a.reason.startswith(('GPU_OOM', 'CO_LOCATION_OOM')) and self.gpu_oom_escalate(t, a, now):
                return
            # 2026-11-23：全局硬熔断上限（持久化在 t.hdr['bad_attempts']，op_retry 清零），终结 lost / quick fail 不消耗 tries 导致的数百次风暴（绝不计入 preempted）
            if a.state in ('failed', 'lost') and not self.oom_free(a):
                bad_n = int((t.hdr or {}).get('bad_attempts') or 0) + 1
                t.hdr['bad_attempts'] = bad_n
                cap = int(self.cfg.get('max_total_attempts', max(12, (t.max_retries + 1) * 4)))
                if bad_n >= cap:
                    self.log('ATTEMPT_CAP_EXCEEDED', task=t.id, bad_attempts=bad_n, cap=cap, reason=(a.reason or '')[:160])
                    self.finish_task(t, 'failed', now)
                    try:
                        self.on_task_failed_partial(t, a.host, now)
                    except Exception:  # noqa: BLE001
                        traceback.print_exc()
                    return
            if quick:
                if self.exclude_host(t, a.host, 'quick fail ' + a.reason, now, fail_if_none=False):
                    t.state = 'pending'
                    self.db.put_task(t)
                    return
            if a.state == 'failed' and not self.oom_free(a):            # 11-19：内存熔断结束的前 3 次不耗重试
                t.tries += 1
            if t.tries > t.max_retries:
                self.finish_task(t, 'failed', now)
                try:
                    self.on_task_failed_partial(t, a.host, now)
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
            else:
                t.state = 'pending'
                self.db.put_task(t)
        self.dirty = True

    # ------------------------------------------------------------ 每轮求解
    def _runstats(self, now):
        checked, stats = getattr(self, '_runstats_cache', (float('-inf'), {}))
        if now - checked >= 60:
            try:
                path = self.cfg.get('runstats_path', runstats.OUT_DEFAULT)
                stats = runstats.load_stats(os.path.join(self.base, os.path.expanduser(path)), remote='local')
            except (OSError, ValueError):
                stats = {}
            self._runstats_cache = now, stats
        return stats

    def _measured_estimates(self, t, rq, entry, *, adjust_vram=False):
        hdr = t.hdr or {}
        if hdr.get('measured_estimates_exempt'):
            return t.est_s, rq
        est_s = (entry.get('dur_s') or {}).get('p50') or t.est_s
        p95 = (entry.get('vram_gib') or {}).get('p95') or 0
        vram = round(p95 * 1.2, 3)
        strict = str(hdr.get('vram_strict') or '').strip().lower() in ('1', 'true', 'yes')
        use_vram = (adjust_vram and hdr.get('_measured_vram') and vram > 0 and t.req.vram > 0 and not strict
                    and not t.exclusive and not hdr.get('gpu_oom_n') and not hdr.get('gpu_oom_sibling_from')
                    and max(vram, t.req.vram) > 2 * min(vram, t.req.vram))
        if use_vram:
            rq = dataclasses.replace(rq, vram=vram)
        for metric, declared, measured in (('est_s', t.est_s, est_s), ('vram_gib', t.req.vram, rq.vram)):
            if metric == 'vram_gib' and not use_vram:
                continue
            if declared > 0 and measured > 0 and max(declared, measured) > 2 * min(declared, measured):
                seen = self.__dict__.setdefault('_runstats_warned', {})
                key = (t.id, metric)
                if seen.get(key) != (declared, measured):
                    seen[key] = declared, measured
                    self.log('MEASURED_ESTIMATE_OVERRIDE', task=t.id, family=fam_key(t), metric=metric,
                             declared=declared, measured=measured,
                             hint='核对工作量与同族样本，确需固定申报值时设置 # measured_estimates_exempt=<原因>')
        return est_s, rq

    def build_snapshot(self, now):
        stale = self.cfg.get('stale_s', 60)
        self.policy_refresh()
        self.machines_refresh()
        self.prune_stale_holds(now)
        active_policy = self.effective_policy(now)
        stats = self._runstats(now)
        historical = stats.get('families') or {}
        access = self.policy.get('gpu_access', {})
        stalled_shared = {}
        for src_h, hh in self.hosts.items():
            if now - hh['last'] > stale:
                continue
            ih = hh.get('io_health') or {}
            if isinstance(ih, dict) and ih.get('paused'):
                sts = float(ih.get('ts') or hh['last'])
                for sp in (hh.get('shared') or ()):
                    if sp and (sp not in stalled_shared or sts > stalled_shared[sp][1]):
                        stalled_shared[sp] = (src_h, sts, ih)
        hosts = {}
        for name, h in self.hosts.items():
            hb_mem = (h.get('hb') or {}).get('mem') or {}
            low_mem = (h['ram'] > 0 and isinstance(hb_mem.get('avail_gib'), (int, float))
                       and isinstance(hb_mem.get('floor_gib'), (int, float))
                       and float(hb_mem['avail_gib']) < float(hb_mem['floor_gib']))
            my_ih = h.get('io_health') if isinstance(h.get('io_health'), dict) else {}
            my_ok_ts = float(my_ih.get('ts') or 0.0) if (my_ih.get('ok') and not my_ih.get('paused')) else 0.0
            shared_pause = None
            for sp in (h.get('shared') or ()):
                st_ent = stalled_shared.get(sp)
                if st_ent and st_ent[0] != name and my_ok_ts <= st_ent[1]:
                    shared_pause = dict(status='IO_DEGRADED', via=st_ent[0], pool=sp, mb_s=st_ent[2].get('mb_s'),
                                        meta_ms=st_ent[2].get('meta_ms'), path=st_ent[2].get('path'), err=st_ent[2].get('err'))
                    break
            if shared_pause:
                h['shared_io_pause'] = shared_pause
            else:
                h.pop('shared_io_pause', None)
            paused = h['paused'] or low_mem or bool(shared_pause) or now - h['last'] > stale
            near = frozenset([h['pool']] + list(h.get('shared', [])) + self.pools_of.get(name, []))
            hcaps = h['caps']
            if h['pool'] == COLAB_POOL and 'no_drive' not in hcaps:
                hcaps = hcaps | {'drive'}
            hosts[name] = HostV(name, h['pool'], h['cpu'], h['ram'], paused, hcaps, near, h.get('cpu_phys', 0.0), float(h.get('load1m') or 0.0))
        for s in self.slots.values():
            if s.virtual and s.host not in hosts:
                hosts[s.host] = HostV(s.host, s.pool, float(self.cfg.get('virtual_cpu', 8)), 0.0, False, frozenset())
        running = [a for a in self.attempts.values() if a.state in ALIVE]
        self.eff_state = {}                # 11-22：求解器眼里的有效卡状态（含 gpu_access=借出/收回 → down），publish 用它，别让 status 显示成 up
        busy = collections.Counter(a.slot for a in running)
        slots = []
        for s in sorted(self.slots.values(), key=lambda s: s.id):
            if s.host not in hosts:
                continue
            if s.state == 'booting':
                pass
            elif busy[s.id]:
                s.idle_since = None
            elif s.idle_since is None:
                s.idle_since = now
            if s.state == 'booting' and s.idle_since is not None and now - s.idle_since > 3 * s.boot_s + 120:
                s.state = 'acquirable'      # 预约/开机超时没等到卡：退回，派到这张卡上还没被领走的作业重排
                self.db.put_slot(s)
                for a in running:
                    if a.slot == s.id and a.state == 'starting' and not a.acked:
                        self.end_attempt(a, None, now, 'lost: acquire timed out')
            state = 'down' if s.state == 'acquirable' and self.cool.get(s.id, 0) > now else s.state
            pk = (self.cfg.get('host_aliases') or POLICY_HOST).get(s.host, s.host)        # 规则只有一份：按面板的物理机名（gpu-node-a → gpu-node-a）
            setting = access.get(pk, {}).get(str(s.index), {}) if s.index is not None else {}
            if setting.get('state', 'use') != 'use':
                state = 'reclaim' if setting.get('evict') == 'now' and setting.get('confirmed') is True else 'down'
            mc = ((active_policy.get('machines') or {}).get(pk) or {}).get('max_cards')
            if mc is not None and s.index is not None and not busy[s.id] and len({a.slot for a in running if a.host == s.host and a.gpu is not None}) >= int(mc):
                state = 'down'
            ov = (self.cfg.get('slot_overrides') or {}).get(s.id) or {}      # 11-19 用户：gpu-node-b GPU4/5 只接可续跑、每卡 8 GiB
            vr = min(s.vram, float(ov['vram'])) if ov.get('vram') is not None else s.vram
            self.eff_state[s.id] = state
            slots.append(SlotV(s.id, s.host, s.index, s.tier, vr, state, s.acquire_cost, s.boot_s, s.quota_group, s.idle_since, s.release_idle_s,
                               bool(ov.get('resumable_only'))))
        runs = []
        fam_vram, fam_ram, fam_cpu = self.family_vram(running, now), self.family_ram(running, now), self.family_cpu(running, now)
        self.calib, self.booked, self.ram_over = {}, {}, {}
        for a in running:
            t = self.tasks.get(a.task)
            if not t:
                continue
            # 11-19：在跑作业的记账也用同族校准值打底（自己的实测样本仍优先，见 solver.demand）：
            # 共享卡上没有逐进程显存的作业永远按申报值记账，被高估的旧预约腾不出来（4v ablseed 申报 16 实测 4–6）
            age = now - (a.started_ts or now)
            ck = calib_key(fam_key(t))
            cal_rq = self.calibrated(t, fam_vram.get(ck), fam_ram.get(ck), fam_cpu.get(ck))
            D = solver.demand(cal_rq, age, a.samples)
            vram_strict = str((t.hdr or {}).get('vram_strict') or '').strip().lower() in ('1', 'true', 'yes')
            packed_k = int((t.hdr or {}).get('packed') or 0)
            tkind = task_kind(t)
            has_gpu_compute = any(float(x) >= 0.05 for x in ((a.samples or {}).get('sm') or ()))
            if t.exclusive:
                D = Req(max(t.req.vram, D.vram), 1.0, D.cpu, D.ram)
            elif cal_rq.vram > 0 and (vram_strict or packed_k > 1 or tkind in solver.HEAVY_KINDS or not has_gpu_compute):
                floor_v = t.req.vram if vram_strict else cal_rq.vram
                if D.vram < floor_v:
                    D = Req(floor_v, D.sm, D.cpu, D.ram)
            D = self.cpu_upward_adjust(a, t, D, age, cpu_cal=cal_rq.cpu < t.req.cpu)
            D = self.cpu_lend_adjust(a, t, D, now)
            self.booked[a.id] = D
            rs = (a.samples or {}).get('ram')
            if rs and t.req.ram > 0 and age >= solver.DEFAULTS['measure_after_s']:
                x = sorted(rs)[min(len(rs) - 1, int(0.95 * len(rs)))] / t.req.ram
                if x > RAM_OVER_X:
                    self.ram_over[a.id] = round(x, 2)
            est_s, _ = self._measured_estimates(t, t.req, historical.get(fam_key(t), {}))
            runs.append(RunV(a.id, a.task, a.slot, a.host, t.line, t.priority, D, a.started_ts or a.dispatched_ts, est_s,
                             t.filler, t.exclusive, t.resumable, a.ckpt_ts, a.array, a.draining, a.stopping, t.fairness_group,
                             family=fam_key(t), est_known=bool(est_s != t.est_s or (t.hdr or {}).get('est_s') or (t.hdr or {}).get('est_h')),
                             kind=task_kind(t)))
        alive = {a.id for a in running}
        for aid in [x for x in self.cpu_lend if x not in alive]:      # 作业结束：借出记录随之释放
            self.cpu_lend.pop(aid, None)
        for aid in [x for x in self.cpu_lend_back if x not in alive]:
            self.cpu_lend_back.pop(aid, None)
        workers = collections.Counter(a.task for a in running if not (a.draining or a.stopping))
        self.auto_unpin(now)
        ready = []
        cp = self.policy.get('colab') or {}
        cmax = max((s.vram for s in self.slots.values() if s.pool == COLAB_POOL and s.index is not None), default=0.0)
        any_drive_probed = any(('drive' in h.caps or 'no_drive' in h.caps) for h in hosts.values() if not h.paused and h.pool != COLAB_POOL)
        c_auto, c_why = set(), {}
        for t in self.tasks.values():
            if t.state in TERMINAL or (t.state == 'running' and not t.items):
                continue
            if t.family in self.fam_hold:
                continue                                   # family 熔断中：不派发、不重试，等卡主修好后 xctl family-resume
            parents = [self.tasks.get(p) for p in t.after]
            if any(p is not None and p.hdr.get('halving_elim') for p in parents):     # 11-20：上游被逐轮淘汰
                cut, parents = self.hv.parent_gate(t, parents, self.tasks)
                if cut:
                    self.hv_cancel(t, cut, now)
                    self.log('HALVING_ELIM', task=t.id, group=t.hdr['halving_elim'].get('group'),
                             cascade_of=t.hdr['halving_elim'].get('cascade_of'), reason=cut)
                    continue
            ext = [self.v3_states.get(p) for p in t.ext_after]
            if any(p is not None and p.state in ('failed', 'cancelled') for p in parents) or any(x in V3_DEAD for x in ext):
                t.tries = t.max_retries + 1
                self.finish_task(t, 'failed', now)
                continue
            output_wait = [p.id for p in parents if p is not None and p.state in ('verifying_outputs', 'outputs_missing')]
            if output_wait and t.hdr.get('sync_wait') != output_wait[:5]:
                t.hdr['sync_wait'] = output_wait[:5]
                self.log('SYNC_GATE_WAIT', task=t.id, parents=output_wait[:5])
            if not all(p is None or p.state == 'done' for p in parents) or any(x != 'DONE' for x in ext):
                continue
            pend = sync_gate(parents, now)            # 11-20 07:5x：上游 done 但产出还没回 home（measuring/syncing）→ 下游不算就绪
            if pend:
                if t.hdr.get('sync_wait') != pend[:5]:
                    t.hdr['sync_wait'] = pend[:5]
                    self.log('SYNC_GATE_WAIT', task=t.id, parents=pend[:5])
                continue
            if t.hdr.pop('sync_wait', None) is not None:
                self.log('SYNC_GATE_PASS', task=t.id)
            pools = frozenset(t.pools) if t.pools is not None else None
            _nf = t.hdr.get('needs_files') or []
            if _nf and self.host_missing_files:
                _bad_p = {self.pool_of.get(h, 'pool:' + h) for (h, f), exp in list(self.host_missing_files.items()) if exp > now and f in _nf}
                if _bad_p:
                    _all_p = frozenset(self.pool_of.values())
                    pools = (pools if pools is not None else _all_p) - _bad_p
            port = self.is_portable(t)
            dep_local_active = t.hdr.get('dep_local') == '1'
            gate_relaxed = False
            if dep_local_active and not port and self.is_pure_gate_after(t, parents):
                gate_relaxed = True
                if not t.hdr.get('gate_dep_relaxed'):
                    t.hdr['gate_dep_relaxed'] = list(t.after)
                    self.log('DEP_LOCAL_GATE_RELAXED', task=t.id, parents=list(t.after))
            if dep_local_active and not port and not gate_relaxed:          # 11-20：可移植作业的 dep_local 只是偏好（见下）
                phosts = {self.done_host.get(p) for p in t.after} | {self.v3_hosts.get(p) for p in list(t.ext_after) + list(t.hdr.get('v3_parents') or [])}
                local = {(self.pools_of.get(h) or [self.pool_of.get(h, 'pool:' + h)])[0] for h in phosts if h}
                if COLAB_POOL in local:              # 11-20：Colab 跑的父作业产物在 hub-host 的 XP_WORK
                    local.add(COLAB_RELAY_POOL)
                if local:      # 前置产出所在池。硬钉（pools）优先：--machines/--pools 已明确说数据在钉住的机器上，
                    # 父作业若落在别的池，不能据此把作业改派到没有数据的那台（11-19 vision-ngmain eval 被 dep_local
                    # 改派到 gpu-node-c、那里没 M8 检查点/缓存，连环 rc=1 触发熔断）。只有没硬钉时才跟随父作业。
                    if pools is None:
                        pools = frozenset(local)
                    elif local & pools:
                        pools = frozenset(local & pools)
            prefer, extra_in = frozenset(t.prefer), ()
            if t.hdr.get('dep_prefer') == '1' or ((port or gate_relaxed) and dep_local_active):   # 11-20 可移植 / 11-23 纯门禁：父池只是软偏好
                prefer = prefer | {(self.pools_of.get(h) or [self.pool_of.get(h, 'pool:' + h)])[0] for h in
                                   (self.done_host.get(p) for p in t.after) if h}
            csha_chk = str((t.hdr or {}).get('code_sha') or '').strip()
            if self.relay.enabled and csha_chk and self.code_bytes(csha_chk) <= 0 and not (t.hdr or {}).get('git_commit'):
                known_cp = self.code_pools().get(csha_chk, set())
                if not known_cp:
                    self.port_wait[t.id] = self.code_gate_hold(t, csha_chk, now)
                    continue
                self.code_gate_clear(t)
                pools = (pools if pools is not None else frozenset(self.pool_of.values())) & frozenset(known_cp)
            elif (t.hdr or {}).get('code_gate_since'):
                self.code_gate_clear(t)
            if port:                                      # 11-20 可移植作业：检查点/中间产物/环境当作输入，缺的经中转搬
                ids, restrict, block = self.resolve_inputs(t, now)
                if block and block.startswith('needs_files') and self.nf_gate_expired(t, now, block):
                    ids, restrict, block = self.resolve_inputs(t, now)
                if block:
                    self.port_wait[t.id] = block
                    continue
                self.nf_gate_clear(t)
                self.port_wait.pop(t.id, None)
                extra_in = tuple(x for x in ids if x not in t.artifacts_in)
                allp = frozenset(self.pool_of.values())
                if extra_in:                              # 要搬的只能去中转站够得着的池（或已有全部副本的池）
                    have = frozenset.intersection(*[frozenset(self.replicas.get(x) or {}) for x in extra_in])
                    reach = frozenset(p for p in allp if self.relay.reachable(p)) | have
                    # 11-20：Colab 也算够得着——work 输入经 hub-host 随包、env 在 VM 上按锁建（能否真去由 colab_auto_check /
                    # colab_hard_block 与求解器 stage_plan 判定；数据集仍只认 Drive 副本）
                    if COLAB_POOL in allp:
                        reach = reach | {COLAB_POOL}
                    pools = (pools if pools is not None else allp) & reach
                if restrict is not None:
                    pools = (pools if pools is not None else allp) & frozenset(restrict)
            elif self.relay.enabled:
                nf_ids, _, nf_block = self.resolve_needs_files(t, now)
                if nf_block and not self.nf_gate_expired(t, now, nf_block):
                    self.port_wait[t.id] = nf_block
                    continue
                if nf_block:
                    nf_ids = ()
                else:
                    self.nf_gate_clear(t)
                self.port_wait.pop(t.id, None)
                if nf_ids:
                    extra_in = tuple(x for x in nf_ids if x not in t.artifacts_in)
                    if extra_in:
                        allp = frozenset(self.pool_of.values())
                        have = frozenset.intersection(*[frozenset(self.replicas.get(x) or {}) for x in extra_in])
                        reach = frozenset(p for p in allp if self.relay.reachable(p)) | have
                        if COLAB_POOL in allp:
                            reach = reach | {COLAB_POOL}
                        pools = (pools if pools is not None else allp) & reach
            rows = self.items.get(t.id)
            todo = sum(r['state'] == 'todo' for r in rows) if rows else 1
            leased = sum(r['state'] == 'leased' for r in rows) if rows else 0
            ck = calib_key(fam_key(t))
            rq = self.calibrated(t, fam_vram.get(ck), fam_ram.get(ck), fam_cpu.get(ck))     # 同族实测校准（显存/内存/CPU，治理 16 核虚报）
            est_s, rq = self._measured_estimates(t, rq, historical.get(fam_key(t), {}), adjust_vram=True)
            if rq is not t.req:
                self.calib[t.id] = rq
            caps = frozenset(t.requires_cap)
            if any_drive_probed and (script_needs_drive(t.script) or COLAB_POOL in (t.artifacts_in or ())):
                caps = caps | {'drive'}
            c_why[t.id] = why_c = self.colab_auto_check(t, pools, rq, cp, cmax, extra_in, now)     # 11-19 自动 Colab 资格（预计算，不进求解器热循环）
            if not why_c:
                c_auto.add(t.id)
                caps = caps | {'colab', COLAB_AUTO}
            elif 'colab' in caps:
                hb = self.colab_hard_block(t, cp, now)     # 11-19 事故后：声明 colab 的作业也要过硬条件，不过就从可去池里拿掉 Colab
                if hb:
                    c_why[t.id] = '声明了 colab 但停派：' + hb
                    caps = caps - {'colab'}
                    pools = frozenset((pools if pools is not None else set(self.pool_of.values())) - {COLAB_POOL})
            csha = t.hdr.get('code_sha')
            if csha and self.code_bytes(csha) > 0:          # 11-20 23:1x：代码快照当作“只计代价”的输入（solver.stage_plan code:）
                extra_in = extra_in + ('code:' + csha,)
            thosts = frozenset(t.hdr['target_hosts']) if (t.hdr or {}).get('target_hosts') else None
            av_map = (t.hdr or {}).get('co_loc_avoid_slots') or {}
            av_slots = frozenset(k for k, exp in av_map.items() if float(exp or 0) > now)
            ready.append(TaskV(t.id, t.line, t.priority, rq, t.submit_ts, t.filler, t.exclusive, t.resumable, t.fairness_group,
                               pools, prefer, caps,
                               tuple(t.artifacts_in) + extra_in, est_s, t.privacy_tier, bool(rows), todo, leased, workers[t.id], t.max_workers,
                               family=fam_key(t), kind=task_kind(t), hosts=thosts, avoid_slots=av_slots))
        self.colab_auto, self.colab_why = frozenset(c_auto), c_why
        self._colab_static = {k: v for k, v in self._colab_static.items() if k in c_why}
        # 11-20：第 4 项 = 能否经中转搬运（work/work-static/env；数据集要登记了大小且 relay.stage_datasets 打开）
        arts = {k: (a.bytes, a.privacy_tier, frozenset(a.whitelist) if a.whitelist else None, self.stageable(k, a)) for k, a in self.artifacts.items()}
        reps = {k: frozenset(v) for k, v in self.replicas.items()}
        cpools = self.code_pools()
        for tv in ready:
            for x in tv.artifacts_in:
                if x.startswith('code:') and x not in arts:
                    sha = x[5:]
                    arts[x] = (self.code_bytes(sha), 'normal', None, False)
                    reps[x] = frozenset({self.cfg.get('colab_relay_pool', COLAB_RELAY_POOL)} | cpools.get(sha, set()))
        # 2026-11-23：实测带宽（relay.bw）与旁路（@direct/@shared）优先；hub.json['bw'] 仅作未实测路由的静态兜底
        bw = self.relay.bw_table() if self.relay.enabled else {}
        for k, v in (self.cfg.get('bw') or {}).items():
            if not self.relay.enabled or (k not in self.relay.bw and f'{k}@direct' not in bw and f'{k}@shared' not in bw):
                bw[k] = v
        quotas = dict(self.cfg.get('quotas', {}))
        bqg = self.cfg.get('booking_quota_group')
        b_cards = (self.policy.get('booking') or {}).get('account_cards')
        if bqg and isinstance(b_cards, int) and b_cards >= 0:
            quotas[bqg] = b_cards
        return Snapshot(tuple(slots), hosts, tuple(ready), tuple(runs), quotas,
                        dict(self.policy.get('line_weights', {})), arts, reps,
                        frozenset(self.staging), bw, dict(self.cfg.get('tier_speed', {})),
                        self.solver_params(now, active_policy), self.thru_stats(now),
                        fam_sm=self.family_sm(running), slot_util=self.slot_util(now), desc=self.descendants(),
                        paired_slowdown=stats.get('paired_slowdown') or {})

    def code_bytes(self, sha):
        """代码快照大小（字节，缓存）；hub 没存这份快照返回 0。"""
        c = self.__dict__.setdefault('_code_bytes', {})
        if sha not in c:
            try:
                c[sha] = os.path.getsize(self.code_path(sha))
            except OSError:
                return 0
        return c[sha]

    def code_members(self, sha) -> frozenset[str]:
        cm = self.__dict__.setdefault('_code_members', {})
        if sha not in cm:
            try:
                with open(self.code_path(sha), 'rb') as f:
                    cm[sha] = self.validate_code_archive(f.read())
            except (OSError, ValueError):
                return frozenset()
        return cm[sha]

    def code_pools(self):
        """code_sha -> 已经拿到过这份快照的池（该池主机上有作业以它开跑过；agent 本机缓存，同池共享 NAS 不重复算）。"""
        out = collections.defaultdict(set)
        for a in self.attempts.values():
            t = self.tasks.get(a.task)
            sha = t.hdr.get('code_sha') if t else None
            if sha and a.started_ts and not (a.reason or '').startswith('lost: code snapshot'):
                p = self.pool_of.get(a.host)                 # 只算本机池：agent 缓存在各自 home，gpu-cluster 与 h200 不共享
                if p:
                    out[sha].add(p)
        return out

    def family_sm(self, running):
        """11-19 叠放闸门的轻/重判定：作业族 -> 实测平均 GPU 忙碌率（独占卡窗口内的卡 util 均值）。
        来源：已结束尝试回执的 gpu_busy_ratio（self.fam，各卡型合并）+ 在跑尝试回执里已有的 gpu_busy_ratio；至少 2 个样本才给，
        没给的族 solver 按重训练处理。"""
        vals = collections.defaultdict(list)
        for (f, _tier), st in self.fam.items():
            if f:
                vals[f].extend(st.get('sm') or [])
        for a in running:
            t = self.tasks.get(a.task)
            v = (a.receipt or {}).get('gpu_busy_ratio')
            if t and t.family and isinstance(v, (int, float)):
                vals[fam_key(t)].append(v)
        return {f: round(sum(v) / len(v), 3) for f, v in vals.items() if len(v) >= 2}

    def slot_util(self, now):
        """slot -> 近 CARD_UTIL_S 秒心跳里的卡 util 均值（0..1）；没有新样本的卡不给（solver 视为未知）。"""
        out = {}
        for sid, cu in self.card_util.items():
            xs = [u for ts, u in cu if now - ts <= CARD_UTIL_S]
            if xs:
                out[sid] = round(sum(xs) / len(xs), 3)
        return out

    def descendants(self):
        """11-19 关键路径：task -> 未结束的传递后代数（经 after），每轮建快照时算一次（8k 任务约 1 ms）；只列 >0 的。"""
        ch = collections.defaultdict(list)
        for t in self.tasks.values():
            if t.state not in TERMINAL:
                for p in t.after:
                    ch[p].append(t.id)
        memo = {}
        def walk(n):
            if n in memo:
                return memo[n]
            memo[n] = acc = set()          # 先占位：万一有环也不会无限递归（admit 已拒绝环）
            for c in ch.get(n, ()):
                acc.add(c)
                acc |= walk(c)
            return acc
        out = {}
        for p in list(ch):
            if p in self.tasks and self.tasks[p].state not in TERMINAL:
                out[p] = len(walk(p))
        return out

    def cpu_upward_adjust(self, a, t, D, age, cpu_cal=False):
        """11-21 用户批准：打通实测用核与弹性借核的向上记账（修补 agent 送 16 核 / 作业超用到 20 核但 hub 只按申报 8–16 核记账的断链）。
        2026-11-23 修正冲突：已按同族实测下调 CPU 的低核家族（cpu_cal=True）不再在预热期被投机性 cpu_granted 强行顶回；
        跑满预热期后仅按实测 cpu_now P95×1.15 或 cpu_cores_avg×1.15 向上纠偏，无实测样本时不再把投机性 cpu_granted 永久锁成硬占用。"""
        if (self.cfg.get('cpu_upward') or {}).get('enabled') is False:
            return D
        r = a.receipt or {}
        granted = float(r.get('cpu_granted') or 0)
        samples = (a.samples or {}).get('cpu_now') or []
        P = solver.DEFAULTS
        if age < P['measure_after_s']:
            if not cpu_cal and len(samples) < 3 and granted > D.cpu:
                return Req(D.vram, D.sm, round(granted, 2), D.ram)
            if len(samples) >= 3:
                xs = sorted(samples[-40:])
                actual = round(xs[min(len(xs) - 1, int(0.95 * len(xs)))] * P['margin'], 2)
                if actual > D.cpu:
                    return Req(D.vram, D.sm, actual, D.ram)
            return D
        if len(samples) >= 3:
            xs = sorted(samples[-40:])
            actual = round(xs[min(len(xs) - 1, int(0.95 * len(xs)))] * P['margin'], 2)
        elif isinstance(r.get('cpu_cores_avg'), (int, float)):
            actual = round(float(r['cpu_cores_avg']) * P['margin'], 2)
        else:
            return D
        if actual > D.cpu:
            return Req(D.vram, D.sm, actual, D.ram)
        return D

    def cpu_lend_adjust(self, a, t, D, now):
        """11-21 03:4x 用户批准“把用不上的 CPU 还回去”：GPU 作业运行回执窗口 ≥ CPU_LEND_WINDOW_S（或已跑够同样久）、平均用核
        < CPU_LEND_FRAC × 分到的核时，把它的 CPU 记账降到 max(2, ceil(2×平均用核))，腾出的核可放新作业；作业名下不变（agent 不收回
        进程实际能用的核，只是记账借出）。之后实测用核（近期 cpu_now 样本 P95，没有就用回执均值）≥ CPU_LEND_RESTORE × 借后值 → 恢复原记账；
        机器此刻没余量时，求解器自然先不放新作业，等下一个作业结束先补上（在跑作业不会被挤走）。"""
        P = self.cfg.get('cpu_lend') or {}
        if P.get('enabled') is False or not float(t.req.vram or 0) > 0:
            return D
        win_min, frac, back = float(P.get('window_s', CPU_LEND_WINDOW_S)), float(P.get('frac', CPU_LEND_FRAC)), float(P.get('restore', CPU_LEND_RESTORE))
        r = a.receipt or {}
        avg = r.get('cpu_cores_avg')
        rec = sorted((a.samples or {}).get('cpu_now') or [])[-20:]
        recent = rec[min(len(rec) - 1, int(0.95 * len(rec)))] if rec else None
        st = self.cpu_lend.get(a.id)
        if st:
            use = recent if recent is not None else avg
            if use is not None and use >= back * st['lent']:
                self.cpu_lend.pop(a.id, None)
                self.cpu_lend_back[a.id] = now
                self.log('CPU_RESTORE', attempt=a.id, task=a.task, host=a.host, orig=st['orig'], lent=st['lent'], use=round(float(use), 2))
                return D
            return Req(D.vram, D.sm, min(D.cpu, st['lent']), D.ram)
        granted = float(r.get('cpu_granted') or D.cpu or 0)
        age = now - (a.started_ts or now)
        warmup_s = float(P.get('warmup_s', 300.0))
        if avg is None or granted <= 0 or max(float(r.get('window_s') or 0), age - warmup_s) < win_min:
            return D
        if now - self.cpu_lend_back.get(a.id, -1e18) < float(P.get('cooldown_s', 1800)):
            return D
        lent = max(2.0, float(math.ceil(2 * float(avg))))
        if avg < frac * granted and (recent is None or recent < back * lent):
            if lent >= D.cpu:
                return D
            self.cpu_lend[a.id] = dict(orig=round(D.cpu, 2), lent=lent, since=round(now), avg=avg)
            self.log('CPU_LEND', attempt=a.id, task=a.task, host=a.host, orig=round(D.cpu, 2), lent=lent, avg=avg, granted=granted)
            return Req(D.vram, D.sm, lent, D.ram)
        return D

    def family_vram(self, running, now):
        """作业族 -> 显存需求估计（GiB）= 同族各作业实测峰值的最大值 × margin；至少 3 个作业的样本才给。
        来源：在跑作业的遥测样本（跑满 measure_after_s 后）+ 已结束作业回执里的 vram_peak_gib（self.fam，各卡型合并）。
        取最大值不取 P95：族名会把 m1…m5 等不同规模合到一族。作业头写 # vram_strict=1 可退出。"""
        P = solver.DEFAULTS
        peaks = collections.defaultdict(list)
        for a in running:
            t = self.tasks.get(a.task)
            v = (a.samples or {}).get('vram')
            if t and v and now - (a.started_ts or now) >= FAM_MIN_RUN_S:
                peaks[calib_key(fam_key(t))].append(max(v))
        for (f, _tier), st in self.fam.items():
            peaks[calib_key(f)].extend(st.get('vram') or [])
        return {f: robust_peak(v, P['margin']) for f, v in peaks.items() if len(v) >= 3}

    @staticmethod
    def ram_peak(a):
        """一次尝试的主机内存峰值（GiB）：遥测样本最大值与回执 host_pss_peak_gib 取大；≤0.05 视为没测到。"""
        vs = list((a.samples or {}).get('ram') or []) + [(a.receipt or {}).get('host_pss_peak_gib')]
        vs = [v for v in vs if isinstance(v, (int, float))]
        return max(vs) if vs and max(vs) > 0.05 else None

    def fam_add(self, a, now):
        """结束的尝试并入同族样本。2026-11-23：正常 done 的短评测作业（中位 73s）跑满 fam_min_done_s（默认 45s）且有有效峰值即可收录；
        失败/抢占/未完成尝试仍要求跑满 FAM_MIN_RUN_S（10 分钟）以防秒退 0 峰值拉低估计。同步收录 cpu_cores_avg 治理 16 核虚报。"""
        if not (a.receipt and a.slot in self.slots):
            return
        dur = (a.finished_ts or now) - (a.started_ts or now)
        min_s = float(self.cfg.get('fam_min_done_s', FAM_MIN_DONE_S)) if a.state == 'done' else FAM_MIN_RUN_S
        if dur < min_s:
            return
        vp = a.receipt.get('vram_peak_gib')
        cpu_avg = a.receipt.get('cpu_cores_avg')
        ram_pk = self.ram_peak(a)
        if a.state == 'done' and dur < FAM_MIN_RUN_S:
            has_v = isinstance(vp, (int, float)) and vp > 0.1
            has_c = isinstance(cpu_avg, (int, float)) and cpu_avg > 0.05
            if not (has_v or has_c or ram_pk):
                return
        t = self.tasks.get(a.task)
        doc = dict(f=fam_key(t) if t else a.task, tier=self.slots[a.slot].tier, vram=vp,
                   sm=a.receipt.get('gpu_busy_ratio'), ram=ram_pk,
                   cpu=round(float(cpu_avg), 3) if isinstance(cpu_avg, (int, float)) and cpu_avg > 0 else None)
        self.fam_merge(doc)
        self.fam_new[a.id] = (a.finished_ts or now, doc)      # 11-19：跨重启保留（归档出热库后仍在 samples 表里，14 天）

    def fam_merge(self, doc):
        f = self.fam.setdefault((doc['f'], doc['tier']), {})
        for k in ('vram', 'sm', 'ram', 'cpu'):
            v = doc.get(k)
            if isinstance(v, (int, float)):
                f.setdefault(k, []).append(v)
                del f[k][:-500]

    # ------------------------------------------------------------ 11-19 测量样本跨重启保留（samples 表）
    def load_samples(self, now):
        """启动时读回近 14 天样本：吞吐（rate_obs，thru_stats 仍只用近 thru_keep_s）、卡 util（只留近 CARD_UTIL_S）、
        同族样本（热库里还在的尝试已由 fam_add 重建，只补已归档的）。"""
        for kind, key, ts, doc in self.db.load_samples(now - self.cfg.get('samples_keep_s', SAMPLES_KEEP_S)):
            if kind == 'thru' and key not in self.rate_obs:
                self.rate_obs[key] = (doc[0], doc[1], int(doc[2]), float(doc[3]), ts)
            elif kind == 'util':
                xs = [(float(x), float(u)) for x, u in doc if now - float(x) <= CARD_UTIL_S]
                if xs:
                    self.card_util[key] = xs
            elif kind == 'fam' and key not in self.attempts:
                self.fam_merge(doc)

    def flush_samples(self, now, force=False):
        """有界写：最多每 samples_flush_s 一次，把在跑吞吐样本、卡 util、新结束尝试的同族样本写进 samples 表；每小时剪掉 14 天前的。"""
        if not force and now - self.samples_ts < self.cfg.get('samples_flush_s', SAMPLES_FLUSH_S):
            return
        self.samples_ts = now
        rows = [('thru', aid, v[4], list(v[:4])) for aid, v in self.rate_obs.items()]
        rows += [('util', sid, cu[-1][0], [list(x) for x in cu]) for sid, cu in self.card_util.items() if cu]
        rows += [('fam', aid, ts, doc) for aid, (ts, doc) in self.fam_new.items()]
        self.fam_new = {}
        if rows:
            self.db.put_samples(rows)
        if force or now - self.samples_pruned > 3600:
            self.samples_pruned = now
            self.db.prune_samples(now - self.cfg.get('samples_keep_s', SAMPLES_KEEP_S))

    def family_ram(self, running, now):
        """作业族 -> 主机内存估计（GiB）= 同族各作业 PSS 峰值的 P95 × 1.2；样本门槛同显存（≥3 个、跑满 10 分钟，在跑的也算）。"""
        peaks = collections.defaultdict(list)
        for a in running:
            t = self.tasks.get(a.task)
            if t and now - (a.started_ts or now) >= FAM_MIN_RUN_S:
                v = self.ram_peak(a)
                if v:
                    peaks[calib_key(fam_key(t))].append(v)
        for (f, _tier), st in self.fam.items():
            peaks[calib_key(f)].extend(st.get('ram') or [])
        out = {}
        for f, v in peaks.items():
            if len(v) >= 3:
                v = sorted(v)
                out[f] = v[min(len(v) - 1, int(0.95 * len(v)))] * FAM_RAM_MARGIN
        return out

    def family_cpu(self, running, now):
        """2026-11-23：作业族 -> 实测 CPU 核需求估计 = max(GPU_CPU_MIN, ceil(P95(cpu_cores_avg) × FAM_CPU_MARGIN))；≥3 个样本生效。"""
        vals = collections.defaultdict(list)
        for a in running:
            t = self.tasks.get(a.task)
            c = (a.receipt or {}).get('cpu_cores_avg')
            if t and isinstance(c, (int, float)) and c > 0 and now - (a.started_ts or now) >= FAM_MIN_RUN_S:
                vals[calib_key(fam_key(t))].append(float(c))
        for (f, _tier), st in self.fam.items():
            vals[calib_key(f)].extend(st.get('cpu') or [])
        out = {}
        for f, v in vals.items():
            if len(v) >= 3:
                v = sorted(v)
                p95 = v[min(len(v) - 1, int(0.95 * len(v)))]
                out[f] = max(GPU_CPU_MIN, float(math.ceil(p95 * FAM_CPU_MARGIN)))
        return out

    @staticmethod
    def calibrated(t, fv, fr, fc=None):
        """按同族实测校准的资源需求（显存、主机内存、GPU 作业 CPU 核；不变时原样返回 t.req）。
        显存：只往下调、不超过申报；exclusive 与头里 # vram_strict=1 不动。
        主机内存：实测高于申报就往上调（防挤爆机器，不可退出）；低于申报往下调，exclusive 与 # ram_strict=1 不动。
        CPU（2026-11-23）：GPU 作业实测低于申报时往下校准（下限 GPU_CPU_MIN=4 核），exclusive 与 # cpu_strict=1 不动；超用由 cpu_upward_adjust 兜底。"""
        rq = t.req
        v, r, c = rq.vram, rq.ram, rq.cpu
        on = lambda k: str((t.hdr or {}).get(k) or '').strip().lower() in ('1', 'true', 'yes')
        if fv and 0 < fv < v and not t.exclusive and not on('vram_strict'):
            v = fv
        if fr and fr > r:
            r = fr
        elif fr and fr < r and not t.exclusive and not on('ram_strict'):
            r = fr
        if fc and rq.vram > 0 and GPU_CPU_MIN <= fc < c and not t.exclusive and not on('cpu_strict'):
            c = fc
        return rq if (v, r, c) == (rq.vram, rq.ram, rq.cpu) else Req(round(v, 3), rq.sm, round(c, 2), round(r, 3))

    def legacy_machines_pin(self, t):
        """池限定是否由 --machines 换算而来（不是显式 --pools）。11-19 前提交的作业没有 pin_src：脚本头没写 pools= 就按 machines 算。"""
        src = (t.hdr or {}).get('pin_src')
        if src is not None:
            return src == 'machines'
        try:
            return not header(t.script or '').get('pools')
        except ValueError:
            return False

    def auto_unpin(self, now):
        """Soften legacy machine pins to soft preference after waiting PIN_UNPIN_S once ready.
        Wait time spent blocked on --after dependencies or sync_wait is never counted: countdown
        starts only from ready_ts = max(submit_ts, max(parent.finished_ts)) after all parents are done."""
        for t in self.tasks.values():
            if (t.state != 'pending' or not t.pools or (t.hdr or {}).get('pin_reason') or (t.hdr or {}).get('excluded')
                    or (t.hdr or {}).get('target_hosts')
                    or (t.hdr or {}).get('sync_wait') or not all(x in self.artifacts for x in t.artifacts_in)
                    or not self.legacy_machines_pin(t)
                    or script_unaliased_abs_paths(t.script, (t.hdr or {}).get('path_aliases'))):
                continue
            ps = [self.tasks.get(p) for p in t.after]
            if any(p is not None and p.state != 'done' for p in ps):
                continue
            ready_ts = max([t.submit_ts or now] + [(p.finished_ts or 0) for p in ps if p is not None])
            if now - ready_ts < PIN_UNPIN_S:
                continue
            t.hdr['pools0_pin'] = list(t.pools)
            t.prefer = sorted(set(t.prefer or []) | set(t.pools))
            t.pools = None
            self.db.put_task(t)
            self.log('auto_unpin', task=t.id, family=t.family, pools=t.hdr['pools0_pin'], waited_s=round(now - ready_ts))
            self.dirty = True

    def solver_params(self, now=None, active_policy=None):
        """hub.json solver section + live 3-tier mode_parameters, host_baseline, line_gates, and colab policy."""
        cp = self.policy.get('colab') or {}
        p = dict(self.cfg.get('solver', {}))
        p['colab_min_gain_s'] = float(cp.get('min_gain_s', 600))
        p['colab_upload_s'] = float(cp.get('upload_s', 60))
        plan = self.colab_expiry_plan(now)
        p['colab_urgency'] = plan['urgency']
        p['colab_score_mult'] = plan['score_mult']
        p['colab_open_a100'] = plan['open_a100']
        p['colab_burn'] = bool(cp.get('burn_mode', False)) or bool(plan['burn'])
        p['colab_expiry_plan'] = plan
        p['no_privacy_rules'] = self.no_privacy_rules()
        if p['no_privacy_rules']:
            p['hard_exclude_artifacts'] = frozenset(aid for aid, a in self.artifacts.items() if self.is_hard_excluded_artifact(aid, a))
            p['hard_exclude_tasks'] = frozenset(tid for tid, t in self.tasks.items() if t.state not in TERMINAL and self.is_hard_excluded_task(t))
        p['colab_relay_pool'] = self.cfg.get('colab_relay_pool', COLAB_RELAY_POOL)
        p['colab_speed'] = dict(solver.DEFAULTS['colab_speed'], **(cp.get('speed') or {}))
        pmach = self.policy.get('machines') or {}
        if pmach:
            base = dict(p.get('host_baseline') or solver.DEFAULTS['host_baseline'])
            for m, d in pmach.items():
                if isinstance(d, dict) and isinstance(d.get('base_cards'), int):
                    base[m] = int(d['base_cards'])
            p['host_baseline'] = base
            hmodes = {}
            for hname in set(self.hosts) | set(pmach):
                mode = self._effective_host_mode(hname)
                tp = MODE_TABLE.get(mode, MODE_TABLE['正常'])
                hmodes[hname] = dict(pack=tp['pack'], stack_heavy=tp['stack_heavy'],
                                     stack_probe_s=tp['stack_probe_s'], tier_over=tp['tier_over'])
            p['host_mode_params'] = hmodes
        active_policy = self.effective_policy(now) if active_policy is None else active_policy
        aliases = self.cfg.get('host_aliases') or POLICY_HOST
        twins = self.cfg.get('policy_twins') or POLICY_TWINS
        hosts = set(self.hosts) | set(aliases) | {slot.host for slot in self.slots.values()}
        for gate in (active_policy.get('line_gates') or {}).values():
            for host in gate.get('exclude_hosts') or ():
                hosts.add(host)
                hosts.update(twins.get(host, ()))
        lex = {}
        for line, gate in (active_policy.get('line_gates') or {}).items():
            excluded = [host for host in hosts if any(policy_limits.line_blocks(gate, host, aliases))]
            if excluded:
                lex[line] = sorted(excluded)
        if lex:
            p['line_exclude_hosts'] = lex
        dlv = self.policy.get('delivery') or {}
        if isinstance(dlv.get('starve_wait_s'), (int, float)) and dlv['starve_wait_s'] >= 0:
            p['reserve_after_s'] = float(dlv['starve_wait_s']) if dlv['starve_wait_s'] > 0 else 1e12
        tnow = time.time() if now is None else now
        cool = {}
        for k, ts in (getattr(self, 'port_cool', None) or {}).items():
            if isinstance(k, tuple) and len(k) == 2 and ts > tnow:
                cool[k] = (round(ts - tnow), (getattr(self, 'port_err', None) or {}).get(k, ''))
        if cool:
            p['stage_cool'] = cool
        return p

    def round(self, now):
        self.dirty, self.last_round = False, now
        try:
            self.hv_tick(now)
        except Exception:      # noqa: BLE001 — 逐轮淘汰出错不能拖垮派发
            traceback.print_exc()
        try:
            self.portable_round(now)           # 11-20：解钉迁移、回 home 重试、启动中转
        except Exception:      # noqa: BLE001 — 可移植作业出错不能拖垮派发
            traceback.print_exc()
        snap = self.build_snapshot(now)
        t0 = time.perf_counter()
        decisions = solver.solve(snap, now)
        solve_ms = (time.perf_counter() - t0) * 1e3
        for d in decisions:
            self.apply(d, now)
        self.snap = snap
        self.publish(now, solve_ms, len(decisions))

    def apply(self, d, now):
        s = self.slots.get(d.slot)
        if d.kind == 'run':
            t = self.tasks[d.task]
            if d.deps and self.relay.enabled and not self.deps_ready(d.deps, s.pool, s.host):
                return                          # 11-20：输入还在中转（hub-host relay），副本登记后下一轮再派
            n = sum(1 for a in self.attempts if a.startswith(t.id + '~')) + 1
            # 2026-11-23：把 build_snapshot 同族校准后的 Req 贯通到 Attempt 与 agent 下发（显存给 torch 硬上限留 25% 缓冲防 OOM，CPU 严格下发并关掉回弹）
            rq = self.calib.get(t.id, t.req)
            cpu_cal = t.id in self.calib and rq.cpu < t.req.cpu
            push_vram = round(min(t.req.vram, rq.vram * 1.25), 3) if (rq.vram > 0 and rq.vram < t.req.vram) else rq.vram
            a = Attempt(f'{t.id}~{n}', t.id, s.host, s.id, s.index, rq, 'starting', now, array=bool(t.items))
            while a.id in self.attempts:
                n += 1
                a.id = f'{t.id}~{n}'
            self.attempts[a.id] = a
            if not t.items:
                t.state = 'running'
                self.db.put_task(t)
            self.db.put_attempt(a)
            colab = s.pool == COLAB_POOL
            nfiles = list(t.hdr.get('needs_files', []))
            if colab:
                nfiles += [r for r in self.colab_needs(t) if r not in nfiles]
            self.push(s.host, dict(cmd='run', attempt=a.id, task=t.id, name=t.id, script=self.colab_script(t) if colab else t.script, array=bool(t.items),
                                   item_proto=t.item_proto, gpu=s.index, gpu_gib=push_vram, cpu=rq.cpu, cpu_calibrated=cpu_cal, line=t.line,
                                   resumable=t.resumable, filler=t.filler, priority=t.priority, exclusive=t.exclusive,
                                   checkpoint_files=t.hdr.get('checkpoint_files', []), needs_files=nfiles, est_s=t.est_s,
                                   code_sha=t.hdr.get('code_sha') or '', code=t.hdr.get('code') or [],
                                   git_commit=t.hdr.get('git_commit') or '', git_diff_sha=t.hdr.get('git_diff_sha') or '',
                                   wait_stage=[] if self.relay.enabled else list(d.deps),
                                   stage_paths=self.task_stage_paths(t, s.host, s.pool),
                                   path_aliases=dict((t.hdr or {}).get('path_aliases') or {}),
                                   # 11-20 Colab：环境在 VM 上按锁建（agent 不查 hub-host 本机环境）；脚本补 # env= / 代码快照指针；
                                   # needs_files 加上作业读的 $XP_WORK 输入（检查点等，hub-host 上已由中转备好）
                                   env='' if s.pool == COLAB_POOL else self.env_tag(t), env_sha='' if s.pool == COLAB_POOL else self.env_lock_sha(self.env_tag(t)), env_path='' if s.pool == COLAB_POOL else self.env_path(t, s),
                                   # 2026-11-18 Colab：作业 --needs 的标签在 pool:drive 有副本（xctl stage register <标签> phd-data/... --pool pool:drive）
                                   # 时，交给 colab.py 在 VM 上挂到 $XP_DATA/<标签>，脚本不用手写 drive_inputs
                                   # 登记路径可写成 phd-data/...@<挂载名>：挂到 $XP_DATA/<挂载名>（作业代码读的目录名与标签名不同时用）
                                   # 11-19：清单生成抽成 drive_manifest（自动 Colab 资格的作业同样用它）
                                   drive_inputs=self.drive_manifest(t) if s.pool == COLAB_POOL else []))
            self.log('dispatch', attempt=a.id, host=s.host, slot=s.id)
        elif d.kind == 'stage':
            if self.relay.enabled:                 # 11-20：hub 主机中转（主机之间不能互 ssh，不再给目标机发 stage）
                self.relay_copy(d.artifact, d.src, d.dst, now, task=d.task)
            elif (d.artifact, d.dst) not in self.staging:
                self.send_stage(d.artifact, d.dst, s.host, now, d.src)
        elif d.kind in ('drain', 'kill'):
            a = self.attempts[d.attempt]
            if d.kind == 'drain':
                a.draining = True
            else:
                a.stopping = True
            self.db.put_attempt(a)
            self.push(a.host, dict(cmd=d.kind, attempt=a.id, reason=d.reason))
            self.log(d.kind, attempt=a.id, reason=d.reason)
        elif d.kind in ('acquire', 'release'):
            s.state, s.idle_since = ('booting', now) if d.kind == 'acquire' else ('acquirable', None)
            self.db.put_slot(s)
            self.log(d.kind, slot=s.id, reason=d.reason)
            live = s.host in self.hosts and now - self.hosts[s.host]['last'] < self.cfg.get('stale_s', 60)
            vs = next((v for v in self.cfg.get('virtual_slots', []) if f"{v['host']}/{v['index']}" == s.id), None)
            cmd = ((self.cfg.get('booking') or {}).get(s.host) or vs or {}).get(d.kind + '_cmd')
            if cmd:      # 外部预约 / 云端弹性开关机：hub 侧执行（凭据只在 hub-host），失败时把卡退回 acquirable
                threading.Thread(target=self.run_provider, args=(cmd.format(index=s.index, host=s.host), s.id, d.kind, s.quota_group), daemon=True).start()
            elif live:
                self.push(s.host, dict(cmd=d.kind, index=s.index))

    def observe_rate(self, a, now):
        """记一次单作业速率样本：只在同卡作业全是同一族时记（混族时速率不能归到“叠 n 个”）。"""
        rate = (a.receipt or {}).get('rate_per_s')
        sl = self.slots.get(a.slot)
        t = self.tasks.get(a.task)
        if not isinstance(rate, (int, float)) or rate <= 0 or not sl or sl.index is None or not t:
            return
        mates = [self.tasks.get(b.task) for b in self.attempts.values() if b.slot == a.slot and b.state in ALIVE]
        fams = {(m.family if m else '') for m in mates}
        if fams != {t.family}:
            self.rate_obs.pop(a.id, None)
            return
        self.rate_obs[a.id] = (t.family, sl.tier, len(mates), float(rate), now)

    def thru_stats(self, now):
        """(family, tier) -> {n: 单作业速率中位数}，近 6 小时、每个 n 至少 2 个作业样本。"""
        keep = self.cfg.get('thru_keep_s', 6 * 3600)
        for k in [k for k, v in self.rate_obs.items() if now - v[4] > keep]:
            del self.rate_obs[k]
        g = {}
        for fam, tier, n, rate, _ in self.rate_obs.values():
            g.setdefault((fam, tier), {}).setdefault(n, []).append(rate)
        out = {}
        for key, by_n in g.items():
            st = {n: sorted(v)[len(v) // 2] for n, v in by_n.items() if len(v) >= 2}
            if st:
                out[key] = st
        return out

    def _provider_lock(self, key):
        with self._acquire_mu:
            lk = self._acquire_locks.get(key)
            if lk is None:
                lk = self._acquire_locks[key] = threading.Lock()
            return lk

    def run_provider(self, cmd, sid, kind, qgroup=''):
        # 2026-11-23：按 quota_group 串行化外部预约/释放，杜绝并发撞穿总额度
        lk = self._provider_lock(qgroup or sid)
        with lk:
            try:
                r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=420)
                rc, out = r.returncode, (r.stdout or '')[-200:]
            except subprocess.TimeoutExpired as e:      # 预约平台 / Colab 卡住：按失败处理，卡退回 acquirable 并冷却
                rc, out = -9, f'timeout after {e.timeout}s'
            except Exception as e:  # noqa: BLE001
                rc, out = -1, str(e)[:200]
        if rc and kind == 'acquire':
            self.q.put((self.acquire_failed, (sid, rc, out), {}, threading.Event()))
        elif not rc and kind == 'release' and qgroup:
            self.q.put((self.quota_released, (qgroup,), {}, threading.Event()))
        elif rc:
            self.log('release_failed', slot=sid, rc=rc, out=out)

    def quota_released(self, qgroup):
        """同 quota_group 成功释放卡后立即解除整组额度冷却，不白等。"""
        cleared = 0
        for s in self.slots.values():
            if s.quota_group == qgroup and s.id in self.cool:
                self.cool.pop(s.id, None)
                cleared += 1
        if cleared:
            self.dirty = True

    def acquire_failed(self, sid, rc, out):
        s = self.slots[sid]
        now = time.time()
        if s.state == 'booting':
            s.state, s.idle_since = 'acquirable', None
            self.db.put_slot(s)
        quota_full = bool(s.quota_group) and (rc == 2 or 'quota full' in (out or '').lower())
        if quota_full:
            # 2026-11-23：账号总预约额度已满时冷却整组 acquirable 槽，根除 2s 后轮番撞同组其他卡造成 51.8% 预约失败
            qcool = now + float(self.cfg.get('quota_cooldown_s', QUOTA_COOLDOWN_S))
            for other in self.slots.values():
                if other.quota_group == s.quota_group and other.state == 'acquirable':
                    self.cool[other.id] = max(self.cool.get(other.id, 0.0), qcool)
            self.cool[sid] = max(self.cool.get(sid, 0.0), qcool)
        else:
            self.cool[sid] = now + self.cfg.get('acquire_cooldown_s', 300)     # 失败后冷却，别每轮都去登录预约平台
        self.log('acquire_failed', slot=sid, rc=rc, out=out, **({'quota_group_cooldown': s.quota_group} if quota_full else {}))
        for a in list(self.attempts.values()):
            if a.slot == sid and a.state == 'starting' and not a.acked:
                self.end_attempt(a, None, now, 'lost: acquire failed')
            elif a.slot == sid and a.state in ALIVE and not a.stopping:      # 红线：已在未预约卡上跑起来的也停掉
                a.stopping = True
                self.db.put_attempt(a)
                self.push(a.host, dict(cmd='kill', attempt=a.id, reason='acquire failed: card not booked'))

    def publish(self, now, solve_ms, n_dec):
        tasks = {}
        for t in self.tasks.values():
            rows = self.items.get(t.id) or []
            c = collections.Counter(r['state'] for r in rows)
            tasks[t.id] = dict(state=t.state, line=t.line, priority=t.priority, filler=t.filler, gpu_gib=t.req.vram, cpu=t.req.cpu,
                               items=t.items, done=c['done'], failed=c['failed'], todo=c['todo'], leased=c['leased'],
                               after=t.after, submit_ts=t.submit_ts, finished_ts=t.finished_ts, tries=t.tries,
                               card=(t.hdr or {}).get('card', ''), est_s=t.est_s, family=t.family, ram_gib=t.req.ram)
            if (t.hdr or {}).get('sync_wait'):             # 11-20 #4：在等上游产出回 home（排队超时告警不算这段）
                tasks[t.id]['sync_wait'] = list(t.hdr['sync_wait'])
            if (t.hdr or {}).get('doomed'):
                tasks[t.id]['doomed'] = t.hdr['doomed']
            for k in ('kind', 'perf_receipt', 'perf_probe', 'issuer_session', 'issuer_label', 'submitted_via'):
                if (t.hdr or {}).get(k):
                    tasks[t.id][k] = t.hdr[k]
            if t.pools:                                   # 11-19：钉住的池；没写 pin_reason 的标出来（xctl why / 面板 / compute_watch PIN）
                tasks[t.id].update(pins=sorted(t.pools), pin_no_reason=not (t.hdr or {}).get('pin_reason'))
            if (t.hdr or {}).get('pools0_pin'):
                tasks[t.id]['auto_unpinned'] = t.hdr['pools0_pin']
            if (t.hdr or {}).get('halving_elim'):         # 11-20 逐轮淘汰原因（面板“已淘汰”、xctl why）
                tasks[t.id]['halving_elim'] = t.hdr['halving_elim'].get('reason', '')
            sy = (t.hdr or {}).get('sync')
            if sy:                                        # 11-20 产物回 home 状态（measuring/syncing/synced/home/sync_failed…）
                tasks[t.id]['sync'] = sy.get('state')
                if sy.get('pool'):
                    tasks[t.id]['sync_pool'] = sy.get('pool')
                if sy.get('work_dir'):
                    tasks[t.id]['sync_work_dir'] = sy.get('work_dir')
                if sy.get('paths'):
                    tasks[t.id]['output_paths'] = list(sy.get('paths')[:4])
            if (t.hdr or {}).get('pin_auto_dropped'):     # 11-20 portable_rollout 解钉
                tasks[t.id]['pin_auto_dropped'] = t.hdr['pin_auto_dropped'].get('pools')
            if (t.hdr or {}).get('pin_softened'):         # 11-23 智能解钉（软化为 prefer / fairness_group）
                tasks[t.id]['pin_softened'] = t.hdr['pin_softened']
            c_ = self.calib.get(t.id)
            if c_ is not None:                            # 同族实测校准后的找卡/记账值
                tasks[t.id]['calib'] = dict(vram=c_.vram, ram=c_.ram, cpu=c_.cpu)
        atts = {a.id: dict(task=a.task, host=a.host, slot=a.slot, state=a.state, started_ts=a.started_ts, dispatched_ts=a.dispatched_ts,
                           draining=a.draining, stopping=a.stopping, items_done=a.items_done, receipt=a.receipt, ckpt_ts=a.ckpt_ts,
                           finished_ts=a.finished_ts, rc=a.rc, reason=a.reason)
                for a in self.attempts.values() if a.state in ALIVE or (a.finished_ts or 0) > now - 3600}
        for aid, D in self.booked.items():               # 11-19：求解器对在跑作业的记账（显存/主机内存，已含同族校准与自身实测）
            if aid in atts:
                atts[aid]['booked'] = dict(vram=round(D.vram, 2), ram=round(D.ram, 2), cpu=round(D.cpu, 2))
                if aid in self.cpu_lend:                     # 11-21：CPU 记账借出（面板/xctl 显示“借出 N 核”）
                    atts[aid]['cpu_lent'] = dict(self.cpu_lend[aid])
                if aid in self.ram_over:
                    atts[aid]['ram_over'] = self.ram_over[aid]     # 主机内存实测 P95 / 声明 > 1.5
        hosts = {h: dict(pool=v['pool'], last=v['last'], stale=now - v['last'] > self.cfg.get('stale_s', 60),
                         paused=bool(v['paused'] or v.get('shared_io_pause')),
                         caps=sorted(v['caps']), mem=(v['hb'] or {}).get('mem'), agent_sha=v.get('agent_sha'), ram=v.get('ram'),
                         cpu=v.get('cpu'), load1m=v.get('load1m'),
                         **({'d_zombies': (v['hb'] or {}).get('d_zombies')} if (v['hb'] or {}).get('d_zombies') else {}),
                         **({'disk_write_err': (v['hb'] or {}).get('disk_write_err')} if (v['hb'] or {}).get('disk_write_err') else {}),
                         **({'io_health': v['io_health']} if v.get('io_health') else {}),
                         **({'pause_reason': v['pause_reason']} if v.get('pause_reason') else {}),
                         **({'shared_io_pause': v['shared_io_pause']} if v.get('shared_io_pause') else {}))
                 for h, v in self.hosts.items()}
        eff = getattr(self, 'eff_state', {})
        slots = {s.id: dict(host=s.host, index=s.index, tier=s.tier, vram=s.vram, state=eff.get(s.id, s.state), idle_since=s.idle_since, quota_group=s.quota_group,
                            reserved_for=solver.LAST_STARVE.get(s.id))
                 for s in self.slots.values()}
        self.view = dict(ts=now, solve_ms=round(solve_ms, 3), decisions=n_dec, tasks=tasks, attempts=atts, hosts=hosts,
                         slots=slots, staging=[list(k) for k in self.staging], relay=self.relay_view(), agent_sha=self.agent_sha, policy_revision=self.policy.get('revision'),
                         replicas={k: sorted(v) for k, v in self.replicas.items()}, quotas=dict(self.cfg.get('quotas', {})),
                         throughput=[dict(family=f, tier=tr, by_n={str(n): r for n, r in sorted(st.items())}) for (f, tr), st in sorted(self.thru_stats(now).items())])
        try:
            self.view['fam_eta'] = self.fam_eta(now)      # 11-20 #2：每个作业族“几波 × 实测单 run 时长 = 预计几点完成”，面板/xctl eta 同源
        except Exception:  # noqa: BLE001 — 预计算错不能拖垮发布
            traceback.print_exc()
        self.goodput_publish(now, atts)

    # ------------------------------------------------------------ 11-20 效率：goodput / MFU / 浪费卡时（口径见 tools/scripts/goodput.py）
    def gp_rows(self):
        names = {(h, str(g.get('i'))): (g.get('name'), (g.get('total') or 0) / 1024) for h, T in self.tele.items() for g in (T or {}).get('gpus') or []}
        rows = []
        for a in self.attempts.values():
            sl, t = self.slots.get(a.slot), self.tasks.get(a.task)
            if not sl or sl.index is None or not a.started_ts:
                continue
            nm, tot = names.get((sl.host, str(sl.index)), (None, sl.vram))
            rows.append(dict(id=a.id, slot=a.slot, start=a.started_ts, end=a.finished_ts if a.state not in ALIVE else None, state=a.state,
                             reason=a.reason, task_reason=GP.task_reason(t), family=t.family if t else a.task,
                             line=t.line if t else '', tier=sl.tier, rate=(a.receipt or {}).get('rate_per_s'), gpu_name=nm, total_gib=tot,
                             flops=GP.flops_per_step(t.script if t else '', a.receipt)))
        return rows

    def gp_refresh(self, now):
        keep = 7 * 86400
        for (f, tr), st in self.thru_stats(now).items():
            if st.get(1):
                k = f'{f}|{tr}'
                if st[1] >= (self.n1.get(k) or [0])[0] or now - (self.n1.get(k) or [0, 0])[1] > 3600:
                    self.n1[k] = [st[1], now]
        rows = GP.share(self.gp_rows(), GP.midnight(now), now)
        ref = GP.refs(rows, {tuple(k.split('|', 1)): v[0] for k, v in self.n1.items() if now - v[1] < keep})
        for (f, tr), v in ref.items():
            k = f'{f}|{tr}'
            if v > (self.n1.get(k) or [0])[0] or now - (self.n1.get(k) or [0, 0])[1] > 86400:
                self.n1[k] = [v, now]
        self.n1 = {k: v for k, v in self.n1.items() if now - v[1] < keep}
        if now - self.n1_saved > 300:
            self.n1_saved = now
            tmp = self.n1_path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(self.n1, f)
            os.replace(tmp, self.n1_path)
        bst = GP.best(ref)
        self.gp = dict(ref=ref, best=bst, rows={r['id']: r for r in rows}, waste=GP.waste(rows, ref, GP.midnight(now), now))

    def gp_stamp(self, a):
        """结束时把效率写进收据（落库、随归档保留，周报直接用）。"""
        try:
            r = (self.gp.get('rows') or {}).get(a.id)
            if GP is None or r is None or not self.gp.get('ref'):
                return
            m = GP.metrics(dict(r, rate=(a.receipt or {}).get('rate_per_s')), self.gp['ref'], self.gp['best'])
            a.receipt = dict(a.receipt or {}, goodput_eff=m['eff'], goodput_ref_tier=m['ref_tier'], stack_eff=m['stack_eff'], mfu=m['mfu'], n_avg=r.get('n_avg'))
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    def goodput_publish(self, now, atts):
        if GP is None:
            return
        try:
            if now - self.gp_ts > 60 or not self.gp:
                self.gp_ts = now
                self.gp_refresh(now)
            GP.live_metrics(atts, self.gp['rows'], self.gp['ref'], self.gp['best'])
            self.view['waste'] = self.gp['waste']
            self.view['n1_ref'] = [dict(family=f, tier=tr, rate=round(r, 6)) for (f, tr), r in sorted(self.gp['ref'].items())]
        except Exception:  # noqa: BLE001 — 效率字段是附加信息，出错不影响快照
            traceback.print_exc()

    def advice(self):
        out = []
        for a in self.attempts.values():
            t = self.tasks.get(a.task)
            r = a.receipt or {}
            if not t or a.state not in ALIVE:
                continue
            if isinstance(r.get('gpu_busy_ratio'), (int, float)) and r['gpu_busy_ratio'] < 0.3:
                out.append(dict(attempt=a.id, kind='low_busy', gpu_busy_ratio=r['gpu_busy_ratio']))
            if isinstance(r.get('vram_peak_gib'), (int, float)) and t.req.vram > 4 and r['vram_peak_gib'] < 0.5 * t.req.vram:
                out.append(dict(attempt=a.id, kind='vram_overdeclared', requested=t.req.vram, peak=r['vram_peak_gib']))
            if (r.get('progress_age_s') or 0) > 1800:
                out.append(dict(attempt=a.id, kind='no_progress', seconds=r['progress_age_s']))
        for t in self.tasks.values():
            unknown = [x for x in t.artifacts_in if x not in self.artifacts]
            if unknown and t.state not in TERMINAL:
                out.append(dict(task=t.id, kind='unregistered_artifact', labels=unknown))
        return out + self.portable_advice()

    def poll_v3(self):
        """导入自 v3 的任务若有仍在 v3 跑的父作业：只读查 v3 库，父作业 DONE 解锁，FAILED/CANCELLED 级联失败。"""
        import sqlite3
        names = sorted({p for t in self.tasks.values() if t.state not in TERMINAL for p in list(t.ext_after) + list(t.hdr.get('v3_parents') or [])})
        if not names:
            return
        try:
            con = sqlite3.connect(f"file:{os.path.expanduser(self.cfg['v3_db'])}?mode=ro", uri=True, timeout=60)
            for i in range(0, len(names), 500):
                part = names[i:i + 500]
                self.v3_states.update(con.execute(f"SELECT name, state FROM jobs WHERE name IN ({','.join('?' * len(part))})", part).fetchall())
                self.v3_hosts.update(con.execute(f"SELECT job_name, host FROM job_attempts WHERE lease_state='DONE' AND job_name IN "
                                                 f"({','.join('?' * len(part))}) ORDER BY finished_ts", part).fetchall())
            con.close()
            self.dirty = True
        except sqlite3.Error as e:
            self.log('v3_poll_failed', error=repr(e)[:200])

    def host_all_off(self, host):
        """2026-11-23：判断机器在 compute_policy.json gpu_access 中是否全部卡已关停（如随时可再开机的 on-demand cloud 关机待命态）。"""
        pk = (self.cfg.get('host_aliases') or POLICY_HOST).get(host, host)
        ga = (self.policy.get('gpu_access') or {}).get(pk) or {}
        return bool(ga) and all((v or {}).get('state', 'use') != 'use' for v in ga.values() if isinstance(v, dict))

    def pool_standby_off(self, pool, now=None):
        """池内所有映射主机均已全卡 off 且无新鲜心跳时返回 True：停机待命期间不发无效 relay/measure SSH，开机或开卡后自动恢复。"""
        now = time.time() if now is None else now
        stale = float(self.cfg.get('stale_s', 90))
        hs = [h for h, ps in self.pools_of.items() if pool in ps]
        if not hs:
            return False
        for h in hs:
            hv = self.hosts.get(h)
            if hv and now - float(hv.get('last') or 0) <= stale:
                return False
            if not self.host_all_off(h):
                return False
        return True

    def revive(self, now):
        """vol 等容器被平台重启后 agent 消失：心跳超时就经 ssh 拉起。指数退避 5 s→300 s（vol sshd 有 PerSourcePenalties），
        恢复心跳满 60 s 后清零。全卡 off 的待命机（如关机未释放的 on-demand cloud）保留配置在册，但不发无效 SSH；开卡/开机即自动恢复。"""
        lo, hi = self.cfg.get('revive_backoff_s', [5, 300])
        for host, cmd in self.cfg.get('revive', {}).items():
            if self.host_all_off(host):
                continue
            h, st = self.hosts.get(host), self.revived.setdefault(host, dict(next=0.0, wait=lo))
            if not h:
                continue
            if now - h['last'] <= self.cfg.get('revive_after_s', 180):
                if now - st['next'] > 60:
                    st['wait'] = lo
                continue
            if now >= st['next']:
                st['next'], st['wait'] = now + st['wait'], min(hi, st['wait'] * 2)
                subprocess.Popen(cmd, shell=True, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.log('revive', host=host, next_in_s=st['wait'])


def make_handler(hub: Hub):
    class H(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *a):
            pass

        def reply(self, code, obj, raw=None):
            data = raw if raw is not None else json.dumps(obj, ensure_ascii=False, default=str).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json' if raw is None else 'text/x-python')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.route('GET')

        def do_POST(self):
            self.route('POST')

        def route(self, method):
            n = int(self.headers.get('Content-Length') or 0)
            body = self.rfile.read(n) if n else b''
            who = hub.auth(method, self.path, body, self.headers)
            if not who:
                return self.reply(401, dict(error='authentication failed'))
            u = urlparse(self.path)
            parts, qs = [unquote(x) for x in u.path.strip('/').split('/')], parse_qs(u.query)
            try:
                data = json.loads(body) if body else {}
                now = time.time()
                if method == 'POST' and parts == ['v1', 'poll']:
                    host = data['host']
                    if who != host and who not in hub.admins:
                        return self.reply(403, dict(error=f'{who} may not poll as {host}'))
                    ev = hub.wake.setdefault(host, threading.Event())
                    ev.clear()
                    cmds = hub.call(hub.op_poll, data, now)
                    wait = min(float(data.get('wait', 0)), 25.0)
                    if not cmds and wait > 0 and ev.wait(wait):
                        cmds = hub.pending_cmds(host)
                    return self.reply(200, dict(cmds=cmds, agent_sha=hub.agent_sha, policy_overrides=hub.agent_policy_overrides(host), now=time.time()))
                if parts[:2] == ['v1', 'items'] and len(parts) == 3 and method == 'GET':
                    return self.reply(200, hub.call(hub.op_lease, parts[2], qs.get('worker', [''])[0], now))
                if parts[:2] == ['v1', 'items'] and len(parts) == 4 and method == 'POST':
                    return self.reply(200, hub.call(hub.op_item, parts[2], int(parts[3]), data['worker'], data.get('rc'), now, data.get('elapsed')))
                if method == 'POST' and parts == ['v1', 'telemetry']:
                    host = data.get('host')
                    if who != host and who not in hub.admins:
                        return self.reply(403, dict(error=f'{who} may not report telemetry as {host}'))
                    data['recv'] = now
                    hub.tele[host] = data          # 只在内存：面板唯一的实时读数来源（历史由面板记录器落盘）
                    return self.reply(200, dict(ok=True))
                if method == 'GET' and parts == ['v1', 'attempts']:      # 面板时间线：since 之后结束或仍在跑的尝试
                    since = float((qs.get('since') or ['0'])[0])
                    rows = [dict(id=a.id, task=a.task, host=a.host, slot=a.slot, state=a.state, started_ts=a.started_ts,
                                 dispatched_ts=a.dispatched_ts, finished_ts=a.finished_ts, rc=a.rc, reason=a.reason)
                            for a in list(hub.attempts.values()) if a.state in ALIVE or (a.finished_ts or 0) >= since]
                    return self.reply(200, dict(now=now, attempts=rows))
                if method == 'GET' and parts == ['v1', 'telemetry']:
                    return self.reply(200, dict(now=now, hosts=hub.tele))
                if method == 'GET' and parts == ['v1', 'agent']:
                    return self.reply(200, None, raw=hub.agent_code)
                if method == 'GET' and parts[:2] == ['v1', 'code'] and len(parts) == 3:      # 代码快照（2026-11-18）
                    if not re.fullmatch(r'[0-9a-f]{64}', parts[2]) or not os.path.exists(hub.code_path(parts[2])):
                        return self.reply(404, dict(error='no such code snapshot'))
                    return self.reply(200, None, raw=open(hub.code_path(parts[2]), 'rb').read())
                if method == 'POST' and parts == ['v1', 'code']:
                    if who not in hub.admins:
                        return self.reply(403, dict(error=f'{who} is not an admin principal'))
                    return self.reply(200, hub.put_code(data['sha'], data['data']))
                if method == 'GET' and parts == ['v1', 'snapshot']:
                    return self.reply(200, hub.view)
                if method == 'GET' and parts == ['v1', 'policy']:
                    return self.reply(200, hub.call(hub.get_policy))
                if method == 'GET' and parts[:2] == ['v1', 'why'] and len(parts) == 3:
                    return self.reply(200, why(hub, parts[2], unpin=(qs.get('unpin') or [''])[0] == '1'))
                if method == 'GET' and parts == ['v1', 'eta']:                    # 11-20 #2：作业族预计完成时间
                    fe = hub.view.get('fam_eta') or {}
                    want = (qs.get('family') or [''])[0]
                    return self.reply(200, {k: v for k, v in fe.items() if not want or k.startswith(want)})
                if method == 'GET' and parts == ['v1', 'advice']:
                    return self.reply(200, hub.call(hub.advice))
                if method == 'GET' and parts[:2] == ['v1', 'task'] and len(parts) == 3:
                    if parts[2] not in hub.tasks:
                        return self.reply(404, dict(error='no such task: ' + parts[2]))
                    return self.reply(200, hub.call(lambda: show(hub, parts[2])))
                if who not in hub.admins:
                    return self.reply(403, dict(error=f'{who} is not an admin principal'))
                ops = {'submit': lambda: hub.op_submit(data['tasks'], now), 'cancel': lambda: hub.op_cancel(data['task'], now),
                       'retry': lambda: hub.op_retry(data['task'], now), 'update': lambda: hub.op_update(data['task'], data['fields']),
                       'family': lambda: hub.op_family(data.get('family', ''), data.get('action', 'list'), data.get('reason'), data.get('kind')),
                       'stage': lambda: hub.op_stage(data, now), 'policy': lambda: hub.op_policy(data),
                       'portable': lambda: hub.op_portable(data, now)}
                if method == 'POST' and len(parts) == 2 and parts[1] in ops:
                    return self.reply(200, hub.call(hub.as_actor, f"{who}:{data.get('actor') or '-'}", parts[1], ops[parts[1]]))
                return self.reply(404, dict(error='no such endpoint'))
            except (KeyError, ValueError, TypeError) as e:
                return self.reply(400, dict(error=f'{type(e).__name__}: {e}'))
    return H


def show(hub, name):
    t = hub.tasks[name]
    out = dict(task=to_doc(t), items=hub.items.get(name), attempts=[to_doc(a) for a in hub.attempts.values() if a.task == name])
    if hasattr(hub, 'output_locations'):
        out['output_locations'] = hub.output_locations(t)
    return out


def why(hub, name, unpin=False):
    t = hub.view.get('tasks', {}).get(name)
    if t is None:
        return dict(task=name, error='unknown task (or archived)')
    out = dict(task=name, state=t['state'])
    cw = hub.colab_why.get(name)
    if cw is not None:          # 11-19 自动 Colab 资格：'' = 可去 Colab（pool:drive），否则写明差哪一条
        out['colab_auto'] = '可自动派 Colab（pool:drive 是候选池）' if not cw else '不自动派 Colab：' + cw
    if t.get('pin_no_reason'):
        out['pin_warning'] = (f"未写钉住理由：钉在 {','.join(t['pins'])}。需要钉就在作业头补 # pin_reason=<为什么只能在这里>；"
                              f"不需要就去掉 --machines 或加 --anywhere（needs 标签都已登记的，等满 30 分钟 hub 会自动降为软偏好）")
    if t.get('auto_unpinned'):
        out['auto_unpinned'] = f"原钉在 {','.join(t['auto_unpinned'])}，未写钉住理由、等满 30 分钟，已自动降为软偏好"
    if t.get('pin_softened'):
        ps = t['pin_softened']
        out['pin_softened'] = f"原硬钉 {','.join(ps.get('orig') or [])} 已软化为软偏好（{ps.get('why', '')}）"
    ht = hub.tasks.get(name)
    try:
        hv = hub.hv.why(ht) if ht is not None else None
    except RuntimeError:                                # HTTP 线程读、hub 线程正在改组状态：这次不给
        hv = None
    if hv or t.get('halving_elim'):                     # 11-20 逐轮淘汰：组、各 rung 保留线、本作业上报与结论
        out['halving'] = hv or dict(eliminated=t['halving_elim'])
    waiting = [p for p in t['after'] if hub.view['tasks'].get(p, {}).get('state') not in (None, 'done')
               and not hub.view['tasks'][p].get('halving_elim')]
    if waiting:
        out['waiting_for'] = {p: hub.view['tasks'][p]['state'] for p in waiting}
    if ht is not None and ht.hdr.get('sync_wait'):
        out['waiting_for_sync'] = {p: ((hub.tasks[p].hdr or {}).get('sync') or {}).get('state') for p in ht.hdr['sync_wait'] if p in hub.tasks}
    if ht is not None and ht.hdr.get('target_hosts'):
        out['target_hosts'] = list(ht.hdr['target_hosts'])
    if ht is not None and ht.hdr.get('pin_kept_why'):
        out['pin_kept_why'] = ht.hdr['pin_kept_why']
    if ht is not None:
        v_src = []
        if ht.hdr.get('gpu_oom_sibling_from'):
            sf = ht.hdr['gpu_oom_sibling_from']
            v_src.append(f"同族 OOM 联动抬升 {sf.get('old')}G→{sf.get('new')}G（来源作业 {sf.get('task')}）")
        if ht.hdr.get('gpu_oom'):
            last_o = ht.hdr['gpu_oom'][-1]
            v_src.append(f"自身 GPU_OOM 自动升档 {last_o.get('old')}G→{last_o.get('new')}G（峰值 {last_o.get('peak')}G @ {last_o.get('slot')}）")
        if t.get('calib') and t['calib'].get('vram') != t.get('gpu_gib'):
            v_src.append(f"同族校准 {t.get('gpu_gib')}G→{t['calib'].get('vram')}G（calib_key={calib_key(fam_key(ht))}）")
        if v_src:
            out['vram_adjusted'] = '；'.join(v_src)
    if hub.snap is not None:
        out.update(solver.explain(hub.snap, name, time.time()))
        exc = (ht.hdr.get('excluded') or {}) if ht is not None else {}
        if exc:                                         # 11-20 21:1x 用户“改”：被启动即失败自动排除的机器写明原因（sm 误以为是缓存）
            out['auto_excluded'] = {h: f'启动即失败已自动排除：{r}（修好后 xctl retry 恢复原白名单 {ht.hdr.get("pools0") or "（不限机器）"}）' for h, r in exc.items()}
            for r in out.get('hosts') or []:
                if r.get('host') in exc and str(r.get('reason', '')).startswith('pool '):
                    r['reason'] = f"启动即失败已自动排除（{exc[r['host']][:120]}）；修好后 xctl retry 恢复"
        tv = next((x for x in hub.snap.tasks if x.id == name), None)
        if unpin and tv is not None and (tv.pools is not None or tv.hosts is not None):
            # 11-19 PIN 告警：同一套 explain，去掉池/机器限制再判一次；钉住范围以外“现在就放得下且数据已在本地”的主机
            s2 = dataclasses.replace(hub.snap, tasks=tuple(dataclasses.replace(x, pools=None, hosts=None) if x.id == name else x for x in hub.snap.tasks))
            ex = solver.explain(s2, name, time.time())
            out['unpinned_fits'] = [r['host'] for r in ex.get('hosts', [])
                                    if ((tv.pools is not None and r.get('pool') not in tv.pools) or (tv.hosts is not None and r.get('host') not in tv.hosts))
                                    and not r.get('reason')
                                    and r.get('stage_s') == 0 and any(n.endswith('fits now') for n in r.get('slots') or [])]
    if ht is not None:
        try:
            out.update(hub.portable_why(ht))            # 11-20 可移植作业：解钉、输入副本、环境、回 home
        except RuntimeError:
            pass
        if name in hub.port_wait:
            out['portable_wait'] = hub.port_wait[name]
    rs = [k for k, v in solver.LAST_STARVE.items() if v == name]
    if rs:
        out['reserved_slot'] = rs[0] + '（防饿死预留：不再往上叠新作业，腾出后由本作业接手）'
    return out


def main(argv):
    cfg_path = argv[1]
    cfg = json.load(open(cfg_path))
    hub = Hub(cfg, os.path.dirname(os.path.abspath(cfg_path)))
    listen = cfg.get('listen', '127.0.0.1:18800')
    for addr in [listen] if isinstance(listen, str) else listen:      # 回环（ssh -R）+ 可选 tailnet 地址（Colab）
        host, _, port = addr.rpartition(':')
        srv = ThreadingHTTPServer((host, int(port)), make_handler(hub))
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(json.dumps(dict(event='hub_listening', addr=f'{host}:{srv.server_address[1]}', agent_sha=hub.agent_sha)), flush=True)
        if cfg.get('port_file'):
            with open(cfg['port_file'] + '.tmp', 'w') as f:
                f.write(str(srv.server_address[1]))
            os.replace(cfg['port_file'] + '.tmp', cfg['port_file'])
            cfg.pop('port_file')
    hub.loop()


if __name__ == '__main__':
    main(sys.argv)
