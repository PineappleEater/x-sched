"""xkernel 数据层：快照/决策数据类（求解器的输入输出）、记录数据类、v3 脚本头解析、SQLite 6 张表、JSONL 归档。"""
from __future__ import annotations
import json, os, re, sqlite3, time
from dataclasses import dataclass, field, asdict, fields
from typing import NamedTuple

# ---------------------------------------------------------------- 快照与决策（不可变，solver 只读这些）
@dataclass(frozen=True, slots=True)
class Req:
    """4D 资源向量：显存 GiB、SM 忙比例（0..1）、CPU 核、主机内存 GiB。"""
    vram: float = 0.0
    sm: float = 0.0
    cpu: float = 1.0
    ram: float = 0.0


@dataclass(frozen=True, slots=True)
class SlotV:
    id: str                      # "host/index"，CPU Slot 为 "host/cpu"
    host: str
    index: str | None            # None = 纯 CPU 容量
    tier: str                    # 卡型 24g/32g/80g/141g/cpu
    vram: float = 0.0            # 可用显存上限 GiB
    state: str = 'up'            # up | acquirable | booting | reclaim | down
    acquire_cost: float = 0.0
    boot_s: float = 0.0
    quota_group: str = ''
    idle_since: float | None = None
    release_idle_s: float = 600.0
    resumable_only: bool = False # 11-19 用户：gpu-node-b GPU4/5 放开但只接可续跑作业


@dataclass(frozen=True, slots=True)
class HostV:
    name: str
    pool: str
    cpu: float
    ram: float = 0.0
    paused: bool = False         # PAUSE 文件、心跳超时、内存/磁盘低
    caps: frozenset = frozenset()
    pools: frozenset = frozenset()   # 本机能直接读到的全部池（本机池 + 共享池，如 pool:gpu-node-c）
    cpu_phys: float = 0.0            # 物理核数（容器按配额）；纯 CPU 作业的记账上限按它算，0 = 未知（用 cpu）
    load1m: float = 0.0              # 2026-11-23：主机 1 分钟实测负载，用于 CPU 作业智能分流


@dataclass(frozen=True, slots=True)
class TaskV:
    id: str
    line: str
    priority: int
    req: Req
    submit_ts: float
    filler: bool = False
    exclusive: bool = False
    resumable: bool = False
    fairness_group: str = ''
    pools: frozenset | None = None       # None = 任意池（硬白名单）
    prefer: frozenset = frozenset()      # 软偏好池（v3 --machines 不带 --pin-reason）
    requires_cap: frozenset = frozenset()
    artifacts_in: tuple = ()
    est_s: float = 3600.0
    privacy_tier: str = 'normal'
    array: bool = False
    todo: int = 1                        # 待领片数（单作业=1）
    leased: int = 0
    workers: int = 0                     # 未 drain 的 Worker 数
    max_workers: int = 0                 # 0 = 不限
    family: str = ''                     # 作业族（Colab 扇出护栏：同族首个在 Colab 稳定 60 s 前不开第二个）
    kind: str = ''                       # 11-19 作业类型（# kind=，见 solver.KINDS）；'' = 未声明，按旧规则
    hosts: frozenset | None = None       # 可选机器级白名单（None = 池内任意主机；migrate --to <机器> --replace 设置）
    avoid_slots: frozenset = frozenset() # 软避让卡槽（同卡撞车 CO_LOCATION_OOM 后优先换他卡，不饿死单卡池）


@dataclass(frozen=True, slots=True)
class RunV:
    id: str
    task: str
    slot: str
    host: str
    line: str
    priority: int
    D: Req
    started_ts: float
    est_s: float = 3600.0
    filler: bool = False
    exclusive: bool = False
    resumable: bool = False
    ckpt_ts: float | None = None
    array: bool = False
    draining: bool = False
    stopping: bool = False
    fairness_group: str = ''
    family: str = ''
    est_known: bool = True               # est_s 是作业自报的（False = 缺省 1 h，估不出剩余时间）
    kind: str = ''                       # 11-19 作业类型（同 TaskV.kind）


@dataclass(frozen=True, slots=True)
class Snapshot:
    slots: tuple
    hosts: dict                      # name -> HostV
    tasks: tuple                     # 就绪任务（依赖已满足、还有活）
    running: tuple
    quotas: dict = field(default_factory=dict)          # quota_group -> 卡数
    line_weights: dict = field(default_factory=dict)
    artifacts: dict = field(default_factory=dict)       # id -> (bytes, privacy_tier, whitelist frozenset|None)
    replicas: dict = field(default_factory=dict)        # id -> frozenset(pool)
    staging: frozenset = frozenset()                    # {(artifact, dst_pool)} 传输中
    bw: dict = field(default_factory=dict)              # "src->dst" -> bytes/s
    tier_speed: dict = field(default_factory=dict)      # tier -> 运行时长系数
    params: dict = field(default_factory=dict)
    thru: dict = field(default_factory=dict)           # (family, tier) -> {同卡同族作业数 n: 单作业速率中位数}（吞吐实测）
    # 11-19 重训练叠放闸门 + 关键路径（solver.stack_gate / crit_w）：
    fam_sm: dict = field(default_factory=dict)         # family -> 实测平均 GPU 忙碌率 0..1（独占卡窗口；没有 = 未测，按重训练）
    slot_util: dict = field(default_factory=dict)      # slot id -> 卡实测 util 0..1（近 2 分钟心跳均值；没有 = 未知）
    desc: dict = field(default_factory=dict)           # task id -> 未结束的传递后代数（经 after）；只列 >0 的
    paired_slowdown: dict = field(default_factory=dict)  # tier -> job family -> co-tenant family -> measured factor


class Decision(NamedTuple):
    kind: str                    # run | drain | kill | stage | acquire | release
    task: str = ''
    slot: str = ''
    attempt: str = ''
    artifact: str = ''
    src: str = ''
    dst: str = ''
    reason: str = ''
    deps: tuple = ()


# ---------------------------------------------------------------- 持久记录（hub 内存热状态 + SQLite）
@dataclass(slots=True)
class Task:
    id: str
    line: str = ''
    script: str = ''
    items: int | None = None
    req: Req = Req()
    resumable: bool = False
    exclusive: bool = False
    fairness_group: str = ''
    priority: int = 5
    filler: bool = False
    after: list = field(default_factory=list)
    ext_after: list = field(default_factory=list)   # v3 里仍在跑的父作业（hub 只读轮询 v3 库）
    artifacts_in: list = field(default_factory=list)
    artifacts_out: list = field(default_factory=list)
    privacy_tier: str = 'normal'
    pools: list | None = None
    prefer: list = field(default_factory=list)
    requires_cap: list = field(default_factory=list)
    est_s: float = 3600.0
    max_retries: int = 2
    max_workers: int = 0
    item_proto: str = 'env'
    state: str = 'pending'       # pending | running | done | failed | cancelled
    submit_ts: float = 0.0
    finished_ts: float | None = None
    tries: int = 0
    family: str = ''
    hdr: dict = field(default_factory=dict)


@dataclass(slots=True)
class Attempt:
    id: str
    task: str
    host: str
    slot: str
    gpu: str | None = None
    D: Req = Req()
    state: str = 'starting'      # starting | running | done | failed | preempted | lost
    dispatched_ts: float = 0.0
    started_ts: float = 0.0
    finished_ts: float | None = None
    rc: int | None = None
    reason: str = ''
    array: bool = False
    draining: bool = False
    stopping: bool = False
    acked: bool = False
    ckpt_ts: float | None = None
    receipt: dict = field(default_factory=dict)
    samples: dict = field(default_factory=dict)
    items_done: int = 0


@dataclass(slots=True)
class Slot:
    id: str
    host: str
    index: str | None
    tier: str
    vram: float = 0.0
    pool: str = ''
    state: str = 'up'
    acquire_cost: float = 0.0
    boot_s: float = 0.0
    quota_group: str = ''
    release_idle_s: float = 600.0
    idle_since: float | None = None
    virtual: bool = False


@dataclass(slots=True)
class Artifact:
    id: str
    sha256: str = ''
    bytes: int = 0
    privacy_tier: str = 'normal'     # normal | restricted
    kind: str = 'dataset'            # dataset | weights | thin | checkpoint
    whitelist: list | None = None    # restricted 时允许的池
    # 11-20 可移植作业（relay.py）：work:<task> / work-static:<线>:<相对路径> / env:<标签>
    rels: list | None = None         # 相对 root 的路径（已展开通配）；数据集为 None（副本路径即目录）
    root: str = ''                   # work（$XP_WORK）| data（$XP_DATA）| env（build_env.sh 构建）
    ts: float = 0.0                  # 上次在源池测量 sha/字节的时间
    rep_sha: dict = field(default_factory=dict)   # pool -> 该副本核对过的 sha（与 sha256 不同 = 过期副本）


def to_doc(obj) -> dict:
    return asdict(obj)


def from_doc(cls, d: dict):
    names = {f.name for f in fields(cls)}
    d = {k: v for k, v in d.items() if k in names}
    for k in ('req', 'D'):
        if isinstance(d.get(k), dict):
            d[k] = Req(**d[k])
    return cls(**d)


# ---------------------------------------------------------------- 作业族与 v3 脚本头
_FAM_TAIL = re.compile(r'(?:-(?:f|s|p|v|r|seed|fold|rep)\d+)+$')


def family(name: str) -> str:
    """去掉末尾 -(f|s|p|v|r|seed|fold|rep)\\d+，中间纯数字段换成 N（与 v3 node_receipts.norm_family 一致）。"""
    base = _FAM_TAIL.sub('', name)
    return '-'.join('N' if p.isdigit() else p for p in base.split('-'))


_LISTS = ('after', 'ext_after', 'v3_parents', 'machines', 'needs', 'needs_files', 'checkpoint_files', 'pools', 'requires_cap', 'outputs', 'code')
_FLOATS = ('gpu_gib', 'est_h', 'est_s', 'host_mem_gib', 'sm')
_INTS = ('cpu', 'priority', 'filler', 'items', 'max_retries', 'max_workers', 'packed', 'expect_files')
_TEXT = ('why', 'pin_reason', 'output_key', 'anywhere', 'dep_local', 'code_sha', 'git_commit', 'git_diff_sha',
         'outputs_verify_exempt', 'measured_estimates_exempt', 'inherit_after_outputs', 'after_outputs_exempt',
         'vram_strict', 'ram_strict', 'cpu_strict', 'issuer_session', 'issuer_label', 'submitted_via', 'stream_predictions')
HEADER_DEFAULTS = dict(gpu_gib=0.0, cpu=1, after=[], ext_after=[], priority=5, line='', card='', machines=[], needs=[],
                       needs_files=[], resumable='0', filler=0, est_h=0.0, est_s=0.0, exclusive_gpu='0',
                       host_mem_gib=0.0, checkpoint_files=[], sm=0.0, items=0, item_proto='env',
                       fairness_group='', privacy='normal', pools=[], requires_cap=[], outputs=[],
                       max_retries=2, max_workers=0, why='', output_key='', pin_reason='', anywhere='', dep_local='', v3_parents=[],
                       code=[], code_sha='', git_commit='', git_diff_sha='',
                       vram_strict='', ram_strict='', cpu_strict='', packed=0, halving='',
                       kind='', perf_receipt='', pin='', env='', home='', stream_predictions='',
                       issuer_session='', issuer_label='', submitted_via='', measured_estimates_exempt='',
                       inherit_after_outputs='', after_outputs_exempt='', expect_files=0, outputs_verify_exempt='')


def header(text: str) -> dict:
    """解析脚本头注释（`# key=value`，与 v3 xpool_backlog.header 同语义：取首个空白前的值，列表用逗号）。"""
    h = {k: (list(v) if isinstance(v, list) else v) for k, v in HEADER_DEFAULTS.items()}
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith('#'):
            continue
        s = s.lstrip('#').strip()
        k, eq, v = s.partition('=')
        k = k.strip()
        if not eq or k not in h:
            continue
        raw_v = re.sub(r',\s+', ',', v.strip()) if k in _LISTS else v.strip()
        v = raw_v if k in _TEXT else (raw_v.split() or [''])[0]
        try:
            if k in _LISTS:
                items = [x.strip() for x in v.split(',') if x.strip()]
                h[k] = norm_pools(items) if k == 'pools' else items
            elif k in _FLOATS:
                h[k] = float(v)
            elif k in _INTS:
                h[k] = int(v)
            else:
                h[k] = v
        except ValueError:
            raise ValueError(f'header field {k}={v!r} is not a number')
    return h


GPU_CPU_MIN = 4.0      # 11-19 用户钉死：每个 GPU 作业最少记 4 核（agent 启动时平时给 8 核）


def norm_pool_token(tok: str, pools_of_host=None) -> str:
    """SF-20261202-1156-b3e1：统一规范化池名/主机别名为 'pool:<id>'（对齐 compute_eta.py 与 migrate）。"""
    s = str(tok or '').strip()
    if not s:
        return ''
    if s.startswith('pool:'):
        rest = s[5:].strip()
        if not rest:
            return ''
        if pools_of_host and rest in pools_of_host:
            mapped = pools_of_host[rest]
            return mapped[0] if isinstance(mapped, (list, tuple)) else str(mapped)
        return 'pool:' + rest
    if pools_of_host and s in pools_of_host:
        mapped = pools_of_host[s]
        return mapped[0] if isinstance(mapped, (list, tuple)) else str(mapped)
    return 'pool:' + s


def norm_pools(items, pools_of_host=None) -> list[str]:
    out = []
    if isinstance(items, str):
        seq = items.split(',')
    else:
        seq = items or ()
    for raw in seq:
        for part in (raw.split(',') if isinstance(raw, str) else [raw]):
            p = norm_pool_token(part, pools_of_host)
            if p and p not in out:
                out.append(p)
    return sorted(out)


OUTPUTS_NONE_TOKENS = frozenset({'none', 'null', 'nil', '-', 'n/a', 'na'})


def clean_outputs_list(raw):
    """Normalize # outputs= list; returns (clean_paths, explicit_none).
    When user writes `# outputs=none` (only sentinel tokens), returns ([], True) so downstream
    output verification skips sync instead of looking for a literal file named 'none'."""
    items = [str(x).strip() for x in (raw or ()) if str(x).strip()]
    if items and all(x.lower() in OUTPUTS_NONE_TOKENS for x in items):
        return [], True
    return [x for x in items if x.lower() not in OUTPUTS_NONE_TOKENS], False


def _unit_float(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return round(x, 3) if 0.0 < x <= 1.0 else None


def task_from_header(name: str, script: str, h: dict, now: float, pools_of_host=None) -> Task:
    """v3 脚本头 → Task。machines= 旧硬钉换算成存储池（pools_of_host: host -> pool）；pools= 自动补全 pool: 前缀。"""
    pools, prefer = norm_pools(h.get('pools'), pools_of_host) or None, []
    mach = sorted({(pools_of_host or {}).get(m, m) for m in h['machines']})
    # 2026-11-18 调度负责人：与 v3 一致，--machines（及导入作业的 v3 可去机器）是硬白名单——各线脚本依赖该机本地数据；
    # 只有显式 --anywhere 才降为软偏好。（上线首小时按软偏好导入，数百作业被派到缺数据的机器 rc=2。）
    if mach and not h.get('anywhere'):
        pools = sorted(set(mach) | set(pools or []))
        if 'colab' in h['requires_cap']:           # 2026-11-18：声明 Colab 兼容的作业，白名单自动加上 Colab（pool:drive）
            pools = sorted(set(pools) | {'pool:drive'})
    else:
        prefer = mach
    est = h['est_s'] or h['est_h'] * 3600 or 3600.0
    excl = str(h['exclusive_gpu']) == '1'
    sm = h['sm'] or (1.0 if excl else 0.0)
    clean_outs, outs_none = clean_outputs_list(h['outputs'])
    _rgb = _unit_float(h.get('receipt_gpu_busy'))
    return Task(id=name, line=h['line'] or 'unassigned', script=script, items=h['items'] or None,
                req=Req(h['gpu_gib'], sm, max(float(h['cpu']), GPU_CPU_MIN) if h['gpu_gib'] > 0 else float(h['cpu']), h['host_mem_gib']),
                resumable=str(h['resumable']) == '1', exclusive=excl, fairness_group=h['fairness_group'],
                priority=h['priority'], filler=bool(h['filler']), after=list(h['after']), ext_after=list(h['ext_after']),
                artifacts_in=list(h['needs']), artifacts_out=clean_outs or ([h['output_key']] if h['output_key'] else []),
                privacy_tier=h['privacy'], pools=pools, prefer=prefer, requires_cap=list(h['requires_cap']), est_s=est,
                max_retries=h['max_retries'], max_workers=h['max_workers'], item_proto=h['item_proto'],
                submit_ts=now, family=family(name),
                hdr=dict({k: h[k] for k in ('card', 'checkpoint_files', 'needs_files', 'why', 'output_key', 'pin_reason', 'v3_parents', 'code', 'code_sha',
                                       'vram_strict', 'ram_strict', 'cpu_strict', 'packed', 'halving', 'kind', 'perf_receipt', 'pin', 'env', 'home',
                                       'issuer_session', 'issuer_label', 'submitted_via',
                                       'measured_estimates_exempt', 'outputs_verify_exempt')},
                         outputs=clean_outs,             # 11-20：$XP_WORK 下的产物相对路径（# outputs=），完成后登记 work:<task>
                         **({'receipt_gpu_busy': _rgb} if _rgb is not None else {}),
                         **({'outputs_none': True} if outs_none else {}),
                         **({'inherit_after_outputs': h['inherit_after_outputs']} if str(h.get('inherit_after_outputs') or '').strip() else {}),
                         **({'after_outputs_exempt': h['after_outputs_exempt']} if str(h.get('after_outputs_exempt') or '').strip() else {}),
                         **({'perf_probe': 1} if str(h.get('perf_probe') or '').strip().lower() in ('1', 'yes', 'true', 'on') else {}),   # 11-21 性能探针（闸门按同卡同族根计数）
                         # 2026-11-18：v3 dependency_locality=local（默认：有前置且未 --anywhere）→ 跟前置作业在同一存储池跑
                         dep_local=h['dep_local'] if h['dep_local'] in ('0', '1') else
                         ('1' if (h['after'] or h['ext_after'] or h['v3_parents']) and not h['anywhere'] else '0'),
                         **({'dep_local_explicit': h['dep_local']} if h['dep_local'] in ('0', '1') else {}),
                         # 11-19：池限定的来源。machines = 由 --machines 换算（未写 pin_reason 时 hub 等 30 分钟可自动降为软偏好）；pools = 显式 --pools（不自动解）
                         pin_src='pools' if h['pools'] else 'machines' if pools else ''))


# ---------------------------------------------------------------- SQLite（6 张表）与 JSONL 归档
DDL = """
CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY, state TEXT, finished_ts REAL, doc TEXT);
CREATE TABLE IF NOT EXISTS items(task TEXT, i INTEGER, state TEXT, worker TEXT, tries INTEGER, rc INTEGER, PRIMARY KEY(task, i));
CREATE TABLE IF NOT EXISTS attempts(id TEXT PRIMARY KEY, task TEXT, state TEXT, finished_ts REAL, doc TEXT);
CREATE TABLE IF NOT EXISTS slots(id TEXT PRIMARY KEY, doc TEXT);
CREATE TABLE IF NOT EXISTS artifacts(id TEXT PRIMARY KEY, doc TEXT);
CREATE TABLE IF NOT EXISTS replicas(artifact TEXT, pool TEXT, path TEXT, verified_ts REAL, PRIMARY KEY(artifact, pool));
CREATE INDEX IF NOT EXISTS attempts_task ON attempts(task);
CREATE TABLE IF NOT EXISTS samples(kind TEXT, key TEXT, ts REAL, doc TEXT, PRIMARY KEY(kind, key));
CREATE INDEX IF NOT EXISTS samples_ts ON samples(ts);
"""
ARCHIVABLE = ('done', 'failed', 'cancelled')
TERMINAL = (*ARCHIVABLE, 'outputs_missing')


class DB:
    def __init__(self, path: str, archive_dir: str | None = None):
        self.path, self.archive_dir = path, archive_dir or os.path.join(os.path.dirname(os.path.abspath(path)), 'archive')
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.con.execute('PRAGMA journal_mode=WAL')
        self.con.executescript(DDL)

    def put_task(self, t: Task):
        self.con.execute('REPLACE INTO tasks VALUES(?,?,?,?)', (t.id, t.state, t.finished_ts, json.dumps(to_doc(t))))

    def put_items(self, task: str, rows: list):
        self.con.executemany('REPLACE INTO items VALUES(?,?,?,?,?,?)',
                             [(task, i, r['state'], r.get('worker'), r.get('tries', 0), r.get('rc')) for i, r in enumerate(rows)])

    def put_item(self, task: str, i: int, r: dict):
        self.con.execute('REPLACE INTO items VALUES(?,?,?,?,?,?)', (task, i, r['state'], r.get('worker'), r.get('tries', 0), r.get('rc')))

    def put_attempt(self, a: Attempt):
        self.con.execute('REPLACE INTO attempts VALUES(?,?,?,?,?)', (a.id, a.task, a.state, a.finished_ts, json.dumps(to_doc(a))))

    def put_slot(self, s: Slot):
        self.con.execute('REPLACE INTO slots VALUES(?,?)', (s.id, json.dumps(to_doc(s))))

    def put_artifact(self, a: Artifact):
        self.con.execute('REPLACE INTO artifacts VALUES(?,?)', (a.id, json.dumps(to_doc(a))))

    def put_replica(self, artifact: str, pool: str, path: str, ts: float):
        self.con.execute('REPLACE INTO replicas VALUES(?,?,?,?)', (artifact, pool, path, ts))

    def del_replica(self, artifact: str, pool: str | None = None):
        if pool:
            self.con.execute('DELETE FROM replicas WHERE artifact=? AND pool=?', (artifact, pool))
        else:
            self.con.execute('DELETE FROM replicas WHERE artifact=?', (artifact,))

    # 11-19 测量样本跨重启保留（吞吐 thru / 同族 fam / 卡 util）：kind+key 唯一，ts 用来剪枝（保留 14 天）
    def put_samples(self, rows):
        self.con.executemany('REPLACE INTO samples VALUES(?,?,?,?)', [(k, key, ts, json.dumps(doc)) for k, key, ts, doc in rows])

    def load_samples(self, since: float) -> list:
        return [(k, key, ts, json.loads(d)) for k, key, ts, d in
                self.con.execute('SELECT kind,key,ts,doc FROM samples WHERE ts >= ? ORDER BY ts', (since,))]

    def prune_samples(self, before: float):
        self.con.execute('DELETE FROM samples WHERE ts < ?', (before,))

    def commit(self):
        self.con.commit()

    def load(self) -> dict:
        q = self.con.execute
        items = {}
        for task, i, state, worker, tries, rc in q('SELECT task,i,state,worker,tries,rc FROM items ORDER BY task,i'):
            items.setdefault(task, []).append(dict(state=state, worker=worker, tries=tries or 0, rc=rc))
        return dict(
            tasks={r[0]: from_doc(Task, json.loads(r[1])) for r in q('SELECT id,doc FROM tasks')},
            items=items,
            attempts={r[0]: from_doc(Attempt, json.loads(r[1])) for r in q('SELECT id,doc FROM attempts')},
            slots={r[0]: from_doc(Slot, json.loads(r[1])) for r in q('SELECT id,doc FROM slots')},
            artifacts={r[0]: from_doc(Artifact, json.loads(r[1])) for r in q('SELECT id,doc FROM artifacts')},
            replicas=[dict(artifact=a, pool=p, path=pa, verified_ts=ts) for a, p, pa, ts in q('SELECT * FROM replicas')])

    def append_jsonl(self, rows: list, now: float, prefix: str = 'archive'):
        os.makedirs(self.archive_dir, exist_ok=True)
        path = os.path.join(self.archive_dir, f"{prefix}-{time.strftime('%Y-%m-%d', time.gmtime(now))}.jsonl")
        with open(path, 'a') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')

    def archive(self, now: float, age_s: float = 86400.0) -> list:
        """完成超过 age_s 的任务连同片和尝试移到 JSONL，从热库删除。返回被移走的任务 id。"""
        q = self.con.execute
        ids = [r[0] for r in q('SELECT id FROM tasks WHERE state IN (?,?,?) AND finished_ts < ?', (*ARCHIVABLE, now - age_s))]
        rows = []
        for tid in ids:
            rows.append(dict(kind='task', **json.loads(q('SELECT doc FROM tasks WHERE id=?', (tid,)).fetchone()[0])))
            rows += [dict(kind='item', task=tid, i=i, state=s, worker=w, tries=t, rc=rc)
                     for i, s, w, t, rc in q('SELECT i,state,worker,tries,rc FROM items WHERE task=?', (tid,))]
            rows += [dict(kind='attempt', **json.loads(d)) for (d,) in q('SELECT doc FROM attempts WHERE task=?', (tid,))]
        if rows:
            self.append_jsonl(rows, now)
        for tid in ids:
            for table, col in (('tasks', 'id'), ('items', 'task'), ('attempts', 'task')):
                q(f'DELETE FROM {table} WHERE {col}=?', (tid,))
        self.commit()
        if ids:
            try:
                self.con.execute('PRAGMA wal_checkpoint(TRUNCATE)')
                pc = self.con.execute('PRAGMA page_count').fetchone()[0]
                ps = self.con.execute('PRAGMA page_size').fetchone()[0]
                fc = self.con.execute('PRAGMA freelist_count').fetchone()[0]
                # 2026-11-23：归档删行后自动回收大比例空页（曾出现 131 MB 库中 88.4% 为 freelist 空洞 + 40 MB WAL）
                if pc * ps >= 20 * 1024 * 1024 and fc > 0.35 * pc:
                    self.con.execute('VACUUM')
                    self.con.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            except sqlite3.Error:
                pass
        return ids
