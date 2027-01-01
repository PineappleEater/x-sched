"""x-sched data layer: snapshot/decision dataclasses (solver I/O), record dataclasses, script-header parsing, SQLite tables and JSONL archive."""
from __future__ import annotations

import copy
import json
import math
import os
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field, fields
from typing import NamedTuple

from . import workdir
from .lifecycle import LEGACY_HDR_STATUS_KEYS, TaskHdr, TaskStatus, split_spec_and_status
from .script_paths import OUTPUTS_NONE_TOKENS


# ---------------------------------------------------------------- Snapshots & decisions (immutable, read-only for solver)
@dataclass(frozen=True, slots=True)
class Req:
    """5D resource vector: per-GPU VRAM (GiB), per-GPU SM busy ratio (0..1), host CPU cores, host RAM (GiB), GPU count."""
    vram: float = 0.0
    sm: float = 0.0
    cpu: float = 1.0
    ram: float = 0.0
    gpus: int = 1


@dataclass(frozen=True, slots=True)
class SlotV:
    id: str                      # "host/index", or "host/cpu" for CPU slots
    host: str
    index: str | None            # None = CPU-only capacity
    tier: str                    # GPU tier, e.g. 24g/32g/80g/141g/cpu
    vram: float = 0.0            # Usable VRAM limit (GiB)
    state: str = 'up'            # up | acquirable | booting | reclaim | down
    acquire_cost: float = 0.0
    boot_s: float = 0.0
    quota_group: str = ''
    idle_since: float | None = None
    release_idle_s: float = 600.0
    resumable_only: bool = False # Only accept resumable jobs on this slot


@dataclass(frozen=True, slots=True)
class HostV:
    name: str
    pool: str
    cpu: float
    ram: float = 0.0
    paused: bool = False         # PAUSE file, stale heartbeat, or low RAM/disk
    caps: frozenset = frozenset()
    pools: frozenset = frozenset()   # All directly readable pools (local + shared pools, e.g. pool:shared-fs)
    cpu_phys: float = 0.0            # Physical core count (container quota); caps CPU-only booking; 0 = unknown (use cpu)
    load1m: float = 0.0              # Host 1-minute load average for CPU-only routing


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
    pools: frozenset | None = None       # None = any pool (hard whitelist)
    prefer: frozenset = frozenset()      # Soft preferred pools (--machines without --pin-reason)
    requires_cap: frozenset = frozenset()
    artifacts_in: tuple = ()
    est_s: float = 3600.0
    privacy_tier: str = 'normal'
    array: bool = False
    todo: int = 1                        # Pending items to lease (single job = 1)
    leased: int = 0
    workers: int = 0                     # Non-draining worker count
    max_workers: int = 0                 # 0 = unlimited
    family: str = ''                     # Job family (used for Colab fan-out guard and throughput stats)
    kind: str = ''                       # Job kind (# kind=, see solver.KINDS); '' = undeclared
    hosts: frozenset | None = None       # Optional host whitelist (None = any host in pool; set by migrate --to --replace)
    avoid_slots: frozenset = frozenset() # Soft slot avoidance (e.g. after CO_LOCATION_OOM; never starves single-card pools)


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
    est_known: bool = True               # True if est_s was explicitly declared (False = default 1h, remaining time unknown)
    kind: str = ''                       # Job kind (same as TaskV.kind)
    slots: tuple[str, ...] = ()          # All occupied slots for multi-GPU gang runs (primary slot = slots[0])


@dataclass(frozen=True, slots=True)
class Snapshot:
    slots: tuple
    hosts: dict                      # name -> HostV
    tasks: tuple                     # Ready tasks (dependencies satisfied, work remaining)
    running: tuple
    quotas: dict = field(default_factory=dict)          # quota_group -> card count
    line_weights: dict = field(default_factory=dict)
    artifacts: dict = field(default_factory=dict)       # id -> (bytes, privacy_tier, whitelist frozenset|None)
    replicas: dict = field(default_factory=dict)        # id -> frozenset(pool)
    staging: frozenset = frozenset()                    # {(artifact, dst_pool)} currently in transit
    bw: dict = field(default_factory=dict)              # "src->dst" -> bytes/s
    tier_speed: dict = field(default_factory=dict)      # tier -> runtime multiplier
    params: dict = field(default_factory=dict)
    thru: dict = field(default_factory=dict)            # (family, tier) -> {co-located count n: median per-job rate}
    # Heavy-job stacking gate and critical-path scheduling (solver.stack_gate / crit_w):
    fam_sm: dict = field(default_factory=dict)          # family -> measured mean GPU busy ratio 0..1 (exclusive window; missing = treat as heavy)
    slot_util: dict = field(default_factory=dict)       # slot id -> measured card util 0..1 (recent 2m heartbeat mean; missing = unknown)
    desc: dict = field(default_factory=dict)            # task id -> unfinished transitive descendant count via `after` (>0 only)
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
    slots: tuple[str, ...] = ()


# ---------------------------------------------------------------- Persistent records (hub in-memory state + SQLite)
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
    artifacts_in: list = field(default_factory=list)
    artifacts_out: list = field(default_factory=list)
    privacy_tier: str = 'normal'
    pools: list | None = None
    prefer: list = field(default_factory=list)
    requires_cap: list = field(default_factory=list)
    est_s: float = 3600.0
    max_retries: int = 0
    max_workers: int = 0
    item_proto: str = 'env'
    state: str = 'pending'       # pending | running | verifying_outputs | outputs_missing | done | failed | cancelled
    submit_ts: float = 0.0
    finished_ts: float | None = None
    tries: int = 0
    family: str = ''
    hdr: dict = field(default_factory=dict)
    status: TaskStatus = field(default_factory=TaskStatus)

    def __post_init__(self):
        spec, st = split_spec_and_status(self.hdr, self.status)
        self.status = st
        self.hdr = TaskHdr(spec, st)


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
    slots: list[str] = field(default_factory=list)
    cwd: str = ''                # directory the job runs in
    notes: list[str] = field(default_factory=list)      # what the user should know about this start, also in the job's log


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
    cap: float = 0.0             # vram, if no other program used the GPU


@dataclass(slots=True)
class Artifact:
    id: str
    sha256: str = ''
    bytes: int = 0
    privacy_tier: str = 'normal'     # normal | restricted
    kind: str = 'dataset'            # dataset | weights | thin | checkpoint
    whitelist: list | None = None    # Allowed pools when privacy_tier == 'restricted'
    # Portable artifacts (relay.py): work:<task> / work-static:<line>:<rel_path> / env:<tag>
    rels: list | None = None         # Expanded relative paths under root; None for datasets (replica path is the directory)
    root: str = ''                   # work ($XP_WORK) | data ($XP_DATA) | env (built by build_env.sh)
    ts: float = 0.0                  # Timestamp of last sha/size measurement on source pool
    rep_sha: dict = field(default_factory=dict)   # pool -> verified sha for that replica (mismatch with sha256 = stale)


def to_doc(obj) -> dict:
    if isinstance(obj, Task):
        out = {}
        for f in fields(obj):
            val = getattr(obj, f.name)
            if f.name == 'hdr':
                if isinstance(val, TaskHdr):
                    out['hdr'] = copy.deepcopy(val.spec_dict())
                else:
                    out['hdr'] = copy.deepcopy({k: v for k, v in (val or {}).items() if k not in LEGACY_HDR_STATUS_KEYS})
            elif f.name == 'status':
                out['status'] = val.to_dict() if isinstance(val, TaskStatus) else copy.deepcopy(val or {})
            elif isinstance(val, Req):
                out[f.name] = asdict(val)
            else:
                out[f.name] = copy.deepcopy(val)
        return out
    return asdict(obj)


def from_doc(cls, d: dict):
    names = {f.name for f in fields(cls)}
    d = {k: v for k, v in d.items() if k in names}
    rnames = {f.name for f in fields(Req)}
    for k in ('req', 'D'):
        if isinstance(d.get(k), dict):
            rd = {rk: rv for rk, rv in d[k].items() if rk in rnames}
            d[k] = Req(**rd)
    if cls is Task and isinstance(d.get('status'), dict):
        d['status'] = TaskStatus.from_dict(d['status'])
    return cls(**d)


# ---------------------------------------------------------------- job families and script headers
_FAM_TAIL = re.compile(r'(?:-(?:f|s|p|v|r|seed|fold|rep)\d+)+$')


def family(name: str) -> str:
    """Strip trailing -(f|s|p|v|r|seed|fold|rep)\\d+ suffixes and replace numeric segments with N."""
    base = _FAM_TAIL.sub('', name)
    return '-'.join('N' if p.isdigit() else p for p in base.split('-'))


def fam_key(t) -> str:
    """The family whose measurements count for a task. Packed jobs (`# packed=K`) use more than one job does, so they are a family of their own."""
    k = int((t.hdr or {}).get('packed') or 0)
    return f'{t.family}:pack{k}' if k > 1 else t.family


_NUMBER_OR_VERSION = re.compile(r'((?:^|(?<=-))(?:p\d+r\d+|v\d+(?:\.\d+)?|r\d+)(?=-|$))|\d+', re.I)


def calib_key(fam: str) -> str:
    """A wider family, for when one has too few measurements: numbers become `#`. Versions (`p3r3`, `v2`, `r3`) and `:packK` stay."""
    base, sep, k = (fam or '').partition(':pack')
    return _NUMBER_OR_VERSION.sub(lambda m: m.group(1) if m.group(1) else '#', base) + sep + k


LISTS = ('after', 'machines', 'needs', 'needs_files', 'checkpoint_files', 'pools', 'requires_cap', 'outputs', 'code')
_FLOATS = ('gpu_gib', 'est_h', 'est_s', 'host_mem_gib', 'sm')
_INTS = ('cpu', 'priority', 'filler', 'items', 'max_retries', 'max_workers', 'packed', 'expect_files', 'gpus')
_TEXT = ('why', 'pin_reason', 'output_key', 'anywhere', 'dep_local', 'code_sha', 'git_commit', 'git_diff_sha',
         'outputs_verify_exempt', 'measured_estimates_exempt', 'inherit_after_outputs', 'after_outputs_exempt',
         'vram_strict', 'ram_strict', 'cpu_strict', 'issuer_session', 'issuer_label', 'submitted_via', 'stream_predictions',
         'workdir', 'venv', 'code_dir', 'place', 'dir_id')
MAX_ITEMS = 1_000_000              # of an array. The Hub keeps a row for each
_SWITCHES = ('resumable', 'exclusive_gpu', 'anywhere', 'dep_local')
PACKED = ('code_sha', 'git_commit', 'git_diff_sha', 'code_dir', 'place', 'dir_id', 'dir_files', 'dir_needs')      # x-sched says this itself when it sends code
HEADER_DEFAULTS = dict(gpu_gib=0.0, gpus=1, cpu=1, after=[], priority=5, line='', card='', machines=[], needs=[],
                       needs_files=[], resumable='0', filler=0, est_h=0.0, est_s=0.0, exclusive_gpu='0',
                       host_mem_gib=0.0, checkpoint_files=[], sm=0.0, items=0, item_proto='env',
                       fairness_group='', privacy='normal', pools=[], requires_cap=[], outputs=[],
                       max_retries=0, max_workers=0, why='', output_key='', pin_reason='', anywhere='', dep_local='',
                       code=[], code_sha='', git_commit='', git_diff_sha='',
                       vram_strict='', ram_strict='', cpu_strict='', packed=0, halving='',
                       kind='', perf_receipt='', pin='', env='', home='', stream_predictions='',
                       issuer_session='', issuer_label='', submitted_via='', measured_estimates_exempt='',
                       inherit_after_outputs='', after_outputs_exempt='', expect_files=0, outputs_verify_exempt='',
                       workdir='', venv='', code_dir='', place='', dir_id='', dir_files={}, dir_needs=[])


def submission_cpu(requested, gpu_gib, parsed):
    """Use the script reservation or a one-core CPU floor that fits an overloaded agent."""
    if requested is not None:
        return int(requested)
    return max(4 if gpu_gib > 0 else 1, int(parsed["cpu"]))


def declares(text: str, key: str) -> bool:
    """Whether a script sets a header, even to the default."""
    return bool(re.search(rf'^\s*#+\s*{key}\s*=', text, re.M))


def header_names() -> set[str]:
    """All headers: those above, and others that only the performance gate or one part of the Hub reads."""
    from ..gates.directives import DIRECTIVES
    return {*HEADER_DEFAULTS, *DIRECTIVES, 'elastic_yield', 'no_auto_needs', 'no_default_env'}


def header_lines(text: str) -> list[str]:
    """The lines of a script that set a header."""
    known = header_names()
    return [line for line in text.splitlines() if (m := re.match(r'\s*#+\s*(\w+)\s*=', line)) and m[1] in known]


_OFTEN_MEANT = {**dict.fromkeys(('gpu', 'gpu_mem', 'gpu_memory', 'vram'), 'gpu_gib'), **dict.fromkeys(('mem', 'memory', 'ram', 'host_mem'), 'host_mem_gib'),
                **dict.fromkeys(('node', 'nodes', 'host', 'hosts'), 'machines'), 'cpus': 'cpu', 'retries': 'max_retries', 'resume': 'resumable', 'exclusive': 'exclusive_gpu'}


def meant(name: str) -> str | None:
    """The header that somebody probably means by `name`, or None if it is one or looks like none."""
    import difflib
    known, plain = header_names(), name.lower().replace('-', '_')
    if name in known:
        return None
    return _OFTEN_MEANT.get(plain) or next(iter(difflib.get_close_matches(plain, sorted(known), 1, 0.8)), None)


def misspelled(text: str) -> dict[str, str]:
    """{name: the header that it is probably meant to be} of the `# name=value` lines that come before the first command of a script."""
    out = {}
    for line in text.splitlines():
        if line.strip() and not line.lstrip().startswith('#'):
            break
        if (m := re.match(r'\s*#+\s*([A-Za-z][\w-]*)\s*=\s*\S', line)) and (like := meant(m[1])):
            out[m[1]] = like
    return out


def header_value(name: str, value):
    """What a header says if somebody gives it this value, as text or in JSON. Raises ValueError: the Hub cannot plan with a number that is none."""
    if name in LISTS:
        items = [x for x in (str(x).strip() for x in (value if isinstance(value, (list, tuple)) else str(value).split(','))) if x]
        return norm_pools(items) if name == 'pools' else items
    if isinstance(value, (list, tuple, dict)):
        raise ValueError(f'header field {name} takes one value, not {json.dumps(value)[:80]}'
                         + ('. It names a Python environment. Variables go into the command, like A=1 python train.py' if name == 'env' else ''))
    text = str(int(value) if isinstance(value, bool) else value).strip()
    if name in _SWITCHES:
        text = {**dict.fromkeys(('yes', 'true', 'on'), '1'), **dict.fromkeys(('no', 'false', 'off'), '0')}.get(text.lower(), text)
        return '' if name == 'anywhere' and text == '0' else text
    if name not in _FLOATS + _INTS:
        return text
    try:
        number = float(text)
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f'header field {name}={text!r} is not a number')
    if number < 0 and name not in ('priority', 'max_retries') or abs(number) > 1e12 or name == 'items' and number > MAX_ITEMS:
        raise ValueError(f'header field {name}={text!r} is out of range')
    if name in _FLOATS or name == 'cpu' and number % 1:          # a small job can ask for a part of a core
        return number
    if number % 1:
        raise ValueError(f'header field {name}={text!r} is not a whole number')
    return int(number)


def header(text: str) -> dict:
    """Parse `# key=value` script header comments (value = text up to the first whitespace; lists are comma-separated)."""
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
        v = re.sub(r',\s+', ',', v.strip()) if k in LISTS else v.strip()
        h[k] = header_value(k, v if k in _TEXT else (v.split() or [''])[0])
    return h


GPU_CPU_MIN = 4.0      # Minimum booked CPU cores per GPU job


def norm_pool_token(tok: str, pools_of_host=None) -> str:
    """Normalize a pool name or host alias to 'pool:<id>'."""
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
    """Build a Task from parsed script headers; maps legacy `machines=` to pools and normalizes `pools=`."""
    pools, prefer = norm_pools(h.get('pools'), pools_of_host) or None, []
    mach = sorted({(pools_of_host or {}).get(m, m) for m in h['machines']})
    # `--machines` is a hard whitelist unless `--anywhere` downgrades it to a soft preference.
    if mach and not h.get('anywhere'):
        pools = sorted(set(mach) | set(pools or []))
        if 'colab' in h['requires_cap']:           # Auto-include pool:drive for Colab-compatible tasks
            pools = sorted(set(pools) | {'pool:drive'})
    else:
        prefer = mach
    est = h['est_s'] or h['est_h'] * 3600 or 3600.0
    excl = str(h['exclusive_gpu']) == '1'
    sm = h['sm'] or (1.0 if excl else 0.0)
    clean_outs, outs_none = clean_outputs_list(h['outputs'])
    _rgb = _unit_float(h.get('receipt_gpu_busy'))
    gpus = int(h['gpus']) if h.get('gpus') is not None else 1
    return Task(id=name, line=h['line'] or 'unassigned', script=script, items=h['items'] or None,
                req=Req(h['gpu_gib'], sm, max(float(h['cpu']), GPU_CPU_MIN) if h['gpu_gib'] > 0 else float(h['cpu']), h['host_mem_gib'], gpus),
                resumable=str(h['resumable']) == '1', exclusive=excl, fairness_group=h['fairness_group'],
                priority=h['priority'], filler=bool(h['filler']), after=list(h['after']),
                artifacts_in=list(h['needs']), artifacts_out=clean_outs or ([h['output_key']] if h['output_key'] else []),
                privacy_tier=h['privacy'], pools=pools, prefer=prefer, requires_cap=list(h['requires_cap']), est_s=est,
                max_retries=h['max_retries'], max_workers=h['max_workers'], item_proto=h['item_proto'],
                submit_ts=now, family=family(name),
                hdr=dict({k: h[k] for k in ('card', 'checkpoint_files', 'needs_files', 'why', 'output_key', 'pin_reason', 'code', 'code_sha',
                                       'vram_strict', 'ram_strict', 'cpu_strict', 'packed', 'halving', 'kind', 'perf_receipt', 'pin', 'env', 'home',
                                       'issuer_session', 'issuer_label', 'submitted_via',
                                       'measured_estimates_exempt', 'outputs_verify_exempt')},
                         **workdir.task_fields(h),       # Where the job runs
                         outputs=clean_outs,             # Relative paths under $XP_WORK (# outputs=), registered as work:<task> on completion
                         **({'receipt_gpu_busy': _rgb} if _rgb is not None else {}),
                         **({'outputs_none': True} if outs_none else {}),
                         **({'inherit_after_outputs': h['inherit_after_outputs']} if str(h.get('inherit_after_outputs') or '').strip() else {}),
                         **({'after_outputs_exempt': h['after_outputs_exempt']} if str(h.get('after_outputs_exempt') or '').strip() else {}),
                         **({'perf_probe': 1} if str(h.get('perf_probe') or '').strip().lower() in ('1', 'yes', 'true', 'on') else {}),   # Performance probe (counted by family root per card)
                         # Dependency locality (default: has --after parents and no --anywhere) -> run in parents' storage pool
                         dep_local=h['dep_local'] if h['dep_local'] in ('0', '1') else
                         ('1' if h['after'] and not h['anywhere'] else '0'),
                         **({'dep_local_explicit': h['dep_local']} if h['dep_local'] in ('0', '1') else {}),
                         # Origin of pool pin: 'machines' (may auto-relax if no pin_reason) vs explicit 'pools'
                         pin_src='pools' if h['pools'] else 'machines' if pools else ''))


# ---------------------------------------------------------------- SQLite tables and JSONL archive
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
ALIVE = ('starting', 'running')      # states of an attempt that holds its place on a node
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

    def del_slot(self, sid: str):
        self.con.execute('DELETE FROM slots WHERE id=?', (sid,))

    def put_artifact(self, a: Artifact):
        self.con.execute('REPLACE INTO artifacts VALUES(?,?)', (a.id, json.dumps(to_doc(a))))

    def put_replica(self, artifact: str, pool: str, path: str, ts: float):
        self.con.execute('REPLACE INTO replicas VALUES(?,?,?,?)', (artifact, pool, path, ts))

    def del_replica(self, artifact: str, pool: str | None = None):
        if pool:
            self.con.execute('DELETE FROM replicas WHERE artifact=? AND pool=?', (artifact, pool))
        else:
            self.con.execute('DELETE FROM replicas WHERE artifact=?', (artifact,))

    # Persist telemetry samples across restarts (thru / fam_sm / slot_util); pruned by ts (14-day retention)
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
        """Move tasks finished more than age_s ago (with items and attempts) to JSONL and delete from SQLite."""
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
                # Reclaim excess free pages after bulk archival deletes
                if pc * ps >= 20 * 1024 * 1024 and fc > 0.35 * pc:
                    self.con.execute('VACUUM')
                    self.con.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            except sqlite3.Error:
                pass
        return ids
