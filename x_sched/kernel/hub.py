#!/usr/bin/env python3
"""x_sched hub: single-process scheduler daemon.

Maintains hot in-memory state backed by SQLite and JSONL event archives. Each round
collects heartbeats, builds a Snapshot, runs solver.solve, applies decisions, and pushes
commands to agents. All mutations run on the hub main thread; read endpoints serve the
latest published snapshot. Usage: python -m x_sched.kernel.hub hub.json
"""
from __future__ import annotations
import collections, copy, dataclasses, hashlib, hmac, json, math, os, queue, re, shlex, statistics, subprocess, sys, threading, time, traceback
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, unquote

from .lifecycle import transition_task
from .schema import (GPU_CPU_MIN, Req, SlotV, HostV, TaskV, RunV, Snapshot, Task, Attempt, Slot, Artifact, DB, TERMINAL,
                    header, task_from_header, to_doc)
from . import runstats
from . import elastic_yield
from . import solver
from . import env_locks, machine_policy, policy_limits, vram_truth, workdir
from .machine_policy import MODE_RANK, MODE_TABLE, _MODE_ALIASES
from .portable import PortableHub     # Portable task output registration, input resolution, and relay transfers
from .hub_array import HubArrayMixin
from .hub_breaker import FamilyBreaker, _family_hold_submit_warning
from .hub_drive import DriveLeaseCoordinator
from .hub_metrics import HubMetricsMixin
from .hub_http import _ReusableHTTPServer, make_handler, note_silence, offline_now, run_hub_main, show, why
from ..gates import halving, goodput as GP, pin_policy as PIN, profiles as policy_profiles
from ..providers import Provider, ProviderRegistry, ColabProvider, ShellProvider, build_shell_providers
from ..providers.colab import (
    COLAB_POOL, COLAB_AUTO, COLAB_HELPERS, RC_STAGE, RC_ENV, COLAB_STAGE_MAX,
    COLAB_BACKOFF_S, COLAB_BACKOFF_MAX, COLAB_RELAY_POOL, COLAB_DENY_INPUTS,
    COLAB_MAX_UPLOAD_MIB, COLAB_BIG, _CA_VLLM, _CA_VLLM_INSTALL, _CA_ENV,
    _CA_RED, _CA_CRED_ONLY, _CA_SEG, _CA_ABS, _CA_PATH, _CA_WORK, _CA_DATA,
    _CA_BLOB, _ENV_FALLBACK_RE, _match_red_patterns, script_unaliased_abs_paths,
    _ca_bad_path, colab_static_block, colab_work_reads, colab_denied, script_data_mounts,
)

DOOM_AFTER_S = 3600.0     # Fail ready tasks blocked purely by static config issues after 60 min
DOOM_STATIC = ('pool ', 'missing capability', 'Colab only', 'Colab requires', 'needed artifact has no replica anywhere')
GPU_OOM_MAX = 2           # Max automatic VRAM escalations on genuine GPU OOM
CO_LOC_OOM_MAX = 3        # Co-location GPU OOM free re-schedule cap (keeps original VRAM quota, avoids congested slot)
FAM_MIN_RUN_S = 600.0     # Min runtime for incomplete/failed attempts to enter family calibration (avoids 0-peak fast fails)
FAM_MIN_DONE_S = 45.0     # Min runtime for successful short tasks with valid peaks to enter family calibration
FAM_RAM_MARGIN = 1.2      # Family host RAM estimate = P95 PSS peak * 1.2
FAM_CPU_MARGIN = 1.5      # Family CPU calibration margin (P95 * 1.5, floored at GPU_CPU_MIN)
QUOTA_COOLDOWN_S = 180.0  # Group-wide cooldown when an acquirable quota_group hits its account cap (rc=2)
CODE_GC_KEEP_S = 3 * 86400.0  # Code snapshot TTL for unreferenced archives in ~/.xkernel/code
STATIC_LOST_PREFIXES = ('lost: code snapshot unsafe path', 'lost: code snapshot sha256 mismatch')
RAM_OVER_X = 1.5          # Flag ram_over when running attempt P95 host RAM exceeds 1.5x declared RAM
CARD_UTIL_S = 120.0       # Rolling window for slot GPU utilization average (smooths transient spikes)
CPU_LEND_WINDOW_S, CPU_LEND_FRAC, CPU_LEND_RESTORE = 900.0, 0.25, 0.8    # Idle CPU lending defaults (overridable via cfg.cpu_lend)
SAMPLES_KEEP_S, SAMPLES_FLUSH_S = 14 * 86400.0, 60.0    # Persist calibration/throughput/util samples to SQLite (<=1/min, 14d retention)
PIN_UNPIN_S = 1800.0      # Auto-soften legacy --machines pins without pin_reason after 30 min ready wait
from .agent import sign
from . import hooks
from . import cluster as _cluster_mod

ALIVE = ('starting', 'running')
POLICY_HOST, POLICY_TWINS = _cluster_mod.policy_host_maps()

DEFAULT_HARD_EXCLUDE = ()
# Detect scripts directly invoking rclone / Google Drive remotes or configs
_DRIVE_SCRIPT_RE = re.compile(r'\brclone\b|gdrive[-_a-z0-9]*:|--rclone[-_]conf|rclone[^/\s]*\.conf|googleapis\.com/drive', re.I)
# Keep hard pin when script references host-local API credentials/secrets.
_LOCAL_CRED_SCRIPT_RE = re.compile(
    r'(?:\$HOME|\$\{HOME\}|~|/home/[^/\s]+)/[^\s"\']*(?:\.secrets/|credentials?|\.env\b)'
    r'|(?:^|[\s"\'/=])\.secrets/'
    r'|(?:^|[\s"\'/=])(?:openai|deepseek|deepseek-personal|anthropic|gemini)\.env\b',
    re.I,
)
_CRED_FAIL_RE = re.compile(
    r'\.secrets|secret|credential|api[_ -]?key|deepseek\.env|openai\.env|missing.*key|no such file.*\.env|key not found',
    re.I,
)


def script_local_cred_refs(script):
    """Return host-local credential/secret path snippets referenced in executable script lines."""
    body = '\n'.join(x for x in (script or '').splitlines() if not x.lstrip().startswith('#'))
    return [m.group(0).strip() for m in _LOCAL_CRED_SCRIPT_RE.finditer(body)]


def script_needs_drive(script):
    """Return True if executable script lines invoke rclone or Google Drive remotes/configs."""
    body = '\n'.join(x for x in (script or '').splitlines() if not x.lstrip().startswith('#'))
    return bool(_DRIVE_SCRIPT_RE.search(body))


_CALIB_TOK = re.compile(r'((?:^|(?<=-))(?:p\d+r\d+|v\d+(?:\.\d+)?|r\d+)(?=-|$))|\d+', re.I)


def _llm_serve_hardcodes_127_0_0_1(t):
    """True when an unpinned llm-serve script hardcodes 127.0.0.1/localhost without 127.0.0.2 or $XP_LOCAL_HOST."""
    hdr = getattr(t, 'hdr', None) or {}
    if str(hdr.get('kind') or '').strip() != 'llm-serve':
        return False
    if getattr(t, 'pools', None) is not None or hdr.get('target_hosts'):
        return False
    body = '\n'.join(ln for ln in (getattr(t, 'script', None) or '').splitlines() if not ln.lstrip().startswith('#'))
    if 'XP_LOCAL_HOST' in body or '127.0.0.2' in body:
        return False
    return ('127.0.0.1' in body) or ('localhost' in body)


def _effective_push_vram(declared_vram, calib_vram, slot_headroom_gib, safety_margin_gib=1.0):
    """Compute agent dispatch gpu_gib without exceeding the target slot's schedulable headroom."""
    return vram_truth.effective_vram_gib(
        declared_vram, calib_vram, slot_headroom_gib, safety_margin_gib=safety_margin_gib,
    )


def calib_key(fam):
    """Coarse calibration family key: normalizes numeric shard indices while preserving version/revision tokens (p3r3, v2, r3) and :packK."""
    base, sep, k = (fam or '').partition(':pack')
    return _CALIB_TOK.sub(lambda m: m.group(1) if m.group(1) else '#', base) + sep + k


def fam_key(t):
    """Calibration/stacking family key; appends :packK for packed tasks (# packed=K>1) so they do not reuse single-run estimates."""
    k = int((t.hdr or {}).get('packed') or 0)
    return f'{t.family}:pack{k}' if k > 1 else t.family


def task_kind(t):
    """Return normalized task kind (# kind=), or '' if undeclared or unrecognized."""
    k = str((t.hdr or {}).get('kind') or '').strip().lower()
    return k if k in solver.KINDS else ''


def robust_peak(v, margin):
    """Estimate family VRAM demand after dropping >2.5x median outliers (P90*1.2 for >=5 samples, else max*margin)."""
    v = sorted(v)
    med = v[len(v) // 2]
    v = [x for x in v if x <= 2.5 * med] or v
    return v[int(0.9 * (len(v) - 1))] * 1.2 if len(v) >= 5 else v[-1] * margin



SYNC_WAIT_STATES = ('measuring',)   # Wait only for output measurement/registration; background home sync does not block downstream
SYNC_WAIT_MAX_S = 3600   # Default sync gate timeout (60 min) to avoid indefinite waits


def sync_gate(parents, now, limit_s=SYNC_WAIT_MAX_S):
    """Return parent task IDs whose outputs are still in SYNC_WAIT_STATES within limit_s of completion."""
    out = []
    for p in parents:
        if p is None:
            continue
        st = ((p.hdr or {}).get('sync') or {}).get('state')
        if st in SYNC_WAIT_STATES and now - (p.finished_ts or now) < limit_s:
            out.append(p.id)
    return out


class Hub(PortableHub, HubArrayMixin, HubMetricsMixin):
    def __init__(self, cfg: dict, base: str = '.'):
        self.cfg, self.base = cfg, base
        p = lambda x: os.path.join(base, os.path.expanduser(x))
        self.keys = {k: open(p(v), 'rb').read().strip() for k, v in cfg['keys'].items()}
        self.admins = set(cfg.get('admins', ['admin']))
        self.db = DB(p(cfg.get('db', 'xkernel.db')), p(cfg['archive_dir']) if cfg.get('archive_dir') else None)
        st = self.db.load()
        self.tasks, self.items, self.attempts, self.slots, self.artifacts = st['tasks'], st['items'], st['attempts'], st['slots'], st['artifacts']
        for t in self.tasks.values():                 # Enforce minimum GPU CPU core accounting for active tasks
            if t.req.vram > 0 and t.req.cpu < GPU_CPU_MIN and t.state not in TERMINAL:
                t.req = dataclasses.replace(t.req, cpu=GPU_CPU_MIN)
                self.db.put_task(t)
        self.replicas = {}
        for r in st['replicas']:
            self.replicas.setdefault(r['artifact'], {})[r['pool']] = r['path']
        pools = {h: [v] if isinstance(v, str) else list(v) for h, v in cfg.get('pools_of_host', {}).items()}
        self.pool_of = {h: v[0] for h, v in pools.items()}            # Primary host-local pool
        self.pools_of = pools                                          # Primary pool plus shared pools (e.g. shared NFS pool)
        from .schema import norm_pools
        for t in self.tasks.values():                                  # Normalize legacy pool names missing the pool: prefix on restart
            if t.pools and t.state not in TERMINAL:
                fixed_p = norm_pools(t.pools, self.pool_of)
                if fixed_p and fixed_p != list(t.pools):
                    t.pools = fixed_p
                    self.db.put_task(t)
        self.cool, self.host_missing_files = {}, {}
        self.done_host = {}
        for a in sorted(self.attempts.values(), key=lambda a: a.finished_ts or 0):
            if a.state == 'done':
                self.done_host[a.task] = a.host
        self.hosts, self.cmds, self.wake, self.cmd_lock = {}, {}, {}, threading.Lock()
        self._acquire_locks, self._acquire_mu = {}, threading.Lock()   # Serialize external acquire/release per quota_group to prevent overbooking
        self._mirror_sem, self._mirror_inflight, self._mirror_lock, self._mirror_runner = threading.Semaphore(2), set(), threading.Lock(), None
        self.tele = {}                     # host -> latest telemetry payload pushed by agent
        self.staging, self.seen, self.log_rows, self.actor = {}, collections.OrderedDict(), [], None
        self.fam = {}                      # (family, tier) -> {'vram':[], 'sm':[], 'ram':[]}
        self.fam_new = {}                  # Pending family samples attempt -> (ts, doc) flushed to SQLite
        for a in self.attempts.values():   # Rebuild family calibration samples from recent finished attempts on restart
            if a.state not in ALIVE:
                self.fam_add(a, a.finished_ts or 0.0)
        self.calib, self.booked, self.ram_over = {}, {}, {}   # Per-round snapshots: task -> calibrated Req; attempt -> booked Req; attempt -> RAM ratio
        self.cpu_lend_back = {}            # attempt -> last restore timestamp (enforces cooldown before lending again)
        self.cpu_lend = {}                 # attempt -> dict(orig, lent, since, avg) for idle CPU accounting loans
        db_dir = os.path.dirname(p(cfg.get('db', 'xkernel.db')))
        # Composed subsystems: family circuit breaker, Drive write-lease coordinator, and elastic provider registry
        _log_cb = lambda ev, **kw: self.log(ev, **kw)
        _alert_cb = lambda msg, where='colab': self.alert(msg, where)
        hold_path = p(cfg.get('family_hold', os.path.join(db_dir, 'family_hold.json')))
        self.breaker = FamilyBreaker(self.cfg, hold_path, log_fn=_log_cb, alert_fn=_alert_cb, mark_dirty=self._mark_dirty)
        self.drive = DriveLeaseCoordinator(self.cfg, log_fn=_log_cb, mark_dirty=self._mark_dirty)
        shell_provs = build_shell_providers(self.cfg)
        self.shell_provider = next(prov for prov in shell_provs if prov.name == 'shell')
        colab_fail_path = p(cfg.get('colab_auto_fail', os.path.join(db_dir, 'colab_auto_fail.json')))
        self.colab = ColabProvider(self, fail_path=colab_fail_path, shell=self.shell_provider)
        self.providers = ProviderRegistry([self.colab, *shell_provs])
        # Successive halving state persisted to halving.json; per-task reports live in task.hdr
        self.hv_path = p(cfg.get('halving_state', os.path.join(db_dir, 'halving.json')))
        try:
            with open(self.hv_path) as f:
                self.hv = halving.Engine(json.load(f))
        except (OSError, ValueError):
            self.hv = halving.Engine()
        self.hv_ts = 0.0
        self.rate_obs = {}                # attempt -> (family, tier, co-located count n, rate/s, ts)
        self.n1_path = p(cfg.get('n1_ref', os.path.join(db_dir, 'n1_ref.json')))
        try:                              # Per-(family, tier) solo throughput reference {"family|tier": [rate, ts]}
            with open(self.n1_path) as f:
                self.n1 = json.load(f)
        except (OSError, ValueError):
            self.n1 = {}
        self.gp, self.gp_ts, self.n1_saved = {}, 0.0, 0.0     # Recomputed every 60s: {ref, best, waste, live}
        self._shadow_state()                                  # Rolling solver shadow-mode counters
        self.card_util = {}               # slot -> [(ts, util 0..1)] rolling slot utilization samples
        self.samples_ts, self.samples_pruned = time.time(), 0.0
        self.load_samples(time.time())    # Reload persisted throughput, calibration, and slot-util samples
        self.q, self.dirty, self.seq = queue.Queue(), True, int(time.time() * 1000)
        self._stop = threading.Event()
        self.last_loop_ts = time.time()
        self.dispatch_hold = {}           # task -> {host, pool, slot, missing, detail, ts}: apply() hold reasons for why()
        self.portable_init(p)
        if hasattr(self, 'relay') and self.relay is not None:
            self.relay.drive_gate = self._relay_drive_gate
            self.relay.on_drive_rate_limit = self._relay_drive_rate_limit
        self.policy_path = p(cfg['policy_path']) if cfg.get('policy_path') else None
        if self.policy_path:                       # production hub: default alert/audit sinks live next to hub.json
            hooks.configure(state_dir=os.path.abspath(base))
        self.policy = json.load(open(self.policy_path)) if self.policy_path and os.path.exists(self.policy_path) else {}
        agent_path = p(cfg.get('agent_path', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'agent.py')))
        self.agent_code = open(agent_path, 'rb').read()
        self.agent_sha = hashlib.sha256(self.agent_code).hexdigest()
        self.view, self.snap, self.last_round, self.last_archive, self.revived = {'ts': 0}, None, 0.0, time.time(), {}
        self.since, self.revivers, self.killed = time.time(), {}, set()
        for v in cfg.get('virtual_slots', []):
            sid = f"{v['host']}/{v['index']}"
            if sid not in self.slots:
                self.slots[sid] = Slot(sid, v['host'], str(v['index']), v.get('tier', ''), float(v.get('vram_gib', 0)), v.get('pool', 'pool:drive'),
                                       'acquirable', float(v.get('acquire_cost', 0)), float(v.get('boot_s', 0)), v.get('quota_group', ''),
                                       float(v.get('release_idle_s', 60)), None, True)
        if cfg.get('import_machines'):
            self.import_machines(p(cfg['import_machines']))

    def _mark_dirty(self):
        self.dirty = True

    # Compatibility properties forwarding to composed subsystems (`breaker`, `colab`, `drive`)
    fam_hold = property(lambda self: self.breaker.fam_hold, lambda self, v: setattr(self.breaker, 'fam_hold', v))
    fam_fail = property(lambda self: self.breaker.fam_fail, lambda self, v: setattr(self.breaker, 'fam_fail', v))
    fam_auto = property(lambda self: self.breaker.fam_auto, lambda self, v: setattr(self.breaker, 'fam_auto', v))
    hold_path = property(lambda self: self.breaker.hold_path, lambda self, v: setattr(self.breaker, 'hold_path', v))
    colab_fail = property(lambda self: self.colab.fail, lambda self, v: setattr(self.colab, 'fail', v))
    colab_fail_path = property(lambda self: self.colab.fail_path, lambda self, v: setattr(self.colab, 'fail_path', v))
    colab_auto = property(lambda self: self.colab.auto, lambda self, v: setattr(self.colab, 'auto', v))
    colab_why = property(lambda self: self.colab.why, lambda self, v: setattr(self.colab, 'why', v))
    _colab_static = property(lambda self: self.colab._static, lambda self, v: setattr(self.colab, '_static', v))
    _colab_pkg = property(lambda self: self.colab._pkg, lambda self, v: setattr(self.colab, '_pkg', v))
    _colab_expiry_cache = property(lambda self: self.colab._expiry_cache, lambda self, v: setattr(self.colab, '_expiry_cache', v))
    _drive_leases = property(lambda self: self.drive.leases, lambda self, v: setattr(self.drive, 'leases', v))
    _drive_backoff = property(lambda self: self.drive.backoff, lambda self, v: setattr(self.drive, 'backoff', v))
    _drive_host_backoff = property(lambda self: self.drive.host_backoff, lambda self, v: setattr(self.drive, 'host_backoff', v))

    # ------------------------------------------------------------ Threading model
    def call(self, fn, *args):
        box, ev = {}, threading.Event()
        self.q.put((fn, args, box, ev))
        ev.wait()
        if 'err' in box:
            raise box['err']
        return box['ok']

    def stop(self):
        self._stop.set()
        self.q.put(None)

    def loop(self):
        while not self._stop.is_set():
            try:
                first = self.q.get(timeout=max(0.05, self.cfg.get('round_s', 2.0) - (time.time() - self.last_round)))
                ops = [] if first is None else [first]
            except queue.Empty:
                ops = []
            while True:
                try:
                    item = self.q.get_nowait()
                    if item is not None:
                        ops.append(item)
                except queue.Empty:
                    break
            if self._stop.is_set() and not ops:
                break
            for fn, args, box, ev in ops:
                try:
                    box['ok'] = fn(*args)
                except Exception as e:  # noqa: BLE001 — forward exception to calling HTTP thread
                    box['err'] = e
                    traceback.print_exc()
                ev.set()
            now = time.time()
            self.last_loop_ts = now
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
                    self.doom_tick(now)          # Fail ready tasks permanently blocked by static config errors
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
            try:
                self.flush_samples(now)          # Bounded persistence of calibration samples (<=1/min)
            except Exception:  # noqa: BLE001 — sample flush failure must not stall scheduling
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
                except Exception:  # noqa: BLE001 — snapshot GC failure must not stall main loop
                    traceback.print_exc()
            self.revive(now)

    def log(self, ev, **kw):
        row = dict(ts=round(time.time(), 3), event=ev, **kw)
        if self.actor:
            row.setdefault('by', self.actor)
        self.log_rows.append(row)
        if ev in ('HOST_OOM_PREVENTED', 'rejected', 'lost'):
            print(json.dumps(row, ensure_ascii=False), flush=True)

    def as_actor(self, actor, op, fn):
        """Attribute write operations to the signed principal and client-reported actor label."""
        self.actor = actor
        try:
            self.log('request', op=op)
            return fn()
        finally:
            self.actor = None

    # ------------------------------------------------------------ Authentication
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

    # ------------------------------------------------------------ Command queue
    def push(self, host, cmd):
        self.seq += 1
        cmd['id'] = self.seq
        if cmd['cmd'] == 'kill':
            self.killed.add(cmd['attempt'])
        with self.cmd_lock:
            self.cmds.setdefault(host, []).append(cmd)
        self.wake.setdefault(host, threading.Event()).set()

    def pending_cmds(self, host):
        with self.cmd_lock:
            return list(self.cmds.get(host, []))

    # ------------------------------------------------------------ Import and submission
    def import_machines(self, path):
        """Import dataset labels from machines config ({machines: {host: {data: [labels]}}}) as pool-level replicas."""
        for label, pool in getattr(self, 'mreps', set()):
            (self.replicas.get(label) or {}).pop(pool, None)
        self.mreps = set()
        for host, m in json.load(open(path)).get('machines', {}).items():
            pool = (self.pools_of.get(host) or [None])[-1]      # Attach labels to the host's data pool (shared pool if present)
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

    def gpu_slots(self):
        """The GPUs of this cluster. The database may still have those of a node that was removed."""
        known = self.cfg.get('pools_of_host')
        return [s for s in self.slots.values() if s.index is not None and (not known or s.virtual or s.host in known or s.host in self.hosts)]

    def slot_caps(self):
        """The most memory on one GPU that a job can get in each pool, now or when other programs have left the card."""
        caps = {}
        for s in self.gpu_slots():
            caps[s.pool] = max(caps.get(s.pool, 0.0), s.vram, s.cap)
        return caps

    def host_gpu_counts(self):
        counts = {}
        for s in self.gpu_slots():
            counts[(s.host, s.pool)] = counts.get((s.host, s.pool), 0) + 1
        by_pool = {}
        for (_h, pool), n in counts.items():
            by_pool[pool] = max(by_pool.get(pool, 0), n)
        return by_pool

    def op_submit(self, specs, now):
        """Submit task specs ([{name, script, header}]) and return {accepted, rejected, warnings?}."""
        batch, rejected, pin_warns = [], {}, {}
        for sp in specs:
            name = sp['name']
            if not re.fullmatch(r'[\w.@+-]{1,160}', name or ''):
                rejected[name] = [f'bad task name {name!r}']
                continue
            raw = sp['script'].encode('utf-8', 'surrogateescape') if isinstance(sp.get('script'), str) else b''
            try:
                h = header(sp.get('script') or '')
                h.update({k: v for k, v in (sp.get('header') or {}).items() if v is not None})
                for k in ('kind', 'perf_receipt', 'receipt_gpu_busy'):             # Fold top-level spec metadata into task header
                    if sp.get(k) not in (None, '') and not h.get(k):
                        h[k] = sp[k] if k == 'receipt_gpu_busy' else str(sp[k]).strip()
                t = task_from_header(name, sp.get('script') or '', h, now, self.pool_of)
                if elastic_yield.opted_in(t.script, h):
                    t.hdr['elastic_yield'] = True
                if t.hdr.get('perf_receipt') and not t.hdr.get('receipt_gpu_busy'):
                    rb = self._receipt_gpu_busy(t.hdr['perf_receipt'])
                    if rb is not None:
                        t.hdr['receipt_gpu_busy'] = rb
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
            wanted = [*(t.pools or ()), *self.unknown_home(h.get('home'))]
            if has_static_pools and wanted:
                known_p = self.known_pools()
                here_p = sorted(known_p - (set() if COLAB_POOL in (self.cfg.get('pools') or {}) else {COLAB_POOL}))
                bad_p = [p for p in wanted if p not in known_p]
                if bad_p:
                    import difflib
                    hints = []
                    for bp in bad_p:
                        cl = difflib.get_close_matches(bp, here_p, n=1, cutoff=0.5)
                        if cl:
                            hints.append(f'{bp} -> did you mean {cl[0]}?')
                    hint_s = f' ({"; ".join(hints)})' if hints else ''
                    why_p = [f"UNKNOWN_POOL: no node or pool named {', '.join(bad_p)}{hint_s}; nodes: {', '.join(sorted({*self.hosts, *self.pool_of})) or 'none yet'}; "
                             f"pools: {', '.join(here_p)}"]
                    rejected[name] = why_p
                    self.log('rejected', task=name, why=why_p)
                    continue
            bad = self.pin_gate(t, h)
            if bad:
                rejected[name] = bad
                self.log('rejected', task=name, why=bad)
                continue
            if self.pin_gate_mode() == 'warn':
                pw = [w for w in self._pin_gate_issues(t, h) if not w.startswith('PIN_REASON_RETIRED')]
                if pw:
                    pin_warns[name] = pw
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
        gpu_caps = self.host_gpu_counts()
        for t, raw in batch:
            why = solver.admit(t, known_tasks=self.tasks, batch=tasks, slot_caps=caps, host_gpu_caps=gpu_caps,
                               artifacts=self.artifacts, script_bytes=raw,
                               no_privacy_rules=(self.no_privacy_rules() and not self.is_hard_excluded_task(t)),
                               script_path_guard=bool(self.cfg.get('script_path_guard')))
            if why:
                rejected[t.id] = why
                self.log('rejected', task=t.id, why=why)
        ok = [t for t in tasks if t.id not in rejected]
        warnings = {}
        ok_by_id = {t.id: t for t in ok}
        for t in ok:
            if self.breaker.tripped(t.family):
                self.breaker.clear_orphan_on_cancel(t.family, self.tasks, 'resubmitted')
            self.tasks[t.id] = t
            self.look_for_inputs_again(t)
            self.db.put_task(t)
            if t.items:
                self.items[t.id] = [dict(state='todo', worker=None, tries=0, rc=None) for _ in range(t.items)]
                self.db.put_items(t.id, self.items[t.id])
            self.log('submit', task=t.id, line=t.line, items=t.items)
            tw = list(pin_warns.get(t.id) or ())
            if no_gpu := solver.no_gpu_warning(t, self.slots.values(), self.hosts, now, self.cfg.get('stale_s', 60)):
                tw.append(no_gpu)
            ps_info = (t.hdr or {}).get('pin_softened')
            if ps_info:
                tw.append(
                    f"PIN_SOFTENED: hard pin pools={ps_info.get('orig')} softened to soft prefer "
                    f"(reason: {ps_info.get('why')}); task may run across pools; use a protected pin_reason if a hard pin is required"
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
            _fh_warn = _family_hold_submit_warning(t.family, self.fam_hold)
            if _fh_warn:
                tw.append(_fh_warn)
            if tw:
                warnings[t.id] = ' | '.join(tw)
        self.dirty = True
        if ok:
            self.publish(now, 0.0, 0)
        res = dict(accepted=[t.id for t in ok], rejected=rejected)
        if warnings:
            res['warnings'] = warnings
        return res

    def pin_gate_mode(self):
        """Return active pin_policy gate mode ('off' | 'warn' | 'enforce') from env / hub.json policy_profile."""
        return policy_profiles.resolve_policy(cluster_profile={}, hub_cfg=self.cfg)['pin_gate_mode']

    def _pin_gate_issues(self, t, h):
        reason = str(h.get('pin_reason') or '').strip()
        pinned = t.pools is not None or t.exclusive
        if not (pinned or reason):
            return []
        hard = t.pools is not None and (bool(h.get('pools')) or str(h.get('pin') or '').lower() in ('hard', 'compliance') or bool(reason))
        lb = sum(self.artifacts[x].bytes for x in t.artifacts_in if x in self.artifacts) if 'huge_data' in reason else None
        bad = PIN.admit(reason, hard=hard, label_bytes=lb)
        return bad if pinned else [b for b in bad if b.startswith('PIN_REASON_RETIRED')]

    def pin_gate(self, t, h):
        """Validate hard pool/exclusive pins against pin_policy enums according to pin_gate_mode/policy_profile.

        When pin_gate_mode is 'off' (default/open profile), hard pins work without pin_reason and
        retired tokens are not rejected. When 'warn', retired tokens are rejected while other issues
        surface as warnings. When 'enforce' (strict-lab), all violations are rejected.
        """
        mode = self.pin_gate_mode()
        if mode == 'off':
            return []
        issues = self._pin_gate_issues(t, h)
        if mode == 'warn':
            return [b for b in issues if b.startswith('PIN_REASON_RETIRED')]
        return issues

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

    def colab_red_patterns(self):
        return self.colab.colab_red_patterns()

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
        return self.colab.expiry_plan(policy=self.policy, now=now)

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
        """Soften non-essential hard pins (debug_single_host, low-VRAM vram_physical_min, hw_timing_fairness,
        eval_holdout) into soft preferences when cfg.pin_soften.enabled is true. Protected pin reasons
        (host_credentials, shared_fs_pool, sealed_data, checkpoint_resume, vllm_whole_card, huge_data) stay hard-pinned."""
        ps = self.cfg.get('pin_soften') or {}
        no_priv = self.no_privacy_rules() and not self.is_hard_excluded_task(t)
        if not ps.get('enabled') or t.pools is None or t.exclusive or (not no_priv and t.privacy_tier != 'normal'):
            return
        reason = str(h.get('pin_reason') or '').strip()
        toks = set(PIN.parse(reason))
        hard_keep = (
            {'host_credentials', 'shared_fs_pool', 'checkpoint_resume', 'vllm_whole_card', 'huge_data'}
            if no_priv
            else {'host_credentials', 'shared_fs_pool', 'sealed_data', 'checkpoint_resume', 'vllm_whole_card', 'huge_data'}
        )
        if not toks or (toks & hard_keep) or (t.hdr or {}).get('target_hosts'):
            return
        cred_refs = script_local_cred_refs(t.script)
        if cred_refs:
            t.hdr['pin_kept_why'] = f'script references host-local credential/secret path {cred_refs[0]} (hard pin kept)'
            return
        # Never soften pool pins when executable script lines hardcode unaliased shared-FS/host paths
        unaliased_abs = script_unaliased_abs_paths(t.script, (t.hdr or {}).get('path_aliases'))
        if unaliased_abs:
            t.hdr['pin_kept_why'] = f'script contains unaliased host/shared-FS absolute path {unaliased_abs[0]} (hard pin kept)'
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
        """Return True when --after dependencies are purely logical gate/smoke/probe tasks whose outputs
        are not referenced by the child script, allowing parallel child shards to run across any pool."""
        if not parents or any(p is None for p in parents):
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
        self.breaker.clear_orphan_on_cancel(fam, self.tasks)

    def op_cancel(self, name, now):
        t = self.tasks.get(name)
        if not t:
            raise KeyError(f'no task {name}')
        if t.state in TERMINAL:
            self._maybe_clear_orphan_hold_on_cancel(t.family)
            return dict(task=name, state=t.state)
        self.finish_task(t, 'cancelled', now)
        self.port_wait.pop(name, None)
        self.dispatch_hold.pop(name, None)
        for a in self.attempts.values():
            if a.task == name and a.state in ALIVE and not a.stopping:
                a.stopping = True
                self.push(a.host, dict(cmd='kill', attempt=a.id, reason='cancelled'))
                self.db.put_attempt(a)
        self._maybe_clear_orphan_hold_on_cancel(t.family)
        self.publish(now, 0.0, 0)
        return dict(task=name, state='cancelled')

    def op_retry(self, name, now):
        t = self.tasks.get(name)
        if not t:
            raise KeyError(f'no task {name}')
        sync_missing = t.state == 'done' and (t.status.sync or {}).get('state') == 'outputs_missing'
        verify_failed = t.state == 'outputs_missing'
        if t.state not in ('failed', 'cancelled') and not (verify_failed or sync_missing):
            raise ValueError(f'task {name} is {t.state}; retry requires failed, cancelled or outputs_missing')
        transition_task(t, 'pending', now=now, reason='retry', retry=True)
        self.look_for_inputs_again(t)
        if self.breaker.tripped(t.family):
            self.breaker.resume(t.family)
        t.tries = 0
        self.port_wait.pop(name, None)
        self.dispatch_hold.pop(name, None)
        t.status.clear_field('bad_attempts')
        t.status.clear_field('rc0_attempts')
        t.status.clear_field('api_dispatches')
        t.status.clear_field('repeat_rc0_stopped')
        t.status.clear_field('sync')
        t.status.clear_field('partial_sync')
        if t.status.clear_field('halving_elim'):    # Manual retry overrides halving elimination for subsequent rungs
            t.status.clear_field('cancel_reason')
            self.log('halving_override', task=name)
        if t.status.has('pools0'):                  # Restore original allowed pools cleared by exclude_host
            t.pools = t.status.clear_field('pools0')
            t.status.clear_field('excluded')
        for i, it in enumerate(self.items.get(name, [])):
            if verify_failed or it['state'] in ('failed', 'cancelled', 'leased'):
                it.update(state='todo', worker=None, tries=0)
                self.db.put_item(name, i, it)
        self.db.put_task(t)
        self.dirty = True
        self.publish(now, 0.0, 0)
        return dict(task=name, state='pending')

    def op_family(self, family, action, reason=None, kind=None, *, expected=None):
        # The guard reads ownership before writing. Compare again inside the Hub's
        # serialized operation so a concurrent operator or breaker always wins.
        if expected is not None and self.fam_hold.get(family) != expected.get('hold'):
            return dict(family=family, conflict=True, held=False, resumed=False)
        if action == 'resume':
            return self.breaker.resume(family)
        if action == 'colab-reset':          # Clear Colab auto-block/backoff for family (empty family lists records)
            return self.colab.reset_family(family)
        if action == 'hold':
            return self.breaker.hold(family, reason=reason, kind=kind)
        return dict(holds=self.fam_hold)

    def _resolve_migrate_targets(self, raw_vals):
        """Resolve migrate targets distinguishing host names (host:<name> or known host) from pool names (pool:<id>)."""
        from .schema import norm_pool_token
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
        t = self.tasks.get(name)
        if not t:
            raise KeyError(f'no task {name}')
        if t.state in TERMINAL:                            # Return a benign ack when updating already-terminal tasks
            return dict(task=name, state=t.state, updated=False)
        for k, v in fields.items():
            if k in ('priority', 'max_workers', 'max_retries'):
                setattr(t, k, int(v))
            elif k == 'filler':
                t.filler = bool(v)
            elif k in ('vram', 'ram'):                    # Update resource reservation; takes effect on the next round
                v = float(v)
                if not 0 < v <= 2000:
                    raise ValueError(f'{k} must be in (0, 2000] GiB')
                t.req = dataclasses.replace(t.req, **{k: v})
            elif k in ('pools_add', 'pools_set'):        # Migrate task pools/hosts in place while preserving --after links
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
            # Remove replica metadata from hub without deleting data; refuse removing the last replica in active use.
            u = body['unregister']
            aid, pool = u['id'], u.get('pool') or None
            if aid not in self.artifacts and aid not in self.replicas:
                raise ValueError(f"artifact '{aid}' is not registered (run: xctl stage register {aid} <path> --pool <pool>)")
            if aid not in self.replicas:
                raise ValueError(f'no such artifact replica: {aid}')
            pools = [pool] if pool else sorted(self.replicas[aid])
            left = set(self.replicas[aid]) - set(pools)
            users = [t.id for t in self.tasks.values() if aid in t.artifacts_in and t.state not in TERMINAL]
            if users and not left:      # Allow removing a broken replica if another survives; block removing the last active one
                raise ValueError(f"artifact '{aid}' is still used by {len(users)} active task(s) (e.g. {users[0]}) and has no other replica")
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
                        hint = f" (did you mean {close[0]}?)" if close else ''
                        raise ValueError(f"unknown pool '{r['pool']}'{hint}; known pools: {sorted(known)}")
            old = self.artifacts.get(r['id'])
            if old is not None and old.sha256 and r.get('sha256') and r['sha256'] != old.sha256 and not r.get('force'):
                # Reject mismatched checksums to prevent partial/corrupted replicas from overwriting good metadata
                raise ValueError(f"sha256 mismatch for '{r['id']}': got {r['sha256'][:12]} ({int(r.get('bytes', 0))} B) != "
                                 f"registered {old.sha256[:12]} ({old.bytes} B); pass --force to replace")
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
        aid, dst = body.get('artifact'), body.get('to_pool')
        if not aid or not dst:
            raise ValueError("stage copy requires 'artifact' and 'to_pool'")
        if aid not in self.artifacts:
            raise ValueError(f"artifact '{aid}' is not registered (run: xctl stage register {aid} <path> --pool <pool>)")
        if self.relay.enabled:      # Transfer via hub-host relay when worker hosts cannot SSH directly
            reps = self.replicas.get(aid) or {}
            src = body.get('from_pool') or next(iter(sorted(reps)), None)
            if not src:
                raise ValueError(f"artifact '{aid}' has no registered replica (run: xctl stage register {aid} <path> --pool <pool>)")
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
        """Map an artifact path to a shared pool by configured longest prefix, else return default."""
        return next((p for pre, p in sorted(self.cfg.get('pool_prefixes', {}).items(), key=lambda kv: -len(kv[0])) if path.startswith(pre)), default)

    def send_stage(self, aid, dst, host, now, src=None):
        a = self.artifacts.get(aid)
        if a is None:
            raise ValueError(f"artifact '{aid}' is not registered (run: xctl stage register {aid} <path> --pool <pool>)")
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
        # Reload shared policy file when modified externally (e.g. from the web panel) before reading or writing back.
        try:
            m = os.stat(self.policy_path).st_mtime_ns if self.policy_path else None
            if m is not None and m != getattr(self, '_policy_m', None):
                self.policy, self._policy_m = json.load(open(self.policy_path)), m
        except (OSError, ValueError):
            pass

    def get_policy(self):
        self.policy_refresh()
        return dict(self.policy)

    # Keep the Hub API available to callers that use the profile helpers directly.
    _norm_mode = staticmethod(machine_policy.normalize_mode)
    _lookup_mode_map = staticmethod(machine_policy.lookup_mode_map)
    mode_settings = staticmethod(machine_policy.mode_settings)
    check_policy_revision = staticmethod(machine_policy.check_policy_revision)
    apply_policy_patch = staticmethod(machine_policy.apply_policy_patch)

    def _effective_host_mode(self, host):
        pmach = self.policy.get('machines') or {}
        twins_cfg = self.cfg.get('policy_twins') or POLICY_TWINS
        aliases = self.cfg.get('host_aliases') or POLICY_HOST
        twins = twins_cfg.get(host) or (aliases.get(host, host),)
        modes = []
        for k in twins:
            if isinstance(pmach.get(k), dict):
                m = self._norm_mode(pmach[k].get('mode'))
                if m in MODE_RANK:
                    modes.append(m)
        return min(modes, key=lambda m: MODE_RANK[m]) if modes else 'balanced'

    def agent_policy_overrides(self, host):
        """Return the active profile for the next agent heartbeat."""
        self.policy_refresh()
        if not self.policy:
            return {}
        key = (self.cfg.get('host_aliases') or POLICY_HOST).get(host, host)
        out = self.mode_settings(self.policy, host, self._effective_host_mode(host), key)
        return dict(out, policy_revision=self.policy.get('revision'))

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
        if set(body) - {'patch', 'actor', 'note', 'expect_revision', 'line_weights', 'max_cards', 'max_cards_meta', 'gpu_access'}:
            raise ValueError('Unknown policy fields')
        if 'expect_revision' in body:
            self.check_policy_revision(body['expect_revision'], self.policy.get('revision', 0))
        policy = copy.deepcopy(self.policy)
        aliases = self.cfg.get('host_aliases') or POLICY_HOST
        if 'patch' in body or 'line_weights' in body:
            patch = body.get('patch', {})
            if not isinstance(patch, dict) or ('line_weights' in body and 'lines' in patch):
                raise ValueError('Invalid policy patch')
            if 'line_weights' in body:
                if not isinstance(body['line_weights'], dict):
                    raise ValueError('Invalid line weights')
                patch = dict(patch, lines={k: {'weight': v} for k, v in body['line_weights'].items()})
            counts = collections.Counter(aliases.get(s.host, s.host) for s in self.slots.values() if s.index is not None)
            self.apply_policy_patch(policy, patch, aliases=aliases, counts=counts, actor=body.get('actor') or 'panel')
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

    # ------------------------------------------------------------ TaskArray / code snapshots / completion in hub_array.py (HubArrayMixin)

    # ------------------------------------------------------------ Agent uplink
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
                meta_s = f', meta={ih["meta_ms"]}ms' if ih.get('meta_ms') is not None else ''
                r_rounds = int(ih.get('resume_rounds') or 2)
                r_mb = float(ih.get('min_mb_s') if ih.get('min_mb_s') is not None else 12.0)
                r_meta = ih.get('meta_resume_ms')
                if r_meta is None and (ih.get('meta_ms') is not None or ih.get('meta_max_ms') is not None):
                    r_meta = 400.0
                meta_cond = f' and meta <= {float(r_meta):g}ms' if r_meta is not None else ''
                self.alert_line(
                    'scheduler',
                    f'[IO_DEGRADED: {host}] shared storage probe failed ({ih.get("path") or "NAS"}: {ih.get("mb_s")} MB/s{meta_s}'
                    f'{(", " + ih["err"]) if ih.get("err") else ""}); paused new dispatches to {host}'
                    f' (and peers on the same shared pool) until {r_rounds} consecutive rounds >= {r_mb:g} MB/s{meta_cond}.',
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
            except (KeyError, ValueError, TypeError) as e:      # Isolate malformed events so one bad event cannot block the uplink
                self.log('bad_event', host=host, error=repr(e)[:200], kind=ev.get('ev'))
        running = hb.get('running') or {}
        for aid, r in running.items():
            a = self.attempts.get(aid)
            if not a or a.host != host or a.state not in ALIVE:
                continue
            if a.stopping and aid not in self.killed:       # the Hub was restarted before the node got the command
                self.push(host, dict(cmd='kill', attempt=aid, reason='stopped before the Hub was restarted'))
            if r.get('pid') and a.state == 'starting':
                a.state, a.started_ts = 'running', r.get('t0') or now
            sm = a.samples
            for k, v in (('vram', r.get('vram_gib')), ('sm', r.get('busy')), ('cpu', r.get('cpu')), ('ram', r.get('pss_gib')),
                         ('cpu_now', r.get('cpu_now'))):           # Instantaneous CPU cores for idle CPU lending/restore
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
        fresh = int(hb.get('seq', 0)) > h.get('seq', -1) or int(hb.get('seq', 0)) <= 1     # Ignore stale out-of-order heartbeats for lost detection
        first_poll = 'seq' not in h
        h['seq'] = int(hb.get('seq', 0))
        if fresh:
            queued = {c.get('attempt') for c in self.pending_cmds(host) if c['cmd'] == 'run'}
            for a in list(self.attempts.values()):
                if (a.host == host and a.state in ALIVE and a.id not in running and a.id not in queued
                        and now - a.dispatched_ts > self.cfg.get('lost_grace_s', 5)):
                    self.end_attempt(a, None, now, 'lost: agent no longer reports it')
            if hb.get('elastic_yield') and running and not any(e.get('ev') == 'exit' for e in body.get('events') or ()):
                self._request_yield(host, hb, first_poll)
        self.dirty = True
        return self.pending_cmds(host)

    def _request_yield(self, host, hb, first_poll):
        """Use the acknowledged command queue. A request never starts a kill timer."""
        self.policy_refresh()
        key = (self.cfg.get('host_aliases') or POLICY_HOST).get(host, host)
        machines = self.policy.get('machines') or {}
        machine = machines.get(key) or machines.get(host) or {}
        access = (self.policy.get('gpu_access') or {}).get(key) or {}
        if first_poll:
            # Commands are in memory. Recover an undelivered request after a hub restart.
            for aid, row in hb['running'].items():
                a = self.attempts.get(aid)
                if (a and a.host == host and a.draining and a.state == 'running' and not row.get('yield_requested')
                        and a.reason == 'elastic_yield:' + str(row.get('yield_id'))):
                    a.draining, a.reason = False, ''
                    self.db.put_attempt(a)
        a = elastic_yield.select(host, hb, machine, access, self.attempts, self.tasks)
        if a:
            token = hb['running'][a.id]['yield_id']
            a.draining, a.reason = True, 'elastic_yield:' + token
            self.db.put_attempt(a)
            self.db.commit()  # The request must survive a restart before the job can exit.
            self.push(host, dict(cmd='yield', attempt=a.id, token=token, fraction=machine['yield_mem_frac']))
            self.log('elastic_yield_requested', host=host, attempt=a.id, slot=a.slot)

    def sync_slots(self, host, hb, now):
        cards = hb.get('cards') or {}
        seen = set()
        for idx, c in list(cards.items()) + [(None, {'tier': 'cpu', 'limit_gib': 0, 'state': 'up'})]:
            sid = f'{host}/{idx if idx is not None else "cpu"}'
            seen.add(sid)
            s = self.slots.get(sid) or Slot(sid, host, None if idx is None else str(idx), c.get('tier', 'cpu'))
            if idx is not None and isinstance(c.get('util'), (int, float)):      # Rolling GPU utilization window for stacking gate
                cu = self.card_util.setdefault(sid, [])
                cu.append((now, min(max(float(c['util']), 0.0), 100.0) / 100))
                while cu and now - cu[0][0] > CARD_UTIL_S:
                    cu.pop(0)
            host_qg = (self.cfg.get('host_quota_groups') or {}).get(host)
            eff_qg = (host_qg if host_qg is not None else hb.get('quota_group', '')) if idx is not None else ''
            new = dict(tier=c.get('tier', s.tier), vram=float(c.get('limit_gib', 0)), cap=float(c.get('cap_gib') or 0.0), pool=self.hosts[host]['pool'],
                       acquire_cost=float(c.get('acquire_cost', hb.get('acquire_cost', 0))), boot_s=float(hb.get('boot_s', 0)),
                       quota_group=eff_qg, release_idle_s=float(hb.get('release_idle_s', 600)))
            state = c.get('state', 'up')
            if state == 'absent':
                state = 'down'
            if s.state == 'booting' and state == 'acquirable':
                state = 'booting'      # Acquisition in progress; card not yet visible to agent
            elif s.state == 'booting':
                s.idle_since = None
            new['state'] = state
            if any(getattr(s, k) != v for k, v in new.items()) or sid not in self.slots:
                for k, v in new.items():
                    setattr(s, k, v)
                self.slots[sid] = s
                self.db.put_slot(s)
        for s in [s for sid, s in self.slots.items() if s.host == host and sid not in seen and not s.virtual]:      # the node no longer has this GPU
            if any(s.id in (a.slots or [a.slot]) for a in self.attempts.values() if a.state in ALIVE):
                s.state = 'down'
            else:
                del self.slots[s.id]
                self.db.del_slot(s.id)

    def on_event(self, host, ev, now):
        kind, a = ev.get('ev'), self.attempts.get(ev.get('attempt', ''))
        if a and a.host != host:
            return
        if kind == 'started' and a and a.state in ALIVE:
            a.state, a.started_ts = 'running', float(ev.get('ts') or now)
            a.cwd, a.notes = str(ev.get('cwd') or ''), [str(x)[:500] for x in ev.get('notes') or []][:5]
            self.db.put_attempt(a)
        elif kind == 'yield_declined' and a and a.state == 'running' and a.reason == 'elastic_yield:' + str(ev.get('token')):
            a.draining, a.reason = False, ''
            self.db.put_attempt(a)
            self.log('elastic_yield_declined', attempt=a.id, reason=ev.get('reason'))
        elif kind == 'exit' and a and a.state in ALIVE:
            if ev.get('receipt'):
                a.receipt.update(ev['receipt'])
                self.hv_report(a, ev['receipt'].get('halving'), now)
            self.end_attempt(a, ev.get('rc'), float(ev.get('ts') or now), ev.get('reason', ''),
                             proof=(ev.get('receipt') or {}).get('yield_checkpoint'))
            t = self.tasks.get(a.task)
            if t and elastic_yield.eligible(t):
                # After a lost ACK the agent may restart with only its exit outbox.
                # Never send that completed attempt back in the poll response.
                with self.cmd_lock:
                    self.cmds[host] = [c for c in self.cmds.get(host, []) if c.get('attempt') != a.id]
                self.db.commit()
        elif kind == 'strays':           # Agent cleaned up detached child processes (e.g. setsid/nohup workers)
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

    # ------------------------------------------------------------ Family circuit breaker (hub_breaker.py)
    def family_breaker(self, t, a, now):
        return self.breaker.record_failure(t, a, now)

    def family_autoresume(self, t, a, now):
        return self.breaker.autoresume(t, a, now)

    def prune_stale_holds(self, now):
        return self.breaker.prune_stale_holds(self.tasks, getattr(self, 'attempts', {}), now)

    def save_hold(self):
        return self.breaker.save_hold()

    # ------------------------------------------------------------ Colab provider adapter (providers/colab.py)
    def colab_auto_failed(self, t, a, now):
        return self.colab.colab_auto_failed(t, a, now)

    def colab_stage_result(self, t, a, now):
        return self.colab.colab_stage_result(t, a, now)

    def alert(self, msg, where='colab'):
        """Operations-log entry via the pluggable audit hook (production only, i.e. when `policy_path` is configured;
        tests never write real logs). Runs on a daemon thread so a slow deployment hook never blocks a hub round."""
        if not self.cfg.get('policy_path'):
            return
        threading.Thread(target=hooks.audit_log, args=('hub', msg), kwargs=dict(where=where), daemon=True).start()

    def alert_line(self, line, msg, where='hub', dedup=''):
        """Per-line alert: audit entry plus an operator notification via the pluggable notify hook."""
        ln = str(line or 'scheduler').strip() or 'scheduler'
        self.alert(f'[{ln}] {msg}', where)
        if not self.cfg.get('policy_path'):
            return
        meta = dict(line=ln, where=where)
        if dedup:
            meta.update(dedup=dedup, cooldown_min=360)
        threading.Thread(target=hooks.notify, args=('hub', msg), kwargs=meta, daemon=True).start()

    # ------------------------------------------------------------ Successive halving (rules in x_sched/gates/halving.py)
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
        """Evaluate halving groups on updates or every 30s; eliminated members are cancelled without retry/breaker penalties."""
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
            self.alert(f"Halving {g}: cancelled {len(es)} trailing config(s) at rung {es[0]['rung']:g}: "
                       + '; '.join(f"{e['task']} rank {e['rank']}/{e['n']}" for e in es[:8]) + ('...' if len(es) > 8 else ''), self.cfg.get('control_host', 'hub'))

    def hv_cancel(self, t, reason, now):
        """Cancel an eliminated halving member (or its downstream task), killing any live attempts."""
        if t.state in TERMINAL:
            return
        t.hdr['cancel_reason'] = 'eliminated: ' + reason[:200]
        self.finish_task(t, 'cancelled', now)       # Persists task state including hdr['halving_elim']
        self.port_wait.pop(t.id, None)
        self.dispatch_hold.pop(t.id, None)
        for a in self.attempts.values():
            if a.task == t.id and a.state in ALIVE and not a.stopping:
                a.stopping = True                   # Mark stopping so exit records as preempted without breaker penalties
                self.push(a.host, dict(cmd='kill', attempt=a.id, reason='halving: ' + reason[:160]))
                self.db.put_attempt(a)

    def save_hv(self):
        parent = os.path.dirname(self.hv_path) or '.'
        if not os.path.isdir(parent):
            return
        tmp = self.hv_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.hv.state, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.hv_path)

    def colab_blocked(self, fam, auto=True, now=None):
        return self.colab.colab_blocked(fam, auto=auto, now=now)

    def colab_block_text(self, fam, now=None):
        return self.colab.colab_block_text(fam, now=now)

    def colab_pkg_mib(self, t):
        return self.colab.colab_pkg_mib(t)

    def colab_needs(self, t, existing=True):
        return self.colab.colab_needs(t, existing=existing)

    def colab_script(self, t):
        return self.colab.colab_script(t)

    def env_lock_sha(self, tag, *, host='', expected_path=''):
        """Per-host verified environment lock hash, else the hash of envs/<tag>/lock.txt, or ''."""
        return env_locks.lock_sha(getattr(self, 'cfg', None) or {}, tag, host=host, expected_path=expected_path,
                                  cache=self.__dict__.setdefault('_env_lock_sha_cache', {}))

    def colab_env_block(self, tag):
        return self.colab.colab_env_block(tag)

    def colab_hard_block(self, t, cp, now=None):
        return self.colab.colab_hard_block(t, cp, now=now)

    def save_colab_fail(self):
        return self.colab.save_colab_fail()

    def fam_has_success(self, fam):
        """Return True if the family (or coarse calibration group) has at least one prior successful sample."""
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
        return self.colab.colab_auto_check(t, pools, rq, cp, slot_max, extra_in=extra_in, now=now)

    def drive_manifest(self, t):
        return self.colab.drive_manifest(t)

    def fam_eta(self, now):
        """Estimate per-family completion interval [eta_lo, eta_hi] from measured P50 duration, active/free slots, and upstream dependencies."""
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
        # Compute upstream families first so dependent families start after upstream ETAs
        while len(out) < len(fams):
            todo = [f for f in fams if f not in out and all(d in out for d in deps[f] if d in fams)]
            if not todo:                   # Break any dependency cycle using already-computed ETAs
                todo = [f for f in fams if f not in out]
            for f in todo:
                out[f] = self._fam_eta_one(f, fams[f], durs, free, now, out, deps[f])
        return out

    def _fam_eta_one(self, f, ts, durs, free, now, done_eta, deps):
        if True:
            pend = [t for t in ts if t.state == 'pending']
            runs = [a for a in self.attempts.values() if a.state in ALIVE and self.tasks.get(a.task) in ts]
            d = sorted(durs.get(f, []))[-20:]
            stats = self._runstats(now)
            family_keys = {fam_key(t) for t in ts if not (t.hdr or {}).get('measured_estimates_exempt')}
            entry = self._runstats_entry(stats, ts[0]) if len(family_keys) == 1 and all(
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
        """Fail ready tasks blocked by static config errors on every host for >= DOOM_AFTER_S (skips temporarily offline known pools)."""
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
                continue                                  # All hosts in pinned pool are currently offline; wait for reconnect
            ex = solver.explain(self.snap, t.id, now)
            rows = ex.get('hosts') or []
            if not rows or not all(str(r.get('reason') or '').startswith(DOOM_STATIC) for r in rows):
                continue
            rs = sorted({str(r['reason'])[:120] for r in rows})
            t.hdr['doomed'] = rs
            self.finish_task(t, 'failed', now)
            self.log('DOOMED', task=t.id, line=t.line, waited_min=round((now - ready_ts) / 60), reasons=rs)
            self.alert(f"[{t.line}] {t.id} waited {(now - ready_ts) / 60:.0f} min while blocked by static config on all hosts; marked failed: "
                       + '; '.join(rs)[:300] + ". Fix task header (pools/caps/artifact registration) then run xctl retry.", self.cfg.get('control_host', 'hub'))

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
            t.status.co_loc_oom_n = cn + 1
            if t.status.co_loc_oom is None:
                t.status.co_loc_oom = []
            t.status.co_loc_oom.append(dict(host=a.host, slot=a.slot, card=card, req=old, peak=obs, why=coloc_why, ts=round(now)))
            av = dict(t.status.co_loc_avoid_slots or {})
            av[a.slot] = round(now + 600.0)
            t.status.co_loc_avoid_slots = av
            transition_task(t, 'pending', now=now, reason='co_location_oom', allow_same=True)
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
        t.status.gpu_oom_n = n + 1
        if t.status.gpu_oom is None:
            t.status.gpu_oom = []
        t.status.gpu_oom.append(dict(host=a.host, slot=a.slot, card=card, old=old, new=new, peak=peak, ts=round(now)))
        transition_task(t, 'pending', now=now, reason='gpu_oom_escalate', allow_same=True)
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
        sib_note = f", and raised {sib_bumped} pending sibling shard(s)" if sib_bumped else ""
        self.alert(f"[{t.line}] {t.id} hit GPU OOM on {a.slot} ({card:g} GiB card); escalated VRAM {old:g}->{new:g} GiB and re-queued{sib_note} "
                   f"({n + 1}/{GPU_OOM_MAX}, free retry): {a.reason[9:90]}", self.cfg.get('control_host', 'hub'))
        return True

    def oom_free(self, a):
        """Do not consume retries on HOST_OOM protection kills up to 3 times per task (cap avoids infinite loops)."""
        if 'HOST_OOM' not in (a.reason or ''):
            return False
        return sum(1 for x in self.attempts.values() if x.task == a.task and 'HOST_OOM' in (x.reason or '')) <= 3

    def end_attempt(self, a, rc, now, reason, *, proof=None):
        if a.state not in ALIVE:
            return
        t = self.tasks.get(a.task)
        requested = a.draining and a.reason.startswith('elastic_yield:')
        yielded = requested and rc == 85 and t and t.state == 'running' and elastic_yield.confirmed(t, a, proof)
        rejected = False
        if yielded:
            t.hdr['_elastic_resume'] = dict(proof, gpu=a.gpu)
            a.ckpt_ts = proof['stamp'][3] / 1e9
            reason = 'elastic yield'
        elif t and elastic_yield.eligible(t) and rc != 0 and not a.stopping:
            # A fast failure or a lost exit must never trigger a cold restart.
            rejected = requested or rc == 85 or reason.startswith('elastic checkpoint rejected')
            if rejected and not reason.startswith('elastic checkpoint rejected'):
                reason = 'elastic checkpoint unconfirmed: ' + (reason or f'rc={rc}')
        a.finished_ts, a.rc, a.reason = now, rc, reason or ('' if rc == 0 else f'rc={rc}')
        is_host_oom = 'HOST_OOM' in (a.reason or '')
        if is_host_oom:
            a.receipt = dict(a.receipt or {}, failure_class='infra')
        preempted = yielded or (a.stopping and not is_host_oom)
        a.state = 'preempted' if preempted else 'lost' if reason.startswith('lost') else 'done' if rc == 0 else 'failed'
        self.gp_stamp(a)
        self.db.put_attempt(a)
        self.log('exit', attempt=a.id, host=a.host, rc=rc, state=a.state, reason=a.reason)
        if t and not a.array:
            other_live = [x.id for x in self.attempts.values() if x.task == t.id and x.id != a.id and x.state in ALIVE]
            if other_live:
                self.log('STALE_ATTEMPT_EXIT_IGNORED', task=t.id, attempt=a.id, other_live=other_live)
                if t.state == 'pending':
                    transition_task(t, 'running', now=now, reason='stale_attempt_heal')
                    self.db.put_task(t)
                return
            try:
                cur_seq = int(str(a.id).rsplit('~', 1)[1]) if '~' in str(a.id) else 0
            except ValueError:
                cur_seq = 0
            min_seq = int((t.hdr or {}).get('_min_attempt_seq') or 0)
            if cur_seq and min_seq and cur_seq < min_seq:
                self.log('STALE_ATTEMPT_EPOCH_IGNORED', task=t.id, attempt=a.id, cur_seq=cur_seq, min_seq=min_seq)
                return
        if rejected:
            if t.state == 'running':
                self.finish_task(t, 'failed', now, reason='elastic_checkpoint_unconfirmed')
            return
        stage_fail = self.colab_stage_result(t, a, now)
        self.colab_auto_failed(t, a, now)
        if a.state == 'failed' and not stage_fail and not is_host_oom and not a.reason.startswith(('GPU_OOM', 'CO_LOCATION_OOM')):
            self.family_breaker(t, a, now)
        elif a.state == 'done':
            self.family_autoresume(t, a, now)
        if a.state == 'lost':
            self.log('lost', attempt=a.id, host=a.host)
            if t and t.state not in (*TERMINAL, 'verifying_outputs') and a.reason.startswith(STATIC_LOST_PREFIXES):
                # Static archive errors (unsafe path / sha mismatch) are host-independent; fail immediately
                self.finish_task(t, 'failed', now, reason='static_lost')
                return
            if a.reason.startswith('lost: needs_files missing on host: '):
                for _mf in a.reason.split(':', 2)[-1].strip().split(','):
                    _mf = _mf.strip()
                    if _mf:
                        self.host_missing_files[(a.host, *workdir.placed(t and t.hdr, [_mf]))] = now + 300
            if t and a.reason.startswith(('lost: needs_files missing', 'lost: env ', 'lost: code snapshot', 'lost: workdir missing', 'lost: cannot start')) and t.state not in (*TERMINAL, 'verifying_outputs'):
                if not self.exclude_host(t, a.host, a.reason, now):
                    return
        self.fam_add(a, now)
        if not t or t.state in TERMINAL:
            return
        if t.state == 'verifying_outputs' and a.state != 'done':
            # Never revert a task already verifying outputs back to pending due to a stale attempt exit
            self.log('STALE_ATTEMPT_IGNORED_VERIFYING', task=t.id, attempt=a.id, state=a.state, reason=a.reason)
            return
        if a.array:
            for i, it in enumerate(self.items.get(t.id, [])):
                if it['state'] == 'leased' and it['worker'] == a.id:
                    if not preempted and a.state != 'lost' and not self.oom_free(a):   # First 3 HOST_OOM yields do not consume item retries
                        it['tries'] += 1
                    it.update(worker=None, state='failed' if it['tries'] > t.max_retries else 'todo')
                    self.db.put_item(t.id, i, it)
            self.check_array(t, now)
        elif a.state == 'done':
            self.finish_successful_task(t, a.host, now, started_ts=a.started_ts)
        elif a.state == 'failed' and self.breaker.hopeless(t, a):
            self._give_up(t, a.host, now, 'family_hold')
        else:
            # Billable kind=api tasks count every non-preempted retry against max_retries to prevent runaway API spend.
            is_api = task_kind(t) == 'api' and not a.array
            if is_api and not preempted:
                t.tries += 1
                if t.tries > t.max_retries:
                    self.log('API_RETRY_CAP_EXCEEDED', task=t.id, tries=t.tries, max_retries=t.max_retries,
                             state=a.state, reason=(a.reason or '')[:160])
                    self._give_up(t, a.host, now, 'api_retry_cap_exceeded')
                    return
            # Quick non-zero exit (<120s, excluding HOST_OOM) indicates host/env incompatibility: exclude host and re-queue.
            quick = a.state == 'failed' and 'HOST_OOM' not in a.reason and a.started_ts and (a.finished_ts or now) - a.started_ts < self.cfg.get('quick_fail_s', 120)
            if stage_fail and a.state == 'failed':
                # Transient Colab stage/env errors (rc 76/79): re-queue without consuming retries; family backoff diverts to local hosts.
                transition_task(t, 'pending', now=now, reason='colab_stage_fail', allow_same=True)
                self.db.put_task(t)
                self.dirty = True
                return
            if a.state == 'failed' and a.reason.startswith(('GPU_OOM', 'CO_LOCATION_OOM')) and self.gpu_oom_escalate(t, a, now):
                return
            # Global hard cap on failed/lost attempts (excludes preemptions; reset by op_retry) to stop infinite retry storms.
            if a.state in ('failed', 'lost') and not self.oom_free(a):
                bad_n = int(t.status.bad_attempts or 0) + 1
                t.status.bad_attempts = bad_n
                cap = int(self.cfg.get('max_total_attempts', max(12, (t.max_retries + 1) * 4)))
                if bad_n >= cap:
                    self.log('ATTEMPT_CAP_EXCEEDED', task=t.id, bad_attempts=bad_n, cap=cap, reason=(a.reason or '')[:160])
                    self._give_up(t, a.host, now, 'attempt_cap_exceeded')
                    return
            ps_info = t.status.pin_softened
            if (a.state == 'failed' and t.pools is None and isinstance(ps_info, dict)
                    and ps_info.get('orig') and self.pool_of.get(a.host) not in ps_info['orig']
                    and (_CRED_FAIL_RE.search(a.reason or '')
                         or (quick and (is_api or 'sealed_data' in (ps_info.get('tokens') or []))))):
                orig_pools = list(ps_info['orig'])
                t.pools = orig_pools
                t.status.pin_restored = dict(orig=orig_pools, failed_host=a.host,
                                             reason=(a.reason or '')[:160], ts=round(now))
                t.status.clear_field('pin_softened')
                self.log('PIN_SOFTEN_RESTORED', task=t.id, orig=orig_pools,
                         failed_host=a.host, reason=(a.reason or '')[:160])
                transition_task(t, 'pending', now=now, reason='pin_soften_restored', allow_same=True)
                self.db.put_task(t)
                self.dirty = True
                return
            if quick:
                if self.exclude_host(t, a.host, 'quick fail ' + a.reason, now, fail_if_none=False):
                    transition_task(t, 'pending', now=now, reason='quick_fail_requeue', allow_same=True)
                    self.db.put_task(t)
                    return
                if a.rc in (126, 127):          # Command not found or not executable: this host will not find it next time either
                    t.tries = t.max_retries
            if a.state == 'failed' and not self.oom_free(a) and not is_api:            # First 3 HOST_OOM kills do not consume retries
                t.tries += 1
            if t.tries > t.max_retries:
                self._give_up(t, a.host, now, 'retries_exhausted')
            else:
                transition_task(t, 'pending', now=now, reason=f'requeue:{a.state}', allow_same=True)
                self.db.put_task(t)
        self.dirty = True

    def _give_up(self, t, host, now, reason):
        """End a job that has failed for good, and bring home what it has written so far."""
        self.finish_task(t, 'failed', now, reason=reason)
        try:
            self.on_task_failed_partial(t, host, now)
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    # ------------------------------------------------------------ Per-round solver loop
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

    @staticmethod
    def _runstats_entry_with_level(stats, t):
        """Exact family stats if >=2 samples, else coarse calib_key fallback. Returns (entry, from_coarse)."""
        if not stats:
            return {}, False
        fk = fam_key(t)
        exact = (stats.get('families') or {}).get(fk) or {}
        if (exact.get('n_done') or 0) >= 2 or ((exact.get('vram_gib') or {}).get('n') or 0) >= 2:
            return exact, False
        coarse = (stats.get('coarse') or {}).get(calib_key(fk)) or {}
        if coarse and ((coarse.get('n_done') or 0) >= 2 or ((coarse.get('vram_gib') or {}).get('n') or 0) >= 2 or (coarse.get('cpu_n') or 0) >= 3):
            return coarse, True
        if exact:
            return exact, False
        return coarse, bool(coarse)

    @classmethod
    def _runstats_entry(cls, stats, t):
        """Exact family stats if >=2 samples, else coarse calib_key fallback."""
        return cls._runstats_entry_with_level(stats, t)[0]

    def _measured_estimates(self, t, rq, entry, *, adjust_vram=False, from_coarse=False):
        hdr = t.hdr or {}
        if hdr.get('measured_estimates_exempt'):
            return t.est_s, rq
        est_s = (entry.get('dur_s') or {}).get('p50') or t.est_s
        p95 = (entry.get('vram_gib') or {}).get('p95') or 0
        vram = round(p95 * 1.2, 3)
        strict = str(hdr.get('vram_strict') or '').strip().lower() in ('1', 'true', 'yes')
        vram_diff_big = max(vram, t.req.vram) > 2.0 * min(vram, t.req.vram) + 1.0
        coarse_up = bool(from_coarse and vram > t.req.vram)
        use_vram = (adjust_vram and hdr.get('_measured_vram') and vram > 0 and t.req.vram > 0 and not strict
                    and not t.exclusive and not hdr.get('gpu_oom_n') and not hdr.get('gpu_oom_sibling_from')
                    and vram_diff_big and not coarse_up)
        if use_vram:
            rq = dataclasses.replace(rq, vram=vram)
        # GPU job historical CPU soft-calibration (floor 2 cores, opt-out via # cpu_strict=1)
        cpu_strict = str(hdr.get('cpu_strict') or '').strip().lower() in ('1', 'true', 'yes')
        cpu_p95 = entry.get('cpu_avg_p95') or 0
        cpu_n = int(entry.get('cpu_n') or 0)
        if (adjust_vram and rq.vram > 0 and not t.exclusive and not cpu_strict
                and cpu_n >= 3 and cpu_p95 > 0 and rq.cpu >= 6.0):
            cpu_floor = float(self.cfg.get('gpu_cpu_measured_min', 2.0))
            cal_cpu = max(cpu_floor, float(math.ceil(float(cpu_p95) * FAM_CPU_MARGIN)))
            if cal_cpu < rq.cpu and rq.cpu >= 2.0 * float(cpu_p95):
                rq = dataclasses.replace(rq, cpu=round(cal_cpu, 2))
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
                             hint='verify workload vs family history; set # measured_estimates_exempt=<reason> to keep declared values')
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
                hosts[s.host] = HostV(s.host, s.pool, float(self.cfg.get('virtual_cpu', 8)), 0.0, False, frozenset({'keeps_files'}))
        running = [a for a in self.attempts.values() if a.state in ALIVE]
        # Self-heal non-array tasks that have a live worker attempt so solver never double-dispatches
        live_single_tasks = {a.task for a in running if not a.array}
        for _tid in live_single_tasks:
            _tk = self.tasks.get(_tid)
            if _tk is not None and _tk.state == 'pending':
                _tk.state = 'running'
                self.db.put_task(_tk)
                self.log('TASK_STATE_HEALED_RUNNING', task=_tid)
        self.eff_state, self.switched_off = {}, set()      # Effective slot state seen by solver (reflects policy gpu_access); exported in publish()
        busy = collections.Counter(sid for a in running for sid in (a.slots or [a.slot]))
        # Do not immediately refill the yielded GPU while its external user is still there.
        yielding = {a.slot for a in running if a.draining and a.reason.startswith('elastic_yield:')}
        for task in self.tasks.values():
            resume = task.hdr.get('_elastic_resume')
            if task.state == 'pending' and resume:
                hb = (self.hosts.get(resume['host']) or {}).get('hb') or {}
                card = (hb.get('cards') or {}).get(resume['gpu']) or {}
                if card.get('observed_external_gib') != 0:
                    yielding.add(f"{resume['host']}/{resume['gpu']}")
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
                s.state = 'acquirable'      # Acquisition timed out; return slot and re-queue unacked attempts
                self.db.put_slot(s)
                for a in running:
                    if s.id in (a.slots or [a.slot]) and a.state == 'starting' and not a.acked:
                        self.end_attempt(a, None, now, 'lost: acquire timed out')
            state = 'down' if s.state == 'acquirable' and self.cool.get(s.id, 0) > now else s.state
            if s.id in yielding and state == 'up':
                state = 'down'
            pk = (self.cfg.get('host_aliases') or POLICY_HOST).get(s.host, s.host)        # Normalize host alias to canonical policy key
            setting = access.get(pk, {}).get(str(s.index), {}) if s.index is not None else {}
            if setting.get('state', 'use') != 'use':
                self.switched_off.add(s.id)
                state = 'reclaim' if setting.get('evict') == 'now' and setting.get('confirmed') is True else 'down'
            mc = ((active_policy.get('machines') or {}).get(pk) or {}).get('max_cards')
            if (mc is not None and s.index is not None and not busy[s.id]
                    and len({sid for a in running if a.host == s.host and a.gpu is not None for sid in (a.slots or [a.slot])}) >= int(mc)):
                state = 'down'
            ov = (self.cfg.get('slot_overrides') or {}).get(s.id) or {}      # Optional per-slot VRAM cap / resumable-only override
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
            # Use family-calibrated Req as baseline for live accounting (own telemetry samples still take precedence in solver.demand).
            age = now - (a.started_ts or now)
            ck = calib_key(fam_key(t))
            cal_rq = self.calibrated(t, fam_vram.get(ck), fam_ram.get(ck), fam_cpu.get(ck))
            D = solver.demand(cal_rq, age, a.samples)
            vram_strict = str((t.hdr or {}).get('vram_strict') or '').strip().lower() in ('1', 'true', 'yes')
            packed_k = int((t.hdr or {}).get('packed') or 0)
            tkind = task_kind(t)
            has_gpu_compute = any(float(x) >= 0.05 for x in ((a.samples or {}).get('sm') or ()))
            if t.exclusive:
                D = Req(max(t.req.vram, D.vram), 1.0, D.cpu, D.ram, D.gpus)
            elif cal_rq.vram > 0 and (vram_strict or packed_k > 1 or tkind in solver.HEAVY_KINDS or not has_gpu_compute):
                floor_v = t.req.vram if vram_strict else cal_rq.vram
                if D.vram < floor_v:
                    D = Req(floor_v, D.sm, D.cpu, D.ram, D.gpus)
            D = self.cpu_upward_adjust(a, t, D, age, cpu_cal=cal_rq.cpu < t.req.cpu)
            D = self.cpu_lend_adjust(a, t, D, now)
            self.booked[a.id] = D
            rs = (a.samples or {}).get('ram')
            if rs and t.req.ram > 0 and age >= solver.DEFAULTS['measure_after_s']:
                x = sorted(rs)[min(len(rs) - 1, int(0.95 * len(rs)))] / t.req.ram
                if x > RAM_OVER_X:
                    self.ram_over[a.id] = round(x, 2)
            est_s, _ = self._measured_estimates(t, t.req, self._runstats_entry(stats, t))
            runs.append(RunV(a.id, a.task, a.slot, a.host, t.line, t.priority, D, a.started_ts or a.dispatched_ts, est_s,
                             t.filler, t.exclusive, t.resumable, a.ckpt_ts, a.array, a.draining, a.stopping, t.fairness_group,
                             family=fam_key(t), est_known=bool(est_s != t.est_s or (t.hdr or {}).get('est_s') or (t.hdr or {}).get('est_h')),
                             kind=task_kind(t), slots=tuple(a.slots) if a.slots else (a.slot,)))
        alive = {a.id for a in running}
        for aid in [x for x in self.cpu_lend if x not in alive]:      # Release CPU loan entries once attempt ends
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
            # Only pending tasks (or running TaskArrays) enter the solver; post-run states like verifying_outputs are never re-dispatched
            if t.state != 'pending' and not (t.state == 'running' and t.items):
                self.port_wait.pop(t.id, None)
                continue
            if t.family in self.fam_hold:
                continue                                   # Family held by circuit breaker; wait for xctl family resume
            parents = [self.tasks.get(p) for p in t.after]
            if any(p is not None and p.hdr.get('halving_elim') for p in parents):     # Parent eliminated by successive halving
                cut, parents = self.hv.parent_gate(t, parents, self.tasks)
                if cut:
                    self.hv_cancel(t, cut, now)
                    self.log('HALVING_ELIM', task=t.id, group=t.hdr['halving_elim'].get('group'),
                             cascade_of=t.hdr['halving_elim'].get('cascade_of'), reason=cut)
                    continue
            if lost := [p.id for p in parents if p is not None and p.state in ('failed', 'cancelled')]:
                t.tries = t.max_retries + 1
                self.finish_task(t, 'failed', now, reason=f'after:{lost[0]}')
                continue
            output_wait = [p.id for p in parents if p is not None and p.state in ('verifying_outputs', 'outputs_missing')]
            if output_wait and t.hdr.get('sync_wait') != output_wait[:5]:
                t.hdr['sync_wait'] = output_wait[:5]
                self.log('SYNC_GATE_WAIT', task=t.id, parents=output_wait[:5])
            if not all(p is None or p.state == 'done' for p in parents):
                continue
            pend = sync_gate(parents, now)            # Wait while upstream outputs are still being measured/registered
            if pend:
                if t.hdr.get('sync_wait') != pend[:5]:
                    t.hdr['sync_wait'] = pend[:5]
                    self.log('SYNC_GATE_WAIT', task=t.id, parents=pend[:5])
                continue
            if t.hdr.pop('sync_wait', None) is not None:
                self.log('SYNC_GATE_PASS', task=t.id)
            pools = frozenset(t.pools) if t.pools is not None else None
            _nf = workdir.placed(t.hdr, t.hdr.get('needs_files') or [])
            if _nf and self.host_missing_files:
                _nf = [f for f in _nf if not (self.relay.enabled and self.replicas.get(f'work-static:{t.line}:{f}'))]      # the relay brings these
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
            if dep_local_active and not port and not gate_relaxed:          # Portable tasks treat dep_local as soft preference below
                phosts = {self.done_host.get(p) for p in t.after}
                local = {(self.pools_of.get(h) or [self.pool_of.get(h, 'pool:' + h)])[0] for h in phosts if h}
                # Expand parent locality across shared-FS sibling pools (relay.shared_fs) so explicit multi-pool
                # shared-FS pins are never shrunk to only the parent's single host pool.
                for grp in ((self.cfg.get('relay') or {}).get('shared_fs') or ()):
                    gpools = set(grp.get('pools') or ()) if isinstance(grp, dict) else set()
                    if gpools and (local & gpools):
                        local |= gpools
                if COLAB_POOL in local:              # Colab parent outputs land on hub-host XP_WORK
                    local.add(COLAB_RELAY_POOL)
                if local:
                    # Explicit hard pool pins take precedence over parent locality so a pinned task is not diverted off its data pool.
                    if pools is None:
                        pools = frozenset(local)
                    elif local & pools:
                        pools = frozenset(local & pools)
            prefer, extra_in = frozenset(t.prefer), ()
            if t.hdr.get('dep_prefer') == '1' or ((port or gate_relaxed) and dep_local_active):   # Treat parent pool as soft preference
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
            if port:                                      # Portable task: resolve checkpoints/artifacts/envs as relayable inputs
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
                if extra_in:                              # Restrict to relay-reachable pools or pools holding all inputs
                    have = frozenset.intersection(*[frozenset(self.replicas.get(x) or {}) for x in extra_in])
                    reach = frozenset(p for p in allp if self.relay.reachable(p)) | have
                    # Colab can receive work inputs via hub-host and rebuild envs on VM (final check in colab_auto_check/colab_hard_block)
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
            if not port and t.after:                      # Inherit parent declared # outputs= for artifact locality
                inh_ids, inh_pools, inh_pref = self.inherit_after_outputs(t, parents, now)
                if inh_pref:
                    prefer = prefer | inh_pref
                if inh_ids:
                    merged_extra = tuple(x for x in list(extra_in) + list(inh_ids) if x not in t.artifacts_in)
                    extra_in = tuple(dict.fromkeys(merged_extra))
                    if extra_in and self.relay.enabled:
                        allp = frozenset(self.pool_of.values())
                        have = frozenset.intersection(*[frozenset(self.replicas.get(x) or {}) for x in extra_in])
                        reach = frozenset(p for p in allp if self.relay.reachable(p)) | have
                        if COLAB_POOL in allp:
                            reach = reach | {COLAB_POOL}
                        pools = (pools if pools is not None else allp) & reach
                if inh_pools:
                    if pools is None:
                        pools = inh_pools
                    elif pools & inh_pools:
                        pools = frozenset(pools & inh_pools)
            rows = self.items.get(t.id)
            todo = sum(r['state'] == 'todo' for r in rows) if rows else 1
            leased = sum(r['state'] == 'leased' for r in rows) if rows else 0
            ck = calib_key(fam_key(t))
            rq = self.calibrated(t, fam_vram.get(ck), fam_ram.get(ck), fam_cpu.get(ck))     # Calibrate VRAM/RAM/CPU from family measurements
            rs_entry, rs_coarse = self._runstats_entry_with_level(stats, t)
            est_s, rq = self._measured_estimates(t, rq, rs_entry, adjust_vram=True, from_coarse=rs_coarse)
            if rq is not t.req:
                self.calib[t.id] = rq
            caps = frozenset(t.requires_cap) | {cap for key, cap in (('workdir', 'workdir'), ('code_dir', 'keeps_files')) if t.hdr.get(key)}
            if _llm_serve_hardcodes_127_0_0_1(t):
                caps = caps | {'loopback_127_0_0_1'}
            if any_drive_probed and (script_needs_drive(t.script) or COLAB_POOL in (t.artifacts_in or ())):
                caps = caps | {'drive'}
            c_why[t.id] = why_c = self.colab_auto_check(t, pools, rq, cp, cmax, extra_in, now)     # Precompute auto-Colab eligibility outside solver loop
            if not why_c:
                c_auto.add(t.id)
                caps = caps | {'colab', COLAB_AUTO}
            elif 'colab' in caps:
                hb = self.colab_hard_block(t, cp, now)     # Enforce hard Colab checks for explicit colab tasks too
                if hb:
                    c_why[t.id] = 'explicit colab blocked: ' + hb
                    caps = caps - {'colab'}
                    pools = frozenset((pools if pools is not None else set(self.pool_of.values())) - {COLAB_POOL})
            csha = t.hdr.get('code_sha')
            if csha and self.code_bytes(csha) > 0:          # Include code snapshot as a costed input for stage_plan
                extra_in = extra_in + ('code:' + csha,)
            thosts = frozenset(t.hdr['target_hosts']) if (t.hdr or {}).get('target_hosts') else None
            if resume := t.hdr.get('_elastic_resume'):
                owner = resume['host']
                if not ((self.hosts.get(owner) or {}).get('hb') or {}).get('elastic_yield'):
                    continue
                thosts = frozenset([owner]) if thosts is None else thosts.intersection([owner])
            av_map = (t.hdr or {}).get('co_loc_avoid_slots') or {}
            av_slots = frozenset(k for k, exp in av_map.items() if float(exp or 0) > now)
            ready.append(TaskV(t.id, t.line, t.priority, rq, t.submit_ts, t.filler, t.exclusive, t.resumable, t.fairness_group,
                               pools, prefer, caps,
                               tuple(t.artifacts_in) + extra_in, est_s, t.privacy_tier, bool(rows), todo, leased, workers[t.id], t.max_workers,
                               family=fam_key(t), kind=task_kind(t), hosts=thosts, avoid_slots=av_slots))
        self.colab_auto, self.colab_why = frozenset(c_auto), c_why
        self._colab_static = {k: v for k, v in self._colab_static.items() if k in c_why}
        # 4th tuple element indicates whether the artifact can be staged via relay
        arts = {k: (a.bytes, a.privacy_tier, frozenset(a.whitelist) if a.whitelist else None, self.stageable(k, a)) for k, a in self.artifacts.items()}
        reps = {k: frozenset(v) for k, v in self.replicas.items()}
        cpools = self.code_pools()
        for tv in ready:
            for x in tv.artifacts_in:
                if x.startswith('code:') and x not in arts:
                    sha = x[5:]
                    arts[x] = (self.code_bytes(sha), 'normal', None, False)
                    reps[x] = frozenset({self.cfg.get('colab_relay_pool', COLAB_RELAY_POOL)} | cpools.get(sha, set()))
        # Prefer measured relay bandwidth (and direct/shared bypasses); fall back to static hub.json['bw']
        bw = self.relay.bw_table() if self.relay.enabled else {}
        for k, v in (self.cfg.get('bw') or {}).items():
            if not self.relay.enabled or (k not in self.relay.bw and f'{k}@direct' not in bw and f'{k}@shared' not in bw):
                bw[k] = v
        quotas = dict(self.cfg.get('quotas', {}))
        bk = self.policy.get('booking') or {}
        group_cards = bk.get('group_cards') if isinstance(bk.get('group_cards'), dict) else {}
        bqg = self.cfg.get('booking_quota_group')
        b_cards = bk.get('account_cards')
        if bqg and isinstance(b_cards, int) and not isinstance(b_cards, bool) and b_cards >= 0 and bqg not in group_cards:
            quotas[bqg] = b_cards
        for grp, gcap in group_cards.items():
            if isinstance(grp, str) and isinstance(gcap, int) and not isinstance(gcap, bool) and gcap >= 0:
                quotas[grp] = gcap
        for mname, mcfg in (self.policy.get('machines') or {}).items():
            if isinstance(mcfg, dict) and mname in quotas and mname not in group_cards:
                mc = mcfg.get('max_cards')
                if isinstance(mc, int) and not isinstance(mc, bool) and mc >= 0:
                    quotas[mname] = mc
        ps_merged = {tier: dict(fmap) for tier, fmap in (stats.get('paired_slowdown') or {}).items()}
        for tier, fbmap in (stats.get('paired_slowdown_fallback') or {}).items():
            dst = ps_merged.setdefault(tier, {})
            for k, v in (fbmap or {}).items():
                dst.setdefault(k, v)
        return Snapshot(tuple(slots), hosts, tuple(ready), tuple(runs), quotas,
                        dict(self.policy.get('line_weights', {})), arts, reps,
                        frozenset(self.staging), bw, dict(self.cfg.get('tier_speed', {})),
                        self.solver_params(now, active_policy), self.thru_stats(now),
                        fam_sm=self.family_sm(running), slot_util=self.slot_util(now), desc=self.descendants(),
                        paired_slowdown=ps_merged)

    def code_bytes(self, sha):
        """Return cached size in bytes of code snapshot <sha>.tgz, or 0 if absent."""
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
        """Map code_sha -> pools that have already cached and started a task with that snapshot."""
        out = collections.defaultdict(set)
        for a in self.attempts.values():
            t = self.tasks.get(a.task)
            sha = t.hdr.get('code_sha') if t else None
            if sha and a.started_ts and not (a.reason or '').startswith('lost: code snapshot'):
                p = self.pool_of.get(a.host)                 # Count host-local pool only (agents cache in local home)
                if p:
                    out[sha].add(p)
        return out

    def _receipt_gpu_busy(self, rec_path):
        """Read measured gpu_busy (0..1) from a local perf_receipt file with in-memory TTL caching."""
        rp = str(rec_path or '').strip()
        if not rp:
            return None
        cache = self.__dict__.setdefault('_rec_busy_cache', {})
        now = time.time()
        root = str(self.cfg.get('workspace') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        full = rp if os.path.isabs(rp) else os.path.join(root, rp)
        hit = cache.get(full)
        if hit is not None and (now - hit[0]) < 300.0:
            return hit[1]
        val = None
        try:
            with open(full, encoding='utf-8', errors='replace') as f:
                for line in f:
                    s = line.strip()
                    if s.startswith('#') or (':' not in s and '\uff1a' not in s):
                        continue
                    k, _, v = s.replace('\uff1a', ':', 1).partition(':')
                    if k.strip().lower().replace('/', '_') == 'gpu_busy':
                        m = re.search(r'(\d+(?:\.\d+)?)\s*(%)?', v or '')
                        if m:
                            x = float(m.group(1)) / (100.0 if m.group(2) or float(m.group(1)) > 1 else 1.0)
                            if 0.0 < x <= 1.0:
                                val = round(x, 3)
                        break
        except OSError:
            val = None
        cache[full] = (now, val)
        return val

    def family_sm(self, running):
        """Estimate family average GPU busy ratio for stacking decisions.

        Requires >=2 runtime samples to prove lightweight (< heavy_sm), while a single high-SM sample
        or perf_receipt gpu_busy prior immediately marks a family heavy (>= heavy_sm).
        """
        hsm = float((self.cfg.get('solver') or {}).get('heavy_sm', solver.DEFAULTS['heavy_sm']))
        vals = collections.defaultdict(list)
        for (f, _tier), st in self.fam.items():
            if f:
                vals[f].extend(st.get('sm') or [])
        for a in running:
            t = self.tasks.get(a.task)
            v = (a.receipt or {}).get('gpu_busy_ratio')
            if t and t.family and isinstance(v, (int, float)):
                vals[fam_key(t)].append(v)
        out = {}
        for f, v in vals.items():
            if not v:
                continue
            avg = round(sum(v) / len(v), 3)
            if len(v) >= 2 or avg >= hsm:
                out[f] = avg
        # Seed high-SM priors (>= heavy_sm) from perf_receipt for active families without runtime samples yet.
        rec_sm = {}
        for t in self.tasks.values():
            if t.state in TERMINAL:
                continue
            fk = fam_key(t)
            if not fk or fk in out:
                continue
            rv = (t.hdr or {}).get('receipt_gpu_busy')
            if rv is None and (t.hdr or {}).get('perf_receipt'):
                rv = self._receipt_gpu_busy(t.hdr['perf_receipt'])
                if rv is not None:
                    t.hdr['receipt_gpu_busy'] = rv
            if isinstance(rv, (int, float)) and hsm <= float(rv) <= 1.0:
                rec_sm[fk] = max(rec_sm.get(fk, 0.0), round(float(rv), 3))
        out.update(rec_sm)
        return out

    def slot_util(self, now):
        """Return rolling average GPU utilization (0..1) over CARD_UTIL_S per slot; omits slots without fresh samples."""
        out = {}
        for sid, cu in self.card_util.items():
            xs = [u for ts, u in cu if now - ts <= CARD_UTIL_S]
            if xs:
                out[sid] = round(sum(xs) / len(xs), 3)
        return out

    def descendants(self):
        """Count active transitive downstream tasks (via after) per task for critical-path priority."""
        ch = collections.defaultdict(list)
        for t in self.tasks.values():
            if t.state not in TERMINAL:
                for p in t.after:
                    ch[p].append(t.id)
        memo = {}
        def walk(n):
            if n in memo:
                return memo[n]
            memo[n] = acc = set()          # Guard against accidental cycles (admit already rejects cycles)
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
        """Adjust CPU accounting upward to match actual usage (or initial cpu_granted if not calibrated downward)."""
        if (self.cfg.get('cpu_upward') or {}).get('enabled') is False:
            return D
        r = a.receipt or {}
        granted = float(r.get('cpu_granted') or 0)
        samples = (a.samples or {}).get('cpu_now') or []
        P = solver.DEFAULTS
        if age < P['measure_after_s']:
            if not cpu_cal and len(samples) < 3 and granted > D.cpu:
                return Req(D.vram, D.sm, round(granted, 2), D.ram, D.gpus)
            if len(samples) >= 3:
                xs = sorted(samples[-40:])
                actual = round(xs[min(len(xs) - 1, int(0.95 * len(xs)))] * P['margin'], 2)
                if actual > D.cpu:
                    return Req(D.vram, D.sm, actual, D.ram, D.gpus)
            return D
        if len(samples) >= 3:
            xs = sorted(samples[-40:])
            actual = round(xs[min(len(xs) - 1, int(0.95 * len(xs)))] * P['margin'], 2)
        elif isinstance(r.get('cpu_cores_avg'), (int, float)):
            actual = round(float(r['cpu_cores_avg']) * P['margin'], 2)
        else:
            return D
        if actual > D.cpu:
            return Req(D.vram, D.sm, actual, D.ram, D.gpus)
        return D

    def cpu_lend_adjust(self, a, t, D, now):
        """Lend unused CPU accounting from steady-state GPU tasks (avg < frac * granted) and restore when usage rebounds."""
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
            return Req(D.vram, D.sm, min(D.cpu, st['lent']), D.ram, D.gpus)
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
            return Req(D.vram, D.sm, lent, D.ram, D.gpus)
        return D

    def family_vram(self, running, now):
        """Estimate family VRAM demand (GiB) from >=3 runtime/receipt peaks via robust_peak (opt out with # vram_strict=1)."""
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
        """Peak host RAM (GiB) for an attempt from telemetry samples and receipt host_pss_peak_gib (<=0.05 treated as unmeasured)."""
        vs = list((a.samples or {}).get('ram') or []) + [(a.receipt or {}).get('host_pss_peak_gib')]
        vs = [v for v in vs if isinstance(v, (int, float))]
        return max(vs) if vs and max(vs) > 0.05 else None

    def fam_add(self, a, now):
        """Record a finished attempt into family calibration samples (done tasks need >=fam_min_done_s with valid peaks; others >=FAM_MIN_RUN_S)."""
        if not (a.receipt and a.slot in self.slots):
            return
        dur = (a.finished_ts or now) - (a.started_ts or now)
        min_s = float(self.cfg.get('fam_min_done_s', FAM_MIN_DONE_S)) if a.state == 'done' else FAM_MIN_RUN_S
        if dur < min_s:
            return
        vp = None if a.receipt.get('vram_unattributed') else a.receipt.get('vram_peak_gib')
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
        self.fam_new[a.id] = (a.finished_ts or now, doc)      # Flushed to SQLite samples table (14d retention)

    def fam_merge(self, doc):
        f = self.fam.setdefault((doc['f'], doc['tier']), {})
        for k in ('vram', 'sm', 'ram', 'cpu'):
            v = doc.get(k)
            if isinstance(v, (int, float)):
                f.setdefault(k, []).append(v)
                del f[k][:-500]

    # ------------------------------------------------------------ Sample persistence / calibration in hub_metrics.py (HubMetricsMixin)

    def legacy_machines_pin(self, t):
        """Return True if pool restriction came from --machines rather than explicit --pools."""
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
        starts only from ready_ts = max(submit_ts, max(parent.finished_ts)) after all parents are done.
        Where pins need no reason (pin_gate_mode 'off', the default), they hold."""
        for t in self.tasks.values() if self.pin_gate_mode() != 'off' else ():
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
        """hub.json solver section + live 3-tier mode_parameters, host_baseline, line_gates, and provider policies."""
        cp = self.policy.get('colab') or {}
        p = dict(self.cfg.get('solver', {}))
        for prov in self.providers:
            pp = prov.solver_params(self.policy, now)
            if pp:
                p.update(pp)
        p['no_privacy_rules'] = self.no_privacy_rules()
        if p['no_privacy_rules']:
            p['hard_exclude_artifacts'] = frozenset(aid for aid, a in self.artifacts.items() if self.is_hard_excluded_artifact(aid, a))
            p['hard_exclude_tasks'] = frozenset(tid for tid, t in self.tasks.items() if t.state not in TERMINAL and self.is_hard_excluded_task(t))
        p['colab_open_a100'] = bool(cp.get('open_a100', False)) or bool(p.get('colab_open_a100', False))
        p['colab_speed'] = dict(solver.DEFAULTS['colab_speed'], **(cp.get('speed') or {}))
        active_policy = self.effective_policy(now) if active_policy is None else active_policy
        aliases = self.cfg.get('host_aliases') or POLICY_HOST
        machines = active_policy.get('machines') or {}
        configured = set(machines) | set(active_policy.get('mode_parameters') or {}) | set(active_policy.get('machine_limits') or {})
        if configured:
            base = dict(p.get('host_baseline') or {})
            modes = dict(p.get('host_mode_params') or {})
            for host in configured | set(self.hosts) | set(aliases) | {s.host for s in self.slots.values()}:
                key = aliases.get(host, host)
                if key not in configured and host not in configured:
                    continue
                row = machines.get(key) or machines.get(host) or {}
                if type(row.get('base_cards')) is int:
                    base[host] = row['base_cards']
                mode = self._effective_host_mode(host)
                settings = self.mode_settings(active_policy, host, mode, key)
                modes[host] = {**modes.get(host, {}), **MODE_TABLE[mode], **settings}
                # Heartbeat limits already include a margin. Only tighten them using
                # physical totals while waiting for agents to receive this revision.
                hb = (self.hosts.get(host) or {}).get('hb') or {}
                for idx, card in (hb.get('cards') or {}).items():
                    if card.get('total_gib'):
                        external = max(card.get('external_peak_gib') or 0, card.get('external_gib') or 0)
                        limit = max(0.0, card['total_gib'] - external - settings['gpu_margin_gib'])
                        modes[host].setdefault('card_caps', {})[str(idx)] = limit
            p.update(host_baseline=base, host_mode_params=modes)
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
        det = {}
        for k, v in (getattr(self, 'port_det_fail', None) or {}).items():
            if isinstance(k, tuple) and len(k) == 2 and isinstance(v, dict):
                det[k] = (str(v.get('err_kind') or 'deterministic'), str(v.get('err') or '')[:140])
        if det:
            p['stage_det_fail'] = det
        return p

    def round(self, now):
        self.dirty, self.last_round = False, now
        try:
            self.hv_tick(now)
        except Exception:      # noqa: BLE001 — halving errors must not stall dispatch
            traceback.print_exc()
        try:
            self.portable_round(now)           # Handle unpinning, home sync retries, and relay transfers
        except Exception:      # noqa: BLE001 — portable-task errors must not stall dispatch
            traceback.print_exc()
        snap = self.build_snapshot(now)
        t0 = time.perf_counter()
        decisions = solver.solve(snap, now)
        solve_ms = (time.perf_counter() - t0) * 1e3
        self.run_solver_shadow(snap, now, decisions, solve_ms)
        self.dispatch_hold = {}
        for d in decisions:
            self.apply(d, now)
        self.snap = snap
        self.publish(now, solve_ms, len(decisions))

    def apply(self, d, now):
        s = self.slots.get(d.slot)
        if d.kind == 'run':
            t = self.tasks[d.task]
            resume = t.hdr.get('_elastic_resume')
            if resume and (s.host != resume['host'] or s.pool == COLAB_POOL or s.index is None
                           or len(d.slots) > 1 or not elastic_yield.eligible(t)
                           or not ((self.hosts.get(s.host) or {}).get('hb') or {}).get('elastic_yield')):
                return
            # Pre-dispatch safety guards: block terminal/verifying states, duplicate rc=0 runs, and over-cap api retries
            if t.state != 'pending' and not (t.state == 'running' and t.items):
                self.log('DISPATCH_BLOCKED_STATE', task=t.id, state=t.state, slot=s.id)
                return
            if not t.items and int(t.status.rc0_attempts or 0) >= 1:
                rc0_n = int(t.status.rc0_attempts or 0)
                self.dispatch_hold[t.id] = dict(
                    host=s.host, pool=s.pool, slot=s.id, missing=[],
                    detail=f'duplicate rc=0 blocked (rc0_attempts={rc0_n})', ts=round(now),
                )
                self.log('DUPLICATE_RC0_DISPATCH_BLOCKED', task=t.id, state=t.state, rc0_attempts=rc0_n, slot=s.id)
                msg = (f'[DUPLICATE_RC0_DISPATCH_BLOCKED: {t.id}] task already has {rc0_n} rc=0 attempt(s); '
                       f'blocked duplicate dispatch (state={t.state}). Check output verification/archival, or run: xctl retry {t.id}')
                self.alert(msg, s.host)
                if hasattr(self, 'alert_line') and t.line and t.line != 'scheduler':
                    self.alert_line(t.line, msg, where=s.host, dedup=f'dup-rc0:{t.id}')
                return
            if task_kind(t) == 'api' and not t.items:
                api_n = int(t.status.api_dispatches or 0)
                max_d = max(1, int(t.max_retries) + 1)
                if api_n >= max_d:
                    self.log('API_DISPATCH_CAP_BLOCKED', task=t.id, api_dispatches=api_n, max_retries=t.max_retries, slot=s.id)
                    self.finish_task(t, 'failed', now, reason='api_dispatch_cap_blocked')
                    msg = (f'[API_DISPATCH_CAP_BLOCKED: {t.id}] kind=api task reached {api_n}/{max_d} dispatches '
                           f'(max_retries={t.max_retries}); stopped to prevent duplicate API spend. '
                           f'Verify usage, then run explicitly if needed: xctl retry {t.id}')
                    self.alert(msg, s.host)
                    if hasattr(self, 'alert_line') and t.line and t.line != 'scheduler':
                        self.alert_line(t.line, msg, where=s.host, dedup=f'api-cap:{t.id}')
                    return
            if d.deps and self.relay.enabled and not self.deps_ready(d.deps, s.pool, s.host):
                missing = [aid for aid in d.deps if not self.deps_ready([aid], s.pool, s.host)]
                parts = []
                for aid in missing[:3]:
                    df = (getattr(self, 'port_det_fail', None) or {}).get((aid, s.pool))
                    pe = (getattr(self, 'port_err', None) or {}).get((aid, s.pool))
                    me = (getattr(self, 'port_measure_err', None) or {}).get(aid)
                    if isinstance(df, dict):
                        parts.append(f"{aid}: [{df.get('err_kind')}] {str(df.get('err') or '')[:100]}")
                    elif pe:
                        parts.append(f"{aid}: {str(pe)[:100]}")
                    elif isinstance(me, dict):
                        parts.append(f"{aid}: measure rc={me.get('rc')} {str(me.get('err') or '')[:80]}")
                    elif (aid, s.pool) in self.staging:
                        parts.append(f"{aid}: staging to {s.pool} in flight")
                self.dispatch_hold[t.id] = dict(
                    host=s.host, pool=s.pool, slot=s.id,
                    missing=missing, detail='; '.join(parts), ts=round(now),
                )
                return                          # Inputs still transferring via relay; retry dispatch next round
            self.dispatch_hold.pop(t.id, None)
            if task_kind(t) == 'api' and not t.items:
                t.status.api_dispatches = int(t.status.api_dispatches or 0) + 1
            n = sum(1 for a in self.attempts if a.startswith(t.id + '~')) + 1
            # Propagate calibrated Req into Attempt and agent dispatch (add up to 25% headroom without exceeding slot headroom)
            rq = self.calib.get(t.id, t.req)
            cpu_cal = t.id in self.calib and rq.cpu < t.req.cpu
            sids = list(d.slots) if d.slots else [d.slot]
            s = self.slots[sids[0]]
            gpu_indices = [self.slots[x].index for x in sids if x in self.slots and self.slots[x].index is not None]
            if gpu_indices:
                slot_headroom = min(
                    max(0.0, float(self.slots[sid].vram or 0.0) - sum(
                        float(a0.D.vram or 0.0) for a0 in self.attempts.values()
                        if sid in (getattr(a0, 'slots', None) or [a0.slot]) and a0.state in ALIVE
                    ))
                    for sid in sids if sid in self.slots
                )
            else:
                slot_headroom = None
            push_vram = _effective_push_vram(t.req.vram, rq.vram, slot_headroom)
            a = Attempt(f'{t.id}~{n}', t.id, s.host, sids[0], s.index, rq, 'starting', now, array=bool(t.items), slots=sids)
            while a.id in self.attempts:
                n += 1
                a.id = f'{t.id}~{n}'
            self.attempts[a.id] = a
            if not t.items:
                transition_task(t, 'running', now=now, reason=f'dispatch:{a.id}')
                self.db.put_task(t)
            self.db.put_attempt(a)
            env_t = self.env_tag(t)
            cmd = dict(
                cmd='run', attempt=a.id, task=t.id, name=t.id, script=t.script, array=bool(t.items),
                item_proto=t.item_proto, gpu=s.index, gpus=gpu_indices, gpu_gib=push_vram, declared_gpu_gib=round(float(t.req.vram or 0.0), 3), cpu=rq.cpu, cpu_calibrated=cpu_cal, line=t.line,
                resumable=t.resumable, filler=t.filler, priority=t.priority, exclusive=t.exclusive,
                checkpoint_files=t.hdr.get('checkpoint_files', []), needs_files=list(t.hdr.get('needs_files', [])), est_s=t.est_s,
                code_sha=t.hdr.get('code_sha') or '', code=t.hdr.get('code') or [],
                git_commit=t.hdr.get('git_commit') or '', git_diff_sha=t.hdr.get('git_diff_sha') or '',
                wait_stage=[] if self.relay.enabled else list(d.deps),
                stage_paths=self.task_stage_paths(t, s.host, s.pool),
                path_aliases=dict((t.hdr or {}).get('path_aliases') or {}),
                env=env_t, env_sha=self.env_lock_sha(env_t, host=s.host, expected_path=self.env_path(t, s)), env_path=self.env_path(t, s),
                drive_inputs=[], **workdir.run_fields(t.hdr, self.uses_workspace(t)),
                rerun=any(x.task == t.id and x.host == s.host and x.started_ts and x.dispatched_ts >= t.submit_ts for x in self.attempts.values()),
            )
            if elastic_yield.eligible(t) and s.pool != COLAB_POOL and len(gpu_indices) == 1:
                cmd['elastic_yield'] = True
                if resume:
                    cmd['resume_checkpoint'] = resume
                self.db.commit()  # The agent may launch as soon as push wakes its poll.
            cmd = self.providers.prepare_run(t, s, cmd)
            self.push(s.host, cmd)
            if len(sids) > 1:
                self.log('dispatch', attempt=a.id, host=s.host, slot=s.id, slots=sids)
            else:
                self.log('dispatch', attempt=a.id, host=s.host, slot=s.id)
        elif d.kind == 'stage':
            if self.relay.enabled:                 # Hub-host relay transfer (workers do not SSH directly)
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
            prov = self.providers.for_slot(s)
            cmd = prov.command_for(s, d.kind) if isinstance(prov, ShellProvider) else self.shell_provider.command_for(s, d.kind)
            if cmd:      # External booking/cloud provider command runs on hub-host where credentials live
                threading.Thread(target=self.run_provider, args=(cmd, s.id, d.kind, s.quota_group), daemon=True).start()
            elif prov is not None and not isinstance(prov, (ShellProvider, ColabProvider)):
                threading.Thread(target=self._run_provider_action, args=(prov, s, d.kind), daemon=True).start()
            elif live:
                self.push(s.host, dict(cmd=d.kind, index=s.index))

    def observe_rate(self, a, now):
        """Record per-task throughput sample when all tasks on the slot belong to the same family."""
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
        """Return (family, tier) -> {n: median_rate} over the recent thru_keep_s window (>=2 samples per n)."""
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
        return self.shell_provider.lock_for(key)

    def _finish_provider_result(self, sid, kind, qgroup, rc, out):
        if rc and kind == 'acquire':
            self.q.put((self.acquire_failed, (sid, rc, out), {}, threading.Event()))
        elif not rc and kind == 'release' and qgroup:
            self.q.put((self.quota_released, (qgroup,), {}, threading.Event()))
        elif rc:
            self.log('release_failed', slot=sid, rc=rc, out=out)

    def _run_provider_action(self, prov, slot, kind):
        fn = prov.acquire if kind == 'acquire' else prov.release
        try:
            res = fn(slot) or {}
            rc = int(res.get('rc', 0 if res.get('ok') else -1))
            out = str(res.get('out', ''))[-200:]
        except Exception as e:  # noqa: BLE001
            rc, out = -1, str(e)[:200]
        self._finish_provider_result(slot.id, kind, slot.quota_group, rc, out)

    def run_provider(self, cmd, sid, kind, qgroup=''):
        # Serialize external acquire/release calls per quota_group via ShellProvider to prevent concurrent quota races
        res = self.shell_provider.run_command(cmd, lock_key=qgroup or sid)
        self._finish_provider_result(sid, kind, qgroup, res['rc'], res['out'])

    def quota_released(self, qgroup):
        """Clear cooldowns across a quota_group immediately after a successful slot release."""
        cleared = 0
        for s in self.slots.values():
            if s.quota_group == qgroup and s.id in self.cool:
                self.cool.pop(s.id, None)
                cleared += 1
        if cleared:
            self.dirty = True

    _COLAB_ACQ_COOLDOWN_S = 60.0
    _COLAB_AUTH_OR_429 = re.compile(r'\b(?:429|401|403)\b|rate[-_ ]?limit|too many requests|auth[-_ ]?error|invalid_grant|unauthorized', re.I)

    def acquire_failed(self, sid, rc, out):
        if not (s := self.slots.get(sid)):     # the node no longer has this GPU
            return
        now = time.time()
        if s.state == 'booting':
            s.state, s.idle_since = 'acquirable', None
            self.db.put_slot(s)
        quota_full = bool(s.quota_group) and (rc == 2 or 'quota full' in (out or '').lower())
        if quota_full:
            # Cool down all acquirable slots in the quota_group so the next round does not hammer sibling cards
            qcool = now + float(self.cfg.get('quota_cooldown_s', QUOTA_COOLDOWN_S))
            for other in self.slots.values():
                if other.quota_group == s.quota_group and other.state == 'acquirable':
                    self.cool[other.id] = max(self.cool.get(other.id, 0.0), qcool)
            self.cool[sid] = max(self.cool.get(sid, 0.0), qcool)
        else:
            if s.pool == COLAB_POOL and not self._COLAB_AUTH_OR_429.search(str(out or '')):
                cool_s = float(self.cfg.get('colab_acquire_cooldown_s', self._COLAB_ACQ_COOLDOWN_S))
            else:
                cool_s = float(self.cfg.get('acquire_cooldown_s', 300))
            self.cool[sid] = now + cool_s     # Cooldown failed slot (60s for Colab 5xx/no-capacity; 300s for 429/auth & booked hosts)
        self.log('acquire_failed', slot=sid, rc=rc, out=out, **({'quota_group_cooldown': s.quota_group} if quota_full else {}))
        for a in list(self.attempts.values()):
            if a.slot == sid and a.state == 'starting' and not a.acked:
                self.end_attempt(a, None, now, 'lost: acquire failed')
            elif a.slot == sid and a.state in ALIVE and not a.stopping:      # Stop any attempt started on an unbooked card
                a.stopping = True
                self.db.put_attempt(a)
                self.push(a.host, dict(cmd='kill', attempt=a.id, reason='acquire failed: card not booked'))

    def publish(self, now, solve_ms, n_dec):
        tasks, ask_why = {}, self.pin_gate_mode() != 'off'
        for t in self.tasks.values():
            rows = self.items.get(t.id) or []
            c = collections.Counter(r['state'] for r in rows)
            tasks[t.id] = dict(state=t.state, line=t.line, priority=t.priority, filler=t.filler, gpu_gib=t.req.vram, cpu=t.req.cpu,
                               items=t.items, done=c['done'], failed=c['failed'], todo=c['todo'], leased=c['leased'],
                               after=t.after, submit_ts=t.submit_ts, finished_ts=t.finished_ts, tries=t.tries,
                               card=(t.hdr or {}).get('card', ''), est_s=t.est_s, family=t.family, ram_gib=t.req.ram)
            if (t.hdr or {}).get('sync_wait'):             # Waiting for upstream output measurement/registration
                tasks[t.id]['sync_wait'] = list(t.hdr['sync_wait'])
            if (t.hdr or {}).get('doomed'):
                tasks[t.id]['doomed'] = t.hdr['doomed']
            for k in ('kind', 'perf_receipt', 'receipt_gpu_busy', 'perf_probe', 'issuer_session', 'issuer_label', 'submitted_via'):
                if (t.hdr or {}).get(k):
                    tasks[t.id][k] = t.hdr[k]
            if t.pools:                                   # Expose pinned pools and whether pin_reason is missing
                tasks[t.id].update(pins=sorted(t.pools), pin_no_reason=ask_why and not (t.hdr or {}).get('pin_reason'))
            if (t.hdr or {}).get('pools0_pin'):
                tasks[t.id]['auto_unpinned'] = t.hdr['pools0_pin']
            if (t.hdr or {}).get('halving_elim'):         # Successive halving elimination reason
                tasks[t.id]['halving_elim'] = t.hdr['halving_elim'].get('reason', '')
            sy = (t.hdr or {}).get('sync')
            if sy:                                        # Output home-sync state (measuring/syncing/synced/home/sync_failed)
                tasks[t.id]['sync'] = sy.get('state')
                if sy.get('pool'):
                    tasks[t.id]['sync_pool'] = sy.get('pool')
                if sy.get('work_dir'):
                    tasks[t.id]['sync_work_dir'] = sy.get('work_dir')
                if sy.get('paths'):
                    tasks[t.id]['output_paths'] = list(sy.get('paths')[:4])
            if (t.hdr or {}).get('pin_auto_dropped'):     # Pin dropped by portable rollout
                tasks[t.id]['pin_auto_dropped'] = t.hdr['pin_auto_dropped'].get('pools')
            if (t.hdr or {}).get('pin_softened'):         # Pin softened to prefer / fairness_group
                tasks[t.id]['pin_softened'] = t.hdr['pin_softened']
            c_ = self.calib.get(t.id)
            if c_ is not None:                            # Family-calibrated resource estimate
                tasks[t.id]['calib'] = dict(vram=c_.vram, ram=c_.ram, cpu=c_.cpu)
        atts = {a.id: dict(task=a.task, host=a.host, slot=a.slot, state=a.state, started_ts=a.started_ts, dispatched_ts=a.dispatched_ts,
                           draining=a.draining, stopping=a.stopping, items_done=a.items_done, receipt=a.receipt, ckpt_ts=a.ckpt_ts,
                           finished_ts=a.finished_ts, rc=a.rc, reason=a.reason, cwd=a.cwd, notes=a.notes)
                for a in self.attempts.values() if a.state in ALIVE or (a.finished_ts or 0) > now - 3600}
        for a in self.attempts.values():                 # gang jobs (--gpus N) occupy every slot in a.slots, not just the first
            if a.id in atts and a.slots and len(a.slots) > 1:
                atts[a.id]['slots'] = list(a.slots)
        for aid, D in self.booked.items():               # Solver's effective resource accounting for live attempts
            if aid in atts:
                atts[aid]['booked'] = dict(vram=round(D.vram, 2), ram=round(D.ram, 2), cpu=round(D.cpu, 2))
                if aid in self.cpu_lend:                     # Idle CPU accounting currently lent out
                    atts[aid]['cpu_lent'] = dict(self.cpu_lend[aid])
                if aid in self.ram_over:
                    atts[aid]['ram_over'] = self.ram_over[aid]     # Measured P95 host RAM / declared RAM > 1.5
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
        offline = offline_now(self, hosts, now)
        note_silence(atts.values(), offline)
        self.view = dict(ts=now, solve_ms=round(solve_ms, 3), decisions=n_dec, tasks=tasks, attempts=atts, hosts=hosts, offline=offline,
                         slots=slots, staging=[list(k) for k in self.staging], relay=self.relay_view(),
                         drive_leases=self.drive_lease_snapshot(now), agent_sha=self.agent_sha, policy_revision=self.policy.get('revision'),
                         replicas={k: sorted(v) for k, v in self.replicas.items()}, quotas=dict(self.cfg.get('quotas', {})),
                         throughput=[dict(family=f, tier=tr, by_n={str(n): r for n, r in sorted(st.items())}) for (f, tr), st in sorted(self.thru_stats(now).items())])
        try:
            self.view['fam_eta'] = self.fam_eta(now)      # Per-family completion ETA intervals shared by CLI and panel
        except Exception:  # noqa: BLE001 — ETA calculation errors must not stall snapshot publishing
            traceback.print_exc()
        self.goodput_publish(now, atts)

    # ------------------------------------------------------------ Global cloud-storage write lease & backoff (hub_drive.py)
    def drive_write_max(self) -> int:
        return self.drive.drive_write_max()

    def _prune_drive_leases(self, now: float) -> None:
        return self.drive.prune(now)

    def drive_lease_snapshot(self, now: float | None = None) -> dict:
        return self.drive.snapshot(now)

    def _relay_drive_gate(self, now: float | None = None) -> tuple[bool, int, int]:
        return self.drive.relay_gate(now)

    def _relay_drive_rate_limit(self, src: str, err: str, now: float | None = None, scope: str = 'global') -> dict:
        return self.drive.relay_rate_limit(src, err, now=now, scope=scope)

    def op_drive_lease(self, data: dict, now: float) -> dict:
        return self.drive.op_lease(data, now)

    # ------------------------------------------------------------ goodput / MFU / advice in hub_metrics.py (HubMetricsMixin)

    def host_all_off(self, host):
        """Return True when all GPUs for host are turned off in policy gpu_access (e.g. standby on-demand cloud host)."""
        pk = (self.cfg.get('host_aliases') or POLICY_HOST).get(host, host)
        return _cluster_mod.gpus_all_off(self.policy, pk)

    def pool_standby_off(self, pool, now=None):
        """Return True if every host mapped to pool has all GPUs off and no fresh heartbeat (suppresses idle SSH probes)."""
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
        """Connect silent nodes again, with longer and longer pauses (5s..300s), but not those with all GPUs off.
        Nodes with the same command share one process, if it takes {hosts}."""
        (lo, hi), due = self.cfg.get('revive_backoff_s', [5, 300]), {}
        for host, cmd in self.cfg.get('revive', {}).items():
            if self.host_all_off(host):
                continue
            st = self.revived.setdefault(host, dict(next=0.0, wait=lo))
            if now - self.hosts.get(host, {'last': self.since})['last'] <= self.cfg.get('revive_after_s', 180):
                if now - st['next'] > 60:
                    st['wait'] = lo
            elif now >= st['next'] and not ((p := self.revivers.get(cmd)) and p.poll() is None):
                st['next'], st['wait'] = now + st['wait'], min(hi, st['wait'] * 2)
                due.setdefault(cmd if '{hosts}' in cmd else (cmd, host), []).append(host)
                self.log('revive', host=host, next_in_s=st['wait'])
        for cmd, hosts in due.items():
            run = cmd.replace('{hosts}', shlex.join(hosts)) if isinstance(cmd, str) else cmd[0]
            self.revivers[cmd] = subprocess.Popen(run, shell=True, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main(argv=None):
    """Run the hub: `python -m x_sched.kernel.hub hub.json` (argv follows sys.argv: argv[1] is the config path)."""
    argv = sys.argv if argv is None else argv
    if len(argv) < 2:
        raise SystemExit('usage: python -m x_sched.kernel.hub <hub.json>')
    return run_hub_main(argv, Hub)


if __name__ == '__main__':
    main(sys.argv)
