"""Pure scheduling solver: solve(snapshot, now) -> [Decision]. No I/O, DB, network, or clock access.

Placement pipeline (single source of truth in solver_plugins.py, shared by best_slot and explain):
  1. Host filters (`HOST_FILTERS = STATIC_HOST_FILTERS + DYNAMIC_HOST_FILTERS`):
     paused, line_exclude_hosts, target_hosts, allowed_pools, host_caps, colab_cap,
     artifact_stage, host_cpu_ram, cpu_gpu_reserve, colab_task_guard, has_candidate_slots.
  2. Slot filters (`SLOT_FILTERS`):
     slot_reserved, slot_online, resumable_only, tier_lock, colab_a100_gate, slot_card_vram,
     slot_capacity, card_cpu_cap, slot_sm_block, stack_gate, slot_acquire_quota, colab_gain.
  3. Soft scoring (`scoring` param, default `legacy_score(rnd, task, ctx) -> (score, tie)`):
     ranks surviving slots by ETA, acquire cost, host tier/baseline, fill-empty, and big-card fit.
Each Filter exposes `.name` and `.check(rnd, task, ctx) -> str | None` (None = pass).
`best_slot` skips on first failing filter; `explain` records the exact same first failing reason.
"""
from __future__ import annotations
import collections, heapq, math, re
from .schema import Req, Decision
from .solver_plugins import (
    DRIVE, COLAB_CAP, COLAB_MAX_EST_S, COLAB_STABLE_S, COLAB_AUTO, _SOFT_CAPS, _NOSTAGE,
    KINDS, HEAVY_KINDS, WHOLE_KINDS, FILL_KINDS,
    _max_fit, stage_plan, _stage_block_reason,
    Filter, EvalCtx,
    CORE_STATIC_HOST_FILTERS, CORE_DYNAMIC_HOST_FILTERS, CORE_PRE_SLOT_FILTERS, CORE_POST_SLOT_FILTERS,
    SolverProviderPlugin, ColabProviderPlugin, DEFAULT_PROVIDER_PLUGINS, build_filter_pipeline,
    STATIC_HOST_FILTERS, DYNAMIC_HOST_FILTERS, HOST_FILTERS, SLOT_FILTERS,
    legacy_score, cost_score, SCORERS, resolve_scoring,
)
_COARSE_RE = re.compile(r'((?:^|(?<=-))(?:p\d+r\d+|v\d+(?:\.\d+)?|r\d+)(?=-|$))|\d+', re.I)

DEFAULTS = dict(
    pack=0.92,                     # Max booked VRAM fraction when co-locating multiple jobs on a GPU
    pack_sm=2.0,                   # Max summed SM load per GPU (heavy stacking is further gated by stack_gate)
    preempt_tries=4,               # Max preemption attempts per solver round
    w_cap=4.0,                     # Upper bound on preemption benefit weight
    min_rem_s=60.0,                # Floor on remaining runtime when evaluating preemption benefit
    bw=10e6,                       # Fallback inter-pool transfer bandwidth (bytes/s)
    measure_after_s=180.0,         # Warm-up window before switching from requested to measured P95 demand
    margin=1.15,                   # Safety multiplier on measured P95 resource usage
    kill_nonresumable=False,       # Do not preempt non-resumable jobs by default
    allow_stage=False,             # Enable cross-pool artifact staging
    preempt_only_filler=True,      # Only preempt filler jobs and TaskArray workers by default
    gpu_cpu_reserve=8.0,           # CPU cores dynamically reserved per active/booting GPU so running GPU jobs are never starved
    cpu_only_max_frac=0.90,        # Maximum fraction of host physical cores allocatable to CPU-only jobs (idle GPUs reserve 0)
    gpu_ram_reserve=12.0,          # Host RAM (GiB) reserved per online GPU
    sm_unknown=0.5,                # Assumed SM load for co-located light jobs without declared/measured SM
    default_compute_sm=0.75,       # Default effective SM load for unmeasured sm=0 GPU compute jobs (train-*/eval)
    # Colab overflow criteria (overridable via compute_policy.json colab.*): require >= min_gain_s earlier ETA than local
    colab_min_gain_s=600.0,
    colab_upload_s=60.0,
    colab_speed={'l4': 0.5, 'a100': 1.0},
    # Colab burn mode: skip local-vs-Colab ETA gain gate and prioritize Colab (score * 0.01) for explicit colab tasks
    colab_burn=False,
    colab_score_mult=1.0,          # Expiry-driven urgency weight (<1.0 prioritizes Colab across all eligible jobs)
    colab_urgency=0.0,
    colab_open_a100=False,
    no_privacy_rules=False,        # Open-compute mode: disable job/data privacy restrictions across reachable pools
    colab_relay_pool='pool:hub',   # Pool holding work:/work-static: copies packaged for Colab runs
    # Heavy-job stacking gate (stack_gate): adding a heavy job onto a GPU with k>=1 heavy jobs requires one of:
    #   a) measured card util < stack_util_max after the newest job ran >= stack_util_settle_s;
    #   b) measured k -> k+1 whole-card throughput gain >= stack_min_gain;
    #   c) exploration: no k+1 sample yet and latest heavy job ran >= stack_probe_s (probe +1 at a time).
    stack_min_gain=0.15,
    stack_heavy=True,
    heavy_sm=0.35,                 # Family mean GPU busy ratio >= 0.35 counts as heavy (unmeasured defaults to heavy)
    stack_util_max=0.80,           # Measured card util threshold below which headroom is assumed
    stack_util_settle_s=180.0,     # Minimum age of latest job before trusting measured card util
    stack_probe_s=600.0,           # Wait time before probing k+1 stacking when throughput sample is absent
    crit_w=1.0,                    # Critical-path priority boost: priority - crit_w * log2(1 + descendants)
    crit_solo=5,                   # Heavy jobs with >= crit_solo descendants avoid co-location with other heavy jobs
    # Small-job exception to crit_solo: on cards >= crit_small_card_gib, allow up to crit_small_max small jobs (<= crit_small_gib)
    crit_small_gib=16.0,
    crit_small_card_gib=70.0,
    crit_small_max=3,
    whole_frac=0.6,                # train-large / llm-serve requesting >= whole_frac VRAM runs whole-card (no heavy peers)
    foreign_util_penalty=3.0,      # Inflate ETA on cards with unscheduled external GPU utilization
    foreign_vram_gib=5.0,          # External VRAM shortfall threshold; prefer clean idle cards over foreign-occupied ones
    fill_empty=10.0,               # Score multiplier steering eval/api onto spare VRAM when heavy jobs need empty cards
    eval_spread_gib=10.0,          # Spread medium/large GPU evals to idle cards when no heavy training is queued
    colab_a100_min_gib=22.0,       # Minimum single-job VRAM to boot an A100 Colab VM (fits on L4 otherwise)
    colab_a100_open_gib=20.0,      # Aggregate queued small-job VRAM threshold to boot an A100 Colab VM for packing
    reserve_after_s=1200.0,        # Anti-starvation wait time before reserving a card for an unplaceable GPU job
    quota_release_idle_s=90.0,     # Fast-release idle reserved slot when another ready task in the same quota_group waits
    prime_hosts=(),                # Dedicated/owned hosts preferred before shared hosts
    host_baseline={},              # Per-group baseline card counts before applying tier_over penalty
    tier_shared=1.3,               # Score multiplier for non-prime shared hosts
    tier_over=3.0,                 # Score multiplier when exceeding host_baseline
    host_mode_params={},           # Per-host parameter overrides
    line_exclude_hosts={},         # Per-line excluded host sets from policy line_gates
    open_card=2.0,                 # Score multiplier discouraging light jobs from opening an idle card when occupied cards fit
    # Best-fit large-card protection: discourage small jobs from occupying ultra-large GPUs when smaller cards fit or oversized jobs wait
    big_card_gib=100.0,
    big_card_small_gib=60.0,
    big_card_penalty=2.5,
    h200_only_gib=78.0,            # VRAM threshold for oversized jobs that require >80 GiB cards
    h200_reserve_after_s=60.0,     # Faster anti-starvation reservation delay for oversized jobs
    # Per-card CPU booking cap when stacking: max(card_cpu_min, (cpu_phys / n_gpus) * card_cpu_mult)
    card_cpu_min=16.0,
    card_cpu_mult=1.5,
    # CPU-only routing protection for control-plane and low-RAM hosts
    cpu_control_hosts=(),
    cpu_control_pen=3.0,
    cpu_low_ram_gib=200.0,
    cpu_low_ram_pen=2.0,
    # Unified seconds-based cost model (`scoring='cost'` vs `'legacy'`)
    scoring='legacy',              # Active soft-scoring model: 'legacy' (multiplicative) or 'cost' (seconds-based)
    over_baseline_s=1800.0,        # Seconds cost per card beyond shared-host baseline
    open_card_s=300.0,             # Seconds preference for proven-light jobs to pack onto an occupied card with headroom
    empty_opp_weight=1.0,          # Multiplier on opportunity-cost wait seconds imposed on pending heavy jobs
    big_card_opp_s=1200.0,         # Seconds opportunity cost when a small job takes a >=big_card_gib card while smaller empty cards exist or oversized jobs wait
    avoid_slot_s=86400.0,          # Seconds penalty for soft co-location OOM avoidance slots
    prefer_mismatch_frac=0.25,     # Fractional time penalty when off preferred pool
    shared_host_frac=0.30,         # Fractional time penalty for non-prime shared hosts
)
def _heavy(kind, v, hsm):
    """Classify heavy compute jobs: train-*/llm-serve are always heavy; eval/api/cpu only if SM >= heavy_sm; undeclared defaults to heavy if unmeasured."""
    if kind in HEAVY_KINDS:
        return True
    if kind in KINDS:
        return v is not None and v >= hsm
    return v is None or v >= hsm


def _cpu_only(s):
    """Force kind=cpu tasks into CPU-only slots by zeroing any stray VRAM/SM/exclusive fields."""
    if not any(t.kind == 'cpu' and (t.req.vram > 0 or t.exclusive) for t in s.tasks):
        return s
    from dataclasses import replace
    fix = lambda t: replace(t, req=Req(0.0, 0.0, t.req.cpu, t.req.ram), exclusive=False) if t.kind == 'cpu' else t
    return replace(s, tasks=tuple(fix(t) for t in s.tasks))


# Reject scripts referencing excluded test/private/secret paths.
# Strict segments always block; test-*/-test segments block only when the token looks like a data path (not code).
EXCLUDED = re.compile(r'(^test$|^tests$|^private$|^keys$|^\.env)', re.I)      # sealed/holdout enforced separately by hub privacy rules
TESTISH = re.compile(r'(^tests?[-_]|[-_]tests?$)', re.I)
CODE_EXT = ('.py', '.sh', '.md', '.ipynb', '.gradle', '.kt', '.java', '.ts', '.tsx', '.js', '.jsx', '.xml', '.toml', '.yml', '.yaml')
DATA_EXT = ('.csv', '.tsv', '.json', '.jsonl', '.npz', '.npy', '.parquet', '.h5', '.hdf5', '.pkl', '.pt', '.pth',
            '.bin', '.mat', '.edf', '.avi', '.mp4', '.png', '.jpg')
DATA_ROOTS = ('data', 'datasets', 'splits', 'arrays', '_scratch', 'raw', 'processed', '$XP_DATA', '/storage',
              '/data', '/mnt')


def excluded_seg(tok):
    """Return the first disallowed path segment in `tok`, or '' if allowed."""
    dataish = tok.endswith(DATA_EXT) or any(s.lower() in DATA_ROOTS for s in tok.split('/'))
    for p in tok.split('/'):
        if not p:
            continue
        if EXCLUDED.search(p):
            return p
        if TESTISH.search(p) and not tok.endswith(CODE_EXT) and dataish:
            return p
    return ''


def demand(req: Req, age_s: float, samples: dict | None, P=DEFAULTS) -> Req:
    """Effective demand D: book declared request during warm-up, then P95 * margin (sm capped at 1.0).
    Never book VRAM below the declared request while the job is still warming up in host RAM or cold CUDA."""
    if age_s < P['measure_after_s'] or not samples:
        return req
    def p95(xs):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(0.95 * len(xs)))] * P['margin']
    vals = [p95(samples[k]) if samples.get(k) else getattr(req, k) for k in ('vram', 'sm', 'cpu', 'ram')]
    if req.vram > 0 and samples.get('vram') and vals[0] < req.vram:
        v_max = max(float(x) for x in samples['vram'])
        sm_s = samples.get('sm') or ()
        cold_cuda = req.vram >= 4.0 and v_max < 1.5
        no_gpu_compute = bool(sm_s) and max(float(x) for x in sm_s) < 0.05
        if cold_cuda or no_gpu_compute:
            vals[0] = req.vram
    if samples.get('sm'):
        vals[1] = min(1.0, vals[1])
    return Req(*vals, req.gpus)


def preempt_cost(r, now: float) -> float:
    """Uncheckpointed compute loss (seconds): 0 at TaskArray item boundaries, since last checkpoint if resumable, else since start."""
    if r.array:
        return 0.0
    base = r.ckpt_ts if (r.resumable and r.ckpt_ts) else r.started_ts
    return max(0.0, now - base)


def _fits(u, vram, rq, excl, pack, pack_sm=None):
    """Check whether `rq` fits in slot usage `u = [vram, sm, n, exclusive]`.
    Empty cards allow full capacity; co-location requires sum(vram) <= pack*vram, sum(sm) <= pack_sm, and neither job exclusive."""
    if u[2] == 0:
        return rq.vram <= vram + 1e-9 and rq.sm <= 1.0 + 1e-9
    if u[3] or excl:
        return False
    psm = DEFAULTS['pack_sm'] if pack_sm is None else pack_sm
    return u[0] + rq.vram <= pack * vram + 1e-9 and u[1] + rq.sm <= psm + 1e-9


def _sv(sl, t):
    """Usable VRAM capacity of slot `sl` for task `t` (0 if slot is resumable-only and task is not resumable)."""
    return 0.0 if sl.resumable_only and not t.resumable else sl.vram


def _host_fits(hc, h, rq):
    return hc[0] + rq.cpu <= h.cpu + 1e-9 and (h.ram <= 0 or hc[1] + rq.ram <= h.ram + 1e-9)


def effective_pools(s, t):
    """Intersect task hard pool whitelist with restricted artifact whitelists; restricted data never enters pool:drive.
    When no_privacy_rules=True, all reachable pools are allowed except entries in hard_exclude_*."""
    params = s.params or {}
    hard_arts = params.get('hard_exclude_artifacts') or ()
    hard_tasks = params.get('hard_exclude_tasks') or ()
    is_hard = (t.id in hard_tasks) or any(a in hard_arts for a in t.artifacts_in)
    if params.get('no_privacy_rules') and not is_hard:
        return t.pools
    pools, restricted = t.pools, (t.privacy_tier == 'restricted' or is_hard)
    for a in t.artifacts_in:
        info = s.artifacts.get(a)
        if info and (info[1] == 'restricted' or a in hard_arts):
            restricted = True
            if info[2] is not None:
                pools = info[2] if pools is None else pools & info[2]
    if restricted:
        pools = (frozenset(h.pool for h in s.hosts.values()) if pools is None else pools) - DRIVE
    return pools


class _Round:
    """Mutable working state for a single solve() round (discarded on return)."""

    def __init__(self, s, now, *, scoring=None, host_filters=None, slot_filters=None, provider_plugins=DEFAULT_PROVIDER_PLUGINS):
        self.s, self.now, self.P = s, now, {**DEFAULTS, **s.params}
        self.scoring = resolve_scoring(self.P.get('scoring', 'legacy') if scoring is None else scoring)
        self.provider_plugins = tuple(provider_plugins or ())
        if self.provider_plugins == DEFAULT_PROVIDER_PLUGINS:
            static_hf, dynamic_hf, default_sf = STATIC_HOST_FILTERS, DYNAMIC_HOST_FILTERS, SLOT_FILTERS
            default_hf = HOST_FILTERS
        else:
            static_hf, dynamic_hf, default_sf = build_filter_pipeline(self.provider_plugins)
            default_hf = static_hf + dynamic_hf
        self.static_host_filters = static_hf
        self.dynamic_host_filters = dynamic_hf
        self.host_filters = default_hf if host_filters is None else tuple(host_filters)
        self.slot_filters = default_sf if slot_filters is None else tuple(slot_filters)
        self._default_host_filters = (self.host_filters == default_hf)
        self._default_slot_filters = (self.slot_filters == default_sf)
        self._h_checks = tuple(f.check for f in (self.dynamic_host_filters if self._default_host_filters else self.host_filters))
        self._s_checks = tuple(f.check for f in self.slot_filters)
        self._score_plugins = tuple(
            p for p in self.provider_plugins if type(p).score_adjust is not SolverProviderPlugin.score_adjust
        )
        self._plugin_pools = frozenset(pool for p in self._score_plugins for pool in p.pools)
        self._has_global_score_plugin = any(not p.pools for p in self._score_plugins)
        self._colab_plugin = next((p for p in self.provider_plugins if isinstance(p, ColabProviderPlugin)), None)
        self._ctx = EvalCtx()
        self._static_ctx = EvalCtx()
        self._hmp = self.P.get('host_mode_params') or {}
        self._hpack = {h: self._hpar(h, 'pack') for h in s.hosts}
        self._stack_heavy = {h: self._hpar(h, 'stack_heavy') for h in s.hosts}
        self._stack_probe_s = {h: self._hpar(h, 'stack_probe_s') for h in s.hosts}
        self.slots = {x.id: x for x in s.slots}
        self.gpu_slots, self.cpu_slot, self.host_tier_max_vram = {}, {}, {}
        for x in sorted(s.slots, key=lambda x: (x.host, x.index is None, str(x.index))):
            if x.index is None:
                self.cpu_slot[x.host] = x.id
            else:
                self.gpu_slots.setdefault(x.host, []).append(x.id)
                tk = (x.host, x.tier)
                if x.vram > self.host_tier_max_vram.get(tk, 0.0):
                    self.host_tier_max_vram[tk] = x.vram
        self.su = {k: [0.0, 0.0, 0, False] for k in self.slots}
        self.fu = {k: [0.0, 0.0, 0, False] for k in self.slots}
        self.su_cpu = {k: 0.0 for k in self.slots}
        self.su_eff_sm = {k: 0.0 for k in self.slots}
        self.hu = {h: [0.0, 0.0] for h in s.hosts}
        self.hf = {h: [0.0, 0.0] for h in s.hosts}
        self.by_slot, self.by_host, self.group_tier, self.lv = {}, {}, {}, {}
        self.slot_families = collections.defaultdict(list)
        self.slot_kinds = collections.defaultdict(list)
        self._coarse_cache = {}
        self._has_paired = bool(s.paired_slowdown)
        for r in s.running:
            rsids = r.slots or (r.slot,)
            ng = max(1, len(rsids))
            per_slot_cpu = r.D.cpu / ng
            for rsid in rsids:
                self.slot_families[rsid].append(r.family or r.task)
                self.slot_kinds[rsid].append(r.kind or '')
                for u, live in ((self.su.get(rsid), True), (self.fu.get(rsid), not (r.draining or r.stopping))):
                    if u is not None and live:
                        u[0] += r.D.vram; u[1] += r.D.sm; u[2] += 1; u[3] = u[3] or r.exclusive
                if rsid in self.su_cpu:
                    self.su_cpu[rsid] += per_slot_cpu
                if rsid in self.su_eff_sm and (r.D.vram > 0 or r.exclusive):
                    self.su_eff_sm[rsid] += self._job_eff_sm(r.kind, r.D.sm, r.family or r.task)
                self.by_slot.setdefault(rsid, []).append(r)
                if r.fairness_group and rsid in self.slots:
                    self.group_tier.setdefault(r.fairness_group, self.slots[rsid].tier)
            for hc, live in ((self.hu.get(r.host), True), (self.hf.get(r.host), not (r.draining or r.stopping))):
                if hc is not None and live:
                    hc[0] += r.D.cpu; hc[1] += r.D.ram
            self.by_host.setdefault(r.host, []).append(r)
            lv = self.lv.setdefault(r.line, [0.0, 0.0])
            lv[0] += r.D.vram * ng; lv[1] += r.D.cpu
        self.tv = sum(x.vram for x in s.slots if x.index is not None and x.state in ('up', 'booting')) or 1.0
        self.tc = sum(h.cpu for h in s.hosts.values()) or 1.0
        self.gres = {h: self.P['gpu_cpu_reserve'] * self._active_gpu_count(h) for h in s.hosts}
        # Cap CPU-only booking at min(dynamic_cap, floor(cpu_phys * cpu_only_max_frac)) minus per-active-GPU reserve.
        self.cpu_lim = {h: self._compute_cpu_lim(h) for h in s.hosts}
        self.card_cpu_lim = {}
        for hname, h in s.hosts.items():
            ng = len(self.gpu_slots.get(hname, ()))
            if h.cpu_phys > 0 and ng > 0 and self.P['card_cpu_mult'] > 0:
                self.card_cpu_lim[hname] = max(self.P['card_cpu_min'], (h.cpu_phys / ng) * self.P['card_cpu_mult'])
        self.hcpu = {h: sum(r.D.cpu for r in s.running if r.host == h and r.slot == self.cpu_slot.get(h)) for h in s.hosts}
        # Reserve host RAM per online GPU (up to half of host RAM) so CPU-only jobs cannot starve GPU launches.
        self.ram_lim = {h: (v.ram - min(self.P['gpu_ram_reserve'] * sum(1 for x in s.slots if x.host == h and x.index is not None and x.state in ('up', 'booting')), v.ram / 2))
                        if v.ram > 0 else 0.0 for h, v in s.hosts.items()}
        # Track occupied GPU counts per host and per quota group for baseline/tier_over scoring.
        self.base_group, self.occ, self.gused = {}, collections.Counter(), collections.Counter()
        for x in s.slots:
            if x.index is not None:
                g = x.quota_group or x.host
                self.base_group[x.host] = g
                if self.su[x.id][2]:
                    self.occ[x.host] += 1
                    self.gused[g] += 1
        self.hram = {h: sum(r.D.ram for r in s.running if r.host == h and r.slot == self.cpu_slot.get(h)) for h in s.hosts}
        lines = {t.line for t in s.tasks} | set(self.lv)
        self.W = sum(s.line_weights.get(l, 1.0) for l in lines) or 1.0
        self.quota_used = {}
        for x in s.slots:
            if x.quota_group and x.state in ('up', 'booting'):
                self.quota_used[x.quota_group] = self.quota_used.get(x.quota_group, 0) + 1
        self.reserved, self.stopped, self.used_now, self.out = {}, set(), set(), []
        self.hosts_sorted = sorted(s.hosts.items())
        self.shares, self.elig, self.fast = {}, {}, {}
        self.room = {}
        for h in s.hosts:
            self.host_room(h)
        self.drive_hosts = set()
        self.colab_small_gib = 0.0
        self.colab_fam = set()
        self.colab_booting = False
        self.leta, self.gain_blocked, self._task_quota_wait = {}, False, set()
        for pp in self.provider_plugins:
            pp.init_round(self)
        # Per-slot heavy stacking state: heavy count hk, latest start hlast, critical-path flag hcrit, added-this-round hadd.
        self.hk, self.hlast, self.hcrit, self.hadd = collections.Counter(), {}, set(), set()
        self.placed_cnt = collections.Counter()
        self.hwhole, self._hh, self._hh_vram, self._hh_pending, self._oh = set(), None, None, None, None      # Whole-card slots; cached pending heavy/oversized host sets
        fsm, hsm, desc, solo = s.fam_sm, self.P['heavy_sm'], s.desc, self.P['crit_solo']
        for r in s.running:
            if r.draining or r.stopping:
                continue
            rsids = tuple(sid for sid in (r.slots or (r.slot,)) if sid in self.slots)
            if not rsids:
                continue
            fv = fsm.get(r.family or r.task)
            v = max(r.D.sm, fv) if (r.D.sm > 0 and fv is not None) else (r.D.sm if r.D.sm > 0 else fv)
            if len(rsids) > 1 or r.D.gpus > 1 or _heavy(r.kind, v, hsm):
                for rsid in rsids:
                    if r.kind in WHOLE_KINDS and r.D.vram >= self.P['whole_frac'] * self.slots[rsid].vram - 1e-9:
                        self.hwhole.add(rsid)
                    self.hk[rsid] += 1
                    self.hlast[rsid] = max(self.hlast.get(rsid, 0.0), r.started_ts or 0.0)
                    if desc.get(r.task, 0) >= solo:
                        self.hcrit.add(rsid)

    def local_eta(self, t, pools):
        """Earliest non-Colab finish ETA in seconds (queue wait + boot + est_s * tier_speed).
        Running jobs with unknown or expired estimates are conservatively treated as finishing immediately; returns None if no local host fits."""
        if t.id in self.leta:
            return self.leta[t.id]
        rq, pack, now, best = t.req, self.P['pack'], self.now, None
        speed = self.s.tier_speed
        for hname, h in self.elig_hosts(t, pools):
            if hname in self.drive_hosts:
                continue
            for sid in self.gpu_slots.get(hname, ()):
                sl = self.slots[sid]
                if sl.state in ('reclaim', 'down') or rq.vram > sl.vram + 1e-9 or (sl.state != 'up' and not self.slot_usable(sl)):
                    continue
                u, wait = list(self.su[sid]), 0.0
                if not _fits(u, _sv(sl, t), rq, t.exclusive, pack):
                    rems = []
                    for r in self.by_slot.get(sid, []):
                        rem = r.est_s - (now - (r.started_ts or now))
                        if not r.est_known or rem <= 0:
                            rems = None
                            break
                        rems.append((rem, r.D.vram, r.D.sm))
                    if rems:
                        wait = max(x[0] for x in rems)
                        for rem, v, sm in sorted(rems):
                            u[0] -= v; u[1] -= sm; u[2] -= 1
                            if u[2] <= 0:
                                u[3] = False
                            if _fits(u, _sv(sl, t), rq, t.exclusive, pack):
                                wait = rem
                                break
                eta = wait + (sl.boot_s if sl.state != 'up' else 0.0) + t.est_s * speed.get(sl.tier, 1.0)
                best = eta if best is None else min(best, eta)
        self.leta[t.id] = best
        return best

    def colab_gain(self, t, pools, sl):
        """Return '' if this Colab slot meets the ETA gain threshold, otherwise an explanation."""
        cp = self._colab_plugin or ColabProviderPlugin()
        return cp.slot_gain(self, t, pools, sl)

    def colab_block(self, t):
        """Return a block reason if `t` cannot run on Colab, else ''. Not cached in elig (depends on est_s/resumable/family)."""
        cp = self._colab_plugin or ColabProviderPlugin()
        return cp.task_block(self, t)

    def share(self, line):
        v = self.shares.get(line)
        if v is None:
            v = self.shares[line] = self.norm(line)
        return v

    def norm(self, line, dv=0.0, dc=0.0):
        v, c = self.lv.get(line, (0.0, 0.0))
        return max((v + dv) / self.tv, (c + dc) / self.tc) / (self.s.line_weights.get(line, 1.0) / self.W)

    def _active_gpu_count(self, hname):
        """Count GPUs on host currently occupied, booting, or reserved (idle GPUs reserve 0 CPU cores)."""
        reserved = getattr(self, 'reserved', ())
        return sum(
            1 for sid in self.gpu_slots.get(hname, ())
            if self.slots[sid].state == 'booting' or self.su[sid][2] > 0 or sid in reserved
        )

    def _compute_cpu_lim(self, hname):
        v = self.s.hosts[hname]
        c_phys = v.cpu_phys or v.cpu
        frac = float(self.P.get('cpu_only_max_frac', 0.90))
        frac_cap = float(math.floor(c_phys * frac + 1e-9)) if (0.0 < frac < 1.0 and c_phys >= 2.0) else c_phys
        base_cap = min(v.cpu, frac_cap)
        gres = self.P['gpu_cpu_reserve'] * self._active_gpu_count(hname)
        return max(1.0, base_cap - gres)

    def _refresh_host_gpu_reserves(self, hname):
        active = self._active_gpu_count(hname)
        self.gres[hname] = self.P['gpu_cpu_reserve'] * active
        self.cpu_lim[hname] = self._compute_cpu_lim(hname)

    def card_cpu_fits(self, sid, hname, rq_cpu):
        """Check per-card CPU booking cap when stacking onto an occupied GPU (unrestricted for empty GPUs and Colab)."""
        if self.su[sid][2] == 0 or hname in self.drive_hosts:
            return True
        lim = self.card_cpu_lim.get(hname)
        return lim is None or self.su_cpu.get(sid, 0.0) + rq_cpu <= lim + 1e-9

    def slot_usable(self, sl):
        if sl.state in ('up', 'booting'):
            return True
        return sl.state == 'acquirable' and self.quota_used.get(sl.quota_group, 0) < self.s.quotas.get(sl.quota_group, 10**9)

    def _hpar(self, hname, key):
        hm = self._hmp.get(hname)
        if hm and key in hm:
            return hm[key]
        return self.P[key]

    def _job_eff_sm(self, kind, d_sm, fam):
        """Effective per-job SM load for Least-SM cross-card spreading."""
        if d_sm > 0:
            return min(1.0, float(d_sm))
        v = self.s.fam_sm.get(fam) if fam else None
        if v is not None:
            return min(1.0, max(0.1, float(v)))
        if kind in HEAVY_KINDS or kind in ('eval', ''):
            return float(self.P['default_compute_sm'])
        return float(self.P['sm_unknown'])

    def _eval_proven_light(self, t):
        """Return True if task is proven low-SM (< heavy_sm) via request or family telemetry."""
        rq = t.req
        if rq.vram <= 0 and not t.exclusive:
            return False
        hsm = self.P['heavy_sm']
        if 0 < rq.sm < hsm:
            return True
        if rq.sm == 0:
            fam_v = self.s.fam_sm.get(t.family or t.id)
            return fam_v is not None and fam_v < hsm
        return False

    def slot_sm_block(self, t, sl, sid, hname, colab, hv, eval_proven_light):
        """Effective-SM pack cap and saturated-card guard for non-Colab occupied GPU slots.
        Heavy-on-heavy stacking (hv and hk>0) is governed by stack_gate; proven-light jobs
        (req.sm/fam_sm < heavy_sm) may keep packing into spare VRAM."""
        if colab or eval_proven_light or sl.index is None:
            return ''
        u = self.su.get(sid)
        if not u or u[2] == 0:
            return ''
        if hv and self.hk[sid]:
            return ''
        P = self.P
        eff_cur = max(u[1], self.su_eff_sm.get(sid, 0.0))
        job_esm = self._job_eff_sm(t.kind, t.req.sm, t.family or t.id)
        if eff_cur + job_esm > P['pack_sm'] + 1e-9:
            return f'effective SM load {eff_cur:.2f}+{job_esm:.2f} > limit {P["pack_sm"]:.2f} (avoid SM contention)'
        ut = self.s.slot_util.get(sid)
        if ut is not None and ut >= P['stack_util_max']:
            return f'measured GPU util saturated ({ut:.0%} >= {P["stack_util_max"]:.0%}); blocking additional compute job'
        return ''

    def host_filter(self, t, h, pools):
        ctx = self._static_ctx
        ctx.pools = pools
        ctx.hname = h.name
        ctx.host = h
        for f in self.static_host_filters:
            why = f.check(self, t, ctx)
            if why is not None:
                return why
        return ''

    def candidates(self, t, hname):
        """Return candidate slot IDs on host `hname` (GPU slots for GPU tasks, CPU slot for CPU-only tasks)."""
        if t.req.vram > 0 or t.exclusive:
            return self.gpu_slots.get(hname, [])
        c = self.cpu_slot.get(hname)
        return [c] if c else []

    def host_room(self, hname):
        """Upper bound on largest VRAM request that can currently fit on any GPU of `hname` (fast host skip)."""
        pack, m = self._hpar(hname, 'pack'), -1.0
        for sid in self.gpu_slots.get(hname, ()):
            u, sl = self.su[sid], self.slots[sid]
            if sl.state in ('reclaim', 'down'):
                continue
            m = max(m, sl.vram if u[2] == 0 else -1.0 if u[3] else pack * sl.vram - u[0])
        self.room[hname] = m

    def cpu_host_cost(self, hname):
        """Host routing cost for CPU-only tasks (lower is better): combines CPU/RAM utilization, load1m,
        physical core capacity, and soft penalties for control-plane and low-RAM hosts."""
        h, P = self.s.hosts[hname], self.P
        c_cap = max(1.0, self.cpu_lim.get(hname, h.cpu))
        c_phys = max(1.0, h.cpu_phys or h.cpu)
        cpu_load = max(self.hu[hname][0] / c_cap, (h.load1m / c_phys) if h.load1m > 0 else 0.0)
        ram_cap = self.ram_lim.get(hname, 0.0) or h.ram
        ram_load = (self.hu[hname][1] / ram_cap) if ram_cap > 0 else 0.0
        cap_factor = 1.0 + 32.0 / max(c_phys, 16.0)
        pen = 1.0
        if hname in P['cpu_control_hosts']:
            pen *= P['cpu_control_pen']
        if 0 < h.ram < P['cpu_low_ram_gib']:
            pen *= P['cpu_low_ram_pen']
        return round((1.0 + cpu_load + ram_load) * cap_factor * pen, 4)

    def best_fast(self, t, pools, vec, gpu):
        """Lazy-heap fast path when tasks have no artifacts, preferences, or dynamic/heterogeneous slots;
        CPU-only tasks are dynamically ordered by cpu_host_cost."""
        lex = bool((self.P.get('line_exclude_hosts') or {}).get(t.line))
        hk = (pools, t.hosts, t.requires_cap, t.line if lex else '', vec)
        heap = self.fast.get(hk)
        if heap is None:
            heap, speeds = [], set()
            for n, h in self.elig_hosts(t, pools):
                if n in self.drive_hosts:
                    continue                    # Colab only runs GPU jobs (fast path handles CPU-only tasks)
                for sid in (self.gpu_slots.get(n, ()) if gpu else (self.cpu_slot.get(n),)):
                    sl = sid and self.slots[sid]
                    if not sl or sl.state in ('reclaim', 'down'):
                        continue
                    if sl.state != 'up' or sl.acquire_cost or sl.boot_s:
                        heap = False
                        break
                    speeds.add(self.s.tier_speed.get(sl.tier, 1.0))
                    u = self.su[sid]
                    key0 = u[2] if gpu else self.cpu_host_cost(n)
                    heap.append((key0, u[0] - sl.vram if gpu else u[2], sid, n))
                if heap is False:
                    break
            if heap is not False and len(speeds) > 1:
                heap = False
            if heap:
                heapq.heapify(heap)
            self.fast[hk] = heap
        if heap is False:
            return False
        rq, pack_sm = t.req, self.P['pack_sm']
        while heap:
            k0, k1, sid, hname = heap[0]
            sl, u = self.slots[sid], self.su[sid]
            if sid in self.reserved:
                heapq.heappop(heap)
                continue
            cur0 = u[2] if gpu else self.cpu_host_cost(hname)
            cur1 = u[0] - sl.vram if gpu else u[2]
            if k0 != cur0 or k1 != cur1:
                heapq.heapreplace(heap, (cur0, cur1, sid, hname))
                continue
            if (not (sl.resumable_only and not t.resumable)
                    and _fits(u, _sv(sl, t), rq, t.exclusive, self._hpar(hname, 'pack'), pack_sm=pack_sm)
                    and _host_fits(self.hu[hname], self.s.hosts[hname], rq)
                    and (sl.index is None or self.card_cpu_fits(sid, hname, rq.cpu))
                    and (sl.index is not None or (self.hcpu.get(hname, 0) + rq.cpu <= self.cpu_lim[hname] + 1e-9
                                                  and (self.ram_lim[hname] <= 0 or self.hram.get(hname, 0) + rq.ram <= self.ram_lim[hname] + 1e-9)))):
                return (0.0, sid, ())
            heapq.heappop(heap)
        return None

    def elig_hosts(self, t, pools):
        lex = bool((self.P.get('line_exclude_hosts') or {}).get(t.line))
        ek = (pools, t.hosts, t.requires_cap, t.line if lex else '')
        hosts = self.elig.get(ek)
        if hosts is None:
            hosts = self.elig[ek] = [(n, h) for n, h in self.hosts_sorted if not self.host_filter(t, h, pools)]
        return hosts

    def reserve_for(self, t, pools):
        """Reserve the least-occupied eligible online GPU(s) large enough for a starving task so no other job steals them."""
        need = max(1, t.req.gpus)
        lock = self.group_tier.get(t.fairness_group) if t.fairness_group else None
        if need <= 1:
            best = None
            for hname, h in self.hosts_sorted:
                if hname in self.drive_hosts or self.host_filter(t, h, pools):
                    continue
                if t.artifacts_in and stage_plan(self.s, t, h, self.P) is None:
                    continue          # Skip hosts that lack required artifacts and cannot stage them
                for sid in self.gpu_slots.get(hname, ()):
                    sl, u = self.slots[sid], self.su[sid]
                    if sid in self.reserved or sl.state != 'up' or (lock and sl.tier != lock) or _sv(sl, t) + 1e-9 < t.req.vram or u[3]:
                        continue
                    k = (u[0], u[2], sid)
                    if best is None or k < best[0]:
                        best = (k, sid)
            if best:
                self.reserved[best[1]] = t.id
                LAST_STARVE[best[1]] = t.id
            return best[1] if best else None
        best_host = None
        now = self.now
        for hname, h in self.hosts_sorted:
            if hname in self.drive_hosts or self.host_filter(t, h, pools):
                continue
            if t.req.cpu > h.cpu + 1e-9 or (h.ram > 0 and t.req.ram > h.ram + 1e-9):
                continue
            if t.artifacts_in and stage_plan(self.s, t, h, self.P) is None:
                continue
            cands = []
            for sid in self.gpu_slots.get(hname, ()):
                sl, u = self.slots[sid], self.su[sid]
                if sid in self.reserved or sl.state != 'up' or (lock and sl.tier != lock) or _sv(sl, t) + 1e-9 < t.req.vram:
                    continue
                if u[2] == 0:
                    clear_s = 0.0
                else:
                    clear_s = max(
                        (max(0.0, r.est_s - (now - (r.started_ts or now))) for r in self.by_slot.get(sid, ())),
                        default=0.0,
                    )
                cands.append((clear_s, u[0], u[2], sid))
            if len(cands) < need:
                continue
            cands.sort()
            chosen = cands[:need]
            hkey = (max(c[0] for c in chosen), sum(c[0] for c in chosen), sum(c[1] for c in chosen), hname)
            if best_host is None or hkey < best_host[0]:
                best_host = (hkey, tuple(c[3] for c in chosen))
        if best_host:
            for sid in best_host[1]:
                self.reserved[sid] = t.id
                LAST_STARVE[sid] = t.id
            return best_host[1]
        return None

    def _select_gang(self, scored_slots, need):
        """Pick `need` lowest-ranked eligible slots on one host without exceeding acquirable quota_group caps."""
        if len(scored_slots) < need:
            return None
        chosen, q_add = [], {}
        slots, quotas, q_used = self.slots, self.s.quotas, self.quota_used
        for item in scored_slots:
            sid = item[3]
            sl = slots[sid]
            if sl.state == 'acquirable' and sl.quota_group:
                qg = sl.quota_group
                if q_used.get(qg, 0) + q_add.get(qg, 0) >= quotas.get(qg, 10**9):
                    self._task_quota_wait.add(qg)
                    continue
                q_add[qg] = q_add.get(qg, 0) + 1
            chosen.append(item)
            if len(chosen) == need:
                return chosen
        return None

    def _usable_gang_count(self, fit_sids):
        """Count how many fitting slots on a host can be used simultaneously without exceeding acquirable quotas."""
        cnt, q_add = 0, {}
        slots, quotas, q_used = self.slots, self.s.quotas, self.quota_used
        for sid in sorted(fit_sids, key=lambda x: (slots[x].state == 'acquirable', x)):
            sl = slots[sid]
            if sl.state == 'acquirable' and sl.quota_group:
                qg = sl.quota_group
                if q_used.get(qg, 0) + q_add.get(qg, 0) >= quotas.get(qg, 10**9):
                    continue
                q_add[qg] = q_add.get(qg, 0) + 1
            cnt += 1
        return cnt

    def _best_gang(self, t, pools, *, scoring):
        need = t.req.gpus
        hosts = self.elig_hosts(t, pools) if self._default_host_filters else self.hosts_sorted
        h_checks, s_checks = self._h_checks, self._s_checks
        ctx = self._ctx.init_task(self, t, pools, eligible_hosts=hosts if self._default_host_filters else None)
        room, rv_lim = self.room, t.req.vram - 1e-9
        use_room_skip = self._default_slot_filters and ctx.gpu
        slots, su = self.slots, self.su
        best = None
        for hname, h in hosts:
            ctx.set_host(self, hname, h)
            for chk in h_checks:
                if chk(self, t, ctx) is not None:
                    break
            else:
                if len(ctx.cands) < need or (use_room_skip and room[hname] < rv_lim):
                    continue
                eligible = []
                for sid in ctx.cands:
                    ctx.sid = sid
                    ctx.slot = slots[sid]
                    ctx.usage = su[sid]
                    for chk in s_checks:
                        if chk(self, t, ctx) is not None:
                            break
                    else:
                        res = scoring(self, t, ctx)
                        if isinstance(res, tuple):
                            score, tie = res
                        else:
                            u = ctx.usage
                            score, tie = float(res), (u[2], 0.0, u[0] - ctx.slot.vram, sid)
                        eligible.append((1 if ctx.usage[2] > 0 else 0, score, tie, sid))
                if len(eligible) < need:
                    continue
                eligible.sort(key=lambda x: (x[0], x[1], x[2]))
                chosen = self._select_gang(eligible, need)
                if not chosen:
                    continue
                scores = [x[1] for x in chosen]
                host_score = max(scores) + 0.01 * sum(scores)
                n_stacked = sum(x[0] for x in chosen)
                all_up = all(slots[x[3]].state == 'up' for x in chosen)
                tier_key = 0 if (n_stacked == 0 and all_up) else 1
                chosen_sids = tuple(sorted(
                    (x[3] for x in chosen),
                    key=lambda s_id: (int(slots[s_id].index) if (slots[s_id].index and slots[s_id].index.isdigit()) else 10**9, s_id),
                ))
                host_tie = (n_stacked, tuple(x[2] for x in chosen), chosen_sids)
                cand_key = (tier_key, host_score, host_tie)
                if best is None or cand_key < best[0]:
                    best = (cand_key, host_score, chosen_sids, ctx.stage_plan[1])
        return None if best is None else (best[1], best[2], best[3])

    def best_slot(self, t, pools, *, scoring=None):
        self._task_quota_wait = set()
        score_fn = self.scoring if scoring is None else scoring
        if t.req.gpus > 1:
            return self._best_gang(t, pools, scoring=score_fn)
        if self._default_host_filters:
            hosts = self.elig_hosts(t, pools)
        else:
            hosts = self.hosts_sorted
        h_checks, s_checks = self._h_checks, self._s_checks
        ctx = self._ctx.init_task(self, t, pools, eligible_hosts=hosts if self._default_host_filters else None)
        room, rv_lim = self.room, t.req.vram - 1e-9
        use_room_skip = self._default_slot_filters and ctx.gpu
        slots, su = self.slots, self.su
        best = None
        has_up_local = False
        cold_colab = []
        for hname, h in hosts:
            ctx.set_host(self, hname, h)
            for chk in h_checks:
                if chk(self, t, ctx) is not None:
                    break
            else:
                if use_room_skip and room[hname] < rv_lim:
                    continue
                for sid in ctx.cands:
                    ctx.sid = sid
                    ctx.slot = slots[sid]
                    ctx.usage = su[sid]
                    for chk in s_checks:
                        if chk(self, t, ctx) is not None:
                            break
                    else:
                        if ctx.colab and ctx.gpu and ctx.slot.state != 'up':
                            cold_colab.append((hname, h, sid, ctx.stage_plan))
                            continue
                        if (not ctx.colab and ctx.gpu and ctx.slot.state == 'up'
                                and not ctx.stage_plan[1]):
                            has_up_local = True
                        res = score_fn(self, t, ctx)
                        if isinstance(res, tuple):
                            score, tie = res
                        else:
                            u = ctx.usage
                            score, tie = float(res), (u[2], 0.0, u[0] - ctx.slot.vram, sid)
                        if best is None or score < best[0] or (score == best[0] and tie < best[1]):
                            best = (score, tie, sid, ctx.stage_plan[1])
        if cold_colab:
            ctx.has_up_local = has_up_local
            for hname, h, sid, sp in cold_colab:
                sl = slots[sid]
                if has_up_local and (ctx.burn or sl.state == 'booting'):
                    continue
                ctx.set_host(self, hname, h)
                ctx.stage_plan = sp
                ctx.sid = sid
                ctx.slot = sl
                ctx.usage = su[sid]
                res = score_fn(self, t, ctx)
                if isinstance(res, tuple):
                    score, tie = res
                else:
                    u = ctx.usage
                    score, tie = float(res), (u[2], 0.0, u[0] - sl.vram, sid)
                if best is None or score < best[0] or (score == best[0] and tie < best[1]):
                    best = (score, tie, sid, sp[1])
        return None if best is None else (best[0], best[2], best[3])

    def heavy(self, t):
        """Return True if GPU task `t` is heavy compute (see _heavy). Multi-GPU tasks are always heavy; CPU-only tasks return False."""
        if t.req.vram <= 0 and not t.exclusive:
            return False
        if t.req.gpus > 1:
            return True
        fv = self.s.fam_sm.get(t.family or t.id)
        v = max(t.req.sm, fv) if (t.req.sm > 0 and fv is not None) else (t.req.sm if t.req.sm > 0 else fv)
        return _heavy(t.kind, v, self.P['heavy_sm'])

    def whole(self, t, sl):
        """Return True if train-large/llm-serve requests >= whole_frac of slot VRAM (no heavy peers)."""
        return t.kind in WHOLE_KINDS and t.req.vram >= self.P['whole_frac'] * sl.vram - 1e-9

    def heavy_pending_by_host(self):
        """Map hosts reachable by remaining pending heavy GPU tasks to Counter({vram: count})."""
        if self._hh_pending is None:
            hp = {}
            for t in self.s.tasks:
                rem = _instances(t) - self.placed_cnt.get(t.id, 0)
                if rem > 0 and self.heavy(t):
                    v = t.req.vram
                    ng = max(1, t.req.gpus)
                    for n, _ in self.elig_hosts(t, t.pools):
                        c = hp.setdefault(n, collections.Counter())
                        c[v] += rem * ng
            self._hh_pending = hp
        return self._hh_pending

    def _heavy_reqs_asc(self, hname, limit):
        cnt = self.heavy_pending_by_host().get(hname)
        if not cnt or limit <= 0:
            return []
        out = []
        for v in sorted(cnt):
            take = min(cnt[v], limit - len(out))
            out.extend([v] * take)
            if len(out) >= limit:
                break
        return out

    def heavy_min_vram(self):
        """Map hosts reachable by pending heavy GPU tasks to the minimum requested VRAM."""
        hp = self.heavy_pending_by_host()
        return {n: min(c) for n, c in hp.items() if c}

    def heavy_hosts(self):
        """Hosts reachable by pending heavy GPU tasks (by pool/caps); used by eval/api to preserve empty cards."""
        return set(self.heavy_min_vram())

    def oversized_hosts(self):
        """Hosts reachable by pending oversized GPU tasks (req.vram > h200_only_gib); lazily computed once per round."""
        if self._oh is None:
            oh = set()
            lim = float(self.P['h200_only_gib'])
            for t in self.s.tasks:
                if _instances(t) and t.req.vram > lim + 1e-9:
                    oh.update(n for n, _ in self.elig_hosts(t, t.pools))
            self._oh = oh
        return self._oh

    def stack_gate(self, t, sl, sid, crit):
        """Heavy-job stacking gate when a GPU already has k>=1 heavy jobs (same or mixed families).
        Returns '' if stacking is allowed, otherwise a short explanation."""
        P, k = self.P, self.hk[sid]
        if not self._stack_heavy[sl.host]:
            return 'conservative mode (stacking a second heavy job on the same GPU is disabled)'
        if sid in self.hadd:
            return 'already added one heavy job to this GPU this round (max 1 per round until throughput is measured)'
        u = self.su.get(sid) or [0.0, 0.0, 0, False]
        small = (sl.vram >= P['crit_small_card_gib'] and t.req.vram <= P['crit_small_gib'] + 1e-9 and k < P['crit_small_max']
                 and u[0] <= P['crit_small_gib'] * max(u[2], 1) + 1e-9)        # Small-job exception (all jobs on card <= crit_small_gib)
        if sid in self.hcrit and not small:
            return f'card has a critical-path heavy job (descendants >= {P["crit_solo"]}); no heavy stacking'
        if crit and not small:
            return f'critical-path heavy job (descendants >= {P["crit_solo"]}); will not co-locate with other heavy jobs'
        if sid in self.hwhole:
            return f'card has a whole-card job (train-large/llm-serve >= {P["whole_frac"]:.0%} VRAM); no heavy stacking'
        if self.whole(t, sl):
            return f'{t.kind} requesting >= {P["whole_frac"]:.0%} VRAM runs whole-card; no heavy stacking'
        age = self.now - self.hlast.get(sid, 0.0)
        ut = self.s.slot_util.get(sid)
        if ut is not None and ut < P['stack_util_max'] and age >= P['stack_util_settle_s']:
            return ''                                     # a) Measured card util shows headroom
        st = self.s.thru.get((t.family or t.id, sl.tier)) or {}
        g = P['stack_min_gain']
        if k in st and (k + 1) in st:                     # b) Measured k -> k+1 whole-card throughput gain
            gain = (k + 1) * st[k + 1] / max(k * st[k], 1e-12) - 1.0
            return '' if gain >= g - 1e-9 else f'card has {k} heavy job(s); measured stacking gain {gain:+.0%} < {g:.0%}'
        if (k + 1) not in st:                             # c) Exploration: probe +1 after latest job runs >= stack_probe_s
            probe_s = self._stack_probe_s[sl.host]
            if age >= probe_s:
                return ''
            return (f'card has {k} heavy job(s); latest ran {max(age, 0) / 60:.0f}m, '
                    f'waiting {probe_s / 60:.0f}m to measure throughput' + (f' (util {ut:.0%})' if ut is not None else ''))
        return f'card has {k} heavy job(s); have {k + 1}-way sample but missing {k}-way baseline to confirm >= {g:.0%} gain'

    def _coarse_fam(self, fam: str) -> str:
        c = self._coarse_cache.get(fam)
        if c is not None:
            return c
        base, sep, k = (fam or '').partition(':pack')
        c = _COARSE_RE.sub(lambda m: m.group(1) if m.group(1) else '#', base) + sep + k
        self._coarse_cache[fam] = c
        return c

    def _lookup_pair_factor(self, tier_map, fam, kind, peer_fam, peer_kind):
        """3-tier measured slowdown lookup: exact family -> coarse calib_key -> kind+tier."""
        ex = (tier_map.get(fam) or {}).get(peer_fam)
        if isinstance(ex, (int, float)):
            return float(ex)
        coarse_map = tier_map.get('_coarse')
        if coarse_map:
            cf = self._coarse_fam(fam)
            cp = self._coarse_fam(peer_fam)
            cv = (coarse_map.get(cf) or {}).get(cp)
            if isinstance(cv, (int, float)):
                return float(cv)
        if kind and peer_kind:
            kmap = tier_map.get('_kind')
            if kmap:
                kv = (kmap.get(kind) or {}).get(peer_kind)
                if isinstance(kv, (int, float)):
                    return float(kv)
        return None

    def _sharing_factor(self, t, sl, load):
        if not self._has_paired:
            return 1.0 + load
        tier_map = self.s.paired_slowdown.get(sl.tier)
        if not tier_map:
            return 1.0 + load
        peers = self.slot_families.get(sl.id)
        if not peers:
            return 1.0 + load
        n = len(peers)
        if self.su[sl.id][2] != n:
            return 1.0 + load
        pkinds = self.slot_kinds.get(sl.id, ())
        fam = t.family or t.id
        if n == 1:
            f = self._lookup_pair_factor(tier_map, fam, t.kind, peers[0], pkinds[0] if pkinds else '')
            return f if f is not None else 1.0 + load
        found_any = False
        excess = 0.0
        for idx, pf in enumerate(peers):
            pk = pkinds[idx] if idx < len(pkinds) else ''
            f = self._lookup_pair_factor(tier_map, fam, t.kind, pf, pk)
            if f is not None:
                found_any = True
                excess += max(0.0, f - 1.0)
            else:
                excess += load / n
        return (1.0 + excess) if found_any else 1.0 + load

    def commit_run(self, t, sid, plan):
        sids = (sid,) if isinstance(sid, str) else tuple(sid)
        sid0 = sids[0]
        sl0 = self.slots[sid0]
        h = sl0.host
        ng = len(sids)
        self.placed_cnt[t.id] += 1
        is_hv = (t.req.vram > 0 or t.exclusive) and self.heavy(t)
        if is_hv and self._hh_pending is not None:
            v = t.req.vram
            for n, _ in self.elig_hosts(t, t.pools):
                cnt = self._hh_pending.get(n)
                if cnt and cnt.get(v, 0) > 0:
                    if cnt[v] <= ng:
                        del cnt[v]
                    else:
                        cnt[v] -= ng
        if sl0.index is not None and h not in self.drive_hosts and is_hv:
            is_crit = self.s.desc.get(t.id, 0) >= self.P['crit_solo']
            for s_id in sids:
                sl = self.slots[s_id]
                self.hk[s_id] += 1                 # At most one new heavy job per card per round
                self.hadd.add(s_id)
                self.hlast[s_id] = self.now
                if is_crit:
                    self.hcrit.add(s_id)
                if self.whole(t, sl):
                    self.hwhole.add(s_id)
        deps = tuple(a for a, _ in plan) if plan else ()
        for pp in self.provider_plugins:
            pp.on_commit(self, t, sids)
        for a, src in plan:
            if src is not None:
                dst = self.s.hosts[h].pool
                for pp in self.provider_plugins:
                    dst = pp.stage_dst_pool(self, dst)
                self.out.append(Decision('stage', task=t.id, slot=sid0, artifact=a, src=src, dst=dst))
        if any(self.slots[s_id].state in ('acquirable', 'booting') for s_id in sids):
            # Never dispatch `run` onto an acquirable/booting slot; emit `acquire`, reserve all gang slots, and wait for `up`.
            for s_id in sids:
                sl = self.slots[s_id]
                if sl.state == 'acquirable':
                    self.out.append(Decision('acquire', slot=s_id))
                    self.quota_used[sl.quota_group] = self.quota_used.get(sl.quota_group, 0) + 1
                    self.slots[s_id] = _replace_state(sl, 'booting')
                self.reserved[s_id] = t.id
                self.used_now.add(s_id)
            return
        self.out.append(Decision('run', t.id, sid0, '', '', '', '', '', deps, sids))
        rq = t.req
        per_slot_cpu = rq.cpu / ng
        hpack = self._hpar(h, 'pack')
        job_esm = self._job_eff_sm(t.kind, rq.sm, t.family or t.id) if sl0.index is not None else 0.0
        room_changed = False
        for s_id in sids:
            sl, u = self.slots[s_id], self.su[s_id]
            if self._has_paired:
                self.slot_families[s_id].append(t.family or t.id)
                self.slot_kinds[s_id].append(t.kind or '')
            was = sl.vram if u[2] == 0 else -1.0 if u[3] else hpack * sl.vram - u[0]
            if u[2] == 0 and sl.index is not None:
                self.occ[h] += 1
                self.gused[self.base_group.get(h, h)] += 1
            for uu in (u, self.fu[s_id]):
                uu[0] += rq.vram; uu[1] += rq.sm; uu[2] += 1; uu[3] = uu[3] or t.exclusive
            self.su_cpu[s_id] = self.su_cpu.get(s_id, 0.0) + per_slot_cpu
            if sl.index is not None:
                self.su_eff_sm[s_id] = self.su_eff_sm.get(s_id, 0.0) + job_esm
            self.used_now.add(s_id)
            if sl.index is not None and was >= self.room[h]:
                room_changed = True
        if sl0.index is not None:
            self._refresh_host_gpu_reserves(h)
        for hc in (self.hu[h], self.hf[h]):
            hc[0] += rq.cpu; hc[1] += rq.ram
        if sl0.index is None:
            self.hcpu[h] = self.hcpu.get(h, 0) + rq.cpu
            self.hram[h] = self.hram.get(h, 0) + rq.ram
        lv = self.lv.setdefault(t.line, [0.0, 0.0])
        lv[0] += rq.vram * ng; lv[1] += rq.cpu
        self.shares.pop(t.line, None)
        if t.fairness_group:
            self.group_tier.setdefault(t.fairness_group, sl0.tier)
        if room_changed:
            self.host_room(h)

    def weight(self, t, r):
        P = self.P
        if r.filler and not t.filler:
            return P['w_cap']
        if t.priority < r.priority:
            return min(P['w_cap'], 1.0 + r.priority - t.priority)
        tv = t.req.vram * max(1, t.req.gpus)
        rv = r.D.vram * max(1, len(r.slots or (r.slot,)))
        if (r.line != t.line and t.priority <= r.priority and self.norm(t.line, tv, t.req.cpu) <= 1.0
                and self.norm(r.line, -rv, -r.D.cpu) >= 1.0):
            return 1.0                    # Reclaim lent fair-share: owner stays <= share and borrower stays >= share
        return 0.0

    def try_preempt(self, t, pools):
        """Preempt only when benefit > preempt_cost; if an in-flight drain/kill will free room, just reserve. Returns True if handled."""
        if t.req.gpus > 1:
            return False
        P, now, best = self.P, self.now, None
        lock = self.group_tier.get(t.fairness_group) if t.fairness_group else None
        for hname in sorted(self.s.hosts):
            h = self.s.hosts[hname]
            if self.host_filter(t, h, pools) or stage_plan(self.s, t, h, P) is None:
                continue
            for sid in self.candidates(t, hname):
                sl = self.slots[sid]
                if sid in self.reserved or sl.state not in ('up', 'booting') or (lock and sl.tier != lock) or t.req.vram > sl.vram:
                    continue
                in_flight = (self.fu[sid][2] < self.su[sid][2]
                             or self.hf[hname][0] < self.hu[hname][0] - 1e-9
                             or self.hf[hname][1] < self.hu[hname][1] - 1e-9)
                if in_flight and _fits(self.fu[sid], _sv(sl, t), t.req, t.exclusive, P['pack']) and _host_fits(self.hf[hname], h, t.req):
                    self.reserved[sid] = t.id     # Wait for in-flight drain/kill to free this slot
                    return True
                # CPU-only tasks may only preempt jobs on the CPU slot, never GPU jobs.
                pool_r = self.by_slot.get(sid, []) if sl.index is not None else [r for r in self.by_host.get(hname, []) if r.slot == sid]
                vics = sorted((preempt_cost(r, now), r.id, r) for r in pool_r
                              if not (r.draining or r.stopping or r.id in self.stopped)
                              and (r.array or r.resumable or P['kill_nonresumable'])
                              and (r.array or r.filler or not P['preempt_only_filler']))
                u, hc, chosen, cost = list(self.fu[sid]), list(self.hf[hname]), [], 0.0
                ok = False
                for c, _, r in vics:
                    w = self.weight(t, r)
                    rem = max(P['min_rem_s'], r.est_s - (now - r.started_ts))
                    if w <= 0 or w * rem <= c:
                        continue
                    chosen.append(r); cost += c
                    if r.slot == sid:
                        u[0] -= r.D.vram; u[1] -= r.D.sm; u[2] -= 1
                        u[3] = any(x.exclusive for x in self.by_slot.get(sid, []) if x not in chosen and not (x.draining or x.stopping))
                    hc[0] -= r.D.cpu; hc[1] -= r.D.ram
                    if _fits(u, _sv(sl, t), t.req, t.exclusive, P['pack']) and _host_fits(hc, h, t.req):
                        ok = True
                        break
                if ok and (best is None or (cost, sid) < (best[0], best[1])):
                    best = (cost, sid, chosen)
        if best is None:
            return False
        cost, sid, chosen = best
        for r in chosen:
            self.stopped.add(r.id)
            why = f'preempt for {t.id}: cost {preempt_cost(r, now):.0f}s < benefit'
            self.out.append(Decision('drain' if r.array else 'kill', task=r.task, slot=r.slot, attempt=r.id, reason=why))
            for rsid in (r.slots or (r.slot,)):
                if rsid in self.fu:
                    u = self.fu[rsid]
                    u[0] -= r.D.vram; u[1] -= r.D.sm; u[2] -= 1
                    u[3] = any(x.exclusive for x in self.by_slot.get(rsid, []) if x.id not in self.stopped and not (x.draining or x.stopping))
            self.hf[r.host][0] -= r.D.cpu; self.hf[r.host][1] -= r.D.ram
        self.reserved[sid] = t.id
        return True


def _replace_state(sl, state):
    from dataclasses import replace
    return replace(sl, state=state)


def _instances(t):
    if not t.array:
        return 1 if t.todo > 0 and t.workers == 0 else 0
    want = max(0, t.todo - max(0, t.workers - t.leased))
    if t.max_workers:
        want = min(want, max(0, t.max_workers - t.workers))
    return want


LAST_STARVE = {}


def solve(s, now: float, *, scoring=None, host_filters=None, slot_filters=None, provider_plugins=DEFAULT_PROVIDER_PLUGINS) -> list:
    """Compute one scheduling round of decisions: run, stage, acquire, release, drain, kill."""
    s = _cpu_only(s)              # Ensure kind=cpu tasks never occupy GPU slots
    R = _Round(s, now, scoring=scoring, host_filters=host_filters, slot_filters=slot_filters, provider_plugins=provider_plugins)
    out, P = R.out, R.P
    default_pipeline = R._default_host_filters and R._default_slot_filters
    default_scoring = (R.scoring is legacy_score or R.scoring is cost_score)
    has_hard_tasks = bool((s.params or {}).get('hard_exclude_tasks'))
    dom_plugins = tuple(p for p in R.provider_plugins if type(p).dominance_key is not SolverProviderPlugin.dominance_key)
    line_ex = P.get('line_exclude_hosts') or {}
    LAST_STARVE.clear()       # Anti-starvation reservations {slot: task} for hub display only
    # Reclaimed cards (owner returned): evict pool jobs immediately (TaskArrays drain at item boundary).
    for sl in s.slots:
        if sl.state == 'reclaim':
            for r in R.by_slot.get(sl.id, []):
                if not (r.draining or r.stopping or r.id in R.stopped):
                    R.stopped.add(r.id)
                    out.append(Decision('drain' if r.array else 'kill', task=r.task, slot=sl.id, attempt=r.id, reason='reclaim: owner returned'))
    # Per-line queues dequeued by (filler, effective_priority, over_share, share, submit_ts) for DRF across lines.
    # Critical-path boost lowers effective priority by crit_w * log2(1 + descendants) for dequeue order only;
    # preemption still compares original priority so victims cannot oscillate.
    cw, desc = P['crit_w'], s.desc
    prio = {t.id: t.priority - cw * math.log2(1 + desc[t.id]) for t in s.tasks if desc.get(t.id)} if cw and desc else {}
    queues = {}
    for t in sorted(s.tasks, key=lambda t: (t.filler, prio.get(t.id, t.priority), t.submit_ts, t.id)):
        n = _instances(t)
        if n:
            queues.setdefault(t.line, []).append([t, n])
    def item(line, qi):
        t = queues[line][qi][0]
        sh = R.share(line)
        return (t.filler, prio.get(t.id, t.priority), sh > 1.0, sh, t.submit_ts, t.id, line, qi)
    heap = [item(line, 0) for line in sorted(queues)]
    heapq.heapify(heap)
    infeasible, no_victim, tries, reserved_keys, quota_blocked_groups = {}, set(), 0, set(), set()     # Dominance pruning: larger demand vectors under the same constraints also fail
    cur = heapq.heappop(heap) if heap else None
    while cur is not None:
        line, qi = cur[6], cur[7]
        entry = queues[line][qi]
        t = entry[0]
        pools = effective_pools(s, t) if (t.artifacts_in or t.privacy_tier == 'restricted' or has_hard_tasks) else t.pools
        rq = t.req
        gpu_t = rq.vram > 0 or t.exclusive
        hv_t = gpu_t and R.heavy(t)
        light_t = R._eval_proven_light(t) if gpu_t else False
        eff_sm_t = max(rq.sm, R._job_eff_sm(t.kind, rq.sm, t.family or t.id)) if gpu_t else 0.0
        prov_dom = tuple(pp.dominance_key(R, t) for pp in dom_plugins) if dom_plugins else ()
        key = (
            pools, t.hosts, t.requires_cap, t.artifacts_in,
            R.group_tier.get(t.fairness_group) if t.fairness_group else None,
            gpu_t, rq.gpus,
            t.line if line_ex.get(t.line) else '',
            hv_t, (t.family or t.id) if (hv_t and s.thru) else '',
            t.kind in WHOLE_KINDS if hv_t else False,
            (s.desc.get(t.id, 0) >= P['crit_solo']) if hv_t else False,
            prov_dom,
        )
        v0, v1, v2, v3, v4, v5, v6, v7 = rq.vram, rq.sm, eff_sm_t, rq.cpu, rq.ram, t.exclusive, not t.resumable, (not light_t) if gpu_t else False
        vec = (v0, v1, v2, v3, v4, v5, v6, v7)
        blocked = placed = False
        R._task_quota_wait = set()
        if default_pipeline:
            for f in infeasible.get(key, ()):
                if f[0] <= v0 and f[1] <= v1 and f[2] <= v2 and f[3] <= v3 and f[4] <= v4 and f[5] <= v5 and f[6] <= v6 and f[7] <= v7:
                    blocked = True
                    break
        if not blocked:
            best = False
            if default_pipeline and default_scoring and rq.gpus == 1 and not (rq.vram > 0 or t.exclusive or t.artifacts_in or t.prefer or t.fairness_group or t.avoid_slots):
                best = R.best_fast(t, pools, vec, False)
            if best is False:
                R.gain_blocked = False
                best = R.best_slot(t, pools)
            if best:
                R.commit_run(t, best[1], best[2])
                placed = True
                entry[1] -= 1
            else:
                quota_blocked_groups.update(R._task_quota_wait)
                if default_pipeline and not R.gain_blocked:        # Do not prune peers when blocked solely by task-specific Colab ETA gain
                    infeasible.setdefault(key, []).append(vec)
        if not placed and not t.filler and (t.workers == 0 or not t.array):
            pre = False
            if tries < P['preempt_tries'] and (key, vec) not in no_victim:
                tries += 1
                pre = R.try_preempt(t, pools)
                if not pre:
                    no_victim.add((key, vec))
            # Anti-starvation reservation (at most 3 per round, one per constraint key); oversized jobs reserve faster.
            res_wait = P['h200_reserve_after_s'] if rq.vram > P['h200_only_gib'] else P['reserve_after_s']
            if (not pre and len(reserved_keys) < 3 and rq.vram > 0 and now - t.submit_ts >= res_wait
                    and (key, vec) not in reserved_keys and R.share(line) <= 1.0):
                reserved_keys.add((key, vec))
                R.reserve_for(t, pools)
        nxt = item(line, qi) if placed and entry[1] > 0 else item(line, qi + 1) if qi + 1 < len(queues[line]) else None
        cur = heapq.heappushpop(heap, nxt) if nxt is not None else heapq.heappop(heap) if heap else None
    # Release idle paid/quota-bound GPUs (use shorter quota_release_idle_s when another ready task waits on that quota_group).
    q_rel_s = float(P.get('quota_release_idle_s', 90.0))
    for sl in sorted(R.slots.values(), key=lambda x: x.id):
        q_wait = bool(sl.quota_group and sl.quota_group in quota_blocked_groups)
        need_idle = min(sl.release_idle_s, q_rel_s) if q_wait else sl.release_idle_s
        if ((sl.acquire_cost > 0 or sl.quota_group) and sl.index is not None and sl.state == 'up' and R.su[sl.id][2] == 0
                and sl.id not in R.used_now and sl.idle_since is not None and now - sl.idle_since >= need_idle):
            why = (f'idle {now - sl.idle_since:.0f}s (quota {sl.quota_group} waiter)'
                   if (q_wait and need_idle < sl.release_idle_s) else f'idle {now - sl.idle_since:.0f}s')
            out.append(Decision('release', slot=sl.id, reason=why))
    return out


def explain(s, task_id: str, now: float, *, host_filters=None, slot_filters=None, provider_plugins=DEFAULT_PROVIDER_PLUGINS) -> dict:
    """/v1/why: per-host placement block reasons and T_finish = stage + queue + run breakdown."""
    s = _cpu_only(s)
    t = next((x for x in s.tasks if x.id == task_id), None)
    if t is None:
        return dict(task=task_id, ready=False, hosts=[])
    R = _Round(s, now, host_filters=host_filters, slot_filters=slot_filters, provider_plugins=provider_plugins)
    pools, rows = effective_pools(s, t), []
    ctx = EvalCtx.for_task(R, t, pools)
    h_filters, s_filters = R.host_filters, R.slot_filters
    for hname, h in R.hosts_sorted:
        ctx.set_host(R, hname, h)
        reason = ''
        for hf in h_filters:
            why = hf.check(R, t, ctx)
            if why is not None:
                reason = why
                break
        row = dict(host=hname, pool=h.pool, reason=reason)
        if not reason:
            notes, qs, slot_waits, gain_reasons, fit_sids = [], [], [], [], []
            for sid in ctx.cands:
                ctx.set_slot(R, sid)
                for sf in s_filters:
                    why = sf.check(R, t, ctx)
                    if why is not None:
                        notes.append(f'{sid}: {why}')
                        if sf.queueable:
                            rem_list = [max(0.0, r.est_s - (now - r.started_ts)) for r in R.by_slot.get(sid, [])]
                            qs += rem_list
                            if rem_list:
                                slot_waits.append(max(rem_list))
                        if sf.name == 'colab_gain':
                            gain_reasons.append(why)
                        break
                else:
                    notes.append(f'{sid}: fits now')
                    fit_sids.append(sid)
            need = max(1, t.req.gpus)
            if need > 1:
                usable_fit = R._usable_gang_count(fit_sids)
                row['slots'] = notes
                row['stage_s'] = round(ctx.stage_plan[0], 1)
                row['run_s'] = round(t.est_s, 1)
                if usable_fit >= need:
                    row['queue_s'] = 0.0
                    row['t_finish_s'] = round(row['stage_s'] + row['run_s'], 1)
                else:
                    row['reason'] = f'gang needs {need} GPUs, only {usable_fit}/{need} fit now'
                    missing = need - usable_fit
                    row['queue_s'] = round(sorted(slot_waits)[missing - 1], 1) if len(slot_waits) >= missing else None
                    row['t_finish_s'] = None if row['queue_s'] is None else round(row['stage_s'] + row['queue_s'] + row['run_s'], 1)
            else:
                any_fit = bool(fit_sids)
                if ctx.colab and not any_fit and gain_reasons and not qs:
                    row['reason'] = min(gain_reasons)
                else:
                    row['slots'] = notes
                    row['stage_s'] = round(ctx.stage_plan[0], 1)
                    row['queue_s'] = 0.0 if any_fit else round(min(qs), 1) if qs else None
                    row['run_s'] = round(t.est_s, 1)
                    row['t_finish_s'] = None if row['queue_s'] is None else round(row['stage_s'] + row['queue_s'] + row['run_s'], 1)
        rows.append(row)
    return dict(task=task_id, ready=True, pools=sorted(pools) if pools is not None else None, hosts=rows)


def no_gpu_warning(task, slots, hosts, now, stale_s) -> str:
    """Text to return with a GPU job that no live node can run; '' while no node has reported in yet."""
    online = {h for h, v in hosts.items() if now - v['last'] <= stale_s}
    if task.req.vram <= 0 or not online or any(s.index is not None and (s.virtual or s.host in online) for s in slots):
        return ''
    return ('No node with a GPU is online, so this job waits until one joins. '
            'If it does not need a GPU, cancel it and submit it again with --cpu-only (in a script: # gpu_gib=0). '
            'If a node has a GPU that x-sched does not know, run: x-sched node add NODE')


def admit(task, *, known_tasks, batch=(), slot_caps=None, host_gpu_caps=None, artifacts=None, script_bytes=None, no_privacy_rules=False, script_path_guard=False) -> list:
    """Hard admission checks; return a list of rejection reasons (empty list = admitted).
    `slot_caps` maps pool -> largest usable single-GPU VRAM; `host_gpu_caps` maps pool -> max GPUs on a single host."""
    why = []
    gpus = getattr(task.req, 'gpus', 1)
    if isinstance(gpus, bool) or not isinstance(gpus, int) or gpus < 1:
        why.append(f'gpus={gpus!r} must be an integer >= 1')
    elif gpus > 1:
        if task.req.vram <= 0:
            why.append(f'gpus={gpus} requires gpu_gib > 0')
        if host_gpu_caps:
            allowed_g = {p: c for p, c in host_gpu_caps.items() if task.pools is None or p in task.pools}
            if allowed_g and max(allowed_g.values()) < gpus:
                why.append(f'gpus={gpus} exceeds the largest single-host GPU count on allowed pools '
                           f'({", ".join(f"{p}={c}" for p, c in sorted(allowed_g.items()))})')
    if script_bytes is not None:
        try:
            text = script_bytes.decode('utf-8')
        except UnicodeDecodeError as e:
            return [f'script is not UTF-8 (byte {e.start})']
    else:
        text = task.script
    if not text.strip():
        why.append('script is empty')
    hdr = getattr(task, 'hdr', None) or {}
    for field in ('checkpoint_files', 'needs_files'):
        vals = hdr.get(field) or ()
        if isinstance(vals, str):
            vals = [x.strip() for x in vals.split(',') if x.strip()]
        for raw in vals:
            s_raw = str(raw).strip()
            norm = s_raw.replace('\\', '/')
            if (not s_raw or s_raw.startswith(('/', '~')) or '\\' in s_raw
                    or any(c in s_raw for c in '\r\n\x00')
                    or '..' in norm.split('/')):
                why.append(f'{field} must be relative to XP_WORK without "..": {raw!r}')
    if script_path_guard:
        for tok in re.findall(r'[\w.$/{}-]*/[\w./-]*', text):
            bad = excluded_seg(tok)
            if bad:
                why.append(f'script path {tok!r} touches excluded segment {bad!r} (rule script_path_guard; to turn it off, '
                           f'set defaults.script_path_guard to false in cluster.json, then run x-sched up)')
                break
    if not no_privacy_rules:
        arts = artifacts or {}
        for a in task.artifacts_in:
            art = arts.get(a)
            if art and art.privacy_tier == 'restricted':
                wl = set(art.whitelist or [])
                if task.pools is not None and wl and not (set(task.pools) & wl):
                    why.append(f'artifact {a} is restricted to {sorted(wl)}; task pools {task.pools} are outside it')
                if task.pools is not None and set(task.pools) <= DRIVE:
                    why.append(f'artifact {a} is restricted and may never go to pool:drive/Colab')
        if task.privacy_tier == 'restricted' and task.pools is not None and set(task.pools) <= DRIVE:
            why.append('privacy_tier=restricted task may never run on pool:drive/Colab')
    if slot_caps and task.req.vram > 0:
        allowed = {p: c for p, c in slot_caps.items() if task.pools is None or p in task.pools}
        if allowed and max(allowed.values()) < task.req.vram:
            why.append(f'gpu_gib={task.req.vram:g} is more than any GPU offers: {", ".join(f"{c:g} GiB in {p}" for p, c in sorted(allowed.items()))}. '
                       'A GPU offers its memory minus a margin (2 GiB, or what the Rules page of the dashboard says), and at most its limit_gib in cluster.json')
    names = {b.id for b in batch}
    for p in task.after:
        if p == task.id:
            why.append(f'after={p}: task depends on itself')
        elif p not in known_tasks and p not in names:
            why.append(f'after={p}: parent task does not exist')
    if batch:
        graph = {b.id: [p for p in b.after if p in names] for b in batch}
        seen, stack = set(), set()
        def cyc(n):
            if n in stack:
                return True
            if n in seen:
                return False
            seen.add(n); stack.add(n)
            hit = any(cyc(p) for p in graph.get(n, []))
            stack.discard(n)
            return hit
        if task.id in graph and cyc(task.id):
            why.append(f'DAG cycle through {task.id}')
    return why
