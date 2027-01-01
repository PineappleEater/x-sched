"""Pluggable filter and scoring pipeline shared by solver.best_slot and solver.explain.

Each hard constraint is a Filter with `name` and `check(rnd, task, ctx) -> str | None`
(None = pass; non-empty string = short English rejection reason). Host-level filters
(`HOST_FILTERS = STATIC_HOST_FILTERS + DYNAMIC_HOST_FILTERS`) run before slot-level
filters (`SLOT_FILTERS`). Soft preferences live in `legacy_score(rnd, task, ctx)` and
can be swapped via the `scoring` parameter of `solve()` / `_Round`.
"""
from __future__ import annotations

DRIVE = frozenset({'pool:drive'})
# Colab (pool:drive) guardrails: accept only requires_cap=colab GPU jobs, block >6h non-resumable jobs,
# hold per-family fan-out until the first job is stable for COLAB_STABLE_S, and boot at most one VM at a time.
COLAB_CAP, COLAB_MAX_EST_S, COLAB_STABLE_S = 'colab', 6 * 3600.0, 60.0
# Auto-Colab eligibility added by hub: overflow-only (no burn-mode priority boost over idle local GPUs).
COLAB_AUTO = 'colab_auto'
_SOFT_CAPS = frozenset({COLAB_CAP, 'a100', COLAB_AUTO, 'loopback_127_0_0_1'})
_NOSTAGE = (0.0, ())
# Task kinds (# kind=); empty or unrecognized falls back to measured/default rules.
KINDS = frozenset({'train-small', 'train-large', 'eval', 'llm-serve', 'cpu', 'api'})
HEAVY_KINDS = frozenset({'train-small', 'train-large', 'llm-serve'})    # Treated as heavy even without SM samples
WHOLE_KINDS = frozenset({'train-large', 'llm-serve'})                   # Requesting >= whole_frac VRAM runs whole-card
FILL_KINDS = frozenset({'eval', 'api'})                                 # Prefer spare VRAM on busy cards when heavy jobs wait


def task_kind(t):
    """Return normalized task kind (# kind=), or '' if undeclared or unrecognized."""
    k = str((t.hdr or {}).get('kind') or '').strip().lower()
    return k if k in KINDS else ''


def _max_fit(caps_asc, reqs_asc):
    """1D capacity max-matching between sorted-ascending empty-card VRAMs and pending heavy VRAM demands."""
    i = m = 0
    n = len(reqs_asc)
    for c in caps_asc:
        if i < n and reqs_asc[i] <= c + 1e-9:
            m += 1
            i += 1
    return m


def stage_plan(s, t, h, P):
    """Return (transfer_seconds, [(artifact, src_pool|None)]) needed to run `t` on host `h`, or None if impossible/cooling."""
    secs, plan, pool, near = 0.0, [], h.pool, h.pools or (h.pool,)
    drive = pool in DRIVE
    scool = P.get('stage_cool') or {}
    sdet = P.get('stage_det_fail') or {}
    for a in t.artifacts_in:
        info = s.artifacts.get(a)
        if info is None:
            continue                      # Unregistered artifact tags do not block placement
        reps = s.replicas.get(a, frozenset())
        if a.startswith('code:'):
            # Code snapshots are fetched by the agent at launch: charge transfer ETA only, never block or emit stage decisions.
            if not drive and not any(p in reps for p in near):
                secs += info[0] / s.bw.get(f'{P.get("code_src_pool", "pool:hub")}->{pool}', P['bw'])
            continue
        if drive:
            # Colab builds env:<tag> on the VM, packages work:/work-static: from colab_relay_pool, and requires datasets on pool:drive.
            if a.startswith('env:'):
                continue
            if a.startswith(('work:', 'work-static:')):
                relay = P.get('colab_relay_pool') or 'pool:hub'
                if relay in reps:
                    continue
                if (a, relay) in s.staging:
                    plan.append((a, None))
                    continue
                if (a, relay) in scool or (a, relay) in sdet or not reps or not P['allow_stage'] or (len(info) > 3 and not info[3]):
                    return None
                bw = lambda p: s.bw.get(f'{p}->{relay}', P['bw'])
                src = max(sorted(reps), key=bw)
                secs += info[0] / bw(src)
                plan.append((a, src))
                continue
        if any(p in reps for p in near):
            continue
        if drive:
            return None                   # Dataset has no pool:drive replica
        if (a, pool) in s.staging:
            plan.append((a, None))
            continue
        if (a, pool) in scool or (a, pool) in sdet or not reps or not P['allow_stage'] or (len(info) > 3 and not info[3]):
            return None                   # Staging disabled, non-stageable, missing replicas, or transfer cooling down
        bw = lambda p: s.bw.get(f'{p}->{pool}', P['bw'])
        src = max(sorted(reps), key=bw)
        secs += info[0] / bw(src)
        plan.append((a, src))
    return secs, plan


def _stage_block_reason(s, t, h, P):
    """Explain why stage_plan returned None (deterministic failure, cooldown, non-stageable, or no replicas)."""
    pool, near = h.pool, h.pools or (h.pool,)
    drive = pool in DRIVE
    scool = P.get('stage_cool') or {}
    sdet = P.get('stage_det_fail') or {}
    for a in t.artifacts_in:
        info = s.artifacts.get(a)
        if info is None or a.startswith('code:'):
            continue
        reps = s.replicas.get(a, frozenset())
        if drive:
            if a.startswith('env:'):
                continue
            if a.startswith(('work:', 'work-static:')):
                relay = P.get('colab_relay_pool') or 'pool:hub'
                if relay in reps or (a, relay) in s.staging:
                    continue
                if (a, relay) in sdet:
                    ek, err = sdet[(a, relay)]
                    return f'artifact {a} staging to {relay} failed [{ek}]' + (f': {err}' if err else '')
                if (a, relay) in scool:
                    rem, err = scool[(a, relay)]
                    return f'artifact {a} staging to {relay} cooling ({rem}s left' + (f': {err}' if err else '') + ')'
                if not reps:
                    return f'needed artifact {a} has no replica anywhere'
                return f'artifact {a} not on {relay} (stage disabled/not stageable; on {sorted(reps)})'
            if any(p in reps for p in near):
                continue
            return f'needed artifact {a} has no pool:drive replica'
        if any(p in reps for p in near) or (a, pool) in s.staging:
            continue
        if (a, pool) in sdet:
            ek, err = sdet[(a, pool)]
            return f'artifact {a} staging to {pool} failed [{ek}]' + (f': {err}' if err else '')
        if (a, pool) in scool:
            rem, err = scool[(a, pool)]
            return f'artifact {a} staging to {pool} cooling ({rem}s left' + (f': {err}' if err else '') + ')'
        if not reps:
            return f'needed artifact {a} has no replica anywhere'
        return f'artifact {a} not on {pool} (stage disabled/not stageable; on {sorted(reps)})'
    return 'needed artifact has no replica anywhere'


class EvalCtx:
    """Reusable mutable context shared across host/slot filters and scoring for one task evaluation."""
    __slots__ = (
        'pools', 'gpu', 'hv', 'crit', 'fill', 'eval_proven_light', 'lock',
        'burn', 'colab_mult', 'colab_urg', 'a100_gate', 'eligible_hosts', 'has_up_local',
        '_big_card_ready', 'has_empty_small', 'ov_hosts',
        'hname', 'host', 'colab', 'hpack', 'stage_plan', 'cands',
        '_host_score_ready', 'pref', 'htier_over', 'hover_baseline_s', 'base', 'used_cards',
        'occupied', 'h_fmin', 'needed_empty', 'has_unres_empty',
        'sid', 'slot', 'usage',
    )

    def __init__(self):
        self.pools = None
        self.gpu = False
        self.hv = False
        self.crit = False
        self.fill = False
        self.eval_proven_light = False
        self.lock = None
        self.burn = False
        self.colab_mult = 1.0
        self.colab_urg = 0.0
        self.a100_gate = False
        self.eligible_hosts = None
        self.has_up_local = False
        self._big_card_ready = False
        self.has_empty_small = False
        self.ov_hosts = ()
        self.hname = ''
        self.host = None
        self.colab = False
        self.hpack = 0.92
        self.stage_plan = _NOSTAGE
        self.cands = ()
        self._host_score_ready = False
        self.pref = 1.0
        self.htier_over = 3.0
        self.hover_baseline_s = 1800.0
        self.base = None
        self.used_cards = 0
        self.occupied = False
        self.h_fmin = None
        self.needed_empty = frozenset()
        self.has_unres_empty = True
        self.sid = ''
        self.slot = None
        self.usage = None

    def init_task(self, rnd, task, pools, eligible_hosts=None) -> EvalCtx:
        P = rnd.P
        rq = task.req
        gpu = rq.vram > 0 or task.exclusive
        hv = gpu and rnd.heavy(task)
        self.pools = pools
        self.gpu = gpu
        self.hv = hv
        self.crit = hv and rnd.s.desc.get(task.id, 0) >= P['crit_solo']
        self.fill = gpu and not hv and task.kind in FILL_KINDS
        self.eval_proven_light = rnd._eval_proven_light(task) if gpu else False
        self.lock = rnd.group_tier.get(task.fairness_group) if task.fairness_group else None
        self.burn = False
        self.colab_mult = 1.0
        self.colab_urg = 0.0
        self.a100_gate = False
        self.has_up_local = False
        for pp in rnd.provider_plugins:
            pp.init_task(rnd, task, self)
        self.eligible_hosts = eligible_hosts
        self._big_card_ready = False
        self._host_score_ready = False
        return self

    @classmethod
    def for_task(cls, rnd, task, pools, eligible_hosts=None) -> EvalCtx:
        return cls().init_task(rnd, task, pools, eligible_hosts)

    def set_host(self, rnd, hname: str, host) -> None:
        self.hname = hname
        self.host = host
        self.colab = hname in rnd.drive_hosts
        self.hpack = rnd._hpack[hname]
        self.stage_plan = _NOSTAGE
        self.cands = ()
        self._host_score_ready = False

    def set_slot(self, rnd, sid: str) -> None:
        self.sid = sid
        self.slot = rnd.slots[sid]
        self.usage = rnd.su[sid]

    def ensure_big_card(self, rnd, task) -> None:
        if self._big_card_ready:
            return
        self._big_card_ready = True
        P, rq = rnd.P, task.req
        if not (self.gpu and rq.vram <= P['big_card_small_gib'] + 1e-9):
            self.has_empty_small = False
            self.ov_hosts = ()
            return
        hosts = self.eligible_hosts if self.eligible_hosts is not None else rnd.elig_hosts(task, self.pools)
        su, reserved, slots, hu, gslots = rnd.su, rnd.reserved, rnd.slots, rnd.hu, rnd.gpu_slots
        rv, lock = rq.vram + 1e-9, self.lock
        big_gib = P['big_card_gib']
        need = max(1, rq.gpus)
        if need == 1:
            self.has_empty_small = any(
                not su[s0][2] and s0 not in reserved and slots[s0].vram < big_gib
                and rv <= slots[s0].vram + 2e-9 and rnd.slot_usable(slots[s0])
                and (not lock or slots[s0].tier == lock)
                for hn0, h0 in hosts
                if hn0 not in rnd.drive_hosts
                and hu[hn0][0] + rq.cpu <= h0.cpu + 1e-9
                and (h0.ram <= 0 or hu[hn0][1] + rq.ram <= h0.ram + 1e-9)
                and (not task.artifacts_in or stage_plan(rnd.s, task, h0, P) is not None)
                for s0 in gslots.get(hn0, ())
            )
        else:
            self.has_empty_small = any(
                sum(
                    1 for s0 in gslots.get(hn0, ())
                    if not su[s0][2] and s0 not in reserved and slots[s0].vram < big_gib
                    and rv <= slots[s0].vram + 2e-9 and rnd.slot_usable(slots[s0])
                    and (not lock or slots[s0].tier == lock)
                ) >= need
                for hn0, h0 in hosts
                if hn0 not in rnd.drive_hosts
                and hu[hn0][0] + rq.cpu <= h0.cpu + 1e-9
                and (h0.ram <= 0 or hu[hn0][1] + rq.ram <= h0.ram + 1e-9)
                and (not task.artifacts_in or stage_plan(rnd.s, task, h0, P) is not None)
            )
        self.ov_hosts = rnd.oversized_hosts() if not self.has_empty_small else ()

    def ensure_host_score(self, rnd, task) -> None:
        if self._host_score_ready:
            return
        self._host_score_ready = True
        P, hname, h = rnd.P, self.hname, self.host
        pref = 1.0 if (not task.prefer or h.pool in task.prefer) else 1.25
        self.htier_over = rnd._hpar(hname, 'tier_over')
        hm = rnd._hmp.get(hname)
        if hm and 'over_baseline_s' in hm:
            self.hover_baseline_s = float(hm['over_baseline_s'])
        elif hm and 'tier_over' in hm:
            self.hover_baseline_s = float(P['over_baseline_s']) * max(0.0, (float(hm['tier_over']) - 1.0) / 2.0)
        else:
            self.hover_baseline_s = float(P['over_baseline_s'])
        if self.gpu and not self.colab:
            gk = rnd.base_group.get(hname, hname)
            if hname in P['host_baseline']:
                self.base, self.used_cards = P['host_baseline'][hname], rnd.occ[hname]
            else:
                self.base, self.used_cards = P['host_baseline'].get(gk), rnd.gused[gk]
            if hname not in P['prime_hosts']:
                pref *= P['tier_shared']
            self.occupied = rnd.occ[hname] > 0
        else:
            self.base, self.used_cards, self.occupied = None, 0, False
        self.pref = pref
        if self.gpu and not self.colab and self.fill:
            slots, su, reserved = rnd.slots, rnd.su, rnd.reserved
            empty_up = sorted(
                (slots[s0].vram, s0) for s0 in rnd.gpu_slots.get(hname, ())
                if not su[s0][2] and slots[s0].state == 'up' and s0 not in reserved
            )
            h_cnt = rnd.heavy_pending_by_host().get(hname)
            h_fmin = min(h_cnt) if h_cnt else None
            reqs_asc = rnd._heavy_reqs_asc(hname, len(empty_up)) if (h_cnt and empty_up) else []
            if reqs_asc:
                caps_asc = [v0 for v0, _ in empty_up]
                m_all = _max_fit(caps_asc, reqs_asc)
                needed_empty = {
                    s0 for idx, (_, s0) in enumerate(empty_up)
                    if m_all > 0 and _max_fit(caps_asc[:idx] + caps_asc[idx + 1:], reqs_asc) < m_all
                }
                rv = task.req.vram + 1e-9
                has_unres_empty = any(rv <= v0 + 2e-9 and s0 not in needed_empty for v0, s0 in empty_up)
            else:
                needed_empty = frozenset()
                has_unres_empty = (h_fmin is None)
            self.h_fmin = h_fmin
            self.needed_empty = needed_empty
            self.has_unres_empty = has_unres_empty
        else:
            self.h_fmin = None
            self.needed_empty = frozenset()
            self.has_unres_empty = True


class Filter:
    """Hard placement constraint: `check(rnd, task, ctx) -> None (pass) | str (short English reason)`."""
    __slots__ = ('name', 'queueable', '_fn')

    def __init__(self, name: str, fn=None, *, queueable: bool = False):
        self.name = name
        self.queueable = queueable
        self._fn = fn

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        if self._fn is None:
            raise NotImplementedError
        return self._fn(rnd, task, ctx)


# ---------------------------------------------------------------- Host-level filters (static prefix + dynamic)
class HostPausedFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        if ctx.host.paused:
            return 'host paused (PAUSE file / heartbeat stale / low memory or disk / NAS IO stall)'
        return None


class LineExcludeFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        lex = (rnd.P.get('line_exclude_hosts') or {}).get(task.line)
        if lex and ctx.host.name in lex:
            return f'host {ctx.host.name} excluded for line {task.line} by line_gates'
        return None


class TargetHostsFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        if task.hosts is not None and ctx.host.name not in task.hosts:
            return f'host {ctx.host.name} not in target hosts {sorted(task.hosts)}'
        return None


class AllowedPoolsFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        if ctx.pools is not None and ctx.host.pool not in ctx.pools:
            return f'pool {ctx.host.pool} not in allowed {sorted(ctx.pools)}'
        return None


class HostCapsFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        if 'loopback_127_0_0_1' in task.requires_cap and 'wsl_mirrored_loopback' in ctx.host.caps:
            return 'WSL2 mirrored loopback0 RST risk: llm-serve binds 127.0.0.1 (use 127.0.0.2 or $XP_LOCAL_HOST to run on this host)'
        miss = task.requires_cap - ctx.host.caps - _SOFT_CAPS   # Soft caps (colab/a100/colab_auto) allow local placement too
        if miss:
            if 'workdir' in miss:
                return ('does not have your project, because it is a temporary machine, or its agent has not updated itself yet; '
                        'x-sched run --code sends the project with the job')
            if 'keeps_files' in miss:
                return 'its agent is from an older x-sched and could overwrite your files; it updates itself when its array jobs are done'
            if 'drive' in miss and 'no_drive' in ctx.host.caps:
                return f'missing capability {sorted(miss)} (host marked no_drive: Drive/proxy unreachable)'
            return f'missing capability {sorted(miss)}'
        return None


class ColabCapFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        if ctx.host.pool in DRIVE and COLAB_CAP not in task.requires_cap:
            return 'Colab only accepts jobs declaring requires_cap=colab'
        return None


class ArtifactStageFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        if not task.artifacts_in:
            ctx.stage_plan = _NOSTAGE
            return None
        sp = stage_plan(rnd.s, task, ctx.host, rnd.P)
        if sp is None:
            return _stage_block_reason(rnd.s, task, ctx.host, rnd.P)
        ctx.stage_plan = sp
        return None


class HostCpuRamFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        h, hc, rq = ctx.host, rnd.hu[ctx.hname], task.req
        if hc[0] + rq.cpu > h.cpu + 1e-9 or (h.ram > 0 and hc[1] + rq.ram > h.ram + 1e-9):
            return f'host cpu {hc[0]:.0f}+{rq.cpu:.0f} > {h.cpu:.0f} or ram full'
        return None


class CpuGpuReserveFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        if ctx.gpu:
            return None
        hname, rq = ctx.hname, task.req
        if rnd.hcpu.get(hname, 0) + rq.cpu > rnd.cpu_lim[hname] + 1e-9:
            return (f'CPU jobs using {rnd.hcpu.get(hname, 0):.0f}/{rnd.cpu_lim[hname]:.0f} cores '
                    f'(cap {rnd.P.get("cpu_only_max_frac", 0.90):.0%}, {rnd.P["gpu_cpu_reserve"]:.0f} cores reserved per active GPU)')
        if rnd.ram_lim[hname] > 0 and rnd.hram.get(hname, 0) + rq.ram > rnd.ram_lim[hname] + 1e-9:
            return (f'CPU jobs using {rnd.hram.get(hname, 0):.0f}/{rnd.ram_lim[hname]:.0f} GiB RAM '
                    f'({rnd.P["gpu_ram_reserve"]:.0f} GiB reserved per online GPU)')
        return None


class ColabTaskGuardFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        if ctx.colab:
            why = rnd.colab_block(task)
            if why:
                return why
        return None


class CandidateSlotsFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        cands = rnd.candidates(task, ctx.hname)
        if not cands:
            return 'no GPU slot' if ctx.gpu else 'no CPU slot'
        ctx.cands = cands
        return None


CORE_STATIC_HOST_FILTERS: tuple[Filter, ...] = (
    HostPausedFilter('host_paused'),
    LineExcludeFilter('line_exclude_hosts'),
    TargetHostsFilter('target_hosts'),
    AllowedPoolsFilter('allowed_pools'),
    HostCapsFilter('host_caps'),
)

CORE_DYNAMIC_HOST_FILTERS: tuple[Filter, ...] = (
    ArtifactStageFilter('artifact_stage'),
    HostCpuRamFilter('host_cpu_ram'),
    CpuGpuReserveFilter('cpu_gpu_reserve'),
    CandidateSlotsFilter('has_candidate_slots'),
)


# ---------------------------------------------------------------- Slot-level filters
class SlotReservedFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        owner = rnd.reserved.get(ctx.sid)
        if owner is not None:
            return f'reserved for {owner}'
        return None


class SlotOnlineFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        st = ctx.slot.state
        if st not in ('up', 'booting', 'acquirable'):
            return f'state {st}'
        return None


class ResumableOnlyFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        if ctx.slot.resumable_only and not task.resumable:
            return 'resumable jobs only'
        return None


class TierLockFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        if ctx.lock and ctx.slot.tier != ctx.lock:
            return f'fairness_group {task.fairness_group} locked to tier {ctx.lock} (slot is {ctx.slot.tier})'
        return None


class ColabA100GateFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        if ctx.colab and ctx.a100_gate and ctx.slot.tier == 'a100' and ctx.slot.state != 'up':
            return 'Colab A100 boot held (job/queued VRAM below A100 threshold)'
        return None


def _policy_vram(rnd, sl):
    profile = rnd._hmp.get(sl.host)
    if not profile or sl.index is None:
        return sl.vram
    return min(sl.vram, profile.get('gpu_cap_gib', sl.vram), profile.get('card_caps', {}).get(sl.index, sl.vram))


class SlotCardVramFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        rq, sl = task.req, ctx.slot
        limit = _policy_vram(rnd, sl)
        if rq.vram > limit + 1e-9:
            return f'card limit {limit:.1f} GiB < request {rq.vram:.1f} GiB'
        if rq.sm > 1.0 + 1e-9:
            return f'requested SM {rq.sm:.2f} > 1.00'
        return None


class SlotCapacityFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        u = ctx.usage
        if u[2] == 0:
            return None
        rq, sl, hpack, pack_sm = task.req, ctx.slot, ctx.hpack, rnd.P['pack_sm']
        limit = _policy_vram(rnd, sl)
        if u[3] or task.exclusive or u[0] + rq.vram > hpack * limit + 1e-9 or u[1] + rq.sm > pack_sm + 1e-9:
            busy = u[1] + rq.sm > pack_sm + 1e-9 and u[0] + rq.vram <= hpack * limit + 1e-9
            return (f'in use {u[0]:.1f} GiB/{u[2]} jobs' + (' exclusive' if u[3] or task.exclusive else '') +
                    (f'; GPU busy {u[1]:.2f}+{rq.sm:.2f} > {pack_sm}' if busy else
                     f'; need {rq.vram:.1f} GiB within {hpack}x{limit:.1f}'))
        return None


class CardCpuCapFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        if not rnd.card_cpu_lim or not ctx.gpu or ctx.usage[2] == 0:
            return None
        per_card_cpu = task.req.cpu / max(1, task.req.gpus)
        if not rnd.card_cpu_fits(ctx.sid, ctx.hname, per_card_cpu):
            lim = rnd.card_cpu_lim[ctx.hname]
            return f'co-located CPU booking {rnd.su_cpu[ctx.sid]:.1f}+{per_card_cpu:.1f} > per-card cap {lim:.0f} cores'
        return None


class SlotSmBlockFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        if not ctx.gpu or ctx.usage[2] == 0 or ctx.colab or ctx.eval_proven_light or (ctx.hv and rnd.hk[ctx.sid]):
            return None
        why = rnd.slot_sm_block(task, ctx.slot, ctx.sid, ctx.hname, False, ctx.hv, False)
        if why:
            return why
        return None


class StackGateFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        if ctx.hv and not ctx.colab and rnd.hk[ctx.sid]:
            why = rnd.stack_gate(task, ctx.slot, ctx.sid, ctx.crit)
            if why:
                return why
        return None


class SlotAcquireQuotaFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        sl = ctx.slot
        if sl.state == 'acquirable' and not rnd.slot_usable(sl):
            if sl.quota_group:
                rnd._task_quota_wait.add(sl.quota_group)
            return f'state {sl.state} (quota full)'
        return None


class ColabBootLimitFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        if ctx.colab and ctx.slot.state == 'acquirable' and rnd.colab_booting:
            return 'another Colab VM is already booting'
        return None


class ColabGainFilter(Filter):
    __slots__ = ()

    def check(self, rnd, task, ctx: EvalCtx) -> str | None:
        if ctx.colab and not ctx.burn and ctx.colab_urg < 0.35:
            why = rnd.colab_gain(task, ctx.pools, ctx.slot)
            if why:
                rnd.gain_blocked = True
                return why
        return None


CORE_PRE_SLOT_FILTERS: tuple[Filter, ...] = (
    SlotReservedFilter('slot_reserved'),
    SlotOnlineFilter('slot_online'),
    ResumableOnlyFilter('resumable_only'),
    TierLockFilter('tier_lock'),
)

CORE_POST_SLOT_FILTERS: tuple[Filter, ...] = (
    SlotCardVramFilter('slot_card_vram'),
    SlotCapacityFilter('slot_capacity', queueable=True),
    CardCpuCapFilter('card_cpu_cap', queueable=True),
    SlotSmBlockFilter('slot_sm_block', queueable=True),
    StackGateFilter('stack_gate', queueable=True),
    SlotAcquireQuotaFilter('slot_acquire_quota'),
)


# ---------------------------------------------------------------- Provider plugins (host/slot gates & score hooks)
class SolverProviderPlugin:
    """Pluggable provider gate and scoring extension for the solver pipeline."""

    name: str = ''
    pools: frozenset[str] = frozenset()
    static_host_filters: tuple[Filter, ...] = ()
    dynamic_host_filters: tuple[Filter, ...] = ()
    pre_slot_filters: tuple[Filter, ...] = ()
    slot_filters: tuple[Filter, ...] = ()

    def init_round(self, rnd) -> None:
        pass

    def init_task(self, rnd, task, ctx: EvalCtx) -> None:
        pass

    def on_commit(self, rnd, task, sids: tuple[str, ...]) -> None:
        pass

    def score_adjust(self, rnd, task, ctx: EvalCtx, score: float) -> float:
        return score

    def dominance_key(self, rnd, task) -> tuple:
        return ()

    def stage_dst_pool(self, rnd, host_pool: str) -> str:
        return host_pool


class ColabProviderPlugin(SolverProviderPlugin):
    """Colab-specific host/slot gates, overflow ETA gain, boot guard, and expiry scoring."""

    name: str = 'colab'
    pools: frozenset[str] = DRIVE
    static_host_filters: tuple[Filter, ...] = (
        ColabCapFilter('colab_cap'),
    )
    dynamic_host_filters: tuple[Filter, ...] = (
        ColabTaskGuardFilter('colab_task_guard'),
    )
    pre_slot_filters: tuple[Filter, ...] = (
        ColabA100GateFilter('colab_a100_gate'),
    )
    slot_filters: tuple[Filter, ...] = (
        ColabBootLimitFilter('colab_boot_limit'),
        ColabGainFilter('colab_gain'),
    )

    def init_round(self, rnd) -> None:
        s, now = rnd.s, rnd.now
        rnd.drive_hosts = {n for n, h in s.hosts.items() if h.pool in self.pools}
        rnd.colab_small_gib = sum(
            t.req.vram for t in s.tasks
            if COLAB_CAP in t.requires_cap and 0 < t.req.vram <= rnd.P['colab_a100_min_gib']
        )
        rnd.colab_fam = {
            (r.family or r.task) for r in s.running
            if r.host in rnd.drive_hosts and now - (r.started_ts or now) < COLAB_STABLE_S
        }
        rnd.colab_booting = any(x.state == 'booting' for x in s.slots if x.host in rnd.drive_hosts)

    def init_task(self, rnd, task, ctx: EvalCtx) -> None:
        P, rq = rnd.P, task.req
        ctx.burn = bool(P.get('colab_burn'))
        ctx.colab_mult = float(P.get('colab_score_mult', 1.0))
        ctx.colab_urg = float(P.get('colab_urgency', 0.0))
        ctx.a100_gate = (
            not P.get('colab_open_a100')
            and ctx.colab_urg < 0.5
            and rq.vram <= P['colab_a100_min_gib']
            and 'a100' not in task.requires_cap
            and rnd.colab_small_gib < P['colab_a100_open_gib']
        )

    def task_block(self, rnd, task) -> str:
        """Return a block reason if `task` cannot run on Colab, else ''."""
        if not (task.req.vram > 0 or task.exclusive):
            return 'Colab only accepts GPU jobs'
        if task.req.gpus > 1:
            return 'Colab only supports single-GPU jobs'
        if task.array:
            return 'Colab does not support TaskArray jobs'
        if task.est_s > COLAB_MAX_EST_S and not task.resumable:
            return f'estimated {task.est_s / 3600:.1f} h > 6 h and non-resumable; blocked from Colab'
        if (task.family or task.id) in rnd.colab_fam:
            return f'family {task.family or task.id} has not run stably on Colab for {COLAB_STABLE_S:.0f}s yet; fan-out held'
        return ''

    def slot_gain(self, rnd, task, pools, sl) -> str:
        """Return '' if this Colab slot meets the ETA gain threshold, otherwise an explanation."""
        P = rnd.P
        sp = max(1e-3, float((P.get('colab_speed') or {}).get(sl.tier, 1.0)))
        ceta = (0.0 if sl.state == 'up' else sl.boot_s) + P['colab_upload_s'] + task.est_s / sp
        leta = rnd.local_eta(task, pools)
        urg = float(P.get('colab_urgency', 0.0))
        min_gain = float(P['colab_min_gain_s']) * max(0.0, 1.0 - urg / 0.35) if urg > 0.0 else float(P['colab_min_gain_s'])
        if leta is None or leta - ceta >= min_gain:
            return ''
        return (f'Colab ({sl.tier}) ETA {ceta / 60:.0f}m vs local ETA {leta / 60:.0f}m; '
                f'below {min_gain / 60:.0f}m min gain')

    def on_commit(self, rnd, task, sids: tuple[str, ...]) -> None:
        if not sids:
            return
        h = rnd.slots[sids[0]].host
        if h in rnd.drive_hosts:
            rnd.colab_fam.add(task.family or task.id)
            if any(rnd.slots[s_id].state == 'acquirable' for s_id in sids):
                rnd.colab_booting = True

    def score_adjust(self, rnd, task, ctx: EvalCtx, score: float) -> float:
        if not ctx.colab:
            return score
        if ctx.burn and not task.filler:
            if ctx.slot.state == 'up' or not ctx.has_up_local:
                return score * min(ctx.colab_mult, 0.01)
            return score
        if ctx.colab_mult < 1.0 and (ctx.slot.state == 'up' or not ctx.has_up_local):
            return score * ctx.colab_mult
        return score

    def dominance_key(self, rnd, task) -> tuple:
        if not (rnd.drive_hosts and COLAB_CAP in task.requires_cap):
            return ()
        return (
            task.array,
            task.est_s > COLAB_MAX_EST_S and not task.resumable,
            (task.family or task.id) in rnd.colab_fam,
            task.req.vram <= rnd.P['colab_a100_min_gib'],
        )

    def stage_dst_pool(self, rnd, host_pool: str) -> str:
        if host_pool in self.pools:
            return rnd.P.get('colab_relay_pool') or 'pool:hub'
        return host_pool


DEFAULT_PROVIDER_PLUGINS: tuple[SolverProviderPlugin, ...] = (ColabProviderPlugin(),)


def build_filter_pipeline(
    provider_plugins: tuple[SolverProviderPlugin, ...] | list[SolverProviderPlugin] = DEFAULT_PROVIDER_PLUGINS,
) -> tuple[tuple[Filter, ...], tuple[Filter, ...], tuple[Filter, ...]]:
    """Assemble (static_host_filters, dynamic_host_filters, slot_filters) from core filters + provider plugins."""
    plugins = tuple(provider_plugins or ())
    static_hf = CORE_STATIC_HOST_FILTERS + tuple(f for p in plugins for f in p.static_host_filters)
    dynamic_hf = (
        CORE_DYNAMIC_HOST_FILTERS[:-1]
        + tuple(f for p in plugins for f in p.dynamic_host_filters)
        + (CORE_DYNAMIC_HOST_FILTERS[-1],)
    )
    slot_f = (
        CORE_PRE_SLOT_FILTERS
        + tuple(f for p in plugins for f in p.pre_slot_filters)
        + CORE_POST_SLOT_FILTERS
        + tuple(f for p in plugins for f in p.slot_filters)
    )
    return static_hf, dynamic_hf, slot_f


STATIC_HOST_FILTERS, DYNAMIC_HOST_FILTERS, SLOT_FILTERS = build_filter_pipeline(DEFAULT_PROVIDER_PLUGINS)
HOST_FILTERS: tuple[Filter, ...] = STATIC_HOST_FILTERS + DYNAMIC_HOST_FILTERS


# ---------------------------------------------------------------- Soft scoring (swappable via `scoring` param)
def legacy_score(rnd, task, ctx: EvalCtx) -> tuple[float, tuple]:
    """Default soft score (lower is better) and deterministic tie-breaker for a slot that passed all filters."""
    ctx.ensure_host_score(rnd, task)
    P, sl, u, sid, hname = rnd.P, ctx.slot, ctx.usage, ctx.sid, ctx.hname
    rq, gpu, colab, hv, fill = task.req, ctx.gpu, ctx.colab, ctx.hv, ctx.fill
    sp = ctx.stage_plan
    boot = sl.boot_s if sl.state != 'up' else 0.0
    est1 = task.est_s or 3600.0
    pref = ctx.pref
    # Co-located jobs share GPU compute; scale ETA by card load so idle cards are preferred first.
    if gpu:
        load = max(u[1], rnd.su_eff_sm.get(sid, 0.0), P['sm_unknown'] * u[2]) if u[2] else 0.0
        ut = rnd.s.slot_util.get(sid)                 # With no pool jobs on this card, util reflects external load
        if ut is not None and not u[2] and ut > 0.0:
            load += ut * P['foreign_util_penalty']
        elif ut is not None and u[2] and ut >= P['stack_util_max']:
            load = max(load, ut)
        if not colab and not u[2]:
            ht_max = rnd.host_tier_max_vram.get((hname, sl.tier), sl.vram)
            ext_vram = ht_max - sl.vram
            if ext_vram >= P['foreign_vram_gib']:
                load += min(0.65, 0.25 + 0.40 * (ext_vram / max(ht_max, 1.0)))
        score = (sp[0] + boot + est1 * rnd.s.tier_speed.get(sl.tier, 1.0) * rnd._sharing_factor(task, sl, load)) * (1 + sl.acquire_cost) * pref
    else:
        load = 0.0
        # Score CPU-only tasks by host headroom, load, and control/low-RAM host protection.
        score = (sp[0] + boot + est1 * rnd.cpu_host_cost(hname)) * (1 + sl.acquire_cost) * pref
    h_fmin = ctx.h_fmin
    card_needed = (
        (sid in ctx.needed_empty)
        if sl.state == 'up'
        else (h_fmin is not None and sl.vram + 1e-9 >= h_fmin)
    )
    if fill and h_fmin is not None and not colab and (
        (not u[2] and card_needed)
        or (u[2] and (rnd.s.slot_util.get(sid) or 0.0) >= P['stack_util_max'])
    ):
        score *= P['fill_empty']              # Protect empty cards needed by pending heavy jobs; avoid util-saturated cards
    if gpu and not colab:
        over = ctx.base is not None and ctx.used_cards >= ctx.base and hname not in P['prime_hosts']
        if not u[2]:
            # Heavy jobs spread one-per-empty-card (no open_card penalty); light jobs prefer occupied cards
            # without compounding open_card and tier_over multipliers.
            mult = 1.0
            if not hv and ctx.occupied and not (fill and not card_needed):
                mult = max(mult, P['open_card'])
            if over:
                mult = max(mult, ctx.htier_over)
            score *= mult
        elif over and (
            (hv and (rnd.hk[sid] or rnd.su_eff_sm.get(sid, 0.0) >= P['heavy_sm'] or u[1] >= P['heavy_sm']))
            or (task.kind in FILL_KINDS and ctx.has_unres_empty and (not ctx.eval_proven_light or rq.vram >= P['eval_spread_gib'] or u[2] >= 2))
            or ((rnd.s.slot_util.get(sid) or 0.0) >= P['stack_util_max'])
        ):
            score *= ctx.htier_over
    if gpu and not colab and sl.vram >= P['big_card_gib'] and rq.vram <= P['big_card_small_gib'] + 1e-9:
        ctx.ensure_big_card(rnd, task)
        if ctx.has_empty_small or hname in ctx.ov_hosts:
            score *= P['big_card_penalty']    # Best-fit protection for large cards when smaller cards fit or oversized jobs wait
    if rnd._score_plugins and (ctx.host.pool in rnd._plugin_pools or rnd._has_global_score_plugin):
        for pp in rnd._score_plugins:
            if not pp.pools or ctx.host.pool in pp.pools:
                score = pp.score_adjust(rnd, task, ctx, score)
    if task.avoid_slots and sid in task.avoid_slots:
        score *= 100.0
    tie = (u[2], round(load, 4) if gpu else 0.0, u[0] - sl.vram, sid)
    return score, tie


def cost_score(rnd, task, ctx: EvalCtx) -> tuple[float, tuple]:
    """Unified seconds-based soft score (lower is better): total_s = finish_time_s + opportunity_cost_s + policy_cost_s."""
    ctx.ensure_host_score(rnd, task)
    P, sl, u, sid, hname = rnd.P, ctx.slot, ctx.usage, ctx.sid, ctx.hname
    rq, gpu, colab, hv, fill = task.req, ctx.gpu, ctx.colab, ctx.hv, ctx.fill
    sp = ctx.stage_plan
    boot = sl.boot_s if sl.state != 'up' else 0.0
    est1 = task.est_s or 3600.0
    ut = rnd.s.slot_util.get(sid)

    # 1. Expected finish time (seconds): data staging + boot + hardware speed, external load, co-location slowdown, and acquire cost.
    if gpu:
        if u[2]:
            base_load = max(u[1], rnd.su_eff_sm.get(sid, 0.0), P['sm_unknown'] * u[2])
            if ut is not None and ut >= P['stack_util_max']:
                load = max(base_load, ut)
            elif not hv and ctx.eval_proven_light:
                # Proven-light jobs experience contention only when summed SM exceeds 1.0, plus small co-location overhead.
                cur_sm = ut if ut is not None else base_load
                job_sm = rnd._job_eff_sm(task.kind, rq.sm, task.family or task.id)
                load = max(0.0, cur_sm + job_sm - 1.0) + 0.10 * job_sm * max(cur_sm, 0.1)
            else:
                load = base_load
        else:
            load = 0.0
            if ut is not None and ut > 0.0:
                load += ut * P['foreign_util_penalty']
            if not colab:
                ht_max = rnd.host_tier_max_vram.get((hname, sl.tier), sl.vram)
                ext_vram = ht_max - sl.vram
                if ext_vram >= P['foreign_vram_gib']:
                    load += min(0.65, 0.25 + 0.40 * (ext_vram / max(ht_max, 1.0)))
        finish_time_s = (
            sp[0]
            + boot
            + est1 * rnd.s.tier_speed.get(sl.tier, 1.0) * rnd._sharing_factor(task, sl, load) * (1.0 + sl.acquire_cost)
        )
    else:
        load = 0.0
        finish_time_s = sp[0] + boot + est1 * rnd.cpu_host_cost(hname) * (1.0 + sl.acquire_cost)

    # 2. Opportunity cost (seconds): extra wait imposed on pending heavy or oversized jobs.
    opportunity_cost_s = 0.0
    h_fmin = ctx.h_fmin
    card_needed = (
        (sid in ctx.needed_empty)
        if sl.state == 'up'
        else (h_fmin is not None and sl.vram + 1e-9 >= h_fmin)
    )
    if fill and h_fmin is not None and not colab:
        opp_w = P['empty_opp_weight']
        if not u[2] and card_needed:
            opportunity_cost_s += opp_w * est1 * 2.0
        elif u[2] and (ut or 0.0) >= P['stack_util_max']:
            opportunity_cost_s += opp_w * est1
    if gpu and not colab and sl.vram >= P['big_card_gib'] and rq.vram <= P['big_card_small_gib'] + 1e-9:
        ctx.ensure_big_card(rnd, task)
        if ctx.has_empty_small:
            opportunity_cost_s += P['big_card_opp_s']
        elif hname in ctx.ov_hosts:
            opportunity_cost_s += P['big_card_opp_s'] + est1

    # 3. Policy cost (seconds): pool/host preferences, shared-host baseline symmetry, light packing, Colab urgency, avoid_slots.
    policy_cost_s = 0.0
    if task.prefer and ctx.host.pool not in task.prefer:
        policy_cost_s += P['prefer_mismatch_frac'] * est1
    if gpu and not colab:
        if hname not in P['prime_hosts']:
            policy_cost_s += P['shared_host_frac'] * est1
        over = ctx.base is not None and ctx.used_cards >= ctx.base and hname not in P['prime_hosts']
        if not u[2]:
            if over:
                policy_cost_s += ctx.hover_baseline_s
            if not hv and ctx.occupied and not (fill and not card_needed):
                policy_cost_s += P['open_card_s']
        elif over and (
            (hv and (rnd.hk[sid] or rnd.su_eff_sm.get(sid, 0.0) >= P['heavy_sm'] or u[1] >= P['heavy_sm']))
            or (task.kind in FILL_KINDS and ctx.has_unres_empty and (not ctx.eval_proven_light or rq.vram >= P['eval_spread_gib'] or u[2] >= 2))
            or ((ut or 0.0) >= P['stack_util_max'])
        ):
            policy_cost_s += ctx.hover_baseline_s

    total_s = finish_time_s + opportunity_cost_s + policy_cost_s
    if rnd._score_plugins and (ctx.host.pool in rnd._plugin_pools or rnd._has_global_score_plugin):
        for pp in rnd._score_plugins:
            if not pp.pools or ctx.host.pool in pp.pools:
                total_s = pp.score_adjust(rnd, task, ctx, total_s)
    if task.avoid_slots and sid in task.avoid_slots:
        total_s += P['avoid_slot_s']
    tie = (u[2], round(load, 4) if gpu else 0.0, u[0] - sl.vram, sid)
    return total_s, tie


SCORERS = {
    'legacy': legacy_score,
    'cost': cost_score,
}


def resolve_scoring(scoring):
    """Resolve a scoring mode name ('legacy' | 'cost') or callable to a scoring function."""
    if scoring is None:
        return legacy_score
    if callable(scoring):
        return scoring
    if isinstance(scoring, str) and scoring in SCORERS:
        return SCORERS[scoring]
    raise ValueError(f'unknown scoring mode: {scoring!r} (expected one of {sorted(SCORERS)} or callable)')
