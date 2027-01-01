"""The snapshot for the solver: nodes, GPUs, waiting jobs and running attempts at one moment."""
from __future__ import annotations

import collections
import re

from ..providers.colab import COLAB_AUTO, COLAB_POOL, COLAB_RELAY_POOL
from . import machine_policy, solver, workdir
from .hub_policy import POLICY_HOST
from .schema import ALIVE, calib_key, fam_key, HostV, Req, RunV, SlotV, Snapshot, TaskV, TERMINAL
from .solver_plugins import task_kind

RAM_OVER_X = 1.5          # Flag ram_over when running attempt P95 host RAM exceeds 1.5x declared RAM

# Detect scripts directly invoking rclone / Google Drive remotes or configs
_DRIVE_SCRIPT_RE = re.compile(r'\brclone\b|gdrive[-_a-z0-9]*:|--rclone[-_]conf|rclone[^/\s]*\.conf|googleapis\.com/drive', re.I)


def script_needs_drive(script):
    """Return True if executable script lines invoke rclone or Google Drive remotes/configs."""
    body = '\n'.join(x for x in (script or '').splitlines() if not x.lstrip().startswith('#'))
    return bool(_DRIVE_SCRIPT_RE.search(body))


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


class HubSnapshotMixin:
    def build_snapshot(self, now):
        """What the solver decides on: everything as it is at this moment."""
        self.policy_refresh()
        self.machines_refresh()
        self.breaker.prune_stale_holds(self.tasks, self.attempts, now)
        active_policy = self.effective_policy(now)
        stats = self._runstats(now)
        hosts = self._snapshot_hosts(now)
        running = [a for a in self.attempts.values() if a.state in ALIVE]
        # Self-heal non-array tasks that have a live worker attempt so solver never double-dispatches
        live_single_tasks = {a.task for a in running if not a.array}
        for _tid in live_single_tasks:
            _tk = self.tasks.get(_tid)
            if _tk is not None and _tk.state == 'pending':
                _tk.state = 'running'
                self.db.put_task(_tk)
                self.log('TASK_STATE_HEALED_RUNNING', task=_tid)
        slots = self._snapshot_slots(hosts, running, active_policy, now)
        measured = self.family_vram(running, now), self.family_ram(running, now), self.family_cpu(running, now)
        runs = self._snapshot_runs(running, measured, stats, now)
        self.auto_unpin(now)
        ready = self._snapshot_tasks(hosts, running, measured, stats, now)
        arts, reps = self._snapshot_artifacts(ready)
        return Snapshot(tuple(slots), hosts, tuple(ready), tuple(runs), self._quotas(),
                        dict(self.policy.get('line_weights', {})), arts, reps,
                        frozenset(self.staging), self._bandwidths(), dict(self.cfg.get('tier_speed', {})),
                        self.solver_params(now, active_policy), self.thru_stats(now),
                        fam_sm=self.family_sm(running), slot_util=self.slot_util(now), desc=self.descendants(),
                        paired_slowdown=self._paired_slowdown(stats))

    def _snapshot_hosts(self, now):
        """The nodes. A node is paused when it is silent, low on memory, or shares storage with one that reports it as slow."""
        stale = self.cfg.get('stale_s', 60)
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
        return hosts

    def _snapshot_slots(self, hosts, running, active_policy, now):
        """The GPUs, and one slot for each node without one. The state is what the policy makes of it."""
        self.eff_state, self.switched_off = {}, {}         # Effective slot state seen by solver (reflects policy gpu_access); exported in publish()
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
        access = self.policy.get('gpu_access', {})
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
            if (access_state := machine_policy.gpu_state(setting)) != 'use':
                self.switched_off[s.id] = dict(access=access_state, note=str(setting.get('note') or ''))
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
        return slots

    def _snapshot_runs(self, running, measured, stats, now):
        """The running attempts, with what they really use as far as it is known."""
        fam_vram, fam_ram, fam_cpu = measured
        runs = []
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
        return runs

    def _snapshot_tasks(self, hosts, running, measured, stats, now):
        """The jobs that could start now, with what they need and the pools that they may run in."""
        fam_vram, fam_ram, fam_cpu = measured
        workers = collections.Counter(a.task for a in running if not (a.draining or a.stopping))
        ready = []
        cp = self.policy.get('colab') or {}
        cmax = max((s.vram for s in self.slots.values() if s.pool == COLAB_POOL and s.index is not None), default=0.0)
        any_drive_probed = any(('drive' in h.caps or 'no_drive' in h.caps) for h in hosts.values() if not h.paused and h.pool != COLAB_POOL)
        c_auto, c_why = set(), {}
        for t in self.tasks.values():
            parents = self._parents_done(t, now)
            if parents is None:
                continue
            found = self._pools_for(t, parents, now)
            if found is None:
                continue
            pools, prefer, extra_in = found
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
            c_why[t.id] = why_c = self.colab.auto_check(t, pools, rq, cp, cmax, extra_in, now)     # Precompute auto-Colab eligibility outside solver loop
            if not why_c:
                c_auto.add(t.id)
                caps = caps | {'colab', COLAB_AUTO}
            elif 'colab' in caps:
                hb = self.colab.hard_block(t, cp, now)     # Enforce hard Colab checks for explicit colab tasks too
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
        self.colab.auto, self.colab.why = frozenset(c_auto), c_why
        self.colab._static = {k: v for k, v in self.colab._static.items() if k in c_why}
        return ready

    def _parents_done(self, t, now):
        """The jobs that a job waits for (`--after`), when all of them are done. None while it has to wait, or when it can never start."""
        # Only pending tasks (or running TaskArrays) enter the solver; post-run states like verifying_outputs are never re-dispatched
        if t.state != 'pending' and not (t.state == 'running' and t.items):
            self.port_wait.pop(t.id, None)
            return None
        if t.family in self.breaker.fam_hold:
            return None                              # Family held by circuit breaker; wait for xctl family resume
        parents = [self.tasks.get(p) for p in t.after]
        if any(p is not None and p.hdr.get('halving_elim') for p in parents):     # Parent eliminated by successive halving
            cut, parents = self.hv.parent_gate(t, parents, self.tasks)
            if cut:
                self.hv_cancel(t, cut, now)
                self.log('HALVING_ELIM', task=t.id, group=t.hdr['halving_elim'].get('group'),
                         cascade_of=t.hdr['halving_elim'].get('cascade_of'), reason=cut)
                return None
        if lost := [p.id for p in parents if p is not None and p.state in ('failed', 'cancelled')]:
            t.tries = t.max_retries + 1
            self.finish_task(t, 'failed', now, reason=f'after:{lost[0]}')
            return None
        if t.state == 'pending' and t.status.excluded and not self.node_left(t):
            self.finish_task(t, 'failed', now, reason='no_viable_pool')
            return None
        output_wait = [p.id for p in parents if p is not None and p.state in ('verifying_outputs', 'outputs_missing')]
        if output_wait and t.hdr.get('sync_wait') != output_wait[:5]:
            t.hdr['sync_wait'] = output_wait[:5]
            self.log('SYNC_GATE_WAIT', task=t.id, parents=output_wait[:5])
        if not all(p is None or p.state == 'done' for p in parents):
            return None
        pend = sync_gate(parents, now)            # Wait while upstream outputs are still being measured/registered
        if pend:
            if t.hdr.get('sync_wait') != pend[:5]:
                t.hdr['sync_wait'] = pend[:5]
                self.log('SYNC_GATE_WAIT', task=t.id, parents=pend[:5])
            return None
        if t.hdr.pop('sync_wait', None) is not None:
            self.log('SYNC_GATE_PASS', task=t.id)
        return parents

    def _pools_for(self, t, parents, now):
        """(pools, preferred pools, inputs besides `# needs=`) of a job, or None while an input is missing. Pools None means all of them."""
        pools = frozenset(t.pools) if t.pools is not None else None
        files = workdir.placed(t.hdr, t.hdr.get('needs_files') or [])
        if files and self.host_missing_files:
            files = [f for f in files if not (self.relay.enabled and self.replicas.get(f'work-static:{t.line}:{f}'))]      # the relay brings these
            lack = {self.pool_of.get(h, 'pool:' + h) for (h, f), exp in list(self.host_missing_files.items()) if exp > now and f in files}
            if lack:
                pools = (pools if pools is not None else frozenset(self.pool_of.values())) - lack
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
                return None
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
                return None
            self.nf_gate_clear(t)
            self.port_wait.pop(t.id, None)
            extra_in = tuple(x for x in ids if x not in t.artifacts_in)
            if extra_in:
                pools = self._with_inputs(extra_in, pools)
            if restrict is not None:
                pools = (pools if pools is not None else frozenset(self.pool_of.values())) & frozenset(restrict)
        elif self.relay.enabled:
            nf_ids, _, nf_block = self.resolve_needs_files(t, now)
            if nf_block and not self.nf_gate_expired(t, now, nf_block):
                self.port_wait[t.id] = nf_block
                return None
            if nf_block:
                nf_ids = ()
            else:
                self.nf_gate_clear(t)
            self.port_wait.pop(t.id, None)
            if nf_ids:
                extra_in = tuple(x for x in nf_ids if x not in t.artifacts_in)
                if extra_in:
                    pools = self._with_inputs(extra_in, pools)
        if not port and t.after:                      # Inherit parent declared # outputs= for artifact locality
            inh_ids, inh_pools, inh_pref = self.inherit_after_outputs(t, parents, now)
            if inh_pref:
                prefer = prefer | inh_pref
            if inh_ids:
                merged_extra = tuple(x for x in list(extra_in) + list(inh_ids) if x not in t.artifacts_in)
                extra_in = tuple(dict.fromkeys(merged_extra))
                if extra_in and self.relay.enabled:
                    pools = self._with_inputs(extra_in, pools)
            if inh_pools:
                if pools is None:
                    pools = inh_pools
                elif pools & inh_pools:
                    pools = frozenset(pools & inh_pools)
        return pools, prefer, extra_in

    def _with_inputs(self, inputs, pools):
        """Of `pools`, those that have all inputs, and those that the relay can copy them to."""
        allp = frozenset(self.pool_of.values())
        have = frozenset.intersection(*[frozenset(self.replicas.get(x) or {}) for x in inputs])
        reach = frozenset(p for p in allp if self.relay.reachable(p)) | have
        # Colab gets its inputs from the machine of the Hub, and builds environments itself. ColabProvider has the last word.
        if COLAB_POOL in allp:
            reach = reach | {COLAB_POOL}
        return (pools if pools is not None else allp) & reach

    def _snapshot_artifacts(self, ready):
        """Size and privacy of all artifacts, and the pools that have them, including the code of the jobs that could start."""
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
        return arts, reps

    def _bandwidths(self):
        # Prefer measured relay bandwidth (and direct/shared bypasses); fall back to static hub.json['bw']
        bw = self.relay.bw_table() if self.relay.enabled else {}
        for k, v in (self.cfg.get('bw') or {}).items():
            if not self.relay.enabled or (k not in self.relay.bw and f'{k}@direct' not in bw and f'{k}@shared' not in bw):
                bw[k] = v
        return bw

    def _quotas(self):
        """How many GPUs each `quota_group` may have at the same time. The policy goes before hub.json."""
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
        return quotas

    @staticmethod
    def _paired_slowdown(stats):
        """How much jobs slow each other down on one GPU: for two families, or else for their kinds."""
        ps_merged = {tier: dict(fmap) for tier, fmap in (stats.get('paired_slowdown') or {}).items()}
        for tier, fbmap in (stats.get('paired_slowdown_fallback') or {}).items():
            dst = ps_merged.setdefault(tier, {})
            for k, v in (fbmap or {}).items():
                dst.setdefault(k, v)
        return ps_merged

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
