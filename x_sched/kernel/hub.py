#!/usr/bin/env python3
"""The Hub: one process that decides which job runs where.

It keeps jobs, attempts, GPUs and artifacts in memory and in SQLite. In every round it takes a snapshot, lets the solver decide, and sends
the agents their commands. Only its main thread changes the state: HTTP requests that change something wait for it (`Hub.call`), and all
others read the view that it published last.

This file has the main loop and the round. Each `hub_*.py` that defines a mixin is one more part of the class `Hub`.
Usage: python -m x_sched.kernel.hub hub.json
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import hmac
import json
import os
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
import traceback

from ..gates import halving
from ..providers import build_shell_providers, ColabProvider, ProviderRegistry, ShellProvider
from ..providers.colab import COLAB_POOL
from . import elastic_yield, env_locks, hooks, solver, vram_truth, workdir
from .agent import sign
from .hub_array import HubArrayMixin
from .hub_attempts import HubAttemptsMixin
from .hub_breaker import FamilyBreaker
from .hub_calibration import HubCalibrationMixin
from .hub_code import HubCodeMixin
from .hub_drive import DriveLeaseCoordinator
from .hub_http import note_silence, offline_now, run_hub_main
from .hub_inputs import HubInputsMixin
from .hub_metrics import HubMetricsMixin
from .hub_ops import HubOpsMixin
from .hub_outputs import HubOutputsMixin
from .hub_policy import HubPolicyMixin
from .hub_portable import HubPortableMixin
from .hub_privacy import HubPrivacyMixin
from .hub_relay import HubRelayMixin
from .hub_snapshot import HubSnapshotMixin
from .hub_submit import HubSubmitMixin
from .hub_uplink import HubUplinkMixin
from .lifecycle import transition_task
from .schema import ALIVE, Artifact, Attempt, DB, GPU_CPU_MIN, Slot, TERMINAL
from .solver_plugins import task_kind

QUOTA_COOLDOWN_S = 180.0  # Group-wide cooldown when an acquirable quota_group hits its account cap (rc=2)


def _effective_push_vram(declared_vram, calib_vram, slot_headroom_gib, safety_margin_gib=1.0):
    """Compute agent dispatch gpu_gib without exceeding the target slot's schedulable headroom."""
    return vram_truth.effective_vram_gib(
        declared_vram, calib_vram, slot_headroom_gib, safety_margin_gib=safety_margin_gib,
    )


class Hub(HubUplinkMixin, HubSubmitMixin, HubOpsMixin, HubAttemptsMixin, HubArrayMixin,
          HubCodeMixin, HubInputsMixin, HubOutputsMixin, HubRelayMixin, HubPortableMixin,
          HubPrivacyMixin, HubPolicyMixin, HubSnapshotMixin, HubCalibrationMixin, HubMetricsMixin):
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

    def colab_red_patterns(self):
        return self.colab.colab_red_patterns()

    def colab_expiry_plan(self, now=None):
        return self.colab.expiry_plan(policy=self.policy, now=now)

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

    def colab_auto_check(self, t, pools, rq, cp, slot_max, extra_in=(), now=None):
        return self.colab.colab_auto_check(t, pools, rq, cp, slot_max, extra_in=extra_in, now=now)

    def drive_manifest(self, t):
        return self.colab.drive_manifest(t)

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
                            reserved_for=solver.LAST_STARVE.get(s.id), **getattr(self, 'switched_off', {}).get(s.id, {}))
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

    def drive_lease_snapshot(self, now: float | None = None) -> dict:
        return self.drive.snapshot(now)

    def _relay_drive_gate(self, now: float | None = None) -> tuple[bool, int, int]:
        return self.drive.relay_gate(now)

    def _relay_drive_rate_limit(self, src: str, err: str, now: float | None = None, scope: str = 'global') -> dict:
        return self.drive.relay_rate_limit(src, err, now=now, scope=scope)

    def op_drive_lease(self, data: dict, now: float) -> dict:
        return self.drive.op_lease(data, now)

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
