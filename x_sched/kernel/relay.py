"""The relay: copies code, data and environments between nodes.

Nodes can rarely reach each other over SSH, so the bytes usually pass through the machine of the Hub:
  ssh SRC "cd <base> && tar -chf - <rel>... | zstd -1" | (rate-limited pump) | ssh DST "zstd -d | tar -xf -"
Afterwards the destination measures the files again, and they only count when the SHA-256 is the same. Kinds of artifacts:
  work:<job>                What a job wrote, relative to $XP_WORK
  work-static:<line>:<rel>  Files below $XP_WORK that no job wrote, measured at the home of the line
  env:<tag>                 A Python environment, built at the destination with envs/build_env.sh <tag> <XP_DATA>
Datasets (`# needs=`) are copied up to `max_dataset_bytes`. `relay.direct` and `relay.shared_fs` name pairs of nodes that need no detour,
and `relay_drive.py` has the ways over a cloud drive. Restricted artifacts never go there.

Nothing here changes the state of the Hub: `Relay.submit(job)` queues a job, `pump()` starts threads within the limits, and finished jobs
go to `deliver(job)`. Tests pass a `runner` of their own.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import socket
import threading
import time
import unicodedata

from ..cluster import cluster_json
from . import relay_commands, relay_drive, relay_runner, resumable_transfer as _transfer

SMALL_BYTES = 64 * 2**20
URGENT_PURPOSES = ('stage', 'manual')


def job_order(job):
    if job.get('purpose') in URGENT_PURPOSES or job.get('kind') == 'env':
        urgent = 0
    elif job.get('purpose') == 'drive_archive' or job.get('kind') == 'drive_push':
        urgent = 2
    else:
        urgent = 1
    b = job.get('bytes')
    small = 0 if job.get('kind') == 'measure' or (b is not None and b < SMALL_BYTES) else 1
    return (urgent, small, job.get('t_submit', 0.0))


class Relay(relay_drive.RelayDriveMixin):
    direct, shared = {}, {}                                  # Class defaults so partially constructed test instances can still pump()
    eph, via_drive, drive_hub, local_pools = {}, frozenset(), False, frozenset({'pool:hub'})

    def __init__(self, cfg, runner=None, deliver=None, xk_dir=None, clock=time.time):
        rc = dict(cfg.get('relay') or {})
        self.cfg, self.rc, self.clock = cfg, rc, clock
        self.enabled = bool(cfg.get('relay')) and bool(rc.get('enabled', True))     # Disabled if hub.json has no relay section
        self.inline = bool(rc.get('inline', False))          # Synchronous execution in pump() for tests
        self.hub_host = rc.get('hub_host')
        self._link_stats_cache = (float('-inf'), {})
        self.block_reason = ''
        # Fail closed if relay is initialized on a host other than configured hub_host,
        # preventing relay traffic from hairpinning through an unintended caller host.
        if self.hub_host and not self.inline and socket.gethostname() != self.hub_host:
            self.enabled = False
            self.block_reason = f'relay must run on hub host {self.hub_host}; this host is {socket.gethostname()} (disabled)'
        self.runner = runner or relay_runner.Runner()
        self.deliver = deliver or (lambda job: None)
        self.xk_dir = xk_dir or os.path.dirname(os.path.abspath(__file__))
        self.max_link = int(rc.get('max_per_link', 2))
        self.max_total = int(rc.get('max_total', 2))
        self.express_max = int(rc.get('express_max', 2))     # Extra slots for measure/small transfers when full
        self.link_max = dict(rc.get('link_max', {}))         # "pool:X" or "src->dst" -> concurrency cap
        self.link_bps = dict(rc.get('link_bps', {}))         # "pool:X" or "src->dst" -> bytes/s cap
        self.default_bps = float(rc.get('default_bps', 4e6))
        self.max_dataset_bytes = float(rc.get('max_dataset_bytes', 5e9))
        self.max_static_bytes = float(rc.get('max_static_bytes', 2e9))
        self.env_bytes = float(rc.get('env_bytes', 3e9))     # Nominal size used by solver to estimate env build time
        self.timeout_s = float(rc.get('timeout_s', 6 * 3600))
        self.env_timeout_s = float(rc.get('env_timeout_s', 3 * 3600))
        self.envs_src = os.path.expanduser(rc.get('envs_src') or os.path.join(os.path.dirname(self.xk_dir), 'envs'))
        self.drive = dict(remote=rc.get('drive_remote', 'gdrive-own'),
                          rclone=rc.get('rclone', 'rclone'),
                          conf=os.path.expanduser(rc.get('rclone_conf', '~/.config/rclone/rclone.conf')),
                          proxy=rc.get('drive_proxy', 'http://127.0.0.1:18443'),
                          dst=dict(rc.get('rclone_on', {})))  # pool -> {"rclone": bin, "conf": config_path}
        # Ephemeral Drive configs for hosts that should not store long-lived refresh tokens:
        # pool -> {"rclone": bin, "conf": temp_conf_path, "env": {...}, "tmp": drive_tmp_dir}
        self.eph = dict(rc.get('drive_ephemeral', {}))
        self.via_drive = set(rc.get('via_drive', list(self.eph)))
        self._eph_until = {}
        # Drive hub mode: when both ends can run rclone and no direct/shared bypass exists,
        # upload directly from source to Drive and download directly on destination.
        self.drive_hub = bool(rc.get('drive_hub', False))
        self.local_pools = set(rc.get('local_pools') or cluster_json.local_pools())
        self.pools = self.load_pools(cfg, rc)
        self.bw_path = os.path.expanduser(rc.get('bw_file', '~/.xkernel/relay_bw.json')) if not self.inline else None
        self.bw = {}
        if self.bw_path:
            try:
                with open(self.bw_path) as f:
                    self.bw = {k: float(v) for k, v in json.load(f).items()}
            except (OSError, ValueError):
                self.bw = {}
        self.codec = {}                                      # pool -> 'zstd' | 'gzip'
        self.lock = threading.Lock()
        self.pending, self.running = {}, {}                  # key -> job
        self.degrade_s = float(rc.get('direct_degrade_s', 1800))
        self.direct_default_bps = float(rc.get('direct_default_bps', 50e6))   # Nominal solver rate for unthrottled bypass routes
        self.direct, self.direct_pairs, self.shared, self.route_errors = {}, {}, {}, []
        self.direct_bad = {}                                 # route key -> (degraded_until_ts, reason)
        self._proxy_cache = {}                               # proxy_url -> (ts, usable)
        self.drive_gate = None                               # () -> (allowed, max_slots, ext_used)
        self.on_drive_rate_limit = None                      # (src, err, now) -> None
        self._load_routes(rc)

    # -------------------------------------------------------------- Direct / shared-FS bypass routes
    # Optional keys in hub.json `relay`:
    #   "direct": {
    #     "pool:A->pool:B":  {"client": "src"|"dst"|"pool:X", "target": "-p 2200 user@host",
    #                         "key": "~/.ssh/xk_direct", "bps": 0, "max": 2, "opts": [...]},
    #     "pool:A<->pool:B": {"client": "pool:A", ...}
    #   }
    #   `client` initiates SSH (client==dst pulls; client==src pushes); `max` is separate from max_total/link_max.
    #   "shared_fs": [{"pools": ["pool:gpu-cluster", "pool:gpu-node-c"], "prefix": "/storage/shared/",
    #                  "run_on": "pool:gpu-node-c", "max": 2}]
    #   Shared-FS pools under the same prefix copy locally via tar | tar on `run_on`.
    #   Connection/auth errors degrade the route for `direct_degrade_s` and fall back to hub relay;
    #   SHA mismatches fail normally without fallback.
    def _load_routes(self, rc):
        for k, v in (rc.get('direct') or {}).items():
            if k.startswith('_') or not isinstance(v, dict):
                continue
            both = '<->' in k
            a, _, b = k.partition('<->' if both else '->')
            a, b = a.strip(), b.strip()
            c = v.get('client')
            cp = {'src': a, 'dst': b}.get(c) if not both else None
            cp = cp or (c if c in (a, b) else None)
            if not (a and b and a != b and cp and v.get('target') and v.get('key')):
                self.route_errors.append(f'direct {k}: requires A->B or A<->B, client (src/dst/endpoint pool), target, and key')
                continue
            self.direct[k] = dict(v, client_pool=cp, max=int(v.get('max', 2)), bps=float(v.get('bps') or 0))
            for pair in ([(a, b), (b, a)] if both else [(a, b)]):
                self.direct_pairs[pair] = k
        for i, g in enumerate(rc.get('shared_fs') or []):
            pools, pre, on = list(g.get('pools') or []), str(g.get('prefix') or ''), g.get('run_on')
            if len(pools) < 2 or not pre.startswith('/') or on not in pools:
                self.route_errors.append(f'shared_fs[{i}]: requires >=2 pools, absolute prefix, and run_on in pools')
                continue
            self.shared['shared:' + '+'.join(pools)] = dict(g, pools=pools, prefix=pre.rstrip('/') + '/', run_on=on,
                                                            max=int(g.get('max', 2)), bps=float(g.get('bps') or 0))

    def degraded(self, rkey):
        b = self.direct_bad.get(rkey)
        return bool(b) and b[0] > self.clock()

    def degrade(self, rkey, why):
        self.direct_bad[rkey] = (self.clock() + self.degrade_s, str(why)[:300])

    @staticmethod
    def _under(path, prefix):
        p = os.path.normpath(str(path or '')) + '/'
        return bool(path) and p.startswith(prefix)

    def _bases(self, job):
        return (job.get('src_base') or self.base(job['src'], job.get('root', 'work')),
                job.get('dst_base') or self.base(job['dst'], job.get('root', 'work')))

    def route_for(self, src, dst, sb=None, db=None, active=True):
        """Return bypass route ('shared'|'direct', key, cfg) for src->dst, or None to relay via hub.
        When active=True, skips degraded routes. Both endpoints must be reachable from the hub for control/verification."""
        if not (self.direct or self.shared) or src == dst or not (self.reachable(src) and self.reachable(dst)):
            return None
        sb = sb if sb is not None else self.base(src, 'work')
        db = db if db is not None else self.base(dst, 'work')
        for k, g in self.shared.items():
            if src in g['pools'] and dst in g['pools'] and self._under(sb, g['prefix']) and self._under(db, g['prefix']) \
                    and self.reachable(g['run_on']) and not (active and self.degraded(k)):
                return ('shared', k, g)
        k = self.direct_pairs.get((src, dst))
        if k and not (active and self.degraded(k)):
            return ('direct', k, self.direct[k])
        return None

    def job_route(self, job):
        if not (self.direct or self.shared) or job.get('kind') != 'copy' or job.get('_no_direct') \
                or not job.get('src') or not job.get('dst'):
            return None
        sb, db = self._bases(job)
        route = self.route_for(job['src'], job['dst'], sb, db)
        if route and route[0] == 'direct' and self.hub_drive_job(job):
            link = self._measured_link(job['src'], job['dst'])
            if link['matched'] and link['slow'] and int(job.get('bytes') or 0) >= 2**20:
                return None
        return route

    def _measured_link(self, src, dst):
        now = self.clock()
        read_at, stats = getattr(self, '_link_stats_cache', (float('-inf'), {}))
        if now - read_at >= 60:
            stats = _transfer.load_link_stats(self.rc.get('runstats_file'))
            self._link_stats_cache = (now, stats)
        aliases = [self.pools[p].get('ssh') or self.hub_host or p for p in (src, dst)]
        return _transfer.estimate_link(*aliases, stats, hub_cfg=self.cfg,
                                       fallback_pools=dict(zip(aliases, (src, dst))))

    def direct_status(self):
        """Return bypass route config, active count, degradation state, and observed bandwidth for diagnostics."""
        now, out = self.clock(), {}
        with self.lock:
            run = [j.get('_route') for j in self.running.values() if j.get('_route')]
        for k, r in list(self.direct.items()) + list(self.shared.items()):
            bad = self.direct_bad.get(k)
            kind = 'shared' if k in self.shared else 'direct'
            pairs = ([f'{a}->{b}' for (a, b), kk in self.direct_pairs.items() if kk == k] if kind == 'direct' else
                     [f'{a}->{b}' for a in r['pools'] for b in r['pools'] if a != b])
            out[k] = dict(kind=kind, client=r.get('client_pool') or r.get('run_on'), max=r['max'], bps=r['bps'] or None,
                          running=run.count(k), degraded=bool(bad and bad[0] > now),
                          degraded_until=round(bad[0]) if bad and bad[0] > now else None,
                          reason=bad[1] if bad and bad[0] > now else '',
                          bw={p: self.bw.get(f'{p}@{kind}') for p in pairs if self.bw.get(f'{p}@{kind}')})
        if self.route_errors:
            out['_errors'] = list(self.route_errors)
        return out

    # -------------------------------------------------------------- Pool -> host directories
    def load_pools(self, cfg, rc):
        """Build pool -> {ssh, work, data} from hub.json pools, agent_configs/*.json, and relay.pool_dirs overrides."""
        pools = {}
        acdir = os.path.expanduser(rc.get('agent_configs') or os.path.join(self.xk_dir, 'deploy', 'agent_configs'))
        try:
            names = sorted(os.listdir(acdir))
        except OSError:
            names = []
        local = set(rc.get('local_pools', ['pool:hub']))
        for n in names:
            if not n.endswith('.json'):
                continue
            try:
                with open(os.path.join(acdir, n)) as f:
                    ac = json.load(f)
            except (OSError, ValueError):
                continue
            pool = ac.get('pool')
            if not pool or pool == 'pool:drive' or ac.get('exec_wrapper'):
                continue
            d = pools.setdefault(pool, {})
            d.setdefault('work', ac.get('work'))
            d.setdefault('data', (ac.get('env') or {}).get('XP_DATA'))
            for sp in ac.get('shared_pools') or []:          # Shared pools inherit XP_DATA from the hosting agent config
                pools.setdefault(sp, {}).setdefault('data', (ac.get('env') or {}).get('XP_DATA'))
        for pool, v in (cfg.get('pools') or {}).items():
            d = pools.setdefault(pool, {})
            d['ssh'] = v.get('ssh', '')
            d.update({k: v[k] if d['ssh'] else os.path.expanduser(v[k]) for k in ('work', 'data') if v.get(k)})
        for pool, v in (rc.get('pool_dirs') or {}).items():
            pools.setdefault(pool, {}).update(v)
        for pool, d in pools.items():
            if 'ssh' not in d:
                d['ssh'] = '' if pool in local else None      # None means unreachable
        return pools

    def reachable(self, pool):
        d = self.pools.get(pool) or {}
        return self.enabled and d.get('ssh') is not None and bool(d.get('work') or d.get('data'))

    def base(self, pool, root):
        d = self.pools.get(pool) or {}
        return d.get('work') if root == 'work' else d.get('data')

    # -------------------------------------------------------------- Link limits and bandwidth table
    def _lim(self, table, src, dst, default):
        for k in (f'{src}->{dst}', dst, src):
            if k in table:
                return table[k]
        return default

    def hub_bps_cap(self, src, dst):
        """Return bandwidth cap (bytes/s) when relaying through the hub host."""
        return float(self._lim(self.link_bps, src, dst, self.default_bps))

    def link_bps_cap(self, src, dst):
        """Return effective bandwidth cap for src->dst (bypass route cap if active, else hub relay cap)."""
        r = self.route_for(src, dst) if src != 'pool:drive' else None
        if r:
            return float(r[2]['bps'] or self.direct_default_bps)
        return self.hub_bps_cap(src, dst)

    def bw_table(self):
        """Build "src->dst" -> bytes/s table for the solver (observed EWMA preferred over configured caps).
        Also publishes "src->dst@direct" / "@shared" entries for diagnostics and ETA display."""
        out = {}
        pools = [p for p in self.pools if self.reachable(p)]
        for s in pools + ['pool:drive']:
            for d in pools:
                if s == d:
                    continue
                k = f'{s}->{d}'
                r = self.route_for(s, d, active=False) if s != 'pool:drive' else None
                if r:
                    out[f'{k}@{r[0]}'] = self.bw.get(f'{k}@{r[0]}') or float(r[2]['bps'] or self.direct_default_bps)
                    if not self.degraded(r[1]):
                        out[k] = out[f'{k}@{r[0]}']
                        continue
                out[k] = self.bw.get(k) or self.hub_bps_cap(s, d)
        return out

    def observe_bw(self, src, dst, nbytes, secs, route=None):
        """Record observed transfer bandwidth via EWMA, keeping @direct/@shared bypass stats separate from hub relay."""
        if nbytes <= 0 or secs <= 0:
            return
        k, v = f'{src}->{dst}' + (f'@{route}' if route in ('direct', 'shared') else ''), nbytes / secs
        self.bw[k] = round(v if k not in self.bw else 0.7 * self.bw[k] + 0.3 * v, 1)
        if self.bw_path:
            try:
                tmp = self.bw_path + '.tmp'
                with open(tmp, 'w') as f:
                    json.dump(self.bw, f, indent=1)
                os.replace(tmp, self.bw_path)
            except OSError:
                pass

    # -------------------------------------------------------------- Queue
    def busy(self, key):
        return key in self.pending or key in self.running

    def submit(self, job):
        """Enqueue a relay job (deduplicated by key; measure jobs batch per pool)."""
        if not self.enabled:
            return False
        with self.lock:
            if job['kind'] == 'measure':
                key = ('measure', job['pool'])
                b = self.pending.get(key)
                if b is None:
                    b = self.pending[key] = dict(kind='measure', key=key, pool=job['pool'], items={}, t_submit=self.clock())
                run = (self.running.get(key) or {}).get('items') or {}
                for it in job['items']:
                    if it['aid'] not in run:              # Skip items already being measured
                        b['items'][it['aid']] = it
                return True
            if job['key'] in self.pending or job['key'] in self.running:
                cur = self.pending.get(job['key'])
                if cur is not None and job.get('purpose') in URGENT_PURPOSES and cur.get('purpose') not in URGENT_PURPOSES:
                    cur['purpose'] = job['purpose']   # Promote queued sync to urgent when needed by a pending task
                return False
            job['t_submit'] = self.clock()
            self.pending[job['key']] = job
            return True

    def ssh_gate_of(self, pool):
        local_pools = getattr(self, 'local_pools', None) or ()
        if not pool or pool in local_pools or pool == 'pool:drive':
            return ''
        rc = getattr(self, 'rc', None) or {}
        gates = rc.get('ssh_gates') or {}
        if pool in gates:
            return str(gates[pool])
        pools = getattr(self, 'pools', None) or {}
        alias = str((pools.get(pool) or {}).get('ssh') or '')
        if not alias:
            return ''
        if re.search(r'-(h200|nas)$', alias):
            return alias.split('-', 1)[0]
        return alias

    def _job_gates(self, job):
        gs = set()
        for k in ('src', 'dst', 'pool'):
            g = self.ssh_gate_of(job.get(k))
            if g:
                gs.add(g)
        return gs

    def cap_link(self, job):
        """Return the (src, dst) pair used for concurrency accounting (Drive-relayed transfers count against src->pool:drive)."""
        src, dst = self.link_of(job)
        if dst in self.eph and (src == 'pool:drive' or (
                dst in self.via_drive and job.get('kind') == 'copy' and not job.get('no_drive'))):
            return src, 'pool:drive'
        return src, dst

    def link_of(self, job):
        return (job.get('src') or job.get('pool') or 'hub-host', job.get('dst') or job.get('pool'))

    def pump(self):
        """Start queued jobs within concurrency limits (synchronously in inline mode); return number started."""
        started = []
        gate_cap = int((getattr(self, 'rc', None) or {}).get('ssh_gate_max', 3))
        with self.lock:
            for key, job in sorted(self.pending.items(), key=lambda kv: job_order(kv[1])):
                if job['kind'] == 'measure' and not job['items']:
                    continue
                if gate_cap > 0:
                    jgates = self._job_gates(job)
                    if any(sum(1 for rj in self.running.values() if g in self._job_gates(rj)) >= gate_cap for g in jgates):
                        continue
                # Bypass routes (direct / shared_fs) do not traverse the hub and use their own per-route concurrency cap
                r = self.job_route(job)
                if r:
                    if sum(1 for j in self.running.values() if j.get('_route') == r[1]) >= r[2]['max']:
                        continue
                    job['_route'], job['_route_kind'], job['_express'] = r[1], r[0], False
                    self.running[key] = job
                    started.append(key)
                    continue
                job.pop('_route', None); job.pop('_route_kind', None)
                if self.dst_pulls(job):
                    # Direct Drive pulls bypass the hub and only count against per-destination drive_pull_max
                    if sum(1 for j in self.running.values() if j.get('_route') == 'drive-pull:' + job['dst']) >= int(self.rc.get('drive_pull_max', 2)):
                        continue
                    job['_route'], job['_route_kind'], job['_express'] = 'drive-pull:' + job['dst'], 'drive-pull', False
                    self.running[key] = job
                    started.append(key)
                    continue
                if self.src_pushes_drive(job):
                    rk = 'drive-push:' + str(job.get('src') or '')
                    n_src = sum(1 for j in self.running.values() if j.get('_route') == rk)
                    n_all = sum(1 for j in self.running.values() if str(j.get('_route') or '').startswith('drive-push:'))
                    max_src = int(self.rc.get('drive_push_max', 1))
                    max_all = int(self.rc.get('drive_push_total_max', 2))
                    ext_used = 0
                    if self.drive_gate is not None:
                        try:
                            allowed, gate_max, ext_used = self.drive_gate(self.clock())
                            if not allowed:
                                continue
                            max_all = min(max_all, max(1, int(gate_max)))
                        except Exception:
                            ext_used = 0
                    if n_src >= max_src or (n_all + ext_used) >= max_all:
                        continue
                    job['_route'], job['_route_kind'], job['_express'] = rk, 'drive-push', False
                    self.running[key] = job
                    started.append(key)
                    continue
                if self.hub_drive_job(job):
                    rk = f"drive-hub:{job['src']}->{job['dst']}"
                    n_pair = sum(1 for j in self.running.values() if j.get('_route') == rk)
                    n_all = sum(1 for j in self.running.values() if str(j.get('_route') or '').startswith('drive-hub:'))
                    if n_pair >= int(self.rc.get('drive_hub_pair_max', 2)) or n_all >= int(self.rc.get('drive_hub_max', 6)):
                        continue
                    job['_route'], job['_route_kind'], job['_express'] = rk, 'drive-hub', False
                    self.running[key] = job
                    started.append(key)
                    continue
                hub = [j for j in self.running.values() if not j.get('_route')]
                express = job_order(job)[1] == 0          # Express lane for measure / <64 MiB items when hub slots are full
                n_exp = sum(1 for j in hub if j.get('_express'))
                if len(hub) >= self.max_total and not (express and n_exp < self.express_max):
                    continue
                src, dst = self.cap_link(job)
                same = sum(1 for j in hub if self.cap_link(j) == (src, dst))
                touch = lambda p: sum(1 for j in hub if p in self.cap_link(j))
                cap = int(self._lim(self.link_max, src, dst, self.max_link))
                if same >= cap or any(touch(p) >= int(self.link_max[p]) for p in (src, dst) if p in self.link_max):
                    continue
                job['_express'] = len(hub) >= self.max_total
                self.running[key] = job
                started.append(key)
            for key in started:
                del self.pending[key]
        for key in started:
            job = self.running[key]
            if self.inline:
                self._exec(job)
            else:
                threading.Thread(target=self._exec, args=(job,), daemon=True).start()
        return len(started)

    def _exec(self, job):
        job['t_start'] = self.clock()
        try:
            res = getattr(self, 'do_' + job['kind'])(job)
        except Exception as e:  # noqa: BLE001 -- isolate per-job relay failures
            res = dict(ok=False, err=f'{type(e).__name__}: {e}'[:300])
        if res.get('fallback'):
            # Bypass connection/auth failure: re-queue via hub relay (route is already degraded)
            job['_no_direct'], job['direct_fallback'] = True, res.get('err', '')[:300]
            job.pop('_route', None); job.pop('_route_kind', None)
            with self.lock:
                self.running.pop(job['key'], None)
                self.pending[job['key']] = job
            self.pump()
            return
        job['result'], job['t_end'] = res, self.clock()
        with self.lock:
            self.running.pop(job['key'], None)
        self.deliver(job)

    # -------------------------------------------------------------- Measurement (SHA-256 manifest + byte size)
    def measure(self, pool, items, timeout=900):
        """Measure items [(key, root, rels[, ...])] on `pool` in one SSH call; returns {key: {rc, sha, bytes, files, rels}}."""
        alias = (self.pools.get(pool) or {}).get('ssh')
        script = relay_commands.manifest_script([
            (r[0], self.base(pool, r[1]) or '/nonexistent', r[2],
             bool(r[3]) if len(r) > 3 else False,
             int(r[4]) if len(r) > 4 and r[4] else 0, *r[5:7])
            for r in items
        ])
        rc, out, err = self.runner.run(self.runner.argv(alias), input=script, timeout=timeout)
        res = relay_commands.parse_manifest(out)
        if rc and not res:
            raise RuntimeError(f'measure on {pool} rc={rc}: {err[-200:]}')
        return res

    def do_measure(self, job):
        items = list(job['items'].values())
        res = self.measure(job['pool'], [
            (str(i), it.get('root', 'work'), it['rels'], bool(it.get('allow_partial')), int(it.get('min_mtime') or 0),
             it.get('strict_after', 0) if it.get('verify_mtime', True) else 0, bool(it.get('every_file')))
            for i, it in enumerate(items)
        ])
        out = {}
        for i, it in enumerate(items):
            r = res.get(str(i)) or dict(rc=5, sha='', bytes=0, files=0, rels=[])
            extra = dict(stale=list(r.get('rels') or [])) if r['rc'] == 6 else {}
            out[it['aid']] = dict(r, ok=r['rc'] == 0, **extra)
        return dict(ok=True, items=out)

    # -------------------------------------------------------------- Copy work / work-static / small datasets
    def codec_of(self, pool):
        if pool not in self.codec:
            alias = (self.pools.get(pool) or {}).get('ssh')
            rc, out, _ = self.runner.run(self.runner.argv(alias, 'PATH="$HOME/.local/bin:$PATH" command -v zstd || true'), timeout=60)
            self.codec[pool] = 'zstd' if rc == 0 and 'zstd' in (out or '') else 'gzip'
        return self.codec[pool]

    def py_np_of(self, pool):
        cache = getattr(self, '_py_np', None)
        if cache is None:
            cache = self._py_np = {}
        if pool not in cache:
            alias = (self.pools.get(pool) or {}).get('ssh')
            probe = ('for p in python3 "$HOME/miniconda3/bin/python3" "$HOME/anaconda3/bin/python3" /opt/conda/bin/python3 '
                     + shlex.quote(os.sys.executable) +
                     '; do q=$(command -v "$p" 2>/dev/null) || continue; "$q" -c "import numpy" 2>/dev/null && { echo "$q"; break; }; done || true')
            rc, out, _ = self.runner.run(self.runner.argv(alias, probe), timeout=60)
            cache[pool] = out.strip().splitlines()[0].strip() if rc == 0 and out and out.strip() else ''
        return cache[pool]

    def do_copy(self, job):
        """Copy rels from src to dst: skip if destination SHA already matches, move old paths aside unless add_only, then verify SHA.
        With add_only=True, extraction uses --skip-old-files so existing files on dst are never overwritten."""
        src, dst, rels = job['src'], job['dst'], job['rels']
        add_only = bool(job.get('add_only'))
        sb = job.get('src_base') or self.base(src, job['root'])
        db = job.get('dst_base') or self.base(dst, job['root'])
        if not (sb and db) or not self.reachable(src) or not self.reachable(dst):
            return dict(ok=False, err=f'pool not reachable from relay: {src}->{dst}')
        sa, da = self.pools[src]['ssh'], self.pools[dst]['ssh']
        route = None
        if job.get('_route') and not job.get('_no_direct'):
            r = self.route_for(src, dst, sb, db, active=False)
            route = r if r and r[1] == job['_route'] else None
        rkind = route[0] if route else None
        via_drive = not route and not job.get('no_drive') and (
            self.hub_drive_job(job) or (dst in self.via_drive and dst in self.eph)
        )
        exp = job.get('sha') or ''
        pre = self._measure_at(dst, db, rels)
        if exp and pre.get('rc') == 0 and pre.get('sha') == exp:
            return dict(ok=True, sha=exp, skipped=True, bytes=0, secs=0.0, base=db)
        if rkind == 'shared' and os.path.normpath(sb) == os.path.normpath(db):
            # Same directory on shared_fs: source and destination are identical; never move aside or copy
            if pre.get('rc') != 0:
                return dict(ok=False, err=f'shared-fs same dir, paths missing: {pre.get("rels")}', route=rkind)
            if exp and pre.get('sha') != exp and job.get('root') != 'work':
                return dict(ok=False, err=f'sha256 mismatch on {dst} (shared same dir): {pre["sha"][:12]} != {exp[:12]}', route=rkind)
            res = dict(ok=True, sha=pre['sha'], bytes=0, secs=0.0, data_bytes=pre.get('bytes', 0), base=db, route=rkind,
                       shared_same_dir=True)
            if exp and pre['sha'] != exp:
                res['resealed'] = dict(old=exp, bytes=int(pre.get('bytes') or 0))
            return res
        ts = time.strftime('%Y%m%d%H%M%S', time.localtime(self.clock()))
        if not add_only and pre.get('rc') in (0, 3):
            rc, out, err = self.runner.run(self.runner.argv(da), input=relay_commands.aside_script(db, rels, ts), timeout=300)
            if rc:
                return dict(ok=False, err=f'move-aside on {dst} failed: {err[-200:]}')
        if rkind == 'shared':
            cz, enc, dec = 'none', '', ''
        else:
            cz = 'zstd' if self.codec_of(src) == 'zstd' and self.codec_of(dst) == 'zstd' else 'gzip'
            enc, dec = ('PATH="$HOME/.local/bin:$PATH" zstd -1 -q -c -T2', 'PATH="$HOME/.local/bin:$PATH" zstd -d -q -c') if cz == 'zstd' else ('gzip -n -1 -c', 'gzip -d -c')
            if job.get('delta'):
                pys, pyd = self.py_np_of(src), self.py_np_of(dst)
                if pys and pyd:
                    enc = f"{relay_commands.delta_tar_cmd('enc', pys)} | {enc}"
                    dec = f"{dec} | {relay_commands.delta_tar_cmd('dec', pyd)}"
                    cz = cz + '+tdelta'
        tar_setup, tar_c, tar_clean, uses_tar_list = relay_commands._tar_c_parts(rels)
        # Use --skip-old-files instead of --keep-old-files so partial retries skip existing files without exiting 2;
        # post-transfer SHA verification catches any content discrepancy.
        untar = relay_commands._untar_cmd(rels, ' $K' if add_only else '')
        probe = ('K=$(tar --skip-old-files -cf /dev/null /dev/null 2>/dev/null && echo --skip-old-files || echo -k); '
                 if add_only else '')                     # GNU tar uses --skip-old-files; bsdtar uses -k
        resumed = None
        if rkind != 'shared' and exp and 2**20 <= int(job.get('bytes') or 0) <= int(self.rc.get('resume_max_bytes', 512 * 2**20)):
            resumed = self._resumable_copy(job, route, via_drive, sa, da, sb, db, tar_setup, tar_c, tar_clean, enc, dec, probe, untar, cz)
        if resumed is not None:
            rc, n, secs, err, fb = resumed
            if fb:
                self.degrade(route[1], err)
                return dict(ok=False, fallback=True, err=f'{rkind} {src}->{dst}: {err}'[:400])
            if rc:
                return dict(ok=False, err=f'transfer {src}->{dst}: {err}', bytes=n, secs=secs, route=rkind or ('drive' if via_drive else 'hub'))
        elif route:
            rc, n, secs, err, fb = self._bypass(route, src, dst, sb, db, tar_c, enc, dec, probe, untar,
                                                tar_setup=tar_setup, tar_clean=tar_clean)
            if fb:
                self.degrade(route[1], err)
                return dict(ok=False, fallback=True, err=f'{rkind} {src}->{dst} connection failed, falling back to hub relay: {err}'[:400])
            if rc:
                return dict(ok=False, err=f'transfer {src}->{dst} ({rkind}): {err}', bytes=n, secs=secs, route=rkind)
        elif via_drive:
            rc, n, secs, err = self._copy_via_drive(src, dst, sa, da, sb, db, tar_c, enc, dec, probe, untar, cz,
                                                    tar_setup=tar_setup, tar_clean=tar_clean,
                                                    size_bytes=int(job.get('bytes') or 0))
            if rc:
                return dict(ok=False, err=f'transfer {src}->{dst} (via drive): {err}', bytes=n, secs=secs, route='drive')
        else:
            d_cmd = f'{probe}mkdir -p {relay_commands.qpath(db)} && cd {relay_commands.qpath(db)} && {dec} | {untar}'
            if uses_tar_list:
                s_script = f'set -o pipefail\ncd {relay_commands.qpath(sb)} || exit 3\n{tar_setup}trap {shlex.quote(tar_clean)} EXIT\n{tar_c} | {enc}\n'
                rc, n, secs, err = self.runner.pipe(self.runner.argv(sa, 'bash -s'), self.runner.argv(da, d_cmd),
                                                    self.hub_bps_cap(src, dst), self.timeout_s, src_input=s_script)
            else:
                s_cmd = f'cd {relay_commands.qpath(sb)} && {tar_c} | {enc}'
                rc, n, secs, err = self.runner.pipe(self.runner.argv(sa, s_cmd), self.runner.argv(da, d_cmd),
                                                    self.hub_bps_cap(src, dst), self.timeout_s)
            if rc:
                return dict(ok=False, err=f'transfer {src}->{dst}: {err}', bytes=n, secs=secs)
        res = self._verify(job, src, dst, sb, db, rels, exp, add_only, n, secs, cz)
        if route:
            res['route'] = rkind
        elif via_drive:
            res['route'] = 'drive'
        return res

    def _resumable_copy(self, job, route, via_drive, sa, da, sb, db, tar_setup, tar_c, tar_clean, enc, dec, probe, untar, cz):
        """Freeze the transport representation separately from the content manifest."""
        q = shlex.quote
        src, dst = job['src'], job['dst']
        identity = (src, dst, sb, db, sorted(job['rels']), job['sha'], job.get('generation'), cz)
        key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        stage = '/tmp/xkernel-relay-$(id -u)'
        packed = f'"{stage}/{key}.packed"'
        part = f'"{stage}/{key}.part"'
        # Use separate source/destination files even when both aliases resolve to one host.
        # A small free-space guard keeps the streamed path available on low-disk nodes.
        min_kb = 1 + (int(job['bytes']) * 2) // 1024
        prep = (f'umask 077; S="{stage}"; mkdir -p "$S" || exit 74; '
                f'[ -d "$S" ] && [ ! -L "$S" ] && [ -O "$S" ] || exit 74; '
                f'[ "$(df -Pk "$S" | awk \'END {{print $4}}\')" -ge {min_kb} ] || exit 74\n')
        rc, _, _ = self.runner.run(self.runner.argv(da, 'bash -s'), input=prep, timeout=120)
        if rc:
            return None
        cleanup = q('rm -f "$TMP"; ' + (tar_clean or ':'))
        freeze = (
            f'set -euo pipefail\n{prep}if [ ! -f {packed} ]; then\n'
            f'TMP=$(mktemp "$S/bundle.XXXXXXXX"); trap {cleanup} EXIT\n'
            f'cd {relay_commands.qpath(sb)}\n{tar_setup}{tar_c} | {enc} > "$TMP"\n'
            f'mv -f "$TMP" {packed}\nfi\n'
            f'wc -c < {packed}\n{_transfer.stream_sha(packed)}\n'
        )
        rc, out, err = self.runner.run(self.runner.argv(sa, 'bash -s'), input=freeze, timeout=self.timeout_s)
        if rc == 74:
            return None
        fields = out.split()
        if rc or len(fields) != 2 or not fields[0].isdigit() or not re.fullmatch('[0-9a-f]{64}', fields[1]):
            return rc or 1, 0, 0, f'prepare resumable archive: {err[-250:]}', False
        size, sha = int(fields[0]), fields[1]
        source_at = lambda offset: self.runner.argv(sa, f'tail -c +{offset + 1} {packed}')
        fallback = False
        if via_drive:
            rc, n, secs, err = self._resume_via_drive(src, dst, sa, da, packed, part, sha, size)
        else:
            direct_transfer = None
            if route:
                def direct_transfer(offset, sink):
                    nonlocal fallback
                    rc, n, secs, err, fallback = self._bypass(
                        route, src, dst, sb, db, f'tail -c +{offset + 1} {packed}', 'cat', '', '', '', sink=sink,
                    )
                    return rc, n, secs, err
            rc, n, secs, err = _transfer.resume_stream(
                self.runner, source_at, da, part, size=size, sha=sha, bps=self.hub_bps_cap(src, dst),
                timeout=self.timeout_s, transfer=direct_transfer,
            )
        if rc:
            return rc, n, secs, err, fallback
        extract = (f'set -o pipefail; {probe}mkdir -p {relay_commands.qpath(db)} && cd {relay_commands.qpath(db)} '
                   f'&& {dec} < {part} | {untar}')
        rc, _, err = self.runner.run(self.runner.argv(da, 'bash -c ' + q(extract)), timeout=self.timeout_s)
        if not rc:
            for alias, path in ((sa, packed), (da, part)):
                self.runner.run(self.runner.argv(alias, f'rm -f {path}'), timeout=60)
        return rc, n, secs, err, False

    def _bypass(self, route, src, dst, sb, db, tar_c, enc, dec, probe, untar, tar_setup='', tar_clean='', sink=None):
        """Execute a direct pull/push or shared-FS local copy. Returns (rc, bytes, secs, err, should_fallback)."""
        kind, rkey, cfg = route
        tag = 'xkd-' + os.urandom(6).hex()
        bps = cfg.get('bps') or 0
        cnt = relay_commands.counter_cmd(tag, bps)
        q = shlex.quote
        trap_clean = f'rm -f "$PF"; {tar_clean}' if tar_clean else 'rm -f "$PF"'
        if kind == 'shared':
            cpool, far, mode = cfg['run_on'], None, 'shared'
            body = (f'{probe}mkdir -p {relay_commands.qpath(db)} || exit 3\ncd {relay_commands.qpath(sb)} || exit 3\n'
                    f'{tar_setup}{tar_c} | {cnt} | (cd {relay_commands.qpath(db)} && {untar})\n')
            ssh_i = None
        else:
            cpool = cfg['client_pool']
            mode = 'push' if cpool == src else 'pull'
            far = dst if mode == 'push' else src
            opts = cfg.get('opts') or relay_commands.DIRECT_SSH_OPTS
            if cfg.get('opts'):                         # Always keep BatchMode and ConnectTimeout on custom SSH options
                opts = ['BatchMode=yes', 'ConnectTimeout=15'] + [o for o in opts if not o.startswith(('BatchMode', 'ConnectTimeout'))]
            ssh = 'ssh' + (' -n' if mode == 'pull' else '') + f' -i {relay_commands.qpath(cfg["key"])}' + \
                  ''.join(f' -o {q(o)}' for o in opts) + ' ' + ' '.join(q(a) for a in shlex.split(cfg['target']))
            far_tmo = max(5, int(math.ceil(float(self.timeout_s or 600))) + 5)
            from .remote_exec import bounded_command

            def far_wrap(command):
                return bounded_command(command, far_tmo, kill_after=30)
            if sink is not None:
                far_cmd = tar_c if mode == 'pull' else sink
                far_s = relay_commands.pid_head(tag, 'far') + f'trap \'rm -f "$PF"\' EXIT\n{far_cmd}\n'
                peer = f'{ssh} {q(far_wrap("bash -c " + q(far_s)))}'
                body = f'{peer} | {cnt} | {sink}\n' if mode == 'pull' else f'{tar_c} | {cnt} | {peer}\n'
                ssh_i = 0 if mode == 'pull' else -1
            elif mode == 'pull':
                if tar_setup:
                    # Pass long pull scripts via bash -s stdin to avoid inner SSH argv limits
                    fe = '__XK_FAR_' + os.urandom(5).hex() + '__'
                    far_s = (relay_commands.pid_head(tag, 'far') + f'set -o pipefail\ncd {relay_commands.qpath(sb)} || exit 3\n{tar_setup}'
                             f'trap \'rm -f "$PF"; {tar_clean}\' EXIT\n{tar_c} | {enc}\n')
                    ssh_no_n = ssh.replace('ssh -n ', 'ssh ', 1)
                    body = (f'{probe}mkdir -p {relay_commands.qpath(db)} && cd {relay_commands.qpath(db)} || exit 3\n'
                            f'{ssh_no_n} {q(far_wrap("bash -s"))} <<\'{fe}\' | {cnt} | {dec} | {untar}\n{far_s}{fe}\n')
                else:
                    far_s = (relay_commands.pid_head(tag, 'far') + f'set -o pipefail; cd {relay_commands.qpath(sb)} && {tar_c} | {enc}; r=$?; rm -f "$PF"; exit $r')
                    body = (f'{probe}mkdir -p {relay_commands.qpath(db)} && cd {relay_commands.qpath(db)} || exit 3\n'
                            f'{ssh} {q(far_wrap("bash -c " + q(far_s)))} | {cnt} | {dec} | {untar}\n')
                ssh_i = 0
            else:
                far_s = (relay_commands.pid_head(tag, 'far') + f'set -o pipefail; {probe}mkdir -p {relay_commands.qpath(db)} && cd {relay_commands.qpath(db)} && {dec} | {untar}; '
                         f'r=$?; rm -f "$PF"; exit $r')
                body = f'cd {relay_commands.qpath(sb)} || exit 3\n{tar_setup}{tar_c} | {enc} | {cnt} | {ssh} {q(far_wrap("bash -c " + q(far_s)))}\n'
                ssh_i = -1
        script = relay_commands.pid_head(tag, 'client') + f"trap '{trap_clean}' EXIT\n" + body + relay_commands.PS_TAIL
        alias = self.pools[cpool]['ssh']
        if tar_setup or len(script) > 48000:
            r = self.runner.direct(self.runner.argv(alias, 'bash -s'), self.timeout_s, input=script)
        else:
            r = self.runner.direct(self.runner.argv(alias, 'bash -c ' + q(script)), self.timeout_s)
        rc, ps, err = r['rc'], r.get('ps'), r.get('err') or ''
        if rc:
            # On failure (including stall/timeout), reap process groups on both endpoints to avoid orphan tar/ssh
            hosts = [alias] + ([self.pools[far]['ssh']] if far else [])
            for h in dict.fromkeys(hosts):
                try:
                    self.runner.run(self.runner.argv(h), input=relay_commands.direct_kill_script(tag), timeout=60)
                except Exception:  # noqa: BLE001 -- cleanup failures should not hide the transfer result
                    pass
        if rc and (r.get('stalled') or r.get('timeout')):
            self.degrade(rkey, err)                       # Degrade stalled/timed-out route so retries use hub relay
            return rc or 1, r.get('bytes', 0), r.get('secs', 0.0), f'{mode}: {err}', False
        fb = False
        if rc:
            if not ps:                                    # Outer SSH to client failed before pipeline ran
                fb = rc == 255 or bool(relay_commands.CONN_ERR.search(err))
            elif ssh_i is not None:                       # Check inner SSH exit status (first in pull, last in push)
                s = ps[ssh_i]
                fb = s == 255 or (s != 0 and bool(relay_commands.CONN_ERR.search(err)))
        return rc, r.get('bytes', 0), r.get('secs', 0.0), f'{mode}: {err}' if rc else '', fb

    def _verify(self, job, src, dst, sb, db, rels, exp, add_only, n, secs, cz):
        post = self._measure_at(dst, db, rels)
        if post.get('rc') != 0:
            return dict(ok=False, err=f'after transfer, paths missing on {dst}: {post.get("rels")}', bytes=n, secs=secs)
        if exp and post['sha'] != exp and job.get('root') == 'work':
            # If source work outputs were appended after registration, re-measure source;
            # when current source matches destination, reseal instead of failing repeatedly.
            now_src = self._measure_at(src, sb, rels)
            if now_src.get('rc') == 0 and now_src.get('sha') == post['sha']:
                return dict(ok=True, sha=post['sha'], bytes=n, secs=secs, data_bytes=post.get('bytes', 0), base=db, codec=cz,
                            resealed=dict(old=exp, bytes=int(now_src.get('bytes') or post.get('bytes') or 0)))
        if exp and post['sha'] != exp:
            # Without strict_outputs, all that matters is that the files of this job have arrived. Earlier jobs may have left others.
            since = (job.get('generation') or 0) - relay_commands.OUTPUT_MTIME_SLOP_S if job.get('others_stay') else 0
            sent, there = (self._files_at(src, sb, rels, since), self._files_at(dst, db, rels)) if add_only else ({}, {})
            if others := sorted(p for p, sha in sent.items() if there.get(p, sha) != sha):
                more = f' and {len(others) - 3} more' if len(others) > 3 else ''
                return dict(ok=False, err=f'{dst} already has another version of {", ".join(others[:3])}{more}', bytes=n, secs=secs)
            if not (sent and job.get('others_stay') and sent.keys() <= there.keys()):
                kept = f' (add-only: {dst} also has other files there)' if add_only else ''
                return dict(ok=False, err=f'sha256 mismatch on {dst}: {post["sha"][:12]} != {exp[:12]}{kept}', bytes=n, secs=secs)
        return dict(ok=True, sha=post['sha'], bytes=n, secs=secs, data_bytes=post.get('bytes', 0), base=db, codec=cz)

    def _files_at(self, pool, base, rels, since=0):
        """{path: sha256} of the files that manifest_script counts, if they are not older than `since`."""
        newer = (f"import os, sys; {relay_commands.WRITTEN}; paths = sys.stdin.buffer.read().split(bytes(1)); "
                 "sys.stdout.buffer.write(bytes(1).join(p for p in paths if p and written(os.stat(p)) >= float(sys.argv[1])))")
        script = (f'set -o pipefail; export LC_ALL=C; {relay_commands.SHA256}; cd {relay_commands.qpath(base)} && find -L {relay_commands.qrels(rels)} -type f -not -path "*/__pycache__/*" '
                  f'-not -name "*.pyc" -print0 | python3 -c {shlex.quote(newer)} {since} | xargs -0 -r $H\n')
        rc, out, _ = self.runner.run(self.runner.argv((self.pools.get(pool) or {}).get('ssh')), input=script, timeout=900)
        # A Mac may store a letter with an accent as two characters.
        return {unicodedata.normalize('NFC', line[66:]): line[:64] for line in out.splitlines()} if rc == 0 else {}

    def _measure_at(self, pool, base, rels):
        alias = (self.pools.get(pool) or {}).get('ssh')
        rc, out, err = self.runner.run(self.runner.argv(alias), input=relay_commands.manifest_script([('x', base, rels)]), timeout=900)
        return relay_commands.parse_manifest(out).get('x') or dict(rc=rc or 5, err=err)

    # -------------------------------------------------------------- Environments: rebuild on dst from lockfiles
    def env_buildable(self, tag):
        return (os.path.isfile(os.path.join(self.envs_src, 'build_env.sh'))
                and os.path.isdir(os.path.join(self.envs_src, tag)))

    def env_unsupported_pools(self, tag, pool_of=None):
        hp = os.path.join(self.envs_src, tag, 'hosts.json')
        try:
            with open(hp) as f:
                doc = json.load(f)
        except (OSError, ValueError):
            return set()
        pmap = dict(pool_of or {})
        out = set()
        for hname, info in (doc or {}).items():
            if not isinstance(info, dict) or info.get('status') != 'unsupported':
                continue
            for cand in (hname, hname + '-native'):
                if cand in pmap:
                    out.add(pmap[cand])
            for p, d in (self.pools or {}).items():
                if d.get('ssh') == hname or p == 'pool:' + hname:
                    out.add(p)
        return out

    def do_env(self, job):
        """Ship envs/build_env.sh and envs/<tag>/ to destination $XP_DATA/_xk_envsrc and run build_env.sh.
        Contract: exits 0 and prints 'ENV_OK <tag> <sha>'."""
        tag, dst = job['tag'], job['dst']
        data = self.base(dst, 'data')
        if not data or not self.reachable(dst):
            return dict(ok=False, err=f'{dst} not reachable or has no XP_DATA')
        if not self.env_buildable(tag):
            return dict(ok=False, err=f'env recipe {tag} or build_env.sh missing on relay host')
        da = self.pools[dst]['ssh']
        stage = os.path.join(data, '_xk_envsrc')
        repo = os.path.dirname(os.path.dirname(self.envs_src))        # Parent repo root of envs_src
        rel = os.path.relpath(self.envs_src, repo)
        s_cmd = f'cd {shlex.quote(repo)} && tar -cf - -- {shlex.quote(rel + "/build_env.sh")} {shlex.quote(rel + "/" + tag)}'
        d_cmd = f'mkdir -p {shlex.quote(stage)} && cd {shlex.quote(stage)} && tar -xf -'
        rc, n, secs, err = self.runner.pipe(['bash', '-c', s_cmd], self.runner.argv(da, d_cmd), 0, 600)
        if rc:
            return dict(ok=False, err='ship env recipe: ' + err)
        mach = f'XP_MACHINE={shlex.quote(job["host"])} ' if job.get('host') else ''
        cmd = (f'cd {shlex.quote(stage)} && {mach}bash {shlex.quote(rel + "/build_env.sh")} {shlex.quote(tag)} {shlex.quote(data)}')
        rc, out, err = self.runner.run(self.runner.argv(da, cmd), timeout=self.env_timeout_s)
        m = re.search(r'^ENV_OK\s+(\S+)\s+([0-9a-f]{8,64})\s*$', out or '', re.M)
        if rc or not m or m.group(1) != tag:
            return dict(ok=False, err=f'build_env.sh rc={rc}: {(out or "")[-200:]} {err[-200:]}')
        return dict(ok=True, sha=m.group(2), path=os.path.join(data, tag), secs=self.clock() - job.get('t_start', self.clock()))


