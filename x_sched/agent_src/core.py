"""The x-sched agent: python3 agent.py agent.json

One agent runs on each node, as the user whose jobs it starts. It asks the Hub for work over HTTP and needs no open port. It starts
jobs in process groups of their own, reports what they use, and stops one before the node runs out of memory. Jobs continue
while the Hub cannot be reached and, except for arrays, when the agent restarts."""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid

from .background import MayHang
from .capabilities import CapabilityMixin
from .code_sync import CodeSyncMixin
from .failures import FailureMixin
from .files import _read_json, _safe_log, _write_json
from .gpus import GpuMixin, _job_gpu_list
from .hub_client import Client, UnverifiedHub
from .job_env import JobEnvMixin
from .job_processes import JobProcessMixin
from .job_usage import CPU_RCPT_V, JobUsageMixin
from .processes import group_alive, measure_jobs
from .protect import ProtectMixin
from .runner import RunnerMixin
from .stale_processes import StaleProcessMixin
from .storage import StorageMixin
from .telemetry import TelemetryMixin


def _settle_root(root):
    """Expand ~ in the path of the state directory. Versions up to 3.4.1 took it literally and kept their state in a
    directory named `~`: move that, and leave a link for running jobs, which write their exit code to the old path."""
    path = os.path.expanduser(root)
    if path != root and os.path.isdir(root) and not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        os.rename(root, path)
        os.symlink(path, root)
    return path


class Agent(RunnerMixin, CodeSyncMixin, JobEnvMixin, JobProcessMixin, JobUsageMixin, FailureMixin, GpuMixin, TelemetryMixin, ProtectMixin, StorageMixin,
            StaleProcessMixin, CapabilityMixin):
    proc = '/proc'      # where Linux describes its processes. A Mac has nothing there, and a test something made up

    def __init__(self, cfg_path: str):
        self.cfg_path = os.path.abspath(cfg_path)
        cfg = self.cfg = json.load(open(cfg_path))
        self.host, self.root, self.work = cfg['host'], _settle_root(cfg['root']), os.path.normpath(os.path.expanduser(cfg['work']))
        # Append configured extra_path entries to PATH so non-login shells find user-installed tools (e.g., ~/.local/bin/bwrap).
        for d in cfg.get('extra_path') or []:
            d = os.path.expanduser(str(d))
            if d and d not in os.environ.get('PATH', '').split(os.pathsep):
                os.environ['PATH'] = (os.environ.get('PATH', '') + os.pathsep + d).lstrip(os.pathsep)
        for d in ('running', 'logs', 'checkpoints', 'progress', 'peaks', 'scripts', 'memory', 'data'):
            os.makedirs(os.path.join(self.root, d), exist_ok=True)
        try:
            os.chmod(self.root, 0o700)       # job commands and logs live here; other accounts on a shared server must not read them
        except OSError:
            pass
        self.client = Client(cfg['hub'], cfg.get('id', self.host), self._read_key())
        total = float(cfg.get('gpu_total_gib', 24.0))
        self.gpus = {}
        for idx, v in (cfg.get('gpus') or {}).items():
            v = v if isinstance(v, dict) else dict(limit_gib=float(v))
            self.gpus[str(idx)] = dict(limit_gib=float(v['limit_gib']), tier=v.get('tier', cfg.get('tier', f'{round(total)}g')),
                                       total_gib=float(v.get('total_gib', total)))
            if 'acquire_cost' in v:      # per-GPU acquisition cost for on-demand tiers
                self.gpus[str(idx)]['acquire_cost'] = float(v['acquire_cost'])
        self.lock = threading.RLock()
        self.jobs, self.procs, self.waiting, self.stages, self.handled = {}, {}, {}, {}, set()
        self.outbox = _read_json(os.path.join(self.root, 'outbox.json'), []) or []
        self.acks, self.gs, self.mem, self.caps, self.seq = set(), None, {}, [], 0
        self.connected, self.oom_last = False, 0.0
        # Wake monitor immediately on job events or process exit instead of waiting for the next sample_s tick.
        self.wake = threading.Event()
        self.d_zombies, self._proc_cpu_hist, self._d_state_hist = [], {}, {}      # old processes to report, and what the last look at them has seen
        self._scan_thread, self._scan_hangs = MayHang(), False
        self.sha = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
        self.adopt()

    # ------------------------------------------------------------ State persistence
    def path(self, *p):
        return os.path.join(self.root, *p)

    def _persist_json(self, path, obj, label='state'):
        """Persist JSON without crashing on EDQUOT/ENOSPC; keep in-memory state, report disk_write_err in heartbeat, and clear once writes recover."""
        try:
            _write_json(path, obj)
            cur = getattr(self, '_disk_write_err', None)
            if cur and (label == 'outbox' or cur.get('label') == label):
                self._disk_write_err = None
            return True
        except OSError as e:
            now = time.time()
            prev = getattr(self, '_disk_write_err', None)
            since = float(prev.get('since') or now) if isinstance(prev, dict) else now
            self._disk_write_err = dict(since=round(since, 1), ts=round(now, 1), label=label, errno=getattr(e, 'errno', None), err=str(e)[:180])
            if now - getattr(self, '_disk_err_log_ts', 0.0) >= 60.0:
                self._disk_err_log_ts = now
                _safe_log(dict(event='disk_write_error', label=label, errno=getattr(e, 'errno', None), error=str(e)[:200]))
            return False

    def save_job(self, j):
        return self._persist_json(self.path('running', j['attempt'] + '.json'), {k: v for k, v in j.items() if not k.startswith('_')}, label='job')

    def emit(self, ev, **kw):
        with self.lock:
            self.outbox.append(dict(kw, ev=ev, eid=uuid.uuid4().hex, ts=time.time()))
            self._persist_json(self.path('outbox.json'), self.outbox, label='outbox')
        self.wake.set()          # wake monitor immediately to flush outbox to hub

    def adopt(self):
        """Adopt surviving jobs after restart: single jobs keep running in their own session; array workers exit since their pipes closed."""
        for f in sorted(os.listdir(self.path('running'))):
            if not f.endswith('.json'):         # ignore sidecar files such as <attempt>.rc
                continue
            j = _read_json(self.path('running', f))
            if not isinstance(j, dict) or not j.get('attempt'):
                continue
            if j.get('array') or not j.get('pid'):
                self.emit('exit', attempt=j['attempt'], rc=-1, reason='agent restarted: array worker pipe closed')
                if j.get('pid') and group_alive(j['pid']):
                    self._signal_job(j, signal.SIGTERM)
                os.remove(self.path('running', f))
                continue
            r = j.get('rcpt')
            if isinstance(r, dict) and r.get('cpu_v') != CPU_RCPT_V:     # reset legacy CPU accumulators
                for k in ('cpu_n', 'cpu_sum', 'cpu_first', 'cpu_last'):
                    r.pop(k, None)
                r['cpu_v'] = CPU_RCPT_V
            if j.get('pid') and not j.get('pid_start_ticks'):
                self._record_job_start_ticks(j, j['pid'])
            self.jobs[j['attempt']] = j

    # ------------------------------------------------------------ Hub sync
    def heartbeat(self):
        self.seq += 1
        running = {}
        for aid, j in self.jobs.items():
            running[aid] = dict(pid=j.get('pid'), t0=j.get('t0'), busy=j.get('busy'), vram_gib=j.get('vram_gib'), pss_gib=j.get('pss_gib'),
                                ckpt_ts=j.get('ckpt_ts'), receipt=self.receipt(j), progress_age_s=j.get('progress_age_s'),
                                cpu_now=j.get('cpu_cores'))       # live CPU cores used for hub CPU lending/reclaim
            if j.get('yield_id') and not j.get('term_at'):
                running[aid].update(yield_id=j['yield_id'], yield_requested='yield_before' in j)
        for aid in self.waiting:
            running[aid] = dict(pid=None, waiting='stage')
        c = self.cfg
        cards = self.cards()
        cpu_c = self.cpu_cap(cards=cards)
        is_remote = bool(c.get('exec_wrapper'))
        # This agent does not unpack code over files of the user (`keeps_files`), and runs a job in the directory the job names (`workdir`).
        hb_caps = [*self.caps, 'keeps_files', *([] if is_remote else ['workdir'])]
        if not is_remote and self._is_wsl_mirrored_loopback() and 'wsl_mirrored_loopback' not in hb_caps:
            hb_caps.append('wsl_mirrored_loopback')
        return dict(seq=self.seq, elastic_yield=not is_remote,
                    pool=c.get('pool', 'pool:' + self.host), cpu=cpu_c, ram_gib=c.get('ram_gib', 0),
                    paused=self.paused(), caps=hb_caps, cards=cards, running=running, agent_sha=self.sha,
                    acquire_cost=c.get('acquire_cost', 0), boot_s=c.get('boot_s', 0), quota_group=c.get('quota_group', ''),
                    release_idle_s=c.get('release_idle_s', 600), mem=getattr(self, 'memrow', None), shared_pools=c.get('shared_pools', []),
                    cpu_phys=(float(c.get('cpu_phys') or cpu_c) if is_remote
                              else (c.get('cpu_phys') or getattr(self, 'cpu_view', (None, None))[1] or os.cpu_count() or 0)),   # cfg override for emulation/containers
                    load1m=(None if is_remote else getattr(self, 'host_load1m', None)),
                    d_zombies=[] if is_remote else self.d_zombies,
                    disk_write_err=getattr(self, '_disk_write_err', None),
                    io_health=getattr(self, 'io_health', None),
                    **({'nvml_mismatch': self.nvml_mismatch} if getattr(self, 'nvml_mismatch', None) else {}),
                    pause_reason=self.pause_reason())

    def _remote_slot_cpu(self, cards=None):
        """Aggregate remote VM CPU cores for exec_wrapper proxy hosts (e.g. Colab).
        Uses fresh telemetry_statusfile per-slot cpu_n when present, else exec_wrapper_cpu_per_slot (default 8)."""
        c = self.cfg
        per_slot = max(1.0, float(c.get('exec_wrapper_cpu_per_slot', 8.0)))
        telem_cpu = {}
        tf = c.get('telemetry_statusfile')
        if tf:
            st = _read_json(tf, {}) or {}
            if st.get('ok', True) and time.time() - float(st.get('ts') or 0) <= 300:
                for k, v in (st.get('gpus') or {}).items():
                    if isinstance(v, dict) and v.get('cpu_n'):
                        try:
                            cn = float(v['cpu_n'])
                            if cn > 0:
                                telem_cpu[str(k)] = cn
                        except (TypeError, ValueError):
                            pass
        card_map = cards if isinstance(cards, dict) else self.cards()
        up_ids = [str(k) for k, v in card_map.items() if isinstance(v, dict) and v.get('state') == 'up']
        return sum(max(per_slot, telem_cpu.get(k, per_slot)) for k in up_ids)

    def cpu_cap(self, cards=None):
        """Reported CPU accounting cap. With cpu_auto on shared hosts, expand from base up to cpu_max using
        currently free cores (total - load1m - margin) and yield automatically as host load rises.
        When 1m load >= cpu_overload_mult * phys_cores (default 1.35), clamp cap to current job usage to shed new load.
        For exec_wrapper proxy hosts (remote VMs), never apply the proxy host's local load brake."""
        c = self.cfg
        ours = sum(max(float(j.get('cpu') or 1), float(j.get('cpu_cores') or 0)) for j in self.jobs.values())
        if c.get('exec_wrapper'):
            base = float(c.get('cpu') or 0)
            remote = self._remote_slot_cpu(cards=cards)
            per_slot = max(1.0, float(c.get('exec_wrapper_cpu_per_slot', 8.0)))
            return round(max(base, remote, ours, per_slot), 1)
        base = float(c.get('cpu', os.cpu_count() or 1))
        cap = base
        if c.get('cpu_auto'):
            try:
                total = float(os.cpu_count() or 1)
                free = total - os.getloadavg()[0] - float(c.get('cpu_margin', 4))
                cap = round(max(base, min(float(c.get('cpu_max', total)), ours + max(0.0, free))), 1)
            except OSError:
                cap = base
        load1m = getattr(self, 'host_load1m', None)
        mult = float(c.get('cpu_overload_mult', 1.35))
        phys = float((getattr(self, 'cpu_view', (None, None)) or (None, None))[1] or os.cpu_count() or 0)
        if load1m is not None and phys > 0 and mult > 0 and load1m >= phys * mult:
            nice_view = getattr(self, 'cpu_nice_view', None)
            nn_pct = rec_pct = None
            if isinstance(nice_view, (tuple, list)) and len(nice_view) >= 2:
                try:
                    nn_pct = float(nice_view[0]) if nice_view[0] is not None else None
                    rec_pct = float(nice_view[1]) if nice_view[1] is not None else None
                except (TypeError, ValueError):
                    nn_pct = rec_pct = None
            nn_max = float(c.get('cpu_overload_non_nice_max_pct', 50.0))
            rec_min = float(c.get('cpu_overload_reclaimable_min_pct', 30.0))
            iow_pct = (max(0.0, 100.0 - nn_pct - rec_pct)
                       if (nn_pct is not None and rec_pct is not None) else None)
            # Bypass 1-core lockdown when /proc/stat shows preemptible (nice + idle) CPU headroom
            # rather than genuine NI=0 CPU saturation or a D-state iowait storm.
            reclaimable_headroom = (
                rec_pct is not None and nn_pct is not None
                and (rec_pct >= rec_min or (nn_pct < nn_max and iow_pct is not None and iow_pct < 30.0))
            )
            if reclaimable_headroom:
                reclaimable_cores = round(phys * (rec_pct / 100.0), 1)
                card_map = cards if isinstance(cards, dict) else (self.cards() if hasattr(self, 'cards') else {})
                up_gpus = sum(1 for v in (card_map or {}).values()
                              if isinstance(v, dict) and v.get('state') == 'up')
                gpu_floor = float(c.get('cpu_overload_gpu_floor', 8.0)) * max(1, up_gpus) if up_gpus > 0 else 0.0
                cap = round(min(cap, max(ours, reclaimable_cores, gpu_floor)), 1)
            else:
                floor = float(c.get('cpu_overload_floor', 1.0))
                cap = round(min(cap, max(floor, ours)), 1)
        return cap

    def _read_key(self):
        with open(os.path.expanduser(self.cfg['key_file']), 'rb') as f:
            return f.read().strip()

    def sync(self, wait):
        with self.lock:
            events, acks, hb = list(self.outbox), sorted(self.acks), self.heartbeat()
        try:
            resp = self.client.call('POST', '/v1/poll', dict(host=self.host, hb=hb, events=events, acks=acks, wait=wait), timeout=wait + 20)
        except UnverifiedHub as e:
            if self.connected is not None:               # log once per episode, not on every retry
                _safe_log(dict(event='hub_unverified', error=str(e)))
            self.connected = None
            return False
        except Exception as e:  # noqa: BLE001 — offline: keep jobs running and buffer events in local outbox
            self.connected = False
            if getattr(e, 'code', None) == 401:          # `x-sched up` may have issued new keys while this agent was running
                try:
                    self.client.key = self._read_key()
                except OSError:
                    pass
            return False
        self.connected = True
        with self.lock:
            if isinstance(resp.get('policy_overrides'), dict):
                self.policy_ov = dict(resp['policy_overrides'])
            sent = {e['eid'] for e in events}
            self.outbox = [e for e in self.outbox if e['eid'] not in sent]
            self._persist_json(self.path('outbox.json'), self.outbox, label='outbox')
            self.acks -= set(acks)
            for cmd in resp.get('cmds', []):
                if cmd['id'] not in self.handled:
                    self.handled.add(cmd['id'])
                    try:
                        self.handle(cmd)
                    except Exception as e:  # noqa: BLE001
                        _safe_log(dict(event='cmd_error', cmd=cmd.get('cmd'), error=repr(e)[:300]))
                self.acks.add(cmd['id'])
        if resp.get('agent_sha') and resp['agent_sha'] != self.sha and self.cfg.get('auto_update', True):
            try:
                self.self_update(resp['agent_sha'])
            except OSError as e:
                self._disk_write_err = dict(ts=round(time.time(), 1), label='self_update', errno=getattr(e, 'errno', None), err=str(e)[:180])
                _safe_log(dict(event='self_update_error', errno=getattr(e, 'errno', None), error=str(e)[:200]))
        return True

    def handle(self, c):
        kind = c['cmd']
        if kind == 'run':
            if c['attempt'] in self.jobs or c['attempt'] in self.waiting:
                return
            if self.cfg.get('slot_mode') == 'reserve' and _job_gpu_list(c) and self.cfg.get('gpus_file'):
                booked = {str(k) for k in (_read_json(self.cfg['gpus_file'], {}) or {})}
                missing_g = [g for g in _job_gpu_list(c) if g not in booked]
                if missing_g:      # refuse to launch on unbooked GPU in reserve mode
                    self.emit('exit', attempt=c['attempt'], rc=None, reason=f"lost: gpu {','.join(missing_g)} not booked on this host")
                    return
            if '_dir' not in c and (c.get('workdir') or c.get('code_dir') or self._code_sig(c)):
                # Look at the job's directory and fetch code in a background thread so slow links and mounts do not stall heartbeats.
                self.stages['code:prep'] = 'pending'
                self.waiting[c['attempt']] = dict(c, wait_stage=['code:prep'])
                threading.Thread(target=self._prep_code, args=(c,), daemon=True).start()
                return
            miss = [f for f in c.get('needs_files') or [] if not os.path.exists(os.path.join(c.get('_dir') or self.work, f))]
            if miss:      # required files absent on host: return to hub as lost for re-dispatch without consuming retries
                self.acks.add(c['id']) if c.get('id') else None
                self.emit('exit', attempt=c['attempt'], rc=None, reason='lost: needs_files missing on host: ' + ','.join(miss[:3]))
                return
            if c.get('env'):      # resolve requested env tag; return to hub as lost if absent (never fall back to default XP_PY)
                py = self.env_python(c)
                if not py:
                    self.acks.add(c['id']) if c.get('id') else None
                    self.emit('exit', attempt=c['attempt'], rc=None, reason=f"lost: env {c['env']} missing on host")
                    return
                c['xp_py'] = py
            if any(self.stages.get(a) != 'ok' for a in c.get('wait_stage') or []):
                self.waiting[c['attempt']] = c
            else:
                self.launch(c)
        elif kind == 'yield':
            self.request_yield(c)
        elif kind in ('kill', 'drain'):
            j = self.jobs.get(c['attempt'])
            if j is None:
                if self.waiting.pop(c['attempt'], None):
                    self.emit('exit', attempt=c['attempt'], rc=None, reason='killed before start')
                return
            if kind == 'drain':
                j['draining'] = True
                ev = j.get('_drain')
                if ev:
                    ev.set()
            elif not j.get('term_at'):
                j.update(term_at=time.time(), stop_reason=c.get('reason', 'killed'))
                self._signal_job(j, signal.SIGTERM)
            self.save_job(j)
        elif kind == 'stage':
            self.stages[c['artifact']] = 'running'
            threading.Thread(target=self.stage, args=(c,), daemon=True).start()
        elif kind in ('acquire', 'release'):
            cmd = self.cfg.get(kind + '_cmd')
            if cmd:
                threading.Thread(target=lambda: self.emit('acquired' if kind == 'acquire' else 'released', index=c['index'],
                                 ok=subprocess.run(cmd.format(index=c['index']), shell=True, capture_output=True).returncode == 0),
                                 daemon=True).start()

    def monitor(self):
        # Two cadences: immediate wakeups (emit / job exit) do cheap reap + sync(0);
        # every sample_s runs full sampling, memory protection, and SIGKILL escalation.
        last_full, period = 0.0, float(self.cfg.get('sample_s', 5))
        looked, caps_ts = 0.0, 0.0                      # when it last looked for strays, and asked what the node can do
        while True:
            self.wake.clear()
            now = time.time()
            full = now - last_full >= period
            try:
                if full:
                    # Pre-scan /proc/<pid>/smaps_rollup outside self.lock so slow scans on mmap-heavy jobs never stall heartbeats.
                    with self.lock:
                        pids = [j['pid'] for j in self.jobs.values() if j.get('pid')]
                    try:
                        self._measured = measure_jobs(pids, self.proc)
                    except Exception:  # noqa: BLE001 — fall back to in-lock scan on failure
                        self._measured = None
                    now = time.time()
                with self.lock:
                    self.reap()
                    if full:
                        last_full = now
                        self.kill_after_grace(now)
                        self.sample(now)
                        self.memory_protect(now)
                        for j in self.jobs.values():
                            if not j.get('array'):
                                self.save_job(j)
                if full and now - looked > float(self.cfg.get('strays_s', 300)):
                    looked = now
                    with self.lock:
                        self.stop_strays(float(self.cfg.get('strays_min_age_s', 600)))
                        jobs = {j['pid']: (j.get('name', ''), j.get('line', '')) for j in self.jobs.values() if j.get('pid')}
                    self.update_stale_processes(jobs)
                if full and now - getattr(self, '_io_probe_ts', 0) > float(
                    (self.cfg.get('io_probe') or {}).get('interval_s', 30) if isinstance(self.cfg.get('io_probe'), dict) else self.cfg.get('io_probe_interval_s', 30)
                ):
                    self._io_probe_ts = now
                    self.run_io_probe(now)
                if full and now - caps_ts > float(self.cfg.get('caps_interval_s', 600)):
                    caps_ts = now
                    threading.Thread(target=self.detect_capabilities, daemon=True).start()
                if self.outbox:
                    self.sync(0)
            except Exception as e:  # noqa: BLE001 — sampling errors must not affect running jobs
                print(json.dumps(dict(event='monitor_error', error=repr(e)[:300])), flush=True)
            self.wake.wait(max(0.05, period - (time.time() - last_full)))

    def self_update(self, want):
        """Verify agent_sha from hub, atomically replace this script, and re-exec (running job sessions survive; deferred while array workers run)."""
        if any(j.get('array') for j in self.jobs.values()):
            return
        try:
            code = self.client.call('GET', '/v1/agent', raw=True)
        except Exception:  # noqa: BLE001
            return
        if hashlib.sha256(code).hexdigest() != want:
            return
        me = os.path.abspath(__file__)
        tmp = f'{me}.{os.getpid()}.new'      # several local agents may share this file
        with open(tmp, 'wb') as f:
            f.write(code)
        os.replace(tmp, me)
        with self.lock:
            for j in self.jobs.values():
                self.save_job(j)
        os.execv(sys.executable, [sys.executable, me, self.cfg_path])

    def main(self):
        import fcntl
        lock = open(self.path('agent.lock'), 'a+')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print('agent already running', flush=True)
            return
        try:                                             # `x-sched up` reads it: this agent looks for the Hub at another port too
            lock.truncate(0)
            lock.write(f'{os.getpid()}\n')
            lock.flush()
        except OSError:
            pass
        self._measured = {}     # skip PSS scan on initial tick so startup heartbeats are immediate; monitor fills it on first cycle
        self.sample(time.time())
        threading.Thread(target=self.monitor, daemon=True).start()
        threading.Thread(target=self.telemetry_loop, daemon=True).start()
        print(json.dumps(dict(event='agent_start', host=self.host, sha=self.sha[:12], adopted=sorted(self.jobs))), flush=True)
        # Reconnect with exponential backoff (retry_min_s -> retry_max_s), resetting on success.
        lo = backoff = self.cfg.get('retry_min_s', 1)
        while True:
            try:
                ok = self.sync(self.cfg.get('poll_wait_s', 25))
            except Exception as e:  # noqa: BLE001 — never crash the main loop on transient errors (including EDQUOT/ENOSPC)
                ok = False
                _safe_log(dict(event='sync_error', error=repr(e)[:240]))
            if ok:
                backoff = lo
            else:
                time.sleep(backoff)
                backoff = min(backoff * 2, self.cfg.get('retry_max_s', 10))
                now = _read_json(self.cfg_path)          # the tunnel to the Hub may use another port by now
                if isinstance(now, dict) and now.get('hub'):
                    self.client.hub = str(now['hub']).rstrip('/')


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] in ('-h', '--help'):
        print('usage: agent.py <agent.json>')
        raise SystemExit(0)
    if len(sys.argv) != 2:
        raise SystemExit('usage: agent.py agent.json')
    Agent(sys.argv[1]).main()
