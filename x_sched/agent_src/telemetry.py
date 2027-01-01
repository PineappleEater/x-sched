"""What the whole node uses: measured every second, and sent to the Hub for the dashboard."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time

from .files import _read_json, _read_text


def effective_available_gib():
    """Return (available, total) GiB: min of MemAvailable and cgroup headroom (limit - (current - inactive_file)); uses vm_stat on macOS."""
    if os.path.exists('/proc/meminfo'):
        mi = {l.split(':')[0]: int(l.split()[1]) for l in _read_text('/proc/meminfo').splitlines()}
        avail, total = mi.get('MemAvailable', 0) * 1024, mi.get('MemTotal', 0) * 1024
        try:
            mx = _read_text('/sys/fs/cgroup/memory.max').strip()
            if mx.isdigit():
                cur = int(_read_text('/sys/fs/cgroup/memory.current').strip() or 0)
                inactive = next((int(l.split()[1]) for l in _read_text('/sys/fs/cgroup/memory.stat').splitlines() if l.startswith('inactive_file ')), 0)
                avail, total = min(avail, max(0, int(mx) - (cur - inactive))), min(total, int(mx))
        except (OSError, ValueError):
            pass
        return avail / 2**30, total / 2**30
    total = int(subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True, text=True).stdout.strip())
    vm = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout
    page = int(vm.split('page size of')[1].split()[0]) if 'page size of' in vm else 4096
    pages = {l.split(':')[0].strip(): int(l.split(':')[1].strip().rstrip('.')) for l in vm.splitlines()[1:] if ':' in l}
    free = sum(pages.get(k, 0) for k in ('Pages free', 'Pages inactive', 'Pages speculative', 'Pages purgeable'))
    return free * page / 2**30, total / 2**30


def _log_telemetry_error(error, fails):
    """Print the 1st, the 10th and every 300th of the failures in a row."""
    if fails in (1, 10) or fails % 300 == 0:
        print(json.dumps(dict(event='telemetry_error', error=repr(error)[:200], fails=fails)), flush=True)


class GpuProcessWatch:
    """Asks in a thread of its own which processes use the GPUs: that can take seconds, and the sample loop runs every second."""

    def __init__(self, query, every_s, min_gap_s):
        self.query, self.every_s, self.min_gap_s = query, every_s, min_gap_s
        self.uuids, self.processes, self.ts = {}, {}, 0.0       # {uuid: index} to ask about, and the last answer and its time
        self.wake = threading.Event()
        self.last_used, self.last_job_ids, self.last_wake = {}, None, 0.0

    def run(self):
        while True:
            self.wake.clear()
            t1 = time.time()
            try:
                if self.uuids:
                    self.processes, self.ts = self.query(dict(self.uuids)), t1
            except Exception:  # noqa: BLE001
                pass
            elapsed = time.time() - t1
            if self.wake.is_set():
                time.sleep(max(0.0, self.min_gap_s - elapsed))
            else:
                self.wake.wait(max(1.0, self.every_s - elapsed))

    def latest(self, now, gpus, job_ids):
        """(processes, time of that answer). Asks for a new one at once if the jobs have changed, or the VRAM of a GPU by 256 MiB."""
        used = {str(g['i']): float(g.get('used') or 0) for g in gpus}
        vram_jumped = any(abs(used.get(k, 0.0) - self.last_used.get(k, 0.0)) >= 256.0 for k in set(used) | set(self.last_used))
        jobs_changed = self.last_job_ids is not None and job_ids != self.last_job_ids
        if (self.ts == 0.0 or vram_jumped or jobs_changed) and now - self.last_wake >= self.min_gap_s and self.uuids:
            self.last_wake = now
            self.wake.set()
        self.last_used, self.last_job_ids = used, job_ids
        return self.processes, self.ts


class TelemetrySender:
    """Posts the newest report to the Hub from a thread of its own; a report that a newer one has replaced is never sent."""

    def __init__(self, client, period_s):
        self.client, self.period_s = client, period_s
        self.body = None
        self.wake = threading.Event()

    def offer(self, body):
        self.body = body
        self.wake.set()

    def run(self):
        fails = 0
        while True:
            self.wake.wait(5)
            self.wake.clear()
            body = self.body
            if body is None:
                continue
            try:
                self.client.call('POST', '/v1/telemetry', body, timeout=10)
                fails = 0
            except Exception as e:  # noqa: BLE001 — telemetry errors must not affect scheduling or jobs
                fails += 1
                _log_telemetry_error(e, fails)
                time.sleep(min(30.0, self.period_s * fails) if fails >= 5 else 0)


def _configured_size(override, report):
    """What a node with `host_override` reports instead. The nodes of the live demo use it: they share one computer and pretend to be servers."""
    out, cores, jobs = {}, report['cpu_cores'], report['cpu_grant_by_job']
    if override.get('nproc'):
        cores = int(override['nproc'])
        out.update(cpu_cores=cores, nproc=cores)
    if override.get('emulate_cpu'):
        used = min(float(cores), sum(float(v or 0) for v in jobs.values()))
        out.update(cpu_own_cores=round(used, 1), cpu_busy_pct=round(min(96.0, 100.0 * (used + cores * 0.08) / max(1.0, float(cores))), 1))
    if override.get('mem_total_gb'):
        out['mem_total_gb'] = total = float(override['mem_total_gb'])
        if override.get('emulate_mem'):
            used = min(total * 0.82, round(total * 0.14 + len(jobs) * 14.0, 1))
            out.update(mem_own_gb=round(min(used, len(jobs) * 14.0), 1), mem_avail_gb=round(max(0.0, total - used), 1))
        else:
            out['mem_avail_gb'] = max(0.0, total - max(0.0, report['mem_total_gb'] - report['mem_avail_gb']))
    return out


class TelemetryMixin:
    def telemetry_loop(self):
        """Measure the node every tele_s seconds and send that to the Hub, with what was measured shortly before. Never returns."""
        period, gp_every = float(self.cfg.get('tele_s', 1)), float(self.cfg.get('gproc_s', 10))
        gp_min_gap = float(self.cfg.get('gproc_min_gap_s', 1.5))
        watch = GpuProcessWatch(self._gproc, gp_every, gp_min_gap)
        threading.Thread(target=watch.run, daemon=True).start()
        # Decouple sampling from HTTP posting so transient link stalls do not drop samples; include a 30s recent ring buffer for backfill.
        sender = TelemetrySender(self.client, period)
        threading.Thread(target=sender.run, daemon=True).start()
        before, recent, fails = (None, None), [], 0
        while True:
            t0 = time.time()
            try:
                gpus, uuids = self._gpu_basic()
                if uuids:
                    watch.uuids = uuids
                with self.lock:
                    job_ids = frozenset(self.jobs.keys())
                gp, gp_ts = watch.latest(t0, gpus, job_ids)
                counters = self._cpu_sample(), self._proc_stat_sample()
                busy = self._host_cpu_use(before, counters)
                before = counters
                body = self._telemetry_report(t0, gpus, gp, gp_ts, busy, counters[0][2])
                recent.append(dict(ts=t0, cpu=body['cpu_busy_pct'], g=[[g['i'], g['used'], g['util']] for g in gpus]))
                del recent[:-30]
                body['recent'] = list(recent)
                sender.offer(body)
                fails = 0
            except Exception as e:  # noqa: BLE001 — telemetry errors must not affect scheduling or jobs
                fails += 1
                _log_telemetry_error(e, fails)
            time.sleep(max(0.2, period - (time.time() - t0)) if fails < 5 else min(60, period * fails))

    def _cpu_sample(self):
        """Return (busy_s, total_s, cores); uses cgroup CPU quota when configured."""
        quota = None
        try:
            q, per = _read_text('/sys/fs/cgroup/cpu.max').split()[:2]
            quota = None if q == 'max' else int(q) / int(per)
        except (OSError, ValueError):
            pass
        if quota:
            us = next(int(l.split()[1]) for l in _read_text('/sys/fs/cgroup/cpu.stat').splitlines() if l.startswith('usage_usec'))
            return us / 1e6, time.time() * quota, quota
        if not os.path.exists('/proc/stat'):      # macOS: no /proc; report 0 busy time rather than failing telemetry
            return 0.0, time.time() * (os.cpu_count() or 1), float(os.cpu_count() or 1)
        v = list(map(int, _read_text('/proc/stat').split('\n', 1)[0].split()[1:]))
        hz = os.sysconf('SC_CLK_TCK')
        return (sum(v) - v[3] - v[4]) / hz, sum(v) / hz, float(os.cpu_count() or 1)

    def _proc_stat_sample(self):
        """Read host-wide /proc/stat CPU priority breakdown, or None when unavailable."""
        try:
            if not os.path.exists('/proc/stat'):
                return None
            with open('/proc/stat') as f:
                return self._parse_proc_stat_line(f.readline())
        except OSError:
            return None

    @staticmethod
    def _parse_proc_stat_line(line):
        """Parse Linux /proc/stat first line into (non_nice_ticks, reclaimable_ticks, total_ticks).
        Fields: cpu user nice system idle iowait irq softirq steal [guest guest_nice].
        Sum v[:8] because guest/guest_nice are already accounted in user/nice."""
        parts = (line or '').split()
        if len(parts) < 5 or parts[0] != 'cpu':
            return None
        try:
            v = [int(x) for x in parts[1:9]]
        except ValueError:
            return None
        total = sum(v)
        if total <= 0:
            return None
        nice = v[1]
        idle = v[3]
        iowait = v[4] if len(v) > 4 else 0
        non_nice = max(0, total - nice - idle - iowait)
        reclaimable = max(0, nice + idle)
        return non_nice, reclaimable, total

    def _host_cpu_use(self, before, now):
        """Percentage of CPU busy between two pairs of counters, None for the first. Also updates what the agent knows about the load of the host."""
        (prev, prev_ps), (cur, cur_ps) = before, now
        busy = None
        if prev and cur[1] > prev[1]:
            busy = round(100 * min(1.0, max(0.0, (cur[0] - prev[0]) / (cur[1] - prev[1]))), 1)
            self.cpu_view = (busy, cur[2])
        if prev_ps and cur_ps and cur_ps[2] > prev_ps[2]:
            dt = float(cur_ps[2] - prev_ps[2])
            nn_pct = round(100.0 * min(1.0, max(0.0, (cur_ps[0] - prev_ps[0]) / dt)), 1)
            rec_pct = round(100.0 * min(1.0, max(0.0, (cur_ps[1] - prev_ps[1]) / dt)), 1)
            self.cpu_nice_view = (nn_pct, rec_pct)
        try:
            self.host_load1m = round(os.getloadavg()[0], 2)
        except OSError:
            self.host_load1m = None
        return busy

    def _telemetry_report(self, t0, gpus, gproc, gproc_ts, busy, cores):
        """The body of POST /v1/telemetry, without 'recent'."""
        avail, total = effective_available_gib()
        disks = self._disk_space()
        with self.lock:
            names = [j['name'] for j in self.jobs.values()]
            cpu_by_job = {j['name']: j['cpu_cores'] for j in self.jobs.values() if j.get('cpu_cores') is not None}
            granted = {j['name']: j.get('cpu_granted') or j.get('cpu') for j in self.jobs.values()}
        progress = {}
        for n in names:
            pr = _read_json(self.path('progress', n + '.json'))
            if isinstance(pr, dict):
                progress[n] = pr
        report = dict(host=self.host, ts=t0, gpus=gpus, gproc=gproc, gproc_ts=gproc_ts, cpu_busy_pct=busy, cpu_cores=int(cores),
                      nproc=os.cpu_count() or 1, load1=self.host_load1m, mem_total_gb=total, mem_avail_gb=avail, disks=disks,
                      progress=progress, own_whole=bool(self.cfg.get('own_whole')),
                      cpu_own_cores=getattr(self, 'own_cpu_cores', None), mem_own_gb=getattr(self, 'own_mem_gib', None),
                      cpu_by_job=cpu_by_job, cpu_grant_by_job=granted)
        return {**report, **_configured_size(self.cfg.get('host_override') or {}, report)}

    def _disk_space(self):
        """Total and free space of disk_path and disk_paths; a path that cannot be read is left out."""
        disks = []
        for d in [self.cfg.get('disk_path')] + list(self.cfg.get('disk_paths') or []):
            if d:
                try:
                    u = shutil.disk_usage(os.path.expanduser(d))
                    disks.append(dict(path=d, total_gb=u.total / 2**30, free_gb=u.free / 2**30))
                except OSError:
                    pass
        return disks
