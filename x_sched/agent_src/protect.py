"""When to start no more jobs, and which job to stop before the node runs out of memory."""
from __future__ import annotations

import json
import os
import shutil
import signal
import time
from datetime import datetime, timedelta, timezone

from .files import _read_json
from .processes import group_alive
from .telemetry import effective_available_gib


class ProtectMixin:
    def cu_gate(self, idx):
        """Credit-balance floor for on-demand cloud GPUs (e.g. Colab): report acquirable only when
        balance - active session reserves - 1h for the new session >= floor; never acquire if balance is unreadable.
        Drops floor to 0 when an expiring credit tranche is within 14 days of its exhaust_lead_days cutoff."""
        c = self.cfg.get('cu_gate')
        if not c:
            return True
        st = _read_json(c['balance_file'], {}) or {}
        bal = st.get('balance_cu')
        if not isinstance(bal, (int, float)):
            return False
        cp = ((_read_json(c.get('policy_file', ''), {}) or {}).get('colab') or {})
        floor = float(cp.get('cu_floor', c.get('floor', 100)))
        lead_days = float(cp.get('exhaust_lead_days', 10.0))
        rates, now, seen = c.get('rates') or {}, time.time(), float(st.get('observed_ts') or 0)
        for tr in st.get('tranches') or ():
            try:
                if float(tr.get('remaining_cu') or 0) <= 1e-6:
                    continue
                exp_s = str(tr.get('expires_at') or '')
                if not exp_s:
                    continue
                dt = datetime.fromisoformat(exp_s.replace('Z', '+00:00'))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone(timedelta(hours=8)))
                if (dt.timestamp() - lead_days * 86400.0 - now) / 86400.0 <= 14.0:
                    floor = 0.0
                    break
            except (ValueError, TypeError):
                continue
        held = sum(float(rates.get(str(k), 10)) * ((now - max(float(v.get('started') or now), seen)) / 3600 + 1)
                   for k, v in (_read_json(c['sessions_file'], {}) or {}).items())
        return bal - held - float(rates.get(str(idx), 10)) >= floor

    def pause_reason(self):
        if os.path.exists(self.path('PAUSE')) or any(os.path.exists(os.path.expanduser(p)) for p in self.cfg.get('pause_files', [])):
            return 'pause_file'
        first = {self.cfg['disk_path']: self.cfg.get('disk_min_gb', 0)} if self.cfg.get('disk_path') else {}
        for path, least in {**first, **(self.cfg.get('extra_disk_floors') or {})}.items():
            full = os.path.expanduser(path)
            if not os.path.exists(full) and os.path.normpath(full) == getattr(self, 'work', ''):
                continue                                 # the workspace is made again when a job needs it
            try:
                free, least = shutil.disk_usage(full).free / 2**30, float(least)
            except OSError as e:
                return f'disk_err:{path} cannot be read: {e.strerror}'
            except (TypeError, ValueError):
                return f'disk_err:the limit for {path} is not a number: {least!r}'
            if free < least:
                return f'disk_low:{path} has {free:.1f} GiB free, and {least:g} GiB have to stay free'
        free, least = (self.memrow or {}).get('avail_gib', 1e9), self.cfg.get('mem_min_avail_gb') or 0
        if free < least:
            return f'mem_low:{free:.1f} GiB of memory are free, and {least:g} GiB have to stay free'
        if self.cfg.get('hot_c') and self.gs and (hottest := max(v['temp'] for v in self.gs.values())) >= self.cfg['hot_c']:
            return f"hot:a GPU has {hottest:g} °C, and the limit is {self.cfg['hot_c']:g} °C"
        storage = self.io_health or {}
        if storage.get('paused'):
            return f"slow_storage:{storage['path']} is on shared storage that is too slow at the moment ({storage['err'] or 'it was until now'})"
        return ''

    def paused(self):
        return bool(self.pause_reason())

    def kill_after_grace(self, now):
        """Kill the jobs that were asked to end 20 seconds ago and have not."""
        for j in self.jobs.values():
            if j.get('pid') and j.get('term_at') and not j.get('kill_at') and now - j['term_at'] >= 20 and group_alive(j['pid']):
                self._signal_job(j, signal.SIGKILL)
                j['kill_at'] = now

    def memory_protect(self, now):
        """When available host RAM falls below max(floor, floor_pct * total), terminate agent-owned job groups by (non-cold, CPU-first, filler-first, lowest PreemptCost, highest PSS)."""
        try:
            avail, total = effective_available_gib()
        except (OSError, ValueError, IndexError):
            return
        floor = max(float(self.cfg.get('mem_floor_gib', 16)), float(self.cfg.get('mem_floor_pct', 0.06)) * total)
        self.memrow = dict(avail_gib=round(avail, 1), total_gib=round(total, 1), floor_gib=round(floor, 1))
        if avail >= floor or now - self.oom_last < float(self.cfg.get('oom_gap_s', 30)):
            return
        cands = [j for j in self.jobs.values() if j.get('pid') and not j.get('term_at') and self.mem.get(j['pid'], 0) >= 0.5]
        if not cands:
            return
        # Protect cold-starting GPU jobs (e.g. model loading) while memory pressure is not yet critical (avail >= 0.7 * floor).
        cold_s = float(self.cfg.get('mem_cold_grace_s', 180.0))
        def _cold(j):
            is_gpu = j.get('gpu') is not None and j.get('gpu') != ''
            return is_gpu and avail >= 0.7 * floor and (now - float(j.get('t0') or 0.0)) < cold_s
        # Prefer terminating CPU-only jobs before GPU jobs during host memory pressure.
        cands.sort(key=lambda j: (_cold(j), j.get('gpu') is not None and j.get('gpu') != '', not j.get('filler'), self.preempt_cost(j, now), -self.mem.get(j['pid'], 0)))
        self.oom_last = now
        need, freed = floor - avail, 0.0                 # terminate enough jobs in one pass to cover the memory deficit
        for j in cands[:int(self.cfg.get('oom_batch_max', 1))]:
            if freed >= need:
                break
            freed += self.mem[j['pid']]
            j.update(term_at=now, oom=dict(pss_gib=round(self.mem[j['pid']], 2), avail_gib=round(avail, 2), floor_gib=round(floor, 2)))
            self._signal_job(j, signal.SIGTERM)
            self.save_job(j)
            self.emit('oom', attempt=j['attempt'], job=j['name'], **j['oom'])
            print(json.dumps(dict(ts=now, event='HOST_OOM_PREVENTED', job=j['name'], **j['oom'])), flush=True)
