"""What the agents send: heartbeats, the GPUs of their nodes, and how the attempts are doing."""
from __future__ import annotations

from . import elastic_yield
from .hub_calibration import CARD_UTIL_S
from .hub_policy import POLICY_HOST
from .schema import ALIVE, Slot


class HubUplinkMixin:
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
