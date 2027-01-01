"""What users do with jobs that they have submitted: cancel, retry, change them, copy their inputs, and hold or resume a family."""
from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import threading

from ..providers.colab import COLAB_POOL, COLAB_RELAY_POOL
from .hub_attempts import SENT_CODE
from .hub_http import task_doc
from .lifecycle import transition_task
from .schema import ALIVE, Artifact, TERMINAL, to_doc


class HubOpsMixin:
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
        waits = t.state == 'pending' and t.status.excluded       # some nodes are ruled out, and the user has fixed one of them
        if t.state not in ('failed', 'cancelled') and not (verify_failed or sync_missing or waits):
            raise ValueError(f'task {name} is {t.state}; retry requires failed, cancelled or outputs_missing')
        transition_task(t, 'pending', now=now, reason='retry', retry=True, allow_same=True)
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
        return dict(task=name, state='pending', **(dict(note=SENT_CODE) if t.hdr.get('code_sha') else {}))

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
        return task_doc(t) | {'script': None}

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
