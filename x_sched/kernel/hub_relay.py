"""Copies between pools, as the Hub sees them: it orders them from `relay.py`, and takes note of what came of them."""
from __future__ import annotations

import os
import re
import time

from .hub_inputs import ABSENT
from .hub_outputs import DETERMINISTIC_ACTIONS
from .runstats import DETERMINISTIC_ERRS, err_kind

_RED = re.compile(r'(^|/)(tests?|test[-_][^/]*|[^/]*[-_]tests?|holdout|held-?out|private|sealed[^/]*|keys?|secrets?)(/|$)', re.I)

RETRY_S = 600.0


class HubRelayMixin:
    def relay_deliver(self, job):
        """Enqueue a completed relay job onto the hub writer thread (or run inline in tests)."""
        if self.relay.inline:
            return self.on_relay(job)
        import threading
        self.q.put((self.on_relay, (job,), {}, threading.Event()))

    def on_relay(self, job):
        from .schema import Artifact
        now, res = time.time(), job.get('result') or {}
        if job['kind'] == 'measure':
            for it in job['items'].values():
                r = (res.get('items') or {}).get(it['aid']) or dict(ok=False, err=res.get('err', 'no result'))
                aid, pool = it['aid'], job['pool']
                t = self.tasks.get(it.get('task') or '')
                if it['kind'] == 'work-home-verify':
                    sync = t.hdr.get('sync') or {} if t is not None else {}
                    if (t is not None and t.state == 'verifying_outputs' and sync.get('state') == 'verifying_home'
                            and sync.get('pool') == pool and sync.get('strict_after') == it.get('strict_after')
                            and self.output_measure_passed(t, r, pool, now, expected_sha=sync.get('sha'))):
                        self.complete_output_sync(t, pool, r['sha'], now, src=sync.get('src'))
                    continue
                if t is not None and it['kind'] == 'work' and it.get('strict_after'):
                    sync = t.hdr.get('sync') or {}
                    if (t.state != 'verifying_outputs' or sync.get('state') != 'measuring'
                            or sync.get('pool') != pool or sync.get('strict_after') != it['strict_after']
                            or not self.output_measure_passed(t, r, pool, now)):
                        continue
                if not r.get('ok'):
                    absent = it['kind'] == 'work-static' and r.get('rc') in ABSENT                  # somebody may put it there any time
                    self.port_cool[aid] = now + (60 if absent else RETRY_S)
                    again = absent and (self.port_measure_err.get(aid) or {}).get('rc') == r['rc']
                    self.port_measure_err[aid] = dict(
                        pool=pool,
                        rc=r.get('rc'),
                        missing=list(r.get('rels') or []),
                        err=str(r.get('err') or res.get('err') or '')[:200],
                        ts=round(now),
                    )
                    if not again:
                        self.log('relay_measure_failed', artifact=aid, pool=pool, rc=r.get('rc'), missing=r.get('rels'), err=res.get('err'))
                    if t is not None and it.get('kind') == 'work-partial':
                        t.hdr['partial_sync'] = dict(state='none', pool=pool, ts=round(now))
                        self.db.put_task(t)
                    elif t is not None and t.hdr.get('sync', {}).get('state') == 'measuring':
                        is_stale = r.get('rc') == 6
                        miss_rels = [] if is_stale else list(r.get('rels') or [])
                        stale_rels = list(r.get('stale') or r.get('rels') or []) if is_stale else []
                        reason = 'outputs_stale_only' if is_stale else 'outputs_missing'
                        t.hdr['sync'] = dict(state='outputs_missing', reason=reason, pool=pool,
                                             missing=miss_rels, stale=stale_rels, ts=round(now))
                        self.db.put_task(t)
                        self._annotate_done_attempt_reason(
                            t.id,
                            f'pre_register_failed({reason}): {pool} {(stale_rels if is_stale else miss_rels)[:4]}',
                        )
                        self.log('outputs_missing', task=t.id, line=t.line, pool=pool, reason=reason, missing=miss_rels, stale=stale_rels)
                        if hasattr(self, 'alert_line'):
                            base_id = re.sub(r'-r\d+$', '', t.id)
                            r_hint = ''
                            if base_id != t.id and any(base_id in p and t.id not in p for p in self.task_outputs(t)):
                                r_hint = f' (suspected -rN resubmit mismatch: # outputs= references {base_id} while script uses $XP_JOB={t.id})'
                            detail = f'only stale pre-start files found in {stale_rels[:4]}' if is_stale else f'missing declared outputs {miss_rels[:4]}'
                            self.alert_line(
                                t.line,
                                f'[OUTPUTS_MISSING · {t.id}] task exited rc=0 on {pool} but {detail}{r_hint}; not synced to home.',
                                where=pool, dedup=f'outputs_missing:{t.id}',
                            )
                    continue
                if it['kind'] == 'work-static' and 0 < self.relay.max_static_bytes < r['bytes']:
                    self.port_cool[aid] = now + 6 * 3600
                    self.log('relay_static_too_big', artifact=aid, bytes=r['bytes'])
                    continue
                if it['kind'] == 'work-partial':
                    cap_b = int(self.relay.rc.get('max_partial_salvage_bytes', 512 * 1024 * 1024))
                    if r['bytes'] <= 0 or (cap_b > 0 and r['bytes'] > cap_b):
                        if t is not None:
                            t.hdr['partial_sync'] = dict(state='too_big' if r['bytes'] > 0 else 'none', bytes=r['bytes'], pool=pool, ts=round(now))
                            self.db.put_task(t)
                        continue
                old = self.artifacts.get(aid)
                hard_ex = (
                    (t is not None and hasattr(self, 'is_hard_excluded_task') and self.is_hard_excluded_task(t))
                    or (hasattr(self, 'is_hard_excluded_text') and (
                        self.is_hard_excluded_text(aid) or any(self.is_hard_excluded_text(x) for x in r['rels'])
                    ))
                )
                no_priv = bool(hasattr(self, 'no_privacy_rules') and self.no_privacy_rules()) and not hard_ex
                here = f"{(t and t.hdr or {}).get('place') or ''}/"
                named = bool(self.cfg.get('script_path_guard')) and any(_RED.search(x.removeprefix(here)) for x in r['rels'])
                priv = 'restricted' if hard_ex or (not no_priv and (named or (t and t.privacy_tier != 'normal'))) else 'normal'
                art = Artifact(aid, r['sha'], int(r['bytes']), priv, it['kind'], [pool] if priv != 'normal' else None,
                               rels=r['rels'], root='work', ts=now, rep_sha=dict((old.rep_sha if old else {}) or {}))
                art.rep_sha[pool] = r['sha']
                reps = self.replicas.setdefault(aid, {})
                for p in [p for p, s in art.rep_sha.items() if s != r['sha']]:      # Content changed: invalidate stale replicas without deleting files
                    art.rep_sha.pop(p, None)
                    reps.pop(p, None)
                    self.db.del_replica(aid, p)
                self.artifacts[aid] = art
                self.db.put_artifact(art)
                for k_df in [k for k, v in list(self.port_det_fail.items()) if k[0] == aid and v.get('sha') != r['sha']]:
                    self.port_det_fail.pop(k_df, None)
                reps[pool] = '$XP_WORK'
                self.db.put_replica(aid, pool, '$XP_WORK', now)
                self.port_measure_err.pop(aid, None)
                self.log('work_registered', artifact=aid, pool=pool, sha=r['sha'][:16], bytes=r['bytes'], files=r['files'])
                if t is not None and it['kind'] == 'work':
                    self.after_register(t, art, pool, now)
                elif t is not None and it['kind'] == 'work-partial':
                    home = self.task_home(t)
                    if home and home != pool and (no_priv or not (art.privacy_tier == 'restricted' and art.whitelist and home not in art.whitelist)):
                        t.hdr['partial_sync'] = dict(state='syncing', pool=home, src=pool, sha=art.sha256, bytes=art.bytes, files=r['files'], ts=round(now))
                        self.db.put_task(t)
                        self.relay_copy(art.id, pool, home, now, purpose='partial_sync', task=t.id)
        elif job['kind'] in ('copy', 'env', 'drive', 'drive_push'):
            aid, dst = job['aid'], job['dst']
            self.staging.pop((aid, dst), None)
            art, t = self.artifacts.get(aid), self.tasks.get(job.get('task') or '')
            if res.get('ok'):
                self.port_err.pop((aid, dst), None)
                self.port_det_fail.pop((aid, dst), None)
                path = '$XP_WORK' if job['kind'] == 'copy' and job.get('root') == 'work' else res.get('path') or res.get('base') or ''
                if job['kind'] == 'copy' and job.get('root') == 'data':
                    path = os.path.join(res.get('base') or '', job['rels'][0])
                self.replicas.setdefault(aid, {})[dst] = path
                self.db.put_replica(aid, dst, path, now)
                if art is not None and res.get('resealed'):
                    rs = res['resealed']
                    for p in [p for p, s in art.rep_sha.items() if s != res['sha'] and p not in (job.get('src'), dst)]:
                        art.rep_sha.pop(p, None)
                        self.replicas.get(aid, {}).pop(p, None)
                        self.db.del_replica(aid, p)
                    art.sha256, art.bytes = res['sha'], rs.get('bytes') or art.bytes
                    if job.get('src'):
                        art.rep_sha[job['src']] = res['sha']
                    self.log('work_resealed', artifact=aid, src=job.get('src'), dst=dst, old=(rs.get('old') or '')[:16],
                             sha=res['sha'][:16], bytes=art.bytes)
                if art is not None:
                    art.rep_sha[dst] = res.get('sha', '')
                    if job['kind'] == 'env' and not art.sha256:
                        art.sha256 = res.get('sha', '')
                    self.db.put_artifact(art)
                if job['kind'] != 'env' and res.get('secs') and (res.get('data_bytes') or (art and art.bytes)):
                    self.relay.observe_bw(job['src'], dst, res.get('data_bytes') or art.bytes, res['secs'] + 1e-3, route=res.get('route'))
                self.log('relay_done', artifact=aid, src=job.get('src'), dst=dst, purpose=job.get('purpose'),
                         sha=(res.get('sha') or '')[:16], skipped=res.get('skipped', False), secs=round(res.get('secs') or 0, 1),
                         route=res.get('route') or 'hub', fallback=(job.get('direct_fallback') or '')[:160])
                if t is not None and job.get('purpose') == 'sync':
                    if not t.hdr.get('_verify_outputs') or t.state != 'verifying_outputs':
                        if t.state == 'done':
                            self.complete_output_sync(t, dst, res.get('sha'), now, src=job['src'])
                    else:
                        sync = t.hdr.get('sync') or {}
                        if sync.get('state') == 'syncing' and sync.get('pool') == dst and sync.get('src') == job['src']:
                            # A copy matching the original source manifest inherits its freshness check.
                            # Without strict_outputs, the same result may have been there since an earlier job.
                            verify_mtime = bool(self.cfg.get('strict_outputs') and (res.get('skipped') or res.get('shared_same_dir') or res.get('resealed')))
                            t.hdr['sync'] = dict(sync, state='verifying_home', sha=res.get('sha'),
                                                 verify_mtime=verify_mtime, ts=round(now))
                            self.db.put_task(t)
                            self.request_measure('verify-work:' + t.id, dst, self.task_outputs(t),
                                                 kind='work-home-verify', task=t.id, now=now,
                                                 strict_after=sync['strict_after'], verify_mtime=verify_mtime)
                elif t is not None and job.get('purpose') == 'partial_sync':
                    t.hdr['partial_sync'] = dict(state='salvaged', pool=dst, src=job['src'], sha=res.get('sha'), ts=round(now))
                    self.db.put_task(t)
                elif t is not None and job.get('purpose') == 'drive_archive':
                    t.hdr['drive_archive'] = dict(state='archived', path=path, sha=res.get('sha'), ts=round(now))
                    self.db.put_task(t)
            else:
                err_s = res.get('err') or ''
                ek = err_kind(err_s)
                if ek in DETERMINISTIC_ERRS:
                    act = DETERMINISTIC_ACTIONS[ek].replace('JOB', job.get('task') or 'JOB')
                    self.port_det_fail[(aid, dst)] = dict(
                        err_kind=ek, err=err_s[:200], action=act,
                        sha=art.sha256 if art is not None else '', ts=round(now),
                    )
                    self.port_cool.pop(('fail', aid, dst), None)
                    self.port_cool.pop((aid, dst), None)
                    self.port_err[(aid, dst)] = f'[{ek}] {err_s[:140]}'
                    self.log('relay_failed', artifact=aid, src=job.get('src'), dst=dst, purpose=job.get('purpose'),
                             err=err_s[:300], err_kind=ek, deterministic=True, n=1)
                    self.alert(f"relay {aid} {job.get('src')}->{dst} deterministic failure [{ek}], retries stopped: {act}; error: {err_s[:120]}",
                               self.cfg.get('control_host', 'hub'))
                    if t is not None and job.get('purpose') == 'sync':
                        if t.state == 'verifying_outputs':
                            self.fail_output_verification(t, now, dst, f'{err_s[:400]}. {act}')
                        else:
                            t.hdr['sync'] = dict(state='sync_failed', deterministic=True, err_kind=ek, action=act,
                                                 pool=dst, src=job.get('src'), err=err_s[:200], n=1, ts=round(now))
                            self._annotate_done_attempt_reason(t.id, f'post_register_sync_failed({ek}): {err_s[:140]}')
                            self.db.put_task(t)
                    elif t is not None and job.get('purpose') == 'partial_sync':
                        t.hdr['partial_sync'] = dict(state='salvage_failed', deterministic=True, err_kind=ek, action=act,
                                                     pool=dst, src=job.get('src'), err=err_s[:200], n=1, ts=round(now))
                        self.db.put_task(t)
                    elif t is not None and job.get('purpose') == 'drive_archive':
                        t.hdr['drive_archive'] = dict(state='archive_failed', deterministic=True, err_kind=ek, action=act,
                                                      err=err_s[:200], n=1, ts=round(now))
                        self.db.put_task(t)
                else:
                    n = self.port_cool.get(('fail', aid, dst), 0) + 1
                    self.port_cool[('fail', aid, dst)] = n
                    self.port_cool[(aid, dst)] = now + min(RETRY_S * n, 6 * 3600)
                    self.port_err[(aid, dst)] = err_s[:160]
                    self.log('relay_failed', artifact=aid, src=job.get('src'), dst=dst, purpose=job.get('purpose'),
                             err=err_s[:300], err_kind=ek, deterministic=False, n=n)
                    if t is not None and job.get('purpose') == 'sync':
                        t.hdr['sync'] = dict(t.hdr.get('sync') or {}, state='sync_failed', deterministic=False, err_kind=ek,
                                             pool=dst, err=err_s[:200], n=n, ts=round(now))
                        self._annotate_done_attempt_reason(t.id, f'post_register_sync_failed({ek}): {err_s[:140]}')
                        self.db.put_task(t)
                    elif t is not None and job.get('purpose') == 'partial_sync':
                        t.hdr['partial_sync'] = dict(state='salvage_failed', deterministic=False, err_kind=ek,
                                                     pool=dst, err=err_s[:200], n=n, ts=round(now))
                        self.db.put_task(t)
                    elif t is not None and job.get('purpose') == 'drive_archive':
                        t.hdr['drive_archive'] = dict(state='archive_failed', deterministic=False, err_kind=ek,
                                                      err=err_s[:200], n=n, ts=round(now))
                        self.db.put_task(t)
                    if n == 3:
                        self.alert(f"relay {aid} {job.get('src')}->{dst} failed 3 consecutive times: {err_s[:160]}", self.cfg.get('control_host', 'hub'))
        self.dirty = True

    def relay_copy(self, aid, src, dst, now, purpose='stage', task=None, src_base=None, dst_base=None, delta=False, force=False):
        a = self.artifacts.get(aid)
        if a is None or (not force and now < self.port_cool.get((aid, dst), 0)):
            return False
        det = getattr(self, 'port_det_fail', {}).get((aid, dst))
        if det and not force and (not det.get('sha') or det.get('sha') == (a.sha256 or '')):
            return False
        if hasattr(self, 'pool_standby_off') and (self.pool_standby_off(src, now) or self.pool_standby_off(dst, now)):
            return False
        wl = set(a.whitelist or [])
        hard_ex = bool(hasattr(self, 'is_hard_excluded_artifact') and self.is_hard_excluded_artifact(aid, a))
        no_priv = bool(hasattr(self, 'no_privacy_rules') and self.no_privacy_rules()) and not hard_ex
        if hard_ex and (dst == 'pool:drive' or (wl and dst not in wl)):
            self.log('relay_refused', artifact=aid, dst=dst, why='hard_excluded')
            return False
        if not no_priv and (dst == 'pool:drive' or (a.privacy_tier == 'restricted' and wl and dst not in wl)):
            self.log('relay_refused', artifact=aid, dst=dst, why='restricted or drive')
            return False
        reps = self.replicas.get(aid) or {}
        if a.kind == 'env':
            host = next((h for h, p in sorted(self.pool_of.items()) if p == dst), '')
            job = dict(kind='env', key=('env', aid, dst), aid=aid, tag=aid[4:], dst=dst, src=self.cfg.get('colab_relay_pool', 'pool:hub'), host=host, purpose=purpose, task=task)
        elif src == 'pool:drive':
            path = reps.get(src, '')
            job = dict(kind='drive', key=('copy', aid, dst), aid=aid, src=src, dst=dst, path=path,
                       root=a.root or 'data', rels=list(a.rels or []),
                       name=path.partition('@')[2] or aid, purpose=purpose, task=task)
        elif a.kind in ('work', 'work-static', 'work-partial'):
            job = dict(kind='copy', key=('copy', aid, dst), aid=aid, src=src, dst=dst, root='work', rels=list(a.rels or []),
                       sha=a.sha256 if a.ts else '', purpose=purpose, task=task)
            if purpose in ('sync', 'partial_sync'):
                job.update(add_only=True, others_stay=not self.cfg.get('strict_outputs'))
            if src_base:
                job['src_base'] = src_base
            if delta:
                job['delta'] = True
        else:                                          # Small dataset: land the directory basename under destination $XP_DATA (or explicit dst_base)
            sp = (reps.get(src) or '').replace('$XP_DATA', self.relay.base(src, 'data') or '$XP_DATA')
            if not sp.startswith('/'):
                return False
            job = dict(kind='copy', key=('copy', aid, dst), aid=aid, src=src, dst=dst, root='data', rels=[os.path.basename(sp)],
                       src_base=os.path.dirname(sp), sha='', purpose=purpose, task=task)
            if dst_base and isinstance(dst_base, str) and dst_base.startswith('/') and '..' not in dst_base.split('/'):
                job['dst_base'] = os.path.normpath(dst_base)
            if delta:
                job['delta'] = True
        job['bytes'] = int(a.bytes or 0)               # Used for relay queue prioritization (small/urgent first)
        if job['kind'] == 'copy':
            job['no_drive'] = hard_ex or (not no_priv and a.privacy_tier == 'restricted')
            if purpose == 'sync':
                sync_task = self.tasks.get(task or '')
                if sync_task:
                    job['generation'] = (sync_task.hdr.get('sync') or {}).get('strict_after')
        if self.relay.submit(job):
            self.staging[(aid, dst)] = now
            self.log('relay_queued', artifact=aid, src=job.get('src'), dst=dst, purpose=purpose, kind=job['kind'])
            return True
        return False

    def relay_view(self):
        fmt = lambda j: dict(kind=j['kind'], artifact=j.get('aid') or f"{len(j.get('items') or {})} items", src=j.get('src') or j.get('pool'),
                             dst=j.get('dst') or j.get('pool'), purpose=j.get('purpose', ''), route=j.get('_route_kind') or 'hub')
        with self.relay.lock:
            return dict(running=[fmt(j) for j in self.relay.running.values()], pending=[fmt(j) for j in self.relay.pending.values()])
