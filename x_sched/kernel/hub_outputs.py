"""The outputs of a job: measured where it ran, registered as `work:<job>` for the jobs after it, and copied home.

They are the paths in `# outputs=`, or else what the script passes to `--out...`. Only when the copy at home has the same SHA-256 does it count."""
from __future__ import annotations

import json
import os
import re
import time

from ..cluster import cluster_json
from . import script_paths
from .hub_inputs import DRIVE
from .runstats import DETERMINISTIC_ERRS, err_kind
from .workdir import placed

DETERMINISTIC_ACTIONS = {
    'dst_conflict': 'x-sched does not replace results. Move the old ones away and run `x-sched ctl portable sync JOB`, or let each job write to a directory of its own',
    'src_missing': 'The files are no longer where the job wrote them. Run the job again',
    'arg_too_long': 'Name the directories in `# outputs=`, and not all the files in them',
}

BACKFILL_EVERY_S = 60.0
BACKFILL_MAX = 40


class HubOutputsMixin:
    def line_home(self, line):
        lh = self.cfg.get('line_home') or {}
        if not line:
            return self.cfg.get('default_line_home') or lh.get('*')
        if line in lh:
            return lh[line]
        if '-' in line:
            pfx = line.split('-', 1)[0]
            if pfx in lh:
                return lh[pfx]
        return self.cfg.get('default_line_home') or lh.get('*')

    def output_paths_on(self, pool, rels):
        base = ''
        if pool and getattr(self, 'relay', None):
            try:
                base = self.relay.base(pool, 'work') or ''
            except Exception:  # noqa: BLE001
                base = ''
        clean = [r for r in (rels or ()) if r]
        paths = [os.path.join(base, r) for r in clean] if base else list(clean)
        if base and not ((getattr(self.relay, 'pools', None) or {}).get(pool) or {}).get('ssh'):      # on this machine, a link may lead to the project
            inside = os.path.join(os.path.realpath(base), '')
            paths = [p if (real := os.path.realpath(p)).startswith(inside) else real for p in paths]
        return base, paths

    def output_locations(self, t):
        """Return resolved landing pool, work_dir, concrete output paths and drive_archive info for xctl show."""
        hdr = t.hdr or {}
        sy = hdr.get('sync') or {}
        art = self.artifacts.get('work:' + t.id)
        rels = list((art.rels if art else None) or self.task_outputs(t) or [])
        done_host = getattr(self, 'done_host', {}).get(t.id)
        pool = sy.get('pool') or (self.out_pool(done_host) if done_host else None) or self.task_home(t)
        wdir = sy.get('work_dir') or ''
        paths = list(sy.get('paths') or [])
        if not paths and rels:
            wdir2, paths = self.output_paths_on(pool, rels)
            wdir = wdir or wdir2
        out = dict(state=sy.get('state') or ('none' if hdr.get('outputs_none') else ('done' if t.state == 'done' else t.state)),
                   pool=pool, host=done_host, work_dir=wdir, paths=paths)
        if hdr.get('drive_archive'):
            out['drive_archive'] = hdr['drive_archive']
        if hdr.get('partial_sync'):
            out['partial_sync'] = hdr['partial_sync']
        return out

    def home_pool(self, name):
        """The pool that `# home=` names by itself or by one of its nodes. None if it has no workspace."""
        name, pools = str(name or '').strip(), getattr(getattr(self, 'relay', None), 'pools', None) or {}
        alias = {**cluster_json.home_aliases(), **((self.cfg.get('relay') or {}).get('home_alias') or {})}      # Map shared data-only pools to a pool with a work dir
        for pool in ('pool:' + name.removeprefix('pool:'), getattr(self, 'pool_of', {}).get(name)):
            pool = alias.get(pool, pool)
            if pool and (not pools or (pools.get(pool) or {}).get('work')):
                return pool
        return None

    def unknown_home(self, name):
        """[name] if `# home=` names nothing that the Hub knows."""
        name = str(name or '').strip()
        return [name] if name and not self.home_pool(name) and 'pool:' + name.removeprefix('pool:') not in self.known_pools() else []

    def task_home(self, t):
        """The pool that gets a copy of the outputs: `# home=`, or the one for the line."""
        home = str(((t.hdr or {}).get('home')) or '').strip() if t is not None else ''
        return None if t is None else home and self.home_pool(home) or self.line_home(t.line)

    def task_outputs(self, t):
        """The paths that a task writes, relative to the workspace of a node."""
        if (t.hdr or {}).get('outputs_none') or (t.hdr or {}).get('workdir'):
            return []
        k = (t.id, len(t.script or ''))
        if k not in self._outs:
            decl = (t.hdr or {}).get('outputs')
            if decl is None:                  # Legacy tasks without stored hdr['outputs']: re-parse # outputs= from script header
                try:
                    from .schema import header
                    decl = header(t.script or '').get('outputs') or []
                except ValueError:
                    decl = []
            self._outs[k] = placed(t.hdr, script_paths.outputs_of(t.script, decl))
        return self._outs[k]

    def out_pool(self, host):
        """Return the pool holding a task's outputs (Colab outputs unpack onto colab_relay_pool)."""
        p = self.pool_of.get(host) if host else None
        return self.cfg.get('colab_relay_pool', 'pool:hub') if p in DRIVE else p

    def colab_outputs(self, tid):
        """Read outputs manifest collected by colab.py (~/.xkernel/colab/outputs/<task>.json) when `# outputs=` is omitted."""
        d = os.path.expanduser(self.cfg.get('colab_state', '~/.xkernel/colab'))
        try:
            with open(os.path.join(d, 'outputs', tid + '.json')) as f:
                outs = json.load(f).get('outputs') or []
        except (OSError, ValueError):
            return []
        return [r for r in (script_paths.norm(x) for x in outs) if r]

    def array_output_host(self, t):
        # A worker can report a successful item and then disconnect before reporting its own exit.
        workers = {row.get('worker') for row in self.items.get(t.id, ()) if row['state'] == 'done'}
        attempts = [self.attempts.get(worker) for worker in workers]
        if not attempts or any(a is None for a in attempts):
            return None
        hosts = {a.host for a in attempts}
        return min(hosts) if len({self.out_pool(host) for host in hosts}) == 1 else None

    def on_task_done(self, t, host, now, started_ts=None):
        outs = self.task_outputs(t)
        if not outs and self.pool_of.get(host) in DRIVE:      # Auto-collected Colab outputs
            outs = self.colab_outputs(t.id)
            if outs:
                t.hdr['outputs'] = outs
                self._outs = {k: v for k, v in self._outs.items() if k[0] != t.id}
                self.db.put_task(t)
                outs = self.task_outputs(t)
        gated = t.state == 'verifying_outputs'
        if not gated and (not outs or not (self.is_portable(t) or self.task_home(t))):
            return
        pool = self.out_pool(host) if host else self.task_home(t)
        if gated and (not outs or not pool or not self.relay.reachable(pool)):
            self.fail_output_verification(t, now, pool, 'missing paths or no reachable output pool')
            return
        if not pool or not self.relay.reachable(pool):
            t.hdr['sync'] = dict(state='unreachable', pool=pool)
            self.db.put_task(t)
            return
        starts = [x.started_ts for x in self.attempts.values() if x.task == t.id and x.started_ts]
        if started_ts:
            starts.append(started_ts)
        started_ts = min(starts) if starts else 0
        min_mtime = max(0, int(started_ts) - 5) if (started_ts and started_ts > 0 and self.pool_of.get(host) not in DRIVE) else 0
        t.hdr['sync'] = dict(state='measuring', pool=pool, ts=round(now))
        if gated:
            if not started_ts:
                self.fail_output_verification(t, now, pool, 'missing first attempt start time')
                return
            t.hdr['sync']['strict_after'] = started_ts
            t.hdr['sync']['verify_since'] = round(now)
        self.db.put_task(t)
        kw = dict(strict_after=started_ts) if gated else (dict(min_mtime=min_mtime) if min_mtime else {})
        self.request_measure('work:' + t.id, pool, outs, kind='work', task=t.id, now=now, **kw)

    def _annotate_done_attempt_reason(self, task_id, note, resolve_only=False):
        """Record pre-work_registered / post-rc0 verification failures onto the latest done attempt.reason."""
        a = max((x for x in self.attempts.values() if x.task == task_id and x.state == 'done'),
                key=lambda x: x.finished_ts or 0, default=None)
        if a is None:
            return
        if resolve_only:
            cur = str(a.reason or '')
            if cur.startswith(('pre_register_measure_retry(', 'post_register_sync_failed(')) and not cur.endswith(' -> ok'):
                a.reason = (cur + ' -> ok')[:240]
                self.db.put_attempt(a)
            return
        a.reason = str(note or '')[:240]
        self.db.put_attempt(a)

    def fail_output_verification(self, t, now, pool, detail, missing=None, stale=None):
        stale, missing = stale or [], missing or []
        reason = 'outputs_stale_only' if stale else 'outputs_missing'
        t.hdr['sync'] = dict(state='outputs_missing', reason=reason, pool=pool, detail=detail,
                             missing=missing, stale=stale, ts=round(now))
        self._annotate_done_attempt_reason(t.id, f'pre_register_failed({reason}): {detail}')
        self.finish_task(t, 'outputs_missing', now, reason=reason)
        self.log('outputs_missing', task=t.id, line=t.line, pool=pool, reason=reason, detail=detail)
        base = re.sub(r'-r\d+$', '', t.id)
        hint = (
            f' (check base task id {base})'
            if base != t.id and any(
                t.id not in p and re.search(r'(?:^|/)' + re.escape(base) + r'(?:/|$)', p)
                for p in self.task_outputs(t)
            )
            else ''
        )
        self.alert_line(t.line, f'[OUTPUTS_MISSING · {t.id}] {detail}{hint}. '
                        f'After fixing outputs run `xctl portable sync {t.id}`, or rerun with `xctl retry {t.id}`.',
                        where=pool or '', dedup=f'outputs_missing:{t.id}')

    def output_measure_passed(self, t, r, pool, now, expected_sha=None):
        expected, strict = t.hdr.get('expect_files', 0), bool(self.cfg.get('strict_outputs'))
        files = r.get('files', 0)
        if r.get('rc', 5) not in (0, 3, 4, 6) and not r.get('ok'):
            self._annotate_done_attempt_reason(t.id, f'pre_register_measure_retry(rc={r.get("rc")}): {r.get("err") or pool}')
            self.log('output_verification_retry', task=t.id, pool=pool, rc=r.get('rc'), err=r.get('err'))
            return False
        if not strict:
            expected_sha = None        # the files of this job were compared when they arrived at home, and others may write there too
        if r.get('ok') and files and (r['sha'] == expected_sha if expected_sha else files == expected if strict and expected else files >= expected):
            return True
        stale = list(r.get('stale') or r.get('rels') or []) if r.get('rc') == 6 else []
        missing = list(r.get('rels') or []) if r.get('rc') in (3, 4) else []
        if stale:
            detail = f"{pool} has {'files from before this job' if strict else 'no new file'} in {', '.join(stale)}"
        elif missing:
            detail = f"{pool} does not have {', '.join(missing)}"
        elif expected_sha and r.get('ok') and r['sha'] != expected_sha:
            detail = f'the files on {pool} have changed since they were copied'
        else:
            detail = f"{pool} has {files} new file{'s' * (files != 1)}, and there should be {'' if strict and expected else 'at least '}{expected or 1}"
        self.fail_output_verification(t, now, pool, detail, missing=missing, stale=stale)
        return False

    def on_task_failed_partial(self, t, host, now):
        """Salvage partial thin outputs from non-home pool on terminal failure via add-only copy without registering work:<task>."""
        outs = list(self.task_outputs(t))
        sp = str((t.hdr or {}).get('stream_predictions') or '').strip()
        if sp:
            for pre in ('$XP_WORK/', '${XP_WORK}/'):
                if sp.startswith(pre):
                    sp = sp[len(pre):]
                    break
            outs += [r for r in placed(t.hdr, filter(None, [script_paths.norm(sp)])) if r not in outs]
        home = self.task_home(t)
        pool = self.out_pool(host)
        if not outs or not home or not pool or pool == home or not self.relay.reachable(pool):
            return
        aid = 'work-partial:' + t.id
        if self.request_measure(aid, pool, outs, kind='work-partial', task=t.id, now=now, allow_partial=True):
            t.hdr['partial_sync'] = dict(state='measuring', pool=pool, home=home, ts=round(now))
            self.db.put_task(t)

    def queue_drive_archive(self, t, art, pool, now):
        if not self.relay.enabled or not self.relay.rc.get('drive_auto_archive_runs') or not art.rels:
            return False
        ln = re.sub(r'[^a-z0-9_-]+', '-', (t.line or 'other').lower()).strip('-') or 'other'
        hard_ex = (
            (hasattr(self, 'is_hard_excluded_artifact') and self.is_hard_excluded_artifact(art.id, art))
            or (hasattr(self, 'is_hard_excluded_task') and self.is_hard_excluded_task(t))
        )
        if hard_ex:
            return False
        no_priv = bool(hasattr(self, 'no_privacy_rules') and self.no_privacy_rules())
        excl = {str(x).lower() for x in (self.relay.rc.get('drive_exclude_restricted_lines') or ())}
        if not no_priv and art.privacy_tier == 'restricted' and ln in excl:
            return False
        prefix = (self.relay.rc.get('drive_prefix') or 'phd-data').strip('/')
        sub = 'runs' if (no_priv or art.privacy_tier != 'restricted') else 'sealed/runs'
        day = time.strftime('%Y-%m-%d', time.localtime(now))
        drive_dir = f'{prefix}/{ln}/{sub}/{day}/{t.id}'
        job = dict(kind='drive_push', key=('drive_push', art.id), aid=art.id, src=pool, dst='pool:drive',
                   root='work', rels=list(art.rels), sha=art.sha256, bytes=int(art.bytes or 0),
                   drive_dir=drive_dir, name=t.id, purpose='drive_archive', task=t.id,
                   meta=dict(task=t.id, line=ln, sha256=art.sha256, bytes=int(art.bytes or 0),
                             rels=list(art.rels), git_commit=(t.hdr or {}).get('git_commit', ''),
                             env=(t.hdr or {}).get('env', ''), ts=round(now)))
        if self.relay.submit(job):
            t.hdr['drive_archive'] = dict(state='archiving', src=pool, dest=drive_dir, ts=round(now))
            self.db.put_task(t)
            self.log('drive_archive_queued', task=t.id, src=pool, dest=drive_dir, bytes=art.bytes)
            return True
        return False

    def complete_output_sync(self, t, pool, sha, now, src=None):
        art = self.artifacts.get('work:' + t.id)
        wdir, opaths = self.output_paths_on(pool, (art.rels if art else None) or self.task_outputs(t))
        sync = dict(state='synced' if src else 'home', pool=pool, sha=sha, ts=round(now))
        if src:
            sync['src'] = src
        if wdir:
            sync['work_dir'] = wdir
        if opaths:
            sync['paths'] = opaths
        t.hdr['sync'] = sync
        self._annotate_done_attempt_reason(t.id, '', resolve_only=True)
        if t.state == 'verifying_outputs':
            self.finish_task(t, 'done', now, reason='outputs_verified')
            if art:
                self.queue_drive_archive(t, art, pool, now)
        else:
            self.db.put_task(t)

    def after_register(self, t, art, pool, now):
        gated = t.state == 'verifying_outputs'
        if not gated:
            self.queue_drive_archive(t, art, pool, now)
        home = self.task_home(t)
        if not home or home == pool:
            self.complete_output_sync(t, pool, art.sha256, now)
            return
        if gated and not self.relay.reachable(home):
            self.fail_output_verification(t, now, home, 'home output pool is unreachable')
            return
        hard_ex = (
            (hasattr(self, 'is_hard_excluded_artifact') and self.is_hard_excluded_artifact(art.id, art))
            or (hasattr(self, 'is_hard_excluded_task') and self.is_hard_excluded_task(t))
        )
        no_priv = bool(hasattr(self, 'no_privacy_rules') and self.no_privacy_rules()) and not hard_ex
        if not no_priv and (hard_ex or art.privacy_tier == 'restricted') and art.whitelist and home not in art.whitelist:
            if gated:
                self.fail_output_verification(t, now, home, 'output privacy policy prohibits transfer to home')
                return
            t.hdr['sync'] = dict(state='restricted', pool=pool)
            self.db.put_task(t)
            return
        sync_cap = float(self.relay.rc.get('max_sync_bytes', 5e9))
        if sync_cap > 0 and art.bytes > sync_cap:      # 0 or negative = uncapped
            if gated:
                self.fail_output_verification(t, now, home, f'output {art.bytes} bytes exceeds sync limit {sync_cap:g}')
                return
            t.hdr['sync'] = dict(state='too_big', pool=pool, bytes=art.bytes, ts=round(now))
            self.db.put_task(t)
            self.log('sync_too_big', task=t.id, bytes=art.bytes, pool=pool)
            return
        prev_sync = t.hdr.get('sync') or {}
        strict_after = prev_sync.get('strict_after') if gated else None
        verify_since = prev_sync.get('verify_since') if gated else None
        t.hdr['sync'] = dict(state='syncing', pool=home, src=pool, sha=art.sha256, ts=round(now))
        if strict_after:
            t.hdr['sync']['strict_after'] = strict_after
        if verify_since:
            t.hdr['sync']['verify_since'] = verify_since
        self.db.put_task(t)
        self.relay_copy(art.id, pool, home, now, purpose='sync', task=t.id)

    def _measure_in_flight(self, aid, pool):
        key = ('measure', pool)
        for d in (self.relay.pending, self.relay.running):
            j = d.get(key)
            if j and aid in (j.get('items') or {}):
                return True
        return False

    def sync_recover(self, now, stale_s=300.0, limit=20):
        """Requeue measuring/syncing/verifying_home tasks stalled longer than stale_s (e.g. after hub restart)."""
        n = 0
        # Prioritize cheap measurements (which unblock downstream tasks) ahead of home-sync copies
        order = sorted(self.tasks.values(), key=lambda t: (((t.hdr or {}).get('sync') or {}).get('state') != 'measuring'))
        for t in order:
            s = (t.hdr or {}).get('sync') or {}
            st, aid = s.get('state'), 'work:' + t.id
            if st not in ('measuring', 'syncing', 'verifying_home') or now - float(s.get('ts') or 0) < stale_s:
                continue
            if st == 'syncing':
                if self.relay.busy(('copy', aid, s.get('pool'))):
                    continue
                reps = self.replicas.get(aid) or {}
                src = s.get('src') if s.get('src') in reps else next(iter(sorted(p for p in reps if p != s.get('pool'))), None)
                if self.artifacts.get(aid) is None or not src:
                    continue
                t.hdr['sync'] = dict(s, ts=round(now))
                self.relay_copy(aid, src, s['pool'], now, purpose='sync', task=t.id)
            else:
                kind = 'work'
                if st == 'verifying_home':
                    aid, kind = 'verify-work:' + t.id, 'work-home-verify'
                if self._measure_in_flight(aid, s.get('pool')):
                    continue
                outs = self.task_outputs(t)
                kw = dict(strict_after=s['strict_after'], verify_mtime=s.get('verify_mtime', True)) if s.get('strict_after') else {}
                if not outs or not self.request_measure(aid, s.get('pool'), outs, kind=kind, task=t.id, now=now, **kw):
                    continue
                t.hdr['sync'] = dict(s, ts=round(now))
            self.db.put_task(t)
            n += 1
            if n >= limit:
                break
        if n:
            self.log('sync_recover', n=n)
        return n

    def sync_tick(self, now):
        """Retry cooled-down failed home syncs and periodically recover stale in-flight syncs."""
        if now - getattr(self, '_sync_recover_ts', 0.0) >= 60:
            self._sync_recover_ts = now
            try:
                self.sync_recover(now)
            except Exception:  # noqa: BLE001 -- recovery errors must not stall dispatch
                import traceback; traceback.print_exc()
        v_tmo = float(self.relay.rc.get('verify_timeout_s', 1200.0)) if getattr(self, 'relay', None) else 1200.0
        for t in self.tasks.values():
            s = (t.hdr or {}).get('sync') or {}
            if t.state == 'verifying_outputs' and v_tmo > 0:
                since = float(s.get('verify_since') or s.get('ts') or 0)
                if since > 0 and now - since >= v_tmo:
                    aid = 'work:' + t.id
                    in_flight = (
                        self.relay.busy(('copy', aid, s.get('pool')))
                        or self._measure_in_flight(aid, s.get('pool'))
                        or self._measure_in_flight('verify-work:' + t.id, s.get('pool'))
                    ) if getattr(self, 'relay', None) else False
                    if not in_flight or (now - since >= v_tmo * 2):
                        self.fail_output_verification(
                            t, now, s.get('pool') or self.task_home(t),
                            f"verifying_outputs timed out after {int(now - since)}s (last_state={s.get('state')}, err={str(s.get('err') or '')[:160]})",
                        )
                        continue
            if s.get('state') == 'sync_failed':
                if s.get('deterministic') or err_kind(s.get('err') or '') in DETERMINISTIC_ERRS:
                    if not s.get('deterministic'):
                        ek = err_kind(s.get('err') or '')
                        t.hdr['sync'] = dict(s, deterministic=True, err_kind=ek, action=DETERMINISTIC_ACTIONS.get(ek, ''))
                        self.db.put_task(t)
                    continue
                if now >= self.port_cool.get(('work:' + t.id, s.get('pool')), 0):
                    art = self.artifacts.get('work:' + t.id)
                    src = next(iter(sorted(p for p in self.replicas.get('work:' + t.id, {}) if p != s.get('pool'))), None)
                    if art and src:
                        t.hdr['sync'] = dict(s, state='syncing')
                        self.relay_copy(art.id, src, s['pool'], now, purpose='sync', task=t.id)

    def register_work(self, entries, now):
        """Batch-register work/work-static artifacts with precomputed sha/bytes/rels.
        Sealed entries are marked restricted and whitelisted to compute pools only (never pool:drive)."""
        from .schema import Artifact
        wlc_cfg = self.cfg.get('restricted_compute_pools')
        if wlc_cfg:
            WLC = [p for p in wlc_cfg if p and p != 'pool:drive']
        else:
            pools = set((self.cfg.get('pools') or {}).keys())
            pools.update(getattr(self, 'pool_of', {}).values())
            pools.update((self.cfg.get('pools_of_host') or {}).values())
            pools.add(self.cfg.get('colab_relay_pool', 'pool:hub'))
            pools.discard('pool:drive')
            WLC = sorted(p for p in pools if p)
        ok = []
        for e in entries:
            aid = e['aid']
            rels = [r for r in (e.get('rels') or []) if r]
            sealed = bool(e.get('sealed'))
            priv = 'restricted' if sealed else 'normal'
            wl = e.get('whitelist')
            if sealed and not wl:
                wl = WLC
            old = self.artifacts.get(aid)
            art = Artifact(aid, e.get('sha256') or '', int(e.get('bytes') or 0), priv, e.get('kind', 'work'),
                           wl if sealed else wl, rels=rels, root='work', ts=now,     # ts=now marks precomputed/verified sha for transfer checks
                           rep_sha=dict((old.rep_sha if old else {}) or {}))
            self.artifacts[aid] = art
            self.db.put_artifact(art)
            for r in (e.get('replicas') or []):
                pool, path = r['pool'], r.get('path', '$XP_WORK')
                art.rep_sha[pool] = art.sha256
                self.replicas.setdefault(aid, {})[pool] = path
                self.db.put_replica(aid, pool, path, now)
            self.log('work_registered', artifact=aid, sha=art.sha256[:16], bytes=art.bytes, sealed=sealed, via='register_work')
            ok.append(aid)
        self.dirty = True
        return ok

    def backfill(self, now, prefix='', force=False):
        """Backfill outputs of historical done tasks that lack a replica on their home pool.
        prefix may be a string or list of prefixes; force=True bypasses throttling and the per-round cap."""
        if not force:
            if now - getattr(self, 'backfill_ts', 0.0) < BACKFILL_EVERY_S:
                return 0
            self.backfill_ts = now
        n = 0
        for t in self.tasks.values():
            if not force and n >= BACKFILL_MAX:
                break
            if t.state != 'done':
                continue
            if prefix:
                ps = [prefix] if isinstance(prefix, str) else prefix
                if not any(t.id.startswith(p) for p in ps):
                    continue
            outs = self.task_outputs(t)
            if not outs:
                continue
            aid = 'work:' + t.id
            home = self.task_home(t)
            if not home or home in (self.replicas.get(aid) or {}):
                continue
            sync_meta = (t.hdr or {}).get('sync') or {}
            sync_st = sync_meta.get('state') or ''
            if sync_st in ('measuring', 'syncing'):
                continue
            if not force and sync_st in ('restricted', 'too_big', 'outputs_missing', 'synced_preserved_existing'):
                continue
            if sync_st == 'sync_failed' and (not force or sync_meta.get('deterministic') or err_kind(sync_meta.get('err') or '') in DETERMINISTIC_ERRS):
                continue
            host = self.done_host.get(t.id)
            pool = self.out_pool(host)
            if not pool or not self.relay.reachable(pool):
                continue
            art = self.artifacts.get(aid)
            if art and (self.replicas.get(aid) or {}):
                self.after_register(t, art, pool, now)          # Registered but not yet synced to home
            elif now >= self.port_cool.get(aid, 0):
                self.on_task_done(t, host, now)                 # Unregistered: measure on done_host and sync to home
            n += 1
        return n
