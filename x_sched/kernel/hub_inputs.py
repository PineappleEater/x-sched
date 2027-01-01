"""The inputs of a job: which job or node has them, and what has to be copied before it can start.

What a job reads below `$XP_WORK` was written by another job (`work:<job>`), or lies in the workspace at home (`work-static:<line>:<path>`).
`env:<tag>` is an environment. A job waits until the pool that it is sent to has all of them."""
from __future__ import annotations

import os

from . import script_paths
from .workdir import placed

ABSENT = (3, 4)                 # results of `relay.manifest_script`: a file or the whole workspace is not there
NF_GATE_MAX_S = 3600.0

DRIVE = frozenset({'pool:drive'})


class HubInputsMixin:
    def uses_workspace(self, t):
        """True if the Hub or another job looks up files of this job in the workspace of a node."""
        h = t.hdr or {}
        return bool(self.is_portable(t) or h.get('outputs') or h.get('needs_files') or h.get('checkpoint_files')
                    or self.task_home(t) and self.task_outputs(t)
                    or any(self.declared_parent_outputs(self.tasks.get(p)) for p in t.after))

    def is_portable(self, t):
        h = t.hdr or {}
        return bool(h.get('env') or h.get('portable'))

    def producer_of(self, t, rel):
        """Find the task producing `rel`, checking direct parents first then all non-failed/cancelled tasks."""
        for pid in list(t.after):
            p = self.tasks.get(pid)
            if p and script_paths.under(rel, self.task_outputs(p)):
                return pid
        idx = getattr(self, '_prod_idx', None)
        if idx is None or self._prod_n != len(self.tasks):
            idx = {}
            for x in self.tasks.values():
                if x.state not in ('failed', 'cancelled'):
                    for o in self.task_outputs(x):
                        idx.setdefault(o, x.id)
            self._prod_idx, self._prod_n = idx, len(self.tasks)
        parts = rel.split('/')
        for i in range(len(parts), 0, -1):
            pid = idx.get('/'.join(parts[:i]))
            if pid and pid != t.id:
                return pid
        return None

    def env_tag(self, t):
        h = t.hdr or {}
        return h.get('env') or ''

    def env_reps(self, tag):
        """Return replicas for `env:<tag>`, merging registered env replicas with matching dataset tags."""
        reps = dict(self.replicas.get('env:' + tag) or {})
        for pool, path in (self.replicas.get(tag) or {}).items():
            reps.setdefault(pool, path)
        return reps

    def unbundled_needs_files(self, t):
        """Return `needs_files` not bundled in the code snapshot (`code_sha`), relative to the workspace of a node."""
        h = t.hdr or {}
        if h.get('nf_gate_expired'):
            return []
        raw_list = list(h.get('needs_files') or [])
        if not raw_list:
            return []
        outs = self.task_outputs(t)
        csha = str(h.get('code_sha') or '').strip()
        has_blob = bool(csha and hasattr(self, 'code_bytes') and self.code_bytes(csha) > 0)
        members = self.code_members(csha) if has_blob and hasattr(self, 'code_members') else frozenset()
        code_dirs = [c.rstrip('/') for c in (h.get('code') or []) if c]
        out = []
        for raw in raw_list:
            r = script_paths.norm(raw)
            if not r or script_paths.under(*placed(h, [r]), outs) or r in out:
                continue
            if has_blob:
                if r in members:
                    continue
            elif csha:
                if not script_paths.BLOB.search(r) and any(c == '.' or r == c or r.startswith(c + '/') for c in code_dirs):
                    continue
            out.append(r)
        return placed(h, out)

    def work_inputs(self, t):
        """Return [(artifact_id, kind, rels, producer)] for `$XP_WORK` inputs (`work:<p>` or `work-static:<line>:<rel>`)."""
        h = t.hdr or {}
        if h.get('workdir'):                  # Paths in its script are relative to its own directory, not to the workspace
            return []
        here = (h.get('place') or '') + '/'
        _all, refs = script_paths.inputs_of(t.script, [r.removeprefix(here) for r in self.task_outputs(t)], h.get('code') or [])
        refs = placed(h, [r for r in refs if not r.endswith(('.py', '.sh'))])  # Scripts travel via code snapshot / needs_files, not data staging
        for r in self.unbundled_needs_files(t):
            if r not in refs:
                refs.append(r)
        for pre, extra in (self.cfg.get('portable_extra_inputs') or {}).items():
            if t.id.startswith(pre):
                refs += [r for r in (script_paths.norm(x) for x in extra) if r and r not in refs]
        out, seen = [], set()
        dep = h.get('dep_prefer') == '1' or (h.get('pin_auto_dropped') or {}).get('dep_local') == '1'
        if dep:                                       # Legacy dep_local: treat all parent outputs as inputs even if not referenced via $XP_WORK
            for pid in t.after:
                p = self.tasks.get(pid)
                if p and self.task_outputs(p) and ('work:' + pid) not in seen:
                    seen.add('work:' + pid)
                    out.append(('work:' + pid, 'work', self.task_outputs(p), pid))
        if self._inherits_after_outputs(t):           # Principle A (artifact-locality): auto-inherit declared parent # outputs=
            for pid in t.after:
                p = self.tasks.get(pid)
                pouts = self.declared_parent_outputs(p)
                if pouts and ('work:' + pid) not in seen:
                    seen.add('work:' + pid)
                    out.append(('work:' + pid, 'work', pouts, pid))
        skip_static = str(h.get('pin_reason') or '').strip().lower().startswith('checkpoint_resume')
        for r in refs:
            pid = self.producer_of(t, r)
            if pid:
                if 'work:' + pid not in seen:
                    seen.add('work:' + pid)
                    out.append(('work:' + pid, 'work', self.task_outputs(self.tasks[pid]), pid))
            elif not skip_static:
                aid = f'work-static:{t.line}:{r}'
                if aid not in seen:
                    seen.add(aid)
                    out.append((aid, 'work-static', [r], None))
        return out

    def resolve_inputs(self, t, now):
        """Return (extra_artifact_ids, pool_restriction, block_reason) and queue measurement for unregistered inputs."""
        ids, restrict, notes = [], None, []
        tag = self.env_tag(t)
        if tag:
            reps = self.env_reps(tag)
            if not reps:
                return ids, None, f'env {tag} not built yet (no pool has this env; build with: xctl portable env-build {tag} --pool <pool>)'
            self.ensure_env_artifact(tag, reps)
            ids.append('env:' + tag)
            unsup = self.relay.env_unsupported_pools(tag, self.pool_of) if self.relay.enabled else set()
            if unsup:
                allowed = (set(self.pool_of.values()) | DRIVE) - unsup
                restrict = allowed if restrict is None else restrict & allowed
        unb_set = set(self.unbundled_needs_files(t))
        orig_pools = list(t.pools or ((t.hdr or {}).get('pin_softened') or {}).get('orig') or [])
        for aid, kind, rels, pid in self.work_inputs(t):
            if aid in self.artifacts and self.replicas.get(aid):
                ids.append(aid)
                continue
            from_nf = any(r in unb_set for r in rels)
            if kind == 'work':
                p = self.tasks.get(pid)
                if p is None or p.state != 'done':
                    pool = self.task_home(p) if p is not None else self.line_home(t.line)   # Upstream missing or unfinished: expect outputs at its home pool
                else:
                    pool = self.out_pool(self.done_host.get(pid)) or self.task_home(p)
                if pool and p is not None and p.state == 'done':
                    self.request_measure(aid, pool, rels, kind='work', task=pid, now=now)
            else:
                pool = (orig_pools[0] if (from_nf and len(orig_pools) == 1) else self.task_home(t)) or (orig_pools[0] if orig_pools else None)
                if pool:
                    self.request_measure(aid, pool, rels, kind='work-static', now=now)
            if not pool:
                return ids, None, f'cannot locate input {aid} (line {t.line} has no line_home configured)'
            if from_nf and self.relay.enabled:
                me = self.port_measure_err.get(aid)
                if me:
                    return ids, None, self._input_missing(me, me.get('pool') or pool, rels)
                return ids, None, f'needs_files input {aid} not yet registered in hub replicas; queued measurement on {pool}'
            notes.append(f'{aid} registering -> restricted to {pool}')
            restrict = {pool} if restrict is None else restrict & {pool}
        self.port_inputs[t.id] = dict(ids=list(ids), pending=notes)
        if restrict is not None and not restrict:
            return ids, None, 'unregistered inputs span multiple pools: ' + '; '.join(notes)
        return ids, restrict, ''

    def nf_gate_expired(self, t, now, why):
        h = t.hdr
        since = h.get('nf_gate_since')
        if not since:
            h['nf_gate_since'] = round(now)
            self.db.put_task(t)
            return False
        if now - float(since) < NF_GATE_MAX_S:
            return False
        if not h.get('nf_gate_expired'):
            h['nf_gate_expired'] = round(now)
            self.db.put_task(t)
            waited = round(now - float(since))
            self.log('needs_files_gate_timeout', task=t.id, waited_s=waited, why=str(why)[:200])
            self.alert(f"{t.id} needs_files readiness gate blocked for {waited // 60}m without registered replicas ({str(why)[:120]}); releasing for dispatch",
                       self.cfg.get('control_host', 'hub'))
        return True

    def nf_gate_clear(self, t):
        if (t.hdr or {}).get('nf_gate_since') and not t.hdr.get('nf_gate_expired'):
            t.hdr.pop('nf_gate_since', None)
            self.db.put_task(t)

    def code_gate_hold(self, t, csha, now):
        h = t.hdr
        since = h.get('code_gate_since')
        max_s = float(self.cfg.get('code_gate_max_s', NF_GATE_MAX_S))
        ctrl = self.cfg.get('control_host', 'hub')
        if not since:
            h['code_gate_since'] = round(now)
            self.db.put_task(t)
            return f'code snapshot {csha[:12]} not ready on hub'
        waited = round(now - float(since))
        if waited >= max_s and not h.get('code_gate_alerted'):
            h['code_gate_alerted'] = round(now)
            self.db.put_task(t)
            self.log('code_snapshot_gate_timeout', task=t.id, line=t.line, code_sha=csha[:16], waited_s=waited)
            msg = (f"{t.id} code snapshot {csha[:12]} missing on hub and all pools for >{max(1, waited // 60)}m; keeping task held "
                   f"(resubmit to re-upload the snapshot or cancel the task)")
            if hasattr(self, 'alert_line'):
                self.alert_line(t.line, msg, where=ctrl, dedup=f'code-gate-{t.id}')
            else:
                self.alert(f'[{t.line}] {msg}', ctrl)
        return f'code snapshot {csha[:12]} not ready on hub (waited {waited // 60}m)'

    def code_gate_clear(self, t):
        h = t.hdr or {}
        if h.get('code_gate_since') or h.get('code_gate_alerted'):
            h.pop('code_gate_since', None)
            h.pop('code_gate_alerted', None)
            self.db.put_task(t)

    def _inherits_after_outputs(self, t):
        h = t.hdr or {}
        if h.get('after_outputs_exempt'):
            return False
        v = str(h.get('inherit_after_outputs') or '').strip().lower()
        return v not in ('0', 'false', 'no', 'off')

    def declared_parent_outputs(self, p):
        """Return explicitly declared `# outputs=` or registered `work:<id>` artifact rels for a finished parent."""
        if p is None or (p.hdr or {}).get('outputs_none'):
            return []
        decl = (p.hdr or {}).get('outputs')
        if decl:
            rels = [r for r in (script_paths.norm(x) for x in decl) if r]
            if rels:
                return placed(p.hdr, rels)
        aid = 'work:' + p.id
        art = self.artifacts.get(aid)
        if art is not None and art.rels and self.replicas.get(aid):
            return list(art.rels)
        return []

    def inherit_after_outputs(self, t, parents, now):
        """Principle A (artifact-locality): when `--after` parents declare `# outputs=`,
        automatically inherit their output artifacts (relay-stageable `work:<p>`) or output pool locality."""
        if not parents or not self._inherits_after_outputs(t):
            return (), None, set()
        extra_ids, local_pools, prefer_pools, seen = [], set(), set(), set()
        for p in parents:
            if p is None or p.state != 'done':
                continue
            outs = self.declared_parent_outputs(p)
            if not outs:
                continue
            aid = 'work:' + p.id
            if aid in seen:
                continue
            seen.add(aid)
            if self.relay.enabled:
                reps = self.replicas.get(aid) or {}
                if aid in self.artifacts and reps:
                    extra_ids.append(aid)
                    prefer_pools.update(pl for pl in reps if pl not in DRIVE)
                    continue
                pool = self.out_pool(self.done_host.get(p.id)) or self.task_home(p)
                if pool:
                    self.request_measure(aid, pool, outs, kind='work', task=p.id, now=now)
                    local_pools.add(pool)
                    prefer_pools.add(pool)
            else:
                pool = self.out_pool(self.done_host.get(p.id)) or self.task_home(p)
                if pool:
                    local_pools.add(pool)
                    prefer_pools.add(pool)
        return tuple(extra_ids), (frozenset(local_pools) if local_pools else None), prefer_pools

    def _input_missing(self, me, pool, rels):
        """Say which input a job waits for, and where."""
        files, base = (me.get('missing') or rels)[:4], self.relay.base(pool, 'work')
        if me.get('rc') not in ABSENT or not base:
            return f"needs_files missing on {pool}: {', '.join(files)} (measure rc={me.get('rc')}; {me.get('err') or 'file not found'})"
        return f"needs_files missing on {pool}: {', '.join(os.path.join(base, f) for f in files)}. x-sched looks for this every minute"

    def resolve_needs_files(self, t, now):
        """For non-portable tasks, verify that unbundled needs_files have registered replicas before placement."""
        unb = self.unbundled_needs_files(t)
        if not unb or not self.relay.enabled:
            return (), None, ''
        ids, seen = [], set()
        orig_pools = list(t.pools or ((t.hdr or {}).get('pin_softened') or {}).get('orig') or [])
        for r in unb:
            pid = self.producer_of(t, r)
            if pid:
                aid, kind, rels = 'work:' + pid, 'work', self.task_outputs(self.tasks[pid])
            else:
                aid, kind, rels = f'work-static:{t.line}:{r}', 'work-static', [r]
            if aid in seen:
                continue
            seen.add(aid)
            if aid in self.artifacts and self.replicas.get(aid):
                ids.append(aid)
                continue
            if kind == 'work':
                p = self.tasks.get(pid)
                pool = (self.out_pool(self.done_host.get(pid)) or self.task_home(p)) if (p and p.state == 'done') else (self.task_home(p) if p else self.line_home(t.line))
                if pool and p is not None and p.state == 'done':
                    self.request_measure(aid, pool, rels, kind='work', task=pid, now=now)
            elif t.status.has('pools0'):          # some nodes do not have it: ask those that are left, or give up
                pool = None
            else:
                pool = (orig_pools[0] if len(orig_pools) == 1 else self.task_home(t)) or (orig_pools[0] if orig_pools else None)
                if pool:
                    self.request_measure(aid, pool, rels, kind='work-static', now=now)
            if not pool:                          # nobody knows where it is: each node looks for it when the job arrives
                continue
            me = self.port_measure_err.get(aid)
            if me:
                return tuple(ids), None, self._input_missing(me, me.get('pool') or pool, rels)
            return tuple(ids), None, f'needs_files {r} not yet registered; queued measurement on {pool}'
        return tuple(ids), None, ''

    def env_path(self, t, s):
        """Return the env directory path readable by slot `s` (agent uses `<path>/bin/python`), or '' for `$XP_DATA/<tag>`."""
        tag = self.env_tag(t)
        if not tag:
            return ''
        reps = self.env_reps(tag)
        return next((reps[p] for p in [s.pool] + list(self.pools_of.get(s.host, [])) if p in reps), '')

    def ensure_env_artifact(self, tag, reps):
        from .schema import Artifact
        aid = 'env:' + tag
        a = self.artifacts.get(aid)
        if a is None:
            a = self.artifacts[aid] = Artifact(aid, kind='env', bytes=int(self.relay.env_bytes), root='env')
            self.db.put_artifact(a)
        cur = self.replicas.setdefault(aid, {})
        for pool, path in reps.items():
            if pool not in cur:
                cur[pool] = path                      # Mirror dataset-tag entry in memory

    def request_measure(self, aid, pool, rels, kind, now, task=None, allow_partial=False, min_mtime=0,
                        strict_after=0, verify_mtime=True):
        if now < self.port_cool.get(aid, 0) or not self.relay.reachable(pool) or (hasattr(self, 'pool_standby_off') and self.pool_standby_off(pool, now)):
            return False
        item = dict(aid=aid, rels=list(rels), root='work', kind=kind, task=task, allow_partial=bool(allow_partial))
        if min_mtime and int(min_mtime) > 0:
            item['min_mtime'] = int(min_mtime)
        if strict_after:
            item['strict_after'] = strict_after
            item['verify_mtime'] = verify_mtime
            item['every_file'] = bool(self.cfg.get('strict_outputs'))
        return self.relay.submit(dict(kind='measure', pool=pool, items=[item]))

    def stageable(self, aid, a):
        """Return whether the solver may plan staging for artifact `aid`."""
        if not self.relay.enabled:
            return True                       # Without relay enabled, fall back to allow_stage agent-side pulls
        hard_ex = bool(hasattr(self, 'is_hard_excluded_artifact') and self.is_hard_excluded_artifact(aid, a))
        no_priv = bool(hasattr(self, 'no_privacy_rules') and self.no_privacy_rules()) and not hard_ex
        if hard_ex or (not no_priv and a.privacy_tier == 'restricted'):        # Restricted/hard-excluded artifacts stay within whitelist pools, never on Drive
            wl = set(a.whitelist or [])
            return bool(wl) and not (wl <= DRIVE)
        if a.kind in ('work', 'work-static'):
            return bool(a.rels)
        if a.kind == 'env':                   # Automatic env builds require relay.env_auto_build
            return bool(self.relay.rc.get('env_auto_build')) and self.relay.env_buildable(aid[4:])
        if not self.relay.rc.get('stage_datasets'):
            return False
        has_drive = any(p in DRIVE for p in (self.replicas.get(aid) or {}))
        cap = self.relay.max_dataset_bytes
        return (a.bytes > 0 or has_drive) and (cap <= 0 or a.bytes <= cap)

    def deps_ready(self, deps, pool, host):
        near = set(self.pools_of.get(host, [pool])) | {pool}
        if pool in DRIVE:                 # Colab work/work-static inputs are packaged from colab_relay_pool
            near.add(self.cfg.get('colab_relay_pool', 'pool:hub'))
        return all(near & set(self.replicas.get(x) or {}) for x in deps)
