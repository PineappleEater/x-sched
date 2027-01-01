"""An attempt has ended: the job is done, starts again, or has failed. Nodes that cannot run it are ruled out."""
from __future__ import annotations

import dataclasses
import re
import traceback

from . import elastic_yield, solver, workdir
from .lifecycle import transition_task
from .schema import ALIVE, TERMINAL
from .solver_plugins import task_kind

_CRED_FAIL_RE = re.compile(
    r'\.secrets|secret|credential|api[_ -]?key|deepseek\.env|openai\.env|missing.*key|no such file.*\.env|key not found',
    re.I,
)
# The agent found that the node lacks memory, a module, or a file of the project. For a missing command, the exit code says so.
_NODE_LACKS = ('GPU_OOM', 'CO_LOCATION_OOM', 'HOST_OOM', 'IMPORT_ERR', 'CODE_MISSING_FILE')
_NO_COMMAND = (126, 127)
EARLY_S = 600.0                     # A job that stops this early has hardly written anything worth keeping
_KILLED = (-1, 137, 143)            # vanished, for example because the node restarted; SIGKILL; SIGTERM
DOOM_AFTER_S = 3600.0     # Fail ready tasks blocked purely by static config issues after 60 min
DOOM_STATIC = ('pool ', 'missing capability', 'Colab only', 'Colab requires', 'needed artifact has no replica anywhere')
GPU_OOM_MAX = 2           # Max automatic VRAM escalations on genuine GPU OOM
CO_LOC_OOM_MAX = 3        # Co-location GPU OOM free re-schedule cap (keeps original VRAM quota, avoids congested slot)
STATIC_LOST_PREFIXES = ('lost: code snapshot unsafe path', 'lost: code snapshot sha256 mismatch')
SENT_CODE = 'On other nodes than the one it was submitted from, it runs the code as it was sent. To run a changed version, submit the job again.'


class HubAttemptsMixin:
    """A job runs once, unless whoever submitted it allows more runs with `# max_retries=`.

    By the time it fails, a job may have written checkpoints and results, and another run from the start would replace them. There are
    two exceptions: a job that did not get far because its node lacks something, and one that continues where it was."""

    def oom_free(self, a):
        """Do not consume retries on HOST_OOM protection kills up to 3 times per task (cap avoids infinite loops)."""
        if 'HOST_OOM' not in (a.reason or ''):
            return False
        return sum(1 for x in self.attempts.values() if x.task == a.task and 'HOST_OOM' in (x.reason or '')) <= 3

    @staticmethod
    def _continues(t, a):
        """Whether a job that runs once goes on after this attempt: it is made to be stopped and started again, and did not fail by itself."""
        return t.max_retries <= 0 and (t.resumable or t.filler) and (a.state == 'lost' or a.rc in _KILLED or 'OOM' in (a.reason or '')[:40])

    def _had_its_run(self, t, a, now):
        if t.max_retries > 0 or not a.started_ts or a.state == 'preempted' or self._continues(t, a):
            return False
        lacks = (a.reason or '').startswith(_NODE_LACKS) or a.rc in _NO_COMMAND
        return not (lacks and (a.finished_ts or now) - a.started_ts < EARLY_S)

    def item_used_a_try(self, t, a):
        """Whether the item that a worker had in hand counts as tried when the worker ends."""
        if a.state == 'preempted' or self._continues(t, a):
            return False
        return t.max_retries <= 0 or a.state != 'lost' and not self.oom_free(a)

    def _queue_again(self, t, now, reason):
        transition_task(t, 'pending', now=now, reason=reason, allow_same=True)
        self.db.put_task(t)
        self.dirty = True

    def run_again_or_give_up(self, t, a, now, is_api, stage_fail):
        """Decide how a job goes on whose attempt did not succeed."""
        if is_api and a.state != 'preempted':        # Each run may cost money, so each one counts
            if a.started_ts:
                t.tries += 1
            else:
                t.status.api_dispatches = max(0, int(t.status.api_dispatches or 0) - 1)
            if t.tries > t.max_retries:
                self.log('API_RETRY_CAP_EXCEEDED', task=t.id, tries=t.tries, max_retries=t.max_retries,
                         state=a.state, reason=(a.reason or '')[:160])
                return self._give_up(t, a.host, now, 'api_retry_cap_exceeded')
        # An early non-zero exit (excluding HOST_OOM) indicates host/env incompatibility: exclude host and re-queue.
        quick = a.state == 'failed' and 'HOST_OOM' not in a.reason and not self._continues(t, a) and a.started_ts and (a.finished_ts or now) - a.started_ts < (
            self.cfg.get('quick_fail_s', 120) if t.max_retries > 0 else EARLY_S)
        if stage_fail and a.state == 'failed':
            # Transient Colab stage/env errors (rc 76/79): re-queue without consuming retries; family backoff diverts to local hosts.
            return self._queue_again(t, now, 'colab_stage_fail')
        if self._had_its_run(t, a, now):
            return self._give_up(t, a.host, now, 'ran_once')
        if a.state == 'failed' and a.reason.startswith(('GPU_OOM', 'CO_LOCATION_OOM')) and self.gpu_oom_escalate(t, a, now):
            return None
        # Global hard cap on failed/lost attempts (excludes preemptions; reset by op_retry) to stop infinite retry storms.
        if a.state in ('failed', 'lost') and not self.oom_free(a):
            bad_n = int(t.status.bad_attempts or 0) + 1
            t.status.bad_attempts = bad_n
            cap = int(self.cfg.get('max_total_attempts', max(12, (t.max_retries + 1) * 4)))
            if bad_n >= cap:
                self.log('ATTEMPT_CAP_EXCEEDED', task=t.id, bad_attempts=bad_n, cap=cap, reason=(a.reason or '')[:160])
                return self._give_up(t, a.host, now, 'attempt_cap_exceeded')
        ps_info = t.status.pin_softened
        if (a.state == 'failed' and t.pools is None and isinstance(ps_info, dict)
                and ps_info.get('orig') and self.pool_of.get(a.host) not in ps_info['orig']
                and (_CRED_FAIL_RE.search(a.reason or '')
                     or (quick and (is_api or 'sealed_data' in (ps_info.get('tokens') or []))))):
            orig_pools = list(ps_info['orig'])
            t.pools = orig_pools
            t.status.pin_restored = dict(orig=orig_pools, failed_host=a.host, reason=(a.reason or '')[:160], ts=round(now))
            t.status.clear_field('pin_softened')
            self.log('PIN_SOFTEN_RESTORED', task=t.id, orig=orig_pools, failed_host=a.host, reason=(a.reason or '')[:160])
            return self._queue_again(t, now, 'pin_soften_restored')
        if quick:
            if self.exclude_host(t, a.host, 'quick fail ' + a.reason, now, fail_if_none=False):
                return self._queue_again(t, now, 'quick_fail_requeue')
            if a.rc in _NO_COMMAND:                  # This host will not find it next time either
                t.tries = t.max_retries
        if a.state == 'failed' and not self.oom_free(a) and not is_api and not self._continues(t, a):
            t.tries += 1
        if t.tries > t.max_retries:
            return self._give_up(t, a.host, now, 'retries_exhausted')
        return self._queue_again(t, now, f'requeue:{a.state}')

    def doom_tick(self, now):
        """Fail ready tasks blocked by static config errors on every host for >= DOOM_AFTER_S (skips temporarily offline known pools)."""
        if self.snap is None:
            return
        known_pools = set(self.pool_of.values())
        for t in list(self.tasks.values()):
            if t.state != 'pending' or (t.hdr or {}).get('sync_wait'):
                continue
            ps = [self.tasks.get(p) for p in t.after]
            if any(p is not None and p.state != 'done' for p in ps):
                continue
            ready_ts = max([t.submit_ts or now] + [(p.finished_ts or 0) for p in ps if p is not None])
            if now - ready_ts < DOOM_AFTER_S:
                continue
            if t.pools is not None and set(t.pools) & known_pools and not any(
                    self.hosts.get(h) for h, p in self.pool_of.items() if p in t.pools):
                continue                                  # All hosts in pinned pool are currently offline; wait for reconnect
            ex = solver.explain(self.snap, t.id, now)
            rows = ex.get('hosts') or []
            if not rows or not all(str(r.get('reason') or '').startswith(DOOM_STATIC) for r in rows):
                continue
            rs = sorted({str(r['reason'])[:120] for r in rows})
            t.hdr['doomed'] = rs
            self.finish_task(t, 'failed', now)
            self.log('DOOMED', task=t.id, line=t.line, waited_min=round((now - ready_ts) / 60), reasons=rs)
            self.alert(f"[{t.line}] {t.id} waited {(now - ready_ts) / 60:.0f} min while blocked by static config on all hosts; marked failed: "
                       + '; '.join(rs)[:300] + ". Fix task header (pools/caps/artifact registration) then run xctl retry.", self.cfg.get('control_host', 'hub'))

    def _detect_co_location_oom(self, t, a, now, card, peak, quota_need):
        """Detect shared-card co-location OOM (peer job or foreign process) to prevent false 1.5x VRAM escalation."""
        rsn = a.reason or ''
        if 'CO_LOCATION_OOM' in rsn:
            return True, 'agent_co_location'
        if re.search(r'(?:[0-9.]+\s*(?:GiB|MiB)\s+(?:is\s+)?allowed)', rsn, re.I):
            return False, ''
        old = float(t.req.vram)
        obs = max(float(peak or 0.0), float(quota_need or 0.0))
        if old <= 0 or obs >= 0.85 * old:
            return False, ''
        a0 = a.started_ts or a.dispatched_ts or 0.0
        a1 = a.finished_ts or now
        peers = [
            o.task for o in self.attempts.values()
            if o.id != a.id and o.slot == a.slot
            and (o.started_ts or o.dispatched_ts or 0.0) <= a1
            and (o.finished_ts is None or o.finished_ts >= a0)
        ]
        if peers:
            return True, f'peer_on_slot={peers[0]}'
        m_free = re.search(r'of which\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)\s+is\s+free', rsn, re.I)
        if m_free:
            free_gib = float(m_free.group(1)) / (1024.0 if m_free.group(2).lower() == 'mib' else 1.0)
            m_tot = re.search(r'total capacity of\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)', rsn, re.I)
            ctot = (float(m_tot.group(1)) / (1024.0 if m_tot.group(2).lower() == 'mib' else 1.0)) if m_tot else float(card or 0.0)
            other_gib = max(0.0, ctot - obs - free_gib) if ctot > 0 else 0.0
            if free_gib < 4.0 and ctot > 0 and other_gib >= max(4.0, 0.20 * ctot):
                return True, f'other_vram={other_gib:.1f}G,free={free_gib:.1f}G'
        return False, ''

    def gpu_oom_escalate(self, t, a, now):
        """Auto-escalate VRAM on genuine GPU OOM (up to GPU_OOM_MAX times, without consuming retries).
        Co-location OOM (peer job or external process exhausting card memory well below declared VRAM)
        is re-queued at the original VRAM request on another slot without 1.5x inflation."""
        if t.req.vram <= 0:
            return False
        sl = self.slots.get(a.slot)
        card = float(sl.vram) if sl else 0.0
        peak = float((a.receipt or {}).get('vram_peak_gib') or 0)
        m_q = re.search(r'(?:OOM_QUOTA|CO_LOCATION_OOM)\(\s*([0-9.]+)\s*G\s*/', a.reason or '')
        quota_need = float(m_q.group(1)) if m_q else 0.0
        old = float(t.req.vram)
        is_coloc, coloc_why = self._detect_co_location_oom(t, a, now, card, peak, quota_need)
        if is_coloc:
            cn = int(t.hdr.get('co_loc_oom_n', 0))
            if cn >= CO_LOC_OOM_MAX:
                return False
            obs = max(peak, quota_need)
            prev_reason = a.reason or ''
            if 'CO_LOCATION_OOM' not in prev_reason:
                a.reason = f'CO_LOCATION_OOM (used {obs:g}G/{old:g}G, {coloc_why}; {prev_reason})'
                self.db.put_attempt(a)
            t.status.co_loc_oom_n = cn + 1
            if t.status.co_loc_oom is None:
                t.status.co_loc_oom = []
            t.status.co_loc_oom.append(dict(host=a.host, slot=a.slot, card=card, req=old, peak=obs, why=coloc_why, ts=round(now)))
            av = dict(t.status.co_loc_avoid_slots or {})
            av[a.slot] = round(now + 600.0)
            t.status.co_loc_avoid_slots = av
            transition_task(t, 'pending', now=now, reason='co_location_oom', allow_same=True)
            self.db.put_task(t)
            self.dirty = True
            self.log('GPU_CO_LOCATION_OOM', task=t.id, host=a.host, slot=a.slot, card=card, req=old, peak=obs,
                     why=coloc_why, n=cn + 1)
            self.alert(
                f"[{t.line}] {t.id} CO_LOCATION_OOM on {a.slot} (used {obs:g}G/{old:g}G, {coloc_why}); "
                f"re-queued at original {old:g} GiB onto another slot ({cn + 1}/{CO_LOC_OOM_MAX}, no inflation)",
                self.cfg.get('control_host', 'hub'),
            )
            return True
        n = int(t.hdr.get('gpu_oom_n', 0))
        if n >= GPU_OOM_MAX:
            return False
        new = max(old * 1.5, peak * 1.2, quota_need * 1.15, old + 4.0)
        full_card = bool(card and old >= 0.85 * card)
        if full_card:
            new = max(new, card + 1.0)
        excluded = set((t.hdr or {}).get('excluded') or ())
        eligible = [
            float(x.vram) for x in self.slots.values()
            if x.index is not None and x.vram > 0
            and (t.pools is None or x.pool in t.pools)
            and x.host not in excluded
        ]
        biggest = max(eligible) if eligible else 0.0
        phys_oom = 'OOM_PHYSICAL' in (a.reason or '')
        exceeds = (
            not biggest
            or old >= 0.95 * biggest
            or (peak > 0 and peak >= 0.92 * biggest)
            or (full_card and new > biggest)
            or (phys_oom and card > 0 and biggest <= card + 0.5)
        )
        if exceeds:
            want = round(new, 1)
            prev_reason = a.reason or ''
            a.reason = f"OOM_EXCEEDS_POOL_MAX ({f'need {want:g}G > pool max' if want > biggest else 'no GPU has more than'} {biggest:g}G; {prev_reason})"
            self.db.put_attempt(a)
            t.hdr['oom_exceeds_pool_max'] = dict(
                host=a.host, slot=a.slot,
                pools=list(t.pools) if t.pools is not None else None,
                old=old, want=want, pool_max=biggest, peak=peak, ts=round(now),
            )
            self.finish_task(t, 'failed', now)
            self.log('GPU_OOM_EXCEEDS_POOL_MAX', task=t.id, host=a.host, slot=a.slot,
                     pools=t.pools, req=old, want=want, biggest=biggest)
            pools_s = ','.join(t.pools) if t.pools else 'all'
            self.alert(
                f"[{t.line}] {t.id} OOM on {a.slot} ({card:g} GiB), and no GPU has more than {biggest:g} GiB for a job "
                f"(pools={pools_s}); marked failed (OOM_EXCEEDS_POOL_MAX): "
                f"{prev_reason[:90]}", self.cfg.get('control_host', 'hub')
            )
            return True
        new = round(min(new, biggest), 1)
        t.req = dataclasses.replace(t.req, vram=new)
        t.status.gpu_oom_n = n + 1
        if t.status.gpu_oom is None:
            t.status.gpu_oom = []
        t.status.gpu_oom.append(dict(host=a.host, slot=a.slot, card=card, old=old, new=new, peak=peak, ts=round(now)))
        transition_task(t, 'pending', now=now, reason='gpu_oom_escalate', allow_same=True)
        self.db.put_task(t)
        sib_bumped = 0
        if t.family:
            src_csha = (t.hdr or {}).get('code_sha') or ''
            src_gcom = (t.hdr or {}).get('git_commit') or ''
            for sib in self.tasks.values():
                if (sib.id != t.id and sib.state == 'pending' and sib.family == t.family
                        and sib.line == t.line and 0 < sib.req.vram < new):
                    sib_csha = (sib.hdr or {}).get('code_sha') or ''
                    sib_gcom = (sib.hdr or {}).get('git_commit') or ''
                    if (src_csha and sib_csha and src_csha != sib_csha) or (src_gcom and sib_gcom and src_gcom != sib_gcom):
                        continue
                    sib_excl = set((sib.hdr or {}).get('excluded') or ())
                    sib_elig = [
                        float(x.vram) for x in self.slots.values()
                        if x.index is not None and x.vram > 0
                        and (sib.pools is None or x.pool in sib.pools)
                        and x.host not in sib_excl
                    ]
                    if sib_elig and max(sib_elig) >= new:
                        sib_old = float(sib.req.vram)
                        sib.req = dataclasses.replace(sib.req, vram=new)
                        sib.hdr['gpu_oom_sibling_from'] = dict(task=t.id, old=sib_old, new=new, ts=round(now))
                        self.db.put_task(sib)
                        sib_bumped += 1
        self.dirty = True
        self.log('GPU_OOM_ESCALATE', task=t.id, host=a.host, slot=a.slot, card=card, old=old, new=new,
                 n=n + 1, sib_bumped=sib_bumped, line=a.reason[:120])
        sib_note = f", and raised {sib_bumped} pending sibling shard(s)" if sib_bumped else ""
        self.alert(f"[{t.line}] {t.id} hit GPU OOM on {a.slot} ({card:g} GiB card); escalated VRAM {old:g}->{new:g} GiB and re-queued{sib_note} "
                   f"({n + 1}/{GPU_OOM_MAX}, free retry): {a.reason[9:90]}", self.cfg.get('control_host', 'hub'))
        return True

    def end_attempt(self, a, rc, now, reason, *, proof=None):
        if a.state not in ALIVE:
            return
        t = self.tasks.get(a.task)
        requested = a.draining and a.reason.startswith('elastic_yield:')
        yielded = requested and rc == 85 and t and t.state == 'running' and elastic_yield.confirmed(t, a, proof)
        rejected = False
        if yielded:
            t.hdr['_elastic_resume'] = dict(proof, gpu=a.gpu)
            a.ckpt_ts = proof['stamp'][3] / 1e9
            reason = 'elastic yield'
        elif t and elastic_yield.eligible(t) and rc != 0 and not a.stopping:
            # A fast failure or a lost exit must never trigger a cold restart.
            rejected = requested or rc == 85 or reason.startswith('elastic checkpoint rejected')
            if rejected and not reason.startswith('elastic checkpoint rejected'):
                reason = 'elastic checkpoint unconfirmed: ' + (reason or f'rc={rc}')
        a.finished_ts, a.rc, a.reason = now, rc, reason or ('' if rc == 0 else f'rc={rc}')
        is_host_oom = 'HOST_OOM' in (a.reason or '')
        if is_host_oom:
            a.receipt = dict(a.receipt or {}, failure_class='infra')
        preempted = yielded or (a.stopping and not is_host_oom)
        a.state = 'preempted' if preempted else 'lost' if reason.startswith('lost') else 'done' if rc == 0 else 'failed'
        self.gp_stamp(a)
        self.db.put_attempt(a)
        self.log('exit', attempt=a.id, host=a.host, rc=rc, state=a.state, reason=a.reason)
        if t and not a.array:
            other_live = [x.id for x in self.attempts.values() if x.task == t.id and x.id != a.id and x.state in ALIVE]
            if other_live:
                self.log('STALE_ATTEMPT_EXIT_IGNORED', task=t.id, attempt=a.id, other_live=other_live)
                if t.state == 'pending':
                    transition_task(t, 'running', now=now, reason='stale_attempt_heal')
                    self.db.put_task(t)
                return
            try:
                cur_seq = int(str(a.id).rsplit('~', 1)[1]) if '~' in str(a.id) else 0
            except ValueError:
                cur_seq = 0
            min_seq = int((t.hdr or {}).get('_min_attempt_seq') or 0)
            if cur_seq and min_seq and cur_seq < min_seq:
                self.log('STALE_ATTEMPT_EPOCH_IGNORED', task=t.id, attempt=a.id, cur_seq=cur_seq, min_seq=min_seq)
                return
        if rejected:
            if t.state == 'running':
                self.finish_task(t, 'failed', now, reason='elastic_checkpoint_unconfirmed')
            return
        stage_fail = self.colab_stage_result(t, a, now)
        self.colab_auto_failed(t, a, now)
        if a.state == 'failed' and not stage_fail and not is_host_oom and not a.reason.startswith(('GPU_OOM', 'CO_LOCATION_OOM')):
            self.family_breaker(t, a, now)
        elif a.state == 'done':
            self.family_autoresume(t, a, now)
        if a.state == 'lost':
            self.log('lost', attempt=a.id, host=a.host)
            if t and t.state not in (*TERMINAL, 'verifying_outputs') and a.reason.startswith(STATIC_LOST_PREFIXES):
                # Static archive errors (unsafe path / sha mismatch) are host-independent; fail immediately
                self.finish_task(t, 'failed', now, reason='static_lost')
                return
            if a.reason.startswith('lost: needs_files missing on host: '):
                for _mf in a.reason.split(':', 2)[-1].strip().split(','):
                    _mf = _mf.strip()
                    if _mf:
                        self.host_missing_files[(a.host, *workdir.placed(t and t.hdr, [_mf]))] = now + 300
            if t and a.reason.startswith(('lost: needs_files missing', 'lost: env ', 'lost: code snapshot', 'lost: workdir missing', 'lost: cannot start')) and t.state not in (*TERMINAL, 'verifying_outputs'):
                if not self.exclude_host(t, a.host, a.reason, now):
                    return
        self.fam_add(a, now)
        if not t or t.state in TERMINAL:
            return
        if t.state == 'verifying_outputs' and a.state != 'done':
            # Never revert a task already verifying outputs back to pending due to a stale attempt exit
            self.log('STALE_ATTEMPT_IGNORED_VERIFYING', task=t.id, attempt=a.id, state=a.state, reason=a.reason)
            return
        if a.array:
            for i, it in enumerate(self.items.get(t.id, [])):
                if it['state'] == 'leased' and it['worker'] == a.id:
                    it['tries'] += self.item_used_a_try(t, a)
                    it.update(worker=None, state='failed' if it['tries'] > t.max_retries else 'todo')
                    self.db.put_item(t.id, i, it)
            self.check_array(t, now)
        elif a.state == 'done':
            self.finish_successful_task(t, a.host, now, started_ts=a.started_ts)
        elif a.state == 'failed' and self.breaker.hopeless(t, a):
            self._give_up(t, a.host, now, 'family_hold')
        else:
            self.run_again_or_give_up(t, a, now, task_kind(t) == 'api', stage_fail)
        self.dirty = True

    def _give_up(self, t, host, now, reason):
        """End a job that has failed for good, and bring home what it has written so far."""
        self.finish_task(t, 'failed', now, reason=reason)
        try:
            self.on_task_failed_partial(t, host, now)
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    def finish_successful_task(self, t, host, now, started_ts=None):
        self.done_host[t.id] = host
        if not t.items:
            rc0_n = int(t.status.rc0_attempts or 0) + 1
            t.status.rc0_attempts = rc0_n
            if rc0_n >= 2:
                t.status.repeat_rc0_stopped = dict(count=rc0_n, host=host, ts=round(now))
                self.log('REPEAT_RC0_GUARD', task=t.id, rc0_attempts=rc0_n, host=host, state=t.state)
                msg = (f'[REPEAT_RC0_GUARD: {t.id}] task has already exited rc=0 {rc0_n} times; '
                       f'stopped further dispatches to prevent duplicate runs/overwrites (state={t.state}); '
                       f'check output verification and archival status.')
                if hasattr(self, 'alert'):
                    self.alert(msg, host)
                if hasattr(self, 'alert_line') and t.line and t.line != 'scheduler':
                    self.alert_line(t.line, msg, where=host, dedup=f'repeat-rc0:{t.id}')
        if t.hdr.get('_verify_outputs'):
            transition_task(t, 'verifying_outputs', now=now, reason='verify_outputs', allow_same=True)
            self.db.put_task(t)
            self.dirty = True
        else:
            self.finish_task(t, 'done', now, reason='attempt_done')
        try:
            self.on_task_done(t, host, now, started_ts=started_ts)
        except Exception as exc:
            if t.state == 'verifying_outputs':
                self.fail_output_verification(t, now, self.out_pool(host), str(exc))
            else:
                traceback.print_exc()

    def finish_task(self, t, state, now, reason=''):
        transition_task(t, state, now=now, reason=reason or f'finish:{state}')
        for i, it in enumerate(self.items.get(t.id, [])):
            if state == 'cancelled' and it['state'] in ('todo', 'leased'):
                it['state'] = 'cancelled'
                self.db.put_item(t.id, i, it)
        self.db.put_task(t)
        self.log('task_' + state, task=t.id)
        self.dirty = True

    def could_hold(self, t, host):
        """Whether a node has enough GPUs for a job, each with enough memory. A node that the Hub has not heard of yet may."""
        mine = [s for s in self.slots.values() if s.host == host]
        if t.req.vram <= 0 or not mine and host not in self.hosts:
            return True
        return sum(s.index is not None and max(s.vram, s.cap) >= t.req.vram for s in mine) >= t.req.gpus

    def pool_viable(self, t, pool):
        for h, p in self.pool_of.items():
            if p != pool or (h == 'colab' and 'colab' not in (t.requires_cap or []) and t.id not in self.colab_auto) or not self.could_hold(t, h):
                continue
            near = set(self.pools_of.get(h, [p]))
            if all(a not in self.artifacts or near & set(self.replicas.get(a, {})) for a in t.artifacts_in):
                return True
        return False

    def look_for_inputs_again(self, t):
        """Forget which nodes lack a file in `# needs_files=`: whoever submits or retries the job may have put it there."""
        for f in workdir.placed(t.hdr, t.hdr.get('needs_files') or []):
            self.host_missing_files = {k: v for k, v in self.host_missing_files.items() if k[1] != f}
            for seen in (self.port_cool, self.port_measure_err):
                seen.pop(f'work-static:{t.line}:{f}', None)

    def node_left(self, t):
        """Whether a node that has not been ruled out could hold the job, now or later."""
        return any(self.could_hold(t, h) for h, p in self.pool_of.items() if t.pools is None or p in t.pools)

    def exclude_host(self, t, host, reason, now, fail_if_none=True):
        bad = self.pool_of.get(host, 'pool:' + host)
        left = sorted(set(t.pools if t.pools is not None else self.pool_of.values()) - {bad})
        if not fail_if_none and not any(self.pool_viable(t, p) for p in left):
            return False
        if not t.status.has('pools0'):
            t.status.set_field('pools0', t.pools)
        if t.status.excluded is None:
            t.status.excluded = {}
        t.status.excluded[host] = reason[:600]           # cut short, a reason can say the opposite
        t.pools = left
        self.db.put_task(t)
        self.log('exclude_host', task=t.id, host=host, pool=bad, reason=reason[:600], left=left)
        if not any(self.pool_viable(t, p) for p in left):
            self.log('no_viable_pool', task=t.id, excluded=t.status.excluded)
            self.finish_task(t, 'failed', now, reason='no_viable_pool')
            return False
        self.dirty = True
        return True
