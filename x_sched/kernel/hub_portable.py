"""Jobs that do not depend on the node that they were meant for, because their code, inputs and environment can be copied.

With a rollout (`/v1/portable`), waiting jobs lose pins that were only there because of their data. The old values stay in
`hdr['pin_auto_dropped']`, and a revert restores them. Also here: registering files by hand, and the answers to "what does it wait for?"."""
from __future__ import annotations

import json
import os
import re
import time

from . import relay as R, script_paths
from .lifecycle import transition_task

LEGACY_RETIRED = 'data_local_only'
HW_TOKENS = ('hw_timing_fairness', 'vram_physical_min', 'vllm_whole_card', 'debug_single_host', 'checkpoint_resume',
             'sealed_data', 'huge_data')
_ABS = re.compile(r'(?<![\w$}.~-])/(data|storage|home|root|mnt|nfs|opt|srv|scratch|Users|media|public|share|workspace)(/|\b)')
MIGRATE_EVERY_S = 60.0


class HubPortableMixin:
    def portable_init(self, p):
        self.relay = R.Relay(self.cfg, deliver=self.relay_deliver, xk_dir=os.path.dirname(os.path.abspath(__file__)))
        self.port_path = p(self.cfg.get('portable_state', os.path.join(os.path.dirname(p(self.cfg.get('db', 'xkernel.db'))), 'portable.json')))
        try:
            with open(self.port_path) as f:
                self.port = json.load(f)
        except (OSError, ValueError):
            self.port = {}
        self.port.setdefault('rollout', self.cfg.get('portable_rollout', []))
        self.port_ts, self.port_block, self.port_cool, self.port_err, self.port_det_fail, self._outs = 0.0, {}, {}, {}, {}, {}
        self.port_measure_err = {}            # artifact -> {pool, rc, missing, err, ts}
        self.port_inputs = {}                 # task -> inputs resolved in the current round (for why)
        self.port_wait = {}                   # task -> dispatch block reason (for why / advice)

    def save_port(self):
        tmp = self.port_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.port, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.port_path)

    # -------------------------------------------------------------- Unpin migration
    def rollout_match(self, tid):
        r = self.port.get('rollout') or []
        return r == 'all' or (isinstance(r, list) and any(tid.startswith(p) for p in r))

    def legacy_env(self, t):
        for pre, tag in self.cfg.get('portable_legacy_env') or []:
            if t.id.startswith(pre) or pre in ((t.hdr or {}).get('pin_reason') or ''):
                return tag
        return ''

    def portable_check(self, t, now):
        """Return '' if the task can be unpinned, otherwise the blocking reason."""
        h = t.hdr or {}
        reason = str(h.get('pin_reason') or '')
        toks = [x.strip() for x in re.split(r'[,+:]', reason.split(':')[0]) if x.strip()]
        hard_ex = bool(hasattr(self, 'is_hard_excluded_task') and self.is_hard_excluded_task(t))
        no_priv = bool(hasattr(self, 'no_privacy_rules') and self.no_privacy_rules()) and not hard_ex
        if hard_ex:
            return 'hard-excluded artifact (privacy_hard_exclude)'
        if not no_priv and (t.privacy_tier != 'normal' or re.search(r'sealed|test', reason, re.I)):
            return 'sealed/test data (privacy)'
        if any(x in HW_TOKENS for x in toks) or 'hw_timing_fairness' in reason:
            return 'hardware/timing pin requirement'
        if set(t.requires_cap or []) - {'colab'}:
            return f'requires capabilities {sorted(t.requires_cap)}'
        if t.fairness_group:
            return f'fairness_group={t.fairness_group}'
        m = _ABS.search(script_paths.body(t.script))
        if m:
            return f'script references host absolute path {m.group(0)}'
        if not self.task_home(t):
            return f'line {t.line} has no line_home and task has no # home= (no output destination)'
        for x in t.artifacts_in:
            if x not in self.artifacts or not self.replicas.get(x):
                return f'needs tag {x} is unregistered or has no replicas'
        tag = h.get('env') or self.legacy_env(t)
        if tag and not self.env_reps(tag):
            return f'env {tag} not built yet'
        for aid, kind, rels, pid in self.work_inputs(t):
            if kind == 'work':
                p = self.tasks.get(pid)
                if p is None or p.state in ('failed', 'cancelled'):
                    return f'upstream {pid} is missing or failed'
            elif aid not in self.artifacts:
                self.request_measure(aid, self.task_home(t), rels, kind='work-static', now=now)
                return f'{aid} measurement in progress'
        return ''

    def portable_migrate(self, now, force=False):
        if not force and now - self.port_ts < MIGRATE_EVERY_S:
            return
        self.port_ts = now
        if not self.port.get('rollout'):
            return
        busy = {a.task for a in self.attempts.values() if a.state in ('starting', 'running')}
        n = 0
        for t in self.tasks.values():
            h = t.hdr or {}
            if (t.state != 'pending' or t.id in busy or h.get('pin_auto_dropped') or not t.pools
                    or not str(h.get('pin_reason') or '').strip().lower().startswith(LEGACY_RETIRED) or not self.rollout_match(t.id)):
                continue
            why = self.portable_check(t, now)
            if why:
                if self.port_block.get(t.id) != why:
                    self.port_block[t.id] = why
                continue
            self.port_block.pop(t.id, None)
            h['pin_auto_dropped'] = dict(pools=list(t.pools), pin_reason=h.get('pin_reason'), dep_local=h.get('dep_local', ''),
                                         prefer=list(t.prefer or []), ts=round(now))
            t.prefer = sorted(set(t.prefer or []) | set(t.pools))
            t.pools = None
            if h.get('dep_local') == '1':
                h['dep_local'], h['dep_prefer'] = '0', '1'
            h['portable'] = '1'
            h['pin_reason'] = ''
            if not h.get('env') and self.legacy_env(t):
                h['env'] = self.legacy_env(t)
            self.db.put_task(t)
            self.log('portable_unpin', task=t.id, pools=h['pin_auto_dropped']['pools'], env=h.get('env', ''))
            n += 1
        if n:
            self.dirty = True
        return n

    def portable_revert(self, prefix):
        out = []
        for t in self.tasks.values():
            d = (t.hdr or {}).get('pin_auto_dropped')
            if t.state == 'pending' and d and t.id.startswith(prefix):
                t.pools, t.prefer = d['pools'], d.get('prefer', [])
                t.hdr['pin_reason'], t.hdr['dep_local'] = d.get('pin_reason', ''), d.get('dep_local', '')
                for k in ('pin_auto_dropped', 'dep_prefer', 'portable'):
                    t.hdr.pop(k, None)
                self.db.put_task(t)
                out.append(t.id)
        self.log('portable_revert', prefix=prefix, n=len(out))
        self.dirty = True
        return out

    def portable_round(self, now):
        self.portable_migrate(now)
        self.sync_tick(now)
        try:
            self.backfill(now)                         # Sync outputs of historical done tasks back to home (throttled inside backfill)
        except Exception:  # noqa: BLE001 -- backfill errors must not stall dispatch
            import traceback; traceback.print_exc()
        self.relay.pump()

    # -------------------------------------------------------------- Operations and read-only views
    def op_portable(self, body, now):
        from .schema import Artifact
        if 'rollout' in body:
            r = body['rollout']
            self.port['rollout'] = 'all' if r == 'all' else [x for x in (r or []) if x]
            self.save_port()
            self.log('portable_rollout', rollout=self.port['rollout'])
            n = self.portable_migrate(now, force=True)
            return dict(rollout=self.port['rollout'], unpinned_now=n, blocked=len(self.port_block))
        if body.get('revert'):
            return dict(reverted=self.portable_revert(body['revert']))
        if body.get('env_register'):
            e = body['env_register']
            aid = 'env:' + e['tag']
            a = self.artifacts.get(aid) or Artifact(aid, kind='env', bytes=int(self.relay.env_bytes), root='env')
            a.sha256 = e.get('sha') or a.sha256
            self.artifacts[aid] = a
            self.db.put_artifact(a)
            self.replicas.setdefault(aid, {})[e['pool']] = e['path']
            self.db.put_replica(aid, e['pool'], e['path'], now)
            self.log('env_registered', env=e['tag'], pool=e['pool'], path=e['path'])
            self.dirty = True
            return dict(env=aid, replicas=self.replicas[aid])
        if body.get('env_build'):
            e = body['env_build']
            aid = 'env:' + e['tag']
            self.ensure_env_artifact(e['tag'], self.env_reps(e['tag']))
            ok = self.relay_copy(aid, self.cfg.get('colab_relay_pool', 'pool:hub'), e['pool'], now, purpose='env_build')
            return dict(env=aid, pool=e['pool'], queued=ok, buildable=self.relay.env_buildable(e['tag']))
        if body.get('register_work'):
            return dict(registered=self.register_work(body['register_work'], now))
        if 'backfill' in body:
            ps = body.get('backfill') or ''
            n = self.backfill(now, ps, force=True)
            return dict(backfill=n, relay=self.relay_view())
        if body.get('relay_copy'):
            r = body['relay_copy']
            ok = self.relay_copy(r['aid'], r.get('src') or next(iter(sorted(self.replicas.get(r['aid'], {}))), self.cfg.get('colab_relay_pool', 'pool:hub')),
                                 r['dst'], now, purpose=r.get('purpose', 'manual'), src_base=r.get('src_base'))
            return dict(queued=ok)
        if body.get('sync'):                           # Manual home sync: xctl portable sync <task>
            t = self.tasks[body['sync']]
            gated_array = bool(t.hdr.get('_verify_outputs') and self.items.get(t.id))
            a = max((x for x in self.attempts.values() if x.task == t.id and x.state == 'done'),
                    key=lambda x: x.finished_ts or 0, default=None)
            if t.state not in ('done', 'outputs_missing') or (not gated_array and a is None):
                raise ValueError(f'{t.id} is {t.state}')
            if t.state == 'outputs_missing':
                transition_task(t, 'verifying_outputs', now=now, reason='manual_resync')
            for k_df in [k for k in list(self.port_det_fail) if k[0] == 'work:' + t.id]:
                self.port_det_fail.pop(k_df, None)
            self.on_task_done(t, self.array_output_host(t) if gated_array else a.host, now)
            return dict(task=t.id, sync=t.hdr.get('sync'))
        return self.portable_status()

    def portable_status(self):
        c = {}
        for t in self.tasks.values():
            s = ((t.hdr or {}).get('sync') or {}).get('state')
            if s:
                c[s] = c.get(s, 0) + 1
        blocked = {}
        for tid, why in self.port_block.items():
            k = re.sub(r'\d+', '#', why)[:80]
            blocked[k] = blocked.get(k, 0) + 1
        return dict(rollout=self.port.get('rollout'), relay=self.relay_view(), sync=c,
                    unpinned=sum(1 for t in self.tasks.values() if (t.hdr or {}).get('pin_auto_dropped')),
                    still_pinned_data_local=sum(1 for t in self.tasks.values() if t.state == 'pending' and t.pools and
                                                str((t.hdr or {}).get('pin_reason') or '').startswith(LEGACY_RETIRED)),
                    blocked=blocked, bw=self.relay.bw, direct=self.relay.direct_status())

    def portable_why(self, t):
        h = t.hdr or {}
        out = {}
        if h.get('pin_auto_dropped'):
            out['unpinned'] = f"originally pinned to {','.join(h['pin_auto_dropped']['pools'])} ({(h['pin_auto_dropped'].get('pin_reason') or '')[:60]}), converted to soft preference"
        if t.id in self.port_block:
            out['unpin_blocked'] = self.port_block[t.id]
        aids = set(t.artifacts_in or ())
        if self.is_portable(t):
            out['env'] = self.env_tag(t) or '(host default XP_PY)'
            wis = self.work_inputs(t)
            out['inputs'] = {aid: sorted(self.replicas.get(aid) or {}) for aid, *_ in wis}
            if t.id in self.port_inputs and self.port_inputs[t.id].get('pending'):
                out['inputs_pending'] = self.port_inputs[t.id]['pending']
            aids |= {aid for aid, *_ in wis}
        else:
            for r in self.unbundled_needs_files(t):
                pid = self.producer_of(t, r)
                aids.add('work:' + pid if pid else f'work-static:{t.line}:{r}')
        dh = getattr(self, 'dispatch_hold', {}).get(t.id)
        if dh and dh.get('missing'):
            aids |= set(dh['missing'])
        now_ = time.time()
        cool = {f'{k[0]}->{k[1]}': dict(rem_s=round(ts - now_), err=self.port_err.get(k, ''))
                for k, ts in self.port_cool.items()
                if isinstance(k, tuple) and len(k) == 2 and k[0] in aids and ts > now_}
        if cool:
            out['stage_cooling'] = cool
        det = {f'{k[0]}->{k[1]}': dict(v)
               for k, v in self.port_det_fail.items()
               if isinstance(k, tuple) and len(k) == 2 and k[0] in aids}
        if det:
            out['stage_det_fail'] = det
        merr = {aid: dict(self.port_measure_err[aid]) for aid in sorted(aids) if aid in self.port_measure_err}
        if merr:
            out['measure_failed'] = merr
        if h.get('sync'):
            out['sync'] = h['sync']
        return out

    def portable_advice(self):
        out = []
        for tid, why in list(self.port_wait.items()) + list(self.port_block.items()):
            t = self.tasks.get(tid)
            if t is None or t.state != 'pending':
                continue
            kind = 'env_not_built' if why.startswith('env ') else 'portable_wait' if tid in self.port_wait else 'unpin_blocked'
            out.append(dict(task=tid, kind=kind, msg=why))
        return out
