"""`policy.json`, read again whenever it changes: who may use which GPU, how much of each node, and the parameters of the solver."""
from __future__ import annotations

import collections
import copy
import json
import os
import time

from ..cluster import cluster_json
from . import machine_policy, policy_limits, solver
from .machine_policy import MODE_RANK, MODE_TABLE
from .schema import TERMINAL

POLICY_HOST, POLICY_TWINS = cluster_json.policy_host_maps()


class HubPolicyMixin:
    def policy_refresh(self):
        # Reload shared policy file when modified externally (e.g. from the web panel) before reading or writing back.
        try:
            m = os.stat(self.policy_path).st_mtime_ns if self.policy_path else None
            if m is not None and m != getattr(self, '_policy_m', None):
                self.policy, self._policy_m = json.load(open(self.policy_path)), m
        except (OSError, ValueError):
            pass

    def get_policy(self):
        self.policy_refresh()
        return dict(self.policy)

    # Keep the Hub API available to callers that use the profile helpers directly.
    _norm_mode = staticmethod(machine_policy.normalize_mode)
    mode_settings = staticmethod(machine_policy.mode_settings)
    check_policy_revision = staticmethod(machine_policy.check_policy_revision)
    apply_policy_patch = staticmethod(machine_policy.apply_policy_patch)

    def _effective_host_mode(self, host):
        pmach = self.policy.get('machines') or {}
        twins_cfg = self.cfg.get('policy_twins') or POLICY_TWINS
        aliases = self.cfg.get('host_aliases') or POLICY_HOST
        twins = twins_cfg.get(host) or (aliases.get(host, host),)
        modes = []
        for k in twins:
            if isinstance(pmach.get(k), dict):
                m = self._norm_mode(pmach[k].get('mode'))
                if m in MODE_RANK:
                    modes.append(m)
        return min(modes, key=lambda m: MODE_RANK[m]) if modes else 'balanced'

    def agent_policy_overrides(self, host):
        """Return the active profile for the next agent heartbeat."""
        self.policy_refresh()
        if not self.policy:
            return {}
        key = (self.cfg.get('host_aliases') or POLICY_HOST).get(host, host)
        out = self.mode_settings(self.policy, host, self._effective_host_mode(host), key)
        return dict(out, policy_revision=self.policy.get('revision'))

    def effective_policy(self, now=None):
        if not hasattr(self, '_limit_notices'):
            self._limit_notices = set()

        def notice(event, scope, meta):
            key = (event, scope, policy_limits.timestamp(meta.get('since')), policy_limits.timestamp(meta.get('expires')))
            if key in self._limit_notices:
                return
            self._limit_notices.add(key)
            self.log(event, scope=scope, owner=meta.get('owner'), expires=meta.get('expires'),
                     action='fill owner/reason/expires' if event == 'limit_legacy' else 'release restriction')

        return policy_limits.effective_policy(self.policy, now, notice)

    def op_policy(self, body):
        self.policy_refresh()
        if set(body) - {'patch', 'actor', 'note', 'expect_revision', 'line_weights', 'max_cards', 'max_cards_meta', 'gpu_access'}:
            raise ValueError('Unknown policy fields')
        if 'expect_revision' in body:
            self.check_policy_revision(body['expect_revision'], self.policy.get('revision', 0))
        policy = copy.deepcopy(self.policy)
        aliases = self.cfg.get('host_aliases') or POLICY_HOST
        if 'patch' in body or 'line_weights' in body:
            patch = body.get('patch', {})
            if not isinstance(patch, dict) or ('line_weights' in body and 'lines' in patch):
                raise ValueError('Invalid policy patch')
            if 'line_weights' in body:
                if not isinstance(body['line_weights'], dict):
                    raise ValueError('Invalid line weights')
                patch = dict(patch, lines={k: {'weight': v} for k, v in body['line_weights'].items()})
            counts = collections.Counter(aliases.get(s.host, s.host) for s in self.slots.values() if s.index is not None)
            self.apply_policy_patch(policy, patch, aliases=aliases, counts=counts, actor=body.get('actor') or 'panel')
        meta_map = body.get('max_cards_meta') if isinstance(body.get('max_cards_meta'), dict) else {}
        for host, limit in (body.get('max_cards') or {}).items():
            pk = aliases.get(host, host)
            row = policy.setdefault('machines', {}).setdefault(pk, {})
            meta = meta_map.get(host) or meta_map.get(pk)
            if limit is not None and (type(limit) is not int or limit < 0):
                raise ValueError('max_cards must be a nonnegative integer or none')
            if limit is not None and limit != row.get('max_cards') and not isinstance(meta, dict):
                raise ValueError('Set max-cards with --owner, --reason and --expires (a future ISO timestamp)')
            row['max_cards'] = limit
            if isinstance(meta, dict):
                row.setdefault('limits_meta', {})['max_cards'] = meta
        policy.pop('max_cards', None)
        gpus = {aliases.get(h, h): {s.index for s in self.slots.values() if s.host == h and s.index is not None} if h in self.hosts else None
                for h in {**self.pool_of, **self.hosts}}
        for host, cards in machine_policy.gpu_access_changes(body.get('gpu_access') or {}, aliases, gpus).items():
            policy.setdefault('gpu_access', {}).setdefault(host, {}).update(cards)
        policy_limits.prepare_limit_updates(self.policy, policy, round(time.time(), 3))
        policy['updated'] = time.strftime('%Y-%m-%d %H:%M:%S%z')
        policy['revision'] = int(policy.get('revision', 0)) + 1
        if self.policy_path:
            tmp = self.policy_path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(policy, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.policy_path)
            self._policy_m = os.stat(self.policy_path).st_mtime_ns
        self.policy = policy
        self.dirty = True
        return dict(revision=self.policy['revision'])

    def solver_params(self, now=None, active_policy=None):
        """hub.json solver section + live 3-tier mode_parameters, host_baseline, line_gates, and provider policies."""
        cp = self.policy.get('colab') or {}
        p = dict(self.cfg.get('solver', {}))
        for prov in self.providers:
            pp = prov.solver_params(self.policy, now)
            if pp:
                p.update(pp)
        p['no_privacy_rules'] = self.no_privacy_rules()
        if p['no_privacy_rules']:
            p['hard_exclude_artifacts'] = frozenset(aid for aid, a in self.artifacts.items() if self.is_hard_excluded_artifact(aid, a))
            p['hard_exclude_tasks'] = frozenset(tid for tid, t in self.tasks.items() if t.state not in TERMINAL and self.is_hard_excluded_task(t))
        p['colab_open_a100'] = bool(cp.get('open_a100', False)) or bool(p.get('colab_open_a100', False))
        p['colab_speed'] = dict(solver.DEFAULTS['colab_speed'], **(cp.get('speed') or {}))
        active_policy = self.effective_policy(now) if active_policy is None else active_policy
        aliases = self.cfg.get('host_aliases') or POLICY_HOST
        machines = active_policy.get('machines') or {}
        configured = set(machines) | set(active_policy.get('mode_parameters') or {}) | set(active_policy.get('machine_limits') or {})
        if configured:
            base = dict(p.get('host_baseline') or {})
            modes = dict(p.get('host_mode_params') or {})
            for host in configured | set(self.hosts) | set(aliases) | {s.host for s in self.slots.values()}:
                key = aliases.get(host, host)
                if key not in configured and host not in configured:
                    continue
                row = machines.get(key) or machines.get(host) or {}
                if type(row.get('base_cards')) is int:
                    base[host] = row['base_cards']
                mode = self._effective_host_mode(host)
                settings = self.mode_settings(active_policy, host, mode, key)
                modes[host] = {**modes.get(host, {}), **MODE_TABLE[mode], **settings}
                # Heartbeat limits already include a margin. Only tighten them using
                # physical totals while waiting for agents to receive this revision.
                hb = (self.hosts.get(host) or {}).get('hb') or {}
                for idx, card in (hb.get('cards') or {}).items():
                    if card.get('total_gib'):
                        external = max(card.get('external_peak_gib') or 0, card.get('external_gib') or 0)
                        limit = max(0.0, card['total_gib'] - external - settings['gpu_margin_gib'])
                        modes[host].setdefault('card_caps', {})[str(idx)] = limit
            p.update(host_baseline=base, host_mode_params=modes)
        twins = self.cfg.get('policy_twins') or POLICY_TWINS
        hosts = set(self.hosts) | set(aliases) | {slot.host for slot in self.slots.values()}
        for gate in (active_policy.get('line_gates') or {}).values():
            for host in gate.get('exclude_hosts') or ():
                hosts.add(host)
                hosts.update(twins.get(host, ()))
        lex = {}
        for line, gate in (active_policy.get('line_gates') or {}).items():
            excluded = [host for host in hosts if any(policy_limits.line_blocks(gate, host, aliases))]
            if excluded:
                lex[line] = sorted(excluded)
        if lex:
            p['line_exclude_hosts'] = lex
        dlv = self.policy.get('delivery') or {}
        if isinstance(dlv.get('starve_wait_s'), (int, float)) and dlv['starve_wait_s'] >= 0:
            p['reserve_after_s'] = float(dlv['starve_wait_s']) if dlv['starve_wait_s'] > 0 else 1e12
        tnow = time.time() if now is None else now
        cool = {}
        for k, ts in (getattr(self, 'port_cool', None) or {}).items():
            if isinstance(k, tuple) and len(k) == 2 and ts > tnow:
                cool[k] = (round(ts - tnow), (getattr(self, 'port_err', None) or {}).get(k, ''))
        if cool:
            p['stage_cool'] = cool
        det = {}
        for k, v in (getattr(self, 'port_det_fail', None) or {}).items():
            if isinstance(k, tuple) and len(k) == 2 and isinstance(v, dict):
                det[k] = (str(v.get('err_kind') or 'deterministic'), str(v.get('err') or '')[:140])
        if det:
            p['stage_det_fail'] = det
        return p

    def host_all_off(self, host):
        """Return True when all GPUs for host are turned off in policy gpu_access (e.g. standby on-demand cloud host)."""
        pk = (self.cfg.get('host_aliases') or POLICY_HOST).get(host, host)
        return machine_policy.gpus_all_off(self.policy, pk, [s.index for s in self.slots.values() if s.host == host and s.index is not None])

    def pool_standby_off(self, pool, now=None):
        """Return True if every host mapped to pool has all GPUs off and no fresh heartbeat (suppresses idle SSH probes)."""
        now = time.time() if now is None else now
        stale = float(self.cfg.get('stale_s', 90))
        hs = [h for h, ps in self.pools_of.items() if pool in ps]
        if not hs:
            return False
        for h in hs:
            hv = self.hosts.get(h)
            if hv and now - float(hv.get('last') or 0) <= stale:
                return False
            if not self.host_all_off(h):
                return False
        return True
