"""Submitting jobs: what is refused, what only gets a warning, and when a job may run on other nodes than the ones that it names."""
from __future__ import annotations

import difflib
import re

from ..cluster import profiles as policy_profiles
from ..gates import pin_policy as PIN
from ..providers.colab import COLAB_POOL, script_unaliased_abs_paths
from . import elastic_yield, solver, workdir
from .hub_breaker import held_family_warning
from .schema import HEADER_DEFAULTS, TERMINAL, declares, fam_key, header, header_value, task_from_header

PIN_UNPIN_S = 1800.0      # Auto-soften legacy --machines pins without pin_reason after 30 min ready wait

# Keep hard pin when script references host-local API credentials/secrets.
_LOCAL_CRED_SCRIPT_RE = re.compile(
    r'(?:\$HOME|\$\{HOME\}|~|/home/[^/\s]+)/[^\s"\']*(?:\.secrets/|credentials?|\.env\b)'
    r'|(?:^|[\s"\'/=])\.secrets/'
    r'|(?:^|[\s"\'/=])(?:openai|deepseek|deepseek-personal|anthropic|gemini)\.env\b',
    re.I,
)


def script_local_cred_refs(script):
    """Return host-local credential/secret path snippets referenced in executable script lines."""
    body = '\n'.join(x for x in (script or '').splitlines() if not x.lstrip().startswith('#'))
    return [m.group(0).strip() for m in _LOCAL_CRED_SCRIPT_RE.finditer(body)]


class HubSubmitMixin:
    def op_submit(self, specs, now):
        """Submit task specs ([{name, script, header}]) and return {accepted, rejected, warnings?}."""
        batch, rejected, pin_warns = [], {}, {}
        for sp in specs:
            name = sp['name']
            if not re.fullmatch(r'(?!\.+$)[\w.@+-]{1,160}', name or ''):
                rejected[name] = [f'{name!r} cannot be the name of a job. Use up to 160 letters, digits and . _ - + @']
                continue
            raw = sp['script'].encode('utf-8', 'surrogateescape') if isinstance(sp.get('script'), str) else b''
            try:
                t, h = self._task_from_spec(sp, now)
            except (ValueError, TypeError) as e:
                rejected[name] = [str(e)]
                continue
            self._inject_default_env(t, h)
            self._auto_path_needs(t, h)
            if why_p := self._unknown_pools(t, h):
                rejected[name] = why_p
                self.log('rejected', task=name, why=why_p)
                continue
            bad = self.pin_gate(t, h)
            if bad:
                rejected[name] = bad
                self.log('rejected', task=name, why=bad)
                continue
            if self.pin_gate_mode() == 'warn':
                pw = [w for w in self._pin_gate_issues(t, h) if not w.startswith('PIN_REASON_RETIRED')]
                if pw:
                    pin_warns[name] = pw
            self.soften_pin(t, h, batch, now)
            old = self.tasks.get(name)
            if old and old.state not in TERMINAL:
                rejected[name] = [f'task {name} already exists in state {old.state}']
                continue
            hv_bad = self.hv.admit(t, list(self.tasks.values()) + [x for x, _ in batch])
            if hv_bad:
                rejected[name] = hv_bad
                continue
            batch.append((t, raw))
        tasks = [t for t, _ in batch]
        caps = self.slot_caps()
        gpu_caps = self.host_gpu_counts()
        for t, raw in batch:
            why = solver.admit(t, known_tasks=self.tasks, batch=tasks, slot_caps=caps, host_gpu_caps=gpu_caps,
                               artifacts=self.artifacts, script_bytes=raw,
                               no_privacy_rules=(self.no_privacy_rules() and not self.is_hard_excluded_task(t)),
                               script_path_guard=bool(self.cfg.get('script_path_guard')))
            if why:
                rejected[t.id] = why
                self.log('rejected', task=t.id, why=why)
        ok = [t for t in tasks if t.id not in rejected]
        warnings = {}
        ok_by_id = {t.id: t for t in ok}
        for t in ok:
            if self.breaker.tripped(t.family):
                self.breaker.clear_orphan_on_cancel(t.family, self.tasks, 'resubmitted')
            self.tasks[t.id] = t
            self.look_for_inputs_again(t)
            self.db.put_task(t)
            if t.items:
                self.items[t.id] = [dict(state='todo', worker=None, tries=0, rc=None) for _ in range(t.items)]
                self.db.put_items(t.id, self.items[t.id])
            self.log('submit', task=t.id, line=t.line, items=t.items)
            if tw := self._submit_warnings(t, pin_warns.get(t.id) or (), ok_by_id, now):
                warnings[t.id] = ' | '.join(tw)
        self.dirty = True
        if ok:
            self.publish(now, 0.0, 0)
        res = dict(accepted=[t.id for t in ok], rejected=rejected)
        if warnings:
            res['warnings'] = warnings
        return res

    def _task_from_spec(self, sp, now):
        """The job that a spec describes, and its header. Raises ValueError with what is wrong with it."""
        name = sp['name']
        h = header(sp.get('script') or '')
        if not declares(sp.get('script') or '', 'max_retries'):
            h['max_retries'] = self.cfg.get('max_retries', 0)
        h.update({k: header_value(k, v) if k in HEADER_DEFAULTS and k not in workdir.LOCATION else v for k, v in (sp.get('header') or {}).items() if v is not None})
        if not re.fullmatch(r'[\w-]*', h['code_sha'] + h['git_diff_sha']):
            raise ValueError('code_sha and git_diff_sha are checksums')
        for k in ('kind', 'perf_receipt', 'receipt_gpu_busy'):             # Fold top-level spec metadata into task header
            if sp.get(k) not in (None, '') and not h.get(k):
                h[k] = sp[k] if k == 'receipt_gpu_busy' else str(sp[k]).strip()
        t = task_from_header(name, sp.get('script') or '', h, now, self.pool_of)
        if elastic_yield.opted_in(t.script, h):
            t.hdr['elastic_yield'] = True
        if t.hdr.get('perf_receipt') and not t.hdr.get('receipt_gpu_busy'):
            rb = self._receipt_gpu_busy(t.hdr['perf_receipt'])
            if rb is not None:
                t.hdr['receipt_gpu_busy'] = rb
        t.hdr['_measured_vram'] = True
        expected = str(h.get('expect_files', 0))
        if not re.fullmatch(r'[0-9]+', expected):
            raise ValueError('expect_files must be a nonnegative integer')
        t.hdr['expect_files'] = int(expected)
        if h.get('outputs') and h['outputs'] != ['none'] and not h.get('outputs_verify_exempt'):
            if self.relay.enabled:
                t.hdr['_verify_outputs'] = True
            else:
                self.log('output_verification_unavailable', task=name, action='configure a reachable relay pool')
        elif int(expected) and not h.get('outputs_verify_exempt'):
            raise ValueError('expect_files requires # outputs=...')
        return t, h

    def _unknown_pools(self, t, h):
        """Why a job is refused whose pools or home the Hub does not know."""
        wanted = [*(t.pools or ()), *self.unknown_home(h.get('home'))]
        if not wanted or not (self.cfg.get('pools_of_host') or self.cfg.get('pools')):
            return []
        known_p = self.known_pools()
        here_p = sorted(known_p - (set() if COLAB_POOL in (self.cfg.get('pools') or {}) else {COLAB_POOL}))
        bad_p = [p for p in wanted if p not in known_p]
        if not bad_p:
            return []
        hints = []
        for bp in bad_p:
            cl = difflib.get_close_matches(bp, here_p, n=1, cutoff=0.5)
            if cl:
                hints.append(f'{bp} -> did you mean {cl[0]}?')
        hint_s = f' ({"; ".join(hints)})' if hints else ''
        return [f"UNKNOWN_POOL: no node or pool named {', '.join(bad_p)}{hint_s}; nodes: {', '.join(sorted({*self.hosts, *self.pool_of})) or 'none yet'}; "
                f"pools: {', '.join(here_p)}"]

    def _submit_warnings(self, t, pin_warnings, ok_by_id, now):
        """What is probably not meant, in a job that was accepted."""
        tw = list(pin_warnings)
        if no_gpu := solver.no_gpu_warning(t, self.slots.values(), self.hosts, now, self.cfg.get('stale_s', 60)):
            tw.append(no_gpu)
        ps_info = (t.hdr or {}).get('pin_softened')
        if ps_info:
            tw.append(
                f"PIN_SOFTENED: hard pin pools={ps_info.get('orig')} softened to soft prefer "
                f"(reason: {ps_info.get('why')}); task may run across pools; use a protected pin_reason if a hard pin is required"
            )
        sc = t.script or ''
        aliased_aids = set((t.hdr or {}).get('path_aliases', {}).values())
        unaliased_needs = [a for a in t.artifacts_in if a not in aliased_aids and not a.startswith(('env:', 'code:', 'work:', 'work-static:'))]
        if (unaliased_needs
                and not re.search(r'\b(?:XK_STAGE_[A-Za-z0-9_]*|XK_STAGE_PATHS|XP_DATA)\b', sc)
                and (not re.search(r'\.py\b', sc) or re.search(r'(/storage/|/data/|/mnt/)', sc))):
            tw.append(
                f"LINT_NEEDS_STAGE_ENV: declared # needs={','.join(unaliased_needs)} without referencing XK_STAGE_<ID>/XK_STAGE_PATHS/XP_DATA"
            )
        if t.after and not t.artifacts_in and t.pools is None:
            for pid in t.after:
                par = ok_by_id.get(pid) or self.tasks.get(pid)
                if par is None or self.is_pure_gate_after(t, [par]):
                    continue
                p_outs = (par.hdr or {}).get('outputs') or ()
                if p_outs and par.pools:
                    tw.append(
                        f"LINT_AFTER_POOL_OR_NEEDS: upstream {pid} pinned to {sorted(par.pools)} with outputs={list(p_outs)[:2]} "
                        f"while downstream has no # needs= / pools / portable"
                    )
                    break
        outs_decl = (t.hdr or {}).get('outputs') or ()
        if outs_decl:
            base_id = re.sub(r'-r\d+$', '', t.id)
            uses_xp_job = bool(re.search(r'\$\{?XP_JOB\}?(?![A-Za-z0-9_])', sc))
            uses_xp_base = bool(re.search(r'\$\{?XP_JOB_BASE\}?(?![A-Za-z0-9_])', sc))
            if base_id != t.id:
                stale_refs = [p for p in outs_decl if base_id in p and t.id not in p]
                if stale_refs and uses_xp_job and not uses_xp_base:
                    tw.append(
                        f"LINT_OUTPUTS_JOB_MISMATCH: resubmitted task {t.id} uses $XP_JOB while # outputs={stale_refs[:2]} still points to {base_id} "
                        f"(update # outputs= to {t.id} or use $XP_JOB_BASE)"
                    )
            m_sh = re.match(r'^(.+)-(s|fold|seed)(\d+)$', base_id)
            if m_sh:
                pfx, tag, idx = m_sh.group(1), m_sh.group(2), m_sh.group(3)
                sib_pat = re.compile(re.escape(pfx) + r'-' + tag + r'(\d+)(?![0-9])')
                bad_sib = [p for p in outs_decl if base_id not in p and any(m.group(1) != idx for m in sib_pat.finditer(p))]
                if bad_sib:
                    tw.append(
                        f"LINT_OUTPUTS_JOB_MISMATCH: task {t.id} # outputs={bad_sib[:2]} references a different shard id"
                    )
        _fh_warn = held_family_warning(t.family, self.breaker.fam_hold)
        if _fh_warn:
            tw.append(_fh_warn)
        return tw

    def pin_gate_mode(self):
        """Return active pin_policy gate mode ('off' | 'warn' | 'enforce') from env / hub.json policy_profile."""
        return policy_profiles.resolve_policy(cluster_profile={}, hub_cfg=self.cfg)['pin_gate_mode']

    def _pin_gate_issues(self, t, h):
        reason = str(h.get('pin_reason') or '').strip()
        pinned = t.pools is not None or t.exclusive
        if not (pinned or reason):
            return []
        hard = t.pools is not None and (bool(h.get('pools')) or str(h.get('pin') or '').lower() in ('hard', 'compliance') or bool(reason))
        lb = sum(self.artifacts[x].bytes for x in t.artifacts_in if x in self.artifacts) if 'huge_data' in reason else None
        bad = PIN.admit(reason, hard=hard, label_bytes=lb)
        return bad if pinned else [b for b in bad if b.startswith('PIN_REASON_RETIRED')]

    def pin_gate(self, t, h):
        """Validate hard pool/exclusive pins against pin_policy enums according to pin_gate_mode/policy_profile.

        When pin_gate_mode is 'off' (default/open profile), hard pins work without pin_reason and
        retired tokens are not rejected. When 'warn', retired tokens are rejected while other issues
        surface as warnings. When 'enforce' (strict-lab), all violations are rejected.
        """
        mode = self.pin_gate_mode()
        if mode == 'off':
            return []
        issues = self._pin_gate_issues(t, h)
        if mode == 'warn':
            return [b for b in issues if b.startswith('PIN_REASON_RETIRED')]
        return issues

    def _inject_default_env(self, t, h):
        """Auto-inject per-line locked environment (line_default_env) for GPU tasks without explicit # env=."""
        dmap = self.cfg.get('line_default_env') or {}
        if not dmap or (t.hdr or {}).get('kind') == 'cpu' or (t.req.vram <= 0 and not t.exclusive):
            return
        if h.get('env') or str(h.get('no_default_env') or '').lower() in ('1', 'true', 'yes') or re.search(r'(?m)^#\s*no_default_env\s*=\s*(1|true|yes)\b', t.script or '', re.I):
            return
        if any(str(a).startswith('env:') for a in (t.artifacts_in or ())):
            return
        if re.search(r'/bin/python[0-9.]*(?![A-Za-z0-9_.\-])|\b(conda|mamba|micromamba)\s+(activate|run)\b|(^|[\s;&|])(source|\.)\s+\S*/bin/activate\b',
                     t.script or '', re.M):
            return
        tag = str(dmap.get(t.line) or '').strip()
        if not tag:
            return
        reps = self.env_reps(tag)
        if not reps:
            return
        t.hdr['env'] = tag
        t.hdr['env_auto'] = tag
        self.log('ENV_AUTO_INJECTED', task=t.id, line=t.line, env=tag)

    def _auto_path_needs(self, t, h):
        """Scan script for registered dataset/weight physical paths, auto-add # needs=<id> and record path_aliases."""
        apn = self.cfg.get('auto_path_needs')
        if isinstance(apn, dict) and not apn.get('enabled', True):
            return
        if str(h.get('no_auto_needs') or '').lower() in ('1', 'true', 'yes') or re.search(r'(?m)^#\s*no_auto_needs\s*=\s*(1|true|yes)\b', t.script or '', re.I):
            return
        sc = t.script or ''
        if not sc or '/' not in sc:
            return
        no_priv = self.no_privacy_rules()
        blocked_subs = () if no_priv else (tuple(str(x).lower() for x in ((apn or {}).get('blocked_substrings') or ()) if x) if isinstance(apn, dict) else ())
        cands = []
        for aid, rmap in self.replicas.items():
            if not aid or aid.startswith(('work:', 'work-static:', 'work-partial:', 'code:', 'env:', 'gitbundle-')):
                continue
            art = self.artifacts.get(aid)
            if self.is_hard_excluded_artifact(aid, art):
                continue
            if not no_priv and art and art.privacy_tier == 'restricted' and art.whitelist and len(art.whitelist) <= 1:
                continue
            if blocked_subs and any(b in aid.lower() for b in blocked_subs):
                continue
            for pl, pth in (rmap or {}).items():
                if pl == COLAB_POOL or not pth:
                    continue
                p_clean = str(pth).rstrip('/')
                if len(p_clean) < 12 or not p_clean.startswith('/') or any(ch.isspace() for ch in p_clean):
                    continue
                if self.is_hard_excluded_text(p_clean):
                    continue
                if blocked_subs and any(b in p_clean.lower() for b in blocked_subs):
                    continue
                cands.append((len(p_clean), p_clean, aid))
        if not cands:
            return
        cands.sort(key=lambda x: (-x[0], x[1]))
        matched_paths, aliases = [], dict((t.hdr or {}).get('path_aliases') or {})
        auto_added = []
        for _, p_clean, aid in cands:
            if p_clean not in sc or any(p_clean in mp for mp in matched_paths):
                continue
            if not re.search(r'(?<![A-Za-z0-9_.\-/])' + re.escape(p_clean) + r'(?=$|[\s"\'/,:;)\]}])', sc):
                continue
            matched_paths.append(p_clean)
            aliases[p_clean] = aid
            if aid not in t.artifacts_in:
                t.artifacts_in = list(t.artifacts_in) + [aid]
                auto_added.append(aid)
        if aliases:
            t.hdr['path_aliases'] = aliases
        if auto_added:
            t.hdr['auto_needs'] = auto_added
            self.log('AUTO_PATH_NEEDS', task=t.id, added=auto_added, aliases=len(aliases))

    def soften_pin(self, t, h, batch, now):
        """Soften non-essential hard pins (debug_single_host, low-VRAM vram_physical_min, hw_timing_fairness,
        eval_holdout) into soft preferences when cfg.pin_soften.enabled is true. Protected pin reasons
        (host_credentials, shared_fs_pool, sealed_data, checkpoint_resume, vllm_whole_card, huge_data) stay hard-pinned."""
        ps = self.cfg.get('pin_soften') or {}
        no_priv = self.no_privacy_rules() and not self.is_hard_excluded_task(t)
        if not ps.get('enabled') or t.pools is None or t.exclusive or (not no_priv and t.privacy_tier != 'normal'):
            return
        reason = str(h.get('pin_reason') or '').strip()
        toks = set(PIN.parse(reason))
        hard_keep = (
            {'host_credentials', 'shared_fs_pool', 'checkpoint_resume', 'vllm_whole_card', 'huge_data'}
            if no_priv
            else {'host_credentials', 'shared_fs_pool', 'sealed_data', 'checkpoint_resume', 'vllm_whole_card', 'huge_data'}
        )
        if not toks or (toks & hard_keep) or (t.hdr or {}).get('target_hosts'):
            return
        cred_refs = script_local_cred_refs(t.script)
        if cred_refs:
            t.hdr['pin_kept_why'] = f'script references host-local credential/secret path {cred_refs[0]} (hard pin kept)'
            return
        # Never soften pool pins when executable script lines hardcode unaliased shared-FS/host paths
        unaliased_abs = script_unaliased_abs_paths(t.script, (t.hdr or {}).get('path_aliases'))
        if unaliased_abs:
            t.hdr['pin_kept_why'] = f'script contains unaliased host/shared-FS absolute path {unaliased_abs[0]} (hard pin kept)'
            return
        if any(x not in self.artifacts or not self.replicas.get(x) for x in t.artifacts_in):
            return
        if not self.relay.enabled:
            unb = self.unbundled_needs_files(t)
            if unb and any(f'work-static:{t.line}:{r}' not in self.replicas and not self.producer_of(t, r) for r in unb):
                return
        soften_why = None
        mark_private_only = False
        if no_priv and (toks & {'sealed_data', 'eval_holdout'}):
            soften_why = 'no_privacy_rules -> all reachable pools (incl. Colab) + soft prefer'
            t.privacy_tier = 'normal'
        elif 'eval_holdout' in toks:
            soften_why = 'eval_holdout -> all private non-Colab pools (privacy_tier=restricted) + soft prefer'
            mark_private_only = True
        elif 'debug_single_host' in toks:
            max_est = float(ps.get('debug_max_est_s', 3600.0))
            max_24h = int(ps.get('debug_max_24h', 2))
            if t.est_s > max_est:
                soften_why = f'debug_single_host est_s={int(t.est_s)}>{int(max_est)}'
            else:
                fk = fam_key(t)
                used = 0
                for x in list(self.tasks.values()) + [bx for bx, _ in batch]:
                    if x.id == t.id or x.pools is None or (now - x.submit_ts) >= 86400 or (x.hdr or {}).get('pin_softened'):
                        continue
                    if fam_key(x) == fk and 'debug_single_host' in PIN.parse(str((x.hdr or {}).get('pin_reason') or '')):
                        used += 1
                if used >= max_24h:
                    soften_why = f'debug_single_host 24h quota ({used}/{max_24h} for {fk})'
        elif 'vram_physical_min' in toks:
            vmin = float(ps.get('vram_min_gib', 22.0))
            if t.req.vram <= vmin:
                soften_why = f'vram_physical_min gpu_gib={t.req.vram:g}<={vmin:g} fits standard 24G+ cards'
        elif 'hw_timing_fairness' in toks and ps.get('hw_fairness_group', True):
            if not t.fairness_group:
                t.fairness_group = t.family or fam_key(t) or t.id
            soften_why = f'hw_timing_fairness -> fairness_group={t.fairness_group} + soft prefer'
        if not soften_why:
            return
        orig = sorted(t.pools)
        t.prefer = sorted(set(t.prefer or []) | set(orig))
        t.pools = None
        if mark_private_only:
            t.privacy_tier = 'restricted'
        t.hdr['pin_softened'] = dict(orig=orig, tokens=sorted(toks), why=soften_why,
                                     fairness_group=t.fairness_group or None)
        self.log('PIN_SOFTENED', task=t.id, family=t.family, orig=orig, tokens=sorted(toks), why=soften_why,
                 **({'fairness_group': t.fairness_group} if t.fairness_group else {}))

    def is_pure_gate_after(self, t, parents):
        """Return True when --after dependencies are purely logical gate/smoke/probe tasks whose outputs
        are not referenced by the child script, allowing parallel child shards to run across any pool."""
        if not parents or any(p is None for p in parents):
            return False
        if (t.hdr or {}).get('dep_local_explicit') == '1':
            return False
        sc = t.script or ''
        gate_re = re.compile(r'(?:^|[-_])(smoke|probe|preflight|canary|gate|check)(?:[-_]|$)', re.I)
        for p in parents:
            ph = p.hdr or {}
            if not (ph.get('perf_probe') or gate_re.search(p.id)):
                return False
            if p.id in sc:
                return False
            for out_rel in (ph.get('outputs') or ()):
                rel = str(out_rel).strip().lstrip('./').rstrip('/')
                if rel and rel in sc:
                    return False
        return True

    def legacy_machines_pin(self, t):
        """Return True if pool restriction came from --machines rather than explicit --pools."""
        src = (t.hdr or {}).get('pin_src')
        if src is not None:
            return src == 'machines'
        try:
            return not header(t.script or '').get('pools')
        except ValueError:
            return False

    def auto_unpin(self, now):
        """Soften legacy machine pins to soft preference after waiting PIN_UNPIN_S once ready.
        Wait time spent blocked on --after dependencies or sync_wait is never counted: countdown
        starts only from ready_ts = max(submit_ts, max(parent.finished_ts)) after all parents are done.
        Where pins need no reason (pin_gate_mode 'off', the default), they hold."""
        for t in self.tasks.values() if self.pin_gate_mode() != 'off' else ():
            if (t.state != 'pending' or not t.pools or (t.hdr or {}).get('pin_reason') or (t.hdr or {}).get('excluded')
                    or (t.hdr or {}).get('target_hosts')
                    or (t.hdr or {}).get('sync_wait') or not all(x in self.artifacts for x in t.artifacts_in)
                    or not self.legacy_machines_pin(t)
                    or script_unaliased_abs_paths(t.script, (t.hdr or {}).get('path_aliases'))):
                continue
            ps = [self.tasks.get(p) for p in t.after]
            if any(p is not None and p.state != 'done' for p in ps):
                continue
            ready_ts = max([t.submit_ts or now] + [(p.finished_ts or 0) for p in ps if p is not None])
            if now - ready_ts < PIN_UNPIN_S:
                continue
            t.hdr['pools0_pin'] = list(t.pools)
            t.prefer = sorted(set(t.prefer or []) | set(t.pools))
            t.pools = None
            self.db.put_task(t)
            self.log('auto_unpin', task=t.id, family=t.family, pools=t.hdr['pools0_pin'], waited_s=round(now - ready_ts))
            self.dirty = True
