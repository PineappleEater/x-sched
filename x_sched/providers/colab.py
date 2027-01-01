"""Colab elastic provider adapter extracted from Hub.

Encapsulates Colab-specific eligibility checks, expiry/urgency planning, failure
backoff memory, script/bundle packaging, Drive input manifests, and run payload
preparation behind the `Provider` interface while preserving 100% compatibility
with existing Hub APIs.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
import re
import tarfile
import time
from typing import Any

from ..kernel import cluster as _cluster_mod
from ..kernel.schema import header
from ..kernel.secret_names import is_secret, looks_secret
from ..kernel.workdir import placed
from .base import Provider
from .shell import ShellProvider

# ------------------------------------------------------------ Automatic Colab eligibility constants
COLAB_POOL = 'pool:drive'
COLAB_AUTO = 'colab_auto'                 # Marker cap for auto-eligible tasks (overflow only, no burn-mode priority)
COLAB_HELPERS = tuple(_cluster_mod.colab_settings().get('helpers') or ())   # shared helper scripts colab.py ships with every bundle
RC_STAGE = 76                             # colab.py exit code for upload/staging failure
RC_ENV = 79                               # colab.py exit code for remote VM env build/probe failure
COLAB_STAGE_MAX = 2                       # Consecutive stage failures before alerting
COLAB_BACKOFF_S, COLAB_BACKOFF_MAX = 600.0, 6 * 3600.0   # Exponential backoff (10m..6h) for transient Colab stage/session errors
COLAB_RELAY_POOL = _cluster_mod.colab_relay_pool()
# Configured reference inputs denied from Colab/Drive (extensible via cfg.colab_deny_inputs)
COLAB_DENY_INPUTS = _cluster_mod.colab_settings()['deny_inputs']
COLAB_MAX_UPLOAD_MIB = 100.0              # Code bundle size limit (overridable via policy colab.max_upload_mib)
COLAB_BIG = 16 * 2**20                    # Files >=16 MiB go through Drive cache instead of code bundle

_CA_VLLM = re.compile(r'vllm', re.I)
_CA_VLLM_INSTALL = re.compile(r'pip3?\s+install[^\n]*vllm', re.I)
_CA_ENV = re.compile(r'^\s*#\s*colab_env=\S+', re.M)
# Built-in defaults block only generic secret/credential patterns; dataset-specific rules come from
# cfg.privacy_hard_exclude and cfg.colab.red_patterns.
_CA_RED = re.compile(r'id_ed25519|id_rsa|\.ssh/|\.secrets/|credential|rclone[^/\s]*\.conf|(?:^|[\s"\'/=])\.env(?:\.|$|[\s"\'/])', re.I)
_CA_CRED_ONLY = re.compile(r'id_ed25519|id_rsa|\.ssh/|\.secrets/|rclone[^/\s]*\.conf|(?:^|[\s"\'/=])\.env(?:\.|$|[\s"\'/])', re.I)
# Path/label segments that keep a job off Colab. Names of secrets do as well, see secret_names.py.
_CA_SEG = re.compile(r'^(private|keys?|secrets?|\.env.*)$', re.I)
_CA_HELD_OUT = re.compile(r'^(tests?|test[-_.].*|.*[-_]tests?|holdout|held-?out)$', re.I)      # Only with script_path_guard
# Host-local absolute paths absent on Colab VMs (tasks should use $XP_WORK / $XP_DATA / relative paths)
_CA_ABS = re.compile(r'(?<![\w$}.~-])/(data|storage|home|root|mnt|nfs|opt|srv|scratch|Users|media|public|share|workspace)(/|\b)')
_CA_PATH = re.compile(r'[\w.$/{}~-]*/[\w.$/{}~-]*')
# Relative $XP_WORK and $XP_DATA references inside scripts
_CA_WORK = re.compile(r'\$\{?XP_WORK\}?/([\w./-]+)')
_CA_DATA = re.compile(r'\$\{?XP_DATA\}?/([\w.-]+)')
_CA_BLOB = re.compile(r'\.(pt|pth|ckpt|safetensors|bin|npy|npz|h5|parquet|tar|zst|zip|gz|pkl|joblib|onnx)$', re.I)
# Portable env fallback expressions (${XK_STAGE_...:-/storage/...}) are not hardcoded host paths
_ENV_FALLBACK_RE = re.compile(r'\$\{(?:XK_STAGE_[A-Za-z0-9_]+|XP_STAGE_[A-Za-z0-9_]+|XP_DATA|XP_WORK|XP_PY):-[^}]+\}')


def _match_red_patterns(text, patterns):
    """Return the first configured red-list pattern match in text, or None."""
    s = str(text or '')
    if not s or not patterns:
        return None
    for pat in patterns:
        p = str(pat or '').strip()
        if not p:
            continue
        try:
            m = re.search(p, s, re.I)
        except re.error:
            m = re.search(re.escape(p), s, re.I)
        if m:
            return m.group(0)
    return None


def script_unaliased_abs_paths(script, path_aliases=None):
    """Return unaliased host/shared-FS absolute path prefixes in executable script lines."""
    body = '\n'.join(x for x in (script or '').splitlines() if not x.lstrip().startswith('#'))
    body = _ENV_FALLBACK_RE.sub('$XP_DATA/_env_fallback', body)
    for phys in sorted((path_aliases or {}).keys(), key=len, reverse=True):
        if phys:
            body = re.sub(r'(?<![A-Za-z0-9_.\-/])' + re.escape(phys) + r'(?=$|[\s"\'/,:;)\]}])', '$XP_DATA/_aliased', body)
    seen = []
    for m in _CA_ABS.finditer(body):
        tok = m.group(0)
        if tok not in seen:
            seen.append(tok)
    return seen


def _ca_bad_path(p, held_out=False, results=()):
    """The part of a path that keeps a job off Colab, or None. A result may have a name like a secret."""
    segs = str(p).replace('\\', '/').split('/')
    bad = next((seg for seg in segs if seg and (_CA_SEG.match(seg) or (held_out and _CA_HELD_OUT.match(seg)))), None)
    if bad or any((str(p) + '/').startswith(o.rstrip('/') + '/') for o in results):
        return bad
    return segs[-1] if is_secret(str(p)) or looks_secret(str(p)) else None


def colab_static_block(t, no_privacy=False, hard_exclude=(), red_patterns=(), held_out=False):
    """Static per-task auto-Colab check; returns '' if eligible, else the first blocking reason.

    When no_privacy=True, general data/path privacy checks are relaxed while credential/SSH-key
    protection and hard_exclude patterns remain enforced. Aliased physical paths are allowed.
    """
    if not no_privacy and t.privacy_tier != 'normal':
        return f'privacy_tier={t.privacy_tier} (only normal tasks auto-eligible for Colab)'
    if t.items:
        return 'TaskArray is not supported on Colab'
    if getattr(t.req, 'gpus', 1) > 1:
        return 'Colab only supports single-GPU jobs'
    text = t.script or ''
    m = (_CA_CRED_ONLY if no_privacy else _CA_RED).search(text)
    if m:
        return f'script matches restricted credential/key pattern {m.group(0)!r} (blocked from Colab)'
    if not no_privacy and red_patterns:
        hit = _match_red_patterns(text, red_patterns)
        if hit:
            return f'script matches configured Colab red_patterns {hit!r}'
    if hard_exclude:
        tl = text.lower()
        for pat in hard_exclude:
            if pat and pat in tl:
                return f'script matches privacy_hard_exclude pattern {pat!r} (blocked from Colab/Drive)'
    try:
        h = header(text)
    except ValueError as e:
        return f'failed to parse script header: {e}'
    outs = h.get('outputs') or []       # Optional; when omitted, Colab collects files modified after t0
    for o in outs:
        if o.startswith('/') or '..' in o.split('/') or (not no_privacy and _ca_bad_path(o, held_out, outs)):
            return f'invalid outputs path for Colab: {o}'
    hdr = t.hdr or {}
    code = [c.rstrip('/') for c in (hdr.get('code') or []) if c]
    nf = [n.rstrip('/') for n in (hdr.get('needs_files') or []) if n]
    if not hdr.get('code_sha') or not code:
        return 'missing code snapshot (code_sha): code cannot be shipped to Colab'
    for n in nf:
        if n not in COLAB_HELPERS and not any(n == c or n.startswith(c + '/') for c in code):
            return f'needs_files {n} is outside code snapshot (# code=): unavailable on Colab'
    if hard_exclude:
        for p in list(t.artifacts_in) + code + nf + outs:
            pl = str(p or '').lower()
            for pat in hard_exclude:
                if pat and pat in pl:
                    return f'path/label {p} matches privacy_hard_exclude pattern {pat!r} (blocked from Colab/Drive)'
    if not no_privacy:
        for p in list(t.artifacts_in) + code + nf + outs:
            bad = _ca_bad_path(p, held_out, () if p in nf or p in t.artifacts_in else outs) or (_CA_RED.search(p) and p) or (_match_red_patterns(p, red_patterns) and p)
            if bad:
                return f'needs/code path {p} matches privacy blocklist ({bad})'
        for tok in _CA_PATH.findall(text):
            if tok.startswith('#!'):
                continue
            bad = _ca_bad_path(tok, held_out, outs)
            if bad:
                return f'script path {tok} matches restricted segment {bad!r}'
    elif bad := next((p for p in [*t.artifacts_in, *nf] if is_secret(str(p))), ''):
        return f'the name of the input {bad} is one of a credential (blocked from Colab)'
    unaliased_abs = script_unaliased_abs_paths(text, hdr.get('path_aliases'))
    if unaliased_abs:
        return f'script references host absolute path {unaliased_abs[0]} (unavailable on Colab; use $XP_WORK/$XP_DATA)'
    # Relative $XP_WORK reads are validated dynamically in colab_auto_check against relay/hub-host copies.
    return ''


def colab_work_reads(t):
    """Relative $XP_WORK input paths read by the task (excluding its own outputs and helper scripts)."""
    from ..kernel import relay as _R
    hdr = t.hdr or {}
    try:
        decl = hdr.get('outputs') if hdr.get('outputs') is not None else (header(t.script or '').get('outputs') or [])
    except ValueError:
        decl = []
    outs = _R.outputs_of(t.script, decl)
    return [r for r in _R.inputs_of(t.script, outs, hdr.get('code') or [])[1] if r not in COLAB_HELPERS]


def colab_denied(rel, extra=(), red_patterns=(), held_out=False):
    """Check whether an input path matches Colab privacy rules or configured deny lists; returns reason or ''."""
    rel = str(rel)
    red_m = _CA_RED.search(rel)
    bad = _ca_bad_path(rel, held_out) or (red_m and red_m.group(0)) or _match_red_patterns(rel, red_patterns)
    if bad:
        return f'privacy blocklist ({bad})'
    for d in tuple(COLAB_DENY_INPUTS) + tuple(extra or ()):
        d = d.strip('/')
        if d and (rel == d or rel.startswith(d + '/') or d.startswith(rel.rstrip('/') + '/')):
            return f'denied input {d} (blocked from Colab/Drive)'
    return ''


def script_data_mounts(text):
    """Extract $XP_DATA/<mount> directory names referenced in executable script lines."""
    body = '\n'.join(x for x in (text or '').splitlines() if not x.lstrip().startswith('#'))
    return frozenset(_CA_DATA.findall(body))


class ColabProvider(Provider):
    """Provider adapter encapsulating all Colab-specific Hub logic."""

    name: str = 'colab'
    pool: str = COLAB_POOL

    def __init__(
        self,
        hub: Any = None,
        *,
        cfg: dict | None = None,
        policy: dict | None = None,
        fail_path: str | None = None,
        shell: ShellProvider | None = None,
    ):
        self._hub = hub
        self._cfg_local = cfg if cfg is not None else {}
        self._policy_local = policy if policy is not None else {}
        self._shell = shell or ShellProvider(name='colab-shell', pool=COLAB_POOL, cfg=self._cfg)
        self.fail_path = fail_path or ''
        self.fail: dict[str, dict] = {}
        if self.fail_path:
            try:
                with open(self.fail_path) as f:
                    self.fail = json.load(f)
            except (OSError, ValueError):
                self.fail = {}
        self.auto: frozenset[str] = frozenset()
        self.why: dict[str, str] = {}
        self._static: dict = {}
        self._pkg: dict = {}
        self._expiry_cache: tuple[float, dict | None] = (0.0, None)

    @property
    def _cfg(self) -> dict:
        return self._hub.cfg if self._hub is not None else self._cfg_local

    @property
    def _policy(self) -> dict:
        return self._hub.policy if self._hub is not None else self._policy_local

    def _log(self, ev: str, **kw) -> None:
        if self._hub is not None:
            self._hub.log(ev, **kw)

    def _alert(self, msg: str, where: str = 'colab') -> None:
        if self._hub is not None:
            self._hub.alert(msg, where)

    def _mark_dirty(self) -> None:
        if self._hub is not None:
            self._hub.dirty = True

    def _no_privacy_rules(self) -> bool:
        if self._hub is not None:
            return self._hub.no_privacy_rules()
        return bool(
            self._cfg.get('no_privacy_rules')
            or (self._policy or {}).get('no_privacy_rules')
            or (((self._policy or {}).get('colab') or {}).get('no_privacy_rules'))
        )

    def _privacy_hard_exclude(self) -> tuple[str, ...]:
        if self._hub is not None:
            return self._hub.privacy_hard_exclude()
        pats = []
        for src in (
            self._cfg.get('privacy_hard_exclude') or (),
            (self._policy or {}).get('privacy_hard_exclude') or (),
        ):
            for x in src:
                s = str(x or '').strip().lower()
                if s and s not in pats:
                    pats.append(s)
        return tuple(pats)

    def _is_hard_excluded_text(self, text) -> bool:
        if self._hub is not None:
            return self._hub.is_hard_excluded_text(text)
        tl = str(text or '').lower()
        return bool(tl) and any(pat in tl for pat in self._privacy_hard_exclude())

    def _is_hard_excluded_artifact(self, aid, art=None) -> bool:
        if self._hub is not None:
            return self._hub.is_hard_excluded_artifact(aid, art)
        return self._is_hard_excluded_text(aid)

    def _is_hard_excluded_task(self, t) -> bool:
        if self._hub is not None:
            return self._hub.is_hard_excluded_task(t)
        return self._is_hard_excluded_text(getattr(t, 'script', ''))

    def _replicas(self) -> dict:
        return self._hub.replicas if self._hub is not None else {}

    def _artifacts(self) -> dict:
        return self._hub.artifacts if self._hub is not None else {}

    def _pool_of(self) -> dict:
        return self._hub.pool_of if self._hub is not None else {}

    def _env_tag(self, t) -> str:
        return self._hub.env_tag(t) if self._hub is not None else ((t.hdr or {}).get('env') or '')

    def _code_path(self, sha: str) -> str:
        if self._hub is not None:
            return self._hub.code_path(sha)
        return os.path.join(os.path.expanduser(self._cfg.get('code_dir', '~/.xkernel/code')), sha + '.tgz')

    def _is_portable(self, t) -> bool:
        return self._hub.is_portable(t) if self._hub is not None else False

    def _work_inputs(self, t):
        return self._hub.work_inputs(t) if self._hub is not None else ()

    def _stageable(self, x, art) -> bool:
        return self._hub.stageable(x, art) if self._hub is not None else False

    def _relay_reachable(self, pool: str) -> bool:
        return bool(self._hub is not None and self._hub.relay.reachable(pool))

    def _fam_has_success(self, fam: str) -> bool:
        return self._hub.fam_has_success(fam) if self._hub is not None else False

    # ------------------------------------------------------------ Provider interface methods
    def colab_red_patterns(self):
        """Return configured Colab red-list patterns from hub cfg, live policy, and cluster settings."""
        pats = []
        for src in (
            (self._cfg.get('colab') or {}).get('red_patterns') or (),
            self._cfg.get('colab_red_patterns') or (),
            ((self._policy or {}).get('colab') or {}).get('red_patterns') or (),
            _cluster_mod.colab_settings().get('extra_red_patterns') or (),
        ):
            for x in src:
                s = str(x or '').strip()
                if s and s not in pats:
                    pats.append(s)
        return tuple(pats)

    def expiry_plan(self, policy: dict | None = None, now: float | None = None) -> dict:
        """Compute FIFO expiry-driven urgency and weight: every tranche must be exhausted `lead_days` (default 10d) before expiry."""
        tnow = time.time() if now is None else float(now)
        pol = self._policy if policy is None else policy
        cp = (pol or {}).get('colab') or {}
        lead = max(0.0, float(cp.get('exhaust_lead_days', self._cfg.get('colab_exhaust_lead_days', 10.0))))
        cap = max(0.1, float(cp.get('max_cu_h', self._cfg.get('colab_max_cu_h', 10.61))))
        tranches = cp.get('tranches')
        if tranches is None:
            cached_ts, cached_plan = self._expiry_cache
            if cached_plan is not None and abs(tnow - cached_ts) < 30.0:
                return cached_plan
            tpath = self._cfg.get('colab_tranches_path') or cp.get('tranches_file')
            if not tpath and self._cfg.get('policy_path'):
                pp = os.path.expanduser(str(self._cfg['policy_path']))
                tpath = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(pp))), '_dashboard', 'colab-tranches.json')
            if tpath:
                try:
                    with open(os.path.expanduser(str(tpath))) as f:
                        tranches = (json.load(f) or {}).get('tranches') or []
                except (OSError, ValueError):
                    tranches = []
            else:
                tranches = []
        active = []
        for b in tranches or ():
            try:
                rem = float(b.get('remaining_cu') or 0.0)
                exp_s = str(b.get('expires_at') or '')
                if rem <= 1e-6 or not exp_s:
                    continue
                dt = datetime.fromisoformat(exp_s.replace('Z', '+00:00'))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone(timedelta(hours=8)))
                active.append((dt.timestamp(), rem, b))
            except (ValueError, TypeError):
                continue
        active.sort(key=lambda x: x[0])
        if not active:
            plan = dict(lead_days=lead, max_cu_h=cap, total_remaining_cu=0.0, required_cu_h=0.0,
                        pressure=0.0, urgency=0.0, score_mult=1.0, burn=False, open_a100=False,
                        ignore_cu_floor=False, nearest_tranche=None, nearest_deadline=None, days_to_deadline=None)
        else:
            cum_cu, max_req, min_days, nearest_id, nearest_dl = 0.0, 0.0, None, None, None
            for exp_ts, rem, b in active:
                cum_cu += rem
                dl_ts = exp_ts - lead * 86400.0
                days_dl = (dl_ts - tnow) / 86400.0
                req_h = cum_cu / max((dl_ts - tnow) / 3600.0, 1.0)
                if req_h > max_req:
                    max_req = req_h
                if min_days is None or days_dl < min_days:
                    min_days = days_dl
                    nearest_id = b.get('id')
                    nearest_dl = datetime.fromtimestamp(dl_ts, timezone(timedelta(hours=8))).date().isoformat()
            pressure = max_req / cap
            if min_days <= 0.0:
                tf = 1.0
            elif min_days <= 7.0:
                tf = 0.70 + 0.30 * (1.0 - min_days / 7.0)
            elif min_days <= 30.0:
                tf = 0.25 + 0.45 * (1.0 - (min_days - 7.0) / 23.0)
            else:
                tf = max(0.05, 0.25 * (30.0 / min_days))
            urg = round(max(min(pressure, 2.0), tf), 4)
            if urg >= 0.85:
                mult = 0.005
            elif urg >= 0.35:
                mult = round(min(0.20, 0.05 / urg), 4)
            elif urg >= 0.12:
                mult = round(max(0.25, 1.0 - 2.0 * urg), 4)
            else:
                mult = 1.0
            plan = dict(lead_days=lead, max_cu_h=cap, total_remaining_cu=round(cum_cu, 4),
                        required_cu_h=round(max_req, 3), pressure=round(pressure, 4), urgency=urg,
                        score_mult=mult, burn=(urg >= 0.35), open_a100=((urg >= 0.50) or (max_req > 3.88)),
                        ignore_cu_floor=((min_days <= 14.0) or (pressure >= 0.35)),
                        nearest_tranche=nearest_id, nearest_deadline=nearest_dl,
                        days_to_deadline=round(min_days, 2))
        if cp.get('tranches') is None:
            self._expiry_cache = (tnow, plan)
        return plan

    def colab_expiry_plan(self, now=None):
        return self.expiry_plan(policy=self._policy, now=now)

    def eligible(self, task: Any, ctx: dict | None = None) -> str:
        """Evaluate Colab eligibility using `ctx` (pools, req, policy, slot_max, extra_in, now, mode)."""
        c = ctx or {}
        cp = c.get('policy')
        if cp is None:
            cp = (self._policy or {}).get('colab') or {}
        now = c.get('now')
        if c.get('mode') == 'hard' or 'colab' in (getattr(task, 'requires_cap', None) or ()):
            return self.colab_hard_block(task, cp, now=now)
        pools = c.get('pools')
        rq = c.get('req', getattr(task, 'req', None))
        slot_max = float(c.get('slot_max', 0.0))
        extra_in = c.get('extra_in', ())
        return self.colab_auto_check(task, pools, rq, cp, slot_max, extra_in=extra_in, now=now)

    def prepare_run(self, task: Any, slot: Any, cmd: dict) -> dict:
        """Prepare agent `run` payload for a Colab slot."""
        if not self.matches_slot(slot):
            return cmd
        nfiles = list(cmd.get('needs_files') or [])
        nfiles += [r for r in self.colab_needs(task) if r not in nfiles]
        cmd['needs_files'] = nfiles
        cmd['script'] = self.colab_script(task)
        cmd['env'] = ''
        cmd['env_sha'] = ''
        cmd['env_path'] = ''
        cmd['drive_inputs'] = self.drive_manifest(task)
        return cmd

    def acquire(self, slot: Any) -> dict:
        self._shell.cfg = self._cfg
        return self._shell.acquire(slot)

    def release(self, slot: Any) -> dict:
        self._shell.cfg = self._cfg
        return self._shell.release(slot)

    def solver_params(self, policy: dict | None = None, now: float | None = None) -> dict:
        pol = self._policy if policy is None else policy
        cp = (pol or {}).get('colab') or {}
        plan = self.expiry_plan(policy=pol, now=now)
        return dict(
            colab_min_gain_s=float(cp.get('min_gain_s', 600)),
            colab_upload_s=float(cp.get('upload_s', 60)),
            colab_urgency=plan['urgency'],
            colab_score_mult=plan['score_mult'],
            colab_open_a100=plan['open_a100'],
            colab_burn=bool(cp.get('burn_mode', False)) or bool(plan['burn']),
            colab_expiry_plan=plan,
            colab_relay_pool=self._cfg.get('colab_relay_pool', COLAB_RELAY_POOL),
        )

    # ------------------------------------------------------------ Colab-specific Hub logic
    def colab_auto_failed(self, t, a, now):
        """Permanently disable auto-Colab for a family after a task-code failure on Colab (excluding transient stage/env errors)."""
        if (not t or self._pool_of().get(a.host) != COLAB_POOL or 'colab' in (t.requires_cap or []) or a.rc in (RC_STAGE, RC_ENV)
                or not (a.state == 'failed' or (a.state == 'lost' and a.reason.startswith(('lost: needs_files', 'lost: code snapshot'))))):
            return
        fam = t.family or t.id
        old = self.fail.get(fam) or {}
        if old and old.get('blocked', True) and old.get('kind') == 'auto':
            return
        self.fail[fam] = dict(ts=round(now), task=t.id, attempt=a.id, line=t.line, reason=(a.reason or '')[:200],
                              kind='auto', blocked=True)
        self.save_colab_fail()
        self._log('COLAB_AUTO_FAIL', family=fam, task=t.id, reason=(a.reason or '')[:200])
        self._alert(f"Family {fam} ({t.line}) failed on auto-Colab ({a.id}: {(a.reason or '')[:80]}); "
                    f"disabled auto-Colab for this family (local hosts unaffected). Reset after fixing: xctl family colab-reset {fam}")

    def colab_stage_result(self, t, a, now):
        """Track transient Colab stage/env/session failures with exponential backoff (10m..6h); clears on first normal run."""
        if not t or self._pool_of().get(a.host) != COLAB_POOL or a.state not in ('failed', 'lost', 'done'):
            return False
        fam = t.family or t.id
        rec = self.fail.get(fam)
        env = a.state == 'failed' and (a.rc in (RC_ENV, 42) or (a.reason or '').startswith('IMPORT_ERR'))
        stage = env or (a.state == 'failed' and a.rc == RC_STAGE) or (a.state == 'lost' and 'remote session unavailable' in (a.reason or ''))
        if not stage:
            if rec and rec.get('kind') in ('stage', 'env'):     # Remote task actually executed; clear stage/env backoff
                self.fail.pop(fam)
                self.save_colab_fail()
            return False
        if rec and rec.get('kind') == 'auto':
            return True                                    # Preserve permanent auto-Colab block
        rec = self.fail.setdefault(fam, dict(kind='stage', blocked=False, stage_n=0))
        rec['stage_n'] = n = int(rec.get('stage_n', 0)) + 1
        rec.update(ts=round(now), task=t.id, attempt=a.id, line=t.line, reason=(a.reason or '')[:200], kind='env' if env else 'stage')
        rec.pop('blocked', None)
        back = min(COLAB_BACKOFF_S * 2 ** (n - 1), COLAB_BACKOFF_MAX)
        rec['until'] = round(now + back)
        what = 'VM env build/probe failure' if env else 'upload/staging or session error'
        msg = (f"Family {fam} ({t.line}) hit {n} consecutive Colab {what} (latest {a.id}: {rec['reason'][:80]}); "
               f"backing off Colab for {back / 60:.0f} min (until {time.strftime('%H:%M', time.localtime(now + back))}), local hosts unaffected. "
               f"Clears on first success or run: xctl family colab-reset {fam}")
        self._log('COLAB_STAGE_BACKOFF', family=fam, line=t.line, n=n, task=t.id, reason=rec['reason'], until=rec['until'])
        if n >= COLAB_STAGE_MAX or env:                 # Alert on env errors or repeated stage failures
            print(json.dumps(dict(event='COLAB_STAGE_BACKOFF', family=fam, msg=msg), ensure_ascii=False), flush=True)
            self._alert(msg)
        self.save_colab_fail()
        return True

    def colab_blocked(self, fam, auto=True, now=None):
        """Return True if family is currently blocked from Colab (auto=True includes permanent auto-fail; auto=False checks backoff only)."""
        rec = self.fail.get(fam)
        if not rec:
            return False
        if rec.get('kind') == 'auto':
            return auto and rec.get('blocked', True)
        if 'until' in rec:
            return (time.time() if now is None else now) < rec['until']
        return bool(rec.get('blocked', False))

    def colab_block_text(self, fam, now=None):
        r = self.fail.get(fam) or {}
        if r.get('kind') == 'auto':
            return f"family {fam} failed on auto-Colab ({r.get('reason', '')[:80]}); auto-Colab disabled; reset via xctl family colab-reset {fam}"
        left = (r.get('until') or 0) - (time.time() if now is None else now)
        what = 'VM env build failures' if r.get('kind') == 'env' else 'upload/staging or session errors'
        return (f"family hit {r.get('stage_n', COLAB_STAGE_MAX)} consecutive Colab {what} ({r.get('reason', '')[:60]}), "
                + (f'backing off ({left / 60:.0f} min remaining)' if left > 0 else 'paused') + f'; reset via xctl family colab-reset {fam}')

    def colab_work(self, t):
        """The directory of a job in the workspace of the hub host, from where its files are sent to the VM."""
        return os.path.join(os.path.expanduser(self._cfg.get('colab_work', '~/workspace')), (t.hdr or {}).get('place') or '')

    def _comes_with_code(self, t, rel):
        hdr = t.hdr or {}
        sha, roots = hdr.get('code_sha') or getattr(t, 'code_sha', ''), [str(c).strip('/') for c in hdr.get('code') or ()]
        if sha and '.' in roots and self._hub is not None:   # the whole project, apart from its data
            return rel in self._hub.code_members(sha)
        return bool(sha) and any(c and (rel == c or rel.startswith(c + '/')) for c in roots)

    def colab_pkg_mib(self, t):
        """Estimate Colab code bundle size in MiB (excluding Drive inputs), cached per task code signature."""
        hdr = t.hdr or {}
        code = sorted({x.strip().strip('/') for x in hdr.get('code') or [] if x and x.strip()})
        extra = sorted({x.strip().strip('/') for x in list(hdr.get('needs_files') or []) + self.colab_needs(t, existing=False) if x and x.strip()})
        key = (hdr.get('code_sha') or '', tuple(code), tuple(extra), hdr.get('place') or '')
        if key in self._pkg:
            return self._pkg[key]
        snap, work = None, self.colab_work(t)
        if hdr.get('code_sha') and os.path.exists(self._code_path(hdr['code_sha'])):
            try:
                with tarfile.open(self._code_path(hdr['code_sha'])) as tf:
                    snap = sum(m.size for m in tf.getmembers() if m.isfile())
            except (OSError, tarfile.TarError):
                snap = None

        def small(paths):
            tot = 0
            for rel in paths:
                q = os.path.join(work, rel)
                walk = os.walk(q) if os.path.isdir(q) else [(os.path.dirname(q), [], [os.path.basename(q)])] if os.path.isfile(q) else []
                for dpath, _ds, fs in walk:
                    if '__pycache__' in dpath:
                        continue
                    for f in fs:
                        try:
                            sz = os.path.getsize(os.path.join(dpath, f))
                        except OSError:
                            continue
                        if sz < COLAB_BIG:
                            tot += sz
            return tot
        if snap is not None:
            under = lambda r: any(r == c or r.startswith(c + '/') for c in code)
            tot = snap + (small([x for x in extra if not under(x)]) if os.path.isdir(work) else 0)
        elif os.path.isdir(work) and (code or extra):
            tot = small(sorted(set(code) | set(extra)))
        else:
            tot = None
        self._pkg[key] = None if tot is None else round(tot / 2**20, 1)
        return self._pkg[key]

    def colab_needs(self, t, existing=True):
        """Relative $XP_WORK inputs to bundle from hub-host for Colab (excluding code snapshot)."""
        rels = list(colab_work_reads(t))
        if self._is_portable(t):
            for _aid, kind, rr, _pid in self._work_inputs(t):
                if kind == 'work-static':
                    here = f"{(t.hdr or {}).get('place') or ''}/"
                    rels += [r for r in (x.removeprefix(here) for x in rr if here == '/' or x.startswith(here)) if r not in rels]
        rels = [r for r in rels if not self._comes_with_code(t, r)]
        if self._no_privacy_rules():
            rels = [r for r in dict.fromkeys(rels) if not self._is_hard_excluded_text(r) and not _CA_CRED_ONLY.search(str(r)) and not is_secret(str(r))]
        else:
            deny = tuple(self._cfg.get('colab_deny_inputs') or ())
            red_pats = self.colab_red_patterns()
            rels = [r for r in dict.fromkeys(rels) if not colab_denied(r, deny, red_pats, self._cfg.get('script_path_guard'))]
        if existing:
            w = self.colab_work(t)
            rels = [r for r in rels if os.path.exists(os.path.join(w, r))]
        return rels

    def colab_script(self, t):
        """Prepare script copy for Colab dispatch (inject # env=, # xk_code=, # xk_code_sha=, and rewrite aliased paths)."""
        text, add = t.script or '', []
        try:
            h = header(text)
        except ValueError:
            h = {}
        tag = self._env_tag(t)
        if tag and h.get('env') != tag:
            add.append(f'# env={tag}')
        hdr = t.hdr or {}
        aliases = hdr.get('path_aliases') or {}
        replicas = self._replicas()
        for phys, aid in sorted(aliases.items(), key=lambda kv: -len(kv[0])):
            rep = (replicas.get(aid) or {}).get(COLAB_POOL)
            if phys and rep and phys in text:
                mount = rep.partition('@')[2] or aid
                text = re.sub(r'(?<![A-Za-z0-9_.\-/])' + re.escape(phys) + r'(?=$|[\s"\'/,:;)\]}])',
                              lambda _, m=mount: f'$XP_DATA/{m}', text)
        if hdr.get('code_sha') and hdr.get('code'):
            add += [f"# xk_code={','.join(c.strip().strip('/') for c in hdr['code'] if c)}", f"# xk_code_sha={hdr['code_sha']}"]
        if not add:
            return text
        lines = text.split('\n')
        at = 1 if lines and lines[0].startswith('#!') else 0
        return '\n'.join(lines[:at] + add + lines[at:])

    def colab_env_block(self, tag):
        """Verify locked env spec under envs/<tag>/ (lock.txt, python_version, probe.py, build_env.sh, and hosts.json) for Colab."""
        d = self._cfg.get('envs_dir') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'envs')
        miss = [f for f in ('lock.txt', 'python_version', 'probe.py') if not os.path.isfile(os.path.join(d, tag, f))]
        if miss or not os.path.isfile(os.path.join(d, 'build_env.sh')):
            return f'env {tag} lock spec is incomplete (envs/{tag}/ missing {",".join(miss) or "build_env.sh"}); cannot build on Colab'
        try:
            with open(os.path.join(d, tag, 'hosts.json')) as f:
                hj = (json.load(f) or {}).get('colab') or {}
            if hj.get('status') == 'unsupported':
                return f'env {tag} is marked unsupported on colab in hosts.json: {hj.get("reason", "")[:80]}'
        except (OSError, ValueError):
            pass
        return ''

    def colab_hard_block(self, t, cp, now=None):
        """Hard eligibility checks required for all Colab tasks (both explicit and auto-eligible); returns '' if allowed."""
        if self._is_hard_excluded_task(t):
            return 'matches privacy_hard_exclude (blocked from Colab/Drive)'
        fam = t.family or t.id
        if self.colab_blocked(fam, auto=False, now=now):
            return self.colab_block_text(fam, now)
        artifacts, replicas = self._artifacts(), self._replicas()
        for x in t.artifacts_in:            # Dataset artifacts must have a pool:drive replica; work:/env: inputs are relayed/rebuilt
            art = artifacts.get(x)
            if art is not None and art.kind not in ('work', 'work-static', 'env') and COLAB_POOL not in replicas.get(x, {}):
                return f'needs label {x} has no pool:drive replica (available on: {",".join(sorted(replicas.get(x, {}))) or "none"})'
        tag = self._env_tag(t)
        if tag:
            eb = self.colab_env_block(tag)
            if eb:
                return eb
        mib, cap = self.colab_pkg_mib(t), float(cp.get('max_upload_mib', COLAB_MAX_UPLOAD_MIB))
        if mib is not None and mib > cap:
            return f'Colab code bundle is ~{mib:.0f} MiB > limit {cap:.0f} MiB (narrow # code= to source files; stage large files via Drive)'
        text = t.script or ''
        if _CA_VLLM.search(text) and not (_CA_ENV.search(text) or _CA_VLLM_INSTALL.search(text) or tag):
            return 'task uses vLLM which is not in default Colab image; install in script or declare # env=<tag> / # colab_env=<env>'
        return ''

    def save_colab_fail(self):
        if not self.fail_path:
            return
        tmp = self.fail_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.fail, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.fail_path)

    def reset_family(self, family: str) -> dict:
        gone = self.fail.pop(family, None) if family else None
        if gone:
            self.save_colab_fail()
            self._mark_dirty()
            self._log('COLAB_AUTO_RESET', family=family)
        return dict(family=family, reset=bool(gone), colab_fail=self.fail)

    def colab_auto_check(self, t, pools, rq, cp, slot_max, extra_in=(), now=None):
        """Check automatic Colab overflow eligibility for a ready task; returns '' if eligible, else the first blocking reason."""
        if 'colab' in (t.requires_cap or []):
            return 'already declares requires_cap=colab (explicit Colab mode)'
        if cp.get('enabled') is False or cp.get('auto', True) is False:
            return 'policy colab.enabled/auto is disabled'
        if (cp.get('auto_lines') or {}).get(t.line, True) is False:
            return f'auto-Colab disabled for line {t.line} (policy colab.auto_lines)'
        if not slot_max:
            return 'no Colab GPU slots configured'
        if pools is not None and COLAB_POOL not in pools:
            return f'pinned to {sorted(pools)}, excluding pool:drive'
        fam = t.family or t.id
        if self.colab_blocked(fam, now=now):
            return self.colab_block_text(fam, now)
        plan = self.colab_expiry_plan(now)
        if cp.get('require_local_smoke') and plan.get('urgency', 0.0) < 0.50 and not self._fam_has_success(fam):
            return f'family {fam} has no local success sample yet (colab.require_local_smoke gate)'
        if not (rq.vram > 0 or t.exclusive):
            return 'Colab only runs GPU tasks'
        if rq.vram > slot_max + 1e-9:
            return f'requested VRAM {rq.vram:g} GiB > max Colab card {slot_max:g} GiB'
        if self._is_hard_excluded_task(t):
            return 'matches privacy_hard_exclude (blocked from Colab/Drive)'
        no_priv = self._no_privacy_rules()
        hard_ex = self._privacy_hard_exclude()
        red_pats = () if no_priv else self.colab_red_patterns()
        artifacts, replicas = self._artifacts(), self._replicas()
        for x in t.artifacts_in:
            art = artifacts.get(x)
            if art is None:
                return f'needs label {x} is not registered'
            if self._is_hard_excluded_artifact(x, art):
                return f'needs label {x} matches privacy_hard_exclude (blocked from Colab/Drive)'
            if not no_priv and art.privacy_tier != 'normal':
                return f'needs label {x} has privacy_tier={art.privacy_tier}'
            if COLAB_POOL not in replicas.get(x, {}) and art.kind not in ('work', 'work-static', 'env'):
                return f'needs label {x} has no pool:drive replica (available on: {",".join(sorted(replicas.get(x, {}))) or "none"})'
        ckey = (t.id, no_priv, hard_ex, red_pats)
        r = self._static.get(ckey)
        if r is None:
            r = self._static[ckey] = (
                colab_static_block(t, no_priv, hard_ex, red_pats, self._cfg.get('script_path_guard')),
                script_data_mounts(t.script),
                tuple(colab_work_reads(t)),
            )
        if r[0]:
            return r[0]
        mounts = {(replicas[x][COLAB_POOL].partition('@')[2] or x) for x in t.artifacts_in if COLAB_POOL in replicas.get(x, {})}
        miss = sorted(r[1] - mounts)
        if miss:
            return f'script reads $XP_DATA/{miss[0]}, but no needs label has a Drive replica mounted at that name'
        deny = () if no_priv else tuple(self._cfg.get('colab_deny_inputs') or ())
        ok_rels = []
        for x in extra_in:
            if x.startswith('env:'):
                continue                                   # Rebuilt on Colab VM from envs/<tag> lock spec
            art = artifacts.get(x)
            if art is None:
                return f'input {x} is not registered yet (measuring)'
            if self._is_hard_excluded_artifact(x, art):
                return f'input {x} matches privacy_hard_exclude (blocked from Colab/Drive)'
            if not no_priv and art.privacy_tier != 'normal':
                return f'input {x} has privacy_tier={art.privacy_tier} (restricted from Colab)'
            if not no_priv:
                for rel in list(art.rels or []) or [x.split(':', 2)[-1]]:
                    d = colab_denied(rel, deny, red_pats, self._cfg.get('script_path_guard'))
                    if d:
                        return f'input {x} blocked by {d}'
            reps = replicas.get(x) or {}
            if COLAB_RELAY_POOL not in reps and not (self._stageable(x, art) and any(self._relay_reachable(p) for p in reps)):
                return f'input {x} is not on hub-host and cannot be relayed (replicas: {",".join(sorted(reps)) or "none"})'
            ok_rels += list(art.rels or [])
        w = self.colab_work(t)
        for rel in r[2]:
            if not no_priv:
                d = colab_denied(rel, deny, red_pats, self._cfg.get('script_path_guard'))
                if d:
                    return f'script reads $XP_WORK/{rel}, blocked by {d}'
            if self._comes_with_code(t, rel):
                continue
            where, = placed(t.hdr, [rel])
            if not (any(where == o or where.startswith(o.rstrip('/') + '/') for o in ok_rels) or os.path.exists(os.path.join(w, rel))):
                return f'script reads $XP_WORK/{rel}, which is missing on hub-host and has no registered upstream/static replica'
        return self.colab_hard_block(t, cp, now)

    def drive_manifest(self, t):
        """Build Colab Drive input specs ('<remote_path>:data/<mount>') from pool:drive replicas (supports path@mount)."""
        out = []
        replicas = self._replicas()
        for x in t.artifacts_in:
            rep = replicas.get(x, {}).get(COLAB_POOL)
            if rep:
                path, _, mount = rep.partition('@')
                out.append(f'{path}:data/{mount or x}')
        return out
