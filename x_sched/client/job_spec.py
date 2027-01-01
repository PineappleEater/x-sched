"""From flags and plan files to the jobs that the Hub gets."""
import argparse
import json
import os
import re
import sys


PLAN_META_KEYS = ('issuer', 'watch_eta', 'on_timeout')
GATE_FLAGS = ('kind', 'kind_exempt', 'packed', 'pack_rng', 'pack_exempt', 'ckpts', 'parent_ckpts', 'ckpt_exempt', 'workers',
              'concurrency', 'concurrency_exempt', 'perf_receipt', 'perf_exempt', 'perf_probe', 'vram_exempt', 'probe_exempt',
              'perf_lint_exempt', 'stream_predictions')       # Must match perf_gate.GATE_KEYS


def _gate_mod(name):
    """Import an efficiency-gate module from the x_sched.gates package (perf_gate, pin_policy, halving, ...)."""
    import importlib
    return importlib.import_module(f'..gates.{name}', __package__)


class Several(argparse.Action):
    """An option for several values, with commas between them. The option can also be repeated, and none of them is lost."""

    def __call__(self, parser, namespace, values, option_string=None):
        before = getattr(namespace, self.dest)
        setattr(namespace, self.dest, f'{before},{values}' if before else values)


def submit_args(p):
    p.add_argument('--name', required=True)
    p.add_argument('--script')
    p.add_argument('--cmd')
    for k in ('--needs', '--machines', '--after', '--pools', '--requires-cap', '--outputs', '--code', '--needs-files'):
        p.add_argument(k, action=Several)
    for k in ('--card', '--line', '--why', '--pin-reason', '--probe', '--util-waiver', '--item-proto', '--fairness-group', '--privacy', '--workdir',
              '--halving', '--issuer', '--agent', '--session', '--watch-eta', '--on-timeout') + tuple('--' + g.replace('_', '-') for g in GATE_FLAGS):
        p.add_argument(k)
    p.add_argument('--priority', type=int, help='Priority (smaller number = higher priority: 1=urgent, 3/5=normal, 9=low)')
    for k in ('--cpu', '--cpu-max', '--max-retries', '--array', '--max-workers', '--smoked', '--gpus'):
        p.add_argument(k, type=int)
    for k in ('--gpu-gib', '--est-h', '--host-mem-gib', '--smoke-util', '--sm'):
        p.add_argument(k, type=float)
    for k in ('--anywhere', '--resumable', '--filler', '--exclusive-gpu', '--auto-promote'):
        p.add_argument(k, action='store_true')


def _warn_priority_polarity(priority, *, op='submit', task='', script=''):
    """Warn when callers pass priority > 10 (x-sched uses smaller number = higher priority)."""
    val = priority
    if val is None and script:
        m = re.search(r'(?m)^#\s*priority\s*=\s*(-?\d+)\b', script)
        if m:
            val = int(m.group(1))
    if val is None:
        return ''
    try:
        iv = int(val)
    except (TypeError, ValueError):
        return ''
    if iv <= 10:
        return ''
    who = f' {task}' if task else ''
    msg = (
        f'[xctl hint] x-sched priority uses smaller-is-higher (1=urgent, 3/5=normal, 9=low); '
        f'{op}{who} priority={iv} ranks BELOW smaller numbers. Use 1 or 2 to raise priority.'
    )
    print(msg, file=sys.stderr)
    return msg


def spec_from_args(a, filler=False):
    """Build a submit spec from CLI options (--machines is a hard whitelist unless --anywhere is set;
    --probe/--smoke-util/--util-waiver are accepted as no-ops for backwards compatibility)."""
    if bool(a.script) == bool(a.cmd):
        raise SystemExit('submit: give exactly one of --script / --cmd')
    from ..kernel.schema import header
    try:
        script = open(a.script).read() if a.script else f'#!/usr/bin/env bash\nset -e\ncd "$XP_WORK"\n{a.cmd}\n'
        header(script)
    except (OSError, ValueError) as e:
        raise SystemExit(f'submit: {e}' if isinstance(e, OSError) else f'submit: {a.script or "--cmd"}: {e}') from None
    h = dict(gpu_gib=a.gpu_gib, gpus=a.gpus, cpu=a.cpu, priority=a.priority, line=a.line, card=a.card, est_h=a.est_h, host_mem_gib=a.host_mem_gib,
             max_retries=a.max_retries, why=a.why, pin_reason=a.pin_reason, items=a.array, item_proto=a.item_proto,
             fairness_group=a.fairness_group, privacy=a.privacy, max_workers=a.max_workers, sm=a.sm, workdir=getattr(a, 'workdir', None))
    _warn_priority_polarity(a.priority, op='submit', task=getattr(a, 'name', ''), script=script)
    for k in ('needs', 'machines', 'after', 'pools', 'requires_cap', 'outputs', 'code', 'needs_files'):
        v = getattr(a, k, None)
        if v is not None:
            vals = [x.strip() for x in v.split(',') if x.strip()]
            if k == 'pools':
                from ..kernel.schema import norm_pools
                vals = norm_pools(vals)
            h[k] = vals
    if a.resumable:
        h['resumable'] = '1'
    if a.anywhere:
        h['anywhere'] = '1'
    if a.exclusive_gpu:
        h['exclusive_gpu'] = '1'
    if a.filler or filler:
        h['filler'] = 1
        h.setdefault('priority', None)
        h['priority'] = a.priority if a.priority is not None else 9
    if a.gpu_gib and a.cpu is None and '# cpu=' not in script:
        h['cpu'] = 2                       # GPU jobs without cpu= default to 2 cores
    if getattr(a, 'halving', None):
        h['halving'] = halving_spec(a.halving, 'submit')
    if getattr(a, 'issuer', None):
        h['issuer'] = a.issuer
    elif getattr(a, 'agent', None) or getattr(a, 'session', None):
        from ..kernel import provenance as _prov
        h['issuer'] = _prov.format_session_key(getattr(a, 'agent', None), getattr(a, 'session', None))
    return dict(name=a.name, script=script, header={k: v for k, v in h.items() if v is not None})


def stamp_provenance(specs, explicit_issuer=None, env=None):
    """Auto-attach immutable provenance fields (issuer_session/issuer_label/submitted_via) without rejecting."""
    from ..kernel import provenance as _prov
    from ..kernel.schema import header as _parse_header
    first_actor = None
    for sp in specs:
        h = sp.setdefault('header', {})
        sh = {}
        try:
            sh = _parse_header(sp.get('script') or '')
        except Exception:  # noqa: BLE001
            sh = {}
        explicit = (
            explicit_issuer
            or h.pop('issuer', None)
            or sh.get('issuer')
            or h.get('issuer_session')
            or sh.get('issuer_session')
        )
        card = h.get('card') or sh.get('card') or ''
        line = h.get('line') or sh.get('line') or ''
        p = _prov.detect_provenance(env=env, explicit_issuer=explicit, card=card, line=line)
        for k in ('issuer_session', 'issuer_label', 'submitted_via'):
            if not h.get(k) and not sh.get(k) and p.get(k):
                h[k] = p[k]
        if first_actor is None:
            lbl = h.get('issuer_label') or sh.get('issuer_label') or ''
            sk = h.get('issuer_session') or sh.get('issuer_session') or ''
            first_actor = f'{lbl} ({_prov.short_session(sk)})' if (lbl and sk) else (lbl or _prov.short_session(sk) or None)
    return first_actor


def halving_spec(v, where):
    """Parse and canonicalize a successive-halving spec, exiting immediately on syntax errors."""
    halving = _gate_mod('halving')
    try:
        return halving.canon(halving.parse(v))
    except ValueError as e:
        raise SystemExit(f'{where}: {e}')


def plan_halving(raw):
    """Pop top-level and per-job 'halving' specs (job 'halving': false opts out), returning one canonical spec per expanded job."""
    top, dflt, out = raw.pop('halving', None), raw.get('defaults') or {}, []
    for j in raw.get('jobs') or []:
        v = j.pop('halving', top) if isinstance(j, dict) else top
        folds = j.get('expand_folds', dflt.get('expand_folds')) if isinstance(j, dict) else None
        out += [halving_spec(v, 'plan') if v not in (None, False, '', 0) else None] * len(folds or [None])
    return out


PLAN_HEADER = ('gpu_gib', 'gpus', 'cpu', 'priority', 'line', 'card', 'est_h', 'est_s', 'host_mem_gib', 'after', 'needs', 'needs_files',
               'checkpoint_files', 'machines', 'max_retries', 'why', 'output_key', 'pin_reason', 'fairness_group',
               'pools', 'requires_cap', 'outputs', 'sm', 'issuer_session', 'issuer_label', 'submitted_via', 'workdir', 'venv')
PLAN_LISTS = ('after', 'needs', 'needs_files', 'checkpoint_files', 'machines', 'pools', 'requires_cap', 'outputs')


def _expand_plan_jobs(raw):
    """Apply plan `defaults` to every job and expand `expand_folds` ([0, 1, ...] with `name_tpl` containing {fold},
    optional `fold_tpl`) into one job per fold."""
    defaults = raw.get('defaults') or {}
    if not isinstance(defaults, dict):
        raise ValueError('plan defaults must be an object')
    jobs = []
    for raw_job in raw['jobs']:
        if not isinstance(raw_job, dict):
            raise ValueError('plan job must be an object')
        job = {**defaults, **raw_job}
        folds = job.pop('expand_folds', None)
        if folds is None:
            jobs.append(job)
            continue
        if (not isinstance(folds, list) or not folds or len(folds) > 128
                or any(type(f) is not int or f < 0 for f in folds) or len(set(folds)) != len(folds)):
            raise ValueError('expand_folds must contain distinct nonnegative integers')
        tpl, fold_tpl = job.pop('name_tpl', ''), job.pop('fold_tpl', '{fold}')
        if not isinstance(tpl, str) or '{fold}' not in tpl or not isinstance(fold_tpl, str):
            raise ValueError('expand_folds requires name_tpl containing {fold}')
        for fold in folds:
            try:
                jobs.append({**job, 'name': tpl.format(fold=fold), 'fold': fold_tpl.format(fold=fold)})
            except (KeyError, ValueError, IndexError) as e:
                raise ValueError(f'invalid fold template: {e}') from e
    return jobs


def plan_specs(path):
    """Plan JSON -> submit specs. Format: {version, name, line, card, retry: {max_attempts}, defaults: {...},
    halving, jobs: [{name, cmd | script, est_h, gpu_gib, after, pools, ..., expand_folds, name_tpl}]}.
    Top-level perf-gate flags and issuer/watch_eta/on_timeout are read by the `plan` command from the raw file."""
    with open(path) as f:
        plan = json.load(f)
    if not isinstance(plan, dict) or not isinstance(plan.get('jobs'), list):
        raise ValueError('plan must be an object with a "jobs" list')
    raw = {k: v for k, v in plan.items() if k not in GATE_FLAGS and k not in PLAN_META_KEYS}
    hv = plan_halving(raw)
    jobs = _expand_plan_jobs(raw)
    if len(hv) != len(jobs):
        raise SystemExit(f"plan: {len(hv)} halving declarations do not match {len(jobs)} expanded jobs "
                         f"(expand_folds outside defaults?)")
    base = os.path.dirname(os.path.abspath(path))
    retries = (raw.get('retry') or {}).get('max_attempts')
    out = []
    for j in jobs:
        if not j.get('name'):
            raise ValueError('every plan job needs a name')
        if j.get('gate'):
            raise SystemExit(f"plan: job {j['name']} uses a metric gate, which is not supported; split it into a separate CPU job")
        if j.get('script'):
            sp = j['script'] if os.path.isabs(j['script']) else os.path.join(base, j['script'])
            script = open(sp).read()
        elif j.get('cmd'):
            script = f'#!/usr/bin/env bash\nset -e\ncd "$XP_WORK"\n{j["cmd"]}\n'
        else:
            raise ValueError(f"plan job {j['name']} needs cmd or script")
        h = {k: j[k] for k in PLAN_HEADER if j.get(k) not in (None, '', [])}
        for k in ('line', 'card'):
            if not h.get(k) and raw.get(k):
                h[k] = raw[k]
        for k in PLAN_LISTS:
            if isinstance(h.get(k), str):
                h[k] = [x.strip() for x in h[k].split(',') if x.strip()]
        if h.get('pools'):
            from ..kernel.schema import norm_pools
            h['pools'] = norm_pools(h['pools'])
        for k in ('resumable', 'exclusive_gpu', 'anywhere'):
            if j.get(k) in (True, 1, '1', 'true'):
                h[k] = '1'
        if j.get('filler') in (True, 1, '1'):
            h['filler'] = 1
        if 'max_retries' not in h and retries is not None:
            h['max_retries'] = max(0, int(retries) - 1)
        if h.get('gpu_gib') and 'cpu' not in h:
            h['cpu'] = 2
        if j.get('pin_mode', 'none') != 'none' and h.get('machines') and not h.get('pin_reason'):
            h['pin_reason'] = 'plan pin_mode=' + str(j['pin_mode'])
        if hv[len(out)]:
            h['halving'] = hv[len(out)]
        out.append(dict(name=j['name'], script=script, header=h))
    return out
