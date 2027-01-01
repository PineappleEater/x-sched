#!/usr/bin/env python3
"""x-sched CLI (xctl). Connection: XK_HUB (default http://127.0.0.1:18800), XK_ID (default admin),
XK_KEY_FILE (default ~/.xkernel/keys/admin.key). Actor identity: XP_ACTOR env var or --why.

  submit  --name N (--script F | --cmd C) [header options...] [--array N --item-proto stdin|env --fairness-group G --privacy restricted --pools a,b]
          --kind train-small|train-large|eval|llm-serve|cpu|api (or # kind= in script; optional in default profile, required under strict-lab)
          [--packed K --pack-rng per-run|init-only --ckpts N --workers N --concurrency N --perf-receipt FILE | --<rule>-exempt REASON]
          (gate rules in x_sched/gates/kinds.py)
          [--halving group:metric:min|max:rungs:keep[:min_members[:timeout_x]]] (see x_sched/gates/halving.py)
  plan [validate|apply] FILE.json | status | list | show N | why N | receipt N | eta [FAMILY_PREFIX]
  cancel N | retry N [--cascade] | migrate N... --to POOLS [--replace] | set-priority N P | set-gpu N GIB | set-ram N GIB
  family list|hold|resume|colab-reset [FAMILY] | gpu-access HOST IDX STATE [--evict now --confirmed] | max-cards HOST N|none [--owner WHO --reason WHY --expires WHEN]
  backlog add ... | backlog list | advice
  stage register ID PATH [--pool P] [--privacy restricted --whitelist a,b] | stage copy ID --to POOL [--from POOL] | stage unregister ID [--pool P] | stage pull-run TASK
  portable status | rollout PREFIX...|all|none | revert PREFIX | env-register TAG PATH --pool P | env-build TAG --pool P | sync NAME | adopt PREFIX...
          (portable jobs transfer checkpoints, artifacts, and envs via the hub; hard pins require a valid pin_reason
           under strict-lab (x_sched/gates/pin_policy.py); adopt registers done-job artifacts and copies them add-only back to home)"""
import argparse
import json
import os
import sys
import time
from urllib.parse import quote

from ..client import checks, code_trace, hub_api, job_spec, send_code, staging, user_errors
from ..client.hub_api import get, post  # noqa: F401  the documentation of 3.4 names them here
from ..cluster import cluster_json
from ..gates.directives import GATE_KEYS
from ..gates.vram_plan import recommend_vram_gib
from . import env_locks
from .machine_policy import access_text


def show(answer):
    print(json.dumps(answer, ensure_ascii=False, indent=1))


def show_submit(r, as_json):
    if as_json:
        return show(r)
    for n in r['accepted']:
        print(f'submitted {n}')
    for n, w in (r.get('warnings') or {}).items():
        print(f'WARNING {n}: {w}', file=sys.stderr)
    for n, why in r['rejected'].items():
        print(f'REJECTED {n}: ' + '; '.join(why))
    if r['rejected']:
        raise SystemExit(2)


def fmt_age(ts):
    if not ts:
        return '-'
    s = time.time() - ts
    return f'{s / 3600:.1f}h' if s >= 3600 else f'{s / 60:.0f}m' if s >= 60 else f'{s:.0f}s'


def cmd_status(a):
    v = hub_api.get('/v1/snapshot')
    if a.json:
        return show(v)
    print(f"hub round {fmt_age(v['ts'])} ago · solve {v.get('solve_ms')} ms · agent {str(v.get('agent_sha'))[:12]}")
    run = [x for x in v['attempts'].values() if x['state'] in ('starting', 'running')]
    for h, hv in sorted(v['hosts'].items()):
        flag = ' STALE' if hv['stale'] else ' paused' if hv['paused'] else ''
        hr = [x for x in run if x['host'] == h]
        ram = sum((x.get('booked') or {}).get('ram', 0) for x in hr)
        # Booked resources reflect solver accounting (calibrated from family stats and live P95*1.15 after warmup)
        acct = f" · host RAM booked {ram:.0f}/{hv['ram']:.0f}G" if hv.get('ram') else ''
        print(f"{h:12s} {hv['pool']:14s} heartbeat {fmt_age(hv['last'])}{flag}{acct}")
        if h in (v.get('offline') or {}):
            print(f"  {v['offline'].pop(h)}")
        for sid, s in sorted(v['slots'].items()):
            if s['host'] == h:
                on = [x for x in run if x['slot'] == sid]
                jobs = [x['task'] + ('(drain)' if x['draining'] else '') + (f"[RAMx{x['ram_over']:.1f}]" if x.get('ram_over') else '') for x in on]
                bk = sum((x.get('booked') or {}).get('vram', 0) for x in on)
                bk = f" booked {bk:5.1f}G" if on and s['index'] is not None else ''
                print(f"  {sid:16s} {s['tier']:5s} {s['vram']:6.1f}G {s['state']:10s}{bk} {', '.join(jobs) or access_text(s) or ('idle ' + fmt_age(s['idle_since']))}")
    for h, why in sorted((v.get('offline') or {}).items()):
        print(f'{h:12s} {why}')
    c = {}
    for t in v['tasks'].values():
        c[t['state']] = c.get(t['state'], 0) + 1
    print('tasks: ' + ', '.join(f'{k}={n}' for k, n in sorted(c.items())))
    pin = [t for t in v['tasks'].values() if t['state'] == 'pending' and t.get('pin_no_reason')]
    if pin:
        print(f"pending jobs pinned without reason: {len(pin)} across {len({t.get('family') for t in pin})} families (run `xctl why <job>` for details)")
    un = [t for t in v['tasks'].values() if t['state'] == 'pending' and t.get('auto_unpinned')]
    if un:
        print(f"pending jobs auto-softened to soft preference: {len(un)}")
    print('note: down = slot unavailable (occupied by external process, gpu-access off, or not reported); '
          'paused = agent PAUSE file or disk/memory/temperature guard active.')


def build_receipt_text(doc):
    """Build a perf_gate-compatible performance receipt draft from a measured hub /v1/task/<name> document."""
    t = doc.get('task') or {}
    atts = doc.get('attempts') or []
    pick = None
    for a in reversed(atts):
        if a.get('receipt') and a.get('state') in ('done', 'running'):
            pick = a
            break
    if pick is None:
        pick = next((a for a in reversed(atts) if a.get('receipt')), atts[-1] if atts else {})
    r = (pick or {}).get('receipt') or {}
    samples = (pick or {}).get('samples') or {}
    aid = (pick or {}).get('id') or t.get('id') or '?'
    slot = (pick or {}).get('slot') or '?'
    req = t.get('req') or {}
    # Measured GPU busy ratio (prefer solo gpu_busy_ratio, fall back to card_util_avg)
    busy, bwin, bnote = r.get('gpu_busy_ratio'), float(r.get('window_s') or 0), ''
    if busy is None and r.get('card_util_avg') is not None:
        busy = r.get('card_util_avg')
        bwin = float(r.get('card_util_window_s') or 0)
        bnote = f', card_util_avg, card_jobs={r.get("card_jobs", "?")}'
    busy_s = (f"{float(busy):.3f} @ xkernel receipt {aid} (slot={slot}, window={int(bwin)}s{bnote})"
              if busy is not None else f"<TBD: no GPU busy samples for {aid}>")
    # Measured peak VRAM and recommended --gpu-gib
    v_samples = [float(x) for x in (samples.get('vram') or []) if isinstance(x, (int, float)) and x > 0]
    vpeak = max([float(r.get('vram_peak_gib') or 0), max(v_samples) if v_samples else 0.0])
    if vpeak <= 0:
        vpeak = float(req.get('vram') or 0)
        vsrc = 'req (no peak sample yet)'
    else:
        vsrc = f'xkernel measured peak {aid}'
    rec_vram = None
    if vpeak > 0:
        rec_vram = recommend_vram_gib(vpeak)
    vram_s = f"{vpeak:.2f} GiB ({vsrc})" if vpeak > 0 else "<TBD>"
    # Measured CPU utilization
    cores, granted = r.get('cpu_cores_avg'), r.get('cpu_granted') or req.get('cpu')
    if cores is not None and granted and float(granted) > 0:
        cpu_s = f"{float(cores):.2f}/{float(granted):g} ({min(1.0, float(cores) / float(granted)):.0%}, window={int(r.get('cpu_window_s') or bwin)}s)"
    else:
        cpu_s = f"<TBD: no CPU core samples for {aid}>"
    # Step rate / per-run elapsed time
    rate = float(r.get('rate_per_s') or 0)
    elapsed = float(r.get('elapsed_s') or 0)
    if elapsed <= 0 and (pick or {}).get('started_ts'):
        elapsed = max(0.0, float((pick.get('finished_ts') or time.time()) - pick['started_ts']))
    if rate > 0:
        step_s = f"{1.0 / rate:.4f} s/step ({rate:.2f} step/s)"
        n1_s = f"{rate:.2f} step/s @ {slot}, vram={vpeak:.2f}GiB"
    elif elapsed > 0:
        step_s = f"{elapsed:.1f} s/run (elapsed @ {slot})"
        n1_s = f"{elapsed:.1f} s/run @ {slot}, vram={vpeak:.2f}GiB"
    else:
        step_s, n1_s = "<TBD>", "<TBD>"
    lines = [
        f"# Auto-generated from xkernel task {t.get('id', '?')} (attempt {aid}, state {(pick or {}).get('state', '?')}, slot {slot})",
        f"# Recommended VRAM request: --gpu-gib {rec_vram:g}" if rec_vram else "# Recommended VRAM request: measured peak * 1.15",
        f"gpu_busy: {busy_s}",
        f"vram_peak: {vram_s}",
        f"cpu_util: {cpu_s}",
        f"step_s: {step_s}",
        f"n1_step_s: {n1_s}",
        "tf32: on — enabled automatically by agent TORCH_STARTUP",
        "no_thread_pin: on — agent injects OMP/MKL/OPENBLAS thread limits and PASSIVE",
        "# Fill each script-level optimization below with `on` or `off — <reason>` (>=15 GPU-h also requires top_ops / fusion / equiv_test):",
        "amp: <TODO: on or off — reason>",
        "num_workers: <TODO: on or off — reason>",
        "pin_memory: <TODO: on or off — reason>",
        "prefetch: <TODO: on or off — reason>",
        "batch_fill: <TODO: on or off — reason>",
        "compile: <TODO: on or off — reason>",
        "preprocess_parallel: <TODO: on or off — reason>",
        "request_concurrency: <TODO: on or off — reason>",
    ]
    return '\n'.join(lines) + '\n', dict(task=t.get('id'), attempt=aid, slot=slot, gpu_busy=busy,
                                         vram_peak_gib=round(vpeak, 2) if vpeak else None,
                                         recommended_gpu_gib=rec_vram, cpu_cores_avg=cores, cpu_granted=granted,
                                         cuda_procs=r.get('cuda_procs'))


def cmd_list(a):
    v = hub_api.get('/v1/snapshot')
    rows = [(n, t) for n, t in sorted(v['tasks'].items(), key=lambda kv: kv[1]['submit_ts'])
            if (not a.state or t['state'] == a.state) and (not a.line or t['line'] == a.line)]
    if a.json:
        return show(dict(rows))
    for n, t in rows:
        items = f" items {t['done']}/{t['items']}" if t['items'] else ''
        print(f"{t['state']:9s} p{t['priority']:<3d} {t['line']:10s} {t['gpu_gib']:5.1f}G {n}{items}")


def _say(what, hints):
    for hint in hints:
        sys.stderr.write(f'[xctl {what}] {hint["hint"]}\n')


def cmd_submit(a):
    specs = [job_spec.spec_from_args(a, filler=a.op == 'backlog')]
    sender = job_spec.stamp_provenance(specs, explicit_issuer=a.issuer)
    actor = a.why or sender
    flags = {g: getattr(a, g) for g in GATE_KEYS}
    checks.ask_gates(specs, flags, actor=actor)
    _say('perf-hint', checks.check_perf_exempt_eval_hints(specs, flags))
    _say('code-lint', code_trace.check_code_imports(specs)[:8])
    return show_submit(hub_api.post('/v1/submit', dict(tasks=send_code.ship_code(specs)), actor), a.json)


def cmd_plan(a):
    validate = a.args[:1] == ['validate']
    files = [x for x in a.args if x not in ('validate', 'apply')]
    if not files:
        return cmd_list(argparse.Namespace(state='pending', line=None, json=a.json))
    as_json = a.json or a.plan_json
    try:
        specs = job_spec.plan_specs(files[0])
    except Exception as e:  # noqa: BLE001
        if as_json:
            print(json.dumps(dict(ok=False, error=str(e)), ensure_ascii=False))
            raise SystemExit(1)
        raise SystemExit(f'plan: {e}')
    if a.line and any((sp['header'].get('line') or a.line) != a.line for sp in specs):
        raise SystemExit('plan: --line does not match the plan line')
    with open(files[0], encoding='utf-8') as fh:
        raw = json.load(fh)
    actor = job_spec.stamp_provenance(specs, explicit_issuer=raw.get('issuer'))
    results = checks.ask_gates(specs, {k: raw.get(k) for k in GATE_KEYS}, actor=actor, dry=validate)
    gate = results['perf_gate'].verdict
    scale = checks.check_plan_eta_scale(specs, raw)
    lint = code_trace.check_code_imports(specs)
    hints = checks.check_perf_exempt_eval_hints(specs, raw)
    _say('perf-hint', hints[:8])
    if validate:
        _say('code-lint', lint[:8])
        out = dict(ok=True, action='validate', jobs=[sp['name'] for sp in specs], perf_gate=gate)
        custom = [f'{name}: {w}' for name, r in results.items() if name not in ('pin_policy', 'perf_gate') for w in r.warnings]
        found = dict(custom_gate_warnings=custom, perf_exempt_hints=hints, eta_scale_warnings=scale, code_import_warnings=lint)
        return print(json.dumps(out | {k: v for k, v in found.items() if v}, ensure_ascii=False))
    # the performance gate has already told about receipts that do not match, unless it is off
    _say('plan eta-scale', [w for w in scale if gate == 'off' or w.get('kind') != 'receipt_eta_mismatch'][:5])
    _say('code-lint', lint[:8])
    return show_submit(hub_api.post('/v1/submit', dict(tasks=send_code.ship_code(specs)), actor), as_json)


def cmd_receipt(a):
    txt, meta = build_receipt_text(hub_api.get('/v1/task/' + a.name))
    if not a.out:
        return show(meta | {'text': txt}) if a.json else print(txt, end='')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as fh:
        fh.write(txt)
    return show(meta | {'written': a.out}) if a.json else print(f"wrote {a.out} (recommended --gpu-gib {meta.get('recommended_gpu_gib')})")


def cmd_eta(a):
    r = hub_api.get('/v1/eta' + ('?family=' + quote(a.family) if a.family else ''))
    if a.json:
        return show(r)
    fmt = lambda x: time.strftime('%m-%d %H:%M', time.localtime(x))
    for f, e in sorted(r.items(), key=lambda kv: kv[1]['eta_hi']):
        src = f"measured n={e['n_samples']}" if e['measured'] else 'unmeasured (est_s)'
        print(f"{f:<48} {e['line'] or '-':<8} pend {e['pending']:>3} run {e['running']:>3}  par {e['par']:>2} x {e['waves']} waves x {e['run_h']:.2f}h ({src})"
              f" -> {fmt(e['eta_lo'])} - {fmt(e['eta_hi'])}")
    return 0


def cmd_retry(a):
    out = [hub_api.post('/v1/retry', dict(task=a.name))]
    if a.cascade:
        tasks = hub_api.get('/v1/snapshot')['tasks']
        todo, seen = [a.name], {a.name}
        while todo:
            parent = todo.pop()
            for n, t in tasks.items():
                if parent in t['after'] and n not in seen and t['state'] in ('failed', 'cancelled'):
                    seen.add(n)
                    todo.append(n)
                    out.append(hub_api.post('/v1/retry', dict(task=n)))
    return show(out)


def cmd_migrate(a):
    fields = {'pools_set' if a.replace else 'pools_add': [x.strip() for x in a.to.split(',') if x.strip()]}
    out = {}
    for n in a.names:
        try:
            res = hub_api.post('/v1/update', dict(task=n, fields=fields))
            hosts = (res.get('status') or {}).get('target_hosts') or (res.get('hdr') or {}).get('target_hosts')
            out[n] = dict(pools=res.get('pools'), hosts=hosts) if hosts else res.get('pools')
        except Exception as e:                 # noqa: BLE001  report per-job errors without aborting the batch
            out[n] = f'error: {user_errors.explain(e) or e}'
    return show(out)


def cmd_set_priority(a):
    warn = job_spec.warn_priority_polarity(a.priority, op='set-priority', task=a.name)
    res = hub_api.post('/v1/update', dict(task=a.name, fields=dict(priority=a.priority)))
    if warn and isinstance(res, dict):
        res = dict(res, priority_convention='smaller_is_higher', priority_warning=warn)
    return show(res)


def cmd_gpu_access(a):
    setting = dict(state=a.state, note=a.note, since=time.strftime('%Y-%m-%dT%H:%M:%S%z'), by=os.environ.get('XP_ACTOR', 'xctl'))
    if a.evict:
        setting.update(evict=a.evict, confirmed=a.confirmed)
    return show(hub_api.post('/v1/policy', dict(gpu_access={a.host: {a.index: setting}})))


def cmd_max_cards(a):
    limit = None if a.n.lower() in ('none', 'null', '-', '') else int(a.n)
    payload = dict(max_cards={a.host: limit})
    meta = {key: getattr(a, key) for key in ('owner', 'reason', 'expires') if getattr(a, key) is not None}
    if limit is not None and len(meta) < 3:
        raise SystemExit('A limit needs --owner, --reason and --expires, so that it does not stay longer than necessary. The Rules page of the dashboard sets one without them.')
    if meta:
        payload['max_cards_meta'] = {a.host: meta}
    return show(hub_api.post('/v1/policy', payload))


def _lock_sha(tag):
    """The hash of envs/<tag>/lock.txt, if the settings of the Hub are on this computer."""
    try:
        with open(os.path.join(cluster_json.state_dir(), 'hub.json'), encoding='utf-8') as fh:
            return env_locks.lock_sha(json.load(fh), tag)
    except (OSError, ValueError):
        return ''


def _asks(path, body):
    """A command that sends one request, made from its options, and shows the answer."""
    return lambda a: show(hub_api.post(path, body(a)))


def _reads(path):
    return lambda a: show(hub_api.get(path(a)))


def _parser():
    """The options of every command, and with `run=` the function that carries it out."""
    p = argparse.ArgumentParser(prog='xctl', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--json', action='store_true')
    top = p.add_subparsers(dest='op', required=True)

    def command(name, run, *values, of=top, **kw):
        q = of.add_parser(name, **kw)
        q.set_defaults(run=run)
        for value in values:
            q.add_argument(value)
        return q

    job_spec.submit_args(command('submit', cmd_submit))
    q = command('plan', cmd_plan)
    q.add_argument('args', nargs='*', help='[validate|apply] FILE (plan JSON; default action: apply)')
    q.add_argument('--line')
    q.add_argument('--json', action='store_true', dest='plan_json')
    command('status', cmd_status).add_argument('-v', '--verbose', action='store_true')
    q = command('list', cmd_list)
    q.add_argument('--state')
    q.add_argument('--line')
    command('show', _reads(lambda a: '/v1/task/' + a.name), 'name')
    command('why', _reads(lambda a: '/v1/why/' + a.name), 'name')
    command('cancel', _asks('/v1/cancel', lambda a: dict(task=a.name)), 'name')
    q = command('receipt', cmd_receipt, 'name', help='generate a perf_gate receipt draft from a measured task run')
    q.add_argument('--out', help='write receipt draft to file (default: stdout)')
    command('retry', cmd_retry, 'name').add_argument('--cascade', action='store_true')
    q = command('migrate', cmd_migrate)            # Add or replace allowed pools/hosts on pending jobs
    q.add_argument('names', nargs='+')
    q.add_argument('--to', required=True, help='comma-separated pool names (pool:xxx) or host names (e.g. gpu-node-a / host:gpu-node-a)')
    q.add_argument('--replace', action='store_true', help='replace existing pool/host whitelist (default: append)')
    q = command('family', _asks('/v1/family', lambda a: dict(family=a.family, action=a.action)))
    q.add_argument('action', choices=['list', 'hold', 'resume', 'colab-reset'])    # colab-reset clears per-family Colab failure backoff
    q.add_argument('family', nargs='?', default='')
    for name, field in (('set-gpu', 'vram'), ('set-ram', 'ram')):
        q = command(name, _asks('/v1/update', lambda a, field=field: dict(task=a.name, fields={field: a.gib})), 'name')
        q.add_argument('gib', type=float)
    q = command('set-priority', cmd_set_priority, 'name', help='Update task priority (smaller number = higher priority: 1=urgent, 3/5=normal, 9=low)')
    q.add_argument('priority', type=int, help='Smaller number = higher priority (1=urgent, 3/5=normal, 9=low)')
    q = command('gpu-access', cmd_gpu_access, help='Lend a GPU, take it back, or switch it off')
    for name, what in (('host', 'name of the node'), ('index', 'number of the GPU'), ('state', 'use, lent or off')):
        q.add_argument(name, help=what)
    q.add_argument('--evict')
    q.add_argument('--confirmed', action='store_true')
    q.add_argument('--note', default='')
    q = command('max-cards', cmd_max_cards, 'host', help='Limit how many GPUs of a node jobs may use')
    q.add_argument('n', help='a number, or `none` to end the limit. A number needs the three options')
    q.add_argument('--owner', help='who sets the limit')
    q.add_argument('--reason', help='why')
    q.add_argument('--expires', help='until when, for example 2026-01-15T12:00:00Z')
    backlog = top.add_parser('backlog').add_subparsers(dest='bcmd', required=True)
    job_spec.submit_args(command('add', cmd_submit, of=backlog))
    command('list', cmd_list, of=backlog).set_defaults(state='pending', line=None)
    command('advice', _reads(lambda a: '/v1/advice'))
    command('eta', cmd_eta).add_argument('family', nargs='?', default='', help='job family prefix; omit for all active/pending families')

    stage = top.add_parser('stage').add_subparsers(dest='scmd', required=True)
    q = command('unregister', lambda a: show(staging.unregister(a)), 'id', of=stage)
    q.add_argument('--pool', help='unregister replica from this pool only (default: all pools)')
    q = command('register', lambda a: show(staging.register(a)), 'id', 'path', of=stage)
    q.add_argument('--pool', default=None, help='the pool that has the data (default: that of the node --remote, or of this computer)')
    q.add_argument('--privacy', default='normal')
    q.add_argument('--whitelist')
    q.add_argument('--kind', default='dataset')
    q.add_argument('--remote', metavar='NODE', help='the node that has PATH, or its SSH host (default: this computer)')
    q.add_argument('--force', action='store_true', help='overwrite existing replica even if sha256 differs (default: reject)')
    q.add_argument('--allow-unknown-pool', action='store_true', help='allow registering a pool not yet online in the cluster')
    q = command('copy', lambda a: show(staging.copy(a)), 'id', of=stage)
    q.add_argument('--to', required=True, help='target pool(s) (comma-separated, or `all` for all online compute pools)')
    q.add_argument('--from', dest='from_pool')
    q.add_argument('--delta', action='store_true', help='enable lossless temporal delta + zstd streaming for PackedShard binaries')
    q.add_argument('--to-shm', action='store_true', help='stage directly to /dev/shm/<dir> on target hosts and register that replica')
    q.add_argument('--dst-base', dest='dst_base', help='custom target parent directory (e.g. /dev/shm)')
    q = command('pull-run', lambda a: show(staging.pull_run(a)), 'task', of=stage, help='download archived job outputs from the remote rclone store into a local directory')
    q.add_argument('--out', default='.', help='destination directory for extraction (default: current directory)')
    q.add_argument('--rclone-conf', dest='rclone_conf', help='optional path to rclone config file')

    portable = top.add_parser('portable').add_subparsers(dest='pcmd', required=True)

    def moves(name, body, *values):
        return command(name, _asks('/v1/portable', body), *values, of=portable)

    moves('status', lambda a: {})
    q = moves('rollout', lambda a: dict(rollout={'all': 'all', 'none': []}.get(' '.join(a.prefixes), a.prefixes)))
    q.add_argument('prefixes', nargs='+', help='job name prefixes; `all` enables all, `none` disables')
    moves('revert', lambda a: dict(revert=a.prefix), 'prefix')
    q = moves('env-register', lambda a: dict(env_register=dict(tag=a.tag, path=a.path, pool=a.pool, sha=a.sha.strip() or _lock_sha(a.tag))), 'tag', 'path')
    q.add_argument('--pool', required=True)
    q.add_argument('--sha', default='')
    q = moves('env-build', lambda a: dict(env_build=dict(tag=a.tag, pool=a.pool)), 'tag')
    q.add_argument('--pool', required=True)
    moves('sync', lambda a: dict(sync=a.name), 'name')
    q = moves('adopt', lambda a: dict(backfill=list(a.pattern)))      # Backfill done-job artifacts and sync add-only to home
    q.add_argument('pattern', nargs='+', help='one or more job name prefixes')
    return p


def main(argv=None):
    p = _parser()
    a, rest = p.parse_known_args(argv)
    if '--json' in rest:                           # the option works behind every command
        a.json, rest = True, [x for x in rest if x != '--json']
    if rest:
        p.error('unrecognized arguments: ' + ' '.join(rest))
    return a.run(a)


def console_main(argv=None):
    """Entry point of the `xctl` command; `main()` itself keeps raising for library callers."""
    return user_errors.run_guarded(main, sys.argv[1:] if argv is None else argv, wants_json=lambda a: '--json' in a)


if __name__ == '__main__':
    main()
