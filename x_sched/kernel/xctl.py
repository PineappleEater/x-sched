#!/usr/bin/env python3
"""x-sched CLI (xctl). Connection: XK_HUB (default http://127.0.0.1:18800), XK_ID (default admin),
XK_KEY_FILE (default ~/.xkernel/keys/admin.key). Actor identity: XP_ACTOR env var or --why.

  submit  --name N (--script F | --cmd C) [header options...] [--array N --item-proto stdin|env --fairness-group G --privacy restricted --pools a,b]
          --kind train-small|train-large|eval|llm-serve|cpu|api (or # kind= in script; optional in default profile, required under strict-lab)
          [--packed K --pack-rng per-run|init-only --ckpts N --workers N --concurrency N --perf-receipt FILE | --<rule>-exempt REASON]
          (gate rules in x_sched/gates/perf_gate.py KIND_RULES)
          [--halving group:metric:min|max:rungs:keep[:min_members[:timeout_x]]] (see x_sched/gates/halving.py)
  plan [validate|apply] FILE.json | status | list | show N | why N | receipt N | eta [FAMILY_PREFIX]
  cancel N | retry N [--cascade] | migrate N... --to POOLS [--replace] | set-priority N P | set-gpu N GIB | set-ram N GIB
  family list|hold|resume|colab-reset [FAMILY] | gpu-access HOST IDX STATE [--evict now --confirmed] | max-cards HOST N
  backlog add ... | backlog list | advice
  stage register ID PATH [--pool P] [--privacy restricted --whitelist a,b] | stage copy ID --to POOL [--from POOL] | stage unregister ID [--pool P] | stage pull-run TASK
  portable status | rollout PREFIX...|all|none | revert PREFIX | env-register TAG PATH --pool P | env-build TAG --pool P | sync NAME | adopt PREFIX...
          (portable jobs transfer checkpoints, artifacts, and envs via the hub; hard pins require a valid pin_reason
           under strict-lab (x_sched/gates/pin_policy.py); adopt registers done-job artifacts and copies them add-only back to home)"""
import argparse, hashlib, json, os, re, sys, time

from ..client import checks, code_trace, hub_api, job_spec, send_code, user_errors
from .agent import tree_sha256
from .machine_policy import access_text


def _resolve_stage_pool(a, snap_fn=hub_api.get):
    import difflib, socket
    raw = (getattr(a, 'pool', None) or '').strip()
    if raw in ('', 'auto'):
        if (getattr(a, 'path', None) or '').startswith('phd-data/'):
            return 'pool:drive'
        if not getattr(a, 'remote', None):
            for cand in (os.environ.get('XK_AGENT_CFG'), os.path.expanduser('~/.xkernel/agent.json'), 'agent.json'):
                if cand and os.path.isfile(cand):
                    try:
                        pl = (json.load(open(cand)) or {}).get('pool')
                        if pl:
                            raw = str(pl).strip()
                            break
                    except (OSError, ValueError):
                        pass
    snap = None
    try:
        snap = snap_fn('/v1/snapshot')
    except Exception:  # noqa: BLE001
        snap = None
    slots = (snap or {}).get('slots') or {}
    host_pool = {str(h): str(v.get('pool')) for h, v in ((snap or {}).get('hosts') or {}).items() if v.get('pool')}
    host_pool.update({str(s.get('host')): str(s.get('pool')) for s in slots.values()
                      if s.get('host') and s.get('pool') and str(s.get('host')) not in host_pool})
    known = {p for p in host_pool.values() if p} | {'pool:drive'}
    for art in ((snap or {}).get('artifacts') or {}).values():
        known.update((art.get('replicas') or {}).keys())
    if raw in ('', 'auto'):
        target = (getattr(a, 'remote', None) or socket.gethostname()).split('@')[-1].lower()
        target_base = re.sub(r'-direct$', '', target)
        for h, pl in sorted(host_pool.items()):
            hl = h.lower()
            if target in (hl, re.sub(r'-native$', '', hl)) or target_base == hl or hl.startswith(target_base):
                raw = pl
                break
        if raw in ('', 'auto'):
            raise SystemExit(f"cannot infer data pool automatically; pass --pool explicitly (known pools: {sorted(known)})")
    elif raw in host_pool:
        raw = host_pool[raw]
    if host_pool and not getattr(a, 'allow_unknown_pool', False) and raw not in known:
        close = difflib.get_close_matches(raw, sorted(known), n=1, cutoff=0.5)
        hint = f" (did you mean {close[0]}?)" if close else ''
        print(f"note: '{raw}' is not in online hosts' local pools{hint}; forwarding to hub for validation.", file=sys.stderr)
    return raw


def _default_env_register_sha(tag):
    """Auto-resolve envs/<tag>/lock.txt SHA256 when portable env-register omits --sha."""
    t = str(tag or '').strip()
    if not t or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', t):
        return ''
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for root in (os.path.join(base, 'envs'), os.path.join(os.path.dirname(base), 'tools', 'envs')):
        p = os.path.join(root, t, 'lock.txt')
        try:
            with open(p, 'rb') as f:
                return hashlib.sha256(f.read()).hexdigest()
        except OSError:
            continue
    return ''


def _stage_register_remote_cmd(path):
    """Run remote stage-register checksum at idle IO/CPU priority so ROTA=1 HDD scans never starve training."""
    import shlex
    q = shlex.quote(path)
    return (
        f'if command -v ionice >/dev/null 2>&1; then '
        f'ionice -c3 nice -n 19 python3 - {q}; '
        f'else nice -n 19 python3 - {q}; fi'
    )


def _apply_local_stage_register_ionice(path):
    """Best-effort lower local stage-register process IO priority on rotational (ROTA=1) disks."""
    try:
        from ..perf_kit import pagecache_warm as _pcw
        return bool(_pcw.apply_idle_ionice_if_rotational(path))
    except Exception:  # noqa: BLE001
        return False


def show_submit(r, as_json):
    if as_json:
        return print(json.dumps(r, ensure_ascii=False, indent=1))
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
        return print(json.dumps(v, ensure_ascii=False, indent=1))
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
    import math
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
        try:
            rec_vram = job_spec._gate_mod('perf_gate').recommend_vram_gib(vpeak)
        except Exception:                        # noqa: BLE001
            rec_vram = float(math.ceil(vpeak * 1.15))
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
        return print(json.dumps(dict(rows), ensure_ascii=False, indent=1))
    for n, t in rows:
        items = f" items {t['done']}/{t['items']}" if t['items'] else ''
        print(f"{t['state']:9s} p{t['priority']:<3d} {t['line']:10s} {t['gpu_gib']:5.1f}G {n}{items}")


def _auto_watch_eta(specs, eta, on_timeout=None):
    """Register an ETA watch via scripts/xwatch.py on submit when --watch-eta is given and the script is present."""
    if not eta or not specs:
        return None
    xw = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts', 'xwatch.py')
    if not os.path.isfile(xw):
        return None
    import subprocess
    from . import provenance as _prov
    line = next((sp.get('header', {}).get('line') for sp in specs if sp.get('header', {}).get('line')), '')
    sess = os.environ.get('MIRASIM_SESSION_KEY') or _prov.detect_provenance().get('issuer_session') or ''
    if not line and not sess:
        return None
    jobs = ','.join(sp['name'] for sp in specs[:12]) if len(specs) <= 8 else (os.path.commonprefix([sp['name'] for sp in specs]).rstrip('-_') + '*')
    if jobs == '*':
        jobs = ','.join(sp['name'] for sp in specs[:12])
    act = (on_timeout or '').strip() or 'check `xctl status`/`xctl why` to report remaining progress and blockers'
    what = f"track batch {specs[0]['name']}" + (f" ({len(specs)} jobs)" if len(specs) > 1 else '')
    cmd = [sys.executable, xw, 'add', '--what', what, '--job', jobs, '--deadline', str(eta), '--on-timeout', act]
    if line:
        cmd += ['--line', line]
    if sess:
        cmd += ['--session', sess]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if r.returncode == 0 and r.stdout.strip():
            sys.stderr.write(r.stdout.strip() + '\n')
            return r.stdout.strip()
    except Exception:
        pass
    return None


def main(argv=None):
    p = argparse.ArgumentParser(prog='xctl', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--json', action='store_true')
    sub = p.add_subparsers(dest='op', required=True)
    job_spec.submit_args(sub.add_parser('submit'))
    pl = sub.add_parser('plan')
    pl.add_argument('args', nargs='*', help='[validate|apply] FILE (plan JSON; default action: apply)')
    pl.add_argument('--line')
    pl.add_argument('--watch-eta', dest='watch_eta', help='register an ETA watch after submit (e.g. 45m / 1.5h) if xwatch is installed')
    pl.add_argument('--on-timeout', dest='on_timeout', help='fallback action on --watch-eta timeout')
    pl.add_argument('--json', action='store_true', dest='plan_json')
    sub.add_parser('status').add_argument('-v', '--verbose', action='store_true')
    ls = sub.add_parser('list')
    ls.add_argument('--state')
    ls.add_argument('--line')
    for c in ('show', 'why', 'cancel'):
        sub.add_parser(c).add_argument('name')
    rc = sub.add_parser('receipt', help='generate a perf_gate receipt draft from a measured task run')
    rc.add_argument('name')
    rc.add_argument('--out', help='write receipt draft to file (default: stdout)')
    rt = sub.add_parser('retry')
    rt.add_argument('name')
    rt.add_argument('--cascade', action='store_true')
    mg = sub.add_parser('migrate')                 # Add or replace allowed pools/hosts on pending jobs
    mg.add_argument('names', nargs='+')
    mg.add_argument('--to', required=True, help='comma-separated pool names (pool:xxx) or host names (e.g. gpu-node-a / host:gpu-node-a)')
    mg.add_argument('--replace', action='store_true', help='replace existing pool/host whitelist (default: append)')
    fm = sub.add_parser('family')
    fm.add_argument('action', choices=['list', 'hold', 'resume', 'colab-reset'])   # colab-reset clears per-family Colab failure backoff
    fm.add_argument('family', nargs='?', default='')
    for c in ('set-gpu', 'set-ram'):
        g = sub.add_parser(c)
        g.add_argument('name')
        g.add_argument('gib', type=float)
    sp = sub.add_parser('set-priority', help='Update task priority (smaller number = higher priority: 1=urgent, 3/5=normal, 9=low)')
    sp.add_argument('name')
    sp.add_argument('priority', type=int, help='Smaller number = higher priority (1=urgent, 3/5=normal, 9=low)')
    ga = sub.add_parser('gpu-access', help='Lend a GPU, take it back, or switch it off')
    for k, what in (('host', 'name of the node'), ('index', 'number of the GPU'), ('state', 'use, lent or off')):
        ga.add_argument(k, help=what)
    ga.add_argument('--evict')
    ga.add_argument('--confirmed', action='store_true')
    ga.add_argument('--note', default='')
    mc = sub.add_parser('max-cards')
    mc.add_argument('host')
    mc.add_argument('n')
    mc.add_argument('--owner', help='restriction owner')
    mc.add_argument('--reason', help='reason for limiting cards')
    mc.add_argument('--expires', help='future ISO 8601 expiry with timezone')
    bl = sub.add_parser('backlog').add_subparsers(dest='bcmd', required=True)
    job_spec.submit_args(bl.add_parser('add'))
    bl.add_parser('list')
    sub.add_parser('advice')
    sub.add_parser('eta').add_argument('family', nargs='?', default='', help='job family prefix; omit for all active/pending families')
    st = sub.add_parser('stage').add_subparsers(dest='scmd', required=True)
    su = st.add_parser('unregister')
    su.add_argument('id')
    su.add_argument('--pool', help='unregister replica from this pool only (default: all pools)')
    sr = st.add_parser('register')
    sr.add_argument('id')
    sr.add_argument('path')
    sr.add_argument('--pool', default=None, help='data pool (omit or pass auto to infer from path, local agent.json, or hostname)')
    sr.add_argument('--privacy', default='normal')
    sr.add_argument('--whitelist')
    sr.add_argument('--kind', default='dataset')
    sr.add_argument('--remote', help='SSH alias where PATH resides; computes size and sha256 remotely')
    sr.add_argument('--force', action='store_true', help='overwrite existing replica even if sha256 differs (default: reject)')
    sr.add_argument('--allow-unknown-pool', action='store_true', help='allow registering a pool not yet online in the cluster')
    sc = st.add_parser('copy')
    sc.add_argument('id')
    sc.add_argument('--to', required=True, help='target pool(s) (comma-separated, or `all` for all online compute pools)')
    sc.add_argument('--from', dest='from_pool')
    sc.add_argument('--delta', action='store_true', help='enable lossless temporal delta + zstd streaming for PackedShard binaries')
    sc.add_argument('--to-shm', action='store_true', help='stage directly to /dev/shm/<dir> on target hosts and register that replica')
    sc.add_argument('--dst-base', dest='dst_base', help='custom target parent directory (e.g. /dev/shm)')
    spr = st.add_parser('pull-run', help='download archived job outputs from the remote rclone store into a local directory')
    spr.add_argument('task')
    spr.add_argument('--out', default='.', help='destination directory for extraction (default: current directory)')
    spr.add_argument('--rclone-conf', dest='rclone_conf', help='optional path to rclone config file')
    po = sub.add_parser('portable').add_subparsers(dest='pcmd', required=True)
    po.add_parser('status')
    pr = po.add_parser('rollout')
    pr.add_argument('prefixes', nargs='+', help='job name prefixes; `all` enables all, `none` disables')
    pv = po.add_parser('revert')
    pv.add_argument('prefix')
    pe = po.add_parser('env-register')
    pe.add_argument('tag')
    pe.add_argument('path')
    pe.add_argument('--pool', required=True)
    pe.add_argument('--sha', default='')
    pb = po.add_parser('env-build')
    pb.add_argument('tag')
    pb.add_argument('--pool', required=True)
    ps = po.add_parser('sync')
    ps.add_argument('name')
    pa = po.add_parser('adopt')                       # Backfill done-job artifacts and sync add-only to home
    pa.add_argument('pattern', nargs='+', help='one or more job name prefixes')
    a, rest = p.parse_known_args(argv)
    if rest:
        if '--json' in rest:
            a.json, rest = True, [x for x in rest if x != '--json']
        if rest:
            p.error('unrecognized arguments: ' + ' '.join(rest))
    j = lambda r: print(json.dumps(r, ensure_ascii=False, indent=1))
    actor = getattr(a, 'why', None)
    if a.op == 'submit' or (a.op == 'backlog' and a.bcmd == 'add'):
        specs = [job_spec.spec_from_args(a, filler=a.op == 'backlog')]
        prov_actor = job_spec.stamp_provenance(specs, explicit_issuer=getattr(a, 'issuer', None))
        extra_flags = {g: getattr(a, g, None) for g in job_spec.GATE_FLAGS}
        checks.pin_check(specs)
        checks.perf_check(specs, extra_flags)
        checks.custom_gates_check(specs, extra_flags)
        for hint in checks.check_perf_exempt_eval_hints(specs, extra_flags):
            sys.stderr.write('[xctl perf-hint] ' + hint['hint'] + '\n')
        for cw in code_trace.check_code_imports(specs)[:8]:
            sys.stderr.write('[xctl code-lint] ' + cw['hint'] + '\n')
        res = hub_api.post('/v1/submit', dict(tasks=send_code.ship_code(specs)), actor or prov_actor)
        if getattr(a, 'watch_eta', None) and res.get('accepted'):
            _auto_watch_eta(specs, a.watch_eta, getattr(a, 'on_timeout', None))
        return show_submit(res, a.json)
    if a.op == 'plan':
        act = a.args[0] if a.args and a.args[0] in ('validate', 'apply') else 'apply'
        files = [x for x in a.args if x not in ('validate', 'apply')]
        if not files:
            return cmd_list(argparse.Namespace(state='pending', line=None, json=a.json))
        want_json = bool(a.json or getattr(a, 'plan_json', False))
        try:
            specs = job_spec.plan_specs(files[0])
        except Exception as e:  # noqa: BLE001
            if want_json:
                print(json.dumps(dict(ok=False, error=str(e)), ensure_ascii=False))
                raise SystemExit(1)
            raise SystemExit(f'plan: {e}')
        if a.line and any((sp['header'].get('line') or a.line) != a.line for sp in specs):
            raise SystemExit('plan: --line does not match the plan line')
        raw = json.load(open(files[0]))
        prov_actor = job_spec.stamp_provenance(specs, explicit_issuer=raw.get('issuer'))
        extra_flags = {k: raw.get(k) for k in job_spec.GATE_FLAGS}
        checks.pin_check(specs)
        gate = checks.perf_check(specs, extra_flags, dry=act == 'validate')
        custom_res = checks.custom_gates_check(specs, extra_flags, dry=act == 'validate')
        eta_warn = checks.check_plan_eta_scale(specs, raw)
        code_warn = code_trace.check_code_imports(specs)
        exempt_hints = checks.check_perf_exempt_eval_hints(specs, raw)
        for eh in exempt_hints[:8]:
            sys.stderr.write('[xctl perf-hint] ' + eh['hint'] + '\n')
        if act == 'validate':
            out_v = dict(ok=True, action='validate', jobs=[sp['name'] for sp in specs], perf_gate=gate)
            custom_warns = [f"{r.gate}: {w}" for r in custom_res for w in r.warnings]
            if custom_warns:
                out_v['custom_gate_warnings'] = custom_warns
            if exempt_hints:
                out_v['perf_exempt_hints'] = exempt_hints
            if eta_warn:
                out_v['eta_scale_warnings'] = eta_warn
            if code_warn:
                out_v['code_import_warnings'] = code_warn
                for cw in code_warn[:8]:
                    sys.stderr.write('[xctl code-lint] ' + cw['hint'] + '\n')
            return print(json.dumps(out_v, ensure_ascii=False))
        if eta_warn:
            emitted = 0
            for ew in eta_warn:
                if gate != 'off' and ew.get('kind') == 'receipt_eta_mismatch':
                    continue
                sys.stderr.write('[xctl plan eta-scale] ' + ew['hint'] + '\n')
                emitted += 1
                if emitted >= 5:
                    break
        for cw in code_warn[:8]:
            sys.stderr.write('[xctl code-lint] ' + cw['hint'] + '\n')
        res = hub_api.post('/v1/submit', dict(tasks=send_code.ship_code(specs)), actor or prov_actor)
        w_eta = getattr(a, 'watch_eta', None) or raw.get('watch_eta')
        if w_eta and res.get('accepted'):
            _auto_watch_eta(specs, w_eta, getattr(a, 'on_timeout', None) or raw.get('on_timeout'))
        return show_submit(res, a.json or a.plan_json)
    if a.op == 'status':
        return cmd_status(a)
    if a.op == 'list' or (a.op == 'backlog' and a.bcmd == 'list'):
        if a.op == 'backlog':
            a.state, a.line = 'pending', None
        return cmd_list(a)
    if a.op == 'show':
        return j(hub_api.get('/v1/task/' + a.name))
    if a.op == 'receipt':
        txt, meta = build_receipt_text(hub_api.get('/v1/task/' + a.name))
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            open(a.out, 'w', encoding='utf-8').write(txt)
            return j(meta | {'written': a.out}) if a.json else print(f"wrote {a.out} (recommended --gpu-gib {meta.get('recommended_gpu_gib')})")
        return j(meta | {'text': txt}) if a.json else print(txt, end='')
    if a.op == 'why':
        return j(hub_api.get('/v1/why/' + a.name))
    if a.op == 'advice':
        return j(hub_api.get('/v1/advice'))
    if a.op == 'eta':
        from urllib.parse import quote
        r = hub_api.get('/v1/eta' + ('?family=' + quote(a.family) if a.family else ''))
        if getattr(a, 'json', False):
            return j(r)
        fmt = lambda x: time.strftime('%m-%d %H:%M', time.localtime(x))
        for f, e in sorted(r.items(), key=lambda kv: kv[1]['eta_hi']):
            src = f"measured n={e['n_samples']}" if e['measured'] else 'unmeasured (est_s)'
            print(f"{f:<48} {e['line'] or '-':<8} pend {e['pending']:>3} run {e['running']:>3}  par {e['par']:>2} x {e['waves']} waves x {e['run_h']:.2f}h ({src})"
                  f" -> {fmt(e['eta_lo'])} - {fmt(e['eta_hi'])}")
        return 0
    if a.op == 'cancel':
        return j(hub_api.post('/v1/cancel', dict(task=a.name)))
    if a.op == 'retry':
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
        return j(out)
    if a.op == 'migrate':
        k = 'pools_set' if a.replace else 'pools_add'
        out = {}
        for n in a.names:
            try:
                res = hub_api.post('/v1/update', dict(task=n, fields={k: [x.strip() for x in a.to.split(',') if x.strip()]}))
                hosts = (res.get('status') or {}).get('target_hosts') or (res.get('hdr') or {}).get('target_hosts')
                out[n] = dict(pools=res.get('pools'), hosts=hosts) if hosts else res.get('pools')
            except Exception as e:                 # noqa: BLE001  report per-job errors without aborting the batch
                out[n] = f'error: {e}'
        return j(out)
    if a.op == 'family':
        return j(hub_api.post('/v1/family', dict(family=a.family, action=a.action)))
    if a.op in ('set-gpu', 'set-ram'):
        return j(hub_api.post('/v1/update', dict(task=a.name, fields={'vram' if a.op == 'set-gpu' else 'ram': a.gib})))
    if a.op == 'set-priority':
        warn = job_spec._warn_priority_polarity(a.priority, op='set-priority', task=a.name)
        res = hub_api.post('/v1/update', dict(task=a.name, fields=dict(priority=a.priority)))
        if warn and isinstance(res, dict):
            res = dict(res, priority_convention='smaller_is_higher', priority_warning=warn)
        return j(res)
    if a.op == 'gpu-access':
        setting = dict(state=a.state, note=a.note, since=time.strftime('%Y-%m-%dT%H:%M:%S%z'), by=os.environ.get('XP_ACTOR', 'xctl'))
        if a.evict:
            setting.update(evict=a.evict, confirmed=a.confirmed)
        return j(hub_api.post('/v1/policy', dict(gpu_access={a.host: {a.index: setting}})))
    if a.op == 'max-cards':
        limit = None if a.n.lower() in ('none', 'null', '-', '') else int(a.n)
        payload = dict(max_cards={a.host: limit})
        meta = {key: getattr(a, key) for key in ('owner', 'reason', 'expires') if getattr(a, key) is not None}
        if meta:
            payload['max_cards_meta'] = {a.host: meta}
        return j(hub_api.post('/v1/policy', payload))
    if a.op == 'stage' and a.scmd == 'unregister':
        return j(hub_api.post('/v1/stage', dict(unregister=dict(id=a.id, pool=a.pool))))
    if a.op == 'stage' and a.scmd == 'register':
        a.pool = _resolve_stage_pool(a)
    if a.op == 'stage' and a.scmd == 'register' and a.pool == 'pool:drive':
        # Drive replicas are registered by path; size and sha256 are verified on download.
        if not a.path.startswith('phd-data/'):
            raise SystemExit('pool:drive path must start with phd-data/...')
        return j(hub_api.post('/v1/stage', dict(register=dict(id=a.id, sha256='', bytes=0, privacy_tier=a.privacy, kind=a.kind, pool=a.pool,
                                                      path=a.path.rstrip('/'), whitelist=a.whitelist.split(',') if a.whitelist else None,
                                                      allow_unknown_pool=getattr(a, 'allow_unknown_pool', False)))))
    if a.op == 'stage' and a.scmd == 'register' and a.remote:
        import inspect, shlex
        from . import agent as _agent
        from . import relay as _relay
        code = ('import hashlib, json, os, sys\n'
                + (inspect.getsource(_agent.fsha) + '\n' if hasattr(_agent, 'fsha') else '')
                + inspect.getsource(_agent.tree_sha256) +
                'p = sys.argv[1]\n'
                'size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs) if os.path.isdir(p) else os.path.getsize(p)\n'
                'print(json.dumps(dict(sha=tree_sha256(p), size=size, path=os.path.abspath(p))))\n')
        runner = _relay.Runner()
        rc, out_s, err_s = runner.run(runner.argv(a.remote, _stage_register_remote_cmd(a.path)), input=code, timeout=3600)
        if rc:
            raise SystemExit(f'remote checksum failed on {a.remote}: {err_s[-400:]}')
        m = json.loads(out_s.strip().splitlines()[-1])
        reg = dict(id=a.id, sha256=m['sha'], bytes=m['size'], privacy_tier=a.privacy, kind=a.kind, pool=a.pool,
                   path=m['path'], whitelist=a.whitelist.split(',') if a.whitelist else None, force=a.force,
                   allow_unknown_pool=getattr(a, 'allow_unknown_pool', False))
        return j(hub_api.post('/v1/stage', dict(register=reg)))
    if a.op == 'stage' and a.scmd == 'register':
        _apply_local_stage_register_ionice(a.path)
        size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(a.path) for f in fs) if os.path.isdir(a.path) else os.path.getsize(a.path)
        reg = dict(id=a.id, sha256=tree_sha256(a.path), bytes=size, privacy_tier=a.privacy, kind=a.kind, pool=a.pool,
                   path=os.path.abspath(a.path), whitelist=a.whitelist.split(',') if a.whitelist else None, force=a.force,
                   allow_unknown_pool=getattr(a, 'allow_unknown_pool', False))
        return j(hub_api.post('/v1/stage', dict(register=reg)))
    if a.op == 'stage' and a.scmd == 'copy':
        raw_targets = [x.strip() for x in a.to.split(',') if x.strip()]
        dst_base = '/dev/shm' if getattr(a, 'to_shm', False) else getattr(a, 'dst_base', None)
        if raw_targets == ['all'] or any(not x.startswith('pool:') for x in raw_targets):
            snap = hub_api.get('/v1/snapshot')
            host_pool = {s.get('host'): s.get('pool') for s in (snap.get('slots') or {}).values() if s.get('host') and s.get('pool')}
            all_pools = sorted({s.get('pool') for s in (snap.get('slots') or {}).values()
                                if s.get('pool') and s.get('pool') != 'pool:colab' and s.get('state') != 'off'})
            have = set(((snap.get('artifacts') or {}).get(a.id) or {}).get('replicas') or ())
            if raw_targets == ['all']:
                targets = [p for p in all_pools if p not in have and p != a.from_pool]
            else:
                targets = [x if x.startswith('pool:') else host_pool.get(x, 'pool:' + x) for x in raw_targets]
        else:
            targets = raw_targets
        out = []
        for t_pool in targets:
            req = dict(artifact=a.id, to_pool=t_pool, from_pool=a.from_pool)
            if getattr(a, 'delta', False):
                req['delta'] = True
            if dst_base:
                req['dst_base'] = dst_base
            out.append(hub_api.post('/v1/stage', req))
        return j(out[0] if len(out) == 1 else dict(artifact=a.id, targets=targets, results=out))
    if a.op == 'stage' and a.scmd == 'pull-run':
        import shlex, shutil, subprocess
        tdoc = hub_api.get('/v1/task/' + a.task)
        arc = ((((tdoc.get('status') or {}).get('drive_archive') or (tdoc.get('hdr') or {}).get('drive_archive')) or {}).get('path') or '').partition('@')[0]
        if not arc:
            snap = hub_api.get('/v1/snapshot')
            arc = (((snap.get('artifacts') or {}).get('work:' + a.task) or {}).get('replicas', {}).get('pool:drive') or '').partition('@')[0]
        if not arc:
            raise SystemExit(f'{a.task} has no archived replica in the remote store (hdr.drive_archive is empty)')
        _cl = checks._cluster_mod()
        cs = _cl.colab_settings() if _cl else {'rclone': '~/.local/bin/rclone', 'rclone_conf_candidates': ('~/.config/rclone/own-client.conf', '~/.config/rclone/rclone.conf'), 'rclone_remote': 'gdrive-own'}
        conf = a.rclone_conf or os.environ.get('XK_RCLONE_CONF') or next(
            (os.path.expanduser(p) for p in cs['rclone_conf_candidates'] if os.path.isfile(os.path.expanduser(p))),
            '',
        )
        rcl = os.environ.get('XK_RCLONE') or shutil.which('rclone') or os.path.expanduser(str(cs['rclone']))
        remote_name = str(cs.get('rclone_remote') or 'gdrive-own')
        cfg_arg = f'--config {shlex.quote(conf)} ' if conf else ''
        dec = 'zstd -d -q -c |' if arc.endswith('.zst') else ('gzip -d -c |' if arc.endswith('.gz') else '')
        os.makedirs(a.out, exist_ok=True)
        cmd = f'set -o pipefail; {shlex.quote(rcl)} {cfg_arg}cat {shlex.quote(remote_name + ":" + arc)} | {dec} tar -xf - -C {shlex.quote(a.out)}'
        r = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f'failed to pull {arc}: {r.stderr[-300:]}')
        return j(dict(task=a.task, archive=arc, out=os.path.abspath(a.out), ok=True))
    if a.op == 'portable':
        if a.pcmd == 'rollout':
            r = 'all' if a.prefixes == ['all'] else [] if a.prefixes == ['none'] else a.prefixes
            return j(hub_api.post('/v1/portable', dict(rollout=r)))
        if a.pcmd == 'revert':
            return j(hub_api.post('/v1/portable', dict(revert=a.prefix)))
        if a.pcmd == 'env-register':
            sha = str(a.sha or '').strip() or _default_env_register_sha(a.tag)
            return j(hub_api.post('/v1/portable', dict(env_register=dict(tag=a.tag, path=a.path, pool=a.pool, sha=sha))))
        if a.pcmd == 'env-build':
            return j(hub_api.post('/v1/portable', dict(env_build=dict(tag=a.tag, pool=a.pool))))
        if a.pcmd == 'sync':
            return j(hub_api.post('/v1/portable', dict(sync=a.name)))
        if a.pcmd == 'adopt':
            return j(hub_api.post('/v1/portable', dict(backfill=list(a.pattern))))
        return j(hub_api.post('/v1/portable', {}))


def console_main(argv=None):
    """Entry point of the `xctl` command; `main()` itself keeps raising for library callers."""
    return user_errors.run_guarded(main, sys.argv[1:] if argv is None else argv, wants_json=lambda a: '--json' in a)


if __name__ == '__main__':
    main()
