"""Checks before jobs are sent: performance receipts, the reasons of pins, time estimates, and the gates of a deployment."""
import os
import re
import sys

from ..cluster import cluster_json
from ..gates import perf_gate, registry
from ..gates.perf_gate import GATE_KEYS
from ..kernel.schema import header
from . import hub_api


def _attach_receipt_busy(specs, hs, root):
    """Attach measured gpu_busy from perf_receipt onto spec headers so scheduling honors high-SM receipts from run #1."""
    for sp, h in zip(specs, hs):
        hdr = sp.setdefault('header', {})
        rec_raw = str(hdr.get('perf_receipt') or h.get('perf_receipt') or '').strip()
        if not rec_raw:
            continue
        rec_p = rec_raw.split()[0]
        hdr.setdefault('perf_receipt', rec_p)
        if 'receipt_gpu_busy' not in hdr:
            rb = perf_gate.receipt_busy(rec_p, root)
            if isinstance(rb, (int, float)) and 0.0 < rb <= 1.0:
                hdr['receipt_gpu_busy'] = round(float(rb), 3)


def perf_check(specs, extra=None, dry=False):
    """Run the performance gate (x_sched/gates/perf_gate.py via the gate registry): validate # kind=,
    per-kind rules, and # perf_receipt= according to the active policy profile; always stamps optional
    # kind= and receipt_gpu_busy onto each spec so scheduling honors them even under the default profile."""
    hs = perf_gate.merged_headers(specs, header)
    root = os.environ.get('XK_CODE_ROOT') or os.getcwd()
    mode = cluster_json.perf_gate_mode()
    prior, tasks, free_cards = 0.0, None, None
    if mode != 'off':
        gpu_h = sum(perf_gate.job_gpu_h(h) for h in hs)
        cards = {h.get('card') for h in hs} - {'', None}
        if gpu_h > 0:                            # Query hub snapshot for prior card GPU-h, probe counts, and free cards
            try:
                snap = hub_api.get('/v1/snapshot')
                tasks = snap.get('tasks')
                busy_slots = {a.get('slot') for a in (snap.get('attempts') or {}).values()
                              if a.get('state') in ('starting', 'running') and a.get('slot')}
                free_cards = sum(1 for sid, s in (snap.get('slots') or {}).items()
                                 if s.get('state') == 'up' and sid not in busy_slots and float(s.get('vram') or 0) >= 8.0)
            except (Exception, SystemExit):      # noqa: BLE001  Submit itself will fail if hub is unreachable
                tasks, free_cards = None, None
        if 0 < gpu_h < perf_gate.GATE_GPU_H and cards and tasks is not None:
            prior = perf_gate.prior_card_gpu_h(tasks, cards)
    ctx = dict(
        header_fn=header,
        root=root,
        extra=extra,
        dry=dry,
        perf_gate_mode=mode,
        prior_gpu_h=prior,
        tasks=tasks,
        free_cards=free_cards,
    )
    gate = registry.default_registry().get('perf_gate') or registry.PerfGate()
    res = gate.check(specs, ctx)
    _attach_receipt_busy(specs, hs, root)
    if mode == 'off':
        return 'off'
    if mode == 'warn':
        if res.verdict == 'warn' and res.warnings:
            sys.stderr.write('[perf_gate warn] Performance gate rejected submission:\n  ' + '\n  '.join(res.warnings) + '\n')
            return 'warn'
        for w in res.warnings:
            print('Warning: ' + w, file=sys.stderr)
        return res.verdict or 'ok'
    if not res.ok:
        raise SystemExit('Performance gate rejected submission:\n  ' + '\n  '.join(res.errors))
    for w in res.warnings:
        print('Warning: ' + w, file=sys.stderr)
    return res.verdict or 'ok'


def pin_check(specs):
    """Validate placement pin policies via x_sched/gates/pin_policy.py according to pin_gate_mode/policy_profile."""
    gate = registry.default_registry().get('pin_policy') or registry.PinPolicyGate()
    res = gate.check(specs, dict(header_fn=header, pin_gate_mode=cluster_json.pin_gate_mode()))
    if res.warnings:
        sys.stderr.write(
            '[pin_policy warn] ' + '; '.join(res.warnings[:20])
            + (f' ... and {len(res.warnings) - 20} more' if len(res.warnings) > 20 else '') + '\n'
        )
    if not res.ok or res.errors:
        bad = res.errors or ['rejected']
        raise SystemExit('pin policy rejected (x_sched/gates/pin_policy.py):\n' + '\n'.join(bad[:20]) +
                         (f'\n... and {len(bad) - 20} more' if len(bad) > 20 else ''))
    return res.verdict or 'ok'


def custom_gates_check(specs, extra=None, dry=False):
    """Run any custom submission gates registered programmatically, via cluster.json/XK_GATES, or entry points."""
    prof = cluster_json.load_cluster_profile()
    pol = cluster_json.policy_settings(profile=prof)
    root = os.environ.get('XK_CODE_ROOT') or os.getcwd()
    ctx = dict(header_fn=header, root=root, extra=extra, dry=dry, policy=pol, cluster_profile=prof, **pol)
    results = registry.load_configured_gates(profile=prof).run(specs, ctx, skip=('pin_policy', 'perf_gate'))
    for res in results:
        for w in res.warnings:
            sys.stderr.write(f'[gate:{res.gate} warn] {w}\n')
        if not res.ok or res.errors:
            errs = res.errors or ['rejected']
            raise SystemExit(f'gate {res.gate} rejected submission:\n  ' + '\n  '.join(errs))
    return results


def check_perf_exempt_eval_hints(specs, raw=None):
    """Return non-blocking review hints when a perf_exempt eval job appears to underestimate est_h."""
    try:
        hs = perf_gate.merged_headers(specs, header)
    except Exception:  # noqa: BLE001
        return []
    extra = {k: (raw or {}).get(k) for k in GATE_KEYS}
    out = []
    for sp, h in zip(specs, hs):
        try:
            d = perf_gate.job_directives(sp.get('script') or '', extra)
            msg = perf_gate.eval_exempt_hint(sp.get('name') or '', sp.get('script') or '', h=h, d=d)
        except Exception:  # noqa: BLE001
            msg = None
        if msg:
            out.append(dict(job=sp.get('name'), kind='eval_perf_exempt_est_h', hint=msg))
    return out


def check_plan_eta_scale(specs, raw=None, root=None):
    """detect under-scaled est_h vs manifest clips / packed / epochs AND >2x discrepancy vs perf_receipt step_s."""
    raw = raw if isinstance(raw, dict) else {}
    raw_jobs = {j.get('name'): j for j in (raw.get('jobs') or []) if isinstance(j, dict) and j.get('name')}
    root = root or os.environ.get('XK_CODE_ROOT') or os.getcwd()
    warnings = []
    _CLIP_RE = re.compile(r'(?:clips|n_clips|samples|n_samples)\s*[:=]\s*(\d+)', re.I)
    for sp in specs:
        name = sp.get('name') or ''
        hdr = sp.get('header') or {}
        rj = raw_jobs.get(name) or {}
        script = sp.get('script') or ''
        d = perf_gate.job_directives(script, {k: raw.get(k) for k in GATE_KEYS})
        est_h = float(hdr.get('est_h') or (float(hdr.get('est_s') or 0) / 3600.0) or rj.get('est_h') or 0.0)
        if est_h <= 0:
            continue
        cur_clips = rj.get('manifest_clips') or raw.get('manifest_clips') or hdr.get('manifest_clips') or rj.get('clips') or hdr.get('clips')
        base_clips = rj.get('receipt_clips') or raw.get('receipt_clips') or hdr.get('receipt_clips')
        rec_p = hdr.get('perf_receipt') or d.get('perf_receipt') or rj.get('perf_receipt') or raw.get('perf_receipt')
        if rec_p:
            rec_p = str(rec_p).split()[0]
        rec_abs = (rec_p if os.path.isabs(rec_p) else os.path.join(root, rec_p)) if rec_p else ''
        if base_clips is None and rec_abs:
            try:
                with open(os.path.expanduser(rec_abs), encoding='utf-8', errors='ignore') as _rf:
                    txt = _rf.read(8192)
                m = _CLIP_RE.search(txt)
                if m:
                    base_clips = int(m.group(1))
            except OSError:
                pass
        ratios = []
        factor = 1.0
        job_packed = perf_gate.extract_job_packed(script, h=hdr, raw_job=rj, d=d)
        for label, cv, bv in (
            ('clips', cur_clips, base_clips),
            ('packed', job_packed, rj.get('base_packed') or raw.get('base_packed')),
            ('epochs', rj.get('epochs') or hdr.get('epochs'), rj.get('base_epochs') or raw.get('base_epochs')),
        ):
            try:
                if cv is not None and bv is not None and float(cv) > 0 and float(bv) > 0:
                    r = float(cv) / float(bv)
                    factor *= r
                    ratios.append(f'{label} {float(cv):g}/{float(bv):g} (×{r:.2f})')
            except (TypeError, ValueError):
                pass
        if factor > 1.2:
            rec_h = round(est_h * factor, 2)
            warnings.append(dict(
                job=name, declared_est_h=round(est_h, 3), recommended_est_h=rec_h,
                scale_factor=round(factor, 2), basis=' × '.join(ratios),
                hint=f'{name}: est_h={est_h:g}h is not scaled by {" * ".join(ratios)}; consider raising to {rec_h}h (or check `xctl eta {name}`)',
            ))
        if rec_p and not perf_gate.is_probe(name, d):
            eta_mm = perf_gate.receipt_eta_mismatch(
                name,
                est_h,
                rec_p,
                root,
                packed=job_packed,
                steps=perf_gate.extract_job_steps(script, h=hdr, raw_job=rj),
                epochs=rj.get('epochs') or hdr.get('epochs') or raw.get('epochs'),
                clips=cur_clips,
                base_packed=rj.get('base_packed') or raw.get('base_packed'),
            )
            if eta_mm:
                warnings.append(eta_mm)
    return warnings
