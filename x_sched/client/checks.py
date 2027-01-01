"""Checks before jobs are sent: performance receipts, the reasons of pins, time estimates, and the gates of a deployment."""
import os
import re
import sys

from ..cluster import cluster_json
from ..gates import registry
from ..gates.directives import is_probe, job_gpu_h, jobs_of, merged_headers, positive
from ..gates.perf_gate import prior_card_gpu_h
from ..gates.receipt_eta import eval_exempt_hint, packed_of, receipt_eta_mismatch, steps_of
from ..gates.receipt_rules import GATE_GPU_H
from ..kernel.schema import header
from . import hub_api

_CLIPS = re.compile(r'(?:clips|n_clips|samples|n_samples)\s*[:=]\s*(\d+)', re.I)


def code_root():
    """The directory to which the paths in jobs belong."""
    return os.environ.get('XK_CODE_ROOT') or os.getcwd()


def perf_check(specs, extra=None, dry=False):
    """Ask the performance gate (gates/perf_gate.py), and end the command if it rejects the jobs. Returns what it says: off, ok, exempt or warn.

    Even if it is off, it puts the kind of each job and the gpu_busy of its receipt into the header, because the Hub plans with them."""
    mode, tasks, free_cards, prior = cluster_json.perf_gate_mode(), None, None, 0.0
    hs = merged_headers(specs, header)
    gpu_h = sum(job_gpu_h(h) for h in hs)
    if mode != 'off' and gpu_h > 0:
        try:
            snap = hub_api.get('/v1/snapshot')
            tasks = snap.get('tasks')
            busy_slots = {a.get('slot') for a in (snap.get('attempts') or {}).values() if a.get('state') in ('starting', 'running')}
            free_cards = sum(1 for sid, s in (snap.get('slots') or {}).items()
                             if s.get('state') == 'up' and sid not in busy_slots and float(s.get('vram') or 0) >= 8.0)
        except (Exception, SystemExit):          # noqa: BLE001  If nobody reaches the Hub, sending the jobs is going to fail and to say why
            tasks, free_cards = None, None
        if gpu_h < GATE_GPU_H:
            prior = prior_card_gpu_h(tasks, {h.get('card') for h in hs} - {'', None})
    gate = registry.default_registry().get('perf_gate') or registry.PerfGate()
    res = gate.check(specs, dict(header_fn=header, root=code_root(), extra=extra, dry=dry, perf_gate_mode=mode,
                                 prior_gpu_h=prior, tasks=tasks, free_cards=free_cards))
    if not res.ok:
        raise SystemExit('Performance gate rejected submission:\n  ' + '\n  '.join(res.errors))
    if res.verdict == 'warn':
        sys.stderr.write('[perf_gate warn] Performance gate rejected submission:\n  ' + '\n  '.join(res.warnings) + '\n')
    else:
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
    ctx = dict(header_fn=header, root=code_root(), extra=extra, dry=dry, policy=pol, cluster_profile=prof, **pol)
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
    hints = ((job.name, eval_exempt_hint(job)) for job in jobs_of(specs, header, code_root(), raw))
    return [dict(job=name, kind='eval_perf_exempt_est_h', hint=hint) for name, hint in hints if hint]


def check_plan_eta_scale(specs, raw=None):
    """Hints for jobs of a plan whose `est_h` does not fit the amount of their work, compared to the run that was measured.

    Besides the receipt, a plan can say how much that run did: `receipt_clips`, `base_packed` and `base_epochs`."""
    raw, hints = raw or {}, []
    plan_jobs = {j.get('name'): j for j in raw.get('jobs') or () if isinstance(j, dict)}
    for job in jobs_of(specs, header, code_root(), raw):
        own = plan_jobs.get(job.name) or {}
        said = {**raw, **job.h, **own}
        hours, clips, packed = job.hours, said.get('manifest_clips') or said.get('clips'), packed_of(job, own)
        if not hours:
            continue
        in_receipt = _CLIPS.search(job.receipt.text) if job.receipt else None
        factor, basis = 1.0, []
        for what, now, before in (('clips', clips, said.get('receipt_clips') or in_receipt and in_receipt[1]), ('packed', packed, said.get('base_packed')),
                                  ('epochs', said.get('epochs'), said.get('base_epochs'))):
            now, before = positive(now), positive(before)
            if now and before:
                factor *= now / before
                basis.append(f'{what} {now:g}/{before:g} (\u00d7{now / before:.2f})')
        if factor > 1.2:
            enough = round(hours * factor, 2)
            hints.append(dict(
                job=job.name, declared_est_h=round(hours, 3), recommended_est_h=enough, scale_factor=round(factor, 2), basis=' \u00d7 '.join(basis),
                hint=f'{job.name}: est_h={hours:g}h is not scaled by {" * ".join(basis)}; consider raising to {enough}h (or check `xctl eta {job.name}`)'))
        if job.receipt and not is_probe(job.name, job.d):
            hints.append(receipt_eta_mismatch(job.name, hours, job.receipt, packed=packed, steps=steps_of(job, own), epochs=said.get('epochs'), clips=clips,
                                              base_packed=said.get('base_packed')))
    return [hint for hint in hints if hint]
