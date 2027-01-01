"""Checks before jobs are sent: the gates that may refuse them, and hints about their estimates of time."""
import contextlib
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
_SHOWN = 20             # of the texts of one gate. A large plan makes the same mistake in each job


class Rejected(SystemExit):
    """Gates refuse the jobs. `reasons` are their texts. A command that does not catch this prints them and ends with status 1."""

    def __init__(self, refused):
        self.reasons = [reason for result in refused for reason in result.errors or ['rejected']]
        super().__init__('\n'.join('\n  '.join([f'Rejected by {result.gate}:', *_shown(result.errors or ['rejected'])]) for result in refused))


def _shown(texts):
    return [*texts[:_SHOWN], *([f'... and {len(texts) - _SHOWN} more'] if len(texts) > _SHOWN else [])]


def code_root():
    """The directory to which the paths in jobs belong."""
    return os.environ.get('XK_CODE_ROOT') or os.getcwd()


def ask_gates(specs, flags=None, root=None, actor=None, dry=False, say=lambda text: print('Warning: ' + text, file=sys.stderr)):
    """Ask the gates about jobs before they are sent: for the reasons of pins, about performance, and then those that the deployment adds.

    Returns {name of the gate: its result}, or raises Rejected. Without a rule to check, too, the headers of the jobs get what the Hub wants to know
    for its plan, such as the kind of a job. `flags` are directives for all of the jobs, `root` is the directory to which their paths belong (by default
    XK_CODE_ROOT or the current one), `actor` is who sends them, and `dry` says that they are not going to be sent. `say` gets each warning."""
    profile = cluster_json.load_cluster_profile()
    policy = cluster_json.policy_settings(profile=profile)
    ctx = dict(header_fn=header, root=root or code_root(), extra=flags, actor=actor, dry=dry, policy=policy, cluster_profile=profile, **policy)
    if policy['perf_gate_mode'] != 'off':
        ctx.update(_other_jobs(specs))
    results, refused = {}, []
    with contextlib.redirect_stdout(sys.stderr):         # A gate that prints must not spoil `--json` or the answers of the MCP server
        try:
            gates = registry.load_configured_gates(profile=profile)
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f'A gate cannot be loaded ({type(e).__name__}: {e}). Look at `gates` in cluster.json and at XK_GATES.') from None
        for name in gates.names():
            result, = gates.run(specs, {**ctx, 'dry': dry or bool(refused)}, only=[name])
            results[name] = result
            if result.errors or not result.ok:
                refused.append(result)
    for name, result in results.items():
        for text in _shown(result.warnings):
            say(f'{name}: {text}')
    if refused:
        raise Rejected(refused)
    return results


def _other_jobs(specs):
    """What the performance gate wants to know about the queue, as far as the Hub answers. If it does not, sending the jobs is going to say why."""
    hs = merged_headers(specs, header)
    if (gpu_h := sum(job_gpu_h(h) for h in hs)) <= 0:
        return {}
    try:
        snap = hub_api.get('/v1/snapshot')
    except (Exception, SystemExit):          # noqa: BLE001
        return {}
    tasks, used = snap.get('tasks'), {a.get('slot') for a in (snap.get('attempts') or {}).values() if a.get('state') in ('starting', 'running')}
    free = sum(1 for slot, s in (snap.get('slots') or {}).items() if s.get('state') == 'up' and slot not in used and float(s.get('vram') or 0) >= 8.0)
    return dict(tasks=tasks, free_cards=free, prior_gpu_h=prior_card_gpu_h(tasks, {h.get('card') for h in hs} - {'', None}) if gpu_h < GATE_GPU_H else 0.0)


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
