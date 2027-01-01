"""The performance gate: what a job has to say and to show before it may use a GPU for long. By default it is off, see profiles.py.

- kinds.py: the kind of its work, and how this fills its GPU or its cores
- receipt_rules.py: what a short run has measured, which has to fit what the job asks for
- lint.py: common mistakes in its code

`# <rule>_exempt=<reason>` skips a rule. The audit log keeps the reason.
"""
import os

from ..kernel import hooks
from . import kinds, lint, pin_policy, receipt_rules
from .directives import as_int, is_probe, job_directives, job_gpu_h, jobs_of, merged_headers
from .receipt_eta import packed_of, receipt_eta_mismatch, steps_of
from .receipts import Receipt


class Findings:
    """What is wrong with a submission, what its user should know, and the rules that it has a reason to skip."""

    def __init__(self):
        self.problems, self.warnings, self.receipt_warnings, self.exempts = [], [], [], []

    def skip(self, rule, reason):
        if (rule, reason) not in self.exempts:
            self.exempts.append((rule, reason))

    def problem(self, text):
        """Several jobs often share a receipt, and what is wrong with it is said once."""
        if text not in self.problems:
            self.problems.append(text)


def check(specs, header_fn, root, extra=None, prior_gpu_h=0.0, tasks=None, free_cards=None):
    """Look at a submission, and change nothing: {problems, warnings, receipt_warnings, exempts, gpu_h}.

    `extra` is what was given for all of its jobs together. `prior_gpu_h` is what unfinished jobs of the same card need (or a large submission
    could be sent in small parts). `tasks` and `free_cards`, the number of GPUs that nobody uses, are from the Hub."""
    jobs, found = jobs_of(specs, header_fn, root, extra), Findings()
    with_gpu, gpu_h = [job for job in jobs if job.gpu_gib > 0], sum(job_gpu_h(job.h) for job in jobs)
    receipt_rules.check(with_gpu, tasks, gpu_h + prior_gpu_h, found)
    problems, warnings = pin_policy.debug_pins(jobs)
    found.problems += problems
    found.warnings += warnings
    others = {**(tasks or {}), **{job.name: job.h for job in jobs if job.h}}
    for job in jobs:
        kinds.check(job, jobs, free_cards, found)
        lint.check(job, found, others)
        _check_hours(job, found)
    if with_gpu and gpu_h + prior_gpu_h >= receipt_rules.GATE_GPU_H:
        receipt_rules.check_large(with_gpu, gpu_h, prior_gpu_h, found)
    return dict(vars(found), gpu_h=gpu_h)


def _check_hours(job, found):
    """Whether a job expects to need about as long as its receipt says."""
    if job.receipt and not is_probe(job.name, job.d):
        mismatch = receipt_eta_mismatch(job.name, job.hours, job.receipt, packed=packed_of(job), steps=steps_of(job), epochs=job.h.get('epochs'),
                                        clips=job.h.get('manifest_clips') or job.h.get('clips'))
        if mismatch:
            found.warnings.append(mismatch['hint'])


def prior_card_gpu_h(tasks, cards):
    """The GPU hours that unfinished jobs of these cards need."""
    return sum(job_gpu_h(task) for task in (tasks or {}).values() if task.get('card') in cards and task.get('state') not in ('done', 'failed', 'cancelled'))


def stamp_spec_metadata(specs, root, extra=None):
    """Put what the Hub wants to know for its plan into the headers: the kind, the receipt and its gpu_busy, packed, and perf_probe. This works without the gate, too."""
    for sp in specs:
        d, hdr = job_directives(sp.get('script'), extra), sp.setdefault('header', {})
        if kind := d.get('kind') or hdr.get('kind'):
            sp['kind'] = hdr['kind'] = str(kind).strip().lower()
        if receipt := str(d.get('perf_receipt') or hdr.get('perf_receipt') or '').split():
            hdr['perf_receipt'] = receipt[0]
            if busy := Receipt(receipt[0], root).busy:
                hdr.setdefault('receipt_gpu_busy', round(busy, 3))
        if packed := as_int(d.get('packed')):
            hdr.setdefault('packed', packed)
        if is_probe(sp.get('name', ''), d):
            hdr['perf_probe'] = 1


def record(specs, header_fn, result, actor=None):
    """Tell the user what was rejected, and which rules were skipped. Most of this can wait for the daily digest."""
    names, first = [sp.get('name', '?') for sp in specs], (merged_headers(specs[:1], header_fn) or [{}])[0]
    line, card = first.get('line') or '', first.get('card') or ''
    if result['problems']:
        hooks.notify('perf_reject', f'Performance gate rejected {len(names)} job(s): ' + '; '.join(result['problems'])[:1500],
                     line=line, digest=True, extra=dict(tasks=names[:50], card=card))
        return
    if result['receipt_warnings']:
        hooks.notify('perf_receipt_grace', 'Performance receipt warnings: ' + '; '.join(result['receipt_warnings'])[:1500], line=line, digest=True)
    if result['exempts']:
        who = actor or os.environ.get('XP_ACTOR') or 'xctl'
        text = (f'Skipped performance gate: {len(names)} job(s) ({names[0]}{"..." if len(names) > 1 else ""}, card {card or "-"}, est {result["gpu_h"]:.1f} GPU-h) '
                + '; '.join(f'{rule}={reason}' for rule, reason in result['exempts']))
        hooks.audit_log(who, text, job=names[0], line=line, card=card)
        hooks.notify('perf_exempt', f'[{who}] {text}', line=line, digest=result['gpu_h'] < receipt_rules.GATE_GPU_H)
