"""How long a job takes, going by the time per step in its receipt, and hints for jobs that expect something else."""
import re

from ..kernel import runstats
from .directives import as_int, exempt_ok, positive

_ALIKE = {'it': 'step', 'iter': 'step', 'sample': 'clip', 'item': 'clip', 'video': 'clip', 'q': 'clip'}
_VALUE, _TIME = r'(\d+(?:\.\d+)?)\s*', r'(ms|msec|s|sec|secs|seconds?|min|mins|m|h|hr|hrs|hours?)'
_UNIT = r'steps?|its?|iters?|clips?|samples?|items?|epochs?|runs?|trials?'
_TIME_PER_UNIT = re.compile(_VALUE + _TIME + rf'\s*/\s*({_UNIT}|videos?|q)\b', re.I)          # 450 ms/step
_UNITS_PER_TIME = re.compile(_VALUE + rf'({_UNIT})\s*/\s*' + _TIME + r'\b', re.I)              # 0.22 step/s
_BARE = re.compile(r'^\s*' + _VALUE + rf'(?:{_TIME}\b)?(?=\s*(?:$|[@(;,]))', re.I)             # 12.0
_PACKED = re.compile(r'(?<![A-Za-z0-9_])(?:packed|k)\s*[:=]\s*(\d+)\b', re.I)

_STEP_KEYS = ('steps', 'max_steps', 'total_steps', 'train_steps', 'num_steps', 'n_steps')
_STEPS_HEADER = re.compile(r'^\s*#\s*(?:max_|total_|train_|num_|n_)?steps\s*=\s*(\d+)\b', re.M | re.I)
_STEPS_OPTION = re.compile(r'(?<![A-Za-z0-9_-])--(?:(?:max|total|train|num|n)[-_])?(?:steps|iters)(?:=|\s+)(\d+)\b', re.I)
_STEPS_IN_WORDS = re.compile(r'(?<!\w)(\d{2,8})\s*steps?\b(?!\s*/\s*(?:epoch|epochs|s|sec|min|m|h|hr)\b)', re.I)
_NOT_ALL_STEPS = re.compile(r'(?:every|eval|val|save|log|warmup|warm-up|ckpt|checkpoint|interval|per)\s*$', re.I)
_PACKED_IN_WORDS = re.compile(r'(?:(?<![A-Za-z0-9_])k\s*=\s*(\d+)\s*packed\b|(?<![A-Za-z0-9_])packed\s*[:=]\s*(\d+)\b)', re.I)
_CHECKPOINT = re.compile(r'[\w./${}\-]+\.(?:pt|pth|ckpt|safetensors|bin)\b')


def _seconds(unit):
    return 1e-3 if unit.lower().startswith('ms') else {'s': 1.0, 'm': 60.0, 'h': 3600.0}[unit[0].lower()]


def _unit(word):
    word = word.lower().rstrip('s')
    return _ALIKE.get(word, word)


def _read_time(raw, bare_is_rate):
    """'450 ms/step (packed=8)', '0.22 step/s' or '12.0' as dict(sec_per_unit, unit, receipt_packed), or None."""
    each, rate, bare = _TIME_PER_UNIT.search(raw), _UNITS_PER_TIME.search(raw), _BARE.match(raw)
    seconds, unit = 0.0, None
    if each and (not rate or each.start() <= rate.start()):
        seconds, unit = float(each[1]) * _seconds(each[2]), _unit(each[3])
    elif rate and float(rate[1]) > 0:
        seconds, unit = _seconds(rate[3]) / float(rate[1]), _unit(rate[2])
    elif bare and float(bare[1]) > 0:
        seconds, unit = float(bare[1]) * _seconds(bare[2] or 's'), 'step'
        if bare_is_rate and not bare[2]:
            seconds = 1.0 / seconds
    packed = _PACKED.search(raw)
    return dict(sec_per_unit=seconds, unit=unit, receipt_packed=int(packed[1]) or None if packed else None) if seconds else None


def time_per_unit(receipt):
    """dict(sec_per_unit, unit, receipt_packed, source), or None: the time per step, clip, epoch or run, and how many models were trained at once."""
    packed = as_int(receipt.values.get('packed')) or 0
    for source in ('step_s', 'n1_step_s'):
        found = _read_time(receipt.get(source), bare_is_rate=source == 'n1_step_s')
        if found:
            if found['receipt_packed'] is None:
                found['receipt_packed'] = packed if packed > 0 else 1 if source == 'n1_step_s' else None
            return dict(found, source=source)
    return None


def steps_of(job, plan=None):
    """How many steps a job does: from its fields, else `# steps=`, else an option such as `--max-steps`, else from the text in `why`. `plan` has its fields in a plan."""
    plan = plan or {}
    fields = [as_int(src.get(k)) for src in (plan, job.h) for k in _STEP_KEYS]
    without_comments = re.sub(r'(?m)^\s*#.*$', '', job.script)
    options = [int(m[1]) for m in (_STEPS_HEADER.search(job.script), _STEPS_OPTION.search(without_comments)) if m]
    why = str(plan.get('why') or job.h.get('why') or '')
    words = [int(m[1]) for m in _STEPS_IN_WORDS.finditer(why) if not _NOT_ALL_STEPS.search(why[max(0, m.start() - 24):m.start()])]
    return next((n for n in (*fields, *options, *words) if n and n > 0), None)


def packed_of(job, plan=None):
    """How many models a job trains at once: from its fields, else `# packed=`, else from the text in `why`."""
    plan = plan or {}
    words = _PACKED_IN_WORDS.search(str(plan.get('why') or job.h.get('why') or ''))
    numbers = [as_int(src.get('packed')) for src in (plan, job.h, job.d)] + ([int(words[1] or words[2])] if words else [])
    return next((n for n in numbers if n and n > 0), None)


def _hours(receipt, packed, steps, epochs, clips, base_packed):
    """(hours, unit, how this was computed) for a job, or None if the receipt or the job does not say enough."""
    timing = time_per_unit(receipt)
    if not timing:
        return None
    unit, seconds = timing['unit'], timing['sec_per_unit']
    count = 1.0 if unit == 'run' else positive(dict(step=steps, clip=clips, epoch=epochs).get(unit))
    if not count:
        return None
    factor, basis = 1.0, f"receipt {timing['source']}={seconds:g} s/{unit}"
    measured, wanted = positive(timing['receipt_packed']) or positive(base_packed), positive(packed)
    if wanted and measured and wanted != measured:
        factor, basis = wanted / measured, f'{basis} x packed {wanted:g}/{measured:g}'
    if unit != 'run':
        basis += f' x {count:g} {unit}s'
    hours = seconds * factor * count / 3600.0
    return hours, unit, f'{basis} = {hours:.2f}h'


def receipt_eta_mismatch(name, est_h, receipt, *, packed=None, steps=None, epochs=None, clips=None, base_packed=None):
    """A warning, as a dict with the numbers, if a job expects to need less than half or more than twice as long as its receipt says. Else None."""
    declared, measured = positive(est_h), _hours(receipt, packed, steps, epochs, clips, base_packed)
    if not declared or not measured:
        return None
    hours, unit, basis = measured
    if hours > declared:
        direction, ratio, matters = 'underestimate', hours / declared, hours >= 0.10
    else:
        # `s/run` is the time of another job, and this one may do more.
        direction, ratio, matters = 'overestimate', declared / hours, declared > 0.25 and unit != 'run'
    if ratio <= 2.0 or not matters:
        return None
    return dict(
        job=name,
        kind='receipt_eta_mismatch',
        direction=direction,
        declared_est_h=round(declared, 3),
        receipt_est_h=round(hours, 3),
        recommended_est_h=round(hours, 2),
        ratio=round(ratio, 2),
        scale_factor=round(hours / declared, 2),
        receipt=receipt.name,
        basis=basis,
        hint=(f'{name} [ETA_RECEIPT_MISMATCH]: declared est_h={declared:g}h differs by {ratio:.1f}x ({direction}) '
              f'from receipt {receipt.name} estimate {hours:.2f}h ({basis}); verify and update est_h'),
    )


def eval_exempt_hint(job):
    """A hint if an evaluation that skips the receipt says it takes less than half an hour, but looks longer. Else None."""
    hours = job.hours
    if job.kind != 'eval' or not exempt_ok(job.d.get('perf_exempt')) or not 0 < hours < 0.5:
        return None
    checkpoints = max(as_int(job.d.get('ckpts')) or 0, len(set(_CHECKPOINT.findall(job.script))))
    before = positive((runstats.measured_before(job.name).get('recommend') or {}).get('run_h_p50'))
    reasons = []
    if before and before >= 3 * hours:
        reasons.append(f'family measured P50 {before:.2f}h')
    if checkpoints >= 10:
        reasons.append(f'{checkpoints} checkpoints')
    if not reasons:
        return None
    return (f'eval job {job.name} est_h={hours:g} may be underestimated ({", ".join(reasons)}; '
            f'perf_exempt skips receipt ETA cross-checking); please verify est_h')
