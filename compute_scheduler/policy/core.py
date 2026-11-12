"""Deployment-owned constraints and reversible runtime policy edits."""
import copy
import difflib
import json
import math
from pathlib import Path
import re
import time
from compute_scheduler.storage import atomic, locked, read

MODES = ('conservative', 'normal', 'aggressive')
IDENTIFIER = re.compile(r'^[a-zA-Z][a-zA-Z0-9_-]{0,63}$')


class Rejected(ValueError):
    """Every rejection includes an actionable remedy."""


def require(condition, reason, remedy):
    if not condition:
        raise Rejected(f'{reason}; fix: {remedy}')


def number(value, label, low=0, integer=False):
    require(type(value) in ((int,) if integer else (int, float)) and
            math.isfinite(value) and value >= low, f'invalid {label}', 'use a finite nonnegative number')
    return value


def _validate(p):
    require(isinstance(p, dict) and p.get('version') == 1, 'unsupported policy', 'use schema version 1')
    require(set(p) == {'version', 'revision', 'machines', 'modes', 'hard_limits', 'gates'},
            'unknown or missing policy field', 'use the documented schema')
    number(p['revision'], 'revision', integer=True)
    require(isinstance(p['machines'], dict) and p['machines'], 'no machines', 'configure a machine')
    require(set(p['modes']) == set(MODES), 'invalid modes', 'declare all three modes')
    mode_fields = {'gpu_mem_frac', 'cpu_frac', 'cpu_margin', 'gpu_margin_gib', 'stack_max',
                   'start_gap_s', 'idle_mem_gib', 'idle_util_pct', 'idle_seconds', 'yield_mem_frac'}
    for mode in p['modes'].values():
        require(set(mode) == mode_fields, 'invalid mode fields', 'use the example mode schema')
        for k, v in mode.items():
            number(v, k)
        for k in ('gpu_mem_frac', 'cpu_frac', 'yield_mem_frac'):
            require(0 < mode[k] <= 1, f'invalid {k}', 'use a fraction in (0, 1]')
        number(mode['stack_max'], 'stack_max', 1, integer=True)
        require(mode['idle_util_pct'] <= 100, 'invalid idle utilization', 'use a percentage')
    gate_fields = {'probe_hours', 'family_size', 'min_gpu_busy_ratio', 'min_util_pct',
                   'peak_request_factor', 'peak_account_factor', 'peak_margin_gib', 'telemetry_max_age_s',
                   'recent_launch_s', 'probe_max_age_s', 'yield_samples', 'yield_grace_s',
                   'cpu_underuse_frac', 'cpu_underuse_seconds', 'cpu_overcommit_factor', 'cpu_min_charge_frac',
                   'opportunity_util_pct', 'opportunity_mem_frac', 'opportunity_seconds'}
    require(set(p['gates']) == gate_fields, 'invalid gates', 'use the example gate schema')
    for k, v in p['gates'].items():
        number(v, k)
    number(p['gates']['yield_samples'], 'yield samples', 1, integer=True)
    for k in ('cpu_underuse_frac', 'cpu_min_charge_frac', 'opportunity_mem_frac'):
        require(0 < p['gates'][k] <= 1, f'invalid {k}', 'use a fraction in (0, 1]')
    require(p['gates']['cpu_overcommit_factor'] >= 1 and p['gates']['opportunity_util_pct'] <= 100,
            'invalid accounting or opportunity gate', 'use a factor at least one and a valid percentage')
    require(0 < p['gates']['min_gpu_busy_ratio'] <= 1 and p['gates']['min_util_pct'] <= 100,
            'invalid efficiency gates', 'use fraction and percentage ranges')
    require(p['gates']['peak_request_factor'] >= 1 and p['gates']['family_size'] >= 1,
            'invalid evidence gates', 'use factors and family size at least one')
    require(set(p['hard_limits']) == set(p['machines']), 'hard-limit machine mismatch', 'declare limits for every machine')
    for name, m in p['machines'].items():
        require(bool(IDENTIFIER.fullmatch(name)), 'invalid machine name', 'use a simple identifier')
        fields = {'adapter', 'mode', 'priority', 'gpu_priority', 'gpus', 'cpu', 'cpu_hard_max',
                  'memory_floor_gib', 'data', 'work', 'python', 'shared', 'base_cards',
                  'max_cards', 'allow_jobs', 'ssh', 'colab_cli', 'ledger', 'disk_min_gib', 'probe_rank',
                  'swap_check_below_gib', 'swap_min_free_gib'}
        require(set(m) == fields, f'{name}: invalid fields', 'use the example machine schema')
        require(m['mode'] in MODES and m['adapter'] in ('local', 'ssh_nvidia', 'colab'),
                f'{name}: invalid adapter or mode', 'choose a supported adapter and mode')
        require(type(m['shared']) is bool and type(m['allow_jobs']) is bool,
                'invalid machine flags', 'use JSON booleans')
        require(isinstance(m['gpus'], dict) and set(m['gpus']) == set(m['gpu_priority']),
                'GPU priority mismatch', 'assign priority to every allowed GPU')
        for g, cap in m['gpus'].items():
            require(g.isdigit(), 'invalid GPU index', 'use numeric strings')
            number(cap, 'GPU capacity', 0.01)
            number(m['gpu_priority'][g], 'GPU priority', 1, integer=True)
            require(m['gpu_priority'][g] <= 9, 'GPU priority out of range', 'use configured priority range 1..9')
        for k in ('priority', 'cpu', 'cpu_hard_max', 'base_cards', 'max_cards', 'probe_rank'):
            number(m[k], k, integer=True)
        require(m['base_cards'] <= m['max_cards'] <= len(m['gpus']), 'invalid card counts', 'use base <= max <= allowed GPU count')
        require(m['cpu'] <= m['cpu_hard_max'], 'CPU base exceeds ceiling', 'reduce base CPU')
        for k in ('memory_floor_gib', 'disk_min_gib', 'swap_check_below_gib', 'swap_min_free_gib'):
            number(m[k], k)
        require(isinstance(m['data'], dict), 'invalid data labels', 'map labels to local paths')
        require(len({k.upper().replace('-', '_') for k in m['data']}) == len(m['data']),
                'data labels collide after normalization', 'use distinct XP_DATA environment names')
        require(all(IDENTIFIER.fullmatch(k) and isinstance(v, str) for k, v in m['data'].items()),
                'invalid data label', 'use identifiers mapped to paths')
        require(isinstance(m['work'], str) and isinstance(m['python'], str), 'invalid paths', 'use path strings')
        if m['adapter'] == 'ssh_nvidia':
            require(isinstance(m['ssh'], str) and re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.@-]*', m['ssh']),
                    'invalid SSH alias', 'use a trusted SSH alias without options')
        if m['adapter'] == 'colab':
            require(not m['allow_jobs'], 'Colab is read-only', 'disable job submission for this adapter')
        hard = p['hard_limits'][name]
        require(set(hard) == {'gpus', 'gpu_gib', 'cpu', 'max_cards', 'excess_resumable_only'},
                'invalid hard limits', 'declare the complete hard-limit schema')
        require(type(hard['excess_resumable_only']) is bool and isinstance(hard['gpus'], list),
                'invalid hard-limit types', 'use a GPU list and boolean')
        for k in ('gpu_gib', 'cpu', 'max_cards'):
            number(hard[k], 'hard ' + k)
        require(set(m['gpus']) <= set(hard['gpus']) and m['max_cards'] <= hard['max_cards'] and
                m['cpu_hard_max'] <= hard['cpu'] and all(c <= hard['gpu_gib'] for c in m['gpus'].values()),
                f'{name}: hard limit exceeded', 'reduce configured limits; modes cannot bypass deployment constraints')
    return p


def validate(p):
    try:
        return _validate(p)
    except (TypeError, KeyError, AttributeError) as exc:
        raise Rejected('malformed policy; fix: use the complete documented JSON schema') from exc


def effective(p, name):
    m = p['machines'][name]
    mode = p['modes'][m['mode']]
    hard = p['hard_limits'][name]
    return dict(mode, gpus={g: min(cap * mode['gpu_mem_frac'], hard['gpu_gib']) for g, cap in m['gpus'].items()},
                cpu=min(m['cpu_hard_max'], hard['cpu'], max(1, int(m['cpu'] * mode['cpu_frac']))),
                cpu_hard_max=min(hard['cpu'], max(1, int(m['cpu_hard_max'] * mode['cpu_frac']))), max_cards=min(m['max_cards'], hard['max_cards']))


def runtime_edit(before, after):
    validate(after)
    a, b = copy.deepcopy(before), copy.deepcopy(after)
    for name in a['machines']:
        require(name in b['machines'], 'machine set is locked', 'redeploy configuration offline')
        for key in ('mode', 'gpu_priority', 'cpu', 'cpu_hard_max'):
            a['machines'][name].pop(key)
            b['machines'][name].pop(key)
    for mode in MODES:
        for key in ('yield_mem_frac', 'cpu_margin'):
            a['modes'][mode].pop(key)
            b['modes'][mode].pop(key)
    a.pop('revision'); b.pop('revision')
    require(a == b, 'deployment constraints are locked', 'edit only modes, priorities, CPU targets/margins and yield fraction')


def diff(a, b):
    return '\n'.join(difflib.unified_diff(json.dumps(a, indent=2, sort_keys=True).splitlines(),
                                        json.dumps(b, indent=2, sort_keys=True).splitlines(),
                                        fromfile='current', tofile='proposed', lineterm=''))


class PolicyStore:
    def __init__(self, path):
        self.path = Path(path)
        self.history = self.path.parent / ('.' + self.path.name + '.history')

    def load(self):
        return validate(read(self.path))

    def apply(self, proposed, rollback=False):
        with locked(str(self.path) + '.lock'):
            before = self.load()
            if rollback:
                proposed = read(self.history / 'previous.json')
                require(proposed is not None, 'no rollback revision', 'apply a policy change first')
                proposed['revision'] = before['revision']
            runtime_edit(before, proposed)
            require(proposed['revision'] == before['revision'], 'stale revision', 'reload policy and reapply edits')
            after = copy.deepcopy(proposed)
            after['revision'] += 1
            self.history.mkdir(exist_ok=True)
            # Full preimage is durable before the single-file commit point.
            atomic(self.history / f"revision-{before['revision']}.json", before)
            atomic(self.history / 'previous.json', before)
            atomic(self.path, after)
            with (self.history / 'audit.jsonl').open('a') as stream:
                stream.write(json.dumps({'time': time.time(), 'action': 'rollback' if rollback else 'apply',
                                         'revision': after['revision']}) + '\n')
                stream.flush()
            return after
