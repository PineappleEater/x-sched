"""Machine profiles and sparse policy updates shared by the Hub, panel and demo."""
import time


MODE_RANK = {'gentle': 0, 'balanced': 1, 'greedy': 2}
MODE_TABLE = {
    'gentle': dict(share_util_pct=20.0, gpu_margin_gib=4.0, pack=0.88, stack_heavy=False, stack_probe_s=900.0, tier_over=6.0),
    'balanced': dict(share_util_pct=50.0, gpu_margin_gib=2.0, pack=0.92, stack_heavy=True, stack_probe_s=600.0, tier_over=3.0),
    'greedy': dict(share_util_pct=75.0, gpu_margin_gib=1.0, pack=0.96, stack_heavy=True, stack_probe_s=180.0, tier_over=1.0),
}
_MODE_ALIASES = {
    'gentle': 'gentle', 'conservative': 'gentle', '\u6536\u655b': 'gentle',
    'balanced': 'balanced', 'normal': 'balanced', '\u6b63\u5e38': 'balanced',
    'greedy': 'greedy', 'aggressive': 'greedy', '\u6fc0\u8fdb': 'greedy',
}
GPU_STATES = {'use': 'use', 'on': 'use', 'lent': 'lent', 'lend': 'lent', 'off': 'off'}


def gpu_state(setting):
    """`use`, `lent` or `off`, for a GPU with this setting in policy.json. A word that x-sched does not know keeps jobs off the GPU."""
    return GPU_STATES.get(str((setting or {}).get('state') or 'use').strip().lower(), 'off')


def gpus_all_off(policy: dict, name: str, gpus=()) -> bool:
    """Whether the user has switched off or lent all GPUs of a machine. It may have more `gpus` than the policy names."""
    cards = (policy.get("gpu_access") or {}).get(name) or {}
    return bool(cards) and all(gpu_state(cards.get(i)) != "use" for i in {*cards, *map(str, gpus)})


def access_text(slot):
    """Say that a GPU is lent or switched off, from what the Hub publishes about it. '' if it is in use."""
    said = {'lent': 'lent to others', 'off': 'switched off'}.get((slot or {}).get('access'), '')
    return said + (f" ({slot['note']})" if said and slot.get('note') else '')


def gpu_access_changes(wanted, aliases, gpus):
    """Check {node: {GPU: setting}} from a user, and return it as policy.json has it. `gpus` has the GPUs of each node, or None if it has not reported yet."""
    out = {}
    for host, cards in wanted.items():
        pk = aliases.get(host, host)
        if gpus and pk not in gpus:
            raise ValueError(f"no node named {host}; nodes: {', '.join(sorted(gpus))}")
        for idx, setting in cards.items():
            if str(setting.get('state')).strip().lower() not in GPU_STATES:
                raise ValueError(f"a GPU can be use (or on), lent or off, not {setting.get('state')}")
            if (has := gpus.get(pk)) is not None and str(idx) not in has:
                raise ValueError(f"{host} has no GPU {idx}; it has {', '.join(sorted(has)) or 'none'}")
            out.setdefault(pk, {})[str(idx)] = dict(setting, state=gpu_state(setting))
    return out


def normalize_mode(raw):
    if raw is None:
        return None
    s = str(raw).strip()
    return _MODE_ALIASES.get(s) or _MODE_ALIASES.get(s.lower())


def lookup_mode_map(mapping, mode):
    if not isinstance(mapping, dict):
        return {}
    if mode in mapping and isinstance(mapping[mode], dict):
        return mapping[mode]
    for k, v in mapping.items():
        if normalize_mode(k) == mode and isinstance(v, dict):
            return v
    return {}


def mode_settings(policy, host, mode, alias=None):
    """Resolve one profile. A host-wide ceiling always bounds per-mode settings."""
    key = alias or host
    machines = policy.get('machines') or {}
    params = policy.get('mode_parameters') or {}
    limits = policy.get('machine_limits') or {}
    row = machines.get(key) or machines.get(host) or {}
    mp = lookup_mode_map(params.get(key) or params.get(host), mode)
    tune = lookup_mode_map(row.get('tune'), mode)
    preset = MODE_TABLE[mode]
    out = dict(mode=mode, share_util_pct=float(mp.get('share_util_pct', preset['share_util_pct'])),
               gpu_margin_gib=float(tune.get('gpu_margin_gib', mp.get('gpu_margin_gib', preset['gpu_margin_gib']))))
    caps = [tune.get('gpu_cap_gib', mp.get('gpu_cap_gib')),
            (limits.get(key) or {}).get('gpu_gib'), (limits.get(host) or {}).get('gpu_gib')]
    caps = [float(v) for v in caps if isinstance(v, (int, float))]
    if caps:
        out['gpu_cap_gib'] = min(caps)
    return out


def check_policy_revision(expected, current):
    if type(expected) is not int or expected != current:
        raise ValueError(f'Policy revision conflict (current {current}). Reload before applying changes.')


def _fields(obj, allowed, path):
    if not isinstance(obj, dict) or not obj or set(obj) - allowed:
        raise ValueError(f'Invalid or unknown fields in {path}: expected {sorted(allowed)}')


def _number(key, value, low, high):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f'{key} must be in [{low}, {high}]')
    return value


def _update(row, key, value):
    if value is None:
        row.pop(key, None)
    else:
        row[key] = value


def _tuning(row, values, allowed):
    _fields(values, allowed, 'GPU settings')
    for name, value in values.items():
        if value is not None:
            if name == 'share_util_pct':
                _number(name, value, 0, 100)
            elif name == 'gpu_margin_gib':
                _number(name, value, 0, 64)
            elif not _number(name, value, 0, 1024):
                raise ValueError(f'{name} must be positive')
        _update(row, name, value)


def _profiles(row, changes, allowed):
    if not isinstance(changes, dict) or not changes:
        raise ValueError('Expected per-mode settings')
    for name, values in changes.items():
        mode = normalize_mode(name)
        if not mode:
            raise ValueError(f'Invalid mode: {name}')
        # Preserve unrelated settings from legacy localized profiles.
        saved = dict(lookup_mode_map(row, mode))
        _tuning(saved, values, allowed)
        for old in list(row):
            if normalize_mode(old) == mode:
                del row[old]
        if saved:
            row[mode] = saved


def apply_policy_patch(policy, patch, *, aliases, counts, actor):
    """Validate and merge a sparse panel patch into a private candidate policy."""
    _fields(patch, {'cards', 'lines', 'machines', 'mode_parameters', 'machine_limits'}, 'policy patch')
    gpu_keys = {'gpu_cap_gib', 'gpu_margin_gib'}
    for section, changes in patch.items():
        if not isinstance(changes, dict) or not changes:
            raise ValueError(f'Expected changes in {section}')
        for name, values in changes.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f'Invalid key in {section}')
            if section == 'lines':
                _fields(values, {'weight'}, 'lines')
                policy.setdefault('line_weights', {})[name] = _number('weight', values['weight'], 0.1, 100)
                continue
            if section == 'cards':
                _fields(values, {'state', 'note', 'evict', 'confirmed'}, 'cards')
                host, _, idx = name.partition('/')
                state = values.get('state')
                if not host or not idx or state not in ('use', 'lend', 'lent', 'off'):
                    raise ValueError(f'Invalid card change: {name}')
                setting = dict(state='lent' if state == 'lend' else state, note=str(values.get('note') or '')[:200],
                               since=time.strftime('%Y-%m-%dT%H:%M:%S%z'), by=actor)
                if values.get('evict') == 'now' and values.get('confirmed') is True:
                    setting.update(evict='now', confirmed=True)
                policy.setdefault('gpu_access', {}).setdefault(aliases.get(host, host), {})[idx] = setting
                continue
            host = aliases.get(name, name)
            row = policy.setdefault(section, {}).setdefault(host, {})
            if section == 'machine_limits':
                _tuning(row, values, {'gpu_gib'})
            elif section == 'mode_parameters':
                _profiles(row, values, gpu_keys | {'share_util_pct'})
            else:
                _fields(values, {'mode', 'base_cards', 'yield_mem_frac', 'tune'}, 'machines')
                if 'mode' in values:
                    mode = normalize_mode(values['mode'])
                    if not mode:
                        raise ValueError('Invalid machine mode')
                    row['mode'] = mode
                if 'base_cards' in values:
                    base = values['base_cards']
                    if type(base) is not int or not 0 <= base <= counts.get(host, 1024):
                        raise ValueError('base_cards must be an integer within the host GPU count')
                    row['base_cards'] = base
                if 'yield_mem_frac' in values:
                    frac = values['yield_mem_frac']
                    _update(row, 'yield_mem_frac', None if frac is None else _number('yield_mem_frac', frac, 0, 1))
                if 'tune' in values:
                    _profiles(row.setdefault('tune', {}), values['tune'], gpu_keys)
                    if not row['tune']:
                        del row['tune']
            if not row:
                del policy[section][host]
