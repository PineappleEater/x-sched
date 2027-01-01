"""The policy as the Rules page shows it, and the edits that the page sends back."""
import contextlib
import secrets
import threading
import time

from ..kernel import machine_policy

SETTINGS = ('gpu_cap_gib', 'gpu_margin_gib', 'share_util_pct')
TOKEN_AGE_S = 1800


def by_mode(settings):
    """The settings of each mode. Older policy files name the modes differently."""
    return {mode: dict(row) for mode in machine_policy.MODE_TABLE if (row := machine_policy.lookup_mode_map(settings, mode))}


def rules(st):
    """The parts of the policy that the page can edit, as in a patch for the Hub, with what follows from them for each machine and mode."""
    policy = st.policy
    settings = {section: policy.get(section) or {} for section in ('machines', 'mode_parameters', 'machine_limits')}
    out = {'revision': policy.get('revision', 0), 'updated': policy.get('updated', ''), 'machines': {}, 'mode_parameters': {}, 'machine_limits': {},
           'lines': {line: {'weight': weight} for line, weight in (policy.get('line_weights') or {}).items()}, 'defaults': {}, 'effective': {}}
    vram = {}
    for slot in (st.snap.get('slots') or {}).values():
        if slot.get('index') is not None:
            vram[slot['host']] = max(vram.get(slot['host'], 0), slot.get('vram') or 0)
    for name in {**dict.fromkeys(st.ad.cfg.get('order') or []), **dict.fromkeys(st.view()['machines'])}:
        host, known = st.ad.back.get(name, name), st.ad.cfg.get('machines', {}).get(name) or {}
        saved = {section: rows.get(host) or rows.get(name) or {} for section, rows in settings.items()}
        row = saved['machines']
        out['machines'][name] = {'mode': machine_policy.normalize_mode(row.get('mode')) or 'balanced', 'base_cards': row.get('base_cards'),
                                 'yield_mem_frac': row.get('yield_mem_frac'), 'tune': by_mode(row.get('tune')), 'note': row.get('note', known.get('subtitle') or '')}
        out['mode_parameters'][name] = by_mode(saved['mode_parameters'])
        out['machine_limits'][name] = saved['machine_limits']
        out['defaults'][name] = {mode: dict({k: preset.get(k) for k in SETTINGS}, gpu_cap_gib=round(vram.get(host, 0), 2) or None)
                                 for mode, preset in machine_policy.MODE_TABLE.items()}
        out['effective'][name] = {mode: {**out['defaults'][name][mode], **{k: v for k, v in machine_policy.mode_settings(policy, host, mode, name).items() if k in SETTINGS}}
                                  for mode in machine_policy.MODE_TABLE}
    return out


class Writes:
    """Takes changes from the page. Each needs a token that works once."""

    def __init__(self, st):
        self.st, self.tokens, self.lock = st, {}, threading.Lock()

    def mint(self):
        now, token = time.time(), secrets.token_urlsafe(24)
        with self.lock:
            self.tokens = {**{t: made for t, made in self.tokens.items() if now - made < TOKEN_AGE_S}, token: now}
        return token

    def check(self, token):
        with self.lock:
            known = self.tokens.pop(token, None)
        if known is None:
            raise PermissionError('Write token expired; reload and retry')

    def patch(self, changes):
        """The patch for the Hub, which checks the values. The dashboard has names of its own for the machines."""
        known, out = self.st.gpus(), {}
        for section, rows in changes.items():
            out[section] = {}
            for name, values in rows.items():
                machine, slash, gpu = name.partition('/')
                if section != 'lines' and (machine not in known or slash and gpu not in known[machine]):
                    raise ValueError(f'Unknown machine or GPU: {name}')
                if section == 'cards' and values.get('evict') == 'now':
                    values = {**values, 'confirmed': True}
                out[section][name if section == 'lines' else self.st.ad.back.get(machine, machine) + slash + gpu] = values
        return out

    def apply(self, changes):
        patch = self.patch(changes)
        code, answer = self.st.hub.post('/v1/policy', {'patch': patch, 'actor': 'panel:user', 'note': f'panel: {patch}'[:300]})
        if code != 200:
            raise ValueError(f"The Hub refused this: {answer.get('error') or code}"[:500])
        with contextlib.suppress(OSError):                # it is in force, and the next round will read it
            self.st.refresh_policy()
        return {'revision': answer['revision']}

