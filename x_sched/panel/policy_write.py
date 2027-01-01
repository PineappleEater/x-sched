"""Check the edits from the Rules page and send them to the Hub as changes of the policy."""
import hmac
import json
import secrets
import time

from ..kernel import machine_policy


def _profiles(mapping):
    """Normalize UI labels and stored aliases to stable profile keys."""
    if not isinstance(mapping, dict):
        raise ValueError('Expected a profile map')
    result = {}
    for key, row in mapping.items():
        mode = machine_policy.normalize_mode(key)
        if not mode or mode in result or not isinstance(row, dict):
            raise ValueError(f'Invalid or duplicate profile: {key}')
        result[mode] = row
    return result


class Writes:
    def __init__(self, st):
        self.st, self.tokens, self.tasks = st, {}, {}
        self.preview_key = secrets.token_bytes(32)

    def mint(self):                                   # Single-use write token (valid 30m, rotated on every write)
        now, tok = time.time(), secrets.token_urlsafe(24)
        self.tokens = dict({k: v for k, v in self.tokens.items() if now - v < 1800}, **{tok: now})
        return tok

    def check(self, tok):
        if self.tokens.pop(tok, None) is None:
            raise PermissionError('Write token expired; reload and retry')

    def cards_patch(self, req):
        if not isinstance(req, dict) or set(req) - {'changes', 'max_cards'}:
            raise ValueError('Unknown patch fields')
        if req.get('max_cards'):
            raise ValueError('x-sched policy does not support max_cards; use line weights or mark GPUs as lend/off')
        patch = {}
        if not isinstance(req.get('changes', []), list) or not isinstance(req.get('max_cards', []), list):
            raise ValueError('Invalid card request')
        for r in req.get('changes', []):
            if not isinstance(r, dict) or set(r) - {'machine', 'gpu', 'state', 'note', 'evict'}:
                raise ValueError('Unknown card fields')
            if str(r.get('gpu')) not in self.st.gpu_access().get(r.get('machine'), {}):
                raise ValueError('Unknown GPU')
            st = {'lent': 'lend'}.get(r.get('state'), r.get('state'))
            if st not in ('use', 'lend', 'off'):
                raise ValueError('Invalid GPU state: ' + str(r.get('state')))
            c = {'state': st, 'note': str(r.get('note') or '')[:200], 'evict': None, 'confirmed': None}
            if r.get('evict') == 'now':
                c.update(evict='now', confirmed=True)
            patch[f"{self.st.ad.back.get(r.get('machine'), r.get('machine'))}/{r.get('gpu')}"] = c
        return patch

    @staticmethod
    def _changes(before, after, allowed):
        if not isinstance(after, dict) or set(after) - allowed:
            raise ValueError(f'Unknown settings. Expected {sorted(allowed)}')
        # Clearing an input deletes its key from the browser draft.
        return {k: after.get(k) for k in before.keys() | after.keys()
                if before.get(k) != after.get(k) or type(after.get(k)) is bool}

    @classmethod
    def _profile_changes(cls, before, after, fields):
        after = _profiles(after)
        changes = {}
        for mode in before.keys() | after.keys():
            delta = cls._changes(before.get(mode, {}), after.get(mode, {}), fields)
            if delta:
                changes[mode] = delta
        return changes

    def _plan(self, body):
        allowed = {'revision', 'combined', 'rollback', 'dry_run', 'preview_id', 'policy', 'gpu_access_request', 'async', 'force'}
        if set(body) - allowed or body.get('rollback') or type(body.get('dry_run', False)) is not bool or type(body.get('force', False)) is not bool:
            raise ValueError('Invalid policy request or unsupported rollback')
        force = bool(body.get('force'))
        cur = self.st.policy_payload()['policy']
        rev, draft = cur['revision'], body.get('policy', {})
        if not isinstance(draft, dict) or set(draft) - set(cur):
            raise ValueError('Unknown policy fields')
        if not force:
            if 'policy' in body and 'revision' not in body and 'revision' not in draft:
                raise ValueError('Missing policy revision')
            for obj in (body, draft):
                if 'revision' in obj:
                    machine_policy.check_policy_revision(obj['revision'], rev)
        cards = self.cards_patch(body.get('gpu_access_request', {}))
        patch = {'cards': cards} if cards else {}
        editable = {'machines', 'mode_parameters', 'machine_limits', 'line_weights'}
        for key, rows in draft.items():
            if key == 'gpu_access':
                # The UI mirrors pending card edits here. Only the explicit request writes cards.
                if not isinstance(rows, dict):
                    raise ValueError('Invalid GPU access draft')
                for m, entries in rows.items():
                    if m not in cur[key] or not isinstance(entries, dict):
                        raise ValueError('Invalid GPU access machine')
                    for idx, value in entries.items():
                        old = cur[key][m].get(idx)
                        if not old or not isinstance(value, dict) or set(value) - set(old) - {'evict'}:
                            raise ValueError('Invalid GPU access draft')
                        if value != old and f"{self.st.ad.back.get(m, m)}/{idx}" not in cards:
                            raise ValueError('Missing card change')
                continue
            if key not in editable:
                if force and key in ('revision', 'updated'):
                    continue
                if rows != cur[key]:
                    raise ValueError(f'Read-only policy field: {key}')
                continue
            if not isinstance(rows, dict):
                raise ValueError(f'Invalid {key}')
            if key == 'line_weights':
                weights = {l: {'weight': w} for l, w in rows.items() if type(w) is bool or w != cur[key].get(l)}
                if weights:
                    patch['lines'] = weights
                continue
            # Clearing a host-wide limit removes the host from machine_limits.
            hosts = rows.keys() | cur[key].keys() if key == 'machine_limits' else rows.keys()
            for m in hosts:
                if m not in cur['machines'] or not isinstance(rows.get(m, {}), dict):
                    raise ValueError(f'Unknown or invalid machine: {m}')
                old, new = cur[key].get(m, {}), rows.get(m, {})
                if key == 'machines':
                    fields = {'mode', 'base_cards', 'yield_mem_frac', 'tune'}
                    for k in new.keys() - fields:
                        if k not in old or new[k] != old[k]:
                            raise ValueError(f'Unsupported machine setting: {k}')
                    delta = {}
                    for k in new.keys() & (fields - {'tune'}):
                        val = machine_policy.normalize_mode(new[k]) if k == 'mode' else new[k]
                        if val != old.get(k) or type(val) is bool or (k == 'base_cards' and type(val) is not int):
                            delta[k] = val
                    tune = self._profile_changes(old.get('tune', {}), new.get('tune', {}), {'gpu_cap_gib', 'gpu_margin_gib'})
                    if tune:
                        delta['tune'] = tune
                elif key == 'mode_parameters':
                    delta = self._profile_changes(old, new, {'share_util_pct'})
                else:
                    delta = self._changes(old, new, {'gpu_gib'})
                if delta:
                    patch.setdefault(key, {})[self.st.ad.back.get(m, m)] = delta
        if patch:
            counts = {self.st.ad.back.get(m, m): len(row['gpu_priority']) for m, row in cur['machines'].items()}
            machine_policy.apply_policy_patch({}, patch, aliases={}, counts=counts, actor='panel:user')
        return rev, patch

    def plan(self, body):
        """Keep the legacy cards, lines and additional section names interface."""
        _, patch = self._plan(body)
        return patch.pop('cards', {}), patch.pop('lines', {}), sorted(patch)

    def apply(self, path, body):
        if path == '/api/policy/rollback':
            raise ValueError('Full policy rollback is unavailable')
        force = bool(body.get('force'))
        with self.st.cv:
            rev, patch = self._plan(body)
        if not patch:
            raise ValueError('No applicable changes')
        diff = [f'{section}.{name} → {json.dumps(change, sort_keys=True)}'
                for section, rows in patch.items() for name, change in rows.items()]
        message = json.dumps(['force' if force else rev, patch], sort_keys=True).encode()
        preview = hmac.new(self.preview_key, message, 'sha256').hexdigest()
        if body.get('dry_run'):
            return {'dry_run': True, 'preview_id': preview, 'revision': rev,
                    'changes': body.get('gpu_access_request') or {'changes': [], 'max_cards': []},
                    'impacts': [], 'policy_diff': diff, 'affected_jobs': [], 'rollback': False,
                    'whatif': {'available': False, 'reason': 'Waiting for scheduler fields'}}
        if not force and 'preview_id' in body and body['preview_id'] != preview:
            raise ValueError('Preview expired or changed. Reload and preview again.')
        hub_body = {'patch': patch, 'actor': 'panel:user',
                    'note': 'panel: ' + '; '.join(diff)[:300]}
        if not force:
            hub_body['expect_revision'] = rev
        code, out = self.st.hub.post('/v1/policy', hub_body)
        if code != 200:
            self.st.refresh_policy()
            raise ValueError(f"Hub rejected ({code}): {out.get('error', '')}"[:500])
        if not self.st.refresh_policy() or self.st.policy.get('revision', 0) < out['revision']:
            raise ValueError('Hub accepted the policy but refresh failed. Reload before editing.')
        policy = self.st.policy_payload()['policy']
        return {'dry_run': False, 'revision': out['revision'], 'updated': policy['updated'], 'rollback': False,
                'results': [{'change': d, 'result': 'ok'} for d in diff], 'policy': policy, 'sync': 'Written to x-sched hub'}

    def handle(self, path, body):
        if path in ('/api/policy/apply', '/api/policy/rollback') and body.get('async') is True:
            tid = secrets.token_urlsafe(16)
            b = {k: v for k, v in body.items() if k != 'async'}
            try:
                self.tasks[tid] = {'status': 'done', 'result': self.apply(path, b)}
            except (ValueError, KeyError, TypeError, OSError) as e:
                self.tasks[tid] = {'status': 'failed', 'error': str(e)}
            return {'queued': True, 'task_id': tid}
        if path in ('/api/policy/apply', '/api/policy/rollback'):
            return self.apply(path, body)
        if path == '/api/core/mute':                  # Local panel alert mute only (does not alter hub state)
            m, now = int(body.get('minutes') or 0), time.time()
            self.st.mute = {'muted': m > 0, 'until': now + 60 * m if m > 0 else 0.0, 'remaining_s': 60.0 * m, 'minutes': m,
                            'reason': str(body.get('reason') or ''), 'by': 'panel:user', 'ts': now}
            return {'mute': self.st.mute}
        raise ValueError('Unsupported write endpoint: ' + path)
