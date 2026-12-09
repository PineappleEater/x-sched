"""Lifecycle for temporary scheduler restrictions shared by writers and readers."""

import copy
import ipaddress
import datetime
import math
import time

MACHINE_LIMITS = ('max_cards',)
LINE_LIMITS = ('pin_hosts', 'exclude_hosts', 'freeze')
META_FIELDS = {'owner', 'reason', 'expires', 'since', 'drain'}


def timestamp(value):
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            try:
                value = datetime.datetime.fromisoformat(value).timestamp()
            except (ValueError, OSError, OverflowError):
                return None
    if type(value) in (int, float) and math.isfinite(value) and value > 0:
        return float(value)
    return None


def metadata(row, key):
    entries = row.get('limits_meta')
    meta = entries.get(key) if isinstance(entries, dict) else None
    if isinstance(meta, dict):
        return meta
    if key == 'max_cards':
        cap_meta = row.get('max_cards_meta')
        return cap_meta if isinstance(cap_meta, dict) else {}
    return {}


def validate_metadata(row, keys):
    entries = row.get('limits_meta', {})
    if not isinstance(entries, dict) or set(entries) - set(keys):
        raise ValueError('invalid limits_meta keys; allowed: ' + ', '.join(keys))
    for key, meta in entries.items():
        if not isinstance(meta, dict) or set(meta) - META_FIELDS:
            raise ValueError(f'invalid fields in limits_meta.{key}')
        if any(not isinstance(meta[name], str) or len(meta[name]) > 500
               for name in ('owner', 'reason') if name in meta):
            raise ValueError(f'limits_meta.{key} owner and reason must be strings (<= 500 chars)')
        for name in ('since', 'expires'):
            if name in meta and timestamp(meta[name]) is None:
                raise ValueError(f'limits_meta.{key}.{name} must be a Unix timestamp or ISO datetime')
        if 'drain' in meta and type(meta['drain']) is not bool:
            raise ValueError(f'limits_meta.{key}.drain must be a boolean')


def limit_value(row, key):
    if key == 'exclude_hosts':
        return sorted(set(row.get(key) or ()) - set(row.get('_auto_excluded') or ())) or None
    if key == 'max_cards':
        return row.get(key)
    return row.get(key) or None


def _complete(meta):
    return (all(isinstance(meta.get(name), str) and meta[name].strip()
                for name in ('owner', 'reason')) and timestamp(meta.get('expires')) is not None)


def is_user_panel_source(source):
    """Dashboard writes carry the client IP as source; CLI/agents use names such as 'local'."""
    try:
        ipaddress.ip_address(str(source or '').strip())
        return True
    except ValueError:
        return False


def prepare_limit_updates(before, after, now, source=None):
    """Stamp changed restrictions on the candidate. Preserve unrelated legacy rows.

    Limits the user sets on the dashboard are the user's own decision: owner/reason are filled in
    and no expiry is required (they stay until the user changes them). Other writers must give
    owner, reason and a future expiry.
    """
    user_set = is_user_panel_source(source)
    for section, keys in (('machines', MACHINE_LIMITS), ('line_gates', LINE_LIMITS)):
        for name, row in (after.get(section) or {}).items():
            old = (before.get(section) or {}).get(name, {})
            validate_metadata(row, keys)
            for key in keys:
                value = limit_value(row, key)
                if value is None:
                    if 'limits_meta' in row:
                        row['limits_meta'].pop(key, None)
                    if key == 'max_cards':
                        row.pop('max_cards_meta', None)
                        row.pop('max_cards_since', None)
                    continue
                meta = metadata(row, key)
                old_meta = metadata(old, key)
                if value == limit_value(old, key) and meta == old_meta:
                    if key == 'max_cards' and 'max_cards_since' in row:
                        row['max_cards_since'] = old.get('max_cards_since')
                    continue
                if user_set:
                    meta = dict(meta)
                    if not (isinstance(meta.get('owner'), str) and meta['owner'].strip()):
                        meta['owner'] = f'panel-user({source})'
                    if not (isinstance(meta.get('reason'), str) and meta['reason'].strip()):
                        meta['reason'] = 'set via dashboard'
                expires_ts = timestamp(meta.get('expires'))
                if user_set and 'expires' not in meta:
                    pass
                elif not _complete(meta) or expires_ts is None or expires_ts <= now:
                    raise ValueError(
                        f'{section}.{name}.{key}: limits_meta.{key} requires owner, '
                        'reason, and a future expires timestamp (e.g. 2026-01-15T12:00:00Z)')
                clean = dict(meta, since=now, drain=meta.get('drain', True))
                row.setdefault('limits_meta', {})[key] = clean
                if key == 'max_cards':  # Existing consumers read both fields.
                    row['max_cards_since'] = now
                    row['max_cards_meta'] = dict(clean, **({'expires': str(clean['expires'])} if 'expires' in clean else {}))
            if row.get('limits_meta') == {}:
                row.pop('limits_meta', None)


def effective_policy(policy, now=None, notice=None):
    """Keep raw policy editable. Apply expiry only to complete, attributable limits."""
    now = time.time() if now is None else now
    expired = []
    for section, keys in (('machines', MACHINE_LIMITS), ('line_gates', LINE_LIMITS)):
        for name, row in (policy.get(section) or {}).items():
            if not isinstance(row, dict):
                continue
            for key in keys:
                if limit_value(row, key) is None:
                    continue
                meta = metadata(row, key)
                if not _complete(meta):
                    if notice:
                        notice('limit_legacy', f'{section}.{name}.{key}', meta)
                elif timestamp(meta['expires']) <= now:
                    if notice:
                        notice('limit_expired', f'{section}.{name}.{key}', meta)
                    expired.append((section, name, key))
    if not expired:
        return policy
    active = copy.deepcopy(policy)
    for section, name, key in expired:
        row = active[section][name]
        if key == 'exclude_hosts':
            row[key] = sorted(set(row[key]) & set(row.get('_auto_excluded') or ()))
        else:
            row.pop(key, None)
        if key == 'max_cards':
            row.pop('max_cards_meta', None)
            row.pop('max_cards_since', None)
    return active


def line_blocks(row, host, aliases=None):
    """Yield placement limits that would exclude this host for a new attempt."""
    aliases = aliases or {}
    host = aliases.get(host, host)
    pins = {aliases.get(h, h) for h in (row.get('pin_hosts') or ())}
    if pins and host not in pins:
        yield 'pin_hosts'
    if host in {aliases.get(h, h) for h in (row.get('exclude_hosts') or ())}:
        yield 'exclude_hosts'
    if row.get('freeze'):
        yield 'freeze'


def allows_drain(meta, started, *, fallback=None, grace=0):
    since = timestamp(meta.get('since')) or timestamp(fallback)
    started = timestamp(started)
    return bool(meta.get('drain', True) and since is not None and
                started is not None and started <= since + grace)
