"""Resolve the lock-file hash that identifies an environment on a given host (file lookups only, no Hub state)."""
from __future__ import annotations

import hashlib
import json
import os
import re

_TAG_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')
_SHA256_RE = re.compile(r'[0-9a-f]{64}')


def envs_root(cfg: dict) -> str:
    """Directory holding envs/<tag>/{lock.txt,hosts.json}."""
    return cfg.get('envs_dir') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'envs')


def _sha(row: dict) -> str:
    sha = str(row.get('lock_sha256') or '').strip().lower()
    return sha if _SHA256_RE.fullmatch(sha) else ''


def _load(path: str) -> dict:
    try:
        with open(path, encoding='utf-8') as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def per_host_lock_sha(cfg: dict, tag: str, host: str = '', expected_path: str = '') -> str:
    """Verified lock_sha256 of one host from envs/<tag>/hosts.json, then import_machines per_host, or ''."""
    if not host or not tag or not _TAG_RE.fullmatch(str(tag)):
        return ''
    row = _load(os.path.join(envs_root(cfg), tag, 'hosts.json')).get(host)
    if isinstance(row, dict) and row.get('status') == 'ok' and _sha(row):
        return _sha(row)
    imp = cfg.get('import_machines')
    doc = _load(imp) if imp else {}
    for section in ('_label_paths', 'envs', 'data_tags'):
        tags = doc.get(section)
        entry = tags.get(tag) if isinstance(tags, dict) else None
        hosts = entry.get('per_host') if isinstance(entry, dict) else None
        row = hosts.get(host) if isinstance(hosts, dict) else None
        if not isinstance(row, dict):
            continue
        path = str(row.get('path') or '').strip()
        if expected_path and path and os.path.normpath(path) != os.path.normpath(str(expected_path)):
            continue    # registered for a different copy of the environment: do not trust it
        if _sha(row):
            return _sha(row)
    return ''


def lock_sha(cfg: dict, tag: str, *, host: str = '', expected_path: str = '', cache: dict | None = None) -> str:
    """Per-host verified lock hash when registered, else sha256 of envs/<tag>/lock.txt, or ''."""
    if not tag:
        return ''
    sha = per_host_lock_sha(cfg, tag, host=host, expected_path=expected_path)
    if sha:
        return sha
    path = os.path.join(envs_root(cfg), tag, 'lock.txt')
    cache = {} if cache is None else cache
    try:
        st = os.stat(path)
        stamp = (st.st_mtime, st.st_size)
        if (cache.get(tag) or (None,))[0] != stamp:
            with open(path, 'rb') as f:
                cache[tag] = (stamp, hashlib.sha256(f.read()).hexdigest())
    except OSError:
        return ''
    return cache[tag][1]
