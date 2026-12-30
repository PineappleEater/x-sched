"""Opt-in Personal Panel extension for x-sched Web Panel with strict data isolation.

Open-source default: DISABLED (`enabled=False`).
Hiding UI is NOT data protection:
- When `enabled=False`, backend routes return 404 and zero personal files are read.
- Public `static/` never serves personal runtime snapshots (`BLOCKED_PUBLIC_STATIC_NAMES`).
- When explicitly opted in, personal snapshots must reside outside the public repo,
  pass a fail-closed PII/credential/path rejection gate, and are served read-only
  over loopback by default with `Cache-Control: no-store, private`.
- Never stores, reads, or creates cloud credentials, IAM/OAuth configs, or billable resources.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import Any


VERSION = 1
DEFAULT_MAX_BYTES = 120_000
DEFAULT_STALE_AFTER_S = 900.0

# Runtime files that must NEVER be served from public static/ even if accidentally placed there.
BLOCKED_PUBLIC_STATIC_NAMES = frozenset({
    'core-quota-stats.js',
    'personal-quota.json',
    'gcp-accounts.json',
    'gcp-ledger.json',
    'budgets.json',
})

# Fail-closed anti-leak pattern matching emails, URLs, home paths, billing IDs, secrets, and raw tokens.
_FORBIDDEN_CONTENT_RE = re.compile(
    r'@|https?://|/Users/|/home/|[<>]'
    r'|\b[0-9a-f]{6}-[0-9a-f]{6}-[0-9a-f]{6}\b'
    r'|[a-f0-9]{32,}'
    r'|token[_ -]?(?:tail|key)|oauth_token|client_secret|private_key|BEGIN [A-Z ]*PRIVATE KEY'
    r'|Bearer\s+[A-Za-z0-9._~+/=-]+|sk-[a-z0-9_-]{12,}',
    re.I,
)

# Optional anti-XSSI prefix used by legacy text-decoded snapshot files.
_XSSI_PREFIX = ")]}',\n"

_ALLOWED_TOP_KEYS = frozenset({
    'version', 'ts', 'agents', 'traffic', 'relay', 'google',
    'wallet', 'deepseek', 'api', 'queue', 'backup', 'history', 'tokens',
})


class PersonalPrivacyError(ValueError):
    """Raised when a personal snapshot fails the fail-closed privacy/secret gate."""


@dataclass(frozen=True)
class PersonalPanelConfig:
    enabled: bool = False
    snapshot_file: str = ''
    gcp_config_file: str = ''
    allow_remote: bool = False
    max_bytes: int = DEFAULT_MAX_BYTES
    stale_after_s: float = DEFAULT_STALE_AFTER_S

    @classmethod
    def from_sources(
        cls,
        dash_cfg: dict[str, Any] | None = None,
        *,
        cli_enabled: bool = False,
        cli_snapshot: str = '',
        cli_gcp_config: str = '',
        cli_allow_remote: bool = False,
        demo: bool = False,
    ) -> 'PersonalPanelConfig':
        """Resolve config with open-source default OFF. Demo mode ALWAYS forces OFF."""
        if demo:
            return cls(enabled=False)
        sec = (dash_cfg or {}).get('personal_panel')
        sec = sec if isinstance(sec, dict) else {}
        enabled = bool(cli_enabled or sec.get('enabled') is True)
        if not enabled:
            return cls(enabled=False)
        snap = str(cli_snapshot or sec.get('snapshot_file') or '~/.xkernel/ultra-panel/personal-quota.json')
        gcp_cfg = str(cli_gcp_config or sec.get('gcp_config_file') or '')
        allow_remote = bool(cli_allow_remote or sec.get('allow_remote') is True)
        max_bytes = max(4096, min(512_000, int(sec.get('max_bytes', DEFAULT_MAX_BYTES))))
        stale_s = max(60.0, float(sec.get('stale_after_s', DEFAULT_STALE_AFTER_S)))
        return cls(
            enabled=True,
            snapshot_file=os.path.expanduser(snap),
            gcp_config_file=os.path.expanduser(gcp_cfg) if gcp_cfg else '',
            allow_remote=allow_remote,
            max_bytes=max_bytes,
            stale_after_s=stale_s,
        )

    def public_client_flags(self) -> dict[str, Any]:
        """Safe subset injected into window.__DASH_CONFIG (never exposes local file paths)."""
        if not self.enabled:
            return {'enabled': False}
        return {'enabled': True, 'endpoint': '/api/personal', 'read_only': True}


def validate_no_secrets(doc: dict[str, Any], *, max_bytes: int = DEFAULT_MAX_BYTES) -> str:
    """Serialize and validate `doc` against the fail-closed privacy gate; raises PersonalPrivacyError on violation."""
    raw = json.dumps(doc, allow_nan=False, ensure_ascii=False, separators=(',', ':'))
    if len(raw.encode('utf-8')) > max_bytes:
        raise PersonalPrivacyError('personal payload exceeds max_bytes limit')
    if _FORBIDDEN_CONTENT_RE.search(raw):
        raise PersonalPrivacyError('personal payload rejected by fail-closed privacy gate (forbidden identifier/secret)')
    return raw


def _read_private_json(path_str: str, *, forbidden_roots: tuple[str, ...] = ()) -> dict[str, Any] | None:
    """Read a JSON file from private local storage, rejecting paths inside public repo/static roots."""
    if not path_str:
        return None
    rp = os.path.realpath(path_str)
    for root in forbidden_roots:
        if root:
            rr = os.path.realpath(root)
            if rp == rr or rp.startswith(rr + os.sep):
                raise PersonalPrivacyError('personal data path must stay outside public repo/static directory')
    if not os.path.isfile(rp):
        return None
    text = Path(rp).read_text(encoding='utf-8')
    if text.startswith(_XSSI_PREFIX):
        text = text[len(_XSSI_PREFIX):]
    data = json.loads(text)
    if not isinstance(data, dict):
        raise PersonalPrivacyError('personal snapshot must be a JSON object')
    return data


def _summarize_gcp_readonly(gcp_config_file: str, now: float, *, forbidden_roots: tuple[str, ...] = ()) -> dict[str, Any] | None:
    """Build a strictly redacted read-only GCP budget/quota summary (zero project IDs, emails, or key paths)."""
    if not gcp_config_file:
        return None
    rp = os.path.realpath(gcp_config_file)
    for root in forbidden_roots:
        if root:
            rr = os.path.realpath(root)
            if rp == rr or rp.startswith(rr + os.sep):
                raise PersonalPrivacyError('gcp config path must stay outside public repo/static directory')
    if not os.path.isfile(rp):
        return None
    from ..providers import gcp as _gcp
    pol, _, accounts, quotas, _ = _gcp.load_gcp_config(rp)
    ledger = _gcp.GcpBudgetLedger(pol)
    today = _gcp._today_pt(now)
    rows = []
    for acc in accounts:
        rows.append({
            'account_id': acc.account_id,
            'enabled': bool(acc.enabled),
            'dry_run': bool(acc.dry_run),
            'auth_ready': bool(acc.auth_ready),
            'auth_block_reason': acc.auth_block_reason or '',
            'compute_api_enabled': bool(acc.compute_api_enabled),
            'billing_linked': bool(acc.billing_linked),
            'budget_alert_configured': bool(acc.budget_alert_configured),
            'global_gpu_quota_free': acc.free_global_gpus(),
            'global_gpu_quota_limit': int(acc.global_gpu_quota_limit),
            'verified_credit_usd': acc.verified_credit_total_usd(today),
            'effective_monthly_cap_usd': acc.effective_monthly_cap_usd(
                today, assume_credit_refresh=bool(pol.get('assume_credit_refresh', False)),
            ),
            'remaining_monthly_usd': ledger.remaining_monthly_usd(acc, now),
            'prefer_large_vram': bool(acc.prefer_large_vram),
            'preferred_gpu_models': list(acc.preferred_gpu_models),
            'configured_regions': sorted((quotas.get(acc.account_id) or {}).keys()),
        })
    return {
        'mode': 'default_disabled_dry_run' if all((not a.enabled or a.dry_run) for a in accounts) else 'active',
        'assume_credit_refresh': bool(pol.get('assume_credit_refresh', False)),
        'allow_spot': bool(pol.get('allow_spot', False)),
        'accounts': rows,
    }


def load_personal_payload(
    cfg: PersonalPanelConfig,
    *,
    now: float | None = None,
    forbidden_roots: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Load, merge, and privacy-validate the unified read-only personal panel snapshot.

    Raises PersonalPrivacyError (fail-closed) if any forbidden PII/secret/path appears.
    """
    if not cfg.enabled:
        raise PermissionError('personal panel is disabled')
    tnow = time.time() if now is None else float(now)
    raw_snap = _read_private_json(cfg.snapshot_file, forbidden_roots=forbidden_roots) if cfg.snapshot_file else None

    doc: dict[str, Any] = {'version': VERSION, 'sampled_at': None, 'stale': True, 'read_only': True}
    if raw_snap is not None:
        for k in _ALLOWED_TOP_KEYS:
            if k in raw_snap:
                doc[k] = raw_snap[k]
        ts = raw_snap.get('ts')
        if isinstance(ts, (int, float)):
            doc['sampled_at'] = float(ts)
            doc['stale'] = (tnow - float(ts)) > cfg.stale_after_s

    gcp_summary = _summarize_gcp_readonly(cfg.gcp_config_file, tnow, forbidden_roots=forbidden_roots)
    if gcp_summary is not None:
        doc['gcp_gpu'] = gcp_summary

    validate_no_secrets(doc, max_bytes=cfg.max_bytes)
    return doc
