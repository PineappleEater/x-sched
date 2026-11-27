#!/usr/bin/env python3
"""Unified task & card provenance helper (immutable audit metadata, decoupled from line routing).

Fields attached to every submitted task header:
  issuer_session: immutable issuing session key (e.g. claude:<uuid>, agent:<uuid>; empty for manual)
  issuer_label:   human-readable issuer name/role (e.g. alpha·exec-Claude, user@host)
  submitted_via:  submission channel (direct / card:<name>(<executor>) / manual / import-v3)
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import socket

SESSION_KEY_RE = re.compile(r'\b((?:claude|antigravity|codex|kimi|agent):[0-9a-fA-F]{8}(?:-[0-9a-fA-F-]{4,})?)\b')
CARD_ISSUER_LINE_RE = re.compile(r'^-\s*(?:派卡|issuer)\s*[:：]\s*(.+)$', re.I)
PLACEHOLDER_RE = re.compile(r'<[^>]*会话[^>]*>|<session[^>]*>', re.I)
MANUAL_MARKER_RE = re.compile(r'\b(?:manual|user@[\w.-]+)\b', re.I)
AGENT_NAMES = {
    'claude': 'Claude',
    'antigravity': 'AGY',
    'codex': 'Codex',
    'kimi': 'Kimi',
    'agent': 'Agent',
}


def short_session(session_key: str) -> str:
    s = str(session_key or '').strip()
    if ':' in s:
        agent, sid = s.split(':', 1)
        return f'{agent}:{sid[:8]}'
    return s[:12]


def agent_display(session_key: str) -> str:
    s = str(session_key or '').strip().lower()
    prefix = s.split(':', 1)[0] if ':' in s else ''
    return AGENT_NAMES.get(prefix, prefix or 'Agent')


def _read_roster(path: str) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    if not path or not os.path.isfile(path):
        return out
    try:
        with open(path, encoding='utf-8', errors='replace') as fh:
            for raw in fh:
                ln = raw.strip()
                if not ln or ln.startswith('#'):
                    continue
                cols = ln.split('\t')
                if len(cols) >= 2 and ':' in cols[1]:
                    out[cols[1].strip()] = (cols[0].strip(), cols[2].strip() if len(cols) > 2 else '')
    except OSError:
        return out
    return out


def resolve_roster_label(session_key: str, ws: str | None = None, line_hint: str = '') -> str:
    sk = str(session_key or '').strip()
    if not sk:
        return ''
    ag = agent_display(sk)
    if ws:
        plans = os.path.join(ws, 'experiments', 'plans')
        exec_map = _read_roster(os.path.join(plans, 'commanders.tsv'))
        disc_map = _read_roster(os.path.join(plans, 'discussion_leads.tsv'))
        if sk in exec_map and sk in disc_map:
            return f'{exec_map[sk][0]}·lead-{ag}'
        if sk in exec_map:
            return f'{exec_map[sk][0]}·exec-{ag}'
        if sk in disc_map:
            return f'{disc_map[sk][0]}·discuss-{ag}'
    sid8 = sk.split(':', 1)[1][:8] if ':' in sk else sk[:8]
    return f'{line_hint}·{ag}({sid8})' if line_hint else f'{ag}({sid8})'


def parse_card_issuer(text_or_lines, ws: str | None = None) -> dict[str, str]:
    lines = text_or_lines.splitlines() if isinstance(text_or_lines, str) else list(text_or_lines)
    raw = ''
    for ln in lines[:35]:
        m = CARD_ISSUER_LINE_RE.match(ln.strip())
        if m:
            raw = m.group(1).strip()
            break
    if not raw:
        return dict(raw='', issuer_session='', issuer_label='')
    m_sk = SESSION_KEY_RE.search(raw)
    sk = m_sk.group(1) if m_sk else ''
    label = ''
    if sk:
        before = raw[: m_sk.start()].strip(' ()（）`[]，,;；')
        label = before if (before and not PLACEHOLDER_RE.search(before)) else resolve_roster_label(sk, ws=ws)
    elif MANUAL_MARKER_RE.search(raw):
        label = raw.split('，')[0].split(',')[0].strip(' `')[:40]
    return dict(raw=raw, issuer_session=sk, issuer_label=label)


def parse_card_issuer_file(card_path: str, ws: str | None = None) -> dict[str, str]:
    if not card_path or not os.path.isfile(card_path):
        return dict(raw='', issuer_session='', issuer_label='')
    try:
        with open(card_path, encoding='utf-8', errors='replace') as fh:
            head = [fh.readline() for _ in range(35)]
    except OSError:
        return dict(raw='', issuer_session='', issuer_label='')
    return parse_card_issuer(head, ws=ws)


def _manual_label(env=None) -> str:
    e = os.environ if env is None else env
    try:
        user = e.get('USER') or e.get('LOGNAME') or getpass.getuser()
    except Exception:
        user = 'user'
    try:
        host = socket.gethostname().split('.')[0]
    except Exception:
        host = 'local'
    return f'{user}@{host}'


def detect_provenance(
    *,
    env: dict[str, str] | None = None,
    ws: str | None = None,
    explicit_issuer: str | None = None,
    card: str | None = None,
    line: str | None = None,
) -> dict[str, str]:
    e = os.environ if env is None else env
    root = ws or e.get('XSCHED_WS') or ''
    card_name = str(card or e.get('XK_CARD') or e.get('XR_NAME') or '').strip()

    if explicit_issuer and str(explicit_issuer).strip():
        raw = str(explicit_issuer).strip()
        m_sk = SESSION_KEY_RE.search(raw)
        sk = m_sk.group(1) if m_sk else ''
        before = raw[: m_sk.start()].strip(' ()（）`[]') if m_sk else ''
        lbl = before or (resolve_roster_label(sk, ws=root, line_hint=line or '') if sk else raw[:60])
        via = f'card:{card_name}({e.get("XR_EXECUTOR") or "card"})' if (card_name and (e.get('XR_EXECUTOR') or e.get('XK_CARD'))) else 'direct'
        return dict(issuer_session=sk, issuer_label=lbl, submitted_via=via)

    if e.get('XK_CARD') or e.get('XR_NAME') or e.get('XR_EXECUTOR'):
        cname = card_name or str(e.get('XR_NAME') or e.get('XK_CARD') or '').strip()
        engine = str(e.get('XR_EXECUTOR') or 'card').strip()
        sk = str(e.get('XK_CARD_ISSUER') or '').strip()
        lbl = str(e.get('XK_CARD_ISSUER_LABEL') or '').strip()
        if not sk and e.get('XR_CARD') and os.path.isfile(e['XR_CARD']):
            ci = parse_card_issuer_file(e['XR_CARD'], ws=root)
            sk = ci['issuer_session']
            lbl = lbl or ci['issuer_label']
        if sk and not lbl:
            lbl = resolve_roster_label(sk, ws=root, line_hint=line or '')
        if not lbl:
            lbl = f'card:{cname}' if cname else engine
        via = f'card:{cname}({engine})' if cname else f'card({engine})'
        return dict(issuer_session=sk, issuer_label=lbl, submitted_via=via)

    sk = str(e.get('XSCHED_SESSION_KEY') or e.get('MIRASIM_SESSION_KEY') or '').strip()
    if sk:
        lbl = resolve_roster_label(sk, ws=root, line_hint=line or '')
        return dict(issuer_session=sk, issuer_label=lbl, submitted_via='direct')

    return dict(issuer_session='', issuer_label=_manual_label(e), submitted_via='manual')


def main(argv=None):
    ap = argparse.ArgumentParser(description='x-sched provenance helper')
    ap.add_argument('--issuer', default='')
    ap.add_argument('--card', default='')
    ap.add_argument('--line', default='')
    a = ap.parse_args(argv)
    print(json.dumps(detect_provenance(explicit_issuer=a.issuer or None, card=a.card or None, line=a.line or None), ensure_ascii=False))


if __name__ == '__main__':
    main()
