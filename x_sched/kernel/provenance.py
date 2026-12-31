#!/usr/bin/env python3
"""Unified provenance tracking for tasks and task cards.

Design invariants:
- Routing uses `line`; provenance uses `issuer_session`, kept separate so lead rotations require no migration.
- CLI, hub, panel, and card tools share this module as the single source of truth.
- Submission auto-captures provenance and never rejects; card linting validates issuer session keys.

Provenance fields:
  issuer_session: immutable initiating session key (e.g. claude:<uuid> / antigravity:<uuid>; empty for manual)
  issuer_label:   human-readable issuer label (e.g. line-a·exec-Claude / scheduler·discuss-AGY / user@host)
  submitted_via:  submission channel (direct / card:<card_name>(<executor>) / manual)
"""
from __future__ import annotations

import argparse
import datetime as dt
import getpass
import json
import os
import re
import socket
import sys

SESSION_KEY_RE = re.compile(
    r'\b((?:claude(?:-?code)?|antigravity|agy|codex|opencode|open-code|cursor|gemini(?:-?cli)?|windsurf|kimi|aider|cline|agent):[0-9a-zA-Z_][0-9a-zA-Z_.-]{5,})\b',
    re.I,
)
CARD_ISSUER_LINE_RE = re.compile(r'^-\s*issuer\s*:\s*(.+)$', re.I)
PLACEHOLDER_RE = re.compile(r'<session[^>]*>', re.I)
MANUAL_MARKER_RE = re.compile(r'\b(?:manual|user@[\w.-]+)\b', re.I)
AGENT_ALIASES = {
    'agy': 'antigravity',
    'antigravity': 'antigravity',
    'claude': 'claude',
    'claude-code': 'claude',
    'claudecode': 'claude',
    'codex': 'codex',
    'opencode': 'opencode',
    'open-code': 'opencode',
    'open_code': 'opencode',
    'cursor': 'cursor',
    'gemini': 'gemini',
    'gemini-cli': 'gemini',
    'windsurf': 'windsurf',
    'kimi': 'kimi',
    'aider': 'aider',
    'cline': 'cline',
    'agent': 'agent',
}
AGENT_NAMES = {
    'antigravity': 'Antigravity',
    'claude': 'Claude Code',
    'codex': 'Codex',
    'opencode': 'OpenCode',
    'cursor': 'Cursor',
    'gemini': 'Gemini CLI',
    'windsurf': 'Windsurf',
    'kimi': 'Kimi',
    'aider': 'Aider',
    'cline': 'Cline',
    'agent': 'Agent',
}


def normalize_agent_prefix(raw: str) -> str:
    """Normalize an agent name or prefix into a canonical lowercase key."""
    s = re.sub(r'[\s_]+', '-', str(raw or '').strip().lower()).strip('-')
    if not s:
        return ''
    return AGENT_ALIASES.get(s, re.sub(r'[^a-z0-9-]+', '', s))


def format_session_key(agent: str | None = None, session_id: str | None = None) -> str:
    """Compose a canonical `<agent>:<session_id>` session key from separate or combined inputs."""
    ag = normalize_agent_prefix(agent or '')
    sid = str(session_id or '').strip()
    if sid and ':' in sid:
        p, rest = sid.split(':', 1)
        np = normalize_agent_prefix(p)
        if np and rest.strip():
            return f'{np}:{rest.strip()}'
    if ag and sid:
        return f'{ag}:{sid}'
    if ag:
        return f'{ag}:active'
    return sid


def _detect_native_agent_env(env: dict[str, str]) -> str:
    """Auto-detect `<agent>:<session_id>` from native coding-agent environment variables."""
    # 1. Explicit portable x-sched env vars (including zero-root SSH-forwarded LC_XSCHED_SESSION)
    xsk = str(env.get('XSCHED_SESSION_KEY') or env.get('LC_XSCHED_SESSION') or '').strip()
    if xsk:
        return format_session_key(session_id=xsk)
    xag = str(env.get('XSCHED_AGENT') or '').strip()
    xsid = str(env.get('XSCHED_SESSION') or env.get('XSCHED_SESSION_ID') or '').strip()
    if xag or xsid:
        return format_session_key(xag or 'agent', xsid or 'active')

    # 2. Antigravity (prefer exact conversation ID; fall back to Mirasim record mapping if present)
    agy_cid = str(env.get('ANTIGRAVITY_CONVERSATION_ID') or '').strip()
    if agy_cid:
        mapped = _resolve_agy_conversation_id(agy_cid)
        return mapped or f'antigravity:{agy_cid}'

    # 3. Mirasim unified session key
    msk = str(env.get('MIRASIM_SESSION_KEY') or '').strip()
    if msk:
        return format_session_key(session_id=msk)

    # 4. Native coding-agent runtimes (Claude Code, Codex, OpenCode, Cursor, Gemini CLI, Windsurf, Kimi, Antigravity)
    native_probes = (
        ('claude', ('CLAUDE_CODE_SESSION_ID', 'CLAUDE_SESSION_ID'), ('CLAUDECODE', 'CLAUDE_CODE_ENTRYPOINT')),
        ('codex', ('CODEX_THREAD_ID', 'CODEX_SESSION_ID'), ('CODEX_CI', 'CODEX_HOME')),
        ('opencode', ('OPENCODE_SESSION_ID', 'OPENCODE_CONVERSATION_ID'), ('OPENCODE',)),
        ('cursor', ('CURSOR_SESSION_ID', 'CURSOR_TRACE_ID'), ('CURSOR_AGENT',)),
        ('gemini', ('GEMINI_SESSION_ID', 'GEMINI_CLI_SESSION_ID'), ('GEMINI_CLI',)),
        ('windsurf', ('WINDSURF_SESSION_ID',), ('WINDSURF_AGENT',)),
        ('kimi', ('KIMI_SESSION_ID',), ('KIMI_CODE',)),
        ('antigravity', (), ('ANTIGRAVITY_AGENT',)),
    )
    for prefix, id_keys, flag_keys in native_probes:
        for k in id_keys:
            val = str(env.get(k) or '').strip()
            if val:
                return format_session_key(prefix, val)
        for k in flag_keys:
            val = str(env.get(k) or '').strip()
            if val and val.lower() not in ('0', 'false', 'no'):
                return f'{prefix}:active'
    return ''


def find_workspace(start: str | None = None) -> str:
    """Locate the workspace root containing experiments/plans/."""
    if os.environ.get('PHD_WS') or os.environ.get('XSCHED_WS'):
        return os.environ.get('PHD_WS') or os.environ['XSCHED_WS']
    cur = os.path.abspath(start or os.path.dirname(os.path.abspath(__file__)))
    for _ in range(6):
        if os.path.isdir(os.path.join(cur, 'experiments', 'plans')):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def short_session(session_key: str) -> str:
    s = str(session_key or '').strip()
    if ':' in s:
        agent, sid = s.split(':', 1)
        return f'{agent}:{sid[:8]}'
    return s[:12]


def agent_display(session_key: str) -> str:
    s = str(session_key or '').strip()
    prefix = normalize_agent_prefix(s.split(':', 1)[0] if ':' in s else s)
    return AGENT_NAMES.get(prefix, prefix or 'Agent')


def _read_roster(path: str) -> dict[str, tuple[str, str]]:
    """Read commanders.tsv / discussion_leads.tsv -> {session_key: (line, note)}."""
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


def resolve_roster_label(session_key: str, ws: str | None = None, line_hint: str = '', style: str = 'en') -> str:
    """Resolve a session key to a human-readable label such as `line-a·exec-Claude`."""
    sk = str(session_key or '').strip()
    if not sk:
        return ''
    root = ws or find_workspace()
    plans = os.path.join(root, 'experiments', 'plans')
    exec_map = _read_roster(os.path.join(plans, 'commanders.tsv'))
    disc_map = _read_roster(os.path.join(plans, 'discussion_leads.tsv'))
    # Fall back to local state caches when workspace rosters are absent.
    if not exec_map:
        exec_map = _read_roster(os.path.expanduser('~/.local/state/alert-courier-commanders.tsv'))
    if not disc_map:
        disc_map = _read_roster(os.path.expanduser('~/.local/state/alert-courier-discussion-leads.tsv'))
    ag = agent_display(sk)
    r_both, r_exec, r_disc = 'lead-', 'exec-', 'discuss-'
    in_exec = sk in exec_map
    in_disc = sk in disc_map
    if in_exec and in_disc:
        ln = exec_map[sk][0]
        return f'{ln}·{r_both}{ag}'
    if in_exec:
        ln = exec_map[sk][0]
        return f'{ln}·{r_exec}{ag}'
    if in_disc:
        ln = disc_map[sk][0]
        return f'{ln}·{r_disc}{ag}'
    # Prefix match for abbreviated session keys (minimum 12 chars including prefix).
    for mp, role in ((exec_map, r_exec), (disc_map, r_disc)):
        for full_k, (ln, _) in mp.items():
            if full_k.startswith(sk) or sk.startswith(full_k[: len(sk)]):
                if len(sk) >= 12:
                    return f'{ln}·{role}{ag}'
    sid8 = sk.split(':', 1)[1][:8] if ':' in sk else sk[:8]
    if line_hint:
        return f'{line_hint}·{ag}({sid8})'
    return f'{ag}({sid8})'


def parse_card_issuer(text_or_lines, ws: str | None = None) -> dict[str, str]:
    """Parse the '- issuer:' header line within the first 35 lines of a task card."""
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
        # Prefer custom label before the parenthesized session key (e.g. `line-a·exec-Claude (claude:...)`).
        before = raw[: m_sk.start()].strip(' ()`[],;')
        if before and not PLACEHOLDER_RE.search(before):
            label = before
        else:
            label = resolve_roster_label(sk, ws=ws)
    elif MANUAL_MARKER_RE.search(raw):
        label = raw.split(',')[0].strip(' `')[:40]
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


def validate_card_issuer(lines) -> str | None:
    """Validate the '- issuer:' header line; return None if valid, else an error message."""
    info = parse_card_issuer(lines)
    if not info['raw']:
        return ("missing header line '- issuer:' (specify issuer and session key, e.g. "
                "'- issuer: line-a·exec-Claude (claude:<uuid>), YYYY-MM-DD HH:MM UTC'; "
                "remote dispatch auto-fills this from MIRASIM_SESSION_KEY)")
    if PLACEHOLDER_RE.search(info['raw']):
        return "'- issuer:' still contains a <session> placeholder; fill in a real session key"
    if not info['issuer_session'] and not MANUAL_MARKER_RE.search(info['raw']):
        return ("'- issuer:' is missing a valid session key (expected claude:<uuid> / antigravity:<uuid> / "
                "codex:<uuid> / kimi:<uuid>, or explicit manual / user@<host>)")
    return None


def _now_hkt_str() -> str:
    try:
        from zoneinfo import ZoneInfo
        now = dt.datetime.now(ZoneInfo(os.environ.get('CARD_TZ', 'UTC')))
    except Exception:
        now = dt.datetime.now()
    return now.strftime('%Y-%m-%d %H:%M %Z').strip()


def stamp_card_file(card_path: str, env: dict[str, str] | None = None, ws: str | None = None) -> dict[str, str]:
    """Backfill or replace a placeholder '- issuer:' header line from MIRASIM_SESSION_KEY before dispatch.
    Never silently overwrites a different existing session key; returns status='mismatch' instead."""
    e = os.environ if env is None else env
    sk = str(e.get('MIRASIM_SESSION_KEY') or '').strip()
    if not sk:
        return dict(status='no_env', session='', label='')
    root = ws or find_workspace(os.path.dirname(os.path.abspath(card_path)))
    label = resolve_roster_label(sk, ws=root)
    with open(card_path, encoding='utf-8') as fh:
        lines = fh.read().splitlines()
    info = parse_card_issuer(lines, ws=root)
    stamp = f'{label} ({sk})'
    if info['issuer_session'] and not PLACEHOLDER_RE.search(info['raw']):
        if info['issuer_session'] == sk or sk.startswith(info['issuer_session']) or info['issuer_session'].startswith(sk):
            return dict(status='ok', session=sk, label=label)
        return dict(status='mismatch', session=sk, card_session=info['issuer_session'], label=label)

    updated = False
    new_lines = list(lines)
    for i, ln in enumerate(new_lines[:35]):
        m = CARD_ISSUER_LINE_RE.match(ln.strip())
        if m:
            body = m.group(1)
            if PLACEHOLDER_RE.search(body):
                new_lines[i] = f'- issuer: {PLACEHOLDER_RE.sub(stamp, body, count=1)}'
            elif not SESSION_KEY_RE.search(body):
                new_lines[i] = f'- issuer: {stamp}, {body}'
            updated = True
            break
    if not updated:
        insert_at = 1
        for i, ln in enumerate(new_lines[:12]):
            if ln.startswith('- '):
                insert_at = i + 1
            elif i > 0 and ln.strip() == '' and insert_at > 1:
                break
        new_lines.insert(insert_at, f'- issuer: {stamp}, {_now_hkt_str()}')
    tmp = card_path + '.stamp.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(new_lines) + '\n')
    os.replace(tmp, card_path)
    return dict(status='stamped', session=sk, label=label)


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


def _resolve_agy_conversation_id(conv_id: str, mirasim_dir: str | None = None) -> str:
    """Fall back to record.json to recover antigravity:<uuid> when MIRASIM_SESSION_KEY is absent."""
    import glob
    if not conv_id:
        return ''
    mdir = mirasim_dir or os.path.expanduser('~/.mirasim')
    for rp in glob.glob(os.path.join(mdir, 'sessions', 'antigravity', '*', 'record.json')):
        try:
            with open(rp, encoding='utf-8', errors='ignore') as fh:
                rec = json.load(fh)
            if rec.get('nativeSessionId') == conv_id and rec.get('sessionId'):
                cand = f"antigravity:{rec['sessionId']}"
                if SESSION_KEY_RE.search(cand):
                    return cand
        except (OSError, ValueError):
            continue
    return ''


def detect_provenance(
    *,
    env: dict[str, str] | None = None,
    ws: str | None = None,
    explicit_issuer: str | None = None,
    agent: str | None = None,
    session_id: str | None = None,
    card: str | None = None,
    line: str | None = None,
) -> dict[str, str]:
    """Auto-capture the task submission provenance triple (never raises to reject)."""
    e = os.environ if env is None else env
    root = ws or e.get('PHD_WS') or e.get('XSCHED_WS') or find_workspace()
    card_name = str(card or e.get('XK_CARD') or e.get('XR_NAME') or '').strip()

    # 1. Explicit --issuer / --agent + --session / # issuer=
    combined_explicit = str(explicit_issuer or '').strip()
    if not combined_explicit and (agent or session_id):
        combined_explicit = format_session_key(agent, session_id)
    if combined_explicit:
        raw = combined_explicit
        m_sk = SESSION_KEY_RE.search(raw)
        sk = format_session_key(session_id=m_sk.group(1)) if m_sk else ''
        if not sk and ':' in raw:
            sk = format_session_key(session_id=raw)
        elif not sk and normalize_agent_prefix(raw) in AGENT_NAMES:
            sk = f'{normalize_agent_prefix(raw)}:active'
        before = raw[: m_sk.start()].strip(' ()`[]') if m_sk else ''
        lbl = before or (resolve_roster_label(sk, ws=root, line_hint=line or '') if sk else raw[:60])
        via = f'card:{card_name}({e.get("XR_EXECUTOR") or "card"})' if (card_name and (e.get('XR_EXECUTOR') or e.get('XK_CARD'))) else 'direct'
        return dict(issuer_session=sk, issuer_label=lbl, submitted_via=via)

    # 2. Task-card relay executor environment (XK_CARD / XR_NAME / XR_EXECUTOR / XK_CARD_ISSUER)
    if e.get('XK_CARD') or e.get('XR_NAME') or e.get('XR_EXECUTOR'):
        cname = card_name or str(e.get('XR_NAME') or e.get('XK_CARD') or '').strip()
        engine = str(e.get('XR_EXECUTOR') or 'card').strip()
        sk = str(e.get('XK_CARD_ISSUER') or '').strip()
        lbl = str(e.get('XK_CARD_ISSUER_LABEL') or '').strip()
        if not sk and e.get('XR_CARD') and os.path.isfile(e['XR_CARD']):
            ci = parse_card_issuer_file(e['XR_CARD'], ws=root)
            sk = ci['issuer_session']
            lbl = lbl or ci['issuer_label']
        elif not sk and cname:
            cand = os.path.join(root, 'experiments', 'plans', 'tasks', 'cards', f'{cname}.md')
            if os.path.isfile(cand):
                ci = parse_card_issuer_file(cand, ws=root)
                sk = ci['issuer_session']
                lbl = lbl or ci['issuer_label']
        if sk and not lbl:
            lbl = resolve_roster_label(sk, ws=root, line_hint=line or '')
        if not lbl:
            lbl = f'card:{cname}' if cname else engine
        via = f'card:{cname}({engine})' if cname else f'card({engine})'
        return dict(issuer_session=sk, issuer_label=lbl, submitted_via=via)

    # 3. Native coding-agent & portable session environment
    sk = _detect_native_agent_env(e)
    if sk:
        lbl = resolve_roster_label(sk, ws=root, line_hint=line or '', style='en')
        return dict(issuer_session=sk, issuer_label=lbl, submitted_via='direct')

    # 4. Fallback: if --card was provided, read the issuer from the card header
    if card_name:
        cand = os.path.join(root, 'experiments', 'plans', 'tasks', 'cards', f'{card_name}.md')
        if os.path.isfile(cand):
            ci = parse_card_issuer_file(cand, ws=root)
            if ci['issuer_session'] or ci['issuer_label']:
                return dict(
                    issuer_session=ci['issuer_session'],
                    issuer_label=ci['issuer_label'] or _manual_label(e),
                    submitted_via=f'card:{card_name}',
                )

    return dict(issuer_session='', issuer_label=_manual_label(e), submitted_via='manual')


def main(argv=None):
    ap = argparse.ArgumentParser(description='x-sched task/card provenance helper')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p1 = sub.add_parser('stamp-card')
    p1.add_argument('card_path')
    p2 = sub.add_parser('card-env')
    p2.add_argument('card_path')
    p3 = sub.add_parser('detect')
    p3.add_argument('--issuer', default='')
    p3.add_argument('--card', default='')
    p3.add_argument('--line', default='')
    a = ap.parse_args(argv)
    if a.cmd == 'stamp-card':
        print(json.dumps(stamp_card_file(a.card_path), ensure_ascii=False))
    elif a.cmd == 'card-env':
        ci = parse_card_issuer_file(a.card_path)
        print(json.dumps(ci, ensure_ascii=False))
    elif a.cmd == 'detect':
        print(json.dumps(detect_provenance(explicit_issuer=a.issuer or None, card=a.card or None, line=a.line or None), ensure_ascii=False))


if __name__ == '__main__':
    main()
