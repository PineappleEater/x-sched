#!/usr/bin/env python3
"""Who submits a job: a coding agent in one of its sessions, or a person.

A job has three headers for this. Nobody has to fill them in, and no job is refused because they are missing:
  issuer_session  the agent and its session, such as `claude:<session id>`. Empty for a person
  issuer_label    the same for people to read, such as `vision·Claude Code(1234abcd)` or `user@host`
  submitted_via   `direct`, `mcp` for a job from the MCP server, or `manual` if no agent is known
The session is the one that the user names (`--issuer`, `--agent` with `--session`, `# issuer_session=`), or else the one in the variables that
coding agents set. A site that knows more, such as the names of its sessions, can correct all three with the function `issuer` (hooks.py).
"""
from __future__ import annotations

import getpass
import os
import re
import socket

from . import hooks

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
AGENT_ALIASES = {
    'agy': 'antigravity',
    'claude-code': 'claude',
    'claudecode': 'claude',
    'open-code': 'opencode',
    'gemini-cli': 'gemini',
    'geminicli': 'gemini',
}
SESSION_KEY_RE = re.compile(rf"\b((?:{'|'.join(map(re.escape, (*AGENT_ALIASES, *AGENT_NAMES)))}):[0-9a-zA-Z_][0-9a-zA-Z_.-]{{5,}})\b", re.I)
# (agent, variables with the id of its session, variables that only say that it is the one at work). The first that fits counts
AGENT_VARIABLES = (
    ('antigravity', ('ANTIGRAVITY_CONVERSATION_ID',), ()),
    ('', ('MIRASIM_SESSION_KEY',), ()),                # the session of any agent, with its name in front
    ('claude', ('CLAUDE_CODE_SESSION_ID', 'CLAUDE_SESSION_ID'), ('CLAUDECODE', 'CLAUDE_CODE_ENTRYPOINT')),
    ('codex', ('CODEX_THREAD_ID', 'CODEX_SESSION_ID'), ('CODEX_CI',)),
    ('opencode', ('OPENCODE_SESSION_ID', 'OPENCODE_CONVERSATION_ID'), ('OPENCODE',)),
    ('cursor', ('CURSOR_SESSION_ID', 'CURSOR_TRACE_ID'), ('CURSOR_AGENT',)),
    ('gemini', ('GEMINI_SESSION_ID', 'GEMINI_CLI_SESSION_ID'), ('GEMINI_CLI',)),
    ('windsurf', ('WINDSURF_SESSION_ID',), ('WINDSURF_AGENT',)),
    ('kimi', ('KIMI_SESSION_ID',), ('KIMI_CODE',)),
    ('antigravity', (), ('ANTIGRAVITY_AGENT',)),
)


def agent_key(name: str) -> str:
    """The name of an agent as sessions have it: `claude` for `Claude Code`."""
    name = re.sub(r'[\s_]+', '-', name.strip().lower()).strip('-')
    return AGENT_ALIASES.get(name, re.sub(r'[^a-z0-9-]+', '', name))


def format_session_key(agent: str | None = None, session_id: str | None = None) -> str:
    """`<agent>:<session id>`, also if the session has its agent in front. Without a session it is `<agent>:active`."""
    agent, session = agent_key(agent or ''), (session_id or '').strip()
    before, _, rest = map(str.strip, session.partition(':'))
    if rest and agent_key(before):
        return f'{agent_key(before)}:{rest}'
    return f"{agent}:{session or 'active'}" if agent else session


def short_session(session: str) -> str:
    """`claude:1234abcd` for the operations log."""
    return session[:session.find(':') + 9]


def agent_display(session: str) -> str:
    """`Claude Code` for `claude:<session id>`."""
    agent = agent_key(session.partition(':')[0])
    return AGENT_NAMES.get(agent, agent or 'Agent')


def session_label(session: str, line: str | None = '') -> str:
    """`vision·Claude Code(1234abcd)` for a session that works on the line vision."""
    name = f"{agent_display(session)}({session.partition(':')[2][:8]})"
    return f'{line}·{name}' if line else name


def _person(env) -> str:
    try:
        user = env.get('USER') or env.get('LOGNAME') or getpass.getuser()
    except (ImportError, KeyError, OSError):           # an account without a name, as in some containers
        user = 'user'
    return f"{user}@{socket.gethostname().split('.')[0]}"


def _read_issuer(said: str) -> tuple[str, str]:
    """(session, label) for a session, the name of an agent, or a name with its session behind it: `Ann (claude:<session id>)`."""
    if m := SESSION_KEY_RE.search(said):
        return format_session_key(session_id=m[1]), said[:m.start()].strip(' ()`[]')
    if ':' in said:
        return format_session_key(session_id=said), ''
    if (agent := agent_key(said)) in AGENT_NAMES:
        return f'{agent}:active', ''
    return '', said[:60]


def _session_of(env) -> str:
    """`<agent>:<session id>` from the variables of x-sched, or from those of a coding agent."""
    value = lambda name: str(env.get(name) or '').strip()
    if key := value('XSCHED_SESSION_KEY') or value('LC_XSCHED_SESSION'):       # most SSH servers let LC_* through
        return format_session_key('agent', key)
    agent, session = value('XSCHED_AGENT'), value('XSCHED_SESSION') or value('XSCHED_SESSION_ID')
    if agent or session:
        return format_session_key(agent or 'agent', session or 'active')
    for agent, ids, flags in AGENT_VARIABLES:
        if session := next(filter(None, map(value, ids)), ''):
            return format_session_key(agent, session)
        if any(value(flag).lower() not in ('', '0', 'false', 'no') for flag in flags):
            return f'{agent}:active'
    return ''


def detect_provenance(
    *,
    env: dict[str, str] | None = None,
    explicit_issuer: str | None = None,
    agent: str | None = None,
    session_id: str | None = None,
    card: str | None = None,
    line: str | None = None,
    via: str = '',
) -> dict[str, str]:
    """The three headers of a job that is submitted now. `via`: how, if not with a command."""
    env, said = os.environ if env is None else env, str(explicit_issuer or '').strip()
    if not said and (agent or session_id):
        said = format_session_key(agent, session_id)
    session, label = _read_issuer(said) if said else (_session_of(env), '')
    found = dict(issuer_session=session, issuer_label=label or (session_label(session, line) if session else _person(env)),
                 submitted_via=via or ('direct' if said or session else 'manual'))
    return hooks.issuer(found, said=said, env=env, card=str(card or ''), line=str(line or ''))
