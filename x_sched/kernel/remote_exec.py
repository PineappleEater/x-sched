#!/usr/bin/env python3
"""Give scheduler-side SSH commands a remote process-group deadline and per-process limits."""

import argparse
import ast
import base64
import re
import shlex
from pathlib import Path


def bounded_command(command, timeout, *, memory_kib=4 * 1024 * 1024, nice=10,
                    kill_after=5, tag='xk-remote'):
    seconds = max(1, int(timeout))
    if memory_kib <= 0 or not 0 <= nice <= 19 or kill_after <= 0:
        raise ValueError('invalid remote command limits')
    inner = (                                            # macOS cannot limit virtual memory, and older versions have no `timeout`
        '[ "$(uname)" != Darwin ] || MAC=1; '
        f'[ -n "$MAC" ] || ulimit -v {int(memory_kib)} || exit 125; '
        f'if command -v timeout >/dev/null 2>&1; then set -- timeout --kill-after={kill_after} {seconds}; '
        'elif [ -z "$MAC" ]; then printf "%s\\n" "scheduler: GNU timeout is required" >&2; exit 125; fi; '
        f'exec nice -n {nice} "$@" bash -c {shlex.quote(command)} {shlex.quote(tag)}'
    )
    if '\n' not in inner:
        return 'bash -c ' + shlex.quote(inner)
    # The login shell of the other machine may be csh, which accepts no line breaks in quotes. `base64 -d` is `-D` in older versions of macOS.
    code = base64.b64encode(inner.encode()).decode()
    return f"""bash -c 'eval "$(printf %s "$0" | (base64 -d 2>/dev/null || base64 -D))"' {code}"""


def ssh_argv(host, command, timeout, *, options=(), **limits):
    if not host or host.startswith('-'):
        raise ValueError('invalid SSH host')
    return ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', *options,
            host, bounded_command(command, timeout, **limits)]


_HEAVY = re.compile(r'(?<![\w.-])(?:du|find|rclone|rsync|tar|zstd|py-spy|lsof|rm|bash\s+-s|python3?\s+-(?=\s|$))(?![\w.-])')
_SSH_VALUE_OPTIONS = frozenset('-B -b -c -D -E -e -F -I -i -J -L -l -m -O -o -p -Q -R -S -W -w'.split())


def _literal(expression):
    if isinstance(expression, ast.Constant) and isinstance(expression.value, str):
        return expression.value
    if isinstance(expression, ast.JoinedStr):
        return ''.join(part.value if isinstance(part, ast.Constant) else '{}' for part in expression.values)
    return '{}'


def _remote_arguments(argv):
    index = 1
    while index < len(argv) and argv[index].startswith('-'):
        option = argv[index]
        if option == '--':
            index += 1
            break
        index += 2 if option in _SSH_VALUE_OPTIONS else 1
    return ' '.join(argv[index + 1:])


def unbounded_ssh(source):
    """Flag heavy literal commands in SSH argv or subprocess shell strings."""
    tree = ast.parse(source)
    hits = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple)) and node.elts:
            argv = [_literal(expr) for expr in node.elts]
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and isinstance(node.func.value, ast.Name) and node.func.value.id == 'subprocess'
              and node.args and any(k.arg == 'shell' and isinstance(k.value, ast.Constant)
                                    and k.value.value is True for k in node.keywords)):
            try:
                argv = shlex.split(_literal(node.args[0]))
            except ValueError:
                continue
        else:
            continue
        if argv and argv[0] == 'ssh' and _HEAVY.search(_remote_arguments(argv)):
            hits.add(node.lineno)
    return sorted(hits)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=unbounded_ssh.__doc__)
    parser.add_argument('--lint', nargs='+', type=Path, required=True)
    paths = parser.parse_args().lint
    problems = [(p, line) for p in paths for line in unbounded_ssh(p.read_text(encoding='utf-8'))]
    for path, line in problems:
        print(f'{path}:{line}: use ssh_argv() or bounded_command() for this remote command')
    raise SystemExit(bool(problems))
