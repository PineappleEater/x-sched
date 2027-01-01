"""Environment variables of a job: those that its user passes on, and those that the user may expect it to have.

A job does not get the variables of the shell that submits it, apart from the virtual environment. They belong to that machine, and
some are secret. `x-sched run --env NAME` passes one on."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

_NAME = re.compile(r'[A-Za-z_]\w*', re.A)
_OURS = re.compile(r'CUDA_VISIBLE_DEVICES|(XP|XK)_\w+')
_MAX_BYTES = 64 << 10
# Every machine has its own, or x-sched sets them.
_LOCAL = re.compile(r'HOME|USER|LOGNAME|PATH|PWD|OLDPWD|SHELL|SHLVL|TERM\w*|COLORTERM|TMPDIR|TEMP|TMP|HOST(NAME|TYPE)?|LANG|LC_\w+|_|DISPLAY|EDITOR|VISUAL|PAGER|'
                    r'COLUMNS|LINES|RANDOM|SECONDS|UID|EUID|PPID|IFS|PS\d|BASH\w*|ZSH\w*|XDG_\w+|SSH_\w+|VIRTUAL_ENV\w*|CONDA_\w+|(XP|XK|XSCHED)_\w+')
# Programs read these without a word in the scripts of the user.
_KNOWN = re.compile(r'PYTHONPATH|CUDA_VISIBLE_DEVICES|(WANDB|HF|HUGGINGFACE|TRANSFORMERS|DATASETS|TORCH|PYTORCH|CUDA|NCCL|OMP|MKL|TOKENIZERS|JAX|XLA|TF|KERAS|'
                    r'ACCELERATE|DEEPSPEED|MLFLOW|COMET|NEPTUNE|CLEARML|VLLM|RAY)_\w+')
_SECRET = re.compile(r'((^|_)(KEY|PASS|PWD|O?AUTH|PAT)|(API|ACCESS|SECRET|PRIVATE)KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASSPHRASE|PASSCODE|SSHPASS|CREDENTIAL|COOKIE)S?(_|\d*$)', re.I)
# The login in an address: `postgres://me:pass@host`, also if the password has an `@` or `/`, but not the `@` in `https://host/repo@v1`.
_LOGIN = re.compile(r'''(?<=://)([^/\s:"']+:\S+|[^/?#\s"']+)(?=@)''')


def parse(items, env=None) -> dict[str, str]:
    """Variables from `NAME=VALUE`, or from `NAME` for the value that it has in this shell."""
    env, out = os.environ if env is None else env, {}
    for name, eq, value in (str(item).partition('=') for item in items or ()):
        if not eq and name not in env:
            raise ValueError(f'there is no variable {name} here to pass on. To give the job one, write {name}=VALUE')
        out[name] = value if eq else env[name]
    return check(out)


def check(values) -> dict[str, str]:
    """Return variables for a job in the form in which the Hub stores them. Raises ValueError."""
    out = {str(k): v if isinstance(v, str) else json.dumps(v) for k, v in dict(values or {}).items()}
    for name, value in out.items():
        if not _NAME.fullmatch(name):
            raise ValueError(f'{name!r} is not the name of an environment variable')
        if _OURS.fullmatch(name):
            raise ValueError(f'x-sched sets {name} itself' + ('. Choose a node with --node, and the number of GPUs with --gpus' if name.startswith('CUDA') else ''))
        if '\0' in value:
            raise ValueError(f'the value of {name} has a null byte')
        try:
            value.encode()
        except UnicodeEncodeError:
            raise ValueError(f'the value of {name} is not valid UTF-8') from None
    if sum(len(k) + len(v.encode()) for k, v in out.items()) > _MAX_BYTES:
        raise ValueError(f'the variables of a job can have up to {_MAX_BYTES >> 10} KiB')
    return out


def shown(values: dict) -> dict[str, str]:
    """The variables of a job as others may see them: without secrets, and without the login in an address."""
    def secret(name, value):
        return _SECRET.search(name) and not (name.upper().endswith('TOKENS') and value.isdigit())      # MAX_TOKENS=512
    return {k: '(hidden)' if secret(k, v) else _LOGIN.sub('(hidden)', v) for k, v in values.items()}


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode('utf-8', 'surrogateescape')).hexdigest()[:16]


def remember(path: Path, env) -> None:
    """Keep what the agent on this machine was started with, without the values. Its jobs have these variables."""
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w', encoding='utf-8') as f:
        json.dump({k: _digest(v) for k, v in env.items()}, f)


def _read_by(shell: str, other: str) -> set[str]:
    """The variables that the shell scripts of a job, and its Python modules and settings files, take from their environment."""
    out = {m[1] or m[2] for m in re.finditer(r'''(?:environ(?:\.get|\.setdefault|\.pop)?\s*[\[(]|getenv\s*\()\s*['"](\w+)['"]|\$\{(?:oc\.)?env:(\w+)''', other)}
    first = {}
    for m in re.finditer(r'\$\{?[#!]?([A-Za-z_]\w*)', shell, re.A):
        first.setdefault(m[1], m.start())
    for n, used in first.items():                    # not if the script sets it before, unless to a default as in LR=${LR:-0.1}
        own = re.search(rf'(?m)^\s*(?:export\s+|local\s+|readonly\s+)?{n}=(?!.*\$\{{?{n}\b)|^\s*for\s+{n}\s+in\b|\bread\s+(?:-\w+\s+)*{n}\b', shell)
        if not own or own.start() > used:
            out.add(n)
    return out


def notes(shell: str, other: str, passed, started_with: Path | None = None, remote: bool = True, here: bool = True, env=None) -> list[str]:
    """What to tell a user whose shell has variables that a job would use and does not get. `shell`: the text of its scripts, `other`: of
    its Python modules and settings files.

    `started_with`: the file from `remember`. `remote`, `here`: whether the job may run on another node, and on this machine, where it has
    the variables of the agent."""
    env = dict(os.environ if env is None else env)
    try:
        agent = json.loads(started_with.read_text(encoding='utf-8')) if started_with else None
    except (OSError, ValueError):
        agent = None
    differs = {k for k, v in env.items() if (agent or {}).get(k) != _digest(v)}
    new = {k for k in differs if _KNOWN.fullmatch(k) and agent is not None}
    read, out = _read_by(shell, other), []
    if 'CUDA_VISIBLE_DEVICES' in new:
        out.append(f"x-sched chooses the GPUs of a job. CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES'][:40]} from this shell has no effect")
    names = sorted(k for k in env if k not in passed and not _OURS.fullmatch(k) and (k in new or k in read and not _LOCAL.fullmatch(k) and (remote or k in differs)))
    if names:
        more = f' and {len(names) - 5} more' if len(names) > 5 else ''
        old = [n for n in names if here and n in differs and n in (agent or {})]
        out.append(f"This shell has variables that the job does not get: {', '.join(names[:5])}{more}. To pass them on, add {' '.join('--env ' + n for n in names[:5])}"
                   + (f". On this machine, it gets the old value of {', '.join(old[:5])}, from when you ran x-sched up" if old else ''))
    return out
