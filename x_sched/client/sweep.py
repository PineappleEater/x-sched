"""Expand local config paths into independent jobs without parsing their contents."""
from __future__ import annotations

import glob
import hashlib
import os
import re
import shlex
from pathlib import Path

from ..kernel.workdir import absolute


def _configs(patterns: list[str], workdir: str = "") -> list[str]:
    """Return the matching files as the job will name them: relative paths start at `workdir`, if one is given."""
    files = {}
    for pattern in patterns:
        # An already expanded filename can itself contain glob characters.
        paths = [pattern] if os.path.isfile(pattern) else glob.glob(pattern, recursive=True)
        if not paths:
            raise ValueError(f"no files matched --sweep {pattern!r}")
        for path in paths:
            if not os.path.isfile(path):
                raise ValueError(f"not a config file: {path!r}")
            # The Hub scans script lines for scheduler header comments.
            if path.splitlines() != [path]:
                raise ValueError(f"line break in config path: {path!r}")
            info = os.stat(path)
            key = (info.st_dev, info.st_ino)
            if key in files:
                raise ValueError(f"duplicate config: {path!r} and {files[key]!r}")
            if workdir and not os.path.isabs(path):
                path = os.path.relpath(absolute(path), workdir)
            files[key] = "./" + path if path.startswith("-") else path
    return sorted(files.values())


def plan(patterns: list[str], tokens: list[str], prefix: str, script: str | None, workdir: str = "") -> list[tuple[str, str, str]]:
    """Return (name, config, Bash body) rows, validating the entire batch first."""
    # The Hub allows 160 characters, including two separators and the path tag.
    if not re.fullmatch(r"[\w.@+-]{1,145}", prefix):
        raise ValueError("sweep name must be 1-145 letters, digits or _.@+-")
    if script is None and len(tokens) == 1 and not os.path.isfile(tokens[0]):
        tokens = shlex.split(tokens[0])
    if not tokens or not tokens[0]:
        raise ValueError("expected a command after --")
    if script is None and not any("{config}" in token for token in tokens):
        tokens = [*tokens, "--config", "{config}"]

    rows = []
    for path in _configs(patterns, workdir):
        stem = re.sub(r"[^a-zA-Z0-9]+", "-", Path(path).stem).strip("-")[:36] or "config"
        # Keep names stable when retrying only a subset, even for identical stems.
        tag = hashlib.sha256(os.fsencode(path)).hexdigest()[:12]
        name = f"{prefix}-{stem[:146 - len(prefix)]}-{tag}"
        if script is not None:
            text = f"set -- --config {shlex.quote(path)}\n{script}"
        else:
            text = shlex.join(token.replace("{config}", path) for token in tokens) + "\n"
        rows.append((name, path, text))
    if len({name for name, _, _ in rows}) != len(rows):
        raise ValueError("duplicate sweep job name")
    return rows
