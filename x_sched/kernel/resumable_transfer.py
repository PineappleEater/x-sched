"""Which link is fast enough, and transfers that continue where they stopped.

`resume_stream` and `resume_drive_download` append to a partial file, which survives a broken connection, and check its SHA-256 before use.
"""
from __future__ import annotations

import json
import os
import shlex
import time
from typing import Callable


def link_stats(path: str) -> dict:
    """What earlier copies on each link have measured: `links` in runstats.json, which `x-sched stats build` writes."""
    try:
        with open(os.path.expanduser(path), encoding='utf-8') as f:
            return json.load(f)['links']
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def slow_link(links: dict, *names: str) -> bool:
    """Whether copies were slower than 0.5 MB/s, or at least half of them failed. The first of `names` counts for which there are numbers."""
    for row in filter(None, map(links.get, names)):
        speed, copies = row.get('mb_per_s_p50'), (row.get('n_done') or 0) + (row.get('n_failed') or 0)
        speeds = [x for x in (row.get('relay_ewma_mb_per_s') if speed is None else speed, row.get('timeout_mb_per_s_max')) if x is not None]
        if speeds or copies >= 3:
            return min(speeds, default=1) < 0.5 or copies >= 3 and (row.get('fail_rate') or 0) >= 0.5
    return False


def stream_sha(path: str) -> str:
    """Shell command producing only the SHA-256 on Linux and macOS."""
    return (
        f'(if command -v sha256sum >/dev/null 2>&1; then sha256sum < {path}; '
        f'else shasum -a 256 < {path}; fi) | cut -d " " -f 1'
    )


def resume_stream(runner, source_at, destination, part, *, size, sha, bps, timeout, env=None, transfer=None):
    """Resume a fixed byte stream into a private partial file and verify it before use.

    `part` is a shell path expression. `source_at` builds the source command
    for a zero-based byte offset. Callers must keep its representation stable
    across attempts, even if the original input is mutable.
    """
    t0 = time.monotonic()
    prepare = (
        f'umask 077; mkdir -p "$(dirname {part})" && '
        f'touch {part} && wc -c < {part}'
    )
    rc, out, err = runner.run(runner.argv(destination, prepare), timeout=120)
    if rc or not out.strip().isdigit():
        return rc or 1, 0, time.monotonic() - t0, f'partial size: {err}'
    offset = int(out.strip())
    if offset > size:
        rc, _, err = runner.run(runner.argv(destination, f': > {part}'), timeout=120)
        if rc:
            return rc, 0, time.monotonic() - t0, f'partial reset: {err}'
        offset = 0
    sent = 0
    if offset < size:
        sink = f'cat >> {part}'
        if transfer is not None:
            rc, sent, _, err = transfer(offset, sink)
        else:
            rc, sent, _, err = runner.pipe(source_at(offset), runner.argv(destination, sink),
                                           bps, timeout, env=env)
        if rc:
            return rc, sent, time.monotonic() - t0, err
    verify = (
        f'if [ "$(wc -c < {part} | tr -d " ")" != {size} ]; then exit 4; fi; '
        f'if [ "$({stream_sha(part)})" != {shlex.quote(sha)} ]; then rm -f {part}; exit 5; fi'
    )
    rc, _, err = runner.run(runner.argv(destination, verify), timeout=timeout)
    return rc, sent, time.monotonic() - t0, f'partial verification rc={rc}: {err}' if rc else ''


def rclone_cmd_prefix(cfg: dict) -> str:
    """Build a shell-escaped rclone command prefix (env + binary + --config) from a drive config dict."""
    q = shlex.quote
    env = dict(cfg.get("env") or {})
    env.setdefault("GOMAXPROCS", "4")
    envs = "".join(f"{k}={q(v)} " for k, v in env.items())
    return f"{envs}{q(cfg.get('rclone', 'rclone'))} --config {q(cfg['conf'])}"


def resume_drive_download(
    runner,
    *,
    local_rclone: str,
    remote: str,
    dst_alias: str,
    part: str,
    size: int,
    bps: float,
    timeout: float,
    sha: str = "",
    env: dict | None = None,
    remote_rclone: str | None = None,
    on_remote_err: Callable[[str], bool] | None = None,
):
    """Resume a Drive object download into a private partial file on dst_alias via rclone cat --offset.

    Tries destination-side direct rclone first when `remote_rclone` is provided; on remote error where
    `on_remote_err(err)` authorizes fallback, retries seamlessly through the hub's `local_rclone` stream.
    """
    q = shlex.quote
    t0 = time.monotonic()
    prepare = f'umask 077; mkdir -p "$(dirname {part})" && touch {part} && wc -c < {part}'
    rc, out, err = runner.run(runner.argv(dst_alias, prepare), timeout=120)
    if rc or not out.strip().isdigit():
        return rc or 1, 0, time.monotonic() - t0, f"partial size: {err}"
    offset = int(out.strip())
    if offset > size:
        rc, _, err = runner.run(runner.argv(dst_alias, f": > {part}"), timeout=120)
        if rc:
            return rc, 0, time.monotonic() - t0, f"partial reset: {err}"
        offset = 0

    sent = 0
    retry_hub = False
    if offset < size:
        sink = f"cat >> {part}"
        if remote_rclone:
            cmd = f"set -o pipefail; {remote_rclone} cat --offset {offset} {q(remote)} | {sink}"
            rc, _, err = runner.run(runner.argv(dst_alias, "bash -c " + q(cmd)), timeout=timeout)
            if not rc:
                sent = size - offset
            elif on_remote_err and on_remote_err(err):
                retry_hub = True
            else:
                return rc, 0, time.monotonic() - t0, err
        if (not remote_rclone) or retry_hub:
            if retry_hub:
                rc_p, out_p, _ = runner.run(runner.argv(dst_alias, f"wc -c < {part}"), timeout=60)
                if rc_p == 0 and out_p.strip().isdigit():
                    offset = min(size, int(out_p.strip()))
            if offset < size:
                src_argv = runner.argv("", f"{local_rclone} cat --offset {offset} {q(remote)}")
                rc, sent_hub, _, err = runner.pipe(src_argv, runner.argv(dst_alias, sink), bps, timeout, env=env)
                sent += sent_hub
                if rc:
                    return rc, sent, time.monotonic() - t0, err

    verify = f'if [ "$(wc -c < {part} | tr -d " ")" != {int(size)} ]; then exit 4; fi'
    if sha:
        verify += f'; if [ "$({stream_sha(part)})" != {q(sha)} ]; then rm -f {part}; exit 5; fi'
    rc, _, err = runner.run(runner.argv(dst_alias, verify), timeout=timeout)
    return rc, sent, time.monotonic() - t0, f"partial verification rc={rc}: {err}" if rc else ""
