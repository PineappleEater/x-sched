"""Which link is fast enough, and transfers that continue where they stopped.

`estimate_link` reads what earlier transfers measured (`runstats.json`) and prefers the numbers of two hosts to those of their pools.
`resume_stream` and `resume_drive_download` append to a partial file, which survives a broken connection, and check its SHA-256 before use.
"""
from __future__ import annotations

import os
import re
import shlex
import time
from typing import Callable


def load_link_stats(path: str | None = None) -> dict:
    import json

    try:
        with open(os.path.expanduser(path or "~/.xkernel/runstats.json")) as f:
            value = json.load(f)
            return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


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


def pool_for_host(host: str, hub_cfg: dict | None = None, fallback_map: dict | None = None) -> str:
    if not host or host == "local":
        return ""
    pools = (hub_cfg or {}).get("pools") or {}
    for p, info in pools.items():
        if isinstance(info, dict) and info.get("ssh") == host:
            return p
    poh = (hub_cfg or {}).get("pools_of_host") or {}
    if host in poh:
        return poh[host]
    if fallback_map and host in fallback_map:
        return fallback_map[host]
    stem = re.sub(r"-(native|direct)$", "", host)
    return f"pool:{stem}"


def estimate_link(
    src_host: str,
    dst_host: str,
    runstats_doc: dict | None,
    *,
    hub_cfg: dict | None = None,
    fallback_pools: dict | None = None,
    default_mb_s: float = 2.0,
    min_mb_per_s: float = 0.5,
    max_fail_rate: float = 0.5,
) -> dict:
    """Return link metrics dict(key, mb_per_s, fail_rate, n_total, slow, reason, matched)."""
    if not dst_host or dst_host in ("local", src_host):
        return dict(key="local", mb_per_s=1000.0, fail_rate=0.0, n_total=0, slow=False, reason="", matched=True)
    links = (runstats_doc or {}).get("links") or {}
    src_pool = pool_for_host(src_host, hub_cfg, fallback_pools)
    dst_pool = pool_for_host(dst_host, hub_cfg, fallback_pools)
    candidates = [f"{src_host}->{dst_host}"]
    if src_pool and dst_pool:
        candidates.append(f"{src_pool}->{dst_pool}")
    for key in candidates:
        row = links.get(key)
        if not isinstance(row, dict):
            continue
        bw = row.get("mb_per_s_p50")
        if bw is None:
            bw = row.get("relay_ewma_mb_per_s")
        tbw = row.get("timeout_mb_per_s_max")
        n_tot = int(row.get("n_done") or 0) + int(row.get("n_failed") or 0)
        fr = float(row["fail_rate"]) if isinstance(row.get("fail_rate"), (int, float)) else 0.0
        has_evidence = isinstance(bw, (int, float)) or isinstance(tbw, (int, float)) or n_tot >= 3
        if not has_evidence:
            continue
        eff_bw = float(bw) if isinstance(bw, (int, float)) else (float(tbw) if isinstance(tbw, (int, float)) else default_mb_s)
        if isinstance(bw, (int, float)) and bw < min_mb_per_s:
            return dict(key=key, mb_per_s=eff_bw, fail_rate=fr, n_total=n_tot, slow=True,
                        reason=f"slow_link({key}: {bw:.3f} MB/s < {min_mb_per_s} MB/s)", matched=True)
        if isinstance(tbw, (int, float)) and tbw < min_mb_per_s:
            return dict(key=key, mb_per_s=min(eff_bw, float(tbw)), fail_rate=fr, n_total=n_tot, slow=True,
                        reason=f"slow_link_timeout({key}: <= {tbw:.3f} MB/s < {min_mb_per_s} MB/s)", matched=True)
        if n_tot >= 3 and fr >= max_fail_rate:
            return dict(key=key, mb_per_s=eff_bw, fail_rate=fr, n_total=n_tot, slow=True,
                        reason=f"high_fail_rate({key}: {fr:.0%}, n={n_tot})", matched=True)
        return dict(key=key, mb_per_s=max(0.01, eff_bw), fail_rate=fr, n_total=n_tot, slow=False, reason="", matched=True)
    return dict(key=f"{src_host}->{dst_host}", mb_per_s=default_mb_s, fail_rate=0.0, n_total=0, slow=False, reason="", matched=False)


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
