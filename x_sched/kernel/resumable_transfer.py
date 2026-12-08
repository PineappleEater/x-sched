"""Unified link-aware route selector and resumable SSH/rsync transfer helper.

Shared by git mirror sync, relay tooling, and large bundle/artifact transfers:
1. Link estimation from runstats.json (`mb_per_s_p50`, `timeout_mb_per_s_max`, `relay_ewma_mb_per_s`, `fail_rate`),
   giving precedence to host-level measurements over pool-level relay aggregates.
2. Source & route selection (`select_best_source_and_route`): picks the candidate source with the smallest
   estimated completion time (`delta_bytes / effective_bw / (1 - fail_rate)`), automatically switching to
   Google Drive relay when direct link bandwidth is below threshold or historical failure rate is high.
3. Resumable file/bytes push (`push_file_resumable` / `push_bytes_resumable`): stages into a deterministic
   `<remote_path>.xkpart.<sha12>` file (never wiped on mid-stream disconnect), tries `rsync --partial --inplace`
   when available, falls back to universal pure-SSH byte-offset append (`stat` offset -> stream tail -> `sha256sum`),
   and atomically renames into `<remote_path>` once SHA-256 matches.
"""
from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from typing import Callable

DEFAULT_SSH_OPTS = (
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=15",
    "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=3",
    "-o", "ControlMaster=no",
    "-o", "ControlPath=none",
)
RSYNC_RESUME_ARGS = ("--partial", "--partial-dir=.xk-rsync-partial")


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
    stem = re.sub(r"-(theta|native|direct)$", "", host)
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


def select_best_source_and_route(
    src_candidates: dict[str, dict],
    dst_host: str,
    runstats_doc: dict | None,
    *,
    hub_cfg: dict | None = None,
    fallback_pools: dict | None = None,
    drive_available: bool = False,
    drive_mb_per_s: float = 6.0,
    min_drive_bytes: int = 1 * 2**20,
    min_mb_per_s: float = 0.5,
    max_fail_rate: float = 0.5,
) -> dict:
    """Choose best (source, route, base_commit, est_s, reason) among candidate sources."""
    best = None
    for src, info in src_candidates.items():
        b_sz = max(1, int(info.get("bytes") or 1))
        base = str(info.get("base") or "")
        lk = estimate_link(
            src, dst_host, runstats_doc,
            hub_cfg=hub_cfg, fallback_pools=fallback_pools,
            min_mb_per_s=min_mb_per_s, max_fail_rate=max_fail_rate,
        )
        mb = b_sz / float(2**20)
        reliability = max(0.1, 1.0 - lk["fail_rate"])
        ssh_est_s = (mb / max(0.01, lk["mb_per_s"])) / reliability
        cand = dict(
            src=src, route="ssh", base=base, bytes=b_sz, est_s=round(ssh_est_s, 3),
            reason=lk["reason"] or f"direct({lk['key']}:{lk['mb_per_s']:.2f}MB/s)",
            slow=lk["slow"],
        )
        if drive_available and b_sz >= min_drive_bytes and lk["slow"]:
            d_est_s = (mb / max(0.5, drive_mb_per_s)) + 3.0
            cand = dict(
                src=src, route="drive", base=base, bytes=b_sz, est_s=round(d_est_s, 3),
                reason=lk["reason"], slow=True,
            )
        if best is None or (cand["est_s"], cand["bytes"]) < (best["est_s"], best["bytes"]):
            best = cand
    return best or dict(src="", route="ssh", base="", bytes=0, est_s=0.0, reason="", slow=False)


def _default_ssh_run(host: str, script: str, stdin_bytes: bytes | None = None, timeout: int = 300):
    if host in ("", "local"):
        argv = ["bash", "-c", script]
        return subprocess.run(argv, input=stdin_bytes, capture_output=True, timeout=timeout)
    from . import relay as _relay
    tag = "xkr-" + os.urandom(6).hex()
    rcmd = _relay.remote_wrap_cmd("bash -c " + shlex.quote(script), timeout, tag)
    argv = ["ssh", *DEFAULT_SSH_OPTS, host, rcmd]
    try:
        return subprocess.run(argv, input=stdin_bytes, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        _relay.Runner()._reap_remote(host, tag)
        raise


def push_bytes_resumable(
    data: bytes,
    dst_host: str,
    remote_path: str,
    *,
    max_attempts: int = 4,
    timeout_per_try: int = 300,
    prefer_rsync: bool = True,
    ssh_run: Callable | None = None,
    ssh_opts: tuple[str, ...] = DEFAULT_SSH_OPTS,
) -> dict:
    """Resumable upload of `data` to `dst_host:remote_path` with SHA-256 verification and atomic rename."""
    t0 = time.time()
    total = len(data)
    exp_sha = hashlib.sha256(data).hexdigest()
    run_fn = ssh_run or _default_ssh_run

    if dst_host in ("", "local"):
        p = os.path.expanduser(remote_path)
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        tmp = f"{p}.xkpart.{exp_sha[:12]}"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, p)
        return dict(ok=True, bytes_sent=total, total_bytes=total, attempts=1, method="local", secs=round(time.time() - t0, 2), err="")

    q = shlex.quote

    def _rpath_expr(rp: str) -> str:
        if rp.startswith("~/"):
            return '"$HOME"/' + q(rp[2:])
        return q(rp)

    dst_expr = _rpath_expr(remote_path)
    part_rel = f"{remote_path}.xkpart.{exp_sha[:12]}"
    part_expr = _rpath_expr(part_rel)
    parent_rel = os.path.dirname(remote_path) or "."
    parent_expr = _rpath_expr(parent_rel)

    last_err = ""
    sent_cum = 0
    method_used = "ssh-resume"

    has_local_rsync = prefer_rsync and ssh_run is None and bool(shutil.which("rsync")) and total >= 256 * 1024
    tmp_local = None
    if has_local_rsync:
        fd, tmp_local = tempfile.mkstemp(prefix="xk-rsync-", suffix=".bin")
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)

    try:
        for attempt in range(1, max(1, int(max_attempts)) + 1):
            if has_local_rsync and tmp_local:
                try:
                    prep = f"mkdir -p {parent_expr}"
                    run_fn(dst_host, prep, None, 30)
                    ssh_cmd = "ssh " + " ".join(q(x) for x in ssh_opts)
                    rs = subprocess.run(
                        ["rsync", "--partial", "--inplace", "--timeout=60", "-e", ssh_cmd, tmp_local, f"{dst_host}:{part_rel}"],
                        capture_output=True, timeout=timeout_per_try,
                    )
                    if rs.returncode == 0:
                        fin_s = (
                            f"set -e\n"
                            f"s=$(sha256sum {part_expr} | cut -d' ' -f1)\n"
                            f'[ "$s" = {q(exp_sha)} ] || {{ rm -f {part_expr}; exit 4; }}\n'
                            f"mv -f {part_expr} {dst_expr}\n"
                        )
                        vr = run_fn(dst_host, fin_s, None, 60)
                        if vr.returncode == 0:
                            return dict(
                                ok=True, bytes_sent=total, total_bytes=total, attempts=attempt,
                                method="rsync", secs=round(time.time() - t0, 2), err="",
                            )
                    last_err = rs.stderr.decode(errors="replace")[-240:]
                    if rs.returncode == 127 or b"rsync: command not found" in rs.stderr:
                        has_local_rsync = False
                except subprocess.TimeoutExpired:
                    last_err = f"rsync timeout after {timeout_per_try}s"
                except OSError as exc:
                    last_err = repr(exc)[:200]
                    has_local_rsync = False

            probe_s = f"mkdir -p {parent_expr} && ([ -f {part_expr} ] && wc -c < {part_expr} || echo 0)"
            try:
                pr = run_fn(dst_host, probe_s, None, 30)
            except subprocess.TimeoutExpired:
                last_err = "ssh offset probe timeout"
                continue
            if pr.returncode != 0:
                last_err = pr.stderr.decode(errors="replace")[-240:] or f"probe rc={pr.returncode}"
                continue
            try:
                offset = int((pr.stdout.decode(errors="ignore").strip().splitlines() or ["0"])[-1].strip())
            except ValueError:
                offset = 0
            if offset > total or offset < 0:
                offset = 0
                try:
                    run_fn(dst_host, f"rm -f {part_expr}", None, 20)
                except subprocess.TimeoutExpired:
                    pass

            chunk = data[offset:]
            append_op = "cat >> " + part_expr if offset > 0 else "cat > " + part_expr
            recv_s = (
                f"set -e\n"
                f"mkdir -p {parent_expr}\n"
                f"{append_op}\n"
                f"sz=$(wc -c < {part_expr} | tr -d ' ')\n"
                f'[ "$sz" = "{total}" ] || exit 3\n'
                f"s=$(sha256sum {part_expr} 2>/dev/null | cut -d' ' -f1 || shasum -a 256 {part_expr} | cut -d' ' -f1)\n"
                f'[ "$s" = {q(exp_sha)} ] || {{ rm -f {part_expr}; exit 4; }}\n'
                f"mv -f {part_expr} {dst_expr}\n"
            )
            try:
                rr = run_fn(dst_host, recv_s, chunk, timeout_per_try)
            except subprocess.TimeoutExpired:
                last_err = f"timeout after {timeout_per_try}s (offset={offset}/{total})"
                continue
            sent_cum += len(chunk)
            if rr.returncode == 0:
                return dict(
                    ok=True, bytes_sent=sent_cum, total_bytes=total, attempts=attempt,
                    method=method_used, resumed_from=offset, secs=round(time.time() - t0, 2), err="",
                )
            last_err = rr.stderr.decode(errors="replace")[-240:] or f"ssh resume rc={rr.returncode}"
            if rr.returncode == 4:
                offset = 0
    finally:
        if tmp_local and os.path.exists(tmp_local):
            try:
                os.unlink(tmp_local)
            except OSError:
                pass

    return dict(
        ok=False, bytes_sent=sent_cum, total_bytes=total, attempts=max_attempts,
        method=method_used, secs=round(time.time() - t0, 2), err=last_err,
    )


def push_file_resumable(local_path: str, dst_host: str, remote_path: str, **kwargs) -> dict:
    with open(local_path, "rb") as fh:
        data = fh.read()
    return push_bytes_resumable(data, dst_host, remote_path, **kwargs)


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

