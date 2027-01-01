"""Runs commands on nodes over SSH for the relay: timeouts, rate limits, stalled pipes, and no process that stays behind."""
from __future__ import annotations

import os
import signal
import subprocess
import threading
import time

from ..cluster import connections
from .relay_commands import CONN_ERR, remote_reap_script, remote_wrap_cmd
from .remote_exec import bounded_command


class Runner:
    """Subprocess/SSH runner (BatchMode) with rate-limited pipe(). It uses a connection that the user's terminals share (ControlMaster) only for
    servers that refuse one of its own, as x_sched/cluster/connections.py does.
    Each child runs in its own session so aborts kill the whole process group (SIGTERM -> 3s -> SIGKILL)."""
    SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', '-o', 'LogLevel=ERROR', '-o', 'ClearAllForwardings=yes',
           '-o', 'ServerAliveInterval=30']

    stall_s = float(os.environ.get('XK_RELAY_STALL_S', '300'))   # Abort stalled pipes with no bytes for this long (0 disables)
    ssh_pace_s = float(os.environ.get('XK_SSH_PACE_S', '0.5'))
    _pace_lock = threading.Lock()
    _pace_last: dict[str, float] = {}
    use_shared: set[str] = set()
    login_server: dict[str, str] = {}             # of SSH hosts that have the same one as others (`relay.ssh_gates`), to log in there one after the other

    def argv(self, alias, cmd='bash -s'):
        return ['bash', '-c', cmd] if not alias else [*self.SSH, alias, cmd]

    def _pace_ssh(self, argv):
        if not argv or argv[0] != 'ssh' or self.ssh_pace_s <= 0 or len(argv) < 2:
            return
        gate = self.login_server.get(argv[-2], argv[-2])
        with self._pace_lock:
            now = time.monotonic()
            wait = self.ssh_pace_s - (now - self._pace_last.get(gate, 0.0))
            if wait > 0:
                time.sleep(min(wait, 2.0))
            self._pace_last[gate] = time.monotonic()

    def _spawn(self, argv, stdin, env=None):
        self._pace_ssh(argv)
        if not argv or argv[0] != 'ssh':
            run_env = dict(os.environ if env is None else env)
            local_bin = os.path.expanduser('~/.local/bin')
            cur_path = run_env.get('PATH', '')
            if local_bin and local_bin not in cur_path.split(os.pathsep):
                run_env['PATH'] = f'{local_bin}{os.pathsep}{cur_path}' if cur_path else local_bin
            env = run_env
        return subprocess.Popen(argv, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=env, start_new_session=True)

    def _killpg(self, p):
        try:
            pgid = os.getpgid(p.pid)
            os.killpg(pgid, signal.SIGTERM)
        except (ProcessLookupError, OSError):
            return
        for _ in range(30):                       # Wait up to 3s for graceful exit
            if p.poll() is not None:
                return
            time.sleep(0.1)
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass

    def _prepare_ssh(self, argv, timeout):
        if argv and argv[0] == 'ssh' and len(argv) >= 3:
            tag = 'xkr-' + os.urandom(6).hex()
            *ssh, alias, cmd = argv
            return [*ssh, *self._own(alias), alias, remote_wrap_cmd(cmd, timeout, tag)], alias, tag
        return argv, '', ''

    def _own(self, alias):
        return () if alias in self.use_shared else connections.OWN

    @staticmethod
    def _close_pipes(p):
        for f in (p.stdin, p.stdout, p.stderr):
            if f is not None:
                try:
                    f.close()
                except OSError:
                    pass

    def _reap_remote(self, alias, tag):
        """Best-effort remote process-group cleanup after local timeout/stall (scoped to current UID and tag, <=15s)."""
        if not alias or not tag:
            return
        cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', *self._own(alias), alias, bounded_command('bash -s', 12)]
        try:
            p = self._spawn(cmd, subprocess.PIPE)
        except OSError:
            return
        try:
            p.communicate(input=remote_reap_script(tag).encode(), timeout=15)
        except subprocess.TimeoutExpired:
            self._killpg(p)
        except OSError:
            pass
        finally:
            self._close_pipes(p)

    def run(self, argv, input=None, timeout=600, env=None):
        is_ssh = bool(argv and argv[0] == 'ssh')
        max_tries = 3 if is_ssh else 1
        for attempt in range(1, max_tries + 1):
            t0 = time.monotonic()
            w_argv, alias, tag = self._prepare_ssh(argv, timeout)
            try:
                p = self._spawn(w_argv, subprocess.PIPE if input is not None else None, env=env)
            except OSError as e:
                return -1, '', repr(e)[:300]
            try:
                out, err = p.communicate(input=input.encode() if input is not None else None, timeout=timeout)
                rc = p.returncode
                err_s = err.decode(errors='replace')[-800:]
                if rc == 255 and connections.DENIED.search(err_s):      # again at once would only bring the server closer to locking us out
                    if alias in self.use_shared or connections.ask_shared('ssh', 'check', alias):
                        return rc, '', err_s
                    self.use_shared.add(alias)
                    return self.run(argv, input, timeout, env)
                if (rc == 255 and attempt < max_tries and (time.monotonic() - t0) < min(30.0, timeout * 0.5)
                        and (CONN_ERR.search(err_s) or '198.18.' in err_s)):
                    time.sleep(0.8 * attempt)
                    continue
                return rc, out.decode(errors='replace'), err_s
            except subprocess.TimeoutExpired:
                self._killpg(p)
                self._close_pipes(p)
                self._reap_remote(alias, tag)
                return -9, '', f'timeout after {timeout}s'

    def pipe(self, src_argv, dst_argv, bps, timeout, src_input=None, dst_input_prefix=None, env=None):
        """Stream src stdout -> dst stdin with optional bps cap; kills both process groups and reaps remotes on abort."""
        t0, n = time.time(), 0
        w_src, s_alias, s_tag = self._prepare_ssh(src_argv, timeout)
        w_dst, d_alias, d_tag = self._prepare_ssh(dst_argv, timeout)
        try:
            src = self._spawn(w_src, subprocess.PIPE if src_input else subprocess.DEVNULL, env=env)
            dst = self._spawn(w_dst, subprocess.PIPE)
        except OSError as e:
            return -1, 0, 0.0, repr(e)[:300]
        if src_input:
            threading.Thread(target=lambda: (src.stdin.write(src_input.encode()), src.stdin.close()), daemon=True).start()
        err = ''
        prog, stalled, fin = [time.time()], [], threading.Event()

        def watchdog():                  # Abort hung SSH pipes that stop making byte progress
            while not fin.wait(min(10.0, max(0.2, self.stall_s / 3 if self.stall_s else 10.0))):
                if self.stall_s and time.time() - prog[0] > self.stall_s:
                    stalled.append(time.time() - prog[0])
                    self._killpg(src); self._killpg(dst)
                    return
        threading.Thread(target=watchdog, daemon=True).start()
        try:
            if dst_input_prefix:
                dst.stdin.write(dst_input_prefix.encode())
            while True:
                if time.time() - t0 > timeout:
                    err = f'timeout after {timeout}s'
                    break
                b = src.stdout.read1(1 << 18) if hasattr(src.stdout, 'read1') else src.stdout.read(1 << 18)
                if not b:
                    break
                dst.stdin.write(b)
                n += len(b)
                prog[0] = time.time()
                if bps and bps > 0:              # Token bucket: keep cumulative bytes <= bps * elapsed
                    lag = n / bps - (time.time() - t0)
                    if lag > 0:
                        time.sleep(min(lag, 5.0))
        except (BrokenPipeError, OSError) as e:
            err = err or repr(e)[:200]
        finally:
            fin.set()
            try:
                dst.stdin.close()
            except OSError:
                pass
        need_remote_reap = bool(stalled) or ('timeout' in (err or ''))
        if stalled:
            err = f'stall: no progress for {stalled[0]:.0f}s ({n} B transferred); aborted for retry'
        if err:
            self._killpg(src); self._killpg(dst)
            try:
                src.wait(timeout=10); dst.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        else:
            try:
                # Source finished; destination unpack/flush should not hang beyond stall_s
                rd = dst.wait(timeout=max(60, min(timeout - (time.time() - t0), self.stall_s or float('inf'))))
                rs = src.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self._killpg(src); self._killpg(dst)
                need_remote_reap = True
                rd = rs = -9
                err = err or 'timeout waiting for ssh to exit'
            if not err and (rs or rd):
                err = f'rc src={rs} dst={rd}: {src.stderr.read().decode(errors="replace")[-300:]} | {dst.stderr.read().decode(errors="replace")[-300:]}'
        if need_remote_reap:
            self._reap_remote(s_alias, s_tag)
            self._reap_remote(d_alias, d_tag)
        for f in (src.stdout, src.stderr, dst.stdout, dst.stderr):
            try:
                f.close()
            except OSError:
                pass
        return (0 if not err else 1), n, time.time() - t0, err

    def direct(self, argv, timeout, input=None):
        """Run a bypass transfer on a client host, monitoring 'XKP <n>' progress on stderr.
        Aborts and reaps on stall_s without progress or total timeout. Returns dict(rc, bytes, secs, err, stalled, timeout, ps)."""
        t0 = time.time()
        w_argv, alias, rtag = self._prepare_ssh(argv, timeout)
        try:
            p = self._spawn(w_argv, subprocess.PIPE if input is not None else subprocess.DEVNULL)
        except OSError as e:
            return dict(rc=-1, bytes=0, secs=0.0, err=repr(e)[:300], stalled=0.0, timeout=False, ps=None)
        if input is not None:
            def _feed():
                try:
                    p.stdin.write(input.encode() if isinstance(input, str) else input)
                    p.stdin.close()
                except OSError:
                    pass
            threading.Thread(target=_feed, daemon=True).start()
        st = dict(n=0, t=time.time(), end=None, ps=None)
        tail = []

        def reader():
            for raw in iter(p.stderr.readline, b''):
                line = raw.decode(errors='replace').rstrip('\r\n')
                if line.startswith('XKP '):
                    parts = line.split()
                    try:
                        v = int(parts[1])
                    except (IndexError, ValueError):
                        continue
                    if v > st['n']:
                        st['n'], st['t'] = v, time.time()
                    if 'END' in parts[2:]:
                        st['end'] = time.time()
                elif line.startswith('XKD_PS '):
                    st['ps'] = [int(x) for x in line.split()[1:] if x.lstrip('-').isdigit()]
                else:
                    tail.append(line)
                    del tail[:-40]
        th = threading.Thread(target=reader, daemon=True)
        th.start()
        threading.Thread(target=lambda: p.stdout.read(), daemon=True).start()   # Drain stdout to prevent blocking
        stalled, tmo = 0.0, False
        step = min(1.0, max(0.05, (self.stall_s or 10.0) / 10))
        while p.poll() is None:
            time.sleep(step)
            now = time.time()
            if now - t0 > timeout:
                tmo = True
                break
            if st['end'] is not None:                # Payload finished; cap remote finalization wait to max(60, stall_s)
                if now - st['end'] > max(60.0, self.stall_s or 0.0):
                    stalled = now - st['t']
                    break
            elif self.stall_s and now - st['t'] > self.stall_s:
                stalled = now - st['t']
                break
        if p.poll() is None:
            self._killpg(p)
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        if stalled or tmo:
            self._reap_remote(alias, rtag)
        th.join(timeout=5)
        for f in (p.stdout, p.stderr):
            try:
                f.close()
            except OSError:
                pass
        err = '\n'.join(tail)[-800:]
        if stalled:
            err = f'stall: no progress for {stalled:.0f}s ({st["n"]} B transferred); aborted | {err[-300:]}'
        elif tmo:
            err = f'timeout after {timeout}s | {err[-300:]}'
        rc = p.returncode if p.returncode is not None else -9
        return dict(rc=rc if not (stalled or tmo) else (rc or -9), bytes=st['n'], secs=time.time() - t0, err=err,
                    stalled=stalled, timeout=tmo, ps=st['ps'])
