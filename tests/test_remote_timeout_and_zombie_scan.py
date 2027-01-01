"""Remote command timeout and zombie-process scan regression tests:
1) relay/Runner remote-side timeout (-k 30) + remote process-group cleanup on local timeout/stall.
2) agent scan_d_zombies: >24h high-CPU (>30%) orphan Python detection (reparented to 1/systemd or sshd gone, excluding active jobs & daemon whitelist).
3) agent scan_d_zombies: C++ mangled wchan (_ZN...) and uid=0 container platform supervisord filtering.
"""
from __future__ import annotations

import base64
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
XK_DIR = os.path.dirname(TESTS_DIR)
if not os.path.isfile(os.path.join(XK_DIR, "agent.py")):
    # Running inside standalone x-sched repo (tests/ -> x_sched/kernel/)
    XK_DIR = os.path.join(XK_DIR, "x_sched", "kernel")

from x_sched.kernel import agent as A, relay_commands, relay_runner


FAKE_SSH_SH = r"""#!/bin/bash
while [ $# -gt 0 ]; do
  case "$1" in
    -i|-o|-p|-J|-l|-F) shift 2;;
    -*) shift;;
    *) break;;
  esac
done
host="$1"; shift
echo "$host" >> "$FAKE_SSH_CALLS"
# Run "remote" command in a separate session so local _killpg(ssh) cannot kill it directly —
# faithfully reproducing real sshd where only remote timeout / _reap_remote cleans up the remote group!
python3 -c '
import os, subprocess, sys
p = subprocess.Popen(["/bin/sh", "-c", sys.argv[1]], start_new_session=True)
sys.exit(p.wait())
' "$*"
"""


def _write_proc(
    proc_root: str,
    pid: int,
    *,
    comm: str = "python3",
    state: str = "R",
    ppid: int = 1,
    pgrp: int | None = None,
    sid: int | None = None,
    utime_ticks: int = 0,
    stime_ticks: int = 0,
    start_ticks: int = 100,
    wchan: str = "0",
    cmdline: str = "",
    environ: bytes = b"",
) -> str:
    pdir = os.path.join(proc_root, str(pid))
    os.makedirs(pdir, exist_ok=True)
    pg = pid if pgrp is None else pgrp
    s = pid if sid is None else sid
    # fields after (comm): 0:state, 1:ppid, 2:pgrp, 3:sid, 4..10:zeros(7), 11:utime, 12:stime, 13..18:zeros(6), 19:starttime
    fields = (
        [state, str(ppid), str(pg), str(s)]
        + ["0"] * 7
        + [str(utime_ticks), str(stime_ticks)]
        + ["0"] * 6
        + [str(start_ticks), "0", "0"]
    )
    with open(os.path.join(pdir, "stat"), "w", encoding="utf-8") as fh:
        fh.write(f"{pid} ({comm}) {' '.join(fields)}\n")
    with open(os.path.join(pdir, "wchan"), "w", encoding="utf-8") as fh:
        fh.write(wchan + "\n")
    if cmdline:
        with open(os.path.join(pdir, "cmdline"), "wb") as fh:
            fh.write(cmdline.replace(" ", "\x00").encode("utf-8") + b"\x00")
    if environ:
        with open(os.path.join(pdir, "environ"), "wb") as fh:
            fh.write(environ)
    return pdir


class RemoteTimeoutAndZombieScanTests(unittest.TestCase):
    def test_login_shells(self) -> None:
        """The login shell of a node may be csh, which accepts no line breaks in quotes."""
        for shell in filter(None, map(shutil.which, ("sh", "bash", "zsh", "csh", "tcsh", "fish"))):
            for cmd, stdin, said in (("bash -s", "echo \"it's $((1 + 1))\"\nexit 3\n", (3, "it's 2\n")),
                                     ("cat; printf '%s\\n' \"$XK_RTOK\" '$HOME!'", "in\n", (0, "in\nxkr-1\n$HOME!\n"))):
                r = subprocess.run([shell, "-c", relay_commands.remote_wrap_cmd(cmd, 20, "xkr-1")], input=stdin, capture_output=True, text=True, timeout=30)
                self.assertEqual((r.returncode, r.stdout), said, (shell, r.stderr))

    @unittest.skipUnless(sys.platform.startswith("linux"), "remote wrapper requires Linux ulimit -v")
    def test_remote_wrap_cmd_and_runner_timeout_reaps_detached_child(self) -> None:
        wrapped = relay_commands.remote_wrap_cmd("bash -s", 120, "xkr-abc123")
        self.assertNotIn("\n", wrapped)
        decoded = base64.b64decode(wrapped.split()[-1]).decode()
        self.assertIn("timeout --kill-after=30 125", decoded)
        self.assertIn("xkr-abc123", decoded)

        with tempfile.TemporaryDirectory() as td:
            bindir = os.path.join(td, "bin")
            os.makedirs(bindir)
            ssh_bin = os.path.join(bindir, "ssh")
            with open(ssh_bin, "w", encoding="utf-8") as fh:
                fh.write(FAKE_SSH_SH)
            os.chmod(ssh_bin, 0o755)
            calls_log = os.path.join(td, "calls.log")
            pid_file = os.path.join(td, "orphan_child.pid")

            env = dict(os.environ, PATH=bindir + os.pathsep + os.environ.get("PATH", ""), FAKE_SSH_CALLS=calls_log)
            runner = relay_runner.Runner()
            runner.ssh_pace_s = 0.0

            # 1) Normal ssh stdin/stdout preserved cleanly without wrapper noise
            rc, out, err = runner.run(runner.argv("node-a"), input="printf 'CLEAN_OUT\\n'\n", timeout=10, env=env)
            self.assertEqual((rc, out), (0, "CLEAN_OUT\n"), msg=err)

            # 2) Simulate ssh transport keeping a detached background python child running past local timeout:
            #    _reap_remote must reap the tagged child process via fake ssh!
            old_path = os.environ.get("PATH", "")
            old_calls = os.environ.get("FAKE_SSH_CALLS")
            os.environ["PATH"] = env["PATH"]
            os.environ["FAKE_SSH_CALLS"] = calls_log
            child_pid = None
            try:
                script = (
                    f'sh -c \'echo $$ > {pid_file!r}; exec sleep 60\' "$XK_RTOK" </dev/null >/dev/null 2>&1 &\n'
                    'sleep 60\n'
                )
                rc2, _, err2 = runner.run(runner.argv("node-a"), input=script, timeout=1.5)
                self.assertEqual(rc2, -9)
                self.assertIn("timeout", err2)
                self.assertTrue(os.path.exists(pid_file), "child python should have started and written pid")
                with open(pid_file, encoding="utf-8") as _pf:
                    child_pid = int(_pf.read().strip())
                # Wait briefly and verify child_pid is gone (reaped by _reap_remote)
                alive = True
                for _ in range(15):
                    try:
                        os.kill(child_pid, 0)
                    except ProcessLookupError:
                        alive = False
                        break
                    time.sleep(0.1)
                self.assertFalse(alive, f"remote child pid {child_pid} must be killed by _reap_remote")
            finally:
                if child_pid:
                    try:
                        os.kill(child_pid, signal.SIGKILL)
                    except OSError:
                        pass
                os.environ["PATH"] = old_path
                if old_calls is None:
                    os.environ.pop("FAKE_SSH_CALLS", None)
                else:
                    os.environ["FAKE_SSH_CALLS"] = old_calls

    @unittest.skipUnless(sys.platform.startswith("linux"), "remote wrapper requires Linux ulimit -v")
    def test_runner_pipe_binary_stream_uncorrupted_with_remote_wrap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bindir = os.path.join(td, "bin")
            src_d = os.path.join(td, "src")
            dst_d = os.path.join(td, "dst")
            os.makedirs(bindir); os.makedirs(src_d); os.makedirs(dst_d)
            ssh_bin = os.path.join(bindir, "ssh")
            with open(ssh_bin, "w", encoding="utf-8") as fh:
                fh.write(FAKE_SSH_SH)
            os.chmod(ssh_bin, 0o755)
            calls_log = os.path.join(td, "calls.log")
            payload = os.urandom(65536)
            with open(os.path.join(src_d, "sample.bin"), "wb") as fh:
                fh.write(payload)

            old_path = os.environ.get("PATH", "")
            old_calls = os.environ.get("FAKE_SSH_CALLS")
            os.environ["PATH"] = bindir + os.pathsep + old_path
            os.environ["FAKE_SSH_CALLS"] = calls_log
            try:
                runner = relay_runner.Runner()
                runner.ssh_pace_s = 0.0
                rc, n, _, err = runner.pipe(
                    runner.argv("node-a", f"cd {src_d!r} && tar -cf - sample.bin"),
                    runner.argv("node-b", f"cd {dst_d!r} && tar -xf -"),
                    0,
                    30,
                )
                self.assertEqual(rc, 0, msg=err)
                self.assertGreater(n, 65536)
                with open(os.path.join(dst_d, "sample.bin"), "rb") as fh:
                    self.assertEqual(fh.read(), payload)
            finally:
                os.environ["PATH"] = old_path
                if old_calls is None:
                    os.environ.pop("FAKE_SSH_CALLS", None)
                else:
                    os.environ["FAKE_SSH_CALLS"] = old_calls

    def test_orphan_high_cpu_python_and_exclusions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hz = int(os.sysconf("SC_CLK_TCK") or 100)
            uptime_s = 15 * 86400.0
            with open(os.path.join(td, "uptime"), "w", encoding="utf-8") as fh:
                fh.write(f"{uptime_s} 0.0\n")

            age_2d_start = int((uptime_s - 2 * 86400) * hz)
            cpu_75pct_ticks = int(2 * 86400 * 0.75 * hz)

            # 1001: Orphan python3 (ppid=1, R state, 75% CPU, 48h) -> CAUGHT
            _write_proc(
                td, 1001, comm="python3", state="R", ppid=1,
                utime_ticks=cpu_75pct_ticks // 2, stime_ticks=cpu_75pct_ticks // 2,
                start_ticks=age_2d_start, wchan="rpc_wait_bit_killable",
                cmdline="python3 - /work/xk_work/probe.npz",
            )
            # 500 -> 1002: Orphan python3 reparented to systemd --user (comm=systemd, 65% CPU, 48h) -> CAUGHT
            _write_proc(td, 500, comm="systemd", state="S", ppid=1, start_ticks=100)
            _write_proc(
                td, 1002, comm="python3.11", state="R", ppid=500,
                utime_ticks=int(2 * 86400 * 0.65 * hz), stime_ticks=0,
                start_ticks=age_2d_start, cmdline="python3.11 measure_orphan.py",
            )
            # 600 (sshd) -> 601 (bash) -> 1003 (python3, 80% CPU, 48h) -> IGNORED (live sshd ancestor)
            _write_proc(td, 600, comm="sshd", state="S", ppid=1, start_ticks=100)
            _write_proc(td, 601, comm="bash", state="S", ppid=600, start_ticks=100)
            _write_proc(
                td, 1003, comm="python3", state="R", ppid=601,
                utime_ticks=int(2 * 86400 * 0.80 * hz), start_ticks=age_2d_start,
                cmdline="python3 interactive_analysis.py",
            )
            # 1004: Whitelisted mem_guard.py -> IGNORED
            _write_proc(
                td, 1004, comm="python3", state="S", ppid=1,
                utime_ticks=int(2 * 86400 * 0.45 * hz), start_ticks=age_2d_start,
                cmdline="python3 /opt/xsched/mem_guard.py",
            )
            # 1005: Active job in jmap -> IGNORED
            _write_proc(
                td, 1005, comm="python3", state="R", ppid=1, pgrp=700,
                utime_ticks=int(2 * 86400 * 0.90 * hz), start_ticks=age_2d_start,
                cmdline="python3 train.py",
            )
            # 1006: Detached worker carrying live XK_ATTEMPT -> IGNORED
            _write_proc(
                td, 1006, comm="python3", state="R", ppid=1,
                utime_ticks=int(2 * 86400 * 0.90 * hz), start_ticks=age_2d_start,
                cmdline="python3 vllm_worker.py",
                environ=b"PATH=/usr/bin\x00XK_ATTEMPT=att-live-1\x00",
            )
            # 1007: Low CPU (5%) orphan python -> IGNORED
            _write_proc(
                td, 1007, comm="python3", state="S", ppid=1,
                utime_ticks=int(2 * 86400 * 0.05 * hz), start_ticks=age_2d_start,
                cmdline="python3 idle_script.py",
            )

            ag = A.Agent.__new__(A.Agent)
            ag.cfg = {"d_zombie_min_age_s": 86400.0}
            ag.jobs = {"att-live-1": {"pid": 700, "name": "train-job", "line": "vision"}}
            ag.waiting = {}

            zs = ag.scan_d_zombies({700: ("train-job", "vision")}, proc=td, uid=os.getuid(), agent_pid=999999)
            by_pid = {z["pid"]: z for z in zs}
            self.assertEqual(sorted(by_pid), [1001, 1002])
            self.assertEqual(by_pid[1001]["kind"], "orphan_py")
            self.assertAlmostEqual(by_pid[1001]["cpu_pct"], 75.0, places=0)
            self.assertEqual(by_pid[1002]["kind"], "orphan_py")

            try:
                import compute_watch as CW
            except ImportError:
                CW = None
            if CW is not None:
                alerts = CW.judge_d_zombies({"node-a": {"stale": False, "d_zombies": zs}})
                self.assertEqual(len(alerts), 1)
                self.assertEqual(alerts[0]["event_type"], "orphan_py_24h:node-a")
                self.assertEqual(CW.alert_route(alerts[0]), "commander")
                self.assertIn("1001", alerts[0]["text"])
                self.assertIn("1002", alerts[0]["text"])

    def test_windowed_cpu_catches_late_spinner_and_clears_cooled_orphan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hz = int(os.sysconf("SC_CLK_TCK") or 100)
            t0 = 10 * 86400.0
            start_ticks = int((t0 - 2 * 86400) * hz)  # 48h old
            ag = A.Agent.__new__(A.Agent)
            ag.cfg = {"d_zombie_min_age_s": 86400.0}

            # Scan 1: slept 48h (avg CPU ~1%) -> not flagged yet
            with open(os.path.join(td, "uptime"), "w", encoding="utf-8") as fh:
                fh.write(f"{t0} 0.0\n")
            _write_proc(td, 2001, comm="python3", state="R", ppid=1, utime_ticks=int(1800 * hz), start_ticks=start_ticks, cmdline="python3 late_spin.py")
            self.assertEqual(ag.scan_d_zombies({}, proc=td, uid=os.getuid(), agent_pid=999999), [])

            # Scan 2 (+60s): burned 50s CPU in 60s (83% recent, avg still ~1%) -> hot=1
            with open(os.path.join(td, "uptime"), "w", encoding="utf-8") as fh:
                fh.write(f"{t0 + 60} 0.0\n")
            _write_proc(td, 2001, comm="python3", state="R", ppid=1, utime_ticks=int(1850 * hz), start_ticks=start_ticks, cmdline="python3 late_spin.py")
            self.assertEqual(ag.scan_d_zombies({}, proc=td, uid=os.getuid(), agent_pid=999999), [])

            # Scan 3 (+120s): burned another 50s CPU in 60s (83% sustained across 2 scans) -> CAUGHT!
            with open(os.path.join(td, "uptime"), "w", encoding="utf-8") as fh:
                fh.write(f"{t0 + 120} 0.0\n")
            _write_proc(td, 2001, comm="python3", state="R", ppid=1, utime_ticks=int(1900 * hz), start_ticks=start_ticks, cmdline="python3 late_spin.py")
            zs = ag.scan_d_zombies({}, proc=td, uid=os.getuid(), agent_pid=999999)
            self.assertEqual([z["pid"] for z in zs], [2001])

            # Scan 4 (+180s): 0s CPU burned in last 60s -> cleared!
            with open(os.path.join(td, "uptime"), "w", encoding="utf-8") as fh:
                fh.write(f"{t0 + 180} 0.0\n")
            _write_proc(td, 2001, comm="python3", state="S", ppid=1, utime_ticks=int(1900 * hz), start_ticks=start_ticks, cmdline="python3 late_spin.py")
            self.assertEqual(ag.scan_d_zombies({}, proc=td, uid=os.getuid(), agent_pid=999999), [])

    def test_zn_wchan_and_uid0_container_supervisord_filtered(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hz = int(os.sysconf("SC_CLK_TCK") or 100)
            uptime_s = 10 * 86400.0
            with open(os.path.join(td, "uptime"), "w", encoding="utf-8") as fh:
                fh.write(f"{uptime_s} 0.0\n")
            old_start = int(2 * 86400 * hz)

            # 1) C++ mangled wchan (_ZN...) in D state -> IGNORED even under job tree
            _write_proc(td, 300, comm="bash", state="S", ppid=50, start_ticks=old_start)
            _write_proc(td, 301, comm="service_worker", state="D", ppid=300, start_ticks=old_start, wchan="_ZN6ThCond12internalWaitEv")

            # 2) Platform supervisord child in uid=0 container (not under agent_pid=50 or job 300) -> IGNORED
            _write_proc(td, 10, comm="supervisord", state="S", ppid=1, start_ticks=100)
            _write_proc(td, 200, comm="plat_daemon", state="D", ppid=10, start_ticks=old_start, wchan="rpc_wait_bit_killable")
            _write_proc(
                td, 201, comm="python3", state="R", ppid=10,
                utime_ticks=int(8 * 86400 * 0.80 * hz), start_ticks=old_start,
                cmdline="python3 /opt/platform/monitor.py",
            )

            # 3) Real D-state child under job 300 -> CAUGHT
            _write_proc(td, 302, comm="python3", state="D", ppid=300, start_ticks=old_start, wchan="rpc_wait_bit_killable")

            # 4) Real orphaned relay python with XK_RTOK in environ -> CAUGHT even in uid=0 container
            _write_proc(
                td, 303, comm="python3", state="R", ppid=1,
                utime_ticks=int(8 * 86400 * 0.70 * hz), start_ticks=old_start,
                cmdline="python3 - /work/measure.npz",
                environ=b"XK_RTOK=xkr-112233\x00",
            )

            # Note: on non-root test runner os.stat(pdir).st_uid == os.getuid(); verify _ZN filter at os.getuid(),
            # and patch os.stat uid=0 to verify uid=0 container scoping!
            ag = A.Agent.__new__(A.Agent)
            ag.cfg = {"d_zombie_min_age_s": 86400.0}
            zs_nonroot = ag.scan_d_zombies({300: ("sm-job", "sm")}, proc=td, uid=os.getuid(), agent_pid=50)
            self.assertNotIn(301, [z["pid"] for z in zs_nonroot], "_ZN wchan must never be reported as D-state")

            orig_stat = os.stat
            from unittest import mock

            class _RootStat:
                def __init__(self, st):
                    self._st = st
                    self.st_uid = 0

                def __getattr__(self, name):
                    return getattr(self._st, name)

            def _fake_stat(p, *a, **kw):
                st = orig_stat(p, *a, **kw)
                if str(p).startswith(td):
                    return _RootStat(st)
                return st

            ag2 = A.Agent.__new__(A.Agent)
            ag2.cfg = {"d_zombie_min_age_s": 86400.0, "d_zombie_min_samples": 1, "d_zombie_min_span_s": 0.0}
            with mock.patch("x_sched.kernel.agent.os.stat", side_effect=_fake_stat):
                zs_uid0 = ag2.scan_d_zombies({300: ("sm-job", "sm")}, proc=td, uid=0, agent_pid=50)
            self.assertEqual(sorted(z["pid"] for z in zs_uid0), [302, 303])

    def test_async_scan_timeout_single_flight_and_d_sibling_thread_guard(self) -> None:
        import threading

        # 1) Sibling thread in D state under /proc/<pid>/task/<tid>/stat skips cmdline/environ reads
        with tempfile.TemporaryDirectory() as td:
            hz = int(os.sysconf("SC_CLK_TCK") or 100)
            uptime_s = 5 * 86400.0
            with open(os.path.join(td, "uptime"), "w", encoding="utf-8") as fh:
                fh.write(f"{uptime_s} 0.0\n")
            start_t = int(1 * 86400 * hz)
            pdir = _write_proc(
                td, 4001, comm="python3", state="R", ppid=1,
                utime_ticks=int(4 * 86400 * 0.60 * hz), start_ticks=start_t,
                cmdline="python3 /opt/xsched/mem_guard.py",
            )
            # Add a sibling thread 4002 in state 'D' -> has_d_thread(4001) must skip reading cmdline!
            tdir = os.path.join(pdir, "task", "4002")
            os.makedirs(tdir)
            tfields = ["D", "1", "4001", "4001"] + ["0"] * 15 + [str(start_t), "0", "0"]
            with open(os.path.join(tdir, "stat"), "w", encoding="utf-8") as fh:
                fh.write(f"4002 (python3) {' '.join(tfields)}\n")

            ag = A.Agent.__new__(A.Agent)
            ag.cfg = {"d_zombie_min_age_s": 86400.0}
            zs = ag.scan_d_zombies({}, proc=td, uid=os.getuid(), agent_pid=999999)
            self.assertEqual(len(zs), 1)
            self.assertEqual(zs[0]["cmd"], "", "cmdline must not be opened when a sibling thread is in D state")

        # 2) run_d_zombie_scan enforces timeout, preserves last good result, and stays single-flight
        ag_t = A.Agent.__new__(A.Agent)
        ag_t.cfg = {"d_zombie_scan_timeout_s": 0.12}
        ag_t.d_zombies = [{"pid": 888, "kind": "d_state"}]
        ag_t.outbox = []
        events = []
        ag_t.emit = lambda ev, **kw: events.append((ev, kw))

        release = threading.Event()
        calls = []

        def _hung_scan(_jmap):
            calls.append(1)
            release.wait(5.0)
            return [{"pid": 999, "kind": "orphan_py"}]

        t0 = time.monotonic()
        r1 = ag_t.run_d_zombie_scan({}, scan_fn=_hung_scan)
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertEqual(r1, [{"pid": 888, "kind": "d_state"}])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][0], "d_zombie_scan_stalled")

        # Second tick while previous thread is still blocked: returns immediately without spawning a 2nd thread or re-alerting
        r2 = ag_t.run_d_zombie_scan({}, scan_fn=_hung_scan)
        self.assertEqual(r2, [{"pid": 888, "kind": "d_state"}])
        self.assertEqual(len(calls), 1, "must not spawn duplicate stuck scan threads")
        self.assertEqual(len(events), 1, "must edge-trigger stall alert once")

        release.set()
        ag_t._dz_thread.join(timeout=2.0)
        self.assertEqual(ag_t.d_zombies, [{"pid": 999, "kind": "orphan_py"}])


if __name__ == "__main__":
    unittest.main()
