"""Commands that run on another node over SSH."""
import base64
import os
import shutil
import signal
import subprocess
import sys
import time
import unittest

from support.home import new_folder

from x_sched.kernel import relay_commands, relay_runner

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


class RemoteCommandTests(unittest.TestCase):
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

        td = new_folder(self)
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
        td = new_folder(self)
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


class LocalCommandTests(unittest.TestCase):
    def test_runner_spawn_includes_local_bin_on_path_for_local_cmd(self):
        r = relay_runner.Runner()
        p = r._spawn(['bash', '-c', 'printf "%s" "$PATH"'], stdin=None, env={'PATH': '/usr/bin:/bin'})
        out, _ = p.communicate(timeout=10)
        local_bin = os.path.expanduser('~/.local/bin')
        self.assertIn(local_bin, out.decode().split(os.pathsep))
