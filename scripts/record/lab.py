"""The cluster on the recordings: `x-sched demo --live`, as on a normal busy afternoon."""
import contextlib
import os
import shlex
import subprocess
import tempfile
import time
from pathlib import Path

from x_sched.lab import live

BUSY = ("llama3-8b-lora-s0", "llama3-8b-lora-s1", "llama3-8b-lora-s2", "llama3-8b-lora-s3", "qwen2.5-7b-sft", "vit-b16-in1k-f0", "esm2-650m-cv-f0", "whisper-small-ft-s1",
        "tokenize-c4-shard07", "eval-llama3-after-s0")


class Lab:
    def __init__(self, root, link):
        self.root, self.link, self.url = root, link, link.partition("?")[0]          # the link signs in to the dashboard
        self.work = live.lab_paths(root)["work"]
        # A session of nobody, and a home of its own: the recordings are public
        self.env = {**live.cli_env(root), "HOME": str(root), "XSCHED_SESSION_KEY": "claude:6f1d2c3b-0a4e-4b7f-9c55-2d9e8a7b1c40", "FORCE_COLOR": "1", "COLUMNS": "118"}
        self.env["PATH"] = f"{live.lab_paths(root)['bin']}{os.pathsep}{self.env['PATH']}"
        del self.env["PYTHONPATH"]                                   # the x-sched in that directory needs none, and would warn about it

    def run(self, command):
        """What a command prints."""
        done = subprocess.run(shlex.split(command), env=self.env, cwd=self.work, capture_output=True, text=True, timeout=60)
        return (done.stdout + done.stderr).rstrip()

    def jobs(self):
        return live.job_rows(self.root)


@contextlib.contextmanager
def started(port=18991, panel_port=8800):
    with tempfile.TemporaryDirectory(prefix="xs-record-") as folder:
        root = Path(folder).resolve()
        try:
            done, emulator = live.up(root, port, panel_port, speed=1.0)
            if not done.get("ok"):
                raise RuntimeError(f"The lab did not start: {done.get('error')}")
            lab = Lab(root, done["panel"]["url"])
            for job in live.catalog():
                if job["name"] in BUSY:
                    lab.run("x-sched " + shlex.join(live.run_args(job)))
            deadline = time.monotonic() + 60
            while sum(job["state"] == "running" for job in lab.jobs()) < len(BUSY) - 1 and time.monotonic() < deadline:
                time.sleep(1)
            time.sleep(75)                                           # until there are logs and progress, and the charts have the jobs
            yield lab
            emulator.stop_ev.set()
        finally:
            live.down(root)
