"""What tests have started and must not leave behind."""
import contextlib
import os
import signal
import subprocess
import time


def end_processes_of(folder, wait_s=0.0):
    """End each process that has a file of this folder in its command, and return these commands. For `wait_s` they may end on their own."""
    ended, deadline = {}, time.monotonic() + wait_s
    while True:
        listed = subprocess.run(['ps', '-Ao', 'pid=,command='], capture_output=True, text=True, errors='replace').stdout
        found = dict(line.split(maxsplit=1) for line in listed.splitlines() if f'{folder}/' in line)
        if not found:
            return list(ended.values())
        if time.monotonic() >= deadline:
            ended.update(found)
            for pid in found:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(int(pid), signal.SIGKILL)
        time.sleep(0.05)
