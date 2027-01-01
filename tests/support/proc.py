"""A made-up /proc."""
import os
from pathlib import Path

HZ = os.sysconf('SC_CLK_TCK')


def write_process(proc, pid, *, comm='python3', state='R', ppid=1, pgrp=None, sid=None, utime_ticks=0, stime_ticks=0, start_ticks=100, wchan='0', cmdline='', environ=b''):
    """Describe a process as Linux does, and return its directory."""
    folder = Path(proc, str(pid))
    folder.mkdir(parents=True, exist_ok=True)
    stat = [state, ppid, pid if pgrp is None else pgrp, pid if sid is None else sid, *[0] * 7, utime_ticks, stime_ticks, *[0] * 6, start_ticks, 0, 0]
    (folder / 'stat').write_text(f"{pid} ({comm}) {' '.join(map(str, stat))}\n")
    (folder / 'wchan').write_text(wchan + '\n')
    (folder / 'cmdline').write_bytes(cmdline.replace(' ', '\0').encode() + b'\0' * bool(cmdline))
    (folder / 'environ').write_bytes(environ)
    return str(folder)


class Machine:
    """The /proc in `folder` is that of a machine which has been running for ten days."""

    def __init__(self, folder):
        self.proc, self.began, self.up = str(folder), 10 * 86400.0, 10 * 86400.0
        Path(folder).mkdir(parents=True, exist_ok=True)
        self.wait(0)

    def wait(self, seconds):
        self.up += seconds
        Path(self.proc, 'uptime').write_text(f'{self.up} 0.0\n')

    def process(self, pid, cmdline='', *, days=2.0, cores=0.0, cpu_s=None, **more):
        """One that started `days` before the test. It has used `cores` on average until then, or `cpu_s` seconds in all."""
        used = days * 86400 * cores if cpu_s is None else cpu_s
        return write_process(self.proc, pid, cmdline=cmdline, start_ticks=int((self.began - days * 86400) * HZ), utime_ticks=int(used * HZ), **more)
