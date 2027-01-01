#!/usr/bin/env python3
"""Run the checks of CI, several at the same time. It takes about a minute.

    python scripts/check.py                     everything
    python scripts/check.py solver hub_http     only the tests in tests/test_solver.py and tests/test_hub_http.py
    python scripts/check.py page.PageTests      only the tests of one class

Whatever fails is shown with its output, and then the exit code is 1."""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from support.cluster import ClusterCase
from support.processes import end_processes_of

CHECKS = {
    "compile": ["-m", "compileall", "-q", "x_sched", "tests", "scripts"],
    "agent.py": ["scripts/build_agent.py", "--check"],
    "private data": ["scripts/scan_hygiene.py", "."],
    "names": ["-m", "ruff", "check", "--quiet"],
}
TIMEOUT_S = 600
RUNNING: list[subprocess.Popen] = []


def groups_of_tests(names: list[str]) -> list[str]:
    """What goes into a process of its own, the slow ones first: each test that starts a whole cluster, and all others class by class."""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromNames([f"test_{name.removeprefix('test_')}" for name in names]) if names else loader.discover(str(ROOT / "tests"))
    slow, classes, waiting = [], {}, [suite]
    while waiting:
        test = waiting.pop()
        if isinstance(test, unittest.TestSuite):
            waiting.extend(test)
        elif isinstance(test, ClusterCase):
            slow.append(test.id())
        elif type(test).__module__ == "unittest.loader":        # the module cannot be imported, and running it says why
            slow.append(test.id().rpartition(".")[2])
        else:
            name = f"{type(test).__module__}.{type(test).__qualname__}"
            classes[name] = classes.get(name, 0) + 1
    return sorted(slow) + sorted(classes, key=classes.get, reverse=True)


def run(args: list[str], folder: str) -> tuple[int, str, float]:
    """Run Python with the home directory in this folder: (exit code, what it prints, seconds). It must not leave a process behind."""
    begin, tmp = time.monotonic(), tempfile.mkdtemp(dir=folder)
    env = {**os.environ, "HOME": f"{folder}/home", "TMPDIR": tmp, "PYTHONPATH": f"{ROOT}{os.pathsep}{ROOT / 'tests'}"}
    with subprocess.Popen([sys.executable, "-W", "ignore::ResourceWarning", *args], cwd=ROOT, env=env, text=True, errors="replace",
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        RUNNING.append(process)
        try:
            said = process.communicate(timeout=TIMEOUT_S)[0]
        except subprocess.TimeoutExpired:
            process.kill()
            said = f"{process.communicate()[0]}\nIt did not end within {TIMEOUT_S} s"
    if left := end_processes_of(tmp, wait_s=20):
        said = "\n".join([said, "These processes were still there:", *left])
    return process.returncode or bool(left), said, time.monotonic() - begin


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tests", nargs="*", help="names of test modules or classes, without `test_`")
    parser.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 2), help="how many processes run at the same time (default: %(default)s)")
    args = parser.parse_args(argv)
    checks = {} if args.tests else dict(CHECKS)
    if importlib.util.find_spec("ruff") is None and checks.pop("names", None):
        print("names         left out: `python -m pip install ruff` adds it")
    failed, ran, skipped, begin = [], 0, 0, time.monotonic()
    with tempfile.TemporaryDirectory(prefix="xs-", ignore_cleanup_errors=True) as folder, concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        os.mkdir(f"{folder}/home")
        for what in groups_of_tests(args.tests):
            checks[what] = ["-m", "unittest", what]
        running = {pool.submit(run, command, folder): what for what, command in checks.items()}
        try:
            for future in concurrent.futures.as_completed(running):
                what, (code, said, seconds) = running[future], future.result()
                if code:
                    failed.append(what)
                    print(f"\n{'=' * 20} {what}\n{said.strip()}\n", flush=True)
                if what in CHECKS:
                    print(f"{what:13} {'failed' if code else 'ok'}, {seconds:.0f} s", flush=True)
                ran += sum(map(int, re.findall(r"^Ran (\d+) test", said, re.M)))
                skipped += sum(map(int, re.findall(r"^(?:OK|FAILED) \(.*?skipped=(\d+)", said, re.M)))
        except KeyboardInterrupt:
            pool.shutdown(wait=False, cancel_futures=True)
            for process in RUNNING:
                process.kill()
            end_processes_of(folder)
            return 130
        if left := sorted(p.name for p in Path(folder, "home", ".xkernel").glob("*")):
            failed.append("~/.xkernel")
            print(f"The tests wrote into ~/.xkernel: {', '.join(left)}. See setUpModule in tests/support/home.py")
    print(f"{'tests':13} {ran} ran, {skipped} of them were skipped, {time.monotonic() - begin:.0f} s")
    print(f"\n{len(failed)} failed: {', '.join(sorted(failed))}" if failed else "\nAll is well.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
