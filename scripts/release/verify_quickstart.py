"""Run the advertised CLI, live dashboard and MCP steps against an installed distribution."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def ports():
    with socket.socket() as hub, socket.socket() as panel:
        for sock in (hub, panel):
            sock.bind(("127.0.0.1", 0))
        return str(hub.getsockname()[1]), str(panel.getsockname()[1])


def verify(root, cli, browser):
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "LC_ALL", "TMPDIR")}
    env.update(HOME=str(root), CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1",
               XK_STATE_DIR=str(root / ".xkernel"))
    env["PATH"] = str(Path(cli).parent) + os.pathsep + env["PATH"]

    def run(*args, data=None):
        proc = subprocess.run([cli, *args], cwd=root, env=env, input=data, text=True,
                              stdout=subprocess.PIPE, timeout=120)
        if proc.returncode:
            raise RuntimeError(f"{args} failed ({proc.returncode}): {proc.stdout[:1500]}")
        return proc.stdout

    def rpc(tool, **kwargs):
        req = dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(name=tool, arguments=kwargs))
        result = json.loads(run("mcp", data=json.dumps(req) + "\n"))["result"]
        obj = json.loads(result["content"][0]["text"])
        assert not result["isError"], obj
        return obj

    print(run("--version").strip(), flush=True)
    port, panel = ports()
    run("init", "--host", "localbench", "--work", str(root), "--port", port, "--panel-port", panel)
    try:
        run("up", "--local-only", "--wait", "15")
        run("run", "--cpu-only", "--name", "first", "--wait", "--", "echo", "first-ok")
        assert "first-ok" in run("logs", "first")
    finally:
        run("down")
    print("Local CPU first job passed", flush=True)

    port, panel = ports()
    lab = root / "lab"
    url = f"http://127.0.0.1:{panel}"
    printed = root / "demo.log"
    with printed.open("w") as out:
        proc = subprocess.Popen([cli, "demo", "--live", "--dir", str(lab), "--port", port,
                                 "--panel-port", panel, "--no-workload"], cwd=root, env=env, stdout=out)
    env["XK_STATE_DIR"] = str(lab / "state")
    try:
        link = token = ""

        def get(path):
            request = urllib.request.Request(url + path, headers={"Authorization": f"Bearer {token}"})
            with urllib.request.urlopen(request, timeout=5) as response:
                return json.load(response)

        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                if found := re.search(r"Dashboard: (\S+[?]token=(\S+))", printed.read_text()):
                    link, token = found.groups()
                hosts = get("/api/live")["machines"]
                if len(hosts) == 4 and sum(len(h["gpus"]) for h in hosts.values()) == 15:
                    break
            except (OSError, KeyError):
                pass
            time.sleep(.5)
        else:
            raise RuntimeError("Expected 4 demo agents and 15 emulated GPUs")
        assert get("/api/timeline?range=24h")
        print("Four agents, 15 emulated GPUs and timeline passed", flush=True)
        try:
            urllib.request.urlopen(url + "/api/live", timeout=5)
            raise AssertionError("The dashboard answered without a sign-in")
        except urllib.error.HTTPError as error:
            assert error.code == 401, error.code
        print("Dashboard sign-in passed", flush=True)
        if browser:
            from playwright.sync_api import expect, sync_playwright
            with sync_playwright() as pw:
                chrome = pw.chromium.launch(executable_path=browser)
                try:
                    page = chrome.new_page(viewport={"width": 1536, "height": 960})
                    page.goto(link)
                    for label in ("gentle", "greedy", "balanced"):
                        page.goto(url + "/?lang=en")
                        page.locator('[data-v8tab="policy"]').first.click()
                        button = page.locator('[data-rv-m="workstation"][data-rv-mode]').nth(
                            ("gentle", "balanced", "greedy").index(label))
                        previous = get("/api/policy")["policy"]["revision"]
                        button.click()
                        # A preview also returns 200. Reloading on its response aborts
                        # the follow-up write. Wait for the editor to finish the commit
                        # and check an independent read before testing persistence.
                        page.locator("#access-apply").click()
                        page.wait_for_function(
                            "revision => !gn && POLICY?.policy?.revision > revision",
                            arg=previous, timeout=15000)
                        saved = get("/api/policy")["policy"]
                        assert saved["machines"]["workstation"]["mode"] == label, saved["revision"]
                        page.reload()
                        page.locator('[data-v8tab="policy"]').first.click()
                        expect(button).to_have_attribute("aria-pressed", "true", timeout=8000)
                    # People leave the dashboard open for days
                    page.goto(url + "/?lang=en")
                    metrics = page.context.new_cdp_session(page)
                    metrics.send("Performance.enable")
                    def script_seconds():
                        found = metrics.send("Performance.getMetrics")["metrics"]
                        return next(m["value"] for m in found if m["name"] == "ScriptDuration")
                    page.wait_for_timeout(5000)
                    before = script_seconds()
                    page.wait_for_timeout(5000)
                    spent = script_seconds() - before
                    assert spent < 1.5, f"The open dashboard ran scripts for {spent:.1f} of 5 seconds"
                finally:
                    chrome.close()
            print("Three mode changes persisted through reload, and an open page is idle", flush=True)

        run("install-agent", "--claude", "--codex", "--cursor", "--dry-run")
        assert rpc("cluster_status")["running"]
        for state in ("lent", "off", "on"):
            rpc("set_gpu_access", host="gpu-node-a", gpu_index=7, state=state)
            deadline = time.monotonic() + 15
            while True:
                access = get("/api/policy")["policy"]["gpu_access"]["gpu-node-a"]["7"]["state"]
                if access in {"lent": ("lent", "lend"), "off": ("off",), "on": ("on", "use")}[state]:
                    break
                if time.monotonic() > deadline:
                    raise AssertionError((state, access))
                time.sleep(.5)
        rpc("run_job", name="prep", cpu_only=True, cmd="echo prep-ok", workdir=str(root))
        run("run", "--gpu", "4G", "--gpus", "2", "--after", "prep", "--name", "train",
            "--wait", "--", "python", "-c",
            "import os; assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(',')) == 2")
        run("why", "train")
        assert "prep-ok" in str(rpc("job_logs", name="prep"))
        print("MCP, lending, two-GPU dependency and logs passed", flush=True)
        for i in range(24):
            (root / f"seed-{i:02d}.yaml").write_text(f"seed: {i}\n")
        batch = json.loads(run("run", "--json", "--wait", "--name", "sweep", "--gpu", "4G",
                               "--sweep", str(root / "seed-*.yaml"), "--", "python", "-c",
                               "import sys,pathlib; assert pathlib.Path(sys.argv[-1]).read_text().startswith('seed:')"))
        assert batch["count"] == 24 and all(t["ok"] for t in batch["tasks"])
        print("24 sweep jobs completed", flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=35)
        if proc.returncode:
            run("demo", "--live", "--dir", str(lab), "--down")
            raise RuntimeError(f"Demo exited {proc.returncode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", default=shutil.which("x-sched"))
    parser.add_argument("--browser", help="Chrome executable for the click-through acceptance test")
    options = parser.parse_args()
    if not options.cli:
        sys.exit("Install x-sched first")
    with tempfile.TemporaryDirectory(prefix="xs-release-") as folder:
        verify(Path(folder), str(Path(options.cli).absolute()), options.browser)
