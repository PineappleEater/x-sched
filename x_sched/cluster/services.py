"""What `x-sched up` runs on this computer: the Hub, the dashboard, and the agents of the nodes that are this computer."""
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from ..kernel import job_env
from ..panel import auth as panel_auth
from . import daemons


class Services:
    """`hub`: the section of cluster.json. The files in `state_dir` are there already."""

    def __init__(self, state_dir: Path, hub: dict, hub_url: str, panel_port: int):
        self.state_dir, self.hub, self.hub_url = state_dir, hub, hub_url
        self.keys_dir, self.pids_dir, self.logs_dir = state_dir / "keys", state_dir / "pids", state_dir / "logs"
        self.admin_key = self.keys_dir / "admin.key"
        self.panel_port, self.panel_login = panel_port, bool(hub.get("panel_login", True))
        self.panel_token = panel_auth.login_token((self.keys_dir / "panel.key").read_bytes().strip())
        self.child_env = {**os.environ, "XK_STATE_DIR": str(state_dir), "XK_CLUSTER_CONFIG": str(state_dir / "cluster.json"), "XK_HUB": hub_url,
                          "XK_KEY_FILE": str(self.admin_key)}
        # Hub and dashboard are started with `python -m x_sched...`: make the package importable from a plain checkout too. The agent is a single
        # file and does without. Its jobs inherit its variables, and would import the packages that are installed next to x-sched, not their own.
        # The jobs for Colab do not run here, but the program that sends them does.
        pkg_root = str(Path(__file__).resolve().parents[2])
        inherited = [x for x in self.child_env.get("PYTHONPATH", "").split(os.pathsep) if x and x != pkg_root]
        self.module_env = {**self.child_env, "PYTHONPATH": os.pathsep.join([pkg_root] + inherited)}

    def start_hub(self) -> tuple[dict, frozenset[str]]:
        """Have this cluster's Hub run with the current settings. Return {status, url, pid} or {error}, and the nodes that it does not hear."""
        pid_file = self.pids_dir / "hub.pid"
        cmd = [sys.executable, "-m", "x_sched.kernel.hub", str(self.state_dir / "hub.json")]
        digest = daemons.start_digest(cmd, (self.state_dir / "hub.json").read_bytes(), *(k.read_bytes() for k in sorted(self.keys_dir.glob("*.key"))))
        pid = daemons.read_pid(pid_file)
        ours = daemons.is_ours(pid, str(self.state_dir))
        found, snap = daemons.probe_hub(self.hub_url, self.admin_key, timeout=0.8)
        for _ in range(5):                               # our own Hub may be starting, stopping or busy
            if found == "ok" or not ours:
                break
            time.sleep(0.3)
            found, snap = daemons.probe_hub(self.hub_url, self.admin_key, timeout=2.0)
        silent = frozenset(h for h, v in ((snap or {}).get("hosts") or {}).items() if v.get("stale"))
        if found in ("foreign", "busy") and not ours:
            return {"error": (
                f"Port {urlsplit(self.hub_url).port} is already used by another program. It may be another user's x-sched or an old one of yours. "
                f"Set hub.listen in {self.state_dir / 'cluster.json'} to a free port and run `x-sched up` again.")}, silent
        if found == "busy":
            return {"error": (
                f"The Hub (PID {pid}) is running but does not answer. See {self.logs_dir / 'hub.log'}. "
                "`x-sched down` and then `x-sched up` restarts it; running jobs continue.")}, silent
        if snap is not None and (not ours or daemons.is_current(pid_file, digest)):
            return {"status": "already_running", "url": self.hub_url, "pid": pid}, silent
        # Ours, but another version, on an earlier port, or without the keys and nodes that were added since it started.
        # Running jobs are detached and continue.
        if ours and not daemons.stop_and_wait(pid):
            return {"error": f"The running Hub (PID {pid}) did not stop. Stop it, then run `x-sched up` again."}, silent
        pid, error = self._spawn_hub(cmd, digest)
        if error:
            return {"error": error}, silent
        return {"status": "restarted" if ours else "started", "url": self.hub_url, "pid": pid}, silent

    def _spawn_hub(self, cmd: list[str], digest: str) -> tuple[int, str]:
        """Start a Hub and wait until it answers. Return its PID, and what went wrong or ''."""
        log_file = self.logs_dir / "hub.log"
        pid = daemons.spawn_daemon(cmd, log_file, self.pids_dir / "hub.pid", env=self.module_env, digest=digest)
        deadline = time.time() + 8.0
        while time.time() < deadline:
            if daemons.probe_hub(self.hub_url, self.admin_key, timeout=0.8)[1] is not None:
                return pid, ""
            if not daemons.pid_alive(pid):
                break
            time.sleep(0.15)
        err_tail = ""
        try:
            err_tail = log_file.read_text(encoding="utf-8", errors="replace")[-400:]
        except OSError:
            pass
        return pid, f"Hub failed to become ready at {self.hub_url}: {err_tail}"

    def _panel_command(self) -> tuple[list[str], str]:
        """How to start the dashboard, and the digest that changes when it has to be started again."""
        cmd = [
            sys.executable, "-m", "x_sched.cli", "panel",
            "--hub", self.hub_url,
            "--key-file", str(self.keys_dir / "panel.key"),
            "--port", str(self.panel_port),
            # Keep history next to this cluster's state (not the default ~/.xkernel) so separate clusters never mix.
            "--db", str(self.state_dir / "panel-history.sqlite"),
        ]
        dash_cfg, nodes_shown = self.state_dir / "dashboard.config.json", b""
        if dash_cfg.is_file():
            cmd += ["--dash-config", str(dash_cfg)]
            nodes_shown = json.dumps(json.loads(dash_cfg.read_text(encoding="utf-8")).get("machines"), sort_keys=True).encode()
        if not self.panel_login:
            cmd.append("--no-login")
        if self.hub.get("panel_snap_every"):
            cmd += ["--snap-every", str(float(self.hub["panel_snap_every"]))]
        return cmd, daemons.start_digest(cmd, (self.keys_dir / "panel.key").read_bytes(), nodes_shown)

    def _probe_panel(self, timeout: float = 1.0) -> str:
        return panel_auth.probe(self.panel_port, self.panel_token, self.panel_login, timeout)

    def start_panel(self) -> dict:
        """Have the dashboard run with the current settings. Return {status, url, pid}, or {status, error} if that is not possible."""
        url = f"http://127.0.0.1:{self.panel_port}/" + (f"?token={self.panel_token}" if self.panel_login else "")
        cmd, digest = self._panel_command()
        pid_file = self.pids_dir / "panel.pid"
        pid = daemons.read_pid(pid_file)
        ours = daemons.is_ours(pid, str(self.state_dir))
        current = ours and daemons.is_current(pid_file, digest)
        found = self._probe_panel()
        for _ in range(5):                               # it may be starting or busy
            if found == "ok" or not current:
                break
            time.sleep(0.3)
            found = self._probe_panel(timeout=2.0)
        if ours and not (current and found == "ok"):     # an older version, started with other settings, or stuck
            if not daemons.stop_and_wait(pid):
                return {"status": "failed", "error": f"the running dashboard (PID {pid}) did not stop. Stop it, then run `x-sched up` again"}
            found = self._probe_panel()
        if found == "ok":
            return {"status": "already_running", "url": url, "pid": pid}
        if found == "foreign":
            return {"status": "port_in_use", "error": (
                f"port {self.panel_port} is already used by another program. Set hub.panel_port in {self.state_dir / 'cluster.json'} "
                "to a free port and run `x-sched up` again")}
        pid = daemons.spawn_daemon(cmd, self.logs_dir / "panel.log", pid_file, env=self.module_env, digest=digest)
        return {"status": "restarted" if ours else "started", "url": url, "pid": pid}

    def wait_for_panel(self, panel: dict) -> dict:
        """Wait for a dashboard that has just been started. Return `panel`, or why it failed."""
        if panel["status"] in ("started", "restarted"):  # the link has to work when it is printed
            deadline = time.time() + 5.0
            while self._probe_panel() != "ok" and time.time() < deadline:
                if not daemons.pid_alive(int(panel["pid"])):
                    return {"status": "failed", "error": f"the dashboard exited at once; see {self.logs_dir / 'panel.log'}"}
                time.sleep(0.1)
        return panel

    def start_agents(self, nodes: dict) -> tuple[dict[str, dict], dict[str, float]]:
        """Start the agents of the `nodes` that are this computer. Return {node: result}, and {node: when it was started, or 0 if it was running}."""
        agents: dict[str, dict] = {}
        started: dict[str, float] = {}
        for h, ncfg in nodes.items():
            if str((ncfg or {}).get("ssh") or "").strip():
                continue
            cfg_file = self.state_dir / f"agent-{h}.json"
            os.makedirs(os.path.expanduser(str((ncfg or {}).get("work") or self.hub.get("work") or "~/workspace")), exist_ok=True)
            pid_file = self.pids_dir / f"agent-{h}.pid"
            cur_pid = daemons.read_pid(pid_file)
            cmd = [sys.executable, str(daemons.install_local_agent(self.state_dir)), str(cfg_file)]
            digest = daemons.start_digest(cmd, cfg_file.read_bytes(), (self.keys_dir / f"{h}.key").read_bytes())
            status = "started"
            if daemons.is_ours(cur_pid, str(cfg_file)):
                status = "already_running" if daemons.is_current(pid_file, digest) else "restarted"
            if status == "restarted":                    # it reads its settings once; its jobs keep running and are adopted
                daemons.stop_and_wait(cur_pid)
            started[h] = 0
            if status != "already_running":
                env = self.module_env if "colab" in ((ncfg or {}).get("capabilities") or ()) else self.child_env
                started[h], cur_pid = time.time(), daemons.spawn_daemon(cmd, self.logs_dir / f"agent-{h}.log", pid_file, env=env, digest=digest)
                job_env.remember(self.state_dir / "agent-env.json", self.child_env)
            agents[h] = {"host": h, "mode": "local", "ok": True, "status": status, "pid": cur_pid}
        return agents, started
