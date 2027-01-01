"""An invented cluster for `x-sched demo`: a workstation, two shared GPU servers and GPUs from the cloud.

The buttons above the page play scenes on it. What the machines report follows from the jobs that run on them, and the
jobs of the first scene are placed by the real solver.
"""
import copy
import math
import threading
import time

from ..kernel import machine_policy, solver
from ..kernel.schema import HostV, Req, RunV, SlotV, Snapshot, TaskV
from . import past
from .past import Job

NODES = {
    "workstation": dict(n=1, gpu="NVIDIA GeForce RTX 5090", total=31.8, limit=30, tier="32g", cpu=32, ram=128, disk=3700, pool="pool:local"),
    "gpu-node-a": dict(n=8, gpu="NVIDIA A800-SXM4-80GB", total=80.0, limit=78, tier="80g", cpu=128, ram=1024, disk=14300, pool="pool:a800"),
    "gpu-node-b": dict(n=2, gpu="NVIDIA H200 NVL", total=140.4, limit=138, tier="141g", cpu=96, ram=512, disk=7300, pool="pool:h200"),
}
CLOUD = {"0": ("l4", 22), "1": ("l4", 22), "2": ("a100", 38)}
DASHBOARD = {
    "demo": True,
    "order": [*NODES, "cloud-pool"],
    "roles": {"local": "workstation"},
    "lines": [
        {"id": "vision", "name": "Vision", "dark": "#3987e5", "light": "#2a78d6"},
        {"id": "nlp", "name": "NLP & Agents", "dark": "#d95926", "light": "#eb6834"},
        {"id": "bio", "name": "Bio-Sensing", "dark": "#199e70", "light": "#1baf7a"},
        {"id": "speech", "name": "Speech", "dark": "#a78bfa", "light": "#8b5cf6"},
        {"id": "systems", "name": "Systems", "dark": "#c98500", "light": "#eda100"},
    ],
    "machines": {"workstation": {"own_whole": True}},
}
POLICY = {
    "gpu_access": {"gpu-node-a": {"7": {"state": "lent", "note": "A teammate has it until 22:00"}}},
    "line_weights": {"vision": 1.0, "nlp": 1.2, "bio": 1.0, "systems": 0.8},
    "machines": {
        "workstation": {"mode": "greedy", "base_cards": 1},
        "gpu-node-a": {"mode": "balanced", "base_cards": 4},
        "gpu-node-b": {"mode": "balanced", "base_cards": 2},
    },
    "paid": {"balance_cu": 284.5},
}

# What other people run on GPUs while these are lent: (machine, GPU) -> GiB, utilization, user
OTHERS = {("gpu-node-a", "6"): (46.9, 78, "partner"), ("gpu-node-a", "7"): (59.8, 86, "chen")}

# What an agent has found besides its jobs
OLD_PROCESSES = {"gpu-node-a": [dict(pid=31742, comm="python3", cmd="python3 probe.py --watch", kind="orphan_py", state="R", age_s=190000, cpu_pct=64.0, wchan="0", job="", line="")]}

# When the demo opens: machine, GPU, started and ends (in minutes), name, line, GiB, CPU cores, utilization, card
RUNNING = [
    Job("workstation", "0", -15, 16, "nlp-eval-val-v4", "nlp", 18.2, 6, 86, "agent-sft"),
    Job("gpu-node-a", "0", -40, 17, "vis-vit-large-f0", "vision", 24.5, 8, 92, "vision-ablation"),
    Job("gpu-node-a", "1", -39, 19, "vis-vit-large-f1", "vision", 24.1, 8, 90, "vision-ablation"),
    Job("gpu-node-a", "3", -28, 14, "bio-ecg-packed-k12", "bio", 36.8, 8, 95, "bio-pretrain"),
    Job("gpu-node-a", None, -14, 11, "bio-wavelet-decode", "bio", 0, 16, 0, "bio-pretrain"),
    Job("gpu-node-b", "0", -51, 28, "nlp-qwen14b-sft-seed1", "nlp", 94.6, 12, 96, "agent-sft"),
    Job("cloud-pool", "0", -18, 12, "sys-triton-bench-f0", "systems", 14.6, 4, 81, "kernel-perf"),
]
WAITING = [("nlp-qwen14b-eval-agg", "nlp", 20, 6, "agent-sft", ["nlp-qwen14b-sft-seed1"]),
           ("bio-ecg-summary", "bio", 0, 8, "bio-pretrain", ["bio-ecg-packed-k12", "bio-wavelet-decode"])]
REPORTED = {"nlp-eval-val-v4": (1000, "eval"), "vis-vit-large-f0": (2000, "epoch 14/20"), "vis-vit-large-f1": (2000, "epoch 13/20"),
            "bio-ecg-packed-k12": (1200, "12 runs in one"), "nlp-qwen14b-sft-seed1": (2400, "sft step")}         # jobs that report progress: steps, stage
BY = {"vision": dict(issuer_session="antigravity:a1b2c3d4-9e8f-4a12-b345-000000000001", submitted_via="direct"),
      "nlp": dict(issuer_session="claude:c4d5e6f7-1122-4334-9556-000000000002", submitted_via="mcp"),
      "bio": dict(issuer_session="opencode:ses_9f8e7d6c5b4a", submitted_via="direct"),
      "systems": dict(issuer_session="codex:019c8e2a-7788-4990-a112-000000000003", submitted_via="mcp")}

SCENES = {"reset": "calm", "storm": "storm", "lend": "calm", "guard": "guard", "fix": "fixed"}         # button -> scene

# The storm, 18 jobs at once: name, line, GiB, CPU cores, minutes, utilization, kind
STORM = [
    *((f"nlp-qwen32b-sft-s{i}", "nlp", 96, 12, 90, 97, "train-large") for i in range(2)),
    *((f"vis-swin-large-f{i}", "vision", 24, 8, 45, 92, "train-small") for i in range(5)),
    *((f"vis-depth-f{i}", "vision", 12, 4, 30, 48, "train-small") for i in range(3)),
    ("bio-ecg-packed-k16", "bio", 36, 8, 40, 95, "train-small"),
    ("nlp-eval-mmlu", "nlp", 18, 6, 25, 70, "eval"),
    *((f"sys-triton-sweep-f{i}", "systems", 14, 4, 30, 85, "eval") for i in range(2)),
    *((f"bio-preproc-{i}", "bio", 0, 16, 20, 0, "cpu") for i in range(4)),
]


class DemoHub:
    """Answers like a Hub."""

    url = "demo"

    def __init__(self):
        self.opened, self.policy = time.time(), {"revision": 11}
        self.lock = threading.Lock()
        self.play("reset")

    def play(self, action):
        """Change the scene, or let time pass. Returns the numbers that the page tells the visitor."""
        now = time.time()
        if action == "fast":
            self.opened -= 900
            self.since -= 900
            return {}
        self.scene, self.since, self.placed = SCENES[action], now, {}
        if action == "storm":
            self.placed, ms = self._solve(now)
            return {"placed": len(self.placed), "jobs": len(STORM), "ms": ms}
        if action == "lend":
            self.post("/v1/policy", {"patch": {"cards": {"gpu-node-a/6": {"state": "lent", "note": "For a partner, two hours"}}}, "actor": "demo"})
        if action == "reset":
            self.policy = {**copy.deepcopy(POLICY), "revision": self.policy["revision"] + 1}
        return {}

    def _solve(self, now):
        """Let the real solver place the storm on what is free: {job: slot}, and how long it took in milliseconds."""
        access = self.policy["gpu_access"]
        slots = [SlotV(f"{name}/{i}", name, str(i), node["tier"], node["limit"]) for name, node in NODES.items() for i in range(node["n"])
                 if machine_policy.gpu_state(access.get(name, {}).get(str(i))) == "use"]
        slots += [SlotV(f"{name}/cpu", name, None, "cpu") for name in NODES] + [SlotV(f"cloud-pool/{i}", "cloud-pool", i, *CLOUD[i]) for i in "01"]
        hosts = {name: HostV(name, node["pool"], node["cpu"], node["ram"], cpu_phys=node["cpu"]) for name, node in NODES.items()}
        hosts["cloud-pool"] = HostV("cloud-pool", "pool:drive", 32, caps=frozenset({"colab"}), cpu_phys=32)
        running = tuple(RunV(j.name, j.name, f"{j.machine}/{j.gpu or 'cpu'}", j.machine, j.line, 3, Req(j.gib, 0, j.cpu, 16), j.start) for j in self.jobs(now))
        tasks = tuple(TaskV(name, line, 3, Req(gib, 0, cpu, 24), now, family=name.rsplit("-", 1)[0], kind=kind,
                            requires_cap=frozenset({"colab"} if line == "systems" else ())) for name, line, gib, cpu, _, _, kind in STORM)
        machines = self.policy["machines"]
        params = {"cpu_control_hosts": ("workstation",), "prime_hosts": ("workstation",),
                  "host_mode_params": {h: {**machine_policy.MODE_TABLE[row["mode"]], **machine_policy.mode_settings(self.policy, h, row["mode"])} for h, row in machines.items()},
                  "host_baseline": {h: row["base_cards"] for h, row in machines.items()}}
        started = time.perf_counter()
        decisions = solver.solve(Snapshot(tuple(slots), hosts, tasks, running, line_weights=self.policy["line_weights"], params=params), now)
        return {d.task: d.slot for d in decisions if d.kind == "run"}, round((time.perf_counter() - started) * 1000, 2)

    def jobs(self, now):
        """The jobs that run now. One that is done starts again."""
        jobs = []
        for j in RUNNING:
            length, start = 60 * (j.end - j.start), self.opened + 60 * j.start
            start += (now - start) // length * length
            jobs.append(j._replace(start=start, end=start + length))
        for name, line, gib, cpu, minutes, util, _ in STORM:
            if name in self.placed:
                machine, _, gpu = self.placed[name].partition("/")
                jobs.append(Job(machine, gpu if gib else None, self.since, self.since + 60 * minutes, name, line, gib, cpu, util, "storm"))
        name, cpu, util = {"guard": ("bad-decode-f", 16, 9), "fixed": ("bad-decode-perfkit-f", 8, 94)}.get(self.scene, ("", 0, 0))
        if name:
            jobs += [Job("gpu-node-a", str(4 + i), self.since - 290, self.since + 3300, f"{name}{i}", "systems", 14, cpu, util, "decode-exp") for i in range(2)]
        return jobs

    def others(self):
        access = self.policy["gpu_access"]
        return {(name, i): use for (name, i), use in OTHERS.items() if machine_policy.gpu_state(access.get(name, {}).get(i)) == "lent"}

    def get(self, path, timeout=None):
        now = time.time()
        if path == "/v1/policy":
            return copy.deepcopy(self.policy)
        return self.snapshot(now) if path == "/v1/snapshot" else {"hosts": self.telemetry(now)}

    def post(self, path, body):
        with self.lock:
            policy = copy.deepcopy(self.policy)
            try:
                machine_policy.apply_policy_patch(policy, body["patch"], aliases={}, counts={name: node["n"] for name, node in NODES.items()}, actor=body["actor"])
            except ValueError as error:
                return 400, {"error": str(error)}
            policy.update(revision=policy["revision"] + 1, updated=time.strftime("%F %T"))
            self.policy = policy
            return 200, {"revision": policy["revision"]}

    def snapshot(self, now):
        def task(name, line, gib, cpu, card, **more):
            return dict(line=line, gpu_gib=math.floor(gib), cpu=cpu, card=card, family=name.rsplit("-", 1)[0], **BY.get(line, {}), **more)

        jobs = self.jobs(now)
        tasks = {j.name: task(j.name, j.line, j.gib, j.cpu, j.card, state="running") for j in jobs}
        tasks.update({name: task(name, line, gib, cpu, card, state="pending", after=after, submit_ts=self.opened - 1200) for name, line, gib, cpu, card, after in WAITING})
        if self.scene == "storm":
            tasks.update({name: task(name, line, gib, cpu, "storm", state="pending", submit_ts=self.since, why="Every GPU that it fits on is in use")
                          for name, line, gib, cpu, *_ in STORM if name not in self.placed})
        if self.scene == "guard":
            tasks.update({f"bad-decode-f{i}": task("bad-decode-f0", "systems", 14, 16, "decode-exp", state="pending", submit_ts=self.since - 295,
                                                   why="Held back: this kind of job keeps a GPU only 9% busy") for i in range(2, 8)})
        on_cloud = {j.gpu for j in jobs if j.machine == "cloud-pool"}
        slots = {f"{name}/{i}": dict(host=name, index=str(i), tier=node["tier"], vram=node["limit"], state="up") for name, node in NODES.items() for i in range(node["n"])}
        slots.update({f"cloud-pool/{i}": dict(host="cloud-pool", index=i, tier=tier, vram=gib, state="up" if i in on_cloud else "acquirable") for i, (tier, gib) in CLOUD.items()})
        alerts = [dict(id="outputs", line="bio", level="warn", ts=self.opened - 900,
                       msg="bio-ecg-eval-k11 has finished, but it did not write results/ecg/k11.json. Run it again with `xctl retry bio-ecg-eval-k11`.")]
        if self.scene == "guard":
            alerts.insert(0, dict(id="guard-bad-decode", line="systems", level="crit", ts=self.since,
                                  msg="bad-decode-f0 and bad-decode-f1 keep their GPUs 9% busy and use all of their 16 CPU cores. Six waiting jobs of this kind are held back."))
        return dict(
            ts=now, tasks=tasks, slots=slots, alerts=[dict(alert, host="gpu-node-a") for alert in alerts],
            throughput=[dict(family="vis-vit-large", tier="80g", by_n={"1": 0.58, "2": 0.41, "3": 0.28}), dict(family="bio-ecg-packed", tier="80g", by_n={"1": 0.48})],
            hosts={**{name: dict(pool=node["pool"], last=now, stale=False, d_zombies=OLD_PROCESSES.get(name, [])) for name, node in NODES.items()},
                   "cloud-pool": dict(pool="pool:drive", last=now, caps=["colab"])},
            attempts={f"{j.name}~{j.start:.0f}": dict(task=j.name, host=j.machine, slot=f"{j.machine}/{j.gpu or 'cpu'}", state="running", started_ts=j.start,
                                                      booked=dict(vram=j.gib, cpu=j.cpu), receipt=self.receipt(j),
                                                      goodput=dict(eff=0.97, mfu=round(j.util / 190, 2), n=1) if j.util > 50 else {}) for j in jobs},
            waste=dict(total=dict(gpu_h=124.8, fail_h=0.6, cancel_h=0.4, stack_h=0.3, stacked_h=4.2, stack_cov_h=4.2), families=[
                dict(family="nlp-qwen14b-sft", gpu_h=48.6, fail_h=0.2, cancel_h=0.4, stack_h=0.0, waste_h=0.6, eff=0.98),
                dict(family="vis-vit-large", gpu_h=44.2, fail_h=0.4, cancel_h=0.0, stack_h=0.1, waste_h=0.5, eff=0.96),
                dict(family="bio-ecg-packed", gpu_h=25.6, fail_h=0.0, cancel_h=0.0, stack_h=0.2, waste_h=0.2, eff=0.99)]))

    @staticmethod
    def receipt(job):
        return {"rate_per_s": REPORTED[job.name][0] / (job.end - job.start)} if job.name in REPORTED else {}

    def telemetry(self, now):
        jobs, others, t = self.jobs(now), self.others(), (now - self.opened) / 60
        out = {"cloud-pool": dict(recv=now, gpus=[dict(i=j.gpu, used=1024 * j.gib, util=j.util) for j in jobs if j.machine == "cloud-pool"])}
        for n, (name, node) in enumerate(NODES.items()):
            here = [j for j in jobs if j.machine == name]
            wave = 2.4 * math.sin(t * 0.23 + n) + 1.5 * math.cos(t * 0.61 + n) + 0.7 * math.sin(t * 1.73)
            gpus, processes = [], {}
            for i in map(str, range(node["n"])):
                mine, (gib, busy, user) = [j for j in here if j.gpu == i], others.get((name, i), (0, 0, ""))
                own, util = sum(j.gib for j in mine), sum(j.util for j in mine) + busy
                util = round(max(0, min(99, util + 0.6 * wave)), 1) if util else 0.0
                gpus.append(dict(i=i, name=node["gpu"], used=1024 * min(node["total"], own + gib + 0.4), total=1024 * node["total"], util=util, temp=round(34 + 0.33 * util)))
                processes[i] = dict(exact=True, own_mib=1024 * own, other_procs=[dict(user=user, pid=4242, comm="python", mib=1024 * gib)] if gib else [])
            cores = 0.9 * sum(j.cpu for j in here)
            used = 0.14 * node["ram"] + 14 * len(here)
            out[name] = dict(
                recv=now, own_whole=name == "workstation", gpus=gpus, gproc=processes, cpu_cores=node["cpu"], cpu_own_cores=round(cores, 1),
                cpu_busy_pct=round(min(98, 100 * cores / node["cpu"] + 8 + wave), 1), load1=round(cores + 0.08 * node["cpu"], 1), mem_total_gb=node["ram"],
                mem_avail_gb=node["ram"] - used, mem_own_gb=14 * len(here), disks=[dict(path="/data", total_gb=node["disk"], free_gb=round(node["disk"] * (0.44 - 0.1 * n)))],
                cpu_by_job={j.name: round(0.9 * j.cpu, 1) for j in here},
                progress={j.name: dict(done=int(REPORTED[j.name][0] * (now - j.start) / (j.end - j.start)), total=REPORTED[j.name][0], stage=REPORTED[j.name][1], ts=now, t0=j.start)
                          for j in here if j.name in REPORTED})
        return out


def seed_history(st, hours=24):
    """Invent the last day up to the jobs that run when the demo opens."""
    now, hub, nodes = st.hub.opened, st.hub, {**NODES, "cloud-pool": dict(n=1, gpu="L4", total=22.0, tier="24g", cpu=None, rented=True)}
    running = hub.jobs(now)
    starts = {(j.machine, j.gpu): j.start for j in running}
    jobs = past.invent_jobs(nodes, hub.others(), now - hours * 3600, lambda machine, gpu: starts.get((machine, gpu), now - 1800))
    past.write(st.hist, nodes, hub.others(), jobs + running, now - hours * 3600, now)
    st.hist.load_recent(now)
    st.refresh()
