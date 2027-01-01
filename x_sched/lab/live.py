"""Live demo lab: a real x-sched cluster on one machine with emulated GPUs.

`x-sched demo --live` starts the real Hub, the real web panel and four real node agents (all local processes),
each agent configured with an emulated GPU inventory published through the standard `statusfile:` GPU source.
Jobs are submitted with the real CLI, placed by the real solver, launched by the real agents, and their logs,
progress and (emulated) GPU memory flow back exactly as they would on a physical lab. Only the GPUs are simulated.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from ..cluster import deploy, render
from ..panel import history, past


PKG_ROOT = Path(__file__).resolve().parent.parent.parent

# name -> hardware profile of the emulated lab
NODES: dict[str, dict] = {
    "workstation": dict(n=1, gpu="NVIDIA GeForce RTX 5090", total=32.0, limit=31.0, tier="32g", cpu=32, ram=128, slot_mode="owned", label="Workstation"),
    "gpu-node-a": dict(n=8, gpu="NVIDIA A800-SXM4-80GB", total=80.0, limit=78.0, tier="80g", cpu=128, ram=1024, slot_mode="shared", label="Shared A800 server"),
    "gpu-node-b": dict(n=2, gpu="NVIDIA H200", total=141.0, limit=139.0, tier="141g", cpu=96, ram=512, slot_mode="shared", label="H200 node"),
    "gpu-node-c": dict(n=4, gpu="NVIDIA GeForce RTX 4090", total=24.0, limit=23.0, tier="24g", cpu=64, ram=256, slot_mode="shared", label="RTX 4090 box"),
}

# Processes started by other people on the shared servers (outside x-sched): (host, gpu) -> (GiB, util %, label)
COLLEAGUES: dict[tuple[str, str], tuple[float, float, str]] = {
    ("gpu-node-a", "0"): (61.4, 71.0, "colleague: deepspeed pretrain"),
    ("gpu-node-a", "1"): (38.2, 44.0, "colleague: vllm serve"),
    ("gpu-node-c", "3"): (9.6, 3.0, "colleague: jupyter"),
}

LINES = {"nlp": 1.2, "vision": 1.0, "speech": 0.8, "bio": 1.0}
LINE_NAMES = {"nlp": "NLP", "vision": "Vision", "speech": "Speech", "bio": "Bio-ML"}

WRAPPER = '''#!/usr/bin/env python3
"""{doc} (x-sched live demo: simulated workload, no real GPU work)."""
import sys

from x_sched.lab.sim_job import main

sys.exit(main("{kind}", sys.argv[1:]))
'''


# ---------------------------------------------------------------- lab layout
def lab_paths(root: Path) -> dict[str, Path]:
    return {k: root / k for k in ("state", "work", "gpu", "gpu-sim", "bin")}


def build_lab(root: Path, port: int = 18990, panel_port: int = 8799, speed: float = 1.0) -> Path:
    """Write cluster.json for the emulated 4-node lab and render it. Returns the cluster.json path."""
    paths = lab_paths(root)
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    py = paths["bin"] / "python"
    if not py.exists():
        py.symlink_to(sys.executable)                       # like an activated conda env: `python` on PATH
    shim = paths["bin"] / "x-sched"                         # CLI on PATH even from a plain checkout (no pip install)
    start = f"import sys; sys.path.insert(0, {str(PKG_ROOT)!r}); from x_sched.cli import main; sys.exit(main())"          # with PYTHONPATH, `run` would warn about it
    shim.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -c {shlex.quote(start)} "$@"\n', encoding="utf-8")
    shim.chmod(0o755)
    for kind, doc in (("train", "Training entry point"), ("evaluate", "Evaluation entry point"), ("preprocess", "Tokenization / preprocessing")):
        (paths["work"] / f"{kind}.py").write_text(WRAPPER.format(kind=kind, doc=doc), encoding="utf-8")

    env = {
        "PATH": f"{paths['bin']}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}",
        "PYTHONPATH": str(PKG_ROOT),
        "XS_LAB_DIR": str(root),
        "XS_LAB_SPEED": str(speed),
    }
    nodes: dict[str, dict] = {}
    for h, hw in NODES.items():
        nodes[h] = {
            "ssh": "",
            "pool": "pool:lab-nfs",                          # one shared filesystem, as on most lab clusters
            "work": str(paths["work"]),
            "slot_mode": hw["slot_mode"],
            "tunnel": False,
            "baseline_cards": hw["n"],
            "cpu": hw["cpu"],
            "ram_gib": hw["ram"],
            # All emulated nodes share this one machine's RAM/disk, so keep the real host guards from tripping on a laptop.
            "mem_floor_gib": 0.5,
            "disk_floor_gib": 1.0,
            "agent_extra": {"cpu_overload_mult": 0, "cpu_phys": hw["cpu"],
                            "host_override": {"nproc": hw["cpu"], "mem_total_gb": hw["ram"], "emulate_cpu": True, "emulate_mem": True}},             # host load is shared by all emulated nodes
            "gpu_source": f"statusfile:{paths['gpu'] / (h + '.json')}",
            "gpu_total_gib": hw["total"],
            "tier": hw["tier"],
            "sample_s": 2,
            "gpus": {str(i): {"total_gib": hw["total"], "limit_gib": hw["limit"], "tier": hw["tier"], "name": hw["gpu"]} for i in range(hw["n"])},
            "label": hw["label"],
            "env": env,
        }
    doc = render.scaffold_cluster_doc(host="workstation", work=str(paths["work"]), port=port, panel_port=panel_port,
                                           state_dir=str(paths["state"]), cluster_name="demo-lab")
    doc["nodes"] = nodes
    doc["lines"] = dict(LINES)
    doc["line_names"] = dict(LINE_NAMES)
    doc["hub"]["panel_snap_every"] = 2
    doc["hub_extra"] = {"round_s": 1.0}
    cpath = paths["state"] / "cluster.json"
    cpath.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    render.render_cluster(cpath)
    return cpath


# ---------------------------------------------------------------- GPU emulator
class GpuEmulator(threading.Thread):
    """Aggregates per-process reports from simulated jobs plus colleagues' load into one statusfile per node."""

    def __init__(self, root: Path, period: float = 1.0):
        super().__init__(daemon=True)
        self.paths, self.period, self.stop_ev = lab_paths(root), period, threading.Event()
        self.rng = random.Random(7)

    @staticmethod
    def _alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except (OSError, ValueError):
            return False

    def tick(self) -> None:
        now = time.time()
        for h, hw in NODES.items():
            own: dict[str, list[float]] = {str(i): [0.0, 0.0] for i in range(hw["n"])}
            sim_dir = self.paths["gpu-sim"] / h
            for f in sim_dir.glob("*.json") if sim_dir.is_dir() else ():
                try:
                    rec = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if now - float(rec.get("ts") or 0) > 8 or not self._alive(int(rec.get("pid") or 0)):
                    f.unlink(missing_ok=True)
                    continue
                for g, row in (rec.get("gpus") or {}).items():
                    if g in own:
                        own[g][0] += float(row.get("mem_mib") or 0)
                        own[g][1] += float(row.get("util") or 0)
            gpus = {}
            for g, (mem, util) in own.items():
                ext_gib, ext_util, _label = COLLEAGUES.get((h, g), (0.0, 0.0, ""))
                ext_mib = ext_gib * 1024 * (1 + 0.01 * self.rng.uniform(-1, 1)) if ext_gib else 0.0
                u = min(100.0, util + (ext_util + self.rng.uniform(-4, 4) if ext_gib else 0.0))
                ctx_mib = 420.0 if (mem > 0.0 or ext_mib > 0.0) else 12.0
                gpus[g] = {
                    "mem_used_mib": round(min(hw["total"] * 1024, mem + ext_mib + ctx_mib), 1),   # +driver/context overhead
                    "mem_total_mib": hw["total"] * 1024,
                    "util_pct": round(max(0.0, u), 1),
                    "temp_c": round(31 + 0.47 * u + self.rng.uniform(-1, 1), 1),
                    "name": hw["gpu"],
                    "external_mib": round(ext_mib, 1),
                }
            out = self.paths["gpu"] / f"{h}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps({"ok": True, "ts": now, "gpus": gpus}), encoding="utf-8")
            os.replace(tmp, out)

    def run(self) -> None:
        while not self.stop_ev.is_set():
            try:
                self.tick()
            except Exception as e:  # noqa: BLE001 — emulator must never crash the lab
                print(f"[gpu-emulator] {e!r}", file=sys.stderr, flush=True)
            self.stop_ev.wait(self.period)


# ---------------------------------------------------------------- realistic workload
def catalog() -> list[dict]:
    """A realistic multi-line ML lab workload: GPU training, co-locatable evals, CPU prep, and DAG chains."""
    jobs: list[dict] = []
    for s in range(4):
        jobs.append(dict(name=f"llama3-8b-lora-s{s}", line="nlp", gpu="44G", cmd=f"python train.py --model llama3-8b --lora --lr 2e-4 --seed {s}"))
    jobs.append(dict(name="qwen2.5-7b-sft", line="nlp", gpu="82G", gpus=2, cmd="python train.py --model qwen2.5-7b --epochs 2"))
    for f in range(3):
        jobs.append(dict(name=f"vit-b16-in1k-f{f}", line="vision", gpu="24G", cmd=f"python train.py --model vit-b16 --fold {f}"))
    for f in range(2):
        jobs.append(dict(name=f"esm2-650m-cv-f{f}", line="bio", gpu="30G", cmd=f"python train.py --model esm2-650m --fold {f}"))
    jobs.append(dict(name="sam2-finetune-coco", line="vision", gpu="26G", cmd="python train.py --model sam2-hiera-l --epochs 4"))
    jobs.append(dict(name="sdxl-dreambooth-dog", line="vision", gpu="26G", cmd="python train.py --model sdxl-base --epochs 2"))
    for s in range(2):
        jobs.append(dict(name=f"whisper-small-ft-s{s}", line="speech", gpu="14G", cmd=f"python train.py --model whisper-small --seed {s}"))
    jobs.append(dict(name="tokenize-c4-shard07", line="nlp", cpu_only=True, cpu=8, cmd="python preprocess.py --model c4-en --shards 28"))
    jobs.append(dict(name="extract-librispeech-mel", line="speech", cpu_only=True, cpu=8, cmd="python preprocess.py --model librispeech --shards 24"))
    jobs.append(dict(name="msa-align-uniref50", line="bio", cpu_only=True, cpu=8, cmd="python preprocess.py --model uniref50 --shards 20"))
    jobs.append(dict(name="mmlu-eval-llama3-8b", line="nlp", gpu="16G", cmd="python evaluate.py --model llama3-8b --task mmlu"))
    jobs.append(dict(name="wav2vec2-eval-librispeech", line="speech", gpu="10G", cmd="python evaluate.py --model wav2vec2-base --task librispeech"))
    jobs.append(dict(name="protein-fold-eval-casp15", line="bio", gpu="16G", cmd="python evaluate.py --model esm2-650m --task casp15"))
    for f in range(2):
        jobs.append(dict(name=f"yolov8m-coco-f{f}", line="vision", gpu="12G", cmd=f"python train.py --model yolov8m --fold {f}"))
    jobs.append(dict(name="gemma2-9b-dpo", line="nlp", gpu="48G", cmd="python train.py --model gemma2-9b --epochs 1"))
    jobs.append(dict(name="clip-vitl-retrieval-eval", line="vision", gpu="14G", cmd="python evaluate.py --model clip-vit-l --task coco-retrieval"))
    # Downstream DAG jobs waiting on active training runs so the Queue shows live dependency tracking.
    jobs.append(dict(name="eval-llama3-after-s0", line="nlp", gpu="16G", after="llama3-8b-lora-s0",
                     cmd="python evaluate.py --model llama3-8b --task gsm8k"))
    jobs.append(dict(name="merge-vit-folds", line="vision", cpu_only=True, cpu=4, after="vit-b16-in1k-f0,vit-b16-in1k-f1",
                     cmd="python evaluate.py --model vit-b16 --task fold-ensemble"))
    jobs.append(dict(name="summarize-bio-cv", line="bio", cpu_only=True, cpu=4, after="esm2-650m-cv-f0",
                     cmd="python evaluate.py --model esm2-650m --task cv-summary"))
    return jobs


def run_args(job: dict, suffix: str = "") -> list[str]:
    """Translate a catalog entry into `x-sched run` arguments."""
    a = ["run", "-n", job["name"] + suffix, "--line", job.get("line", "default")]
    if job.get("cpu_only"):
        a.append("--cpu-only")
    elif job.get("gpu"):
        a += ["--gpu", job["gpu"]]
    if job.get("gpus"):
        a += ["--gpus", str(job["gpus"])]
    if job.get("cpu"):
        a += ["--cpu", str(job["cpu"])]
    if job.get("after"):
        parents = ",".join(p.strip() + suffix for p in str(job["after"]).split(",") if p.strip())
        a += ["--after", parents]
    return a + ["--", *job["cmd"].split()]


def seed_history(root: Path, hours: int = 24) -> int:
    """Invent the last hours of the lab, so that its charts are not empty. Returns how many jobs it made up."""
    if hours <= 0:
        return 0
    lab_paths(root)["state"].mkdir(parents=True, exist_ok=True)
    now = time.time()
    jobs = past.invent_jobs(NODES, COLLEAGUES, now - hours * 3600, lambda machine, gpu: now)
    hist = history.History(str(lab_paths(root)["state"] / "panel-history.sqlite"))
    past.write(hist, NODES, COLLEAGUES, jobs, now - hours * 3600, now)
    hist.db.close()
    return len(jobs)


def cli_env(root: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("XK_HUB", "XK_KEY_FILE", "XK_ID", "XK_CLUSTER_CONFIG")}
    env["XK_STATE_DIR"] = str(lab_paths(root)["state"])
    env["PYTHONPATH"] = os.pathsep.join([str(PKG_ROOT)] + [x for x in env.get("PYTHONPATH", "").split(os.pathsep) if x])
    return env


def xsched(root: Path, args: list[str], capture: bool = True, timeout: float = 30.0) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "x_sched", *args], env=cli_env(root), cwd=lab_paths(root)["work"],
                          capture_output=capture, text=True, timeout=timeout)


def job_rows(root: Path) -> list[dict]:
    r = xsched(root, ["ps", "--all", "--json"])
    try:
        rows = json.loads(r.stdout or "[]")
    except ValueError:
        return []
    return rows if isinstance(rows, list) else []


class WorkloadDriver(threading.Thread):
    """Keeps the lab busy: submits a full multi-line initial wave and tops up pending jobs continuously."""

    def __init__(self, root: Path, target_pending: int = 6, period: float = 6.0):
        super().__init__(daemon=True)
        self.root, self.target_pending, self.period, self.stop_ev = root, target_pending, period, threading.Event()
        self.round = itertools.count(1)

    def run(self) -> None:
        cat = catalog()
        idx = 0
        rnd = 0
        # Initial wave: submit the full catalog once so GPU jobs, co-located evals, CPU jobs, and DAG deps start immediately.
        for job in cat:
            if self.stop_ev.is_set():
                return
            xsched(self.root, run_args(job, ""))
        idx = len(cat)
        rnd = 1
        while not self.stop_ev.is_set():
            try:
                jobs = job_rows(self.root)
                pending = sum(1 for j in jobs if j.get("state") == "pending")
                active = {j.get("name") for j in jobs if j.get("state") not in ("done", "failed", "cancelled")}
                while pending < self.target_pending and not self.stop_ev.is_set():
                    job = cat[idx % len(cat)]
                    idx += 1
                    if idx % len(cat) == 0:
                        rnd += 1
                    if job.get("after"):                       # DAG templates are submitted once per round after their parents
                        continue
                    suffix = f"-v{rnd + 1}" if rnd else ""     # repeat runs: llama3-8b-lora-s0-v2, ...
                    if job["name"] + suffix in active:
                        continue
                    xsched(self.root, run_args(job, suffix))
                    pending += 1
            except Exception as e:  # noqa: BLE001
                print(f"[workload] {e!r}", file=sys.stderr, flush=True)
            self.stop_ev.wait(self.period)


# ---------------------------------------------------------------- lifecycle
def up(root: Path, port: int, panel_port: int, speed: float, *, seed_hours: int = 24) -> tuple[dict, GpuEmulator]:
    cpath = build_lab(root, port=port, panel_port=panel_port, speed=speed)
    db_path = lab_paths(root)["state"] / "panel-history.sqlite"
    if seed_hours > 0 and not db_path.exists():
        seed_history(root, hours=seed_hours)
    emu = GpuEmulator(root)
    emu.tick()                                               # statusfiles must exist before agents read them
    emu.start()
    res = deploy.deploy_cluster(cpath, local_only=True, wait_s=10.0)
    return res, emu


def kill_jobs(root: Path) -> int:
    """Stop simulated job processes left behind (`x-sched down` intentionally keeps detached jobs running)."""
    n = 0
    for f in lab_paths(root)["gpu-sim"].glob("*/*.json"):
        try:
            pid = int(json.loads(f.read_text(encoding="utf-8")).get("pid") or 0)
            if pid:
                os.kill(pid, signal.SIGTERM)
                n += 1
        except (OSError, ValueError):
            pass
    for st in lab_paths(root)["state"].glob("agent-*/running/*.json"):
        try:
            pid = int(json.loads(st.read_text(encoding="utf-8")).get("pid") or 0)
            if pid:
                os.killpg(pid, signal.SIGTERM)
                n += 1
        except (OSError, ValueError):
            pass
    return n


def down(root: Path) -> None:
    cpath = lab_paths(root)["state"] / "cluster.json"
    if cpath.is_file():
        deploy.stop_cluster(cpath)
    kill_jobs(root)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="x-sched demo --live",
                                 description="Run a real Hub, panel and 4 node agents locally with emulated GPUs and a realistic workload.")
    ap.add_argument("--dir", default=os.path.expanduser("~/.xkernel-demo"), help="Lab directory (default: ~/.xkernel-demo)")
    ap.add_argument("--port", type=int, default=18990, help="Hub port (default: 18990)")
    ap.add_argument("--panel-port", type=int, default=8799, help="Dashboard port (default: 8799)")
    ap.add_argument("--speed", type=float, default=1.0, help="Job speed multiplier (2 = jobs finish twice as fast)")
    ap.add_argument("--no-workload", action="store_true", help="Start the cluster only; submit jobs yourself")
    ap.add_argument("--history-hours", type=int, default=24, help="Pre-seed N hours of multi-task history in Timeline/Trends (0 to start empty)")
    ap.add_argument("--reset", action="store_true", help="Delete the lab directory first")
    ap.add_argument("--down", action="store_true", help="Stop a running lab and its jobs, then exit")
    a = ap.parse_args(argv)
    root = Path(a.dir).expanduser().resolve()
    if a.down:
        down(root)
        print(f"Stopped demo lab in {root}")
        return 0
    if a.reset and root.exists():
        down(root)
        shutil.rmtree(root)
    res, emu = up(root, a.port, a.panel_port, a.speed, seed_hours=a.history_hours)
    if not res.get("ok"):
        print(f"[WARN] lab did not come up cleanly: {res.get('error')}", file=sys.stderr)
    drv = None
    if not a.no_workload:
        drv = WorkloadDriver(root)
        drv.start()
    state = lab_paths(root)["state"]
    print("x-sched live demo lab is running (real Hub, panel and agents; emulated GPUs)")
    panel = res.get("panel") or {}
    print(f"  Dashboard: {panel.get('url') or panel.get('error') or 'not started'}")
    node_desc = ", ".join("{} ({}x {})".format(h, hw["n"], hw["gpu"].replace("NVIDIA ", "")) for h, hw in NODES.items())
    print(f"  Nodes:     {node_desc}")
    print("  Try it in another terminal:")
    print(f"    export XK_STATE_DIR={state}; cd {lab_paths(root)['work']}")
    print("    x-sched ps")
    print("    x-sched run --gpu 24G -- python train.py --model llama3-8b")
    print("Press Ctrl+C to stop the lab and its jobs.")
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        while not stop.wait(1.0):
            pass
    except KeyboardInterrupt:
        pass
    if drv:
        drv.stop_ev.set()
    emu.stop_ev.set()
    down(root)
    print("Demo lab stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
