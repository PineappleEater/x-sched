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
import math
import os
import random
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

from ..kernel import cluster as cluster_mod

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
    shim.write_text(f'#!/bin/sh\nPYTHONPATH="{PKG_ROOT}${{PYTHONPATH:+:$PYTHONPATH}}" exec "{sys.executable}" -m x_sched "$@"\n', encoding="utf-8")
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
    doc = cluster_mod.scaffold_cluster_doc(host="workstation", work=str(paths["work"]), port=port, panel_port=panel_port,
                                           state_dir=str(paths["state"]), cluster_name="demo-lab")
    doc["nodes"] = nodes
    doc["lines"] = dict(LINES)
    doc["line_names"] = dict(LINE_NAMES)
    doc["hub"]["panel_snap_every"] = 2
    doc["hub_extra"] = {"round_s": 1.0}
    cpath = paths["state"] / "cluster.json"
    cpath.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    cluster_mod.render_cluster(cpath)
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


# ---------------------------------------------------------------- 24h realistic history seeder
_HIST_TEMPLATES: dict[str, list[tuple[str, str, float, float, int]]] = {
    # (job_prefix, line, vram_gib, dur_hours, cpu)
    "32g": [
        ("llama3-8b-probe", "nlp", 22.0, 2.2, 6),
        ("vit-aug-ablation", "vision", 18.0, 2.8, 6),
        ("whisper-lora-dev", "speech", 14.0, 1.9, 4),
        ("esm2-fold-debug", "bio", 20.0, 2.5, 6),
        ("sam2-mask-eval", "vision", 24.0, 2.1, 6),
        ("qwen2.5-rag-eval", "nlp", 18.0, 1.8, 4),
    ],
    "80g": [
        ("llama3-8b-sft", "nlp", 38.0, 4.2, 8),
        ("vit-huge-pretrain", "vision", 40.0, 4.6, 8),
        ("esm2-3b-finetune", "bio", 42.0, 3.8, 8),
        ("whisper-large-v3", "speech", 32.0, 3.4, 8),
        ("sdxl-lora-sweep", "vision", 34.0, 3.2, 8),
        ("mistral-7b-dpo", "nlp", 39.0, 4.0, 8),
    ],
    "80g_coloc": [
        ("mmlu-eval", "nlp", 14.0, 1.8, 4),
        ("clip-retrieval", "vision", 12.0, 1.6, 4),
        ("librispeech-eval", "speech", 10.0, 1.5, 4),
        ("casp15-score", "bio", 14.0, 1.9, 4),
    ],
    "141g": [
        ("qwen2.5-32b-sft", "nlp", 76.0, 5.5, 12),
        ("llama3-70b-qlora", "nlp", 84.0, 6.2, 12),
        ("alphafold-msa-ft", "bio", 72.0, 4.8, 12),
        ("internvl-26b-sft", "vision", 78.0, 5.0, 12),
    ],
    "141g_coloc": [
        ("gsm8k-eval-batch", "nlp", 18.0, 2.2, 4),
        ("coco-det-eval", "vision", 16.0, 2.0, 4),
        ("bio-embed-infer", "bio", 16.0, 2.4, 4),
    ],
    "24g": [
        ("yolov8m-coco", "vision", 12.0, 2.4, 6),
        ("whisper-small-ft", "speech", 11.0, 2.2, 4),
        ("ecg-transformer", "bio", 14.0, 2.8, 6),
        ("bert-large-ablation", "nlp", 15.0, 2.5, 6),
        ("wav2vec2-ctc", "speech", 10.0, 2.1, 4),
    ],
    "cpu": [
        ("tokenize-c4-shard", "nlp", 0.0, 2.2, 12),
        ("pack-imagenet-wds", "vision", 0.0, 2.6, 16),
        ("extract-mel-spec", "speech", 0.0, 1.9, 10),
        ("msa-align-batch", "bio", 0.0, 2.8, 14),
    ],
}


def seed_history(root: Path, hours: int = 24) -> int:
    """Pre-fill `panel-history.sqlite` with a dense multi-line, multi-task 24h history so Timeline & Trends look lived-in.

    Creates overlapping co-located GPU runs, CPU preprocessing runs, and consistent per-minute frames/KPIs
    ending ~2 minutes before `now` so live jobs pick up seamlessly at `Now`. Returns number of seeded jobs.
    """
    if hours <= 0:
        return 0
    db_path = lab_paths(root)["state"] / "panel-history.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    con.executescript("""PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS frame(host TEXT, t INTEGER, data TEXT, PRIMARY KEY(host, t)) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS kpi(t INTEGER PRIMARY KEY, data TEXT);
        CREATE TABLE IF NOT EXISTS job(id TEXT PRIMARY KEY, host TEXT, gpu TEXT, start REAL, end REAL, data TEXT);""")

    now = time.time()
    start_ts = now - hours * 3600
    cutoff_ts = now - 10.0                                     # seamless handoff right into live jobs
    rng = random.Random(42)

    # 1. Build a dense 24h schedule across every GPU lane (plus second co-located track on big GPUs) and CPU lanes.
    # Each entry: (host, gpu_or_None, t0, t1, name, line, vram, cpu, util_target)
    hist_jobs: list[tuple[str, str | None, float, float, str, str, float, int, float]] = []
    seq = itertools.count(1)

    for h, hw in NODES.items():
        tier = hw["tier"]
        primary_tpl = _HIST_TEMPLATES[tier]
        coloc_tpl = _HIST_TEMPLATES.get(f"{tier}_coloc")
        for gi in range(hw["n"]):
            g = str(gi)
            ext_gib, ext_util, _ = COLLEAGUES.get((h, g), (0.0, 0.0, ""))
            if ext_gib >= 25.0:
                # Colleague-occupied shared GPUs: leave mostly external, add 1–2 opportunistic light evals in low-util windows.
                if gi == 1 and hours >= 8:
                    for off_h in (hours - 4.0, hours - 14.0):
                        if off_h > 1.5:
                            t0 = now - off_h * 3600
                            t1 = min(cutoff_ts, t0 + 2.2 * 3600)
                            nm = f"shared-eval-g{gi}-{next(seq):02d}"
                            hist_jobs.append((h, g, t0, t1, nm, "nlp", 14.0, 4, 34.0))
                continue

            # Primary track: back-to-back runs spanning the full window with realistic 3–12 min gaps between jobs.
            cur = start_ts + rng.uniform(0, 600)
            phase = (gi * 3 + len(h)) % len(primary_tpl)
            step = 0
            while cur < cutoff_ts - 900:
                pref, line, vram, dur_h, cpu = primary_tpl[(phase + step) % len(primary_tpl)]
                step += 1
                dur_s = dur_h * 3600 * rng.uniform(0.75, 1.25)
                t1 = min(cutoff_ts, cur + dur_s)
                if t1 - cur < 900:
                    break
                nm = f"{pref}-r{next(seq):02d}"
                hist_jobs.append((h, g, cur, t1, nm, line, round(vram * rng.uniform(0.9, 1.08), 1), cpu, rng.uniform(82, 96)))
                cur = t1 + rng.uniform(180, 660)

            # Secondary co-located track on big GPUs (80G A800 & 141G H200) -> multi-task stacked Gantt bars!
            if coloc_tpl and (tier == "141g" or gi in (2, 3, 5, 6)):
                cur = start_ts + rng.uniform(1800, 5400)
                cstep = gi
                while cur < cutoff_ts - 1800:
                    pref, line, vram, dur_h, cpu = coloc_tpl[cstep % len(coloc_tpl)]
                    cstep += 1
                    dur_s = dur_h * 3600 * rng.uniform(0.8, 1.2)
                    t1 = min(cutoff_ts, cur + dur_s)
                    if t1 - cur >= 1200:
                        nm = f"{pref}-c{next(seq):02d}"
                        hist_jobs.append((h, g, cur, t1, nm, line, vram, cpu, rng.uniform(14, 24)))
                    cur = t1 + rng.uniform(3600, 7200)

        # CPU lane per host: preprocessing / tokenization / alignment bursts across the 24h window.
        cpu_tpl = _HIST_TEMPLATES["cpu"]
        cur = start_ts + rng.uniform(600, 3600)
        cstep = len(h)
        while cur < cutoff_ts - 1200:
            pref, line, _v, dur_h, cpu = cpu_tpl[cstep % len(cpu_tpl)]
            cstep += 1
            dur_s = dur_h * 3600 * rng.uniform(0.7, 1.25)
            t1 = min(cutoff_ts, cur + dur_s)
            if t1 - cur >= 900:
                nm = f"{pref}-{next(seq):02d}"
                hist_jobs.append((h, None, cur, t1, nm, line, 0.0, min(cpu, hw["cpu"] // 3), 0.0))
            cur = t1 + rng.uniform(1200, 3600)

    # 2. Insert job rows into SQLite.
    for h, g, t0, t1, nm, line, vram, cpu, _u in hist_jobs:
        doc = {
            "name": nm, "attempt": f"{nm}~1", "gpu": g, "gib": vram, "gpu_gib": vram, "gpu_gib_declared": vram,
            "cpu": cpu, "line": line, "card": f"{line}-exp", "t0": t0, "est_h": round((t1 - t0) / 3600, 2),
            "draining": False, "source": "xcluster", "state": "done",
        }
        con.execute("INSERT OR REPLACE INTO job VALUES (?,?,?,?,?,?)", (f"{nm}~1", h, g, t0, t1, json.dumps(doc)))

    # 3. Synthesize consistent 1-minute `frame` and `kpi` rows from the scheduled jobs.
    by_host_gpu: dict[tuple[str, str | None], list[tuple[float, float, str, float, int, float]]] = {}
    for h, g, t0, t1, _nm, line, vram, cpu, util_t in hist_jobs:
        by_host_gpu.setdefault((h, g), []).append((t0, t1, line, vram, cpu, util_t))

    total_cards = sum(hw["n"] for hw in NODES.values())
    total_gib = sum(hw["n"] * hw["total"] for hw in NODES.values())
    t_start_m = int(start_ts // 60) * 60
    t_end_m = int(now // 60) * 60
    frame_rows, kpi_rows = [], []

    for m_idx, tm in enumerate(range(t_start_m, t_end_m + 60, 60)):
        pool_own_gib, pool_used_gib, pool_utils = 0.0, 0.0, []
        pool_running, pool_own_cards, pool_idle_cards = 0, 0, 0
        wave = math.sin(m_idx / 28.0) * 3.5 + math.cos(m_idx / 75.0) * 2.5

        for h, hw in NODES.items():
            fg, h_own, h_other, h_used, h_tot, h_utils, h_run, h_idle = [], 0.0, 0.0, 0.0, 0.0, [], 0, 0
            for gi in range(hw["n"]):
                g = str(gi)
                active = [j for j in by_host_gpu.get((h, g), ()) if j[0] <= tm <= j[1]]
                ext_gib, ext_util, _ = COLLEAGUES.get((h, g), (0.0, 0.0, ""))
                own_by_line: dict[str, float] = {}
                own_gib, own_util = 0.0, 0.0
                for _t0, _t1, line, vram, _cpu, ut in active:
                    own_gib += vram
                    own_by_line[line] = round(own_by_line.get(line, 0.0) + vram, 2)
                    own_util += ut
                own_gib = min(hw["limit"], own_gib)
                other_gib = round(ext_gib * (1.0 + 0.03 * math.sin(m_idx / 19.0 + gi)), 2) if ext_gib else 0.0
                used_gib = min(hw["total"], round(own_gib + other_gib + 0.4, 2))
                util = min(99.0, max(0.0, round(own_util + ext_util + (wave if (active or ext_util) else 0.0) + rng.uniform(-2.0, 2.0), 1)))
                if not active and ext_util < 5.0:
                    util = round(rng.uniform(0.0, 3.0), 1)
                idle = (not active) and util < 10.0
                fg.append({
                    "i": g, "used": used_gib, "total": hw["total"], "own": round(own_gib, 2), "own_by_line": own_by_line,
                    "other": other_gib, "util": util, "idle": idle, "attribution": "booked",
                })
                h_own += own_gib
                h_other += other_gib
                h_used += used_gib
                h_tot += hw["total"]
                h_utils.append(util)
                h_run += len(active)
                h_idle += int(idle)
                pool_own_cards += int(own_gib > 0.05)

            cpu_active = [j for j in by_host_gpu.get((h, None), ()) if j[0] <= tm <= j[1]]
            cpu_own = sum(j[4] for j in cpu_active) + h_run * 3.5
            cpu_pct = min(94.0, round(100.0 * (cpu_own + hw["cpu"] * 0.08) / hw["cpu"] + rng.uniform(-2.5, 2.5), 1))
            mem_used = min(hw["ram"] * 0.82, round(hw["ram"] * 0.14 + h_run * 14.0 + len(cpu_active) * 18.0, 1))
            h_run += len(cpu_active)
            fr = {
                "ts": tm, "source": "xcluster", "resolution_s": 60, "gpus": fg,
                "gpu": round(sum(h_utils) / len(h_utils), 2) if h_utils else 0.0,
                "mem": round(100.0 * h_used / max(1e-9, h_tot), 2),
                "own": round(h_own, 2), "other": round(h_other, 2),
                "own_cards": sum(1 for g in fg if g["own"] > 0.05),
                "cpu": max(4.0, cpu_pct), "memory": round(100.0 * mem_used / hw["ram"], 2),
                "running": h_run, "idle": h_idle, "n": hw["n"], "gib": round(h_tot, 1),
                "reasons": {}, "stream_ts": tm, "source_ts": tm, "cores": hw["cpu"],
                "memory_used_gib": mem_used, "memory_total_gib": hw["ram"], "job_source_known": True,
                "job_line_reservations": {}, "job_reservations": {}, "cpu_own": round(min(hw["cpu"], cpu_own), 1),
                "allowed_gpus": [str(i) for i in range(hw["n"])],
            }
            frame_rows.append((h, tm, json.dumps(fr, ensure_ascii=False)))
            pool_own_gib += h_own
            pool_used_gib += h_used
            pool_utils.extend(h_utils)
            pool_running += h_run
            pool_idle_cards += h_idle

        kpi = {
            "alerts": 0, "available_cards": total_cards, "available_gib": round(total_gib, 1), "backfill": 0,
            "colab_total_gib": 0.0, "colab_used_gib": 0.0, "coverage": len(NODES), "idle_cards": pool_idle_cards,
            "notified": 0, "own_cards": pool_own_cards, "own_gib": round(pool_own_gib, 1),
            "placeable_gib": round(max(0.0, total_gib - pool_used_gib), 1),
            "pool_mem_pct": round(100.0 * pool_used_gib / max(1e-9, total_gib), 1),
            "pool_util": round(sum(pool_utils) / max(1, len(pool_utils)), 1),
            "queued": 3 + (m_idx % 4), "running": pool_running, "total_cards": total_cards,
            "waiting_dep": 2 + (m_idx % 2),
        }
        kpi_rows.append((tm, json.dumps(kpi)))

    con.executemany("INSERT OR REPLACE INTO frame VALUES (?,?,?)", frame_rows)
    con.executemany("INSERT OR REPLACE INTO kpi VALUES (?,?)", kpi_rows)
    con.commit()
    con.close()
    return len(hist_jobs)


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
    res = cluster_mod.deploy_cluster(cpath, local_only=True, wait_s=10.0)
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
        cluster_mod.stop_cluster(cpath)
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
