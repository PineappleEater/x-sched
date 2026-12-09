"""Simulated ML workloads for the live demo lab (`x-sched demo --live`).

Each process behaves like a real training / evaluation / preprocessing job from the scheduler's point of view:
it runs under the agent with the real job environment (`CUDA_VISIBLE_DEVICES`, `XP_GPU_GIB`, `JOB_PROGRESS`, ...),
prints realistic logs, writes the structured progress file the agent reads, and reports its (emulated) GPU memory and
utilization to the lab's GPU emulator, which publishes them to the agent through the standard `statusfile:` GPU source.
No real GPU work is done; the processes mostly sleep.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

KINDS = ("train", "evaluate", "preprocess")


def _atomic_write(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(tmp, path)


class GpuReport:
    """Publishes this process's emulated per-GPU memory/utilization for the lab GPU emulator."""

    def __init__(self, host: str, gpus: list[str]):
        lab = os.environ.get("XS_LAB_DIR", "")
        self.path = Path(lab) / "gpu-sim" / host / f"{os.getpid()}.json" if (lab and gpus) else None
        self.gpus = gpus
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def publish(self, mem_gib: float, util: float) -> None:
        if not self.path:
            return
        row = {"mem_mib": round(mem_gib * 1024, 1), "util": round(max(0.0, min(100.0, util)), 1)}
        _atomic_write(self.path, {"ts": time.time(), "pid": os.getpid(), "gpus": {g: row for g in self.gpus}})

    def clear(self) -> None:
        if self.path:
            try:
                self.path.unlink()
            except OSError:
                pass


def _progress(done: float, total: float, t0: float, stage: str, metrics: dict) -> None:
    p = os.environ.get("JOB_PROGRESS")
    if not p:
        return
    try:
        _atomic_write(Path(p), {"done": round(done, 2), "total": total, "ts": time.time(), "t0": t0, "stage": stage, "metrics": metrics})
    except OSError:
        pass


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def main(kind: str, argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=f"{kind}.py")
    ap.add_argument("--model", default={"train": "llama3-8b", "evaluate": "llama3-8b", "preprocess": "c4-en"}.get(kind, "model"))
    ap.add_argument("--task", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", default="2e-4")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minutes", type=float, default=0.0, help="Wall-clock duration (default: derived from the job name)")
    ap.add_argument("--dataloader-bound", action="store_true", help="Starve the GPU (single-worker dataloader)")
    ap.add_argument("--shards", type=int, default=32)
    args, _unknown = ap.parse_known_args(argv)

    job = os.environ.get("XP_JOB", f"{kind}-local")
    host = os.environ.get("XP_MACHINE", "local")
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()]
    gib = float(os.environ.get("XP_GPU_GIB") or 0.0)
    speed = float(os.environ.get("XS_LAB_SPEED") or 1.0)
    rng = random.Random(int(hashlib.sha256(job.encode()).hexdigest()[:8], 16))
    minutes = args.minutes or {"train": rng.uniform(5, 12), "evaluate": rng.uniform(2, 4), "preprocess": rng.uniform(2, 5)}[kind]
    duration = max(2.0, minutes * 60.0 / max(0.05, speed))
    rep = GpuReport(host, gpus if kind != "preprocess" else [])

    stop = {"sig": None}

    def _on_term(signum, _frame):
        stop["sig"] = signum

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    t0 = time.time()
    target_mem = gib * rng.uniform(0.74, 0.93) if gib else 0.0
    util_hi = rng.uniform(6, 12) if args.dataloader_bound else {"train": rng.uniform(86, 98), "evaluate": rng.uniform(58, 76)}.get(kind, 0.0)
    world = max(1, len(gpus))
    dev = ",".join(f"cuda:{i}" for i in range(world)) if gpus else "cpu"

    try:
        if kind == "preprocess":
            _log(f"[{job}] tokenizing {args.model} into {args.shards} shards on {os.environ.get('XP_CPU', '?')} CPU workers")
            total = float(args.shards)
            per = duration / total
            for s in range(1, args.shards + 1):
                if stop["sig"]:
                    break
                time.sleep(per)
                docs = rng.randint(180_000, 240_000)
                _log(f"shard {s:03d}/{args.shards}  docs={docs:,}  tokens={docs * rng.randint(410, 520) / 1e6:.1f}M")
                _progress(s, total, t0, "tokenize", {"shard": s})
            if not stop["sig"]:
                _log(f"wrote {args.shards} shards to $XP_WORK/data/{args.model}-tok/  ok")
        else:
            _log(f"[{job}] host={host} devices={dev} world_size={world} vram_budget={gib:g}GiB")
            _log(f"loading {args.model} weights (bf16) ...")
            load_s = min(5.0, duration * 0.05)
            steps_load = 4
            for i in range(1, steps_load + 1):
                if stop["sig"]:
                    break
                time.sleep(load_s / steps_load)
                rep.publish(target_mem * (0.55 + 0.45 * i / steps_load), 20.0 + 14.0 * i)
                _progress(0, 1, t0, "loading", {})
                if i in (1, 2, 4):
                    shard = 1 if i == 1 else (2 if i == 2 else 3)
                    _log(f"  loaded shard {shard}/3  ({target_mem * shard / 3:.1f} GiB on device)")
            if kind == "train":
                total_steps = args.epochs * 1000
                _log(f"starting training: epochs={args.epochs} steps={total_steps} lr={args.lr} seed={args.seed}"
                     + ("  num_workers=1" if args.dataloader_bound else "  num_workers=8"))
            else:
                total_steps = 400
                _log(f"evaluating {args.task or 'held-out'} split: {total_steps} batches")
            body = max(1.0, duration - load_s - 3.0)
            loss = rng.uniform(2.3, 2.9)
            last_log = 0.0
            tok_s = rng.uniform(28, 46) * world * (0.12 if args.dataloader_bound else 1.0)
            while True:
                if stop["sig"]:
                    break
                el = time.time() - t0 - load_s
                frac = min(1.0, max(0.0, el / body))
                step = int(frac * total_steps)
                util = util_hi + rng.uniform(-3, 3) if not args.dataloader_bound else util_hi * rng.uniform(0.5, 1.4)
                rep.publish(target_mem * (0.985 + 0.015 * math.sin(el / 7.0)), util)
                if kind == "train":
                    loss = max(0.6, loss * (1 - 0.0009) + rng.uniform(-0.006, 0.006))
                    metrics = {"loss": round(loss, 4), "tok_s_k": round(tok_s, 1)}
                    if time.time() - last_log >= 2.5:
                        ep = min(args.epochs, step // 1000 + 1)
                        _log(f"epoch {ep}/{args.epochs}  step {step:>5}/{total_steps}  loss {loss:.4f}  lr {args.lr}  "
                             f"{tok_s * rng.uniform(0.95, 1.05):.1f}k tok/s")
                        last_log = time.time()
                    _progress(step, total_steps, t0, "train", metrics)
                else:
                    acc = 0.61 + 0.2 * frac + rng.uniform(-0.01, 0.01)
                    metrics = {"acc": round(acc, 4)}
                    if time.time() - last_log >= 3.0:
                        _log(f"batch {step:>4}/{total_steps}  running_acc {acc:.4f}")
                        last_log = time.time()
                    _progress(step, total_steps, t0, "eval", metrics)
                if frac >= 1.0:
                    break
                time.sleep(1.0)
            if not stop["sig"]:
                if kind == "train":
                    _log(f"saved checkpoint -> $XP_WORK/ckpt/{job}/last.safetensors  final_loss {loss:.4f}")
                else:
                    _log(f"done: {args.task or 'held-out'} accuracy {0.81 + rng.uniform(-0.02, 0.02):.4f}")
    finally:
        rep.clear()
    if stop["sig"]:
        _log(f"received signal {stop['sig']}, exiting cleanly")
        return 143
    return 0


def cli() -> int:
    """Entry used by the thin `train.py` / `evaluate.py` / `preprocess.py` wrappers in the lab work directory."""
    kind = Path(sys.argv[0]).stem
    return main(kind if kind in KINDS else "train", sys.argv[1:])


if __name__ == "__main__":
    sys.exit(cli())
