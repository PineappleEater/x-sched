"""共享 vLLM 启动模板（显式 KV cache 字节上限，禁用贪婪占满整卡）+ 有界 CPU 沙箱并发池。

解决两类 LLM + 沙箱评测根因：
1. vLLM 默认 `--gpu-memory-utilization 0.9` 会提前吃满整张 80G/141G 卡，导致实测 vram_peak 失真且无法并放作业。
   改用显式 `--kv-cache-memory-bytes` + `--enable-prefix-caching`，按实际并发精确预留 KV cache。
2. 多轮 agent 评测常开 32–64 路题间异步并发以喂饱 vLLM，但若同时把 32 个 Python REPL 沙箱直接放开跑，会在
   `--cpu 16` 作业里飙到 20–40 核（如 exp-batch-rvl-c24）。`BoundedSandboxPool` 将 LLM 异步请求并发与活跃 CPU
   沙箱子进程数解耦，沙箱默认严格钉在 `$XP_CPU` 以内，且隔离 CUDA 与 BLAS 线程。
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import threading
import time
from typing import Any, Sequence


def recommend_kv_cache_gib(
    alloc_gib: float,
    model_weights_gib: float,
    *,
    overhead_gib: float = 3.5,
) -> float:
    """Compute safe explicit KV cache GiB from scheduler VRAM grant and model weight footprint."""
    budget = float(alloc_gib) - float(model_weights_gib) - float(overhead_gib)
    if budget < 1.0:
        raise ValueError(
            f"alloc_gib={alloc_gib} insufficient for model_weights_gib={model_weights_gib} + overhead_gib={overhead_gib} + >=1 GiB KV cache"
        )
    return round(budget, 2)


def build_vllm_cmd(
    model: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    kv_cache_gib: float = 12.0,
    max_model_len: int = 8192,
    max_num_seqs: int = 32,
    tp: int = 1,
    dtype: str = "bfloat16",
    prefix_cache: bool = True,
    served_model_name: str | None = None,
    python_exe: str | None = None,
    gpu_memory_utilization: float | None = None,
    alloc_gib: float | None = None,
    card_total_gib: float | None = None,
    extra: Sequence[str] = (),
) -> list[str]:
    """生成标准化 vLLM OpenAI server 命令（显式 `--kv-cache-memory-bytes`，禁止贪婪整卡预占）。"""
    if kv_cache_gib <= 0:
        raise ValueError("kv_cache_gib must be > 0")
    if gpu_memory_utilization is None and alloc_gib is not None and card_total_gib and card_total_gib > 0:
        gpu_memory_utilization = min(0.88, max(0.05, (float(alloc_gib) * 0.92) / float(card_total_gib)))
    if gpu_memory_utilization is not None:
        u = float(gpu_memory_utilization)
        if not (0.0 < u <= 0.9):
            raise ValueError("gpu_memory_utilization must be in (0, 0.9]")
    py = python_exe or os.environ.get("XP_PY") or "python3"
    kv_bytes = int(round(float(kv_cache_gib) * (1024**3)))
    cmd = [
        py, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(model),
        "--host", str(host),
        "--port", str(int(port)),
        "--dtype", str(dtype),
        "--tensor-parallel-size", str(int(tp)),
        "--max-model-len", str(int(max_model_len)),
        "--max-num-seqs", str(int(max_num_seqs)),
        "--kv-cache-memory-bytes", str(kv_bytes),
    ]
    if gpu_memory_utilization is not None:
        cmd.extend(["--gpu-memory-utilization", f"{float(gpu_memory_utilization):.4f}"])
    if prefix_cache:
        cmd.append("--enable-prefix-caching")
    if served_model_name:
        cmd.extend(["--served-model-name", str(served_model_name)])
    for tok in extra:
        if str(tok).startswith("--gpu-memory-utilization"):
            raise ValueError("禁止在共享模板中使用贪婪 --gpu-memory-utilization；请改调 kv_cache_gib")
        cmd.append(str(tok))
    return cmd


def _sandbox_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.update({
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    if extra_env:
        env.update(extra_env)
    return env


def _default_sandbox_cap() -> int:
    raw = os.environ.get("XP_CPU")
    if raw:
        try:
            return max(1, int(float(raw)))
        except ValueError:
            pass
    return max(1, int(os.cpu_count() or 4))


class BoundedSandboxPool:
    """有界 CPU 沙箱并发执行器（同步/异步双接口），自动对齐 `$XP_CPU` 并隔离 GPU/BLAS 线程。"""

    def __init__(self, max_cpu_workers: int | None = None, timeout_s: float = 60.0):
        self.max_cpu_workers = max(1, int(max_cpu_workers)) if max_cpu_workers is not None else _default_sandbox_cap()
        self.timeout_s = float(timeout_s)
        self._sem_sync = threading.Semaphore(self.max_cpu_workers)
        self._sem_async: asyncio.Semaphore | None = None
        self._lock = threading.Lock()
        self._active = 0
        self.max_active = 0
        self.runs = 0
        self.timeouts = 0
        self.total_s = 0.0

    def _enter_metrics(self) -> None:
        with self._lock:
            self._active += 1
            if self._active > self.max_active:
                self.max_active = self._active

    def _exit_metrics(self, elapsed: float, timed_out: bool) -> None:
        with self._lock:
            self._active -= 1
            self.runs += 1
            self.total_s += elapsed
            if timed_out:
                self.timeouts += 1

    def run_sync(
        self,
        cmd: Sequence[str],
        *,
        input_text: str | None = None,
        cwd: str | None = None,
        timeout_s: float | None = None,
        env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """同步执行一条有界沙箱命令，返回 `{rc, stdout, stderr, elapsed_s, timed_out}`。"""
        tout = self.timeout_s if timeout_s is None else float(timeout_s)
        with self._sem_sync:
            self._enter_metrics()
            t0 = time.perf_counter()
            timed_out = False
            try:
                p = subprocess.run(
                    list(cmd),
                    input=input_text,
                    cwd=cwd,
                    env=_sandbox_env(env),
                    capture_output=True,
                    text=True,
                    timeout=tout,
                )
                out = {"rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr, "timed_out": False}
            except subprocess.TimeoutExpired as e:
                timed_out = True
                out = {
                    "rc": -9,
                    "stdout": e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or ""),
                    "stderr": e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or ""),
                    "timed_out": True,
                }
            elapsed = time.perf_counter() - t0
            self._exit_metrics(elapsed, timed_out)
            out["elapsed_s"] = round(elapsed, 4)
            return out

    async def run_async(
        self,
        cmd: Sequence[str],
        *,
        input_text: str | None = None,
        cwd: str | None = None,
        timeout_s: float | None = None,
        env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """异步执行一条有界沙箱命令（可与 32–64 路并发 vLLM 请求配合，同时把活跃 CPU 沙箱钉在 `max_cpu_workers`）。"""
        if self._sem_async is None:
            self._sem_async = asyncio.Semaphore(self.max_cpu_workers)
        tout = self.timeout_s if timeout_s is None else float(timeout_s)
        async with self._sem_async:
            self._enter_metrics()
            t0 = time.perf_counter()
            timed_out = False
            proc = await asyncio.create_subprocess_exec(
                *map(str, cmd),
                stdin=asyncio.subprocess.PIPE if input_text is not None else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
                env=_sandbox_env(env),
            )
            try:
                raw_in = input_text.encode("utf-8") if input_text is not None else None
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(raw_in), timeout=tout)
                out = {
                    "rc": int(proc.returncode or 0),
                    "stdout": stdout_b.decode("utf-8", "replace"),
                    "stderr": stderr_b.decode("utf-8", "replace"),
                    "timed_out": False,
                }
            except asyncio.TimeoutError:
                timed_out = True
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
                out = {"rc": -9, "stdout": "", "stderr": f"sandbox timeout after {tout}s", "timed_out": True}
            elapsed = time.perf_counter() - t0
            self._exit_metrics(elapsed, timed_out)
            out["elapsed_s"] = round(elapsed, 4)
            return out

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_cpu_workers": self.max_cpu_workers,
                "runs": self.runs,
                "timeouts": self.timeouts,
                "max_active": self.max_active,
                "avg_s": round(self.total_s / self.runs, 4) if self.runs else 0.0,
            }
