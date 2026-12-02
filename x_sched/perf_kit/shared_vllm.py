"""共享 vLLM 启动模板（显式 KV cache 字节上限，禁用贪婪占满整卡）+ 有界 CPU 沙箱并发池。

解决两类 LLM + 沙箱评测根因：
1. vLLM 默认 `--gpu-memory-utilization 0.9` 会提前吃满整张 80G/141G 卡，导致实测 vram_peak 失真且无法并放作业。
   改用显式 `--kv-cache-memory-bytes` + `--enable-prefix-caching`，按实际并发精确预留 KV cache。
2. 多轮 agent 评测常开 32–64 路题间异步并发以喂饱 vLLM，但若同时把 32 个 Python REPL 沙箱直接放开跑，会在
   `--cpu 16` 作业里飙到 20–40 核（如 sm628-rvl-c24）。`BoundedSandboxPool` 将 LLM 异步请求并发与活跃 CPU
   沙箱子进程数解耦，沙箱默认严格钉在 `$XP_CPU` 以内，且隔离 CUDA 与 BLAS 线程。
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from typing import Any, Sequence


_ALLOWED_SYS_TOPS = frozenset({"/usr", "/lib", "/lib64", "/bin", "/sbin"})
_FORBIDDEN_SUBROOTS = frozenset({"/private/tmp", "/private/var"})


def _is_forbidden_mount_root(path: str) -> bool:
    norm = os.path.normpath(path)
    if norm in _FORBIDDEN_SUBROOTS:
        return True
    parts = [p for p in norm.split("/") if p]
    if len(parts) <= 1 and norm not in _ALLOWED_SYS_TOPS:
        return True
    home = os.path.normpath(os.path.expanduser("~"))
    if norm == home:
        return True
    if len(parts) == 2 and parts[0] in ("home", "Users"):
        return True
    return False


def _expand_symlink_hops(seed_path: str, *, max_hops: int = 40) -> list[str]:
    """逐跳展开路径自身及所有父目录组件的软链链条，保留全部中间跳（防 WHU NAS .envpack 两跳软链在 bwrap 内断链）。"""
    if not seed_path:
        return []
    cur = os.path.abspath(seed_path)
    seen: set[str] = set()
    hops: list[str] = []
    for _ in range(max_hops):
        if cur in seen:
            break
        seen.add(cur)
        hops.append(cur)
        # 1) 优先展开末端自身软链（保持调用方原词法目录前缀，确保相对路径 ../../ 在 bwrap 同前缀挂载树内不断链）
        if os.path.islink(cur):
            try:
                target = os.readlink(cur)
                cur = target if os.path.isabs(target) else os.path.normpath(os.path.join(os.path.dirname(cur), target))
                continue
            except OSError:
                break
        # 2) 再从左到右展开父目录组件软链（覆盖目录级软链如 /storage/data -> /mnt/nas）
        parts = [p for p in cur.split("/") if p]
        jumped = False
        prefix = ""
        for idx, seg in enumerate(parts):
            prefix = prefix + "/" + seg
            if os.path.islink(prefix):
                if prefix not in seen:
                    hops.append(prefix)
                try:
                    target = os.readlink(prefix)
                except OSError:
                    break
                resolved = target if os.path.isabs(target) else os.path.normpath(
                    os.path.join(os.path.dirname(prefix), target)
                )
                rest = "/" + "/".join(parts[idx + 1:]) if idx + 1 < len(parts) else ""
                cur = os.path.normpath(resolved + rest)
                jumped = True
                break
        if not jumped:
            break
    return hops


def _install_root_for_hop(path: str) -> str | None:
    """将可执行文件或软链节点归并到所属 Python/工具链安装根目录，同时严禁上卷到宽泛用户主目录或盘根。"""
    norm = os.path.normpath(path)
    if not os.path.lexists(norm):
        return None
    # 若是文件或指向文件的软链，先取所在目录
    is_dir = os.path.isdir(norm) and not os.path.islink(norm)
    d = norm if is_dir else os.path.dirname(norm)
    if os.path.basename(d) in ("bin", "sbin", "lib", "lib64", "libexec", "include", "Scripts"):
        parent = os.path.dirname(d)
        if parent and not _is_forbidden_mount_root(parent):
            d = parent
    if _is_forbidden_mount_root(d):
        return None
    return d


def bwrap_mounts(
    python_exe: str | None = None,
    *,
    extra_paths: Sequence[str] = (),
    include_system: bool = True,
) -> list[str]:
    """返回 bwrap 沙箱运行 Python 所需的去重只读挂载目录列表（覆盖多跳软链中间目录与 pyvenv.cfg base home）。

    解决 SF-20261202-0008-90d6：WHU NAS `.envpack` 等虚拟环境存在两跳及以上软链
    （`env/bin/python -> .envpack/python/cpython-3.10-.../bin/python3.10 -> cpython-3.10.12-...`），
    仅挂载 `sys.prefix` 与 `realpath(sys.base_prefix)` 会漏掉中间软链目录导致 `execvp: No such file or directory`。
    """
    py = python_exe or os.environ.get("XP_PY") or sys.executable
    seeds: list[str] = [py]
    if python_exe is None or os.path.abspath(py) == os.path.abspath(sys.executable):
        for attr in ("prefix", "base_prefix", "exec_prefix", "base_exec_prefix"):
            val = getattr(sys, attr, None)
            if val:
                seeds.append(str(val))
    # 解析虚拟环境 pyvenv.cfg 的 home = <dir>（兼容跨环境传入 python_exe）
    cand_venv = os.path.dirname(os.path.dirname(os.path.abspath(py)))
    for cfg_dir in (cand_venv, os.path.abspath(py)):
        cfg_p = os.path.join(cfg_dir, "pyvenv.cfg")
        if os.path.isfile(cfg_p):
            try:
                with open(cfg_p, encoding="utf-8", errors="ignore") as fh:
                    for ln in fh:
                        key, sep, val = ln.partition("=")
                        if sep and key.strip() in ("home", "base-prefix", "base-exec-prefix"):
                            v = val.strip()
                            if v:
                                seeds.append(v)
            except OSError:
                pass
    seeds.extend(str(x) for x in extra_paths if x)

    raw_roots: list[str] = []
    if include_system:
        for sys_p in ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc/alternatives", "/etc/ssl", "/etc/resolv.conf"):
            if os.path.lexists(sys_p):
                raw_roots.append(sys_p)
    for seed in seeds:
        for hop in _expand_symlink_hops(seed):
            root = _install_root_for_hop(hop)
            if root:
                raw_roots.append(root)

    # 保序去重（系统顶层目录如 /usr 不吞并独立挂载分区的子路径，避免跨文件系统非递归 ro-bind 漏挂）
    sys_tops = frozenset({"/usr", "/lib", "/lib64", "/bin", "/sbin"})
    dedup: list[str] = []
    for r in raw_roots:
        if r in dedup:
            continue
        if any(p not in sys_tops and r.startswith(p.rstrip("/") + "/") for p in dedup):
            continue
        dedup = [ex for ex in dedup if r in sys_tops or not ex.startswith(r.rstrip("/") + "/")]
        dedup.append(r)
    return dedup


bwrap_python_ro_mounts = bwrap_mounts


def bwrap_ro_bind_args(
    python_exe: str | None = None,
    *,
    extra_paths: Sequence[str] = (),
    include_system: bool = True,
) -> list[str]:
    """生成可直接拼入 `bwrap` 命令行的 `['--ro-bind', p, p, ...]` 参数列表。"""
    args: list[str] = []
    for m in bwrap_mounts(python_exe, extra_paths=extra_paths, include_system=include_system):
        args.extend(["--ro-bind", m, m])
    return args


def pack_dir_tar_zst(src_dir: str, out_archive: str | None = None) -> str:
    """将含数万小文件的目录（如 `toolbox` / `site-packages`）一次性顺序打包为单文件 `.tar.zst`（无 zstd 时回退 `.tar.gz`）。"""
    import hashlib
    import shutil
    import tarfile

    src = os.path.abspath(src_dir)
    if not os.path.isdir(src):
        raise FileNotFoundError(f"src_dir is not a directory: {src}")
    has_zstd = shutil.which("zstd") is not None
    if out_archive is None:
        ext = ".tar.zst" if has_zstd else ".tar.gz"
        out_archive = src.rstrip("/") + ext
    out = os.path.abspath(out_archive)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = f"{out}.tmp.{os.getpid()}"
    parent, base = os.path.dirname(src), os.path.basename(src)
    try:
        if out.endswith(".zst") and has_zstd:
            cmd = f"tar -cf - -C { subprocess.list2cmdline([parent]) } { subprocess.list2cmdline([base]) } | zstd -1 -T2 -q -o { subprocess.list2cmdline([tmp]) }"
            r = subprocess.run(["bash", "-c", f"set -o pipefail; {cmd}"], capture_output=True, text=True, timeout=600)
            if r.returncode != 0:
                raise RuntimeError(f"pack_dir_tar_zst failed: {r.stderr.strip()}")
        else:
            mode = "w:gz" if out.endswith((".tar.gz", ".tgz")) else "w"
            with tarfile.open(tmp, mode=mode) as tf:
                tf.add(src, arcname=base)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    _ = hashlib.sha256  # keep stdlib import local
    return out


def stage_bundle_to_local_tmp(
    src_path: str,
    *,
    cache_root: str = "/tmp/xk-local-bundles",
) -> str:
    """将单文件归档（`.tar.zst` / `.tar.gz` / `.tar`，或同名旁路归档的目录）经跨进程 `flock` 一次性解压至本机 `/tmp`。

    解决 SF-20261202-0124-02dd：避免多分片在共享 NAS 上并发 `cp -a` 数万小文件（`toolbox`/`site-packages`）
    引发 7+ 分钟 NFS 元数据风暴。若传入目录且同路径旁存在 `<dir>.tar.zst` 或 `<dir>.tar.gz`，自动优先走单文件顺序流解压。
    """
    import fcntl
    import hashlib
    import shutil
    import tarfile

    cand = os.path.abspath(src_path)
    if os.path.isdir(cand):
        for ext in (".tar.zst", ".tar.gz", ".tgz", ".tar"):
            if os.path.isfile(cand.rstrip("/") + ext):
                cand = cand.rstrip("/") + ext
                break
    if not os.path.exists(cand):
        raise FileNotFoundError(f"bundle source not found: {cand}")

    st = os.stat(cand)
    sig_raw = f"{cand}|{st.st_size}|{st.st_mtime_ns}"
    sig = hashlib.sha1(sig_raw.encode("utf-8")).hexdigest()[:12]
    stem = os.path.basename(cand.rstrip("/"))
    for suf in (".tar.zst", ".tar.gz", ".tgz", ".tar"):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
            break

    os.makedirs(cache_root, exist_ok=True)
    dest = os.path.join(cache_root, f"{stem}-{sig}")
    ready = os.path.join(dest, ".xk_ready")
    lock_p = os.path.join(cache_root, f".{stem}-{sig}.lock")

    def _touch_tree(root_dir: str) -> int:
        count = 0
        now_ns = time.time_ns()
        for rdir, dnames, fnames in os.walk(root_dir):
            try:
                os.utime(rdir, ns=(now_ns, now_ns))
            except OSError:
                pass
            for dn in dnames:
                p_d = os.path.join(rdir, dn)
                try:
                    os.utime(p_d, ns=(now_ns, now_ns), follow_symlinks=False)
                except (OSError, NotImplementedError):
                    pass
            for fn in fnames:
                if fn == ".xk_ready":
                    continue
                count += 1
                p_f = os.path.join(rdir, fn)
                try:
                    os.utime(p_f, ns=(now_ns, now_ns), follow_symlinks=False)
                except (OSError, NotImplementedError):
                    pass
        return count

    def _ready_intact(dest_dir: str, ready_file: str) -> bool:
        if not os.path.isfile(ready_file) or not os.path.isdir(dest_dir):
            return False
        try:
            with open(ready_file, encoding="utf-8") as _rf:
                raw = _rf.read().strip()
            meta = json.loads(raw) if raw.startswith("{") else None
        except (OSError, ValueError):
            meta = None
        if not isinstance(meta, dict) or meta.get("sig") != sig_raw or "n_files" not in meta:
            return False
        # 若距上次刷新已超 1 小时，或需核验宿主机 tmpwatch/tmpreaper 是否按旧 mtime 删空了部分文件（SF-20261202-0551-9a07），
        # 核对文件总数；一致则顺手刷新 mtime，不一致则判失效触发完整重解压。
        actual = sum(len([f for f in fs if f != ".xk_ready"]) for _, _, fs in os.walk(dest_dir))
        if actual != int(meta["n_files"]):
            return False
        if time.time() - float(meta.get("ts") or 0) >= 3600:
            _touch_tree(dest_dir)
            try:
                meta["ts"] = round(time.time(), 2)
                with open(ready_file, "w", encoding="utf-8") as rf:
                    json.dump(meta, rf)
            except OSError:
                pass
        return True

    with open(lock_p, "w", encoding="utf-8") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not _ready_intact(dest, ready):
            part = f"{dest}.part.{os.getpid()}"
            if os.path.exists(part):
                shutil.rmtree(part, ignore_errors=True)
            os.makedirs(part, exist_ok=True)
            if os.path.isfile(cand):
                if cand.endswith(".zst"):
                    q_c = subprocess.list2cmdline([cand])
                    q_p = subprocess.list2cmdline([part])
                    r = subprocess.run(
                        ["bash", "-c", f"set -o pipefail; zstd -dc -q {q_c} | tar -m -xf - -C {q_p}"],
                        capture_output=True,
                        text=True,
                        timeout=600,
                    )
                    if r.returncode != 0:
                        shutil.rmtree(part, ignore_errors=True)
                        raise RuntimeError(f"zstd extract failed: {r.stderr.strip()}")
                else:
                    with tarfile.open(cand, mode="r:*") as tf:
                        tf.extractall(part)
            else:
                # 兜底：若尚未预打 .tar.zst，也用单次顺序 tar 管道代替逐文件 cp -a 减少元数据往返，并加 -m 刷新 mtime
                parent, base = os.path.dirname(cand), os.path.basename(cand)
                q_par = subprocess.list2cmdline([parent])
                q_base = subprocess.list2cmdline([base])
                q_part = subprocess.list2cmdline([part])
                r = subprocess.run(
                    ["bash", "-c", f"set -o pipefail; tar -cf - -C {q_par} {q_base} | tar -m -xf - -C {q_part}"],
                    capture_output=True,
                    text=True,
                    timeout=600,
                )
                if r.returncode != 0:
                    shutil.rmtree(part, ignore_errors=True)
                    raise RuntimeError(f"tar stream stage failed: {r.stderr.strip()}")
            n_files = _touch_tree(part)
            with open(os.path.join(part, ".xk_ready"), "w", encoding="utf-8") as rf:
                json.dump({"sig": sig_raw, "n_files": n_files, "ts": round(time.time(), 2)}, rf)
            if os.path.exists(dest):
                shutil.rmtree(dest, ignore_errors=True)
            os.replace(part, dest)

    entries = [x for x in os.listdir(dest) if x != ".xk_ready"]
    if len(entries) == 1 and os.path.isdir(os.path.join(dest, entries[0])):
        return os.path.join(dest, entries[0])
    return dest


def recommend_kv_cache_gib(
    alloc_gib: float,
    model_weights_gib: float,
    *,
    overhead_gib: float = 3.5,
) -> float:
    """按调度分配显存 `alloc_gib`（如 `--gpu-gib 65`）与模型权重体积计算安全的显式 KV cache GiB。

    防止在 H200/A800 共享卡上仅靠 `--gpu-memory-utilization` 把同卡邻租户显存算进自身扣减导致
    `Available KV cache memory: -23 GiB` 秒退（SF-20261129-2102-d032, SF-20261130-0411-237b）。
    """
    budget = float(alloc_gib) - float(model_weights_gib) - float(overhead_gib)
    if budget < 1.0:
        raise ValueError(
            f"alloc_gib={alloc_gib} 不足以容纳 model_weights_gib={model_weights_gib} + overhead_gib={overhead_gib} + >=1 GiB KV cache"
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
        # vLLM still validates free-memory >= utilization*total even when an
        # explicit KV byte cap is given.  Callers pass alloc/total so the check
        # matches the scheduler reservation instead of greedy 0.9 of the card.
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


def discover_sibling_journals(
    journal_path: str,
    *,
    work_dir: str | None = None,
    sibling_glob: str = "xk_work-*",
) -> list[str]:
    """Find sibling prediction journal files under peer work roots on a shared filesystem.

    Given `/shared/xk_work-node-b/runs/exp1/predictions.journal.jsonl`, locates all existing
    `/shared/xk_work-*/runs/exp1/predictions.journal.jsonl` files sorted by mtime ascending,
    with `journal_path` itself always placed last so local entries win on key collision.
    """
    import fnmatch

    target = os.path.abspath(os.path.expanduser(str(journal_path)))
    wdir = os.path.abspath(os.path.expanduser(str(work_dir or os.environ.get("XP_WORK") or ""))) if (work_dir or os.environ.get("XP_WORK")) else ""
    work_root = ""
    if wdir and (target == wdir or target.startswith(wdir + os.sep)) and fnmatch.fnmatch(os.path.basename(wdir), sibling_glob):
        work_root = wdir
    else:
        cur = os.path.dirname(target)
        while cur and cur != os.path.dirname(cur):
            if fnmatch.fnmatch(os.path.basename(cur), sibling_glob):
                work_root = cur
                break
            cur = os.path.dirname(cur)

    siblings: list[tuple[float, str]] = []
    if work_root:
        parent = os.path.dirname(work_root)
        rel = os.path.relpath(target, work_root)
        try:
            for entry in sorted(os.listdir(parent)):
                if not fnmatch.fnmatch(entry, sibling_glob):
                    continue
                cand_root = os.path.join(parent, entry)
                if not os.path.isdir(cand_root):
                    continue
                cand = os.path.abspath(os.path.join(cand_root, rel))
                if cand == target or not os.path.isfile(cand):
                    continue
                try:
                    mt = os.path.getmtime(cand)
                except OSError:
                    mt = 0.0
                siblings.append((mt, cand))
        except OSError:
            pass
    siblings.sort(key=lambda x: (x[0], x[1]))
    out = [p for _, p in siblings]
    if os.path.isfile(target):
        out.append(target)
    return out


def load_resumed_predictions(
    journal_path: str,
    *,
    key_field: str | Any = "id",
    work_dir: str | None = None,
    sibling_glob: str = "xk_work-*",
    backfill: bool = False,
) -> tuple[dict[Any, dict[str, Any]], dict[str, Any]]:
    """Load completed prediction records from `journal_path` and any shared-NAS sibling `xk_work-*` journals.

    Corrupt or truncated trailing JSONL lines are skipped safely. When `backfill=True`, entries
    recovered solely from sibling journals are atomically appended to `journal_path` so local
    downstream consumers see a complete unified journal.
    """
    target = os.path.abspath(os.path.expanduser(str(journal_path)))
    files = discover_sibling_journals(target, work_dir=work_dir, sibling_glob=sibling_glob)
    get_key = key_field if callable(key_field) else (lambda rec: rec.get(key_field))

    merged: dict[Any, dict[str, Any]] = {}
    local_keys: set[Any] = set()
    sibling_files: list[str] = []
    from_siblings = 0
    bad_lines = 0

    for fp in files:
        is_local = os.path.abspath(fp) == target
        if not is_local:
            sibling_files.append(fp)
        try:
            with open(fp, encoding="utf-8", errors="replace") as fh:
                for raw in fh:
                    s = raw.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except ValueError:
                        bad_lines += 1
                        continue
                    if not isinstance(rec, dict):
                        continue
                    k = get_key(rec)
                    if k is None:
                        continue
                    if is_local:
                        local_keys.add(k)
                        merged[k] = rec
                    else:
                        if k not in merged:
                            from_siblings += 1
                        merged[k] = rec
        except OSError:
            continue

    backfilled = 0
    if backfill and sibling_files:
        to_write = [rec for k, rec in merged.items() if k not in local_keys]
        if to_write:
            os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
            with open(target, "a", encoding="utf-8") as fh:
                for rec in to_write:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            backfilled = len(to_write)

    stats = {
        "target": target,
        "scanned_files": files,
        "sibling_files": sibling_files,
        "merged_from_siblings": from_siblings,
        "backfilled": backfilled,
        "bad_lines": bad_lines,
        "total_loaded": len(merged),
    }
    return merged, stats


def append_prediction_journal(journal_path: str, record: dict[str, Any], *, fsync: bool = True) -> None:
    """Append one JSONL prediction record with flush (+ optional fsync) for crash-safe streaming."""
    target = os.path.abspath(os.path.expanduser(str(journal_path)))
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    with open(target, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()
        if fsync:
            os.fsync(fh.fileno())


stream_predictions_resume = load_resumed_predictions
