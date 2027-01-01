"""perf_kit.shared_vllm: several jobs share one vLLM server."""
import asyncio
import os
import sys
import time
import unittest

from support.home import new_folder

from x_sched.perf_kit import BoundedSandboxPool, build_vllm_cmd
from x_sched.perf_kit.shared_vllm import bwrap_mounts, bwrap_ro_bind_args, pack_dir_tar_zst, stage_bundle_to_local_tmp


class ServerTests(unittest.TestCase):
    def test_build_vllm_cmd_uses_explicit_kv_bytes_and_blocks_greedy_util(self):
        cmd = build_vllm_cmd("Qwen/Qwen3-8B", port=8012, kv_cache_gib=12.0, max_num_seqs=32)
        self.assertIn("--kv-cache-memory-bytes", cmd)
        self.assertIn(str(12 * 1024**3), cmd)
        self.assertIn("--enable-prefix-caching", cmd)
        with self.assertRaises(ValueError):
            build_vllm_cmd("Qwen/Qwen3-8B", extra=["--gpu-memory-utilization", "0.9"])

    def test_bounded_sandbox_pool_caps_concurrency_and_isolates_env(self):
        pool = BoundedSandboxPool(max_cpu_workers=2, timeout_s=5.0)
        py_code = "import os, time; time.sleep(0.08); print(os.environ.get('CUDA_VISIBLE_DEVICES'), os.environ.get('OMP_NUM_THREADS'))"

        async def _go():
            tasks = [pool.run_async([sys.executable, "-c", py_code]) for _ in range(6)]
            return await asyncio.gather(*tasks)

        outs = asyncio.run(_go())
        self.assertEqual(len(outs), 6)
        for o in outs:
            self.assertEqual(o["rc"], 0, o)
            self.assertEqual(o["stdout"].strip(), "1", "CUDA_VISIBLE_DEVICES='' and OMP_NUM_THREADS='1'")
        st = pool.stats()
        self.assertEqual(st["runs"], 6)
        self.assertLessEqual(st["max_active"], 2, f"active sandboxes exceeded cap: {st}")

        # Synchronous timeout guard
        t_out = pool.run_sync([sys.executable, "-c", "import time; time.sleep(2)"], timeout_s=0.1)
        self.assertTrue(t_out["timed_out"])
        self.assertEqual(t_out["rc"], -9)


class BundleTests(unittest.TestCase):
    def test_bwrap_mounts_resolves_multihop_envpack_symlinks(self):
        td = new_folder(self)
        # Simulate shared NAS .envpack two-hop symlink chain:
        # venv/bin/python -> ../../nas/.envpack/python/cpython-3.10-shim/bin/python3.10 -> ../../cpython-3.10.12-real/bin/python3.10
        real_dir = os.path.join(td, "nas", ".envpack", "python", "cpython-3.10.12-real", "bin")
        shim_dir = os.path.join(td, "nas", ".envpack", "python", "cpython-3.10-shim", "bin")
        base_home = os.path.join(td, "nas", ".envpack", "base-stdlib", "bin")
        venv_dir = os.path.join(td, "envs", "sm-vllm", "bin")
        for d in (real_dir, shim_dir, base_home, venv_dir):
            os.makedirs(d, exist_ok=True)
        real_py = os.path.join(real_dir, "python3.10")
        with open(real_py, "w", encoding="utf-8") as fh:
            fh.write("#!/bin/sh\nexit 0\n")
        os.chmod(real_py, 0o755)
        shim_py = os.path.join(shim_dir, "python3.10")
        os.symlink("../../cpython-3.10.12-real/bin/python3.10", shim_py)
        venv_py = os.path.join(venv_dir, "python")
        os.symlink(shim_py, venv_py)
        with open(os.path.join(td, "envs", "sm-vllm", "pyvenv.cfg"), "w", encoding="utf-8") as fh:
            fh.write(f"home = {base_home}\ninclude-system-site-packages = false\n")

        mounts = bwrap_mounts(venv_py, include_system=False)
        expected_venv = os.path.normpath(os.path.join(td, "envs", "sm-vllm"))
        expected_shim = os.path.normpath(os.path.join(td, "nas", ".envpack", "python", "cpython-3.10-shim"))
        expected_real = os.path.normpath(os.path.join(td, "nas", ".envpack", "python", "cpython-3.10.12-real"))
        expected_base = os.path.normpath(os.path.join(td, "nas", ".envpack", "base-stdlib"))
        for exp in (expected_venv, expected_shim, expected_real, expected_base):
            self.assertTrue(
                any(exp == m or exp.startswith(m.rstrip("/") + "/") for m in mounts),
                f"missing hop root {exp} in {mounts}",
            )
        bind_args = bwrap_ro_bind_args(venv_py, include_system=False)
        self.assertEqual(bind_args[:2], ["--ro-bind", mounts[0]])
        self.assertEqual(len(bind_args), 3 * len(mounts))

    def test_pack_and_stage_bundle_to_local_tmp_idempotent(self):
        td = new_folder(self)
        src_tb = os.path.join(td, "nas", "toolbox")
        os.makedirs(os.path.join(src_tb, "pkg"), exist_ok=True)
        os.makedirs(os.path.join(src_tb, "mne"), exist_ok=True)
        for i in range(12):
            with open(os.path.join(src_tb, "pkg", f"mod_{i}.py"), "w", encoding="utf-8") as fh:
                fh.write(f"VAL = {i}\n")
        stub_src = os.path.join(src_tb, "mne", "__init__.pyi")
        with open(stub_src, "w", encoding="utf-8") as fh:
            fh.write("def read_raw() -> None: ...\n")
        # Backdate stub mtime to 30 days ago to simulate old Nov 20 file inside archive
        old_ts = time.time() - 30 * 86400
        os.utime(stub_src, (old_ts, old_ts))

        arc = pack_dir_tar_zst(src_tb)
        self.assertTrue(os.path.isfile(arc))
        cache_dir = os.path.join(td, "local_tmp")
        now_before = time.time()
        # Passing directory automatically discovers sibling .tar.zst/.tar.gz archive
        staged1 = stage_bundle_to_local_tmp(src_tb, cache_root=cache_dir)
        staged2 = stage_bundle_to_local_tmp(arc, cache_root=cache_dir)
        self.assertEqual(staged1, staged2)
        staged_stub = os.path.join(staged1, "mne", "__init__.pyi")
        self.assertTrue(os.path.isfile(staged_stub))
        # tar -m / _touch_tree must refresh extracted file mtime to current time so tmpwatch (>10d) never deletes it
        self.assertGreaterEqual(os.path.getmtime(staged_stub), now_before - 5.0)

        # Simulate tmpwatch deleting mne/__init__.pyi while leaving .xk_ready intact -> next stage self-heals!
        os.remove(staged_stub)
        self.assertFalse(os.path.exists(staged_stub))
        staged3 = stage_bundle_to_local_tmp(arc, cache_root=cache_dir)
        self.assertEqual(staged3, staged1)
        self.assertTrue(os.path.isfile(staged_stub))
