"""The Python environment of a job, and its sandbox."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from support.agents import bare_agent
from support.home import new_folder
from support.hubs import HubCase, submit

from x_sched.kernel import hub as H
from x_sched.kernel.hub import Hub


class DefaultTests(HubCase):
    nodes = {'a': [40.0], 'b': [80.0], 'colab': [40.0]}
    config = dict(pin_soften={'enabled': True}, line_default_env={'line-a': 'stack-a', 'line-missing': 'unbuilt-env'})

    def test_line_default_env_injection_rules(self):
        # Register env:stack-a replica
        self.hub.op_stage({
            'register': {'id': 'env:stack-a', 'kind': 'env', 'bytes': 2048, 'pool': 'pool:a', 'path': '/opt/envs/stack-a'}
        }, self.now)
        self.hub.op_stage({
            'register': {'id': 'env:custom', 'kind': 'env', 'bytes': 2048, 'pool': 'pool:a', 'path': '/opt/envs/custom'}
        }, self.now)

        # 1. GPU task without # env= gets stack-a
        t1 = submit(self.hub, 'env-auto-1', self.now, line='line-a', gpu_gib=10.0)
        self.assertEqual(t1.hdr.get('env'), 'stack-a')
        self.assertEqual(t1.hdr.get('env_auto'), 'stack-a')
        extra, _, note = self.hub.resolve_inputs(t1, self.now)
        self.assertFalse(note)
        self.assertIn('env:stack-a', extra)

        # 2. Explicit # env=custom is preserved
        t2 = submit(self.hub, 'env-explicit', self.now, line='line-a', gpu_gib=10.0, env='custom')
        self.assertEqual(t2.hdr.get('env'), 'custom')
        self.assertNotIn('env_auto', t2.hdr)

        # 3. Opt-out # no_default_env=1 skips injection
        res3 = self.hub.op_submit([{
            'name': 'env-optout',
            'script': '#!/bin/bash\n# line=line-a\n# gpu_gib=10\n# no_default_env=1\necho ok\n',
        }], self.now)
        self.assertEqual(res3['accepted'], ['env-optout'])
        self.assertEqual(self.hub.tasks['env-optout'].hdr.get('env'), '')

        # 4. CPU task skips injection
        t4 = submit(self.hub, 'env-cpu', self.now, line='line-a', gpu_gib=0.0, kind='cpu')
        self.assertEqual(t4.hdr.get('env'), '')

        # 5. Nothing happens if that environment is on no node, or the project has none
        for i, line in enumerate(('line-missing', 'line-b')):
            self.assertEqual(submit(self.hub, f'env-missing-{i}', self.now, line=line, gpu_gib=10.0).hdr.get('env'), '', line)

        # 6. Skip default env injection when script hardcodes an interpreter or activates its own env
        for i, body in enumerate(['/scratch/my-stack-t280/bin/python train.py', 'source /opt/venv/bin/activate && python x.py',
                                  'conda activate foo; python x.py', '/opt/envs/x/bin/python3.11 -u run.py']):
            res6 = self.hub.op_submit([{'name': f'env-hard-{i}', 'script': f'#!/bin/bash\n# line=line-a\n# gpu_gib=10\n{body}\n'}], self.now)
            self.assertEqual(res6['accepted'], [f'env-hard-{i}'])
            self.assertEqual(self.hub.tasks[f'env-hard-{i}'].hdr.get('env'), '', body)


class LockTests(unittest.TestCase):
    def test_per_host_lock_sha_overrides_shared_lock_txt(self):
        sha_a = 'a' * 64
        sha_b = 'b' * 64
        td = new_folder(self)
        envs_dir = os.path.join(td, 'envs')
        os.makedirs(os.path.join(envs_dir, 'serve-cu129'))
        lock_txt = os.path.join(envs_dir, 'serve-cu129', 'lock.txt')
        with open(lock_txt, 'wb') as f:
            f.write(b'vllm==0.24.0\n')
        lock_sha = hashlib.sha256(b'vllm==0.24.0\n').hexdigest()

        imp = os.path.join(td, 'machines.json')
        with open(imp, 'w', encoding='utf-8') as f:
            json.dump({
                'envs': {
                    'serve-cu129': {
                        'per_host': {
                            'node-a': {'path': '/opt/envs/serve-cu129', 'lock_sha256': sha_a},
                            'node-b': {'path': '/nas/envs/serve-cu129', 'lock_sha256': sha_b},
                        }
                    }
                }
            }, f)

        h = object.__new__(Hub)
        h.cfg, h._env_lock_sha_cache = {'envs_dir': envs_dir, 'import_machines': imp}, {}
        self.assertEqual(h.env_lock_sha('serve-cu129', host='node-a', expected_path='/opt/envs/serve-cu129'), sha_a)
        self.assertEqual(h.env_lock_sha('serve-cu129', host='node-b', expected_path='/nas/envs/serve-cu129'), sha_b)
        # Mismatched path falls back to lock.txt rather than trusting a stale entry
        self.assertEqual(h.env_lock_sha('serve-cu129', host='node-b', expected_path='/wrong/path'), lock_sha)
        self.assertEqual(h.env_lock_sha('serve-cu129'), lock_sha)


class LockFileTests(unittest.TestCase):
    def setUp(self):
        self.td = new_folder(self)
        self.now = 1_800_000_000.0

    def test_hub_env_lock_sha_and_dispatch(self):
        envs_dir = os.path.join(self.td, 'envs')
        os.makedirs(os.path.join(envs_dir, 'demo-env'), exist_ok=True)
        lock_bytes = b'torch==2.8.0\nnumpy==2.1.0\n'
        with open(os.path.join(envs_dir, 'demo-env', 'lock.txt'), 'wb') as f:
            f.write(lock_bytes)
        want = hashlib.sha256(lock_bytes).hexdigest()
        h = Hub.__new__(Hub)
        h.cfg, h._env_lock_sha_cache = {'envs_dir': envs_dir}, {}
        self.assertEqual(h.env_lock_sha('demo-env'), want)
        self.assertEqual(h.env_lock_sha('missing-env'), '')
        self.assertEqual(h.env_lock_sha(''), '')
        with open(H.__file__, encoding='utf-8') as f:
            src = f.read()
        self.assertIn('env_sha=', src.split('def env_lock_sha', 1)[1])


class SandboxTests(unittest.TestCase):
    def test_agent_wsl_forbids_bwrap_netns_and_wraps_bwrap_path(self):
        td = new_folder(self)
        real_bin = os.path.join(td, "realbin")
        os.makedirs(real_bin)
        fake_bwrap = os.path.join(real_bin, "bwrap")
        Path(fake_bwrap).write_text("#!/bin/sh\nfor a in \"$@\"; do printf '<%s>\\n' \"$a\"; done\n", encoding="utf-8")
        os.chmod(fake_bwrap, 0o755)

        ag = bare_agent(
            host="wsl-host", work=td, gpus={"0": {"total_gib": 24.0, "tier": "24g"}},
            cfg={"forbid_bwrap_netns": True, "drive_probe": False, "caps": [], "gpu_total_gib": 24.0}, path=lambda *parts: os.path.join(td, *parts),
            cpu_grant=lambda c: 2.0, vram_grant=lambda c: 4.0,
        )

        with mock.patch("x_sched.kernel.agent.shutil.which", side_effect=lambda x: f"/usr/bin/{x}" if x in ("bwrap", "unshare") else None), \
             mock.patch("x_sched.kernel.agent.subprocess.run", return_value=mock.Mock(returncode=0)):
            ag.detect_capabilities()
        # forbid_bwrap_netns hosts still advertise bwrap (probed with --share-net) but never netns
        self.assertIn("bwrap", ag.caps)
        self.assertNotIn("netns", ag.caps)

        # The guard re-execs only a real ELF bwrap, so the wrapper itself is exercised only where one exists.
        if sys.platform.startswith("linux") and shutil.which("bwrap"):
            env = ag.job_environment({"name": "j1", "task": "j1", "gpu": "0", "gpu_gib": 4.0, "cpu": 2, "line": "rl"})
            gdir = os.path.join(td, "runtime", "bin")
            run_env = dict(env, PATH=gdir + os.pathsep + real_bin + os.pathsep + os.environ.get("PATH", ""))
            # pass-through needs a real ELF bwrap (the guard refuses to re-exec scripts); only the refusal path is portable
            denied = subprocess.run(["bwrap", "--unshare-net", "--", "true"], env=run_env, capture_output=True, text=True)
            self.assertEqual(denied.returncode, 125, "new network namespaces must be refused on forbid_bwrap_netns hosts")
