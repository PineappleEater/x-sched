"""Regression test for per-host env lock_sha256 resolution during cross-pool dispatch."""
import hashlib
import json
import os
import tempfile
import unittest

from x_sched.kernel import hub as H


class TestPerHostEnvLockSha(unittest.TestCase):
    def test_per_host_lock_sha_overrides_shared_lock_txt(self):
        sha_a = 'a' * 64
        sha_b = 'b' * 64
        with tempfile.TemporaryDirectory() as td:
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

            h = object.__new__(H.Hub)
            h.cfg, h._env_lock_sha_cache = {'envs_dir': envs_dir, 'import_machines': imp}, {}
            self.assertEqual(h.env_lock_sha('serve-cu129', host='node-a', expected_path='/opt/envs/serve-cu129'), sha_a)
            self.assertEqual(h.env_lock_sha('serve-cu129', host='node-b', expected_path='/nas/envs/serve-cu129'), sha_b)
            # Mismatched path falls back to lock.txt rather than trusting a stale entry
            self.assertEqual(h.env_lock_sha('serve-cu129', host='node-b', expected_path='/wrong/path'), lock_sha)
            self.assertEqual(h.env_lock_sha('serve-cu129'), lock_sha)


if __name__ == '__main__':
    unittest.main()
