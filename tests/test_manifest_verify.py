"""perf_kit.manifest_verify: whether all the results are there."""
import os
import unittest

from support.home import new_folder

from x_sched.perf_kit import assert_complete, verify_expected_grid, verify_manifest, write_manifest


class ManifestTests(unittest.TestCase):
    def test_write_verify_manifest_and_expected_grid(self):
        d = new_folder(self)
        os.makedirs(os.path.join(d, "fold_0"), exist_ok=True)
        os.makedirs(os.path.join(d, "fold_1"), exist_ok=True)
        p0 = os.path.join(d, "fold_0", "s1.bin")
        p1 = os.path.join(d, "fold_1", "s1.bin")
        with open(p0, "wb") as fh:
            fh.write(b"fold0-payload-ok")
        with open(p1, "wb") as fh:
            fh.write(b"fold1-payload-ok")

        mp = os.path.join(d, "manifest.json")
        doc = write_manifest(d, mp)
        self.assertEqual(doc["total_files"], 2)
        ok_rep = verify_manifest(d, mp, check_sha=True, check_extra=True)
        self.assertTrue(ok_rep["ok"], ok_rep)
        assert_complete(ok_rep)

        # Corrupt 1 byte without changing file size -> sha_mismatch caught
        with open(p1, "wb") as fh:
            fh.write(b"fold1-payload-NO")
        bad_sha = verify_manifest(d, mp, check_sha=True)
        self.assertFalse(bad_sha["ok"])
        self.assertEqual(len(bad_sha["sha_mismatch"]), 1)

        # Expected grid catches missing + empty files and assert_complete raises RuntimeError
        p_empty = os.path.join(d, "fold_0", "empty.bin")
        open(p_empty, "wb").close()
        grid = verify_expected_grid(d, ["fold_0/s1.bin", "fold_0/empty.bin", "fold_2/missing.bin"], min_bytes=1)
        self.assertFalse(grid["ok"])
        self.assertEqual(grid["missing"], ["fold_2/missing.bin"])
        self.assertEqual(grid["empty_or_small"], ["fold_0/empty.bin"])
        with self.assertRaises(RuntimeError):
            assert_complete(grid, context="test-grid")
