import unittest

from x_sched.kernel import colab, colab_bundle, colab_vm


class ColabResultArchiveAndPgKillTest(unittest.TestCase):
    def test_result_download_timeout_is_at_least_600s_and_scales(self):
        self.assertEqual(colab.result_download_timeout(0), 600)
        self.assertEqual(colab.result_download_timeout(12 * 1024 * 1024), 600)
        self.assertGreater(colab.result_download_timeout(200 * 1024 * 1024), 600)
        self.assertLessEqual(colab.result_download_timeout(10 * 1024 ** 3), 1800)

    def test_sup_uses_gzip_archive_and_cleans_up_job_process_group(self):
        self.assertIn("result.tar.gz", colab_vm.SUP)
        self.assertIn("'w:gz',compresslevel=1", colab_vm.SUP)
        self.assertIn("os.killpg(p.pid,_sig.SIGTERM)", colab_vm.SUP)
        self.assertIn("os.killpg(p.pid,_sig.SIGKILL)", colab_vm.SUP)

    def test_refresh_extracted_mtimes_clamps_old_fixture_timestamps(self):
        import os, tarfile, tempfile, time
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / 'src'
            dst = Path(td) / 'dst'
            src.mkdir()
            dst.mkdir()
            old_f = src / 'fixture.json'
            new_f = src / 'summary.json'
            old_f.write_text('{"a": 1}')
            new_f.write_text('{"ok": true}')
            stale_pre = dst / 'out' / 'stale_unrelated.txt'
            stale_pre.parent.mkdir(parents=True, exist_ok=True)
            stale_pre.write_text('leftover')
            now_ts = time.time()
            old_ts = now_ts - 7200.0
            os.utime(old_f, (old_ts, old_ts))
            os.utime(stale_pre, (old_ts, old_ts))
            arc = Path(td) / 'result.tar.gz'
            with tarfile.open(arc, 'w:gz') as tf:
                tf.add(old_f, arcname='out/fixture.json')
                tf.add(new_f, arcname='out/summary.json')
            with tarfile.open(arc, 'r:*') as tf:
                members = [m for m in tf.getmembers() if m.isfile()]
                tf.extractall(dst, members=members, filter='data')
            self.assertLess((dst / 'out/fixture.json').stat().st_mtime, now_ts - 3600.0)
            updated = colab_bundle._refresh_extracted_mtimes(dst, members, floor_ts=now_ts - 10.0)
            self.assertEqual(updated, 1)
            self.assertGreaterEqual((dst / 'out/fixture.json').stat().st_mtime, now_ts - 10.0)
            self.assertGreaterEqual((dst / 'out/summary.json').stat().st_mtime, now_ts - 10.0)
            self.assertLess(stale_pre.stat().st_mtime, now_ts - 3600.0)


if __name__ == '__main__':
    unittest.main()
