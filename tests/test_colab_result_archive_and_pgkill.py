import unittest

from x_sched.kernel import colab


class ColabResultArchiveAndPgKillTest(unittest.TestCase):
    def test_result_download_timeout_is_at_least_600s_and_scales(self):
        self.assertEqual(colab.result_download_timeout(0), 600)
        self.assertEqual(colab.result_download_timeout(12 * 1024 * 1024), 600)
        self.assertGreater(colab.result_download_timeout(200 * 1024 * 1024), 600)
        self.assertLessEqual(colab.result_download_timeout(10 * 1024 ** 3), 1800)

    def test_sup_uses_gzip_archive_and_cleans_up_job_process_group(self):
        self.assertIn("result.tar.gz", colab.SUP)
        self.assertIn("'w:gz',compresslevel=1", colab.SUP)
        self.assertIn("os.killpg(p.pid,_sig.SIGTERM)", colab.SUP)
        self.assertIn("os.killpg(p.pid,_sig.SIGKILL)", colab.SUP)


if __name__ == '__main__':
    unittest.main()
