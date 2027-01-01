"""perf_kit.video_roi: the part of a video that the model looks at."""
import os
import sys
import time
import unittest

from support.home import new_folder
from support.optional import np

from x_sched.perf_kit import build_nvdec_roi_cmd, clamp_even_bbox, ffmpeg_roi_filter, iter_nvdec_roi_frames, order_longest_first, run_dynamic_pool, yuv420_roi_to_rgb8


def _video_pool_worker(item: tuple[str, int]) -> dict:
    name, weight = item
    return {
        "name": name,
        "weight": weight,
        "cuda_vis": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "omp": os.environ.get("OMP_NUM_THREADS"),
        "av_thr": os.environ.get("AV_CODEC_THREAD_TYPE"),
        "no_pyc": os.environ.get("PYTHONDONTWRITEBYTECODE"),
    }


class RoiTests(unittest.TestCase):
    def test_order_longest_first_and_even_bbox_and_ffmpeg_filter(self):
        items = [("short", 10), ("huge", 500), ("mid", 120)]
        ordered = order_longest_first(items, weight_fn=lambda x: x[1])
        self.assertEqual([idx for idx, _ in ordered], [1, 2, 0])
        self.assertEqual(clamp_even_bbox((3, 5, 19, 25), 20, 24), (2, 4, 20, 24))
        self.assertEqual(clamp_even_bbox((-5, -3, 1, 1), 16, 16), (0, 0, 2, 2))
        vf = ffmpeg_roi_filter((10, 20, 110, 220), transpose=1, out_size=(72, 72))
        self.assertEqual(vf, "crop=100:200:10:20,transpose=1,scale=72:72")

    def test_run_dynamic_pool_preserves_order_and_isolates_worker_env(self):
        items = [("a", 10), ("b", 90), ("c", 50), ("d", 30)]
        old_nb = os.environ.get("PYTHONDONTWRITEBYTECODE")
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            res, st = run_dynamic_pool(
                items,
                _video_pool_worker,
                weight_fn=lambda x: x[1],
                workers=2,
                mp_start_method="spawn",
            )
        finally:
            if old_nb is None:
                os.environ.pop("PYTHONDONTWRITEBYTECODE", None)
            else:
                os.environ["PYTHONDONTWRITEBYTECODE"] = old_nb
        self.assertEqual([r["name"] for r in res], ["a", "b", "c", "d"])
        self.assertEqual(st["items"], 4)
        self.assertEqual(st["workers"], 2)
        for r in res:
            self.assertEqual(r["cuda_vis"], "")
            self.assertEqual(r["omp"], "1")
            self.assertEqual(r["av_thr"], "NONE")
            self.assertIsNone(r["no_pyc"])

        # workers=0 synchronous fallback + empty input
        res0, _ = run_dynamic_pool(items[:2], _video_pool_worker, weight_fn=lambda x: x[1], workers=0)
        self.assertEqual([r["name"] for r in res0], ["a", "b"])
        empty_res, empty_st = run_dynamic_pool([], _video_pool_worker)
        self.assertEqual(empty_res, [])
        self.assertEqual(empty_st["items"], 0)

    @unittest.skipUnless(np, "needs numpy")
    def test_yuv420_roi_to_rgb8(self):
        # Neutral gray in 10-bit YUV420: Y=512 (>>2 -> 128), U=V=512 (>>2 -> 128)
        y = np.full((64, 80), 512, dtype=np.uint16)
        u = np.full((32, 40), 512, dtype=np.uint16)
        v = np.full((32, 40), 512, dtype=np.uint16)
        roi = yuv420_roi_to_rgb8(y, u, v, (11, 7, 31, 47), bit_depth=10, rot90_k=1)
        # clamped bbox: (10, 6, 32, 48) -> H=42, W=22 -> rot90_k=1 -> (22, 42, 3)
        self.assertEqual(roi.shape, (22, 42, 3))
        self.assertEqual(roi.dtype, np.uint8)
        self.assertTrue(np.all(roi == 128))


class NvdecTests(unittest.TestCase):
    def test_build_nvdec_roi_cmd(self):
        cmd_hw, shape_hw = build_nvdec_roi_cmd("clip.mp4", (11, 21, 111, 221), out_size=(72, 72), hwaccel="cuda", cuda_device=1, max_frames=50)
        self.assertEqual(shape_hw, (72, 72))
        self.assertIn("-hwaccel", cmd_hw)
        self.assertIn("cuda", cmd_hw)
        self.assertIn("-hwaccel_device", cmd_hw)
        self.assertIn("1", cmd_hw)
        self.assertIn("-frames:v", cmd_hw)
        cmd_sw, shape_sw = build_nvdec_roi_cmd("clip.mp4", (0, 0, 64, 48), out_size=(32, 32), hwaccel=None)
        self.assertEqual(shape_sw, (32, 32))
        self.assertNotIn("-hwaccel", cmd_sw)

    @unittest.skipUnless(np, "needs numpy")
    def test_ffmpeg_ends_when_nobody_reads_any_more(self):
        # Fake ffmpeg binary emitting 10 frames of 4x4x3 uint8 RGB24, then sleeping; consumer breaks at frame 2 without deadlock
        fake_ff = os.path.join(new_folder(self), "fake_ffmpeg.py")
        with open(fake_ff, "w", encoding="utf-8") as fh:
            fh.write(
                f"#!{sys.executable}\n"
                "import sys, time\n"
                "for i in range(10):\n"
                "    sys.stdout.buffer.write(bytes([i + 1]) * (4 * 4 * 3))\n"
                "    sys.stdout.buffer.flush()\n"
                "time.sleep(5)\n"
            )
        os.chmod(fake_ff, 0o755)
        fake_vid = os.path.join(os.path.dirname(fake_ff), "dummy.mp4")
        open(fake_vid, "wb").write(b"00")

        t0 = time.monotonic()
        got = []
        for idx, frm in enumerate(iter_nvdec_roi_frames(fake_vid, (0, 0, 8, 8), out_size=(4, 4), hwaccel=None, ffmpeg_bin=fake_ff)):
            got.append((idx, int(frm[0, 0, 0]), frm.shape))
            if idx == 1:
                break
        elapsed = time.monotonic() - t0
        self.assertEqual(got, [(0, 1, (4, 4, 3)), (1, 2, (4, 4, 3))])
        self.assertLess(elapsed, 2.0, "early break must terminate child immediately without waiting for 5s sleep")
