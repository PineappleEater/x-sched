"""perf_kit.packed_dataset: many small files in a few large ones."""
import hashlib
import io
import os
import unittest

from support.home import new_folder
from support.optional import np, torch

from x_sched.perf_kit.packed_dataset import PackedShardReader, PackedShardWriter, dump_delta_stream, load_delta_stream


class ShardTests(unittest.TestCase):
    def test_bytes_sharding_alignment_and_verify(self):
        d = new_folder(self)
        with PackedShardWriter(d, shard_max_bytes=256) as w:
            for i in range(12):
                payload = bytes([i % 251]) * (37 + i * 5)
                idx = w.add_bytes(f"rec-{i}", payload, shape=[len(payload)], dtype="uint8", meta={"fold": i % 5})
                self.assertEqual(idx, i)
        r = PackedShardReader(d)
        self.assertEqual(len(r), 12)
        self.assertGreater(len(r.shards), 1, "should roll multiple shards under shard_max_bytes")
        for i in range(12):
            rec = r.meta(f"rec-{i}")
            self.assertEqual(rec["offset"] % 64, 0, "every record must be 64-byte aligned")
            self.assertEqual(r.get_bytes(i), bytes([i % 251]) * (37 + i * 5))
            self.assertEqual(rec["meta"]["fold"], i % 5)
        v = r.verify()
        self.assertTrue(v["ok"], v)
        self.assertEqual(v["checked"], 12)
        st = r.stats(seq_bw_gbs=2.0)
        self.assertEqual(st["n_items"], 12)
        r.close()

    @unittest.skipUnless(np, "needs numpy")
    def test_numpy_and_torch_roundtrip(self):
        d = new_folder(self)
        arrs = [np.arange(24, dtype=np.float32).reshape(2, 3, 4) + i for i in range(4)]
        with PackedShardWriter(d, shard_max_bytes=4096) as w:
            for i, a in enumerate(arrs):
                w.add_array(f"a-{i}", a)
        r = PackedShardReader(d)
        for i, a in enumerate(arrs):
            got = r.get_array(i)
            self.assertEqual(got.shape, a.shape)
            self.assertTrue(np.allclose(got, a))
        if torch:
            t_got = r.get_tensor(0, copy=True)
            self.assertEqual(list(t_got.shape), [2, 3, 4])
            self.assertTrue(torch.allclose(t_got, torch.from_numpy(arrs[0])))
        r.close()


class DeltaTests(unittest.TestCase):
    @unittest.skipUnless(np, "needs numpy")
    def test_packed_dataset_temporal_delta_stream_exact_roundtrip(self):
        src = new_folder(self)
        dst = new_folder(self)
        rng = np.random.default_rng(7)
        base_frame = rng.integers(40, 180, size=(32, 32, 1), dtype=np.int16)
        cube_u8 = np.clip(base_frame + np.cumsum(rng.integers(-1, 2, size=(32, 32, 120)), axis=2), 0, 255).astype(np.uint8)
        cube_f16 = (cube_u8.astype(np.float16) / np.float16(255.0))
        with PackedShardWriter(src, shard_max_bytes=512 * 1024) as w:
            w.add_array("clip-0", cube_u8, meta={"subject": 0})
            w.add_array("clip-1", cube_f16, meta={"subject": 1})
        with open(os.path.join(src, "folds.json"), "w", encoding="utf-8") as fh:
            fh.write('{"folds": 5}\n')

        buf = io.BytesIO()
        meta = dump_delta_stream(src, buf, compress=True)
        self.assertGreater(meta["ratio"], 1.3)
        buf.seek(0)
        res = load_delta_stream(buf, dst, verify=True)
        self.assertTrue(res["verified"])
        for fn in sorted(os.listdir(src)):
            h_src = hashlib.sha256(open(os.path.join(src, fn), "rb").read()).hexdigest()
            h_dst = hashlib.sha256(open(os.path.join(dst, fn), "rb").read()).hexdigest()
            self.assertEqual(h_src, h_dst, f"file {fn} must be bit-identical after delta stream mirror")
        r = PackedShardReader(dst)
        self.assertTrue(np.array_equal(r.get_array("clip-0"), cube_u8))
        self.assertTrue(np.array_equal(r.get_array("clip-1"), cube_f16))
        r.close()
