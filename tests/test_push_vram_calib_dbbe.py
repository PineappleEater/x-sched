import unittest

from x_sched.kernel import hub


class EffectivePushVramTest(unittest.TestCase):
    def test_tight_24g_slot_does_not_inflate_above_headroom(self):
        self.assertEqual(hub._effective_push_vram(26.0, 21.5, 22.0), 21.5)

    def test_large_slot_preserves_25pct_buffer_up_to_declared(self):
        self.assertEqual(hub._effective_push_vram(26.0, 21.5, 44.0), 26.0)
        self.assertEqual(hub._effective_push_vram(26.0, 16.0, 44.0), 20.0)

    def test_colocated_slot_caps_at_remaining_headroom_minus_margin(self):
        self.assertEqual(hub._effective_push_vram(26.0, 21.5, 24.0), 23.0)

    def test_uncalibrated_or_cpu_passthrough(self):
        self.assertEqual(hub._effective_push_vram(26.0, 26.0, 22.0), 26.0)
        self.assertEqual(hub._effective_push_vram(0.0, 0.0, None), 0.0)

    def test_attempt_dataclass_uses_D_vram_not_req(self):
        from pathlib import Path
        from x_sched.kernel import schema
        a = schema.Attempt('t~1', 't', 'gpu-node-a', 'gpu-node-a/3', '3', schema.Req(vram=21.5, cpu=4), 'running', 1.0)
        self.assertEqual(float(a.D.vram), 21.5)
        self.assertFalse(hasattr(a, 'req'))
        src = ''.join(p.read_text(encoding='utf-8') for p in Path(hub.__file__).parent.glob('hub*.py'))
        self.assertIn('float(a0.D.vram or 0.0)', src)
        self.assertNotIn('a0.req.vram', src)


if __name__ == '__main__':
    unittest.main()
