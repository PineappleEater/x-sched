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


if __name__ == '__main__':
    unittest.main()
