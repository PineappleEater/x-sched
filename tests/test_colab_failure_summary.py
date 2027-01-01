import tempfile
import unittest
from pathlib import Path

from x_sched.kernel import agent, colab


SAMPLE_VLLM_LOG = """
(APIServer pid=17414) ERROR 12-30 11:37:40 [abs_reasoning_parsers.py:371]   File "/content/xk/qwen3_tc_reasoning.py", line 10, in <module>
(APIServer pid=17414) ERROR 12-30 11:37:40 [abs_reasoning_parsers.py:371]     from vllm.reasoning.qwen3_reasoning_parser import Qwen3ReasoningParser
(APIServer pid=17414) ERROR 12-30 11:37:40 [abs_reasoning_parsers.py:371] ModuleNotFoundError: No module named 'vllm.reasoning.qwen3_reasoning_parser'
(APIServer pid=17414)   File "/content/envs/vllm/vllm/reasoning/abs_reasoning_parsers.py", line 245, in get_reasoning_parser
(APIServer pid=17414)     raise KeyError(
(APIServer pid=17414) KeyError: "Reasoning parser 'qwen3_tc' not found. Available parsers: qwen3"
"""


class ColabFailureSummaryTest(unittest.TestCase):
    def test_extract_first_error_prioritizes_root_import_over_secondary_keyerror(self):
        first, last = colab.extract_first_error_summary(SAMPLE_VLLM_LOG)
        self.assertEqual(first, "ModuleNotFoundError: No module named 'vllm.reasoning.qwen3_reasoning_parser'")
        self.assertIn("KeyError:", last)
        self.assertIn("qwen3_tc", last)

    def test_retain_failure_log_skips_colab_timing_json_for_last_line_and_excerpt(self):
        with tempfile.TemporaryDirectory() as td:
            a = agent.Agent.__new__(agent.Agent)
            a.root = td
            a.work = td
            a.host = 'colab'
            timing_json = '[colab] timing ' + ('{"x": "' + 'a' * 900 + '"}')
            log_text = SAMPLE_VLLM_LOG.strip() + '\n' + timing_json + '\n'
            a.job_log_tail = lambda j, nbytes=16384: log_text
            saved, excerpt, last_line, _ = a.retain_failure_log({'attempt': 't1~1', 'name': 't1', 't0': 1.0}, 1, '')
            self.assertTrue(Path(saved).is_file())
            self.assertNotIn('[colab] timing ', last_line)
            self.assertNotIn('[colab] timing ', excerpt)
            self.assertIn("KeyError:", last_line)
            self.assertIn("ModuleNotFoundError:", excerpt)

    def test_timing_records_are_skipped_whatever_language_their_label_is_in(self):
        for label in ('timing', '\u8ba1\u65f6'):
            record = f'[colab] {label} ' + '{"note": "ValueError: not the real failure"}'
            log_text = 'RuntimeError: real failure\n' + record + '\n'
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                self.assertEqual(colab.extract_first_error_summary(log_text),
                                 ('RuntimeError: real failure', 'RuntimeError: real failure'))
                a = agent.Agent.__new__(agent.Agent)
                a.root = a.work = td
                a.host = 'colab'
                a.job_log_tail = lambda j, nbytes=16384: log_text
                _, excerpt, last_line, _ = a.retain_failure_log({'attempt': 't2~1', 'name': 't2', 't0': 1.0}, 1, '')
                self.assertEqual(last_line, 'RuntimeError: real failure')
                self.assertNotIn('ValueError', excerpt)

    def test_what_x_sched_says_is_not_the_reason(self):
        note = '[x-sched] No code came with this job. It uses the files that are in /w/p.\n'
        for log, reason in ((note, ''), (note + 'killed\n', 'killed'), ('done\n' + note, 'done'),
                            ('/h/.xkernel/agent-a/scripts/t3~1.sh: line 2: foo: command not found\n', 'foo: command not found')):
            with self.subTest(log), tempfile.TemporaryDirectory() as td:
                a = agent.Agent.__new__(agent.Agent)
                a.root, a.work, a.host = td, td, 'node'
                a.job_log_tail = lambda j, nbytes=16384: log
                self.assertEqual(a.retain_failure_log({'attempt': 't3~1', 'name': 't3', 't0': 1.0}, 1, '')[2], reason)


if __name__ == '__main__':
    unittest.main()
