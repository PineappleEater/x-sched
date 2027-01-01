"""What a node reports about itself every second."""
import contextlib
import io
import json
import threading
import unittest
from pathlib import Path
from unittest import mock

from support.agents import bare_agent
from support.home import new_folder
from support.wait import wait_until

from x_sched.kernel import agent as A


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(new_folder(self))
        (self.root / "progress").mkdir()
        job = dict(name="train", cpu_cores=2.5, cpu_granted=None, cpu=4)
        self.agent = bare_agent(cfg=dict(disk_path=str(self.root), disk_paths=["/no/such/disk"]), jobs={"train~1": job}, gpus={}, root=str(self.root),
                                host="n1", client=None, lock=threading.RLock(), own_cpu_cores=2.5, own_mem_gib=8.0)

    def rounds(self, n: int) -> list[dict]:
        """What the loop hands over to be sent in its first n rounds."""
        sent, self.printed = [], io.StringIO()
        with mock.patch.object(A.threading, "Thread"), mock.patch.object(A.TelemetrySender, "offer", lambda _, body: sent.append(body)), \
             mock.patch.object(A.time, "sleep", side_effect=[None] * (n - 1) + [KeyboardInterrupt]), contextlib.redirect_stdout(self.printed), \
             self.assertRaises(KeyboardInterrupt):
            self.agent.telemetry_loop()
        return sent

    def test_report(self):
        (self.root / "progress/train.json").write_text('{"done": 3, "total": 10}')
        first, second = self.rounds(2)
        self.assertEqual((second["host"], second["progress"], second["cpu_by_job"], second["cpu_grant_by_job"], second["cpu_own_cores"], second["mem_own_gb"]),
                         ("n1", {"train": {"done": 3, "total": 10}}, {"train": 2.5}, {"train": 4}, 2.5, 8.0))
        self.assertEqual([d["path"] for d in second["disks"]], [str(self.root)], "the other one cannot be read")
        self.assertTrue(0 < second["mem_avail_gb"] <= second["mem_total_gb"])
        self.assertIsNone(first["cpu_busy_pct"], "it takes two samples")
        self.assertEqual([r["ts"] for r in second["recent"]], [first["ts"], second["ts"]])
        self.assertEqual(len(self.rounds(40)[-1]["recent"]), 30)

    def test_it_goes_on_after_an_error(self):
        self.agent._gpu_basic = mock.Mock(side_effect=[([], {}), OSError("no driver"), OSError("no driver"), ([], {})])
        self.assertEqual(len(self.rounds(4)), 2)
        self.assertEqual([json.loads(line) for line in self.printed.getvalue().splitlines()], [dict(event="telemetry_error", error="OSError('no driver')", fails=1)])

    def test_a_computer_that_does_not_tell_its_load(self):
        with mock.patch.object(A.os, "getloadavg", side_effect=OSError):
            self.assertIsNone(self.rounds(1)[0]["load1"])

    def test_host_override(self):
        """The nodes of the live demo say that they are servers."""
        self.agent.cfg["host_override"] = dict(nproc=100, mem_total_gb=1000)
        report = self.rounds(2)[1]
        self.assertEqual((report["cpu_cores"], report["nproc"], report["mem_total_gb"], report["cpu_own_cores"], report["mem_own_gb"]), (100, 100, 1000, 2.5, 8.0))
        self.assertTrue(0 < report["mem_avail_gb"] < 1000)
        self.agent.cfg["host_override"].update(emulate_cpu=True, emulate_mem=True)
        report = self.rounds(1)[0]
        self.assertEqual((report["cpu_busy_pct"], report["cpu_own_cores"], report["mem_avail_gb"], report["mem_own_gb"]), (12.0, 4.0, 846.0, 14.0))


class ThreadTests(unittest.TestCase):
    def test_when_to_ask_for_the_processes(self):
        watch = A.GpuProcessWatch(lambda uuids: {}, every_s=10, min_gap_s=2)
        jobs = frozenset(["a"])

        def wakes(now, used, jobs=jobs):
            watch.wake.clear()
            watch.latest(now, [dict(i="0", used=used)], jobs)
            return watch.wake.is_set()

        self.assertFalse(wakes(100, 0), "no GPU is known yet")
        watch.uuids = {"GPU-a": "0"}
        self.assertTrue(wakes(101, 0), "there is no answer yet")
        watch.ts = 101.5
        self.assertFalse(wakes(104, 255))
        self.assertTrue(wakes(105, 511))
        self.assertFalse(wakes(106, 2000), "it was asked a second ago")
        self.assertTrue(wakes(108, 2000, frozenset(["a", "b"])))
        self.assertFalse(wakes(111, 2000, frozenset(["a", "b"])))

    def test_only_the_newest_report_is_sent(self):
        posted, busy, go_on = [], threading.Event(), threading.Event()

        class Client:
            def call(self, method, path, body, timeout):
                posted.append((method, path, body))
                busy.set()
                go_on.wait(10)
                if len(posted) == 1:
                    raise OSError("the Hub is gone")

        sender = A.TelemetrySender(Client(), period_s=1)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            threading.Thread(target=sender.run, daemon=True).start()
            sender.offer(1)
            self.assertTrue(busy.wait(10))
            sender.offer(2)
            sender.offer(3)
            go_on.set()
            wait_until(lambda: len(posted) == 2)
        self.assertEqual(posted, [("POST", "/v1/telemetry", 1), ("POST", "/v1/telemetry", 3)])
        self.assertIn("the Hub is gone", out.getvalue())


if __name__ == "__main__":
    unittest.main()
