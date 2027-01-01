"""Offline checks for x-sched run and its batch submission contract."""
import io
import json
import os
import shlex
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from x_sched import cli
from x_sched.client import hub_api


SESSION = "codex:00000000-0000-4000-8000-000000000001"


class RunSweep(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        env = patch.dict(os.environ, HOME=tmp.name, XK_STATE_DIR=str(Path.cwd() / "state"),
                         CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="none", XSCHED_SESSION_KEY=SESSION)
        env.start()
        self.addCleanup(env.stop)
        for key in ("post", "get"):
            mock = patch.object(hub_api, key)
            setattr(self, key, mock.start())
            self.addCleanup(mock.stop)
        self.get.return_value = {}                                        # no parent job declares outputs
        self.post.side_effect = lambda _, data, actor=None: {"accepted": [t["name"] for t in data["tasks"]]}
        Path("configs").mkdir()
        self.paths = [f"configs/{i:02}.yaml" for i in range(24)]
        for path in self.paths:
            Path(path).touch()

    def run_json(self, *args, code=0):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli.main(["run", "--json", *args]), code)
        return json.loads(out.getvalue())

    def test_glob_and_expanded_paths_produce_the_same_plan(self):
        def preview(*paths):
            return self.run_json("--cpu-only", "--dry-run", "--wait", "--sweep", *paths,
                                 "--", "python", "train.py", "--config", "{config}")

        plan = preview("configs/*.yaml")
        self.assertEqual(plan, preview(*reversed(self.paths)))
        self.assertEqual(plan["count"], 24)
        self.assertEqual(len({t["name"] for t in plan["tasks"]}), 24)
        for path, task in zip(self.paths, plan["tasks"]):
            self.assertTrue(task["name"].startswith("train-"))
            self.assertEqual(task["config"], path)
            self.assertEqual(task["script"].splitlines()[-1], f"python train.py --config {path}")
        self.post.assert_not_called()
        self.get.assert_not_called()

    def test_one_batch_with_same_stems_and_shared_options(self):
        Path("00.yaml").touch()
        result = self.run_json("-n", "trial", "--gpu", "8G", "--gpus", "2", "--ram", "4096M",
                               "-c", "6", "-p", "3", "--exclusive", "--after", "a,b", "--line", "demo",
                               "--pool", "p,q", "--sweep", self.paths[0], "00.yaml", "--", "python", "train.py")
        self.assertTrue(result["ok"])
        self.post.assert_called_once()
        route, body = self.post.call_args.args
        self.assertEqual(route, "/v1/submit")
        self.assertIn("Codex", self.post.call_args.kwargs["actor"])
        tasks = body["tasks"]
        self.assertEqual(len({t["name"] for t in tasks}), 2)
        for task, path in zip(tasks, ["00.yaml", self.paths[0]]):
            self.assertTrue(task["name"].startswith("trial-"))
            self.assertEqual(task["script"].splitlines()[-1], f"python train.py --config {path}")
            header = dict(task["header"])
            self.assertIn("Codex", header.pop("issuer_label"))
            self.assertTrue(os.path.samefile(header.pop("workdir")[0], "."))
            header.pop("venv", None)
            self.assertTrue(header.pop("dir_id"))
            self.assertEqual((list(header.pop("dir_files")), header.pop("dir_needs")), ([path], [path]), "a node without the config is skipped")
            self.assertEqual(header, dict(line="demo", priority=3, cpu=6, gpu_gib=8,
                             gpus=2, host_mem_gib=4, exclusive_gpu="1", after=["a", "b"], pools=["p", "q"],
                             issuer_session=SESSION, submitted_via="direct"))

    def test_config_is_data_in_every_argument(self):
        path = "a '$(touch injected); [x] & b.yaml"
        Path(path).touch()
        plan = self.run_json("--dry-run", "--sweep", path, "--", "printf", "%s\\n",
                             "--config={config}", "{config}", "{unrelated}")
        script = plan["tasks"][0]["script"]
        output = subprocess.check_output(["bash", "-c", script], text=True)
        self.assertEqual(output.splitlines(), ["--config=" + path, path, "{unrelated}"])
        self.assertFalse(Path("injected").exists())

    def test_script_retains_headers_and_receives_config_as_arguments(self):
        Path("worker.sh").write_text('#!/bin/bash\n# cpu=6\nprintf "%s\\n" "$@"\n', encoding="utf-8")
        plan = self.run_json("--cpu-only", "--dry-run", "--node", "local", "--sweep",
                             self.paths[0], "--", "worker.sh")
        task, = plan["tasks"]
        self.assertEqual(task["header"]["cpu"], 6)
        self.assertEqual(task["header"]["machines"], ["local"])
        output = subprocess.check_output(["bash", "-c", task["script"]], text=True)
        self.assertEqual(output.splitlines(), ["--config", self.paths[0]])

    def test_invalid_input_stops_the_whole_batch(self):
        a = self.paths[0]
        Path("alias").symlink_to(a)
        for args in [[], [a, "--"], ["--", "cmd"], [a, "missing*", "--", "cmd"],
                     ["configs", "--", "cmd"], [a, "alias", "--", "cmd"],
                     [a, "--sweep", "configs/*.yaml", "--", "cmd"]]:
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                cli.main(["run", "--sweep", *args])
            self.assertEqual(err.exception.code, 2)
        self.post.assert_not_called()

    def test_wait_only_for_confirmed_jobs_on_partial_submission(self):
        def partial(_, data, actor=None):
            a, b, c, d = [t["name"] for t in data["tasks"]]
            return {"accepted": [a, d, d], "rejected": {b: ["already running"]}}

        self.post.side_effect = partial
        self.get.return_value = {"task": {"state": "done"}}
        result = self.run_json("--wait", "--sweep", *self.paths[:4], "--", "train", code=1)
        self.assertFalse(result["ok"])
        a, b, c, d = result["tasks"]
        self.get.assert_called_once_with("/v1/task/" + a["name"])
        self.assertEqual(b["rejected"], ["already running"])
        self.assertIn("missing", c["rejected"])
        self.assertIn("duplicate", d["rejected"])

    def test_wait_tracks_all_jobs_and_propagates_failure(self):
        self.get.side_effect = [{"task": {"state": "running"}},
                                {"task": {"state": "failed"}, "attempts": [{"rc": 7}]},
                                {"task": {"state": "done"}}]
        with patch.object(cli.time, "sleep"):
            result = self.run_json("--wait", "--sweep", *self.paths[:2], "--", "train", code=1)
        self.assertEqual([t["state"] for t in result["tasks"]], ["done", "failed"])
        self.assertEqual(result["tasks"][1]["rc"], 7)

    def test_ordinary_run_keeps_command_options_and_exit_code(self):
        cmd = ["python", "train.py", "--sweep", "*.yaml", "--dry-run"]
        self.get.return_value = {"task": {"state": "failed"}, "attempts": [{"rc": 9}]}
        result = self.run_json("--wait", "-n", "solo", "--cpu-only", *cmd, code=9)
        self.assertEqual(result, dict(ok=False, name="solo", state="failed", rc=9))
        task, = self.post.call_args.args[1]["tasks"]
        self.assertEqual(shlex.split(task["script"].splitlines()[-1]), cmd)
