"""Environment variables of a job: what `--env` passes on, who sees the values, and what the user is told about the others."""
import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from support.agents import bare_agent, new_agent
from support.cluster import ClusterCase
from support.home import new_folder
from support.hubs import HubCase

from x_sched import cli, mcp_server
from x_sched.client import hub_api, job_spec, send_code
from x_sched.cluster import cluster_json
from x_sched.cluster.nodes import add_node
from x_sched.kernel import colab, hub_why, job_env, schema


class VariablesTests(unittest.TestCase):
    def test_from_the_command_line(self):
        self.assertEqual(job_env.parse(["A=1", "B", "C=", "D=x=y"], {"B": "here"}), {"A": "1", "B": "here", "C": "", "D": "x=y"})
        for item, said in (("NOPE", "no variable NOPE here"), ("1A=2", "not the name"), ("=x", "not the name"), ("A B=x", "not the name"), ("A=\0", "null byte"), ("N=caf\udce9", "value of N is not valid UTF-8"),
                           ("CUDA_VISIBLE_DEVICES=1", "--node"), ("XP_WORK=/x", "sets XP_WORK itself"), ("XK_TASK=x", "itself"), ("BIG=" + "x" * 65536, "64 KiB")):
            with self.assertRaisesRegex(ValueError, said, msg=item[:30]):
                job_env.parse([item], {})
        self.assertEqual(job_env.check({"N": 3, "ON": True, "S": "3"}), {"N": "3", "ON": "true", "S": "3"}, "as JSON writes them")

    def test_values_that_look_secret_are_not_shown(self):
        names = ("WANDB_API_KEY", "HF_TOKEN", "DB_PASSWORD", "AWS_SECRET_ACCESS_KEY", "GOOGLE_APPLICATION_CREDENTIALS", "pass", "TOKEN", "MY_PASSPHRASE",
                 "PGPASSWORD", "OPENAI_APIKEY", "MYSQL_PWD", "GITHUB_PAT", "HF_TOKENS", "API_KEY2", "authtoken", "OAUTH", "SSHPASS", "PASSCODE")
        self.assertEqual(set(job_env.shown(dict.fromkeys(names, "v")).values()), {"(hidden)"})
        plain = dict.fromkeys(("LR", "TOKENIZERS_PARALLELISM", "MONKEY", "KEYBOARD", "DATA_DIR", "COMPASS", "PATTERN", "N_TOKENS_MAX"), "v")
        self.assertEqual({k for k, v in job_env.shown(plain).items() if v != "v"}, {"N_TOKENS_MAX"}, "in doubt, hidden")
        self.assertEqual(job_env.shown({"MAX_NEW_TOKENS": "512", "PASSWORD": "512"}), {"MAX_NEW_TOKENS": "512", "PASSWORD": "(hidden)"})
        for url, seen in (("postgres://me:p@ss/w@h:5432/db", "postgres://(hidden)@h:5432/db"), ("redis://:p/w?#@h/0", "redis://(hidden)@h/0"), ("https://ghp_abc@github.com/o/r", "https://(hidden)@github.com/o/r"),
                          *((same, same) for same in ("http://h:80/x", "me@h:/x", "git+https://github.com/o/r@v1", "https://h/?to=me@h.org", '{"url": "https://h", "to": "me@h.org"}'))):
            self.assertEqual(job_env.shown({"DATABASE_URL": url}), {"DATABASE_URL": seen})

    def notes(self, shell="", other="", passed=(), agent=None, remote=True, here=True, **env):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "agent-env.json"
            if agent is not None:
                job_env.remember(path, agent)
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                self.assertNotIn("s3cret", path.read_text(), "only a digest is kept")
            return job_env.notes(shell, other, passed, path, remote, here, env)

    def told(self, *args, **kw):
        """The names in the note about variables that do not go along."""
        return [n.split(". On this")[0].split("--env ")[1:] for n in self.notes(*args, **kw)]

    def test_python_code_that_reads_a_variable(self):
        for code in ('os.environ["DATA"]', "os.environ.get('DATA', 1)", 'os.getenv("DATA")', 'os.getenv( "DATA")', 'environ.setdefault("DATA", "/x")', "dir: ${oc.env:DATA}",
                     "dir: ${oc.env:DATA,/tmp}", "dir: ${env:DATA}"):
            self.assertEqual(self.told(other=code, DATA="/d"), [["DATA"]], code)
        for code in ('os.environ["OTHER"]', 'DATA = 1', '"DATA"'):
            self.assertEqual(self.notes(other=code, DATA="/d"), [], code)

    def test_shell_code_that_reads_a_variable(self):
        for code in ("echo $DATA", 'python a.py --d "${DATA}"', "LR=${DATA:-1}", "DATA=${DATA:-/x}\necho $DATA", "export DATA=${DATA}", "echo $DATA\nDATA=1", "echo ${#DATA}"):
            self.assertEqual(self.told(code, DATA="/d"), [["DATA"]], code)
        for code in ("DATA=1\necho $DATA", "export DATA=1\necho $DATA", "for DATA in a b; do echo $DATA; done", "while read -r DATA; do echo $DATA; done", "echo $DATASET", "  local DATA=1\necho $DATA"):
            self.assertEqual(self.notes(code, DATA="/d"), [], code)

    def test_which_variables_are_worth_a_word(self):
        self.assertEqual(self.notes("echo $HOME $PATH $USER $SSH_TTY $CONDA_PREFIX $XP_WORK", HOME="/h", PATH="/b", USER="u", SSH_TTY="t", CONDA_PREFIX="c", XP_WORK="w"), [],
                         "every machine has its own")
        self.assertEqual(self.told("echo $A $B", A="1", B="2", passed={"A": "1"}), [["B"]])
        self.assertEqual(self.notes(WANDB_MODE="offline"), [], "what the agent has is not known")
        self.assertEqual(self.told(WANDB_MODE="offline", HF_HOME="/h", OTHER="x", agent={"HF_HOME": "/h"}), [["WANDB_MODE"]], "new since `x-sched up`, and not in any script")
        self.assertEqual(self.told(WANDB_MODE="offline", agent={"WANDB_MODE": "online"}), [["WANDB_MODE"]])
        self.assertEqual(self.notes("echo $DATA", DATA="s3cret", agent={"DATA": "s3cret"}, remote=False), [], "the agent on this machine has it as well")
        self.assertEqual(self.told("echo $DATA", DATA="s3cret", agent={"DATA": "s3cret"}), [["DATA"]], "but not one on a server")
        old = ". On this machine, it gets the old value of DATA, from when you ran x-sched up"
        for agent, remote, here, added in (({"DATA": "/old"}, True, True, old), ({"DATA": "/old"}, False, True, old), ({"DATA": "/old"}, True, False, ""), ({"DATA": "/d"}, True, True, ""), ({}, False, True, "")):
            self.assertEqual(self.notes("echo $DATA $NEW", DATA="/d", NEW="1", agent=agent, remote=remote, here=here),
                             ["This shell has variables that the job does not get: DATA, NEW. To pass them on, add --env DATA --env NEW" + added])
        said = self.notes("echo " + " ".join(f"$V{i}" for i in range(8)), **{f"V{i}": "x" for i in range(8)})
        self.assertIn("V0, V1, V2, V3, V4 and 3 more", said[0])

    def test_the_choice_of_a_gpu(self):
        said = self.notes("echo $CUDA_VISIBLE_DEVICES", CUDA_VISIBLE_DEVICES="1", agent={})
        self.assertEqual(said, ["x-sched chooses the GPUs of a job. CUDA_VISIBLE_DEVICES=1 from this shell has no effect"])
        self.assertEqual(self.notes("echo $CUDA_VISIBLE_DEVICES", CUDA_VISIBLE_DEVICES="1", agent={"CUDA_VISIBLE_DEVICES": "1"}), [])

    def test_on_colab(self):
        with mock.patch.dict(os.environ, {"XK_JOB_ENV": '{"LR": "0.5"}', "XP_GPU_GIB": "10", "XP_CPU": "4", "SECRET": "x"}, clear=True):
            self.assertEqual(colab.job_environment(40.0), {"LR": "0.5", "XP_GPU_GIB": "10", "XP_CPU": "4", "XP_GPU_FRACTION": "0.2500"})
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(colab.job_environment(40.0), {"XP_GPU_FRACTION": "0.0000"})


class HubTests(HubCase):
    def test_the_hub_keeps_them_and_shows_no_secret(self):
        res = self.hub.op_submit([dict(name="j", script="true\n", header={"gpu_gib": 0, "env_vars": {"LR": 0.5, "HF_TOKEN": "s3cret"}})], self.now)
        self.assertEqual(res["accepted"], ["j"], res)
        self.assertEqual(self.hub.tasks["j"].hdr["env_vars"], {"LR": "0.5", "HF_TOKEN": "s3cret"})
        for doc in (hub_why.show(self.hub, "j"), self.hub.op_update("j", dict(priority=3, actor="me"))):
            self.assertNotIn("s3cret", json.dumps(doc))
            self.assertEqual((doc.get("task") or doc)["hdr"]["env_vars"], {"LR": "0.5", "HF_TOKEN": "(hidden)"})
        self.assertEqual(self.hub.tasks["j"].hdr["env_vars"]["HF_TOKEN"], "s3cret", "the job still gets it")

    def test_the_hub_refuses_what_it_sets_itself(self):
        for env in ({"CUDA_VISIBLE_DEVICES": "0"}, {"XP_WORK": "/"}, {"a-b": "1"}, "LR=1"):
            res = self.hub.op_submit([dict(name="j", script="true\n", header={"env_vars": env})], self.now)
            self.assertIn("j", res["rejected"], env)
        self.assertNotIn("env_vars", schema.header("# env_vars=LR\n"), "a script sets its variables itself")


class AgentTests(unittest.TestCase):
    def test_the_job_has_them(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"FROM_UP": "1", "LR": "9"}):
            env = new_agent(td, env={"LR": "8", "NODE": "x"}).job_environment(dict(name="j", gpu_gib=0, cpu=2, env_vars={"LR": "0.5", "OMP_NUM_THREADS": "1"}))
        self.assertEqual([env[k] for k in ("LR", "NODE", "FROM_UP", "OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES")], ["0.5", "x", "1", "1", ""])


class SubmitTests(unittest.TestCase):
    def setUp(self):
        td = new_folder(self)
        self.here = Path(td).resolve()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.here)
        for patch in (mock.patch.dict(os.environ, {"DATA_DIR": "/d", "API_TOKEN": "s3cret", "HOME": str(self.here / "home"), "PWD": str(self.here)}),
                      mock.patch.object(hub_api, "post", side_effect=self.post), mock.patch.object(job_spec, "stamp_provenance", return_value="me")):
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop("XK_STATE_DIR", None)
        cluster_json.reset_profile_cache()
        (self.here / "conf.py").write_text('import os\nD = os.environ["DATA_DIR"]\n')
        (self.here / "train.py").write_text("import conf\n")
        self.sent = []

    def post(self, path, body, actor=None):
        self.sent += body["tasks"]
        return dict(accepted=[t["name"] for t in body["tasks"]], rejected={}, warnings={body["tasks"][0]["name"]: "from the Hub"})

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                rc = cli.cmd_run(list(args))
            except SystemExit as exc:
                rc = exc.code
        return rc, out.getvalue(), err.getvalue()

    def test_env_goes_with_the_job(self):
        rc, _, err = self.run_cli("--env", "DATA_DIR", "-e", "LR=0.5", "-e", "API_TOKEN", "--cpu-only", "--", "python", "train.py")
        self.assertEqual((rc, self.sent[0]["header"]["env_vars"]), (0, {"DATA_DIR": "/d", "LR": "0.5", "API_TOKEN": "s3cret"}))
        self.assertEqual(err, "Warning: from the Hub\n")

    def test_every_job_of_a_sweep_gets_it(self):
        for n in "ab":
            (self.here / f"{n}.yaml").write_text(f"n: {n}\n")
        self.assertEqual(self.run_cli("--env", "DATA_DIR", "--cpu-only", "--sweep", "a.yaml", "b.yaml", "--", "python", "train.py")[0], 0)
        self.assertEqual([t["header"]["env_vars"] for t in self.sent], [{"DATA_DIR": "/d"}] * 2)

    def test_the_user_is_told_what_the_job_lacks(self):
        _, _, err = self.run_cli("--cpu-only", "--", "python", "train.py")
        self.assertIn("Warning: This shell has variables that the job does not get: DATA_DIR. To pass them on, add --env DATA_DIR\n", err, "a module that the command imports reads it")
        self.assertIn("from the Hub", err)
        self.assertNotIn("env_vars", self.sent[0]["header"])
        (self.here / "job.sh").write_text("python train.py --token $API_TOKEN\n")
        for args in (("./job.sh",), ("--code", ".", "--", "bash", "job.sh")):
            with mock.patch.object(send_code, "ship_code"):
                rc, out, _ = self.run_cli("--cpu-only", "--json", *args)
            self.assertEqual((rc, json.loads(out)["warnings"][0].split(". ")[0]), (0, "This shell has variables that the job does not get: API_TOKEN, DATA_DIR"), args)

    def test_only_the_nodes_that_the_job_may_use_count(self):
        (state := self.here / "home" / ".xkernel").mkdir(parents=True)
        (state / "cluster.json").write_text(json.dumps({"nodes": {"box": {}, "gpu01": {"ssh": "gpu01"}}}))
        job_env.remember(state / "agent-env.json", {"DATA_DIR": "/d"})
        with mock.patch.dict(os.environ, {"XK_CLUSTER_CONFIG": str(state / "cluster.json")}):
            for args, told in (((), True), (("--node", "gpu01"), True), (("--node", "box"), False), (("--pool", "pool:local"), None), (("--pool", "pool:gpu01"), True)):
                if told is None:
                    self.assertIn("does not get: DATA_DIR", self.run_cli("--dry-run", "--cpu-only", *args, "--", "python", "train.py")[2], "without a Hub, its pools are not known")
                    (state / "hub.json").write_text(json.dumps({"pools_of_host": {"box": ["pool:local"], "gpu01": "pool:gpu01"}}))
                self.assertEqual("does not get: DATA_DIR" in self.run_cli("--dry-run", "--cpu-only", *args, "--", "python", "train.py")[2], bool(told), args)
            for header, told in (("machines=box", False), ("pools=pool:local", False), ("pools=pool:gpu01", True), ("pools=pool:gpu01,pool:local", True)):
                (self.here / "job.sh").write_text(f"# {header}\npython train.py\n")
                self.assertEqual("does not get: DATA_DIR" in self.run_cli("--dry-run", "--cpu-only", "./job.sh")[2], told, header)

    def test_a_preview_shows_no_secret(self):
        rc, out, err = self.run_cli("--dry-run", "--json", "-e", "API_TOKEN", "--cpu-only", "--", "python", "train.py")
        doc = json.loads(out)
        self.assertEqual((rc, doc["tasks"][0]["header"]["env_vars"], err), (0, {"API_TOKEN": "(hidden)"}, ""))
        self.assertIn("DATA_DIR", doc["warnings"][0])
        self.assertIn("Warning: This shell", self.run_cli("--dry-run", "--cpu-only", "--", "python", "train.py")[2])

    def test_mistakes(self):
        for args, said in ((("-e", "NOPE"), "no variable NOPE here"), (("-e", "CUDA_VISIBLE_DEVICES=1"), "--node")):
            rc, _, err = self.run_cli(*args, "--", "true")
            self.assertEqual(rc, 2)
            self.assertIn(said, err)
        self.assertEqual(self.sent, [])

    def test_an_agent_passes_a_secret_on_without_reading_it(self):
        client = mock.Mock(call=mock.Mock(side_effect=lambda _m, path, body: self.post(path, body)))
        with mock.patch.object(mcp_server, "_hub_client_or_hint", return_value=(client, "")), mock.patch.dict(os.environ, {"CLAUDE_PROJECT_DIR": str(self.here)}):
            res = mcp_server._tool_run_job(dict(cmd="python train.py", cpu_only=True, env=["API_TOKEN", "LR=1"]))
            self.assertEqual(self.sent[0]["header"]["env_vars"], {"API_TOKEN": "s3cret", "LR": "1"})
            self.assertEqual((res["warnings"][0][-14:], res["warnings"][1:]), ("--env DATA_DIR", ["from the Hub"]))
            self.assertNotIn("s3cret", json.dumps(res))
            with self.assertRaisesRegex(ValueError, "no variable NOPE"):
                mcp_server._tool_run_job(dict(cmd="true", env=["NOPE"]))


class LiveTests(ClusterCase):
    def test_here_and_on_a_server(self):
        os.environ["PYTHONPATH"] = "/my/modules"
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.home)                                               # where Python does not find x-sched by chance
        self.start(panel=False)
        add_node("gpu01")
        proj = self.home / "proj"
        proj.mkdir()
        (proj / "t.py").write_text('import os\nopen("said", "w").write(f"{os.environ[\'LR\']} {os.environ[\'MY_TOKEN\']}")\n')
        os.environ.update(MY_TOKEN="s3cret")
        odd = ["caf\udce9.py"]                                            # the name of a file that is not UTF-8
        hub_api.post("/v1/submit", {"tasks": [dict(name="odd", script='echo "$PYTHONPATH"\n', header=dict(gpu_gib=0, machines=["box"], code=odd))]})
        self.assertEqual(self.finish("odd")["task"]["hdr"]["code"], odd, "it does not keep the node from getting commands")
        modules = (self.state / "agent-box" / "logs" / "odd.log").read_text().splitlines()[-1].split(os.pathsep)
        self.assertEqual(modules[1:], ["/my/modules", str(self.root / "work")], "not the packages that are installed next to x-sched")
        for node in ("box", "gpu01"):
            name, out, err = f"on-{node}", io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = cli.cmd_run(["-n", name, "-C", str(proj), "--node", node, "--code", ".", "--cpu-only", "--wait", "-e", "LR=0.5", "-e", "MY_TOKEN", "--", "python3", "t.py"])
                cli.cmd_why([name])
            self.assertEqual((rc, (proj / "said").read_text()), (0, "0.5 s3cret"), err.getvalue())
            (proj / "said").unlink()                                      # the "server" has the same files at the same path
            self.assertIn("env: LR=0.5 MY_TOKEN=(hidden)", out.getvalue())
            self.assertIn(f"[{name}] done on {node}/cpu", out.getvalue())
            self.assertNotIn("s3cret", out.getvalue() + err.getvalue() + json.dumps(hub_api.get("/v1/snapshot")))
        kept = {f.name for top in (self.state, self.remote / ".xkernel") for f in top.rglob("*") if f.is_file() and b"s3cret" in f.read_bytes()}
        self.assertEqual({n for n in kept if not n.startswith("hub.db")}, set(), "neither events nor logs")
        self.assertIn("PATH", json.loads((self.state / "agent-env.json").read_text()))


class SettingsTests(HubCase):
    def test_the_threads_and_the_path_of_python(self):
        agent = new_agent(self.td, cpu=16, cpu_burst=False, gpus={'0': 24})
        agent.gs = {}
        env = agent.job_environment(dict(attempt='t~1', task='t', name='t', slot='n1/0', gpu='0', gpu_gib=12, cpu=4))
        self.assertEqual((env['OPENBLAS_NUM_THREADS'], env['OMP_WAIT_POLICY'], env['TOKENIZERS_PARALLELISM']), ('4', 'PASSIVE', 'false'))
        self.assertIn(agent.work, env['PYTHONPATH'].split(':'))

    def test_agent_clears_no_bytecode_and_sets_local_pycache(self):
        ag = bare_agent(
            root=self.td, work='/w/proj', host='gpu-node-a', cfg=dict(pool='pool:a', cpu=16, cpu_burst=False, local_tmp=self.td), hub=None, jobs={},
            gpus={'0': dict(total_gib=24.0, tier='24g')}, gs={}, lock=threading.Lock(),
        )
        old_nb = os.environ.get('PYTHONDONTWRITEBYTECODE')
        old_pc = os.environ.get('PYTHONPYCACHEPREFIX')
        old_keep = os.environ.get('XK_KEEP_NO_BYTECODE')
        try:
            os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
            os.environ.pop('PYTHONPYCACHEPREFIX', None)
            os.environ.pop('XK_KEEP_NO_BYTECODE', None)
            env = ag.job_environment(dict(attempt='t~1', task='t', name='t', slot='gpu-node-a/0', gpu='0', gpu_gib=8, cpu=4))
            self.assertNotIn('PYTHONDONTWRITEBYTECODE', env)
            expected_pc = os.path.join(self.td, f'xk-pycache-{os.getuid()}')
            self.assertEqual(env.get('PYTHONPYCACHEPREFIX'), expected_pc)
            self.assertTrue(os.path.isdir(expected_pc))
            self.assertEqual(os.stat(expected_pc).st_mode & 0o777, 0o700)

            # Respect explicit opt-out via XK_KEEP_NO_BYTECODE=1
            os.environ['XK_KEEP_NO_BYTECODE'] = '1'
            env_keep = ag.job_environment(dict(attempt='t~2', task='t', name='t', slot='gpu-node-a/0', gpu='0', gpu_gib=8, cpu=4))
            self.assertEqual(env_keep.get('PYTHONDONTWRITEBYTECODE'), '1')
        finally:
            for k, v in (('PYTHONDONTWRITEBYTECODE', old_nb), ('PYTHONPYCACHEPREFIX', old_pc), ('XK_KEEP_NO_BYTECODE', old_keep)):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class PathTests(unittest.TestCase):
    def setUp(self):
        self.td = new_folder(self)

    def test_programs_of_the_user_are_found(self):
        programs = os.path.join(self.td, '.local', 'bin')
        os.makedirs(programs)
        with mock.patch.dict(os.environ, {'HOME': self.td, 'PATH': '/usr/bin:/bin'}):
            env = new_agent(self.td).job_environment({'attempt': 'j~1', 'task': 'j', 'name': 'j', 'cpu': 1, 'gpu_gib': 0})
        self.assertIn(programs, env['PATH'].split(os.pathsep))
