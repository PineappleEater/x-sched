"""What `x-sched ctl submit` sends with a job: all of the code it uses, no secrets, and a word about everything left behind."""
import base64
import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import time
import unittest
from pathlib import Path
from unittest import mock

from support.agents import new_agent
from support.home import new_folder
from support.hubs import HubCase, submit
from support.relay import RelayCase, write

from x_sched.client import code_files, code_trace, hub_api, send_code
from x_sched.kernel import workdir


class PackingCase(unittest.TestCase):
    def setUp(self):
        td = new_folder(self)
        self.root = Path(td).resolve() / "proj"
        self.root.mkdir()
        self.settings, self.client_file = {}, hub_api.client_file
        patch = mock.patch.object(hub_api, "client_file", side_effect=lambda: self.settings)
        patch.start()
        self.addCleanup(patch.stop)

    def write(self, **files: str) -> None:
        for name, text in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def packed(self, *paths: str) -> tuple[list[str], dict]:
        left: dict = {}
        _, data = code_files.pack_code(list(paths), str(self.root), left)
        return (tarfile.open(fileobj=io.BytesIO(data)).getnames() if data else []), left

    def ship(self, script: str, **header) -> tuple[list[str], str, dict]:
        """(files that were sent, what the user was told, the header) for one job."""
        said, posted, spec = [], [], dict(name="j", script=script, header=header)
        with mock.patch.object(hub_api, "post", side_effect=lambda path, doc, *a: posted.append(doc)):
            send_code.ship_code([spec], str(self.root), said.append)
        names = [n for d in posted for n in tarfile.open(fileobj=io.BytesIO(base64.b64decode(d["data"]))).getnames()]
        return names, " ".join(said), spec["header"]


class PackCodeTests(PackingCase):
    def test_only_secrets_caches_and_data_stay_behind(self):
        code = ["src/tokenizer.py", "src/token_utils.py", "src/mimic_loader.py", "src/tests/helper.py", "src/private/x.py", "src/keys.py", "src/venv_check.py",
                "src/tokenizer.json", "src/credentials.py", "src/special_tokens_map.json", "src/keymap.json", "src/api_keys.py", "src/.env.example",
                "src/.env_sample", "src/.env.local.template", "src/.environment", "src/train.py.bak",
                "src/max_token.yaml", "src/eos_token.txt", "src/stop_token.yaml", "src/special_token.json", "src/sort_key.json", "src/primary_key.json",
                "src/token_counts.json", "src/token_type_ids_2.json", "src/eos_token_2.txt", "src/maxtokens.yaml", "src/train_tokens.txt", "src/pretokenized.json",
                "src/tokens/train.txt", "src/tokens.txt", "src/eos.token", "src/train.tokens", "src/eye.asc"]                    # recordings of eye trackers and maps have this ending
        secret = ["src/.env", "src/.env.local", "src/.envrc", "src/server.key", "src/id_ed25519.pub", "src/.aws/config", "src/.npmrc", "src/.kube/config", "src/kaggle.json",
                  "src/.config/gh/hosts.yml", "src/.zsh_history", "src/.pgpass", "src/_netrc", "src/.my.cnf", "src/.htpasswd", "src/.s3cfg", "src/kubeconfig",
                  "src/.cache/huggingface/stored_tokens", "src/terraform.tfstate", "src/prod.tfvars", "src/release.keystore", "src/id.ppk", "src/rclone.conf",
                  "src/.databrickscfg", "src/.mcp.json", "src/.claude/settings.local.json", "src/.env_local", "src/.env-prod", "src/.env~", "src/.env.bak", "src/.env2",
                  "src/.envs/production/db", "src/.dockercfg", "src/openai.key.bak"]
        like = ["src/hf_token", "src/token.json", "src/credentials.json", "src/prod.env", "src/.streamlit/secrets.toml", "src/my-service-account.json", "src/gcp-key.json",
                "src/api_key.txt", "src/client_secret_12-ab.apps.googleusercontent.com.json", "src/openai_key.txt", "src/private_key", "src/secrets/db.yaml", "src/key.json",
                "src/passwords.txt", "src/.ssh_key", "src/deploy_key", "src/keys/prod.txt", "src/private/x.txt", "src/tokens.json", "src/cookies.txt", "src/token.json.old",
                "src/hf_tokens", "src/hftoken.txt", "src/wandb_tokens.yaml", "src/api_tokens.txt", "src/access_token2", "src/mytoken", "src/token_hf.txt", "src/token-prod",
                "src/token.prod", "src/token_2.txt", "src/hf_tokens2/a.txt", "src/token.pickle", "src/github.token", "src/hf.token", "src/token.dat", "src/cookies.pkl",
                "src/credentials.xml"]
        self.write(**{n: "x" for n in [*code, *secret, *like, "src/mean.npy", "src/mean.npy.1", "src/__pycache__/a.pyc", "src/venv/pyvenv.cfg", "src/myenv/pyvenv.cfg", "src/myenv/a.py"]})
        self.write(**{"src/notes.txt": "-----BEGIN OPENSSH " + "PRIVATE KEY-----\nx", "src/key.asc": "-----BEGIN PGP " + "PRIVATE KEY BLOCK-----\nx"})
        names, left = self.packed("src")
        self.assertEqual(names, sorted(code))
        self.assertEqual(left, {**dict.fromkeys([*secret, "src/notes.txt", "src/key.asc"], "secret"), **dict.fromkeys(like, "looks like a secret"), "src/mean.npy": "data", "src/mean.npy.1": "data"})
        self.assertEqual(self.packed("src/mean.npy", "src/.env"), (["src/mean.npy"], {"src/.env": "secret"}), "a data file goes along if it is named")

        self.settings["code_exclude"] = ["(^|/)private/", "mimic"]
        names, left = self.packed("src")
        self.assertEqual(sorted(set(code) - set(names)), ["src/mimic_loader.py", "src/private/x.py"])
        self.assertNotIn("src/private/x.py", left, "the user has asked for that")

    def test_links_are_sent_as_files(self):
        self.write(**{"conf/v3.yaml": "lr: 3", "shared/a.py": "a"})
        (self.root / "conf" / "current.yaml").symlink_to("v3.yaml")
        (self.root / "conf" / "shared").symlink_to("../shared")
        (self.root / "conf" / "gone").symlink_to("nowhere")
        _, data = code_files.pack_code(["conf"], str(self.root))
        with tarfile.open(fileobj=io.BytesIO(data)) as tf:
            self.assertEqual({m.name: tf.extractfile(m).read() for m in tf}, {"conf/current.yaml": b"lr: 3", "conf/v3.yaml": b"lr: 3"})
        self.assertEqual(self.packed("conf")[1], {"conf/shared": "a link to a directory", "conf/gone": "a broken link"})
        self.assertEqual(self.packed("conf/shared")[0], ["conf/shared/a.py"], "a link that is named")

    def test_a_link_does_not_send_a_secret_under_another_name(self):
        self.write(**{"m.py": "1", ".env": "K", "../.aws/credentials": "K", "../.cache/x.json": "K", "../notes/a.yaml": "1", "cfg/a.yaml": "1"})
        for link, target in {"cfg/runtime.yaml": "../.env", "s3.cfg": "../.aws/credentials", "aws": "../.aws", "x.json": "../.cache/x.json", "hosts": "/etc/hosts",
                             "outside.yaml": "../notes/a.yaml"}.items():
            (self.root / link).symlink_to(target)
        with mock.patch.dict(os.environ, HOME=str(self.root.parent)):
            names, left = self.packed(".")
            self.assertEqual(names, ["cfg/a.yaml", "m.py", "outside.yaml"])
            self.assertEqual(left, {".env": "secret", "cfg/runtime.yaml": "secret", "s3.cfg": "secret", "aws": "secret",
                                    "x.json": "a link out of the project", "hosts": "a link out of the project"})
            self.assertEqual(self.packed("aws", "cfg/runtime.yaml"), ([], {"aws/credentials": "secret", "cfg/runtime.yaml": "secret"}), "not even if it is named")

    def test_the_whole_project_follows_gitignore(self):
        self.write(**{"train.py": "1", "data/x.csv": "1", "runs/log.txt": "1", ".gitignore": "data/\nruns/\n", "lib/m.py": "1", "gone.py": "1"})
        everything = [".gitignore", "data/x.csv", "gone.py", "lib/m.py", "runs/log.txt", "train.py"]
        self.assertEqual(self.packed("."), (everything, {}))
        for where, name in ((self.root, "."), (self.root / "lib", "lib")):                    # lib is a repository of its own, as a submodule is
            subprocess.run(["git", "init", "-q", str(where)], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "gone.py"], check=True)
        (self.root / "gone.py").unlink()
        self.assertEqual(self.packed("."), ([".gitignore", "lib/m.py", "train.py"], {}))
        self.assertEqual(self.packed("data")[0], ["data/x.csv"], "a path that is named goes along even if Git ignores it")
        self.write(**{"src/a.py": "1", "src/runs/log.txt": "1"})
        self.assertEqual(self.packed("src")[0], ["src/a.py"], "but not what Git ignores below it")

    def test_what_x_sched_and_python_keep_in_a_project_is_not_sent(self):
        self.write(**{"train.py": "1", "env/pyvenv.cfg": "", "env/bin/activate": "", "state/logs/panel.log": "token=1", "state/hub.json": "{}"})
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        with mock.patch.dict(os.environ, XK_STATE_DIR=str(self.root / "state")):
            self.assertEqual(self.packed("."), (["train.py"], {"state/hub.json": "secret", "state/logs/panel.log": "secret"}))

    def test_too_much_is_refused_with_the_cause(self):
        self.write(**{"train.py": "1", "images/a.jpg": "x" * 3_000_000, "images/b.jpg": "x" * 3_000_000})
        with mock.patch.object(code_files, "CODE_MAX_TOTAL", 500_000), self.assertRaisesRegex(SystemExit, r"6 MiB exceeds.*Largest parts: images \(6 MiB\).*\.gitignore"):
            code_files.pack_code(["."], str(self.root))


class ShipCodeTests(PackingCase):
    def test_finds_what_a_command_uses(self):
        self.write(**{
            "tools/train.py": "import sys\nsys.path.insert(0, 'src')\nimport torch\nfrom model import Net\n",
            "tools/other.py": "", "src/model.py": "from layers import L\n", "src/layers.py": "", "src/unused.py": "",
            "pkg/__init__.py": "", "pkg/run.py": "from . import part\n", "pkg/part.py": "",
            "job/run.sh": "cd job\npython3 step.py\nPYTHONPATH=src python3 -m model\n", "job/step.py": "",
            "configs/a.yaml": "", "configs/b.yaml": "", "configs/my run.yaml": "", "ds_config.json": "{}", "out.json": "{}", "log.yaml": "", "runs/last.json": "{}",
        })
        for script, expected in {
            "python3 tools/train.py --config=configs/a.yaml --out out.json > log.yaml": ["configs/a.yaml", "src/layers.py", "src/model.py", "tools/other.py", "tools/train.py"],
            "python3 job/step.py --save_config configs/a.yaml --dump-config=configs/b.yaml -o log.yaml": ["job/step.py"],
            "python3 job/step.py --log-config configs/a.yaml --report_config=configs/b.yaml --log log.yaml": ["configs/a.yaml", "configs/b.yaml", "job/step.py"],
            "torchrun --nproc 2 $XP_WORK/tools/train.py --deepspeed ds_config.json": ["ds_config.json", "src/layers.py", "src/model.py", "tools/other.py", "tools/train.py"],
            "python -m pkg.run": ["pkg/__init__.py", "pkg/part.py", "pkg/run.py"],
            "python3 job/step.py --cfg ds_config.json --resume runs/last.json": ["ds_config.json", "job/step.py"],
            "python3 job/step.py --config 'configs/my run.yaml' --also=\"configs/a.yaml\"": ["configs/a.yaml", "configs/my run.yaml", "job/step.py"],
            "bash job/run.sh": ["job/run.sh", "job/step.py", "src/layers.py", "src/model.py", "src/unused.py"],
            "# outputs=configs/b.yaml\nnvidia-smi": [],
        }.items():
            with self.subTest(script):
                self.assertEqual(self.ship(script)[0], expected)
        self.assertIn("Not sent with the code: configs/b.yaml (probably a result); log.yaml, out.json (probably a result).", self.ship("python3 job/step.py --out out.json -o log.yaml --save-config configs/b.yaml")[1])
        used = code_trace.dir_files("python3 tools/train.py --config configs/a.yaml", str(self.root))
        self.assertEqual(used["dir_needs"], ["tools/train.py"])
        self.assertEqual(sorted(used["dir_files"]), ["configs/a.yaml", "src/layers.py", "src/model.py", "tools/train.py"], "unrelated neighbours are not compared")
        used = code_trace.dir_files("python3 ../tools/train.py --config a.yaml", str(self.root / "configs"))
        self.assertEqual(used["dir_needs"], ["../tools/train.py"])
        self.assertEqual(sorted(used["dir_files"]), ["../src/layers.py", "../src/model.py", "../tools/train.py", "a.yaml"])
        with mock.patch.dict(os.environ, HOME=str(self.root)):
            self.assertEqual(code_trace.dir_files("python3 ../tools/train.py", str(self.root / "configs")), {}, "the home directory is not a project")

    def test_lists_what_git_ignores_and_the_code_names(self):
        self.write(**{".gitignore": "data/\n*.bin\n.venv/\ncache/\nresults/\n", "data/d.bin": "", "w.bin": "", ".venv/x": "", "cache/c": "", "results/r.csv": "",
                      "train.py": 'data = 1\nprint(data, cache)\nopen("data/d.bin", "rb")\nopen(f"{root}/results/r.csv")\n', "job.sh": "python3 train.py --weights w.bin\n"})
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        said = self.ship("bash job.sh", code=["."])[1]
        self.assertIn("Not sent with the code: data/ (ignored by Git); results/ (ignored by Git); w.bin (ignored by Git). To send such a file anyway, name the file itself in --code.", said)
        self.assertIn(f" Put a lot of data into the directory of the project on the node yourself, by default ~/workspace/{workdir.place(str(self.root))}.", said)
        self.assertNotIn("data/", self.ship("bash job.sh", code=[".", "data/d.bin"])[1], "it goes along")
        self.assertNotIn("results/", self.ship("bash job.sh", code=["."], outputs=["results"])[1], "the job writes it")
        self.write(**{"train.py": "data = open('/mnt/data/d.txt')\nimport cache\n", "job.sh": "python3 train.py --d sub/data/x\n"})
        self.assertNotIn("ignored by Git", self.ship("bash job.sh", code=["."])[1])
        self.write(**{"conf/a.yaml": "root: data\n"})
        self.assertIn("data/ (ignored by Git)", self.ship("python3 train.py --config conf/a.yaml")[1])

    def test_thousands_of_ignored_files_do_not_slow_it_down(self):
        self.write(**{".gitignore": "*.o\n", "src/keep.c": "", "train.py": "".join(f"import m{i}\n" for i in range(20)) + 'open("src/f00007.o")\n',
                      **{f"m{i}.py": "".join(f"def f{j}(x):\n    return x + {j}  # {'padding ' * 6}\n" for j in range(300)) for i in range(20)}, **{f"src/f{i:05}.o": "" for i in range(2000)}})
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        files, began, cache = sorted(p.name for p in self.root.glob("*.py")), time.process_time(), {}
        for script in ("python3 train.py", "python3 train.py --also=src/f00009.o"):
            found = send_code._ignored_but_named(str(self.root), script, files, cache)
        self.assertEqual(found, ["src/f00007.o", "src/f00009.o"])
        self.assertLess(time.process_time() - began, 3, "each of the files was searched for in all of the code, which took a minute")

    def test_nodes_are_told_what_git_ignores(self):
        self.write(**{".gitignore": "data/\nlocal/\n*.log\n*.pt\n.venv/\n", "train.py": "", "w.npy": "", "sub/a.py": "", "sub/c.log": "", "models/m.pt": "", "models/net.py": "", "only/x.pt": "",
                      "data/raw/x.csv": "1", "data/y.csv": "2", "local/net.py": "", ".venv/bin/x": ""})
        subprocess.run(["git", "init", "-q", str(self.root / "local")], check=True)
        self.write(**{"local/.gitignore": "*.py\n"})
        self.assertNotIn("extras", self.ship("python3 train.py", code=[".", "data", "w.npy"])[2], "without Git, `--code .` sends all but data files, also those that a repository inside ignores")
        shutil.rmtree(self.root / "local" / ".git")
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        ignored = ["data", "local", "models/m.pt", "sub/c.log"]
        for code, extras in ((["."], ignored), ([".", "data/raw/x.csv", "w.npy"], ignored), (["sub", "train.py", "only/x.pt"], sorted([*ignored, "only/x.pt"]))):
            header = self.ship("python3 train.py", code=code)[2]
            found = [f for f in header["extras"] if f != "only/x.pt" or f in code]                  # some versions of Git only list its directory
            self.assertEqual((found, workdir.task_fields(header)["extras"], workdir.run_fields(header)["extras"]), (extras, header["extras"], header["extras"]), code)
        subprocess.run(["git", "-C", str(self.root), "add", "-f", "data/y.csv"], check=True)
        self.assertEqual([f for f in self.ship("python3 train.py", code=["."])[2]["extras"] if f != "only/x.pt"], ["data/raw", *ignored[1:]], "one that Git has anyway is not ignored")
        self.write(**{f"logs/{i:03}.log": "" for i in range(150)}, **{"logs/a.py": "", "z/deep/data/x": ""})
        extras = self.ship("python3 train.py", code=[".", "logs/149.log"])[2]["extras"]
        self.assertIn("logs/149.log", extras, "it goes along, so it always counts")
        self.assertEqual([d for d in ("data/raw", "local", "z/deep/data") if d in extras], ["data/raw", "local", "z/deep/data"], "directories come first")
        self.assertTrue(90 < len(extras) <= 100, "the list goes with every job")

    def test_data_that_the_command_names(self):
        self.write(**{"plot.py": "", "results/run1/m.json": "{}", "other.json": "{}"})
        names, _, header = self.ship("python3 plot.py results/run1/m.json", code=["."])
        self.assertEqual(sorted(names), ["other.json", "plot.py", "results/run1/m.json"])
        self.assertEqual(sorted(header["code"]), [".", "plot.py", "results/run1/m.json"], "so that a node does not take it for an old result")

    def test_finds_the_files_that_code_reads(self):
        self.write(**{
            "train.py": """
import json, os, hydra
from pathlib import Path
HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = "configs/a.yaml"
json.load(open("vocab.json")); Path("prompt.txt").read_text(); pd.read_csv("small.csv"); json.load(open(os.path.join(HERE, "label_keys.json")))
open("result.json", "w"); Path("notes.txt").write_text(""); json.dump({}, open("state.json", mode="wb")); open("log.csv", "a+"); print("README.md")
open("data/stats.json"); open("runs/last.json"); open("huge.txt"); open("gone.json"); open("/etc/hosts")
parser.add_argument("--config", default="defaults.json"); parser.add_argument("--out-file", default="scores.json")
@hydra.main(config_path="conf", config_name="config")
def main(cfg): pass
""",
            **{n: "{}" for n in ("configs/a.yaml", "configs/b.yaml", "vocab.json", "prompt.txt", "small.csv", "label_keys.json", "result.json", "notes.txt", "state.json", "log.csv",
                                 "README.md", "data/stats.json", "runs/last.json", "defaults.json", "scores.json", "conf/config.yaml", "conf/model/big.yaml", "conf/x.npy")},
            "huge.txt": "x" * 1_100_000})
        names, said, _ = self.ship("python3 train.py")
        self.assertEqual(names, ["conf/config.yaml", "conf/model/big.yaml", "configs/a.yaml", "defaults.json", "prompt.txt", "small.csv", "train.py", "vocab.json"])
        self.assertIn("Not sent with the code: data/stats.json (data); huge.txt (data); label_keys.json (looks like a secret); runs/last.json (probably a result). "
                      "To send such a file anyway, name the file itself in --code.", said)
        self.assertEqual(self.ship("python3 train.py", code=["label_keys.json"])[0], sorted([*names, "label_keys.json"]), "that adds the file, the others stay")

    def test_a_file_that_the_code_writes_is_a_result(self):
        self.write(**{
            "train.py": """
import os, sys
from pathlib import Path
out = os.path.join("eval", "metrics.txt")
if os.path.exists(out): print("done already:", open(out).read()); sys.exit()
open(out, "w").write("new")
def main():
    out = Path(__file__).parent / "table.csv"
    pd.DataFrame().to_csv(out)
def load(name):
    out = Path(__file__).parent / "vocab.txt"
    return open(out).read(), open(os.path.join("lists", name)), os.path.join("lists", "a.txt")
words = "words.txt"
def other(): words = "other.txt"
def read(): open(words); Path("steps.txt").read_text(); Path("steps.txt").write_text("words.txt")
""", "words.txt": "", "other.txt": "", "steps.txt": "0", "eval/metrics.txt": "old", "table.csv": "old", "vocab.txt": "a", "lists/a.txt": "", "best.json": "", "last.json": "",
            "lib/report.py": "open('best.json')", "plot.py": "open('last.json'); open('runs/x.json')", "runs/x.json": ""})
        with (self.root / "train.py").open("a") as f:
            f.write("import lib.report\njson.dump({}, open('best.json', 'w')); json.dump({}, open('last.json', 'w'))")
        names, said, _ = self.ship("python3 train.py")
        self.assertEqual(names, ["lib/report.py", "plot.py", "train.py", "vocab.txt", "words.txt"], "a function has its own variables")
        self.assertIn("Not sent with the code: best.json, steps.txt, table.csv (the code writes it); eval/metrics.txt (the code writes it). To send such a file", said)
        said = self.ship("python3 plot.py; python3 train.py")[1]
        self.assertIn("best.json, last.json, steps.txt, table.csv (the code writes it); eval/metrics.txt (the code writes it); runs/x.json (probably a result)", said,
                      "but nothing is said about plot.py if the command does not use it")
        self.assertIn("eval/metrics.txt", self.ship("python3 train.py", code=["eval/metrics.txt"])[0])
        self.write(**{"sweep.py": "yaml.safe_load(open('sweep.yaml')); wandb.save('sweep.yaml')", "sweep.yaml": ""})
        self.assertIn("sweep.yaml", self.ship("python3 sweep.py")[0], "that uploads the file")

    def test_what_git_ignores_is_not_sent_unless_the_command_names_it(self):
        self.write(**{"train.py": "import model\nopen('local.yaml'); open('shared.yaml')", "model.py": "", "local.yaml": "key: K", "shared.yaml": "", ".gitignore": "local.yaml\n"})
        self.assertIn("local.yaml", self.ship("python3 train.py")[0], "this is not a repository yet")
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        names, said, _ = self.ship("python3 train.py")
        self.assertEqual(names, ["model.py", "shared.yaml", "train.py"])
        self.assertIn("Not sent with the code: local.yaml (ignored by Git). To send such a file anyway,", said)
        for header in (dict(), dict(code=["local.yaml"])):
            self.assertIn("local.yaml", self.ship("python3 train.py" + (" --config local.yaml" if not header else ""), **header)[0])
        self.write(**{"my_keys.py": "KEY = 1", "used_local.py": "", ".gitignore": "local.yaml\n*_local.py\nmy_*\n", "train.py": "import model, used_local"})
        names, said, _ = self.ship("python3 train.py")
        self.assertEqual(names, ["model.py", "train.py", "used_local.py"], "a module is sent if it is imported, not because it is next to the script")
        self.assertIn("Not sent with the code: my_keys.py (ignored by Git).", said)

    def test_git_is_asked_about_files_behind_links_and_in_other_repositories(self):
        read = "".join(f"open({f!r})\n" for f in ("cfg/s.yaml", "sub/a.yaml", "sub/mine.yaml", "local.yaml", "there.yaml", "here.yaml", "off/x.yaml"))
        self.write(**{"p/train.py": read, "p/real/s.yaml": "", "p/local.yaml": "key: K", "p/sub/a.yaml": "", "p/sub/mine.yaml": "key: K", "p/sub/.gitignore": "mine.yaml",
                      "p/.gitignore": "local.yaml\nhere.yaml\nprivate/\noff", "p/private/x.yaml": "key: K", "shared/x.yaml": "key: K"})
        self.root = self.root / "p"
        (self.root / "cfg").symlink_to("real")
        (self.root / "off").symlink_to("../shared")
        (self.root / "there.yaml").symlink_to("private/x.yaml")
        (self.root / "here.yaml").symlink_to("real/s.yaml")
        for repo in (self.root / "sub", self.root):
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
        names, said, _ = self.ship("python3 train.py")
        self.assertEqual(names, ["cfg/s.yaml", "sub/a.yaml", "train.py"])
        self.assertIn("Not sent with the code: here.yaml, local.yaml, there.yaml (ignored by Git); off/x.yaml (ignored by Git); sub/mine.yaml (ignored by Git).", said)

        for git in (self.root / "sub" / ".git", self.root / ".git"):
            shutil.rmtree(git)
        (self.root / ".git").write_text("gitdir: /nowhere")                                  # a copy of a worktree or a submodule
        names, said, _ = self.ship("python3 train.py")
        self.assertEqual(names, ["train.py"])
        self.assertRegex(said, r"here.yaml, local.yaml, there.yaml \(Git cannot say if it is ignored: fatal: .+\).* name the file itself in --code")
        with self.assertRaisesRegex(SystemExit, r"Git cannot say which files of .*/p it ignores: fatal: .+\. Fix that, or name single files in --code\."):
            self.ship("python3 train.py", code=["."])
        self.assertIn("local.yaml", self.ship("python3 train.py", code=["local.yaml"])[0])
        with mock.patch.dict(os.environ, PATH=""), self.assertRaisesRegex(SystemExit, "Git cannot say which files .*No such file"):
            self.ship("python3 train.py", code=["."])

        (self.root / ".git").unlink()
        subprocess.run(["git", "init", "-q", str(self.root.parent)], check=True)             # for example, the home directory with only a few files in it
        (self.root.parent / ".gitignore").write_text("*")
        self.assertIn("local.yaml", self.ship("python3 train.py")[0], "a repository around the project that ignores all of it says nothing about it")
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        (self.root / ".gitignore").write_text("*\n!*.py\n!*/\n!cfg\n!s.yaml")
        self.assertEqual(self.ship("python3 train.py")[0], ["cfg/s.yaml", "train.py"], "the opposite way to write a .gitignore")

    def test_each_repository_is_asked_about_the_one_inside(self):
        self.write(**{"work/p/train.py": "import helper\n" + "".join(f"open({f!r})\n" for f in ("lab/db.yaml", "lib/a.yaml", "lib/mine.yaml", "own.yaml", "big.yaml", "ok.yaml", "out.yaml")),
                      "work/p/helper.py": "", "work/p/lab/db.yaml": "", "work/p/lib/a.yaml": "", "work/p/lib/mine.yaml": "", "work/p/own.yaml": "", "work/p/ok.yaml": "", "shared/x.yaml": "",
                      "work/p/.git/annex/objects/k/big.yaml": "", "work/p/.gitignore": "lab/\n", "work/p/lib/.gitignore": "mine.yaml", ".gitignore": "work/\n"})
        top, self.root = self.root, self.root / "work" / "p"
        for name, target in {"big.yaml": ".git/annex/objects/k/big.yaml", "gone.py": "gone/x.py", "out.yaml": "../../shared/x.yaml"}.items():
            (self.root / name).symlink_to(target)
        for repo in (top, self.root, self.root / "lab", self.root / "lib"):
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
        everything = ["big.yaml", "helper.py", "lab/db.yaml", "lib/a.yaml", "lib/mine.yaml", "ok.yaml", "out.yaml", "own.yaml", "train.py"]
        def but(*behind):
            return [f for f in everything if f not in behind]
        self.assertEqual(self.ship("python3 train.py")[0], but("lab/db.yaml", "lib/mine.yaml"))
        (top / ".git").rename(top / "git")
        (top / ".git").write_text("gitdir: /nowhere")
        self.assertEqual(self.ship("python3 train.py")[0], but("lab/db.yaml", "lib/mine.yaml", "out.yaml"), "what is wrong around the project does not matter")
        (top / ".git").unlink()
        (top / "git").rename(top / ".git")
        shutil.rmtree(self.root / ".git")                                 # now it is in the repository around it, which ignores all of it
        self.write(**{".git/annex/objects/k/big.yaml": ""})
        (self.root / ".git" / "annex").rename(top / ".git" / "annex")
        (self.root / ".git").rmdir()
        (self.root / "big.yaml").unlink()
        self.assertEqual(self.ship("python3 train.py")[0], but("lib/mine.yaml", "big.yaml"))
        (top / ".gitignore").write_text("own.yaml\nshared/\n")
        self.assertEqual(self.ship("python3 train.py")[0], ["helper.py", "lib/a.yaml", "ok.yaml", "train.py"])
        shutil.rmtree(self.root / "lib" / ".git")
        (self.root / "lib" / ".git").write_text("gitdir: /nowhere")
        names, said, _ = self.ship("python3 train.py")
        self.assertEqual(names, ["helper.py", "ok.yaml", "train.py"], "only the files of that repository are in doubt")
        self.assertRegex(said, r"lib/a.yaml, lib/mine.yaml \(Git cannot say if it is ignored: fatal: .+\)")
        (top / ".gitignore").write_text("lib/")
        self.assertIn("lib/a.yaml, lib/mine.yaml (ignored by Git)", self.ship("python3 train.py")[1])

    def test_the_settings_of_hydra(self):
        main = "import hydra\n@hydra.main(config_path={!r}, config_name='config')\ndef main(cfg): pass\n"
        self.write(**{"train.py": main.format("conf"), "src/up.py": main.format("../conf"), "here.py": main.format("."),
                      **dict.fromkeys(("config.yaml", "conf/config.yaml", "conf/data/cifar.yaml", "conf/logs/csv.yaml", "conf/.hydra/config.yaml", "conf/local/default.yaml",
                                       "outputs/1/.hydra/config.yaml", "wandb/1/config.yaml", "data/cifar.yaml", "conf/notes.md"), ""), ".gitignore": "local/\n"})
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        conf = ["conf/config.yaml", "conf/data/cifar.yaml", "conf/logs/csv.yaml"]
        for command, expected, left in (("python3 train.py", ["here.py", "train.py"], "conf/local/default.yaml (ignored by Git). To send"),
                                        ("python3 src/up.py", ["src/up.py"], "conf/local/default.yaml (ignored by Git)."),
                                        ("python3 here.py", ["here.py", "train.py", "config.yaml", "data/cifar.yaml"], "wandb/1/config.yaml (probably a result).")):
            with self.subTest(command):
                names, said, _ = self.ship(command)
                self.assertEqual(names, sorted({*conf, *expected, *(["config.yaml", "data/cifar.yaml"] if "here.py" in expected else [])}))
                self.assertIn(left, said)

    def test_says_when_a_script_is_not_here(self):
        self.write(**{"a.py": ""})
        self.assertEqual(self.ship("python3 main.py")[:2], ([], "Not sent with the code: main.py (not found here). No code was sent. If the job needs files of the project, add --code ."))
        for quiet in ("python3 $DIR/main.py", "python3 ${DIR}/main.py", "cat > gen.py\npython3 gen.py", "echo 'main.py'", "ls *.py", "# main.py\ntrue",
                      "python3 a.py  # then main.py", "curl -o env.sh URL && bash env.sh", "cp a.py b.py; python3 b.py", "cd $DIR/x && python3 main.py"):
            self.assertNotIn("not found", self.ship(quiet)[1], quiet)
        for loud in ("if true; then X=1 python3 -u main.py; fi", "timeout 5 torchrun --nproc 2 main.py", "./main.py", "git pull && bash main.py", "/usr/bin/python3 main.py"):
            self.assertIn("Not sent with the code: ./main.py (not found here)" if "./" in loud else "Not sent with the code: main.py (not found here)", self.ship(loud)[1], loud)
        self.write(**{"sub/x.py": ""})
        for script in ("if true; then cd sub; python3 x.py; fi", "for i in 1 2; do cd sub && python3 x.py; done", "{ cd sub; python3 x.py; }"):
            self.assertEqual(self.ship(script)[0], ["sub/x.py"], script)
        warn = code_trace.check_code_imports([dict(name="j", script="python3 a.py")], str(self.root))
        self.assertEqual(warn, [])
        self.write(**{"a.py": "from lib.helper import V", "lib/__init__.py": ""})
        self.assertRegex(code_trace.check_code_imports([dict(name="j", script="python3 a.py")], str(self.root))[0]["hint"], "imports 'lib.helper', which is not in lib/. A node may still have an old copy")

    def test_a_script_with_a_file_in_it_is_read_quickly(self):
        self.write(**{"a.py": "", "conf/my run.yaml": ""})
        blob, start = "aB3/" * 30_000, time.monotonic()
        for script in (f"echo {blob} | base64 -d > b.bin; python3 a.py", f"{blob} b.py; python3 a.py", "\n" * len(blob) + "python3 a.py"):
            self.assertEqual(self.ship(script + " --config 'conf/my run.yaml'")[0], ["a.py", "conf/my run.yaml"])
        self.assertLess(time.monotonic() - start, 10)                    # it took minutes

    def test_says_what_was_sent(self):
        self.write(**{"a.py": "", "b.py": "", "c.py": "", "d.py": "", "conf/x.yaml": "", "conf/my_token.yaml": ""})
        self.assertEqual(self.ship("make train")[:2], ([], "No code was sent. If the job needs files of the project, add --code ."))
        self.assertEqual(self.ship("python3 a.py; python3 b.py; bash e.sh")[1], "Not sent with the code: e.sh (not found here). Sent the code that the command uses: a.py, b.py, "
                         "and 2 other files that it may use. A node has other files only as earlier jobs brought them. To send the whole project, add --code .")
        self.assertIn("uses: a.py, b.py, c.py and 1 more. A", self.ship("python3 a.py b.py c.py d.py")[1])
        cmd = "python3 a.py --config conf/my_token.yaml"
        self.assertEqual(self.ship(cmd, code=["a.py"])[:2], (["a.py", "b.py", "c.py", "d.py"], "Not sent with the code: conf/my_token.yaml (looks like a secret). "
                         "To send such a file anyway, name the file itself in --code. Also sent what the command uses: 3 other files that it may use."))
        self.assertIn("conf/my_token.yaml", self.ship(cmd, code=["conf/my_token.yaml"])[0])
        self.assertIn("Sent the code that the command uses: a.py, and 3 other files that it may use.", self.ship(cmd)[1], "not the token")
        many = {f"img/{i}.npy": "data" for i in range(9)} | {f"{i}.pt": "data" for i in range(7)} | {".env": "secret", "x/a.npy": "data", "x/.env": "secret"}
        self.assertEqual(send_code._listed(many), ".env (secret); 0.pt, 1.pt, 2.pt, 3.pt, 4.pt and 2 more (data); img/ (9 files, data); x/.env (secret); x/a.npy (data)")
        self.assertRegex(send_code._listed({f"d{i}/x.npy": "data" for i in range(20)}), r"d9/x.npy \(data\).*; and more in 8 other places$|; and more in 8 other places$")
        self.write(**{".env": "K", "x/run.log": ""})
        self.assertEqual(self.ship("make", code=["a.py", ".env"])[:2], (["a.py"], "Not sent with the code: .env (secret). x-sched does not send secrets."))
        self.assertEqual(self.ship("make train", code=["x"])[0], ["x/run.log"])
        (self.root / "x" / "run.log").unlink()
        self.assertEqual(self.ship("make train", code=["x"])[:2], ([], f"Nothing was sent: {self.root} has no files that go along with a job."))
        for home in (self.root, self.root / "conf"):
            with mock.patch.dict(os.environ, HOME=str(home)), self.assertRaisesRegex(SystemExit, "whole home directory"):
                self.ship("python3 a.py", code=["."])

    def test_declared_paths(self):
        self.write(**{"train.py": "", "src/m.py": "", "configs/a.yaml": "", "src/vocab.bin": "x", "data/x.csv": "1", "data/big.csv": "x" * 2000})
        cmd = "python3 train.py --config configs/a.yaml"
        names, said, header = self.ship(cmd, code=["./src/"])
        self.assertEqual(names, ["configs/a.yaml", "src/m.py", "train.py"], "files that the command names are always sent")
        self.assertEqual(header["code"], ["src", "train.py", "configs/a.yaml"])
        self.assertEqual(said, "Not sent with the code: src/vocab.bin (data). To send such a file anyway, name the file itself in --code. "
                               "Also sent what the command uses: train.py, configs/a.yaml.")
        self.assertEqual(self.ship(cmd, code=[str(self.root / "src")])[0], names, "an absolute path into the project")
        self.write(**{"run.py": "import util", "util.py": "", "other.py": ""})
        self.assertEqual(self.ship("python3 run.py", code=["src"])[0], ["other.py", "run.py", "src/m.py", "train.py", "util.py"], "all that is sent without --code, and src")
        for name in ("run.py", "util.py", "other.py"):
            (self.root / name).unlink()
        self.assertEqual(self.ship(cmd, code=["."])[0], ["configs/a.yaml", "data/big.csv", "data/x.csv", "src/m.py", "train.py"])
        self.assertEqual(code_trace.check_code_imports([dict(name="j", script="# code=.\n" + cmd)], str(self.root)), [])
        for bad in ("srcc", "../other"):
            with self.assertRaisesRegex(SystemExit, f"j: --code names {bad}, which is not in"):
                self.ship(cmd, code=["src", bad])

        self.assertEqual(self.ship(cmd, needs_files=["data/x.csv"])[0], ["configs/a.yaml", "data/x.csv", "train.py"], "needs_files does not replace the code")
        self.write(**{".gitignore": "data/", "data/mean.npy": "x"})
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.assertIn("data/mean.npy", self.ship(cmd, code=["."], needs_files=["data/mean.npy"])[0], "a node may have an old copy")
        self.assertEqual(self.ship(cmd + " --stats data/mean.npy", code=["."])[1], "Not sent with the code: data/mean.npy (data); src/vocab.bin (data). "
                                                                                   "To send such a file anyway, name the file itself in --code.")
        with mock.patch.object(code_files, "CODE_MAX_FILE", 1000):
            names, said, _ = self.ship(cmd, needs_files=["data"])
        self.assertEqual(names, ["configs/a.yaml", "train.py"], "the Hub moves large inputs between nodes")
        self.assertIn("Not sent with the code: data (over 0 MiB). Put files over 0 MiB into the directory of the project on the node yourself, by default ~/workspace/", said)
        _, said, header = self.ship(cmd, needs_files=["gone.bin", "data/x.csv"])
        self.assertIn("Not sent with the code: gone.bin (not found here).", said)
        self.assertEqual(header["keep_files"], ["gone.bin"], "a node may have it")

    def test_code_exclude_applies_as_soon_as_it_is_saved(self):
        state = self.root.parent / "state"
        state.mkdir()
        for name, doc in (("xctl.json", dict(hub="http://h", code_exclude=["old"])), ("cluster.json", dict(code_exclude=["(^|/)mine/"]))):
            (state / name).write_text(json.dumps(doc))
        self.write(**{"a.py": "", "mine/x.py": "", "old.py": ""})
        with mock.patch.dict(os.environ, XK_STATE_DIR=str(state)), mock.patch.object(hub_api, "client_file", self.client_file):
            self.assertEqual(self.client_file()["hub"], "http://h")
            self.assertEqual(self.packed("a.py", "mine", "old.py")[0], ["a.py", "old.py"])
            for text, why in (('{"code_exclude": ["(^|/)mine/"],}', "line 1 column"), ("[]", "not a JSON object")):
                (state / "cluster.json").write_text(text)
                with self.assertRaisesRegex(SystemExit, f"Nothing was sent, because .*cluster.json cannot be read and may name files to leave out: .*{why}"):
                    self.packed("a.py", "mine")
            (state / "cluster.json").write_text("{}")
            self.assertEqual(self.packed("a.py", "mine", "old.py")[0], ["a.py", "mine/x.py", "old.py"])
            (state / "cluster.json").unlink()
            self.assertEqual(self.packed("a.py", "mine", "old.py")[0], ["a.py", "mine/x.py"], "on a machine without the cluster file")
        self.settings["code_exclude"] = ["(mine"]
        self.write(**{"a.py": ""})
        with self.assertRaisesRegex(SystemExit, r"code_exclude in cluster.json has '\(mine', which is not a regular expression"):
            self.packed(".")

    def test_results_from_here_do_not_replace_those_of_the_job(self):
        self.write(**{"train.py": "", "best.json": "old", "runs/a/log.txt": "old", "eval.txt": "old"})
        with mock.patch.object(send_code, "parent_outputs", return_value={"train": [f"{workdir.place(str(self.root))}/{o}" for o in ("best.json", "runs/a")]}):
            self.assertEqual(self.ship("python3 train.py", code=["."], after=["train"], outputs=["eval.txt"])[0], ["train.py"])
            self.assertEqual(self.ship("python3 train.py", code=[".", "best.json"], after=["train"])[0], ["best.json", "eval.txt", "train.py"], "unless a file is named")

    def test_source_code_next_to_results_is_sent_if_it_is_used(self):
        self.write(**{"train.py": "from models.net import V", "models/__init__.py": "", "models/net.py": "V = 1", "models/other.py": "", "models/best.json": "", "models/w.csv": "",
                      "out/dump.py": "", "conf/m.json": "", "m.json": "", "read.json": "", "eval.py": "open('read.json')"})
        names, said, _ = self.ship("python3 train.py", code=["."], outputs=["models", "out/"])
        self.assertEqual(names, ["conf/m.json", "eval.py", "m.json", "models/__init__.py", "models/net.py", "models/other.py", "read.json", "train.py"])
        self.assertEqual(said, "Not sent with the code: out/dump.py (below # outputs=). To send such a file anyway, name the file itself in --code.")
        names, said, _ = self.ship("python3 eval.py", code=["."], outputs=["*.json"])
        self.assertIn("conf/m.json", names, "as in a shell, * does not stand for a directory")
        self.assertFalse({"m.json", "read.json"} & set(names))
        self.assertIn("Not sent with the code: m.json, read.json (below # outputs=).", said)

    def test_an_old_result_from_here_does_not_pass_for_the_new_one(self):
        self.write(**{"eval.py": "import json; json.load(open('eval/a.json')); open('exp/last.yaml')", "eval/a.json": "{}", "exp/a.yaml": "", "exp/last.yaml": "", "made.sh": "",
                      "exp/net.py": ""})
        self.assertEqual(self.ship("python3 eval.py")[0], ["eval.py", "eval/a.json", "exp/last.yaml"])
        names, said, _ = self.ship("python3 eval.py --config exp/a.yaml", outputs=["eval/a.json", "exp"])
        self.assertEqual(names, ["eval.py", "exp/a.yaml"], "the settings of a run may be where its results go")
        self.assertIn("Not sent with the code: eval/a.json (below # outputs=); exp/last.yaml (below # outputs=).", said)
        self.assertIn("eval/a.json", self.ship("python3 eval.py", outputs=["eval/a.json"], code=["eval/a.json"])[0], "unless it is named")
        for same in ("./eval/a.json", "eval//a.json", "eval/./a.json", '"eval/a.json"', "./eval", "eval/."):
            self.assertEqual(self.ship("python3 eval.py", outputs=[same], code=["."])[0], ["eval.py", "exp/a.yaml", "exp/last.yaml", "exp/net.py", "made.sh"], same)
        with mock.patch.object(send_code, "parent_outputs", return_value={"train": [f"{workdir.place(str(self.root))}/{o}" for o in ("exp", "made.sh")]}):
            names, said, _ = self.ship("bash made.sh\npython3 exp/net.py --config exp/a.yaml", after=["train"])
        self.assertIn("exp/net.py", names)
        self.assertFalse({"exp/a.yaml", "made.sh", "exp/last.yaml"} & set(names), "the job before writes them")
        self.assertIn("Not sent with the code: exp/a.yaml (below # outputs=); ", said)
        self.assertIn("made.sh", said)

    def test_a_command_that_uses_files_above_the_project(self):
        self.write(**{"train.py": "", "exp/conf.yaml": ""})
        with mock.patch.object(hub_api, "post"), self.assertRaisesRegex(SystemExit, r"j: the command uses \.\./train\.py, but only files below .*/exp can be sent\. Submit from .*/proj instead"):
            send_code.ship_code([dict(name="j", script="python3 ../train.py --config conf.yaml", header=dict(code=["."]))], str(self.root / "exp"))


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.td = new_folder(self)
        self.now = 1_800_000_000.0

    def _build_topic_tree(self):
        def w(rel, text):
            fp = os.path.join(self.td, rel)
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            with open(fp, 'w', encoding='utf-8') as f:
                f.write(text)

        w('topics/demo/proposal/protocol-v6.md', '# Frozen Protocol\n')
        w('topics/demo/src/v5_models.py', 'import math\ndef base_fn(): return 1\n')
        w('topics/demo/src/v6_models.py', 'from v5_models import base_fn\ndef v6_fn(): return base_fn() + 1\n')
        w('topics/demo/src/hidden_local.py', 'def secret(): return 42\n')
        w('topics/demo/experiments/phase4/helper.py', 'def extract(): return []\n')
        w(
            'topics/demo/experiments/phase6/judge.py',
            'from pathlib import Path\n'
            'def verify():\n'
            '    p = Path(__file__).resolve().parents[2] / "proposal/protocol-v6.md"\n'
            '    return p.read_text()\n',
        )
        w(
            'topics/demo/experiments/phase6/run_entry.py',
            'import os, sys\n'
            'from pathlib import Path\n'
            'import torch, numpy, momentfm\n'
            'HERE = Path(__file__).resolve().parent\n'
            'TOPIC_DIR = HERE.parents[1]\n'
            'SRC_DIR = TOPIC_DIR / "src"\n'
            '_ext = os.environ.get("XK_STAGE_EXT", "")\n'
            'for p in (([os.path.join(_ext, "src")] if _ext else []) + [\n'
            '    str(HERE),\n'
            '    str(SRC_DIR),\n'
            '    str(TOPIC_DIR / "experiments" / "phase4"),\n'
            ']):\n'
            '    if p and p not in sys.path:\n'
            '        sys.path.insert(0, p)\n'
            'from judge import verify\n'
            'from v6_models import v6_fn\n'
            'from helper import extract\n',
        )

    def test_auto_code_ast_and_unresolved_lint(self):
        self._build_topic_tree()
        script = '#!/bin/bash\npython3 topics/demo/experiments/phase6/run_entry.py --epochs 10\n'
        res = code_trace.analyze_code_imports(script, self.td)
        paths = set(res['paths'])
        for exp in (
            'topics/demo/experiments/phase6/run_entry.py',
            'topics/demo/experiments/phase6/judge.py',
            'topics/demo/src/v6_models.py',
            'topics/demo/src/v5_models.py',
            'topics/demo/experiments/phase4/helper.py',
            'topics/demo/proposal/protocol-v6.md',
        ):
            self.assertIn(exp, paths)
        self.assertEqual(res['unresolved'], [])

        spec = {'name': 'demo-job', 'script': '# code=topics/demo/experiments/phase6\n' + script, 'header': {}}
        self.assertEqual(code_trace.check_code_imports([spec], root=self.td), [])
        with mock.patch.object(hub_api, 'post'):
            send_code.ship_code([spec], root=self.td, say=lambda text: None)
        self.assertLessEqual({'topics/demo/src/v6_models.py', 'topics/demo/proposal/protocol-v6.md'}, set(spec['header']['code']), 'they are sent as well')

        fp = os.path.join(self.td, 'topics/demo/experiments/phase6/dyn_entry.py')
        with open(fp, 'w', encoding='utf-8') as f:
            f.write('import sys, os\nsys.path.insert(0, os.environ.get("DYN", ""))\nimport hidden_local\nfrom ..missing_pkg import x\n')
        res2 = code_trace.analyze_code_imports('python3 topics/demo/experiments/phase6/dyn_entry.py\n', self.td)
        h2 = [u['hint'] for u in res2['unresolved']]
        self.assertTrue(any('hidden_local' in h and 'topics/demo/src/hidden_local.py' in h for h in h2), h2)
        self.assertTrue(any('..missing_pkg' in h for h in h2), h2)


class Link(str):
    """The target of a symbolic link in tar()."""


def tar(files):
    """An archive like those with code: {name: bytes, or a Link}."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode='w:gz') as archive:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            if isinstance(content, Link):
                info.type, info.linkname = tarfile.SYMTYPE, content
            else:
                info.size = len(content or b'')
            archive.addfile(info, io.BytesIO(b'' if isinstance(content, Link) else content or b''))
    return out.getvalue()


class ArchiveTests(RelayCase):
    line = 'sm'

    def test_pack_code_zeroes_gzip_mtime_and_dedupes_shards(self):
        src = new_folder(self)
        os.makedirs(os.path.join(src, 'proj'))
        write(os.path.join(src, 'proj', 'main.py'), 'print(42)\n')
        with mock.patch('time.time', return_value=1700000000.0):
            sha1, b1 = code_files.pack_code(['proj'], src)
        with mock.patch('time.time', return_value=1700099999.0):
            sha2, b2 = code_files.pack_code(['proj'], src)
        self.assertEqual(b1[4:8], b'\x00\x00\x00\x00')
        self.assertEqual((sha1, b1), (sha2, b2))
        posts = []
        specs = [dict(name=f's{i}', script='#!/usr/bin/env bash\n# code=proj\nexit 0\n', header={}) for i in range(5)]
        with mock.patch.object(hub_api, 'post', side_effect=lambda p, o, actor=None: posts.append(o['sha'])):
            send_code.ship_code(specs, root=src)
        self.assertEqual(posts, [sha1])
        self.assertEqual({s['header']['code_sha'] for s in specs}, {sha1})

    def test_code_does_not_leave_its_directory(self):
        self.assertIsNone(code_files.norm_code_rel('sub/../../escape.py'))
        self.assertEqual(code_files.norm_code_rel('./pkg\\mod.py'), 'pkg/mod.py')
        for name, link in (('a/../../evil.py', None), ('a/link.py', '/etc/passwd')):
            data = tar({name: link and Link(link)})
            with self.assertRaisesRegex(ValueError, 'code snapshot unsafe path'):
                self.hub.put_code(hashlib.sha256(data).hexdigest(), base64.b64encode(data).decode())

    def test_links_in_the_workspace_of_a_node(self):
        work, shared = Path(self.td, 'workspace'), Path(self.td, 'shared')
        for path in (work, shared):
            path.mkdir()
        for name, target in (('shared_pkg', shared), ('dangling_dir', '/nonexistent/dir'), ('escape', '/etc')):
            (work / name).symlink_to(target)
        agent = new_agent(os.path.join(self.td, 'agent'), work=str(work), allowed_symlink_roots=[str(shared)])
        apply = lambda files: agent._apply_tar_stream(tarfile.open(fileobj=io.BytesIO(tar(files))))
        code = {'shared_pkg/run.py': b'x=1\n', 'dangling_dir/README.md': b'healed\n'}
        self.assertIn('would replace dangling_dir', apply(code)[1])           # the link may be the user's
        agent.cfg['code_sync'] = True                                         # the workspace belongs to x-sched
        self.assertEqual(apply(code), (2, None))
        self.assertEqual((shared / 'run.py').read_bytes(), b'x=1\n')
        self.assertFalse((work / 'dangling_dir').is_symlink())
        self.assertEqual((work / 'dangling_dir' / 'README.md').read_bytes(), b'healed\n')
        self.assertIn('unsafe path', apply({'escape/pwn.py': b'1\n'})[1])

    def test_missing_code_snapshot_gate_alerts_line_on_timeout_without_releasing(self):
        sent_alerts = []
        self.hub.cfg['code_dir'] = os.path.join(self.td, 'code')
        self.hub.alert_line = lambda line, msg, where='hub', dedup='': sent_alerts.append((line, msg, dedup))

        def _beat(ts):
            for hv in self.hub.hosts.values():
                hv['last'] = ts

        buf = io.BytesIO()
        with gzip.GzipFile(filename='', mode='wb', fileobj=buf, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode='w') as tf:
                ti = tarfile.TarInfo(name='pkg/run.py')
                ti.size = 6
                tf.addfile(ti, io.BytesIO(b'x = 1\n'))
        raw = buf.getvalue()
        real_sha = hashlib.sha256(raw).hexdigest()

        t = self.submit('sm-missing-code', '#!/usr/bin/env bash\npython3 pkg/run.py\n',
                      line='sm', gpu_gib=4.0, code_sha=real_sha)

        _beat(self.now)
        self.hub.round(self.now)
        self.assertEqual(t.state, 'pending')
        self.assertIn('code_gate_since', t.hdr)
        self.assertEqual(sent_alerts, [])
        self.assertEqual([a for a in self.hub.attempts if a.startswith('sm-missing-code~')], [])

        _beat(self.now + 3605)
        self.hub.round(self.now + 3605)
        self.assertEqual(t.state, 'pending')
        self.assertEqual(len(sent_alerts), 1)
        self.assertEqual(sent_alerts[0][0], 'sm')
        self.assertIn('keeping task held', sent_alerts[0][1])
        self.assertEqual([a for a in self.hub.attempts if a.startswith('sm-missing-code~')], [])

        _beat(self.now + 4000)
        self.hub.round(self.now + 4000)
        self.assertEqual(len(sent_alerts), 1)

        self.hub.put_code(real_sha, base64.b64encode(raw).decode())
        _beat(self.now + 4010)
        self.hub.round(self.now + 4010)
        self.assertNotIn('code_gate_since', t.hdr)
        self.assertNotIn('code_gate_alerted', t.hdr)
        self.assertEqual(len([a for a in self.hub.attempts if a.startswith('sm-missing-code~')]), 1)


class BigProjectTests(unittest.TestCase):
    def test_every_module_that_the_command_imports_is_sent(self):
        root, n = new_folder(self), code_trace.MAX_MAYBE + 50
        for i in range(n):
            write(os.path.join(root, 'big', f'm{i}.py'), f'from . import m{i + 1}\n' if i + 1 < n else '')
        write(os.path.join(root, 'big', '__init__.py'), '')
        write(os.path.join(root, 'train.py'), 'from big import m0\n')
        write(os.path.join(root, 'eval.py'), 'from other import m0\n')             # next to the script. Maybe it needs this, too
        write(os.path.join(root, 'other', 'm0.py'), 'from . import m1\n')
        write(os.path.join(root, 'other', 'm1.py'), '')
        sent = code_trace.trace_code('python train.py', root)['paths']
        self.assertEqual(sum(p.startswith('big/m') for p in sent), n)
        self.assertNotIn('other/m1.py', sent, 'nobody follows a guess through a project of this size')


class CleanUpTests(HubCase):
    def test_gc_code_snapshots_preserves_active_deletes_old(self):
        cdir = new_folder(self)
        self.hub.cfg['code_dir'] = cdir
        self.hub.cfg['code_gc_keep_s'] = 3600
        old_active = os.path.join(cdir, 'sha_active.tgz')
        old_orphan = os.path.join(cdir, 'sha_orphan.tgz')
        fresh_orphan = os.path.join(cdir, 'sha_fresh.tgz')
        for p in (old_active, old_orphan, fresh_orphan):
            with open(p, 'wb') as f:
                f.write(b'x' * 1024)
        old_t = self.now - 7200
        os.utime(old_active, (old_t, old_t))
        os.utime(old_orphan, (old_t, old_t))
        os.utime(fresh_orphan, (self.now - 100, self.now - 100))
        submit(self.hub, 'live-code-job', self.now, gpu_gib=8, cpu=4, code_sha='sha_active')
        removed = self.hub.gc_code_snapshots(self.now)
        self.assertEqual(removed, 1)
        self.assertTrue(os.path.exists(old_active))
        self.assertFalse(os.path.exists(old_orphan))
        self.assertTrue(os.path.exists(fresh_orphan))
